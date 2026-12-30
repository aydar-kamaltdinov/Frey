// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest threads and a cooperative scheduler.
//!
//! Both serial execution and parallel workers park guest threads on a [`Wait`]. A signal or
//! timeout completes the wait. If a worker still owns the registers, the scheduler saves
//! the result until the worker returns them. Other waiters can consume subsequent signals.
//!
//! Wait semantics follow the NT kernel (DDK): wait-any is satisfied by the first signaled object
//! (its index is the result), wait-all only when all are; a satisfied wait acquires the objects
//! (`objects::Dispatcher::acquire`). Timeouts: none = infinite, 0 = poll, negative = relative in 100 ns,
//! positive = absolute FILETIME.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use frey_cpu::memory::{Memory, MemoryFault};
use frey_cpu::state::ThreadState;

use super::io_completion::{Outputs, Ports};
use super::objects;
use super::thread_block::ThreadBlock;
use crate::hle::status;
use crate::memory::GuestMemory;

pub(crate) mod issue;
mod swap;
mod wait_index;
mod wait_trace;
use wait_trace::{Completion, WaitStats};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WaitKind {
    IoCompletion(Outputs),
    /// Offline Winsock fd_sets are cleared only on timeout.
    Select([u32; 3]),
    Xma(u32),
    Any,
    All,
    /// KeDelayExecutionThread: only the deadline ends it, with STATUS_SUCCESS
    Delay,
}

#[derive(Clone, Debug)]
pub struct Wait {
    pub objects: Vec<u32>,
    pub kind: WaitKind,
    /// FILETIME after which the wait times out; `None` waits forever
    pub deadline: Option<u64>,
}

impl Wait {
    /// Once the worker has returned its registers, a new wait contributes its
    /// deadline to Idle independently of a dispatcher sweep. A subscribed event
    /// or semaphore cannot be set by a fast call: the kernel handles its signal
    /// and preserves even an early result in satisfied_wait. Check for a direct
    /// guest write as well. This is only a scheduling hint, never a wait result.
    pub(crate) fn still_clear(&self, memory: &GuestMemory) -> bool {
        use objects::{header, ObjectType};
        let (WaitKind::Any, &[object]) = (&self.kind, self.objects.as_slice()) else {
            return false;
        };
        let Some(word) = memory.checked_word(object) else {
            return false;
        };
        matches!(
            ObjectType::from_raw(word.to_be_bytes()[header::TYPE as usize]),
            ObjectType::NotificationEvent
                | ObjectType::SynchronizationEvent
                | ObjectType::Semaphore
        ) && object
            .checked_add(header::SIGNAL_STATE)
            .and_then(|a| memory.checked_word(a))
            == Some(0)
    }

    pub(crate) fn delay(deadline: u64) -> Self {
        Self {
            objects: Vec::new(),
            kind: WaitKind::Delay,
            deadline: Some(deadline),
        }
    }
}

#[derive(Clone, Debug)]
pub enum ThreadStatus {
    Ready,
    /// Suspended at a restartable load. Does not consume a guest wait object or change r3.
    PendingLoad(Arc<AtomicBool>),
    Waiting(Wait),
    Exited(u32),
}

pub struct GuestThread {
    pub block: ThreadBlock,
    pub handle: u32,
    pub state: Box<ThreadState>,
    pub status: ThreadStatus,
    pub suspend_count: u32,
    pub priority: i32,
    pub affinity: u32,
    /// KeSetDisableBoostThread's flag: kept for the title to read back (no priority boosts
    /// are applied here, so it changes nothing else)
    pub disable_boost: bool,
    /// When (FILETIME) and where (the waiting call's return address) the current wait began
    pub waiting_since: Option<(u64, u32, u32)>,
    pub(crate) nt_single_wait: bool,
    /// Allocated only for a thread issuing swaps or audio callbacks.
    pub(crate) wait_stats: Option<Box<WaitStats>>,
    /// A spinning thread (yields without work) is passed over until then (FILETIME) while
    /// other threads can run: on the console they run on other hardware threads at once
    pub backoff_until: u64,
    /// Detect a progress probe that returned to the same voluntary delay.
    pub(crate) delay_probe: DelayProbe,
    pub(crate) tick_wait: Option<Box<crate::system::poll::TickWait>>,
    /// The last turn exhausted its budget or ended on a verified input.
    /// This only selects the observer. No wait carries over without validation.
    pub(crate) observe_resume: bool,
    /// Earliest dispatch time for a deferred SC, in FILETIME ticks.
    pub poll_until: u64,
    pub(crate) input_polls: super::input_poll::InputPolls,
    /// Sequence of worker quanta in this scheduler slot. Reuse must not
    /// revive a hold that refers to an earlier occupant.
    pub quanta: u64,
    /// Peers held for this quantum. Validate the hold again at handoff.
    pub(crate) deferred_peers: wait_index::Slots,
    /// Readied by a kernel call of another thread: not run before that thread's quantum ends
    /// (`WakeHold`)
    pub held_for: Option<WakeHold>,
    /// History for the optional FREY_STALL_DUMP report.
    pub(crate) recent_ends: Option<Box<[QuantumEnd; RECENT_ENDS]>>,
    pub recent_end_count: usize,
    /// While a worker owns the registers, keep the processor visible to guest
    /// code fixed. The requested affinity may already name another processor.
    pub(crate) running_affinity: Option<u32>,
    /// The result of a wait it began on a worker, satisfied while its registers were still out
    /// (`Scheduler::wake_held`): the object was taken then, as the console takes it when it is
    /// signalled; `take_satisfied_wait` gives it to the registers once they are back. Checked
    /// only later, a signal undone meanwhile was lost (Far Cry 3 sets its audio thread's quit
    /// event, then clears it with a store: the thread slept on into a freed object)
    pub satisfied_wait: Option<u32>,
}

/// A retry must reach the same instruction with the same integer inputs.
/// This includes addresses, loop counters and call context. A match alone
/// never authorizes a wait or skips any guest instruction.
#[derive(PartialEq, Eq)]
pub(crate) struct RetryRegisters {
    pc: u32,
    lr: u64,
    ctr: u64,
    cr: u32,
    xer: frey_cpu::state::Xer,
    gpr: [u64; 32],
}

impl From<&ThreadState> for RetryRegisters {
    fn from(state: &ThreadState) -> Self {
        Self {
            pc: state.pc,
            lr: state.lr,
            ctr: state.ctr,
            cr: state.cr,
            xer: state.xer,
            gpr: state.gpr,
        }
    }
}

/// A progress notification can interrupt a zero delay early. If the probe
/// returns to the same call with the same integer state, let this TickCount
/// expire before another speculative probe. Targeted wakes remain enabled.
#[derive(Default)]
pub(crate) struct DelayProbe {
    last: Option<(RetryRegisters, u64)>,
    pub(crate) repeated: bool,
}

impl DelayProbe {
    pub(crate) fn update(&mut self, delay: Option<(&ThreadState, u64)>, early: bool) {
        let current = delay.map(|(state, steps)| (RetryRegisters::from(state), steps));
        self.repeated = early && current.is_some() && self.last == current;
        self.last = current;
    }
}

/// How one quantum of a thread on a worker ended (`GuestThread::recent_ends`)
#[derive(Clone, Copy, Debug, Default)]
pub struct QuantumEnd {
    /// FILETIME at its end
    pub at: u64,
    pub pc: u32,
    pub lr: u32,
    pub steps: u64,
    /// Host time it ran
    pub nanos: u64,
    pub worker: u8,
    /// It ended in a wait
    pub waiting: bool,
    /// It gave up the rest of its quantum (a yield, a hand-off)
    pub yielded: bool,
}

/// A thread readied by another thread's kernel call waits for the end of the caller's
/// quantum, at most until `until` (FILETIME). On the console a woken thread starts on its
/// hardware thread microseconds later, while the caller goes on: the caller's next few dozen
/// instructions always come first. Titles count on it: NFS MW's main thread queues a job,
/// wakes the job thread, then checks the job's flag and counts itself as a waiter on a
/// condition variable; the job thread, started at once here while the main thread's host
/// thread was off its core, finished the job and woke no one in between, and the main thread
/// waited forever
#[derive(Clone, Copy, Debug)]
pub struct WakeHold {
    /// The caller's thread index and its `quanta` at the call
    pub waker: usize,
    pub quanta: u64,
    pub until: u64,
}

#[derive(Default)]
pub(crate) struct WakeSummary {
    pub next_deadline: Option<u64>,
    /// At least one parked thread became ready without a handoff from the caller.
    pub immediate: bool,
}

/// Why the scheduler checked waits. A check after a kernel call may also find a timer
/// or a signal written by a different thread. Only a matching file event ties it to I/O.
#[derive(Clone, Copy, Debug)]
pub(crate) enum WakeCheck {
    Scheduler,
    /// The private event of the graphics interrupt dispatcher.
    GraphicsInterrupt(u32),
    GuestCall {
        thread: u32,
        site: u32,
        caller: u32,
        event: Option<u32>,
    },
    /// Diagnostic attribution only. Preserve the full scheduler pass for a handoff.
    SectionReleased {
        thread: u32,
        caller: u32,
        section: u32,
    },
    FileCompletion {
        thread: u32,
        site: u32,
        caller: u32,
        event: Option<u32>,
    },
}

impl WakeCheck {
    /// Only a known dispatcher signal restricts the sweep to one object.
    pub(crate) fn target(self) -> Option<u32> {
        match self {
            Self::GraphicsInterrupt(event) => Some(event),
            Self::GuestCall { event, .. } => event,
            _ => None,
        }
    }

    fn describe(self, selected: Option<u32>) -> String {
        match self {
            Self::Scheduler => "scheduler pass".into(),
            Self::GraphicsInterrupt(_) => "graphics interrupt".into(),
            Self::GuestCall {
                thread,
                site,
                caller,
                event,
            } => {
                if selected.is_some() && selected == event {
                    format!("matching event set by guest thread {thread} call {site:08X} (caller {caller:08X})")
                } else {
                    format!(
                        "check after guest thread {thread} call {site:08X} (caller {caller:08X})"
                    )
                }
            }
            Self::SectionReleased {
                thread,
                caller,
                section,
            } => {
                let action = if selected == Some(section) {
                    "critical section released by"
                } else {
                    "check after RtlLeaveCriticalSection by"
                };
                format!("{action} guest thread {thread} (caller {caller:08X})")
            }
            Self::FileCompletion {
                thread,
                site,
                caller,
                event,
            } => {
                let kind = if selected.is_some() && selected == event {
                    "matching file completion by"
                } else {
                    "check after file completion by"
                };
                format!("{kind} guest thread {thread} call {site:08X} (caller {caller:08X})")
            }
        }
    }
}

/// The existing freeze journal records guest waits in this interval, excluding idle waits.
const JOURNAL_WAIT_TICKS: std::ops::Range<u64> = 500_000..20_000_000;

/// How long at most a woken thread waits for its waker's quantum to end: 1 ms
pub const WAKE_HOLD_TICKS: u64 = super::timers::TICKS_PER_MILLISECOND;

/// Quantum ends each thread keeps (`GuestThread::recent_ends`)
pub const RECENT_ENDS: usize = 16;

impl GuestThread {
    pub(crate) fn dispatched(&mut self) {
        // Keep a newly requested delay through quantum end and host slice changes.
        self.poll_until = 0;
        if let Some(stats) = &mut self.wait_stats {
            stats.dispatched();
        }
    }

    pub(crate) fn cancel_tick_wait(&mut self) {
        if self.tick_wait.take().is_some() {
            self.backoff_until = 0;
        }
    }

    /// Its registers are back from a worker: a wait satisfied while they were out
    /// (`satisfied_wait`) ends with its result in r3
    pub fn take_satisfied_wait(&mut self) {
        let Some(result) = self.satisfied_wait.take() else {
            return;
        };
        if matches!(self.status, ThreadStatus::Waiting(_)) {
            self.state.gpr[3] = result as u64;
            self.status = ThreadStatus::Ready;
            self.waiting_since = None;
        }
    }

    /// Notes how a quantum on a worker ended
    pub fn note_end(&mut self, end: QuantumEnd) {
        if let Some(ends) = &mut self.recent_ends {
            ends[self.recent_end_count % RECENT_ENDS] = end;
            self.recent_end_count += 1;
        }
    }

    /// Its last quantum ends, oldest first
    pub fn recent_ends(&self) -> impl Iterator<Item = &QuantumEnd> {
        let count = self.recent_end_count;
        self.recent_ends.iter().flat_map(move |ends| {
            (count.saturating_sub(RECENT_ENDS)..count).map(|index| &ends[index % RECENT_ENDS])
        })
    }

    /// A wait can only complete once the worker has returned the registers.
    pub(crate) fn wait_deadline(&self) -> Option<u64> {
        match &self.status {
            ThreadStatus::Waiting(wait) if self.suspend_count == 0 && !self.running() => {
                wait.deadline
            }
            _ => None,
        }
    }

    pub fn runnable(&self) -> bool {
        self.suspend_count == 0
            && match &self.status {
                ThreadStatus::Ready => true,
                ThreadStatus::PendingLoad(ready) => ready.load(Ordering::Acquire),
                _ => false,
            }
    }

    pub fn running(&self) -> bool {
        self.running_affinity.is_some()
    }

    pub(crate) fn start_on_worker(&mut self) {
        debug_assert!(!self.running());
        self.running_affinity = Some(self.affinity);
        self.deferred_peers.clear();
    }

    pub(crate) fn active_affinity(&self) -> u32 {
        self.running_affinity.unwrap_or(self.affinity)
    }

    /// The scheduler assigns the lowest processor in the mask, defaulting to zero.
    fn processor_for(mask: u32) -> u32 {
        if mask == 0 {
            0
        } else {
            mask.trailing_zeros()
        }
    }

    pub fn processor(&self) -> u32 {
        Self::processor_for(self.active_affinity())
    }

    fn publish_processor(&self, memory: &mut GuestMemory, mask: u32) -> Result<(), MemoryFault> {
        memory.write_u8(
            self.block.pcr + super::layout::pcr::PROCESSOR_NUMBER,
            Self::processor_for(mask) as u8,
        )
    }

    /// A request against a live thread takes effect when that worker gives
    /// the registers back. Subsequent requests still see the latest mask.
    pub(crate) fn set_affinity(
        &mut self,
        memory: &mut GuestMemory,
        mask: u32,
    ) -> Result<u32, MemoryFault> {
        if !self.running() {
            self.publish_processor(memory, mask)?;
        }
        Ok(std::mem::replace(&mut self.affinity, mask))
    }

    /// Return true if a different processor now needs to consider this thread.
    pub(crate) fn return_from_worker(
        &mut self,
        memory: &mut GuestMemory,
    ) -> Result<bool, MemoryFault> {
        let previous = self.running_affinity.take().expect("worker owns registers");
        if previous == self.affinity || Self::processor_for(previous) == self.processor() {
            return Ok(false);
        }
        self.publish_processor(memory, self.affinity)?;
        Ok(true)
    }

    /// Whether host worker `worker` of `workers` runs it: its processor's worker (processors
    /// share workers when there are fewer)
    pub fn runs_on(&self, worker: usize, workers: usize) -> bool {
        self.processor() as usize % workers == worker
    }
}

/// A sleeping worker keeps local deadlines while sharing global checks.
/// A peer may have become runnable since its last check (for example, the
/// hold placed by another thread after the peer fell asleep has expired).
#[derive(Default)]
pub(crate) struct IdlePlan {
    pub global: Option<u64>,
    pub local: Option<u64>,
    pub ready: u32,
}

#[derive(Default)]
pub struct Scheduler {
    pub(crate) issue: issue::Issue,
    pub(crate) sync_stats: super::sync_stats::SyncStats,
    pub(crate) ports: Ports,
    pub(crate) swaps: swap::Swaps,
    pub threads: Vec<GuestThread>,
    /// Finished waits by (thread id, return address, its caller): count and total FILETIME ticks — where
    /// threads spend their time when they are not running (reports)
    pub wait_profile: frey_gpu::fast_hash::FastMap<(u32, u32, u32), WaitTotals>,
    /// Report: the last waits of `LONG_WAIT_TICKS`..`LONG_WAIT_TICKS_MAX` (a frame's stall is
    /// one of them): thread, call, caller, ticks, NTSTATUS, end (system time)
    pub long_waits: std::collections::VecDeque<(u32, u32, u32, u64, u32, u64)>,
    /// Where the round-robin search starts next
    cursor: usize,
    /// The objects waiting threads wait on (`Contended`)
    pub contended: Contended,
    /// Kernel-only routing for targeted dispatcher signals.
    wait_index: wait_index::WaitIndex,
    /// Scratch for waiters outside the inline slot mask.
    signal_spill: Vec<usize>,
}

/// Objects some thread waits on, and the lock every change of a mutant's state is made under
/// (`evaluate_marking`, `hle::xboxkrnl::sync::release_mutant`, the workers' fast mutant calls
/// in `system::fast_calls`). A mutant not in the set has no waiter: a worker may take or give
/// it back without the kernel's lock (Fable II waits on and releases one mutant ~100000 times
/// a second; through the kernel's lock workers queued for it). A wait that finds its objects
/// unsignaled marks them in the same hold, so a release after that goes through the kernel and
/// wakes it. Completing the last indexed wait removes the mark.
pub type Contended = Arc<std::sync::Mutex<objects::Dispatcher>>;

/// Waits journaled in `Scheduler::long_waits`: 100 ms to 1 s (longer ones are idle threads)
const LONG_WAIT_TICKS: u64 = 1_000_000;
const LONG_WAIT_TICKS_MAX: u64 = 10_000_000;
const LONG_WAITS_KEPT: usize = 48;

/// Waits of one (thread, call, caller), in 100 ns ticks
#[derive(Default, Clone, Copy, Debug)]
pub struct WaitTotals {
    pub count: u64,
    pub ticks: u64,
    pub longest: u64,
    /// Waits that ended by their deadline (STATUS_TIMEOUT), and their ticks
    pub timeouts: u64,
    pub timeout_ticks: u64,
    /// Timed-out waits ended this long after their deadline at most, and those over 10 ms late
    pub late_longest: u64,
    pub late_over_10ms: u64,
}

/// Reads an NT timeout argument (pointer to a LARGE_INTEGER, 0 = infinite) as a deadline.
pub fn deadline(
    memory: &mut GuestMemory,
    pointer: u32,
    now: u64,
) -> Result<Option<u64>, MemoryFault> {
    if pointer == 0 {
        return Ok(None);
    }
    let value = memory.read_u64(pointer)? as i64;
    Ok(Some(deadline_value(value, now)))
}

pub(crate) fn deadline_value(value: i64, now: u64) -> u64 {
    if value < 0 {
        now.saturating_add(value.unsigned_abs())
    } else if value == 0 {
        now
    } else {
        value as u64
    }
}

/// Stand-alone tests only. Guest waits must retain the real dispatcher's owners.
#[cfg(test)]
fn evaluate(
    memory: &mut GuestMemory,
    wait: &Wait,
    thread: u32,
    now: u64,
) -> Result<Option<u32>, MemoryFault> {
    Scheduler::default().evaluate_marking(memory, wait, thread, now)
}

impl Scheduler {
    /// The dispatcher has already marked the objects against fast-path
    /// acquisition. Attach the scheduler slot before dropping the kernel lock.
    pub(crate) fn park(&mut self, index: usize, wait: Wait) {
        for &object in &wait.objects {
            self.wait_index.insert(object, index);
        }
        self.threads[index].status = ThreadStatus::Waiting(wait);
    }

    /// Pending waits hold dispatcher object addresses, independently of handles.
    pub(crate) fn has_waiters(&self, object: u32) -> bool {
        self.contended
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .waiters
            .contains(&object)
    }

    /// Internal waits whose condition was checked by the caller (interrupt
    /// queue or critical section). Register them before returning to HLE.
    pub(crate) fn wait_for_signal(&self, object: u32) -> Wait {
        self.contended
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .waiters
            .insert(object);
        Wait {
            objects: vec![object],
            kind: WaitKind::Any,
            deadline: None,
        }
    }

    /// Mark unsatisfied waits under the same lock as the initial attempt.
    pub(crate) fn evaluate_marking(
        &mut self,
        memory: &mut GuestMemory,
        wait: &Wait,
        thread: u32,
        now: u64,
    ) -> Result<Option<u32>, MemoryFault> {
        let mut contended = self.contended.lock().unwrap_or_else(|p| p.into_inner());
        let result = evaluate_held(memory, wait, thread, now, &mut self.ports, &mut contended)?;
        if result.is_none() {
            contended.waiters.extend(wait.objects.iter().copied());
        }
        Ok(result)
    }
}

fn evaluate_held(
    memory: &mut GuestMemory,
    wait: &Wait,
    thread: u32,
    now: u64,
    ports: &mut Ports,
    dispatcher: &mut objects::Dispatcher,
) -> Result<Option<u32>, MemoryFault> {
    match wait.kind {
        WaitKind::IoCompletion(out) => {
            if let Some(result) = ports.remove(memory, wait.objects[0], thread, out)? {
                return Ok(Some(result));
            }
        }
        WaitKind::Select(sets) => {
            if wait.deadline.is_some_and(|deadline| now >= deadline) {
                for set in sets.into_iter().filter(|&set| set != 0) {
                    memory.write_u32(set, 0)?;
                }
                return Ok(Some(0));
            }
            return Ok(None);
        }
        WaitKind::Xma(number) => return Ok((!memory.xma().wait_while_in_use(number)).then_some(0)),
        WaitKind::Delay => {}
        WaitKind::Any => {
            for (index, &object) in wait.objects.iter().enumerate() {
                let signal = objects::Signal::read(memory, object)?;
                if signal.available(memory, thread)? {
                    let base = dispatcher.acquire_signal(memory, signal, thread)?;
                    return Ok(Some(base + index as u32));
                }
            }
        }
        WaitKind::All => {
            let mut all = true;
            for &object in &wait.objects {
                all &= objects::is_signaled(memory, object, thread)?;
            }
            if all {
                // WaitAll reports abandonment once, without an index, and
                // still acquires every object (WaitForMultipleObjectsEx).
                let mut result = status::WAIT_0;
                for &object in &wait.objects {
                    if dispatcher.acquire(memory, object, thread)? == status::ABANDONED_WAIT_0 {
                        result = status::ABANDONED_WAIT_0;
                    }
                }
                return Ok(Some(result));
            }
        }
    }
    Ok(match wait.deadline {
        Some(deadline) if now >= deadline => Some(if wait.kind == WaitKind::Delay {
            status::SUCCESS
        } else {
            status::TIMEOUT
        }),
        _ => None,
    })
}

impl Scheduler {
    pub fn spawn(&mut self, thread: GuestThread) -> usize {
        let index = self.threads.len();
        // A thread supplied with an existing wait did not go through park.
        // Publish its subscriptions once, before the first targeted signal.
        if let ThreadStatus::Waiting(wait) = &thread.status {
            if thread.satisfied_wait.is_none() && !wait.objects.is_empty() {
                let mut dispatcher = self.contended.lock().unwrap_or_else(|p| p.into_inner());
                for &object in &wait.objects {
                    dispatcher.waiters.insert(object);
                    self.wait_index.insert(object, index);
                }
            }
        }
        self.threads.push(thread);
        index
    }

    pub fn by_kthread(&mut self, kthread: u32) -> Option<&mut GuestThread> {
        self.threads
            .iter_mut()
            .find(|thread| thread.block.kthread == kthread)
    }

    /// Wakes every waiting thread whose wait is now satisfied; the result goes to its r3.
    pub fn wake(&mut self, memory: &mut GuestMemory, now: u64) -> Result<(), MemoryFault> {
        self.wake_held(memory, now, None, WakeCheck::Scheduler)
            .map(|_| ())
    }

    /// Apply `hold` to signalled peers. A full pass also reports the
    /// first remaining deadline while the wait records are already in hand.
    /// A targeted signal can remove waits and never installs an earlier one.
    /// Its caller keeps the previous lower bound.
    pub(crate) fn wake_held(
        &mut self,
        memory: &mut GuestMemory,
        now: u64,
        hold: Option<WakeHold>,
        check: WakeCheck,
    ) -> Result<WakeSummary, MemoryFault> {
        let Some(object) = check.target() else {
            return self.wake_slots(memory, now, hold, check, 0..self.threads.len());
        };
        let mut spill = std::mem::take(&mut self.signal_spill);
        let result = match self.wait_index.snapshot(object, &mut spill) {
            Some(slots) => self.wake_slots(memory, now, hold, check, slots),
            None => Ok(WakeSummary::default()),
        };
        self.signal_spill = spill;
        result
    }

    fn wake_slots(
        &mut self,
        memory: &mut GuestMemory,
        now: u64,
        hold: Option<WakeHold>,
        check: WakeCheck,
        slots: impl Iterator<Item = usize>,
    ) -> Result<WakeSummary, MemoryFault> {
        let mut dispatcher = self.contended.lock().unwrap_or_else(|p| p.into_inner());
        let mut summary = WakeSummary::default();
        for index in slots {
            let thread = &mut self.threads[index];
            let ThreadStatus::Waiting(wait) = &thread.status else {
                continue;
            };
            // Its registers are out on a worker that has not given them back since the wait
            // began (`System::run_parallel`): a result written now would be lost under them.
            // The wait is satisfied now all the same and its result kept for them
            // (`satisfied_wait`)
            if thread.running() && thread.satisfied_wait.is_some() {
                continue;
            }
            debug_assert!(check.target().is_none_or(|obj| wait.objects.contains(&obj)));
            let deadline = wait.deadline;
            if let Some(result) = evaluate_held(
                memory,
                wait,
                thread.block.kthread,
                now,
                &mut self.ports,
                &mut dispatcher,
            )? {
                if thread.nt_single_wait {
                    self.sync_stats.complete(result);
                    thread.nt_single_wait = false;
                }
                // Consume each subscription exactly once, including a result
                // held for a worker that has not returned its registers yet.
                for &object in &wait.objects {
                    if self.wait_index.remove(object, index) {
                        dispatcher.waiters.remove(&object);
                    }
                }
                if let (Some(stats), Some((since, _, caller))) =
                    (&mut thread.wait_stats, thread.waiting_since)
                {
                    stats.complete(caller, || {
                        Completion::capture(memory, wait, since, result, check)
                    });
                }
                if thread.running() {
                    thread.satisfied_wait = Some(result);
                    continue;
                }
                if let Some((since, call, caller)) = thread.waiting_since.take() {
                    let entry = self
                        .wait_profile
                        .entry((thread.block.id, call, caller))
                        .or_default();
                    let ticks = now.saturating_sub(since);
                    if JOURNAL_WAIT_TICKS.contains(&ticks) {
                        let end = frey_gpu::freeze_journal::seconds();
                        let id = thread.block.id;
                        frey_gpu::freeze_journal::note(end - ticks as f64 / 1e7, end, || {
                            let details =
                                Completion::capture(memory, wait, since, result, check).to_string();
                            format!("guest thread {id} waited at {call:08X} (caller {caller:08X}), status {result:X}, {details}")
                        });
                    }
                    if (LONG_WAIT_TICKS..LONG_WAIT_TICKS_MAX).contains(&ticks) {
                        if self.long_waits.len() == LONG_WAITS_KEPT {
                            self.long_waits.pop_front();
                        }
                        self.long_waits.push_back((
                            thread.block.id,
                            call,
                            caller,
                            ticks,
                            result,
                            now,
                        ));
                    }
                    entry.count += 1;
                    entry.ticks += ticks;
                    entry.longest = entry.longest.max(ticks);
                    // Waits on objects that ended by their deadline: a wake-up never came
                    if result == status::TIMEOUT {
                        entry.timeouts += 1;
                        entry.timeout_ticks += ticks;
                        let late = now.saturating_sub(deadline.unwrap_or(now));
                        entry.late_longest = entry.late_longest.max(late);
                        entry.late_over_10ms += u64::from(late > 100_000);
                    }
                }
                // A sweep can discover an expired wait during an unrelated
                // guest call. Delay and offline select return success on expiry.
                // For object waits a real signal wins even at the deadline.
                let expired = result == status::TIMEOUT
                    || matches!(wait.kind, WaitKind::Delay | WaitKind::Select(_));
                thread.state.gpr[3] = result as u64;
                thread.status = ThreadStatus::Ready;
                thread.held_for = hold.filter(|hold| !expired && hold.waker != index);
                if let Some(hold) = thread.held_for {
                    self.threads[hold.waker].deferred_peers.insert(index);
                } else {
                    summary.immediate = true;
                }
            } else if let Some(time) = thread.wait_deadline() {
                summary.next_deadline = Some(time.min(summary.next_deadline.unwrap_or(u64::MAX)));
            }
        }
        Ok(summary)
    }

    /// Threads that could run now
    pub fn runnable_count(&self) -> usize {
        self.threads
            .iter()
            .filter(|thread| thread.runnable())
            .count()
    }

    /// The next runnable thread after the previous one, round-robin; threads backing off
    /// (`backoff_until` after `now`) wait until their deadline when no other can run.
    pub fn next_runnable(&mut self, now: u64) -> Option<usize> {
        let count = self.threads.len();
        let order = |cursor: usize| (0..count).map(move |offset| (cursor + offset) % count);
        let found = order(self.cursor).find(|&index| {
            let thread = &self.threads[index];
            thread.runnable() && thread.backoff_until <= now && self.eligible_at(thread) <= now
        })?;
        self.cursor = (found + 1) % count;
        Some(found)
    }

    /// Next time a ready thread can run in the serial scheduler. Poll deadlines
    /// are hard gates; ordinary spin backoffs remain short, bounded hints.
    pub(crate) fn earliest_serial_ready(&self, now: u64) -> Option<u64> {
        self.threads
            .iter()
            .filter(|thread| thread.runnable())
            .map(|thread| thread.backoff_until.max(self.eligible_at(thread)))
            .filter(|&deadline| deadline > now)
            .min()
    }

    /// The next thread host worker `worker` of `workers` may run (`GuestThread::runs_on`) that
    /// no worker runs now: one of the highest priority among them, round-robin from `cursor`
    /// (the worker's own) among equals; spinning threads in backoff only when nothing else is
    /// ready. Threads of a lower priority run only when no higher one of the processor can
    /// (NT's rule, docs/reference/scheduling).
    pub fn next_runnable_for(
        &self,
        now: u64,
        worker: usize,
        workers: usize,
        cursor: &mut usize,
    ) -> Option<usize> {
        self.pick_for(now, worker, workers, cursor)
            .map(|(index, _)| index)
    }

    /// Select the next thread and whether to slice its quantum in one scan.
    /// A higher-priority thread may preempt as soon as it becomes runnable,
    /// even if it is currently suspended, sleeping or backing off.
    #[inline]
    pub(crate) fn pick_for(
        &self,
        now: u64,
        worker: usize,
        workers: usize,
        cursor: &mut usize,
    ) -> Option<(usize, bool)> {
        self.pick_except(now, worker, workers, cursor, None)
    }

    /// A confirmed fence waiter may donate its current turn. Keep it in
    /// the preemption calculation so it can resume as soon as the GPU writes.
    pub(crate) fn pick_except(
        &self,
        now: u64,
        worker: usize,
        workers: usize,
        cursor: &mut usize,
        skip: Option<usize>,
    ) -> Option<(usize, bool)> {
        let count = self.threads.len();
        if count == 0 {
            return None;
        }
        let start = *cursor % count;
        let mut best = None;
        let mut highest = i32::MIN;
        for (index, thread) in self.threads.iter().enumerate() {
            if matches!(thread.status, ThreadStatus::Exited(_)) || !thread.runs_on(worker, workers)
            {
                continue;
            }
            highest = highest.max(thread.priority);
            if skip != Some(index)
                && thread.runnable()
                && !thread.running()
                && self.eligible_at(thread) <= now
                && !self.held(index, now)
            {
                // In a tie prefer the first candidate at or after the cursor,
                // wrapping only if the tied candidates all precede it.
                let rank = (thread.backoff_until <= now, thread.priority, index >= start);
                if best.is_none_or(|(_, previous)| rank > previous) {
                    best = Some((index, rank));
                }
            }
        }
        let (found, (_, priority, _)) = best?;
        *cursor = if found + 1 == count { 0 } else { found + 1 };
        Some((found, highest > priority))
    }

    /// A voluntary backoff permits an early probe. Input deadlines and
    /// waker holds do not, so their owners cannot use this turn yet.
    pub(crate) fn has_ready_peer(
        &self,
        index: usize,
        worker: usize,
        workers: usize,
        now: u64,
    ) -> bool {
        self.threads.iter().enumerate().any(|(i, other)| {
            i != index
                && other.runs_on(worker, workers)
                && other.runnable()
                && !other.running()
                && self.eligible_at(other) <= now
                && !self.held(i, now)
        })
    }

    /// When `thread` may run: its own poll deadline and its processor's throughput (`issue`)
    pub(crate) fn eligible_at(&self, thread: &GuestThread) -> u64 {
        thread
            .poll_until
            .max(self.issue.deadline(thread.processor()))
    }

    /// Whether another thread of thread `index`'s worker has a higher priority and has not
    /// exited: such a thread takes the processor as soon as it is ready, so `index` runs in
    /// slices that look for it (`parallel::PREEMPTION_SLICE`)
    pub fn outranked(&self, index: usize, workers: usize) -> bool {
        let thread = &self.threads[index];
        let worker = thread.processor() as usize % workers;
        self.threads.iter().any(|other| {
            other.priority > thread.priority
                && other.runs_on(worker, workers)
                && !matches!(other.status, ThreadStatus::Exited(_))
        })
    }

    /// Sleeping workers needing a pick, and running workers needing preemption.
    /// The caller can exclude work already covered by an armed timer or
    /// fence. Test each candidate separately so a peer can always interrupt.
    /// Scan once under the kernel lock. Several processors can share a worker.
    /// Immediate preemption matters for FC3: an audio buffer can expire before the
    /// current quantum ends (0.7 ms from wake versus a 3.3 ms quantum).
    pub(crate) fn worker_masks<const N: usize>(
        &self,
        now: u64,
        covered: impl Fn(usize, usize, &GuestThread) -> bool,
    ) -> (u32, u32) {
        let mut busy = 0;
        let mut wake = 0;
        let mut running = [i32::MAX; N];
        let mut ready = [i32::MIN; N];
        for (index, thread) in self.threads.iter().enumerate() {
            if !thread.running() && !thread.runnable() {
                continue;
            }
            let worker = thread.processor() as usize % N;
            if thread.running() {
                busy |= 1 << worker;
                running[worker] = running[worker].min(thread.priority);
            } else if !self.held(index, now)
                && (thread.backoff_until <= now || thread.tick_wait.is_some())
            {
                if covered(worker, index, thread) {
                    continue;
                }
                wake |= 1 << worker;
                if self.eligible_at(thread) <= now && thread.backoff_until <= now {
                    ready[worker] = ready[worker].max(thread.priority);
                }
            }
        }
        let mut preempt = 0;
        for worker in 0..N {
            preempt |= u32::from(ready[worker] > running[worker]) << worker;
        }
        // A running worker owns its registers until it picks under this
        // lock again. It checks preemption separately at slice boundaries.
        (wake & !busy, preempt)
    }

    /// Whether thread `index` still waits for its waker's quantum to end (`WakeHold`)
    pub fn held(&self, index: usize, now: u64) -> bool {
        self.hold_deadline(&self.threads[index], now).is_some()
    }

    fn hold_deadline(&self, thread: &GuestThread, now: u64) -> Option<u64> {
        let hold = thread.held_for?;
        (now < hold.until && self.threads[hold.waker].quanta == hold.quanta).then_some(hold.until)
    }

    /// Check waiting threads, holds and polls in one scan. A timed poll
    /// must not wake a peer before its own deadline.
    pub(crate) fn idle_plan(&self, worker: usize, workers: usize, now: u64) -> IdlePlan {
        self.idle_plan_for(worker, workers, now, |owner, _, _| owner != worker)
    }

    /// Keep the identity of each eligible thread until the caller has checked
    /// whether its worker needs a wake. Filtering the final mask loses peers
    /// that share a worker with a runnable fence waiter.
    pub(crate) fn idle_plan_for(
        &self,
        worker: usize,
        workers: usize,
        now: u64,
        needs_wake: impl Fn(usize, usize, &GuestThread) -> bool,
    ) -> IdlePlan {
        let mut plan = IdlePlan::default();
        for (index, thread) in self.threads.iter().enumerate() {
            if !thread.runnable() {
                if let Some(time) = thread.wait_deadline() {
                    plan.global = Some(time.min(plan.global.unwrap_or(u64::MAX)));
                }
                continue;
            }
            let owner = thread.processor() as usize % workers;
            let hold = self.hold_deadline(thread, now);
            let eligible = self.eligible_at(thread);
            if owner == worker {
                let poll = (!thread.running() && eligible > now).then_some(eligible);
                // The end of a hold does not bring new instructions
                let hold = hold.map(|until| until.max(self.issue.deadline(thread.processor())));
                plan.local = plan.local.into_iter().chain(hold).chain(poll).min();
            }
            if !thread.running()
                && hold.is_none()
                && eligible <= now
                && plan.ready & (1 << owner) == 0
                && needs_wake(owner, index, thread)
            {
                plan.ready |= 1 << owner;
            }
        }
        plan
    }

    pub fn idle_deadline(&self, worker: usize, workers: usize, now: u64) -> Option<u64> {
        let plan = self.idle_plan(worker, workers, now);
        plan.global.into_iter().chain(plan.local).min()
    }

    /// Recheck live state: a peer may have changed affinity, been suspended,
    /// waited again or left its slot since the original signal.
    fn held_peers(&self, waker: usize, ended: u64) -> impl Iterator<Item = &GuestThread> {
        self.threads[waker]
            .deferred_peers
            .iter()
            .map(|index| &self.threads[index])
            .filter(move |peer| {
                peer.runnable()
                    && peer
                        .held_for
                        .is_some_and(|hold| hold.waker == waker && hold.quanta == ended)
            })
    }

    /// Only workers with waiters released by this specific quantum.
    pub(crate) fn released_workers<const N: usize>(&self, waker: usize, ended: u64) -> u32 {
        if self.threads[waker].deferred_peers.is_empty() {
            return 0;
        }
        self.held_peers(waker, ended)
            .filter(|t| !t.running())
            .fold(0, |mask, t| mask | (1 << (t.processor() as usize % N)))
    }

    pub fn held_for_quantum(&self, waker: usize, ended: u64) -> bool {
        self.held_peers(waker, ended).next().is_some()
    }

    pub fn earliest_deadline(&self) -> Option<u64> {
        self.threads
            .iter()
            .filter_map(GuestThread::wait_deadline)
            .min()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::objects::{initialize, ObjectType};

    const A: u32 = 0xA000_1000;
    const B: u32 = 0xA000_1100;
    const THREAD: u32 = 0xA000_2000;

    fn wait(kind: WaitKind, deadline: Option<u64>) -> Wait {
        Wait {
            objects: vec![A, B],
            kind,
            deadline,
        }
    }

    #[test]
    fn device_waits_complete_only_on_their_own_condition() {
        let mut memory = GuestMemory::new();
        memory.write_u32(A, 1).unwrap();
        let select = Wait {
            objects: vec![],
            kind: WaitKind::Select([A, 0, 0]),
            deadline: Some(42),
        };
        assert_eq!(evaluate(&mut memory, &select, THREAD, 41).unwrap(), None);
        assert_eq!(memory.read_u32(A).unwrap(), 1);
        assert_eq!(evaluate(&mut memory, &select, THREAD, 42).unwrap(), Some(0));
        assert_eq!(memory.read_u32(A).unwrap(), 0);
        let xma = |n| Wait {
            objects: vec![],
            kind: WaitKind::Xma(n),
            deadline: None,
        };
        memory.xma().enable(2);
        assert!(memory.xma().begin(2));
        memory.xma().disable(2);
        assert_eq!(evaluate(&mut memory, &xma(2), THREAD, 42).unwrap(), None);
        assert_eq!(evaluate(&mut memory, &xma(1), THREAD, 42).unwrap(), Some(0));
        memory.xma().end();
        assert_eq!(evaluate(&mut memory, &xma(2), THREAD, 42).unwrap(), Some(0));
    }

    #[test]
    fn wait_any_returns_the_signaled_index() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, A, ObjectType::SynchronizationEvent, 0).unwrap();
        initialize(&mut memory, B, ObjectType::SynchronizationEvent, 1).unwrap();
        let result = evaluate(&mut memory, &wait(WaitKind::Any, None), THREAD, 0).unwrap();
        assert_eq!(result, Some(status::WAIT_0 + 1));
        // The synchronization event was consumed
        assert_eq!(
            evaluate(&mut memory, &wait(WaitKind::Any, None), THREAD, 0).unwrap(),
            None
        );
    }

    #[test]
    fn abandoned_mutants_report_the_index_only_for_wait_any() {
        for kind in [WaitKind::Any, WaitKind::All] {
            let mut scheduler = Scheduler::default();
            let mut memory = GuestMemory::new();
            initialize(&mut memory, A, ObjectType::SynchronizationEvent, 0).unwrap();
            initialize(&mut memory, B, ObjectType::Mutant, 1).unwrap();
            {
                let mut dispatcher = scheduler.contended.lock().unwrap();
                dispatcher.acquire(&mut memory, B, THREAD).unwrap();
                dispatcher.abandon_thread(&mut memory, THREAD).unwrap();
            }
            let next = THREAD + 0x100;
            let all = kind == WaitKind::All;
            let wait = wait(kind, Some(0));
            if all {
                // A timed out WaitAll must leave the abandonment pending.
                assert_eq!(
                    scheduler
                        .evaluate_marking(&mut memory, &wait, next, 0)
                        .unwrap(),
                    Some(status::TIMEOUT)
                );
                objects::set_signal_state(&mut memory, A, 1).unwrap();
            }
            let result = scheduler
                .evaluate_marking(&mut memory, &wait, next, 0)
                .unwrap()
                .unwrap();
            assert_eq!(result, status::ABANDONED_WAIT_0 + u32::from(!all));
            assert_eq!(objects::signal_state(&mut memory, A).unwrap(), 0);
            assert_eq!(objects::signal_state(&mut memory, B).unwrap(), 0);
            assert_eq!(memory.read_u32(B + objects::MUTANT_OWNER).unwrap(), next);
            if !all {
                let trace =
                    Completion::capture(&mut memory, &wait, 0, result, WakeCheck::Scheduler);
                assert!(trace.to_string().contains("Mutant A0001100 (index 1)"));
            }
        }
    }

    #[test]
    fn wait_trace_identifies_the_selected_object_and_matching_file_completion() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, A, ObjectType::NotificationEvent, 0).unwrap();
        initialize(&mut memory, B, ObjectType::SynchronizationEvent, 1).unwrap();
        let wait = wait(WaitKind::Any, Some(2_000_000));
        let check = WakeCheck::FileCompletion {
            thread: 19,
            site: 0x1000,
            caller: 0x2000,
            event: Some(B),
        };
        let result = evaluate(&mut memory, &wait, THREAD, 0).unwrap().unwrap();
        let trace = Completion::capture(&mut memory, &wait, 0, result, check).to_string();
        assert!(trace.contains("SynchronizationEvent A0001100 (index 1)"));
        assert!(trace.contains("deadline 200.0 ms from entry"));
        assert!(trace.contains("matching file completion by guest thread 19"));
        assert_eq!(objects::signal_state(&mut memory, B).unwrap(), 0);

        let timeout =
            Completion::capture(&mut memory, &wait, 0, status::TIMEOUT, check).to_string();
        assert!(timeout.contains("deadline expired"));
        assert!(timeout.contains("check after file completion"));
        let unrelated = WakeCheck::GuestCall {
            thread: 21,
            site: 0x3000,
            caller: 0x4000,
            event: Some(A),
        };
        let trace = Completion::capture(&mut memory, &wait, 0, result, unrelated).to_string();
        assert!(trace.contains("check after guest thread 21 call 00003000"));
    }

    #[test]
    fn wait_all_needs_every_object() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, A, ObjectType::NotificationEvent, 1).unwrap();
        initialize(&mut memory, B, ObjectType::NotificationEvent, 0).unwrap();
        assert_eq!(
            evaluate(&mut memory, &wait(WaitKind::All, None), THREAD, 0).unwrap(),
            None
        );
        objects::set_signal_state(&mut memory, B, 1).unwrap();
        assert_eq!(
            evaluate(&mut memory, &wait(WaitKind::All, None), THREAD, 0).unwrap(),
            Some(status::WAIT_0)
        );
    }

    #[test]
    fn deadlines_time_out_and_delays_succeed() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, A, ObjectType::NotificationEvent, 0).unwrap();
        initialize(&mut memory, B, ObjectType::NotificationEvent, 0).unwrap();
        assert_eq!(
            evaluate(&mut memory, &wait(WaitKind::Any, Some(10)), THREAD, 5).unwrap(),
            None
        );
        assert_eq!(
            evaluate(&mut memory, &wait(WaitKind::Any, Some(10)), THREAD, 10).unwrap(),
            Some(status::TIMEOUT)
        );
        let delay = Wait {
            objects: vec![],
            kind: WaitKind::Delay,
            deadline: Some(3),
        };
        assert_eq!(
            evaluate(&mut memory, &delay, THREAD, 3).unwrap(),
            Some(status::SUCCESS)
        );
    }

    #[test]
    fn timeouts_are_relative_when_negative() {
        let mut memory = GuestMemory::new();
        memory.write_u64(A, (-100i64) as u64).unwrap();
        assert_eq!(deadline(&mut memory, A, 1000).unwrap(), Some(1100));
        assert_eq!(deadline(&mut memory, 0, 1000).unwrap(), None);
    }

    fn blank_thread() -> GuestThread {
        GuestThread {
            block: ThreadBlock {
                kthread: 0x9F00_0000,
                pcr: 0x9F00_1000,
                stack_base: 0x7001_0000,
                stack_limit: 0x7000_0000,
                tls_data: 0,
                id: 1,
            },
            handle: 1,
            state: Box::default(),
            status: ThreadStatus::Ready,
            suspend_count: 0,
            priority: 0,
            affinity: 1,
            disable_boost: false,
            waiting_since: None,
            nt_single_wait: false,
            wait_stats: None,
            backoff_until: 0,
            delay_probe: Default::default(),
            tick_wait: None,
            observe_resume: false,
            poll_until: 0,
            input_polls: Default::default(),
            quanta: 0,
            deferred_peers: Default::default(),
            held_for: None,
            recent_ends: None,
            recent_end_count: 0,
            running_affinity: None,
            satisfied_wait: None,
        }
    }

    #[test]
    fn optional_stall_reports_keep_the_most_recent_quanta() {
        let mut thread = blank_thread();
        thread.note_end(QuantumEnd::default());
        assert_eq!(thread.recent_ends().count(), 0);
        thread.recent_ends = Some(Box::default());
        for pc in 0..RECENT_ENDS as u32 + 2 {
            thread.note_end(QuantumEnd {
                pc,
                ..Default::default()
            });
        }
        assert!(thread
            .recent_ends()
            .map(|end| end.pc)
            .eq(2..RECENT_ENDS as u32 + 2));
    }

    #[test]
    fn due_waits_follow_suspension_and_worker_return() {
        let mut scheduler = Scheduler::default();
        for deadline in [None, Some(40), Some(10)] {
            let mut thread = blank_thread();
            thread.status = ThreadStatus::Waiting(wait(WaitKind::Any, deadline));
            scheduler.spawn(thread);
        }
        assert_eq!(scheduler.earliest_deadline(), Some(10));
        scheduler.threads[2].suspend_count = 1;
        assert_eq!(scheduler.earliest_deadline(), Some(40));
        scheduler.threads[2].suspend_count = 0;
        assert_eq!(scheduler.earliest_deadline(), Some(10));
        scheduler.threads[2].start_on_worker();
        assert_eq!(scheduler.earliest_deadline(), Some(40));
        scheduler.threads[2]
            .return_from_worker(&mut GuestMemory::new())
            .unwrap();
        assert_eq!(scheduler.earliest_deadline(), Some(10));
    }

    #[test]
    fn a_completed_load_after_selection_preserves_priority_and_rotation() {
        let mut scheduler = Scheduler::default();
        let ready = Arc::new(AtomicBool::new(false));
        for _ in 0..4 {
            scheduler.spawn(blank_thread());
        }
        scheduler.threads[1].status = ThreadStatus::PendingLoad(ready.clone());
        scheduler.threads[1].priority = 5;
        scheduler.threads[3].suspend_count = 1;
        let mut cursor = 1;
        assert_eq!(scheduler.pick_for(0, 0, 2, &mut cursor), Some((2, true)));
        // Completion can race the scan. A waiting higher-priority thread must
        // still cause slicing, and the next selection must see the completion.
        scheduler.threads[2].start_on_worker();
        ready.store(true, Ordering::Release);
        assert_eq!(scheduler.worker_masks::<2>(0, |_, _, _| false), (0, 1));
        scheduler.threads[2]
            .return_from_worker(&mut GuestMemory::new())
            .unwrap();
        assert_eq!(scheduler.pick_for(0, 0, 2, &mut cursor), Some((1, false)));
        scheduler.threads[1].priority = 0;
        assert_eq!(scheduler.pick_for(0, 0, 2, &mut cursor), Some((2, false)));
        assert_eq!(scheduler.pick_for(0, 0, 2, &mut cursor), Some((0, false)));
        scheduler.threads[0].priority = 1;
        assert_eq!(scheduler.pick_for(0, 0, 2, &mut cursor), Some((0, false)));
    }

    #[test]
    fn io_completion_wakes_one_worker_and_leaves_timeout_outputs_untouched() {
        use crate::kernel::io_completion::Packet;
        let mut memory = GuestMemory::new();
        let mut scheduler = Scheduler::default();
        initialize(&mut memory, A, ObjectType::Queue, 0).unwrap();
        scheduler.ports.create(A, 1);
        for i in 0..2 {
            let mut worker = blank_thread();
            worker.block.kthread = THREAD + i * 0x100;
            let block = B + i * 16;
            memory.write_u32(block, 0xdeadbeef).unwrap();
            worker.status = ThreadStatus::Waiting(Wait {
                objects: vec![A],
                kind: WaitKind::IoCompletion(Outputs {
                    key: 0,
                    context: 0,
                    io_status: block,
                }),
                deadline: Some(50),
            });
            scheduler.spawn(worker);
        }
        scheduler.wake(&mut memory, 1).unwrap();
        assert_eq!(scheduler.runnable_count(), 0);
        let packet = Packet {
            key: 0,
            context: 0,
            status: status::SUCCESS,
            information: 32,
        };
        scheduler.ports.post(&mut memory, A, packet).unwrap();
        scheduler.ports.post(&mut memory, A, packet).unwrap();
        scheduler.wake(&mut memory, 20).unwrap();
        assert_eq!(scheduler.runnable_count(), 1);
        assert_eq!(memory.read_u64(B).unwrap(), 32);
        scheduler.wake(&mut memory, 50).unwrap();
        assert_eq!(
            scheduler.threads[1].state.gpr[3],
            u64::from(status::TIMEOUT)
        );
        assert_eq!(memory.read_u32(B + 16).unwrap(), 0xdeadbeef);
        assert_eq!(objects::signal_state(&mut memory, A).unwrap(), 1);
    }

    #[test]
    fn section_handoff_does_not_claim_unrelated_wakes_or_skip_them() {
        let mut memory = GuestMemory::new();
        let mut scheduler = Scheduler::default();
        for object in [A, B] {
            initialize(&mut memory, object, ObjectType::SynchronizationEvent, 1).unwrap();
            let mut waiter = blank_thread();
            waiter.status = ThreadStatus::Waiting(Wait {
                objects: vec![object],
                kind: WaitKind::Any,
                deadline: None,
            });
            scheduler.spawn(waiter);
        }
        let check = WakeCheck::SectionReleased {
            thread: 2,
            caller: 0x1234,
            section: A,
        };
        scheduler.wake_held(&mut memory, 0, None, check).unwrap();
        assert!(scheduler.threads.iter().all(GuestThread::runnable));
        assert!(check
            .describe(Some(A))
            .contains("critical section released by guest thread 2"));
        assert!(check.describe(Some(B)).starts_with("check after"));
        assert!(check.describe(None).starts_with("check after"));
    }

    #[test]
    fn short_wait_keeps_its_waker_until_dispatch_even_for_an_early_signal() {
        for running in [false, true] {
            let mut memory = GuestMemory::new();
            initialize(&mut memory, A, ObjectType::SynchronizationEvent, 1).unwrap();
            let mut scheduler = Scheduler::default();
            let mut waiter = blank_thread();
            waiter.running_affinity = running.then_some(waiter.affinity);
            waiter.status = ThreadStatus::Waiting(Wait {
                objects: vec![A],
                kind: WaitKind::Any,
                deadline: Some(300_000),
            });
            waiter.waiting_since = Some((0, 0x1000, 0x2000));
            let mut stats = WaitStats::default();
            stats.begin();
            waiter.wait_stats = Some(Box::new(stats));
            scheduler.spawn(waiter);
            let check = WakeCheck::GuestCall {
                thread: 18,
                site: 0x3000,
                caller: 0x4000,
                event: Some(A),
            };
            scheduler
                .wake_held(&mut memory, 230_000, None, check)
                .unwrap();
            scheduler.wake(&mut memory, 240_000).unwrap();
            // The object can be reused before the next swap.
            initialize(&mut memory, A, ObjectType::Semaphore, 0).unwrap();
            let thread = &mut scheduler.threads[0];
            thread.dispatched();
            let trace = thread.wait_stats.as_ref().unwrap().to_string();
            assert!(trace.contains("1 completed waits"));
            assert!(trace.contains("caller 00002000, status 0, SynchronizationEvent"));
            assert!(trace.contains("matching event set by guest thread 18"));
            assert!(trace.contains("satisfied to dispatch"));
        }
    }

    #[test]
    fn only_a_clear_single_event_or_semaphore_can_skip_the_return_sweep() {
        let mut memory = GuestMemory::new();
        let mut wait = Wait {
            objects: vec![A],
            kind: WaitKind::Any,
            deadline: Some(100),
        };
        for kind in [
            ObjectType::NotificationEvent,
            ObjectType::SynchronizationEvent,
            ObjectType::Semaphore,
        ] {
            initialize(&mut memory, A, kind, 0).unwrap();
            assert!(wait.still_clear(&memory));
            objects::set_signal_state(&mut memory, A, 1).unwrap();
            assert!(!wait.still_clear(&memory));
        }
        for kind in [
            ObjectType::Mutant,
            ObjectType::Thread,
            ObjectType::SynchronizationTimer,
        ] {
            initialize(&mut memory, A, kind, 0).unwrap();
            assert!(!wait.still_clear(&memory));
        }
        initialize(&mut memory, A, ObjectType::SynchronizationEvent, 0).unwrap();
        wait.objects.push(B);
        assert!(!wait.still_clear(&memory));
        wait.objects.pop();
        wait.kind = WaitKind::All;
        assert!(!wait.still_clear(&memory));
        wait.kind = WaitKind::Any;
        wait.objects[0] = u32::MAX;
        assert!(!wait.still_clear(&memory));
    }

    #[test]
    fn internal_and_guest_waits_are_marked_before_parking_and_clear_on_wake() {
        let mut memory = GuestMemory::new();
        let mut scheduler = Scheduler::default();
        for event in [A, B] {
            initialize(&mut memory, event, ObjectType::SynchronizationEvent, 0).unwrap();
        }
        let internal = scheduler.wait_for_signal(A);
        let guest = Wait {
            objects: vec![B],
            kind: WaitKind::Any,
            deadline: None,
        };
        assert_eq!(
            scheduler
                .evaluate_marking(&mut memory, &guest, THREAD, 0)
                .unwrap(),
            None
        );
        {
            let marked = scheduler.contended.lock().unwrap();
            assert!(marked.waiters.contains(&A) && marked.waiters.contains(&B));
        }
        for wait in [internal, guest] {
            let mut thread = blank_thread();
            thread.status = ThreadStatus::Waiting(wait);
            scheduler.spawn(thread);
        }
        for event in [A, B] {
            objects::set_signal_state(&mut memory, event, 1).unwrap();
        }
        scheduler.wake(&mut memory, 1).unwrap();
        assert_eq!(scheduler.runnable_count(), 2);
        assert!(scheduler.contended.lock().unwrap().waiters.is_empty());
    }

    #[test]
    fn targeted_waits_keep_slot_order_across_wait_all_timeout_and_early_signal() {
        let mut memory = GuestMemory::new();
        let mut scheduler = Scheduler::default();
        for object in [A, B] {
            initialize(&mut memory, object, ObjectType::SynchronizationEvent, 0).unwrap();
        }
        let signal = |scheduler: &mut Scheduler, memory: &mut GuestMemory, object| {
            objects::set_signal_state(memory, object, 1).unwrap();
            let check = WakeCheck::GuestCall {
                thread: 1,
                site: 0,
                caller: 0,
                event: Some(object),
            };
            scheduler.wake_held(memory, 1, None, check).unwrap();
        };
        for _ in 0..4 {
            scheduler.spawn(blank_thread());
        }
        for (index, request) in [
            (
                3,
                Wait {
                    objects: vec![B],
                    kind: WaitKind::Any,
                    deadline: Some(50),
                },
            ),
            (
                2,
                Wait {
                    objects: vec![A],
                    kind: WaitKind::Any,
                    deadline: None,
                },
            ),
            (1, wait(WaitKind::Any, None)),
            (0, wait(WaitKind::All, None)),
        ] {
            assert_eq!(
                scheduler
                    .evaluate_marking(&mut memory, &request, THREAD, 0)
                    .unwrap(),
                None
            );
            scheduler.park(index, request);
        }
        scheduler.threads[1].start_on_worker();
        signal(&mut scheduler, &mut memory, A);
        // WaitAll cannot consume A alone. The lower slot consumes the signal
        // although it subscribed later and its registers are still out.
        assert_eq!(scheduler.threads[1].satisfied_wait, Some(status::WAIT_0));
        assert!(!scheduler.threads[2].runnable());
        assert!(scheduler.wait_index.waiters(A).eq([0, 2]));
        assert!(scheduler.wait_index.waiters(B).eq([0, 3]));
        signal(&mut scheduler, &mut memory, A);
        assert!(scheduler.threads[2].runnable());
        assert!(scheduler.has_waiters(A));
        assert_eq!(
            scheduler
                .wake_held(&mut memory, 2, None, WakeCheck::Scheduler)
                .unwrap()
                .next_deadline,
            Some(50)
        );
        scheduler.wake(&mut memory, 50).unwrap();
        assert_eq!(
            scheduler.threads[3].state.gpr[3],
            u64::from(status::TIMEOUT)
        );
        assert!(scheduler.has_waiters(B));
        signal(&mut scheduler, &mut memory, B);
        assert!(!scheduler.threads[0].runnable());
        signal(&mut scheduler, &mut memory, A);
        assert!(scheduler.threads[0].runnable());
        assert!(scheduler.wait_index.is_empty());
        assert!(scheduler.contended.lock().unwrap().waiters.is_empty());
    }

    #[test]
    fn targeted_signals_cover_initial_and_later_waits_but_never_sweep_timers() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, A, ObjectType::NotificationEvent, 1).unwrap();
        let mut scheduler = Scheduler::default();
        let timer = scheduler.spawn(blank_thread());
        scheduler.park(timer, Wait::delay(1));
        let check = WakeCheck::GuestCall {
            thread: 1,
            site: 0,
            caller: 0,
            event: Some(A),
        };
        scheduler.wake_held(&mut memory, 2, None, check).unwrap();
        assert!(!scheduler.threads[timer].runnable());

        let mut initial = blank_thread();
        initial.status = ThreadStatus::Waiting(Wait {
            objects: vec![A],
            kind: WaitKind::Any,
            deadline: None,
        });
        let first = scheduler.spawn(initial);
        assert!(scheduler.has_waiters(A));
        let second = scheduler.spawn(blank_thread());
        scheduler.park(second, scheduler.wait_for_signal(A));
        assert!(scheduler.wait_index.waiters(A).eq([first, second]));
        scheduler.wake_held(&mut memory, 2, None, check).unwrap();
        assert!(scheduler.threads[first].runnable());
        assert!(scheduler.threads[second].runnable());
        assert!(!scheduler.has_waiters(A));
        assert!(!scheduler.threads[timer].runnable());
        scheduler.wake(&mut memory, 2).unwrap();
        assert!(scheduler.threads[timer].runnable());
    }

    #[test]
    fn notification_event_releases_all_indexed_slots() {
        let mut memory = GuestMemory::new();
        let mut scheduler = Scheduler::default();
        initialize(&mut memory, A, ObjectType::NotificationEvent, 0).unwrap();
        for _ in 0..70 {
            let index = scheduler.spawn(blank_thread());
            let request = scheduler.wait_for_signal(A);
            scheduler.park(index, request);
        }
        objects::set_signal_state(&mut memory, A, 1).unwrap();
        let check = WakeCheck::GuestCall {
            thread: 1,
            site: 0,
            caller: 0,
            event: Some(A),
        };
        let waker = scheduler.spawn(blank_thread());
        let hold = WakeHold {
            waker,
            quanta: 0,
            until: 10,
        };
        scheduler.threads[69].affinity = 1 << 5;
        scheduler
            .wake_held(&mut memory, 1, Some(hold), check)
            .unwrap();
        assert_eq!(scheduler.runnable_count(), 71);
        assert_eq!(scheduler.released_workers::<6>(waker, 0), 1 | (1 << 5));
        scheduler.threads[69].suspend_count = 1;
        assert_eq!(scheduler.released_workers::<6>(waker, 0), 1);
        scheduler.threads[69].suspend_count = 0;
        scheduler.threads[69].affinity = 1 << 4;
        assert_eq!(scheduler.released_workers::<6>(waker, 0), 1 | (1 << 4));
        assert!(scheduler.wait_index.is_empty());
        assert!(!scheduler.has_waiters(A));
    }

    #[test]
    fn early_signal_keeps_another_waiter_on_the_same_event() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, A, ObjectType::SynchronizationEvent, 1).unwrap();
        initialize(&mut memory, B, ObjectType::SynchronizationEvent, 0).unwrap();
        let mut scheduler = Scheduler::default();
        let mut first = blank_thread();
        first.start_on_worker();
        first.status = ThreadStatus::Waiting(wait(WaitKind::Any, None));
        let mut second = blank_thread();
        second.status = ThreadStatus::Waiting(Wait {
            objects: vec![A],
            kind: WaitKind::Any,
            deadline: None,
        });
        scheduler.spawn(first);
        scheduler.spawn(second);

        scheduler.wake(&mut memory, 0).unwrap();
        assert_eq!(scheduler.threads[0].satisfied_wait, Some(status::WAIT_0));
        assert!(!scheduler.threads[1].runnable());
        {
            let set = scheduler.contended.lock().unwrap();
            assert!(set.waiters.contains(&A));
            assert!(!set.waiters.contains(&B));
        }

        objects::set_signal_state(&mut memory, A, 1).unwrap();
        scheduler.wake(&mut memory, 1).unwrap();
        assert!(scheduler.threads[1].runnable());
        assert!(scheduler.contended.lock().unwrap().waiters.is_empty());
    }

    #[test]
    fn a_deferred_peer_is_remembered_only_for_the_waking_quantum() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, A, ObjectType::SynchronizationEvent, 1).unwrap();
        let mut s = Scheduler::default();
        let waker = s.spawn(blank_thread());
        let waiter = s.spawn(blank_thread());
        s.threads[waker].start_on_worker();
        s.park(waiter, s.wait_for_signal(A));
        let hold = WakeHold {
            waker,
            quanta: 0,
            until: 10,
        };
        s.wake_held(&mut memory, 0, Some(hold), WakeCheck::Scheduler)
            .unwrap();
        s.wake(&mut memory, 1).unwrap();
        assert!(s.held_for_quantum(waker, 0));
        s.threads[waiter].suspend_count = 1;
        assert!(!s.held_for_quantum(waker, 0));
        s.threads[waiter].suspend_count = 0;
        s.threads[waker].return_from_worker(&mut memory).unwrap();
        s.threads[waker].quanta += 1;
        assert!(s.held_for_quantum(waker, 0));
        s.threads[waker].start_on_worker();
        assert!(s.threads[waker].deferred_peers.is_empty());
        assert!(!s.held_for_quantum(waker, 1));
    }

    #[test]
    fn idle_deadline_combines_global_waits_with_local_polls_and_holds() {
        let mut s = Scheduler {
            threads: (0..3).map(|_| blank_thread()).collect(),
            ..Default::default()
        };
        s.park(0, wait(WaitKind::Any, Some(40)));
        s.threads[1].affinity = 1 << 3;
        s.threads[1].poll_until = 20;
        s.threads[1].held_for = Some(WakeHold {
            waker: 2,
            quanta: 0,
            until: 30,
        });
        let plan = s.idle_plan(1, 2, 10);
        assert_eq!((plan.global, plan.local), (Some(40), Some(20)));
        let plan = s.idle_plan(0, 2, 10);
        assert_eq!((plan.global, plan.local, plan.ready), (Some(40), None, 0));
        assert_eq!(s.idle_plan(0, 2, 20).ready, 0);
        assert_eq!(s.idle_plan(0, 2, 30).ready, 1 << 1);
        assert_eq!(s.idle_deadline(1, 2, 10), Some(20));
        assert_eq!(s.idle_deadline(1, 2, 20), Some(30));
        assert_eq!(s.idle_deadline(1, 2, 30), Some(40));
        assert_eq!(s.idle_deadline(0, 2, 10), Some(40));
        s.threads[2].quanta += 1;
        s.threads[1].start_on_worker();
        assert_eq!(s.idle_deadline(1, 2, 10), Some(40));
        s.threads[0].suspend_count = 1;
        assert_eq!(s.idle_deadline(1, 2, 10), None);
        s.threads[0].suspend_count = 0;
        s.threads[0].start_on_worker();
        assert_eq!(s.idle_deadline(1, 2, 10), None);
    }

    #[test]
    fn a_waiting_poller_does_not_preempt_before_its_retry() {
        let mut memory = GuestMemory::new();
        memory.map(0x1000, 4096).unwrap();
        let mut s = Scheduler {
            threads: vec![blank_thread(), blank_thread()],
            ..Default::default()
        };
        s.threads[0].start_on_worker();
        s.threads[1].priority = 5;
        s.threads[1].backoff_until = 20;
        s.threads[1].tick_wait = Some(crate::system::poll::TickWait::fixture(&memory, 0x1000));
        assert_eq!(s.worker_masks::<1>(10, |_, _, _| false), (0, 0));
        assert_eq!(s.worker_masks::<1>(20, |_, _, _| false), (0, 1));
    }

    #[test]
    fn a_hold_cannot_advance_its_own_issue_deadline() {
        let clock = crate::kernel::time::Clock::default();
        let now = clock.next_tick(clock.system_time());
        let next = clock.next_tick(now);
        let mut s = Scheduler {
            threads: vec![blank_thread(), blank_thread(), blank_thread()],
            ..Default::default()
        };
        s.threads[1].affinity = 1 << 3;
        s.threads[2].affinity = 1 << 2;
        s.threads[2].suspend_count = 1;
        s.threads[0].held_for = Some(WakeHold {
            waker: 1,
            quanta: 0,
            until: next - 100,
        });
        assert_eq!(s.idle_deadline(0, 2, now), Some(next - 100));
        s.issue.begin(1, &clock, now);
        s.issue.finish(1, &clock, issue::CORE_SLOTS);
        assert_eq!(s.idle_deadline(0, 2, now), Some(next));
        assert!(!s.held(0, next - 100));
        assert_eq!(s.next_runnable_for(next - 100, 0, 2, &mut 0), None);
        assert_eq!(s.next_runnable_for(next, 0, 2, &mut 0), Some(0));

        // A different core on the same worker still gets its earlier check.
        s.threads[2].suspend_count = 0;
        s.threads[2].poll_until = next - 50;
        assert_eq!(s.idle_deadline(0, 2, now), Some(next - 50));
    }

    #[test]
    fn sibling_processors_share_issue_slots_across_both_schedulers() {
        let clock = crate::kernel::time::Clock::default();
        let now = clock.system_time();
        let next = clock.next_tick(now);
        let mut s = Scheduler {
            threads: vec![blank_thread(), blank_thread(), blank_thread()],
            ..Default::default()
        };
        s.threads[1].affinity = 2;
        s.threads[2].affinity = 4;
        s.issue.begin(0, &clock, now);
        s.issue.begin(1, &clock, now);
        s.issue.finish(1, &clock, issue::CORE_SLOTS / 2);
        s.issue.finish(0, &clock, issue::CORE_SLOTS / 2 - 1);
        assert_eq!(s.next_runnable_for(now, 0, 6, &mut 0), Some(0));
        s.issue.begin(0, &clock, now);
        s.issue.finish(0, &clock, 1);
        assert_eq!(s.next_runnable(now), Some(2));
        assert_eq!(s.next_runnable_for(now, 0, 6, &mut 0), None);
        assert_eq!(s.next_runnable_for(now, 1, 6, &mut 0), None);
        assert_eq!(s.next_runnable_for(now, 2, 6, &mut 0), Some(2));
        assert_eq!(s.earliest_serial_ready(now), Some(next));
        assert_eq!(s.idle_deadline(1, 6, now), Some(next));
        assert_eq!(s.next_runnable_for(next, 1, 6, &mut 0), Some(1));
        assert_eq!(s.next_runnable(next), Some(0));
    }

    #[test]
    fn serial_dispatch_rechecks_both_deadlines_before_resuming() {
        let mut s = Scheduler {
            threads: vec![blank_thread()],
            ..Default::default()
        };
        s.threads[0].poll_until = 5;
        s.threads[0].backoff_until = 12;
        assert_eq!(s.next_runnable(5), None);
        assert_eq!(s.earliest_serial_ready(5), Some(12));
        assert_eq!(s.next_runnable(12), Some(0));
        s.threads[0].poll_until = 20;
        assert_eq!(s.next_runnable(13), None);
        assert_eq!(s.earliest_serial_ready(13), Some(20));
        assert_eq!(s.next_runnable(20), Some(0));
    }

    #[test]
    fn worker_masks_distinguish_a_poll_from_a_held_thread() {
        let mut s = Scheduler {
            threads: (0..4).map(|_| blank_thread()).collect(),
            ..Default::default()
        };
        s.threads[0].start_on_worker();
        s.threads[0].priority = i32::MIN;
        s.threads[1].affinity = 1 << 3;
        s.threads[1].priority = i32::MAX;
        s.threads[1].poll_until = 2;
        s.threads[2].affinity = 1 << 2;
        s.threads[2].held_for = Some(WakeHold {
            waker: 0,
            quanta: 0,
            until: 3,
        });
        s.threads[3].suspend_count = 1;
        // Worker 0 is running. A future poll cannot preempt it, but a due one can.
        assert_eq!(s.worker_masks::<3>(1, |_, _, _| false), (0, 0));
        assert_eq!(s.worker_masks::<3>(2, |_, _, _| false), (0, 1));
        assert_eq!(s.worker_masks::<3>(3, |_, _, _| false), (4, 1));
        assert_eq!(s.worker_masks::<6>(3, |_, _, _| false), (12, 0));
    }
}
