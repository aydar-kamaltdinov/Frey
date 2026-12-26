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
//! (`objects::acquire`). Timeouts: none = infinite, 0 = poll, negative = relative in 100 ns,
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

mod swap;
mod wait_trace;
use wait_trace::{Completion, WaitStats};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WaitKind {
    IoCompletion(Outputs),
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
    /// Allocated only for a thread issuing swaps or audio callbacks.
    pub(crate) wait_stats: Option<Box<WaitStats>>,
    /// A spinning thread (yields without work) is passed over until then (FILETIME) while
    /// other threads can run: on the console they run on other hardware threads at once
    pub backoff_until: u64,
    pub(crate) tick_wait: Option<Box<crate::system::poll::TickWait>>,
    /// Not run before this time: it polls a module for a video frame (`parallel`)
    pub poll_until: u64,
    /// Where its last full quanta ended and whether those loops stored outside the stack (a
    /// ring, `quantum_end_count` written so far): a thread whose full quanta keep ending at the
    /// same few places without storing results is polling in a loop
    pub quantum_ends: [SpinEnd; SPIN_WINDOW],
    pub quantum_end_count: usize,
    /// Quanta it ran on workers
    pub quanta: u64,
    /// Readied by a kernel call of another thread: not run before that thread's quantum ends
    /// (`WakeHold`)
    pub held_for: Option<WakeHold>,
    /// How its last quanta on workers ended (a ring, `recent_end_count` written so far): the
    /// stall report shows where a stuck thread was put out before its last wait
    pub recent_ends: [QuantumEnd; RECENT_ENDS],
    pub recent_end_count: usize,
    /// Its registers are out on a host thread running guest code (`System::run_parallel`):
    /// not picked by another until they come back
    pub running: bool,
    /// The result of a wait it began on a worker, satisfied while its registers were still out
    /// (`Scheduler::wake_held`): the object was taken then, as the console takes it when it is
    /// signalled; `take_satisfied_wait` gives it to the registers once they are back. Checked
    /// only later, a signal undone meanwhile was lost (Far Cry 3 sets its audio thread's quit
    /// event, then clears it with a store: the thread slept on into a freed object)
    pub satisfied_wait: Option<u32>,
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

/// Why the scheduler checked waits. A check after a kernel call may also find a timer
/// or a signal written by a different thread. Only a matching file event ties it to I/O.
#[derive(Clone, Copy, Debug)]
pub(crate) enum WakeCheck {
    Scheduler,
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
    fn describe(self, selected: Option<u32>) -> String {
        match self {
            Self::Scheduler => "scheduler pass".into(),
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
pub const WAKE_HOLD_TICKS: u64 = 10_000;

/// Quantum ends each thread keeps (`GuestThread::recent_ends`)
pub const RECENT_ENDS: usize = 16;

/// Full quanta looked at to detect a repeating poll cycle (`GuestThread::note_quantum_end`).
pub const SPIN_WINDOW: usize = 8;
/// At most half the window in distinct end addresses (by pigeonhole, addresses repeat).
const SPIN_DISTINCT_ENDS: usize = SPIN_WINDOW / 2;

/// A full quantum's end. Two quanta can end at the same PC while a pure search
/// advances a cursor, or while a helper is called from different work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpinEnd {
    pub pc: u32,
    pub stores: bool,
    poll_load: [u32; 2],
    gpr: [u64; 32],
    lr: u64,
    ctr: u64,
}

impl GuestThread {
    pub(crate) fn dispatched(&mut self) {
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

    /// Notes where a full quantum ended and whether that loop stores outside the stack.
    /// Counts as polling when the last `SPIN_WINDOW` full quanta stay within `SPIN_DISTINCT_ENDS`
    /// addresses. A strict majority do not store and any storing end already repeats
    /// within the window. A changed scalar state at the same read-only PC means
    /// the thread may still be advancing a search or visiting a new call site.
    pub fn note_quantum_end(&mut self, pc: u32, stores: bool) -> bool {
        self.note_worker_end(pc, stores, false)
    }

    pub(crate) fn note_worker_end(&mut self, pc: u32, stores: bool, hint_spin: bool) -> bool {
        let state = &self.state;
        let end = SpinEnd {
            pc,
            stores,
            poll_load: state.poll_load,
            gpr: state.gpr,
            lr: state.lr,
            ctr: state.ctr,
        };
        // A hint can occur in a finite delay loop too. Require the same scalar state
        // before backing off, including CTR so a counted loop can finish at full speed.
        let repeats = hint_spin
            && self.quantum_end_count >= SPIN_WINDOW
            && self.quantum_ends.contains(&end);
        self.quantum_ends[self.quantum_end_count % SPIN_WINDOW] = end;
        self.quantum_end_count += 1;
        if hint_spin {
            return repeats;
        }
        if self.quantum_end_count < SPIN_WINDOW {
            return false;
        }
        let mut distinct = [0u32; SPIN_DISTINCT_ENDS];
        let mut distinct_count = 0usize;
        let mut non_storing = 0usize;
        let mut same_pc = 0usize;
        for previous in &self.quantum_ends {
            if !previous.stores {
                if !stores && previous.pc == pc && *previous != end {
                    return false;
                }
                non_storing += 1;
            }
            if previous.pc == pc {
                same_pc += 1;
            }
            if !distinct[..distinct_count].contains(&previous.pc) {
                if distinct_count == SPIN_DISTINCT_ENDS {
                    return false;
                }
                distinct[distinct_count] = previous.pc;
                distinct_count += 1;
            }
        }
        non_storing > SPIN_WINDOW / 2 && (!stores || same_pc >= 2)
    }

    /// Notes how a quantum on a worker ended
    pub fn note_end(&mut self, end: QuantumEnd) {
        self.recent_ends[self.recent_end_count % RECENT_ENDS] = end;
        self.recent_end_count += 1;
    }

    /// Its last quantum ends, oldest first
    pub fn recent_ends(&self) -> impl Iterator<Item = &QuantumEnd> {
        let kept = self.recent_end_count.min(RECENT_ENDS);
        (self.recent_end_count - kept..self.recent_end_count)
            .map(|index| &self.recent_ends[index % RECENT_ENDS])
    }

    /// A wait can only complete once the worker has returned the registers.
    fn wait_deadline(&self) -> Option<u64> {
        match &self.status {
            ThreadStatus::Waiting(wait) if self.suspend_count == 0 && !self.running => wait.deadline,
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

    /// The processor it runs on: the lowest bit of its affinity, processor 0 without one (the
    /// number its PCR holds: code that keeps per-processor data and guards it only by raising
    /// the IRQL must not see two threads of one processor run at once)
    pub fn processor(&self) -> u32 {
        if self.affinity == 0 {
            0
        } else {
            self.affinity.trailing_zeros()
        }
    }

    /// Whether host worker `worker` of `workers` runs it: its processor's worker (processors
    /// share workers when there are fewer)
    pub fn runs_on(&self, worker: usize, workers: usize) -> bool {
        self.processor() as usize % workers == worker
    }
}

#[derive(Default)]
pub struct Scheduler {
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
}

/// Objects some thread waits on, and the lock every change of a mutant's state is made under
/// (`evaluate_marking`, `hle::xboxkrnl::sync::release_mutant`, the workers' fast mutant calls
/// in `system::fast_calls`). A mutant not in the set has no waiter: a worker may take or give
/// it back without the kernel's lock (Fable II waits on and releases one mutant ~100000 times
/// a second; through the kernel's lock workers queued for it). A wait that finds its objects
/// unsignaled marks them in the same hold, so a release after that goes through the kernel and
/// wakes it; `Scheduler::wake` makes the set again from the waits left
pub type Contended = std::sync::Arc<std::sync::Mutex<frey_gpu::fast_hash::FastSet<u32>>>;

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
    Ok(Some(if value < 0 {
        now.saturating_add(value.unsigned_abs())
    } else if value == 0 {
        now
    } else {
        value as u64
    }))
}

/// Tries to complete `wait` for `thread` (its KTHREAD): the NTSTATUS to return, or `None` to
/// keep waiting.
pub fn evaluate(
    memory: &mut GuestMemory,
    wait: &Wait,
    thread: u32,
    now: u64,
) -> Result<Option<u32>, MemoryFault> {
    evaluate_held(memory, wait, thread, now, &mut Ports::default())
}

impl Scheduler {
    /// Mark unsatisfied waits under the same lock as the initial attempt.
    pub(crate) fn evaluate_marking(
        &mut self,
        memory: &mut GuestMemory,
        wait: &Wait,
        thread: u32,
        now: u64,
    ) -> Result<Option<u32>, MemoryFault> {
        let mut contended = self.contended.lock().unwrap_or_else(|p| p.into_inner());
        let result = evaluate_held(memory, wait, thread, now, &mut self.ports)?;
        if result.is_none() {
            contended.extend(wait.objects.iter().copied());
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
) -> Result<Option<u32>, MemoryFault> {
    match wait.kind {
        WaitKind::IoCompletion(out) => {
            if let Some(result) = ports.remove(memory, wait.objects[0], thread, out)? {
                return Ok(Some(result));
            }
        }
        WaitKind::Delay => {}
        WaitKind::Any => {
            for (index, &object) in wait.objects.iter().enumerate() {
                if objects::is_signaled(memory, object, thread)? {
                    objects::acquire(memory, object, thread)?;
                    return Ok(Some(status::WAIT_0 + index as u32));
                }
            }
        }
        WaitKind::All => {
            let mut all = true;
            for &object in &wait.objects {
                all &= objects::is_signaled(memory, object, thread)?;
            }
            if all {
                for &object in &wait.objects {
                    objects::acquire(memory, object, thread)?;
                }
                return Ok(Some(status::WAIT_0));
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
        self.threads.push(thread);
        self.threads.len() - 1
    }

    pub fn by_kthread(&mut self, kthread: u32) -> Option<&mut GuestThread> {
        self.threads
            .iter_mut()
            .find(|thread| thread.block.kthread == kthread)
    }

    /// Wakes every waiting thread whose wait is now satisfied; the result goes to its r3.
    pub fn wake(&mut self, memory: &mut GuestMemory, now: u64) -> Result<(), MemoryFault> {
        self.wake_held(memory, now, None, WakeCheck::Scheduler)
    }

    /// [`Scheduler::wake`]; threads it readies wait for `hold` (`WakeHold`) when given
    pub(crate) fn wake_held(
        &mut self,
        memory: &mut GuestMemory,
        now: u64,
        hold: Option<WakeHold>,
        check: WakeCheck,
    ) -> Result<(), MemoryFault> {
        let mut set = self.contended.lock().unwrap_or_else(|p| p.into_inner());
        let target = match check {
            WakeCheck::GuestCall { event, .. } => event,
            _ => None,
        };
        if let Some(obj) = target {
            if !set.is_empty() && !set.contains(&obj) {
                return Ok(());
            }
        }
        let mut woke = false;
        let mut waiting_objects = false;
        for (index, thread) in self.threads.iter_mut().enumerate() {
            let ThreadStatus::Waiting(wait) = &thread.status else {
                continue;
            };
            if target.is_some_and(|obj| !wait.objects.contains(&obj)) {
                waiting_objects |= !wait.objects.is_empty();
                continue;
            }
            // Its registers are out on a worker that has not given them back since the wait
            // began (`System::run_parallel`): a result written now would be lost under them.
            // The wait is satisfied now all the same and its result kept for them
            // (`satisfied_wait`)
            if thread.running && thread.satisfied_wait.is_some() {
                waiting_objects |= !wait.objects.is_empty();
                continue;
            }
            let deadline = wait.deadline;
            if let Some(result) =
                evaluate_held(memory, wait, thread.block.kthread, now, &mut self.ports)?
            {
                woke = true;
                if let (Some(stats), Some((since, _, caller))) =
                    (&mut thread.wait_stats, thread.waiting_since)
                {
                    stats.complete(caller, || {
                        Completion::capture(memory, wait, since, result, check)
                    });
                }
                if thread.running {
                    thread.satisfied_wait = Some(result);
                    waiting_objects |= !wait.objects.is_empty();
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
                thread.state.gpr[3] = result as u64;
                thread.status = ThreadStatus::Ready;
                thread.held_for = hold.filter(|hold| hold.waker != index);
            } else {
                waiting_objects |= !wait.objects.is_empty();
            }
        }
        // Rebuild the contended set only when a wait was satisfied (or populated synthetically).
        if woke || (set.is_empty() && waiting_objects) {
            set.clear();
            // A worker can still own the registers after the wait consumed its signal.
            for thread in self.threads.iter().filter(|t| t.satisfied_wait.is_none()) {
                if let ThreadStatus::Waiting(wait) = &thread.status {
                    set.extend(wait.objects.iter().copied());
                }
            }
        }
        Ok(())
    }

    /// Threads that could run now
    pub fn runnable_count(&self) -> usize {
        self.threads
            .iter()
            .filter(|thread| thread.runnable())
            .count()
    }

    /// The next runnable thread after the previous one, round-robin; threads backing off
    /// (`backoff_until` after `now`) only when no other can run.
    pub fn next_runnable(&mut self, now: u64) -> Option<usize> {
        let count = self.threads.len();
        let order = |cursor: usize| (0..count).map(move |offset| (cursor + offset) % count);
        let found = order(self.cursor)
            .find(|&index| {
                let thread = &self.threads[index];
                thread.runnable() && thread.backoff_until <= now
            })
            .or_else(|| order(self.cursor).find(|&index| self.threads[index].runnable()))?;
        self.cursor = (found + 1) % count;
        Some(found)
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
        let count = self.threads.len();
        if count == 0 {
            return None;
        }
        let start = *cursor % count;
        let mut best = None;
        for index in (start..count).chain(0..start) {
            let thread = &self.threads[index];
            if thread.runnable()
                && !thread.running
                && thread.poll_until <= now
                && thread.runs_on(worker, workers)
                && !self.held(index, now)
            {
                // Active threads win, then higher priority. Keep the first tie.
                let rank = (thread.backoff_until <= now, thread.priority);
                if best.is_none_or(|(_, previous)| rank > previous) {
                    best = Some((index, rank));
                }
            }
        }
        let (found, _) = best?;
        *cursor = if found + 1 == count { 0 } else { found + 1 };
        Some(found)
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

    /// Workers with a runnable thread, and those where one outranks a running thread.
    /// A polling thread wakes its worker but cannot preempt until its poll is due.
    /// Scan once under the kernel lock. Several processors can share a worker.
    /// Immediate preemption matters for FC3: an audio buffer can expire before the
    /// current quantum ends (0.7 ms from wake versus a 3.3 ms quantum).
    pub(crate) fn worker_masks<const N: usize>(&self, now: u64) -> (u32, u32) {
        let mut wake = 0;
        let mut running = [i32::MAX; N];
        let mut ready = [i32::MIN; N];
        for (index, thread) in self.threads.iter().enumerate() {
            if !thread.running && !thread.runnable() {
                continue;
            }
            let worker = thread.processor() as usize % N;
            if thread.running {
                running[worker] = running[worker].min(thread.priority);
            } else if !self.held(index, now) {
                wake |= 1 << worker;
                if thread.poll_until <= now {
                    ready[worker] = ready[worker].max(thread.priority);
                }
            }
        }
        let mut preempt = 0;
        for worker in 0..N {
            preempt |= u32::from(ready[worker] > running[worker]) << worker;
        }
        (wake, preempt)
    }

    /// Whether thread `index` still waits for its waker's quantum to end (`WakeHold`)
    pub fn held(&self, index: usize, now: u64) -> bool {
        self.hold_deadline(&self.threads[index], now).is_some()
    }

    fn hold_deadline(&self, thread: &GuestThread, now: u64) -> Option<u64> {
        let hold = thread.held_for?;
        (now < hold.until && self.threads[hold.waker].quanta == hold.quanta).then_some(hold.until)
    }

    /// Guest waits are global. A poll or a wake hold only shortens the sleep
    /// of the worker that runs the thread. Check all three in one scan.
    pub fn idle_deadline(&self, worker: usize, workers: usize, now: u64) -> Option<u64> {
        self.threads
            .iter()
            .filter_map(|thread| {
                if !thread.runnable() {
                    return thread.wait_deadline();
                }
                if !thread.runs_on(worker, workers) {
                    return None;
                }
                let poll = (!thread.running && thread.poll_until > now).then_some(thread.poll_until);
                self.hold_deadline(thread, now).into_iter().chain(poll).min()
            })
            .min()
    }

    /// Whether a ready thread waited for the end of thread `waker`'s quantum number `ended`
    pub fn held_for_quantum(&self, waker: usize, ended: u64) -> bool {
        self.threads.iter().any(|thread| {
            thread.runnable()
                && thread
                    .held_for
                    .is_some_and(|hold| hold.waker == waker && hold.quanta == ended)
        })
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
            wait_stats: None,
            backoff_until: 0,
            tick_wait: None,
            poll_until: 0,
            quantum_ends: [SpinEnd::default(); SPIN_WINDOW],
            quantum_end_count: 0,
            quanta: 0,
            held_for: None,
            recent_ends: [QuantumEnd::default(); RECENT_ENDS],
            recent_end_count: 0,
            running: false,
            satisfied_wait: None,
        }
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
        assert!(check.describe(Some(A)).contains("critical section released by guest thread 2"));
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
            waiter.running = running;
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
    fn early_signal_keeps_another_waiter_on_the_same_event() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, A, ObjectType::SynchronizationEvent, 1).unwrap();
        initialize(&mut memory, B, ObjectType::SynchronizationEvent, 0).unwrap();
        let mut scheduler = Scheduler::default();
        let mut first = blank_thread();
        first.running = true;
        first.status = ThreadStatus::Waiting(wait(WaitKind::Any, None));
        let mut second = blank_thread();
        second.status = ThreadStatus::Waiting(Wait {
            objects: vec![A],
            kind: WaitKind::Any,
            deadline: None,
        });
        scheduler.threads.extend([first, second]);

        scheduler.wake(&mut memory, 0).unwrap();
        assert_eq!(scheduler.threads[0].satisfied_wait, Some(status::WAIT_0));
        assert!(!scheduler.threads[1].runnable());
        {
            let set = scheduler.contended.lock().unwrap();
            assert!(set.contains(&A));
            assert!(!set.contains(&B));
        }

        objects::set_signal_state(&mut memory, A, 1).unwrap();
        scheduler.wake(&mut memory, 1).unwrap();
        assert!(scheduler.threads[1].runnable());
        assert!(scheduler.contended.lock().unwrap().is_empty());
    }

    #[test]
    fn idle_deadline_combines_global_waits_with_local_polls_and_holds() {
        let mut s = Scheduler {
            threads: (0..3).map(|_| blank_thread()).collect(),
            ..Default::default()
        };
        s.threads[0].status = ThreadStatus::Waiting(wait(WaitKind::Any, Some(40)));
        s.threads[1].affinity = 1 << 3;
        s.threads[1].poll_until = 20;
        s.threads[1].held_for = Some(WakeHold {
            waker: 2,
            quanta: 0,
            until: 30,
        });
        assert_eq!(s.idle_deadline(1, 2, 10), Some(20));
        assert_eq!(s.idle_deadline(1, 2, 20), Some(30));
        assert_eq!(s.idle_deadline(1, 2, 30), Some(40));
        assert_eq!(s.idle_deadline(0, 2, 10), Some(40));
        s.threads[2].quanta += 1;
        s.threads[1].running = true;
        assert_eq!(s.idle_deadline(1, 2, 10), Some(40));
        s.threads[0].suspend_count = 1;
        assert_eq!(s.idle_deadline(1, 2, 10), None);
        s.threads[0].suspend_count = 0;
        s.threads[0].running = true;
        assert_eq!(s.idle_deadline(1, 2, 10), None);
    }

    #[test]
    fn worker_masks_distinguish_a_poll_from_a_held_thread() {
        let mut s = Scheduler {
            threads: (0..4).map(|_| blank_thread()).collect(),
            ..Default::default()
        };
        s.threads[0].running = true;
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
        assert_eq!(s.worker_masks::<3>(1), (1, 0));
        assert_eq!(s.worker_masks::<3>(2), (1, 1));
        assert_eq!(s.worker_masks::<3>(3), (5, 1));
        assert_eq!(s.worker_masks::<6>(3), (12, 0));
    }

    #[test]
    fn hints_only_back_off_when_the_scalar_state_repeats() {
        let mut thread = blank_thread();
        let pc = 0x8200_0000;
        for i in 0..2 * SPIN_WINDOW {
            thread.state.ctr = (2 * SPIN_WINDOW - i) as u64;
            assert!(!thread.note_worker_end(pc, true, true));
        }
        assert!(thread.note_worker_end(pc, true, true));
        thread.state.gpr[3] += 1;
        assert!(!thread.note_worker_end(pc, true, true));
        assert!(thread.note_worker_end(pc, true, true));
    }

    #[test]
    fn hints_do_not_inherit_a_read_only_loop_or_a_different_counter() {
        let mut thread = blank_thread();
        let pc = 0x8200_0000;
        for _ in 1..SPIN_WINDOW {
            assert!(!thread.note_quantum_end(pc, false));
        }
        thread.state.ctr = 7;
        assert!(!thread.note_worker_end(pc + 4, false, true));
        for load in [[0xc000_1000, 3], [0xc000_2000, 3], [0xc000_2000, 4]] {
            thread.state.poll_load = load;
            assert!(!thread.note_worker_end(pc + 4, false, true));
        }
        assert!(thread.note_worker_end(pc + 4, false, true));
    }

    #[test]
    fn a_read_only_search_that_advances_is_not_polling() {
        let mut thread = blank_thread();
        for i in 0..2 * SPIN_WINDOW {
            thread.state.gpr[9] = i as u64;
            assert!(!thread.note_quantum_end(0x8200_0000, false));
        }
        thread.state.gpr[9] = u64::MAX;
        for _ in 0..SPIN_WINDOW - 1 {
            assert!(!thread.note_quantum_end(0x8200_0000, false));
        }
        assert!(thread.note_quantum_end(0x8200_0000, false));
        thread.state.lr = 0x8200_0010;
        assert!(!thread.note_quantum_end(0x8200_0000, false));
    }

    #[test]
    fn multi_helper_poll_loop_enters_polling_and_exits_on_first_new_storing_pc() {
        let mut thread = blank_thread();
        // Far Cry 3's 4-helper fiber wait loop: three leaf pollers only read, one outer frame
        // toggles its fiber recursion guard (`stores = true`), and real work leaves immediately.
        let poll_cycle = [
            (0x8238_3CD8, false),
            (0x8235_73C0, false),
            (0x8237_D63C, true),
            (0x8238_3CD8, false),
            (0x8237_A0DC, false),
            (0x8238_3CD8, false),
            (0x8235_73C0, false),
            (0x8238_3CD8, false),
        ];
        for &(pc, stores) in &poll_cycle[..SPIN_WINDOW - 1] {
            assert!(!thread.note_quantum_end(pc, stores));
        }
        assert!(
            thread.note_quantum_end(poll_cycle[SPIN_WINDOW - 1].0, poll_cycle[SPIN_WINDOW - 1].1)
        );
        // Landing on the outer guard-toggling PC inside the established poll loop stays polling.
        assert!(thread.note_quantum_end(0x8237_D63C, true));
        // Breaking out into new storing work exits polling on that very first quantum.
        assert!(!thread.note_quantum_end(0x8291_4200, true));

        // A tight storing compute loop (Far Cry 3's 8354029C occlusion worker) never polls.
        let mut worker = blank_thread();
        for _ in 0..16 {
            assert!(!worker.note_quantum_end(0x8354_029C, true));
        }
    }
}
