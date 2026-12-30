// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest threads on several host threads ("workers"), as the console runs them on its six
//! hardware threads at once (Fable II mixes its audio on processor 5 while the game runs on
//! the others: taking turns on one host thread, audio took a third of it).
//!
//! Each worker has its own JIT and memory view (`GuestMemory::view`). Guest code runs without
//! any lock; the kernel (calls, scheduling, timers, graphics interrupts) is the `System` behind
//! one lock (a "big kernel lock"), taken to pick a thread, for each kernel call and to give
//! the thread back. A guest thread runs on its processor's worker, defaulting to processor
//! zero without affinity (`GuestThread::processor`).
//!
//! Invariants: a thread's registers are out on at most one worker (`GuestThread::running`);
//! they go back to the scheduler under the lock before another worker may pick it.
//!
//! On with env `FREY_PARALLEL=1` and the GPU on its own thread (`gpu_thread`).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use frey_cpu::interpreter::Exit;
use frey_cpu::jit::{CallAnswer, SharedJitWorker};
use frey_cpu::memory::MemoryFault;
use frey_cpu::state::ThreadState;

use super::fast_calls::{FastCalls, FastExit};
use super::journal::{Event, Ring};
use super::poll::{Inputs, Observer, TickWait};
use super::TurnEnd;
use super::{
    AfterCall, Stop, System, DEBUG_PRINT_TRAP, QUANTUM, TICKS_PER_MICROSECOND,
    TICKS_PER_MILLISECOND,
};
use crate::kernel::scheduler::{ThreadStatus, WakeHold, WAKE_HOLD_TICKS};
use crate::memory::GuestMemory;

mod guest_profile;
mod idle;
mod stall_stacks;
mod wake;
mod workers;

use wake::{Seen, SleepKind, WaitTime, Wake};

pub(super) use workers::Workers;

/// Host threads running guest code: one per hardware thread of the console
const WORKERS: usize = 6;
/// IRQL of DPC level (NT): no thread switch on the processor at or above it
pub(super) const DISPATCH_LEVEL: u8 = 2;
/// Most instructions a quantum runs on while the thread keeps its IRQL raised
const RAISED_IRQL_LIMIT: u64 = 16 * WORKER_QUANTUM;
/// Instructions a worker runs a thread between looks at the scheduler. Threads run at once on
/// their workers, so a turn need not be short; each end of one takes the kernel's lock (with
/// `QUANTUM`, 100000 times a second per worker).
const WORKER_QUANTUM: u64 = 16 * QUANTUM;
/// One TickCount period between checks for devices without a wake signal.
/// One idle worker handles this timer while the others wait for targeted wakes.
const IDLE_WAIT: Duration =
    Duration::from_nanos(TICKS_PER_MILLISECOND * crate::kernel::time::NANOS_PER_TICK);
/// Instructions a thread runs between looks for a preemption while a thread of a higher
/// priority shares its processor (`Scheduler::outranked`): ~22 µs at ~900M inst/s, cutting
/// JIT re-entries in half while still preempting well within a millisecond.
const PREEMPTION_SLICE: u64 = 2 * QUANTUM;
/// Workers amortize device service across picks in the same 100 µs FILETIME
/// interval. Pending signals, IRQs and due deadlines bypass this check.
const HOUSEKEEPING_TICKS: u64 = 100 * TICKS_PER_MICROSECOND;
/// Longest one `run_parallel` call runs before giving the host its turn (input, display)
const RUN_TIME_LIMIT: Duration = Duration::from_millis(16);

/// Initial display timing before the swapchain publishes its own period.
pub fn set_display_hz(hz: u32) {
    if hz != 0 {
        super::display_sync::set_nominal_refresh(1_000_000_000 / hz as u64);
    }
}

/// Where workers' host time went (nanoseconds, all workers), for reports
/// Conservative separation for hosts with cache lines up to 128 bytes.
#[derive(Default)]
#[repr(align(128))]
pub struct WorkerTime {
    /// Running guest code
    pub guest: AtomicU64,
    /// Waiting for the kernel's lock
    pub lock_wait: AtomicU64,
    /// Holding it (picks, kernel calls, accounting)
    pub locked: AtomicU64,
    /// Idle (nothing to run) or waiting out a spinning thread's backoff
    pub idle: AtomicU64,
    /// Kernel calls made from workers
    pub calls: AtomicU64,
    /// Of `locked`: picking a thread (with the kernel's housekeeping) and giving one back
    pub locked_picks: AtomicU64,
    pub locked_finishes: AtomicU64,
    /// Threads picked, and picks that found none
    pub picks: AtomicU64,
    pub idle_picks: AtomicU64,
    /// Completed fast KeAcquireSpinLockAtRaisedIrql calls, including retries.
    pub(crate) raised_spin_attempts: AtomicU64,
    /// Calls that rewound the guest PC because the lock was busy.
    pub(crate) raised_spin_retries: AtomicU64,
}

/// Host time for the workers' accounting, in nanoseconds (the processor's counter: these are
/// read several times a kernel call)
fn now() -> u64 {
    frey_cpu::jit::trace::now_nanos()
}

impl WorkerTime {
    fn add(counter: &AtomicU64, since: u64) {
        counter.fetch_add(now().saturating_sub(since), Ordering::Relaxed);
    }

    /// Time spent waiting for and holding the kernel's lock so far
    fn in_kernel(&self) -> u64 {
        self.lock_wait.load(Ordering::Relaxed) + self.locked.load(Ordering::Relaxed)
    }

    /// Merge after workers have joined. Keeping the hot counters on separate cache lines
    /// prevents instrumentation from synchronizing otherwise independent guest cores.
    fn merge(&self, worker: &Self) {
        for (total, part) in [
            (&self.guest, &worker.guest),
            (&self.lock_wait, &worker.lock_wait),
            (&self.locked, &worker.locked),
            (&self.idle, &worker.idle),
            (&self.calls, &worker.calls),
            (&self.locked_picks, &worker.locked_picks),
            (&self.locked_finishes, &worker.locked_finishes),
            (&self.picks, &worker.picks),
            (&self.idle_picks, &worker.idle_picks),
            (&self.raised_spin_attempts, &worker.raised_spin_attempts),
            (&self.raised_spin_retries, &worker.raised_spin_retries),
        ] {
            total.fetch_add(part.load(Ordering::Relaxed), Ordering::Relaxed);
        }
    }
}

/// Sampled when a shared cache is built. Changing the Android preference
/// leaves sessions already in flight untouched.
static SYNCHRONOUS_JIT: AtomicBool = AtomicBool::new(false);

pub fn set_synchronous_jit(enabled: bool) {
    SYNCHRONOUS_JIT.store(enabled, Ordering::Release);
}

fn synchronous_jit() -> bool {
    match std::env::var("FREY_JIT_SYNC").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => SYNCHRONOUS_JIT.load(Ordering::Acquire),
    }
}

/// Whether runs use workers: env `FREY_PARALLEL` 1 / 0 (read once), else on in the Android app
/// (the console's six hardware threads run at once) and off on the desktop (repeatable runs)
pub fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("FREY_PARALLEL").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => cfg!(target_os = "android"),
    })
}

/// The system and the stop the workers agreed on, only touched with the lock held
struct Locked<'a> {
    system: &'a mut System,
    stop: Option<Stop>,
    idle: idle::Idle,
    /// Start of each worker's current quantum in this run (0 while idle).
    quantum_began: [u64; WORKERS],
}

// SAFETY: only used while the mutex is held (one worker at a time)
unsafe impl Send for Locked<'_> {}

impl<'a> Locked<'a> {
    fn new(system: &'a mut System) -> Self {
        Self {
            idle: idle::Idle::for_run(system),
            system,
            stop: None,
            quantum_began: [0; WORKERS],
        }
    }
}

/// What workers share: the kernel behind its lock, the wake-up of idle workers, the work done
#[derive(Clone, Copy)]
struct Run<'s, 'a> {
    shared: &'s Mutex<Locked<'a>>,
    time: &'s WorkerTime,
    fast: &'s FastCalls,
    wake: &'s Arc<Wake>,
    steps: &'s AtomicU64,
    max_steps: u64,
    /// Longest this run of the workers lasts
    limit: Duration,
    /// When it began (`now`)
    started: u64,
    /// When a worker first found the run over (`now()`; 0: not yet): quanta begun before it
    /// still end in this run (`another_quantum_before`)
    over_at: &'s AtomicU64,
}

impl<'s, 'a> Run<'s, 'a> {
    /// Called under the kernel lock with the same scheduler snapshot that
    /// produced the ready mask. Explicit interrupts and stops bypass it.
    fn notify_ready(&self, system: &System, ready: Readied, except: usize) {
        self.wake.notify_workers(ready, except, |worker, observed| {
            observed.covers_ready(system, self.fast, worker)
        });
    }

    /// Both a pick and a running peer may have observed a completion. Only
    /// consume it under the kernel lock, before sampling runnable threads.
    #[cold]
    fn check_completed_load(&self, worker: usize, guard: &Locked) {
        let system = &*guard.system;
        if self.wake.take_ready_load() {
            let now = system.kernel.clock.system_time();
            self.notify_ready(system, system.ready_workers(now, &guard.idle), worker);
        }
    }

    fn higher_priority_ready(&self, worker: usize, sliced: bool) -> bool {
        if sliced && self.wake.load_ready() {
            // A busy kernel leaves the event for the next pick or slice.
            if let Ok(guard) = self.shared.try_lock() {
                self.check_completed_load(worker, &guard);
            }
        }
        self.wake.preempted(worker)
    }

    fn lock(&self) -> Held<'s, 'a> {
        let asked = now();
        if let Some(worker) = WORKER_ID.get() {
            doing(worker, 1);
        }
        let guard = self
            .shared
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let since = now();
        let waited = since.saturating_sub(asked);
        self.time.lock_wait.fetch_add(waited, Ordering::Relaxed);
        journal(waited, LOCK_JOURNAL_NANOS, || {
            format!(
                "a worker waited {:.1} ms for the kernel lock",
                waited as f64 / 1e6
            )
        });
        Held {
            guard,
            since,
            time: self.time,
        }
    }

    fn over_at(&self, at: u64) -> bool {
        self.steps.load(Ordering::Relaxed) >= self.max_steps
            || at.saturating_sub(self.started) >= self.limit.as_nanos() as u64
    }

    /// When the run was first found over (at, if this is the first look that finds it so)
    fn over_since(&self, at: u64) -> u64 {
        match self
            .over_at
            .compare_exchange(0, at, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => at,
            Err(earlier) => earlier,
        }
    }
}

/// Kernel lock waits and holds this long go to the freeze journal (`frey_gpu::freeze_journal`)
const LOCK_JOURNAL_NANOS: u64 = 5_000_000;
/// Quanta and idle sleeps of a worker this long go to the freeze journal
const WORKER_JOURNAL_NANOS: u64 = 20_000_000;

thread_local! {
    // The pick time includes backoff. Use the actual start for an in-progress quantum.
    static RUN_BEGAN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// This thread's worker number (none on other threads)
    static WORKER_NUMBER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Elapsed host time of the caller's quantum, not yet in System::thread_time.
pub(super) fn current_quantum_nanos() -> Option<u64> {
    WORKER_ID
        .get()
        .map(|_| now().saturating_sub(RUN_BEGAN.get()))
}

struct WorkerId;
static WORKER_ID: WorkerId = WorkerId;
impl WorkerId {
    fn get(&self) -> Option<usize> {
        WORKER_NUMBER.with(std::cell::Cell::get)
    }
}

/// What one worker shows the others, in a cache line of its own (128 bytes on some hosts):
/// each writes its fields many thousand times a second, and workers sharing a line took it
/// from each other
#[repr(align(128))]
struct WorkerState {
    /// The KTHREAD it runs (0: none), read without the lock by spin lock retries
    kthread: AtomicU32,
    /// The guest thread id it runs (0: none), for the guest profile (`guest_profile`)
    thread_id: AtomicU32,
    /// The guest address of the system call it makes or made last (its import thunk), for the
    /// guest profile
    call_site: AtomicU32,
    /// What it does now (`DOING_NAMES`) and since when (`now()` nanoseconds), for the freeze
    /// journal's long quanta: where the other workers were
    doing: AtomicU8,
    since: AtomicU64,
}

static WORKER_STATES: [WorkerState; WORKERS] = [const {
    WorkerState {
        kthread: AtomicU32::new(0),
        thread_id: AtomicU32::new(0),
        call_site: AtomicU32::new(0),
        doing: AtomicU8::new(0),
        since: AtomicU64::new(0),
    }
}; WORKERS];

/// Quanta ended by a preemption (report)
static PREEMPTIONS: AtomicU64 = AtomicU64::new(0);

/// Quanta of this process ended early for a thread of a higher priority
pub fn preemptions() -> u64 {
    PREEMPTIONS.load(Ordering::Relaxed)
}

/// What a settling of waits asks of the workers (`System::ready_workers`)
#[derive(Clone, Copy, Default)]
struct Readied {
    /// Bit n: worker n has a thread to run that is on no worker
    wake: u32,
    /// Bit n: worker n runs a thread of a lower priority than one now ready for it
    preempt: u32,
}

/// Only wait outside the scheduler while the owner can release on a peer.
/// A direct guest store has no HLE release call, so recheck by housekeeping.
pub(super) fn peer_lock_timeout(owner: u32) -> Option<Duration> {
    let worker = WORKER_ID.get()?;
    if owner == 0 || serial() {
        return None;
    }
    WORKER_STATES
        .iter()
        .enumerate()
        .any(|(i, state)| i != worker && state.kthread.load(Ordering::Relaxed) == owner)
        .then_some(Duration::from_micros(
            HOUSEKEEPING_TICKS / TICKS_PER_MICROSECOND,
        ))
}

/// The KTHREAD the calling host thread runs as a worker (0: not a worker, or between threads)
pub(crate) fn current_kthread() -> u32 {
    WORKER_ID.get().map_or(0, |worker| {
        WORKER_STATES[worker].kthread.load(Ordering::Relaxed)
    })
}

const DOING_NAMES: [&str; 6] = [
    "starting",
    "waiting for the kernel lock",
    "picking",
    "sleeping",
    "running guest code",
    "in a kernel call",
];

/// `DOING_NAMES` index of guest code running
const RUNNING_GUEST_CODE: u8 = 4;

fn doing_at(worker: usize, what: u8, at: u64) {
    let shown = &WORKER_STATES[worker];
    shown.doing.store(what, Ordering::Relaxed);
    shown.since.store(at, Ordering::Relaxed);
}

fn doing(worker: usize, what: u8) {
    doing_at(worker, what, now());
}

/// The other workers' states, for a journal line
fn others(worker: usize) -> String {
    let at = now();
    (0..WORKERS)
        .filter(|&other| other != worker)
        .map(|other| {
            let what = DOING_NAMES
                .get(WORKER_STATES[other].doing.load(Ordering::Relaxed) as usize)
                .unwrap_or(&"?");
            let since = WORKER_STATES[other].since.load(Ordering::Relaxed);
            let since = at.saturating_sub(since) as f64 / 1e6;
            format!("w{other} {what} {since:.0} ms")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Notes `nanos` that just ended in the freeze journal when at least `threshold`
fn journal(nanos: u64, threshold: u64, what: impl FnOnce() -> String) {
    if nanos >= threshold {
        let end = frey_gpu::freeze_journal::seconds();
        frey_gpu::freeze_journal::note(end - nanos as f64 / 1e9, end, what);
    }
}

/// The kernel's lock held, timed (`WorkerTime::locked`)
struct Held<'s, 'a> {
    guard: MutexGuard<'s, Locked<'a>>,
    since: u64,
    time: &'s WorkerTime,
}

impl<'a> std::ops::Deref for Held<'_, 'a> {
    type Target = Locked<'a>;
    fn deref(&self) -> &Locked<'a> {
        &self.guard
    }
}

impl<'a> std::ops::DerefMut for Held<'_, 'a> {
    fn deref_mut(&mut self) -> &mut Locked<'a> {
        &mut self.guard
    }
}

impl Drop for Held<'_, '_> {
    fn drop(&mut self) {
        let held = now().saturating_sub(self.since);
        journal(held, LOCK_JOURNAL_NANOS, || {
            format!(
                "the kernel lock held {:.1} ms (whole hold, any site)",
                held as f64 / 1e6
            )
        });
        self.time.locked.fetch_add(held, Ordering::Relaxed);
    }
}

/// A worker's choice
enum Pick {
    Backoff(Duration),
    Stop,
    /// Nothing to run: sleep at most this long
    Idle(Duration),
    Retry,
    Observed(Duration, idle::Observed),
    Fence(Duration, idle::FenceWait),
    /// Transfer the registers to this worker only when ready to execute.
    Thread {
        index: usize,
        kthread: u32,

        stack: [u32; 2],
        tick: Option<u32>,
        observe_resume: bool,
        /// It runs in slices that look for a preemption (`PREEMPTION_SLICE`)
        sliced: bool,
        /// Currently in spin-backoff: wakeups probe with `QUANTUM` until work resumes
        probing: bool,
    },
}

/// How a quantum ended
struct Quantum {
    /// Host time it took
    nanos: u64,
    /// What its generated code left the fast paths for (compiles, interpreter, slow accesses)
    slow: frey_cpu::jit::SlowWork,
    /// The thread's retired instruction count when the quantum began
    before: u64,
    /// Instructions counted against the budget
    steps: u64,
    /// Actual guest spin hints, independent of how the JIT grouped them.
    hints: u64,
    reason: TurnEnd,
    tick_wait: Option<Box<TickWait>>,
    stop: Option<Stop>,
    /// Set by the GPU when the instruction at the current PC may be retried.
    pending_load: Option<Arc<AtomicBool>>,
}

/// What an exit means for the quantum
enum AfterExit {
    Continue,
    /// A woken thread waits on `WakeHold`: cap the waker's remaining budget to one base
    /// `QUANTUM` so it finishes its post-signal instructions without holding the woken thread
    /// for a full `WORKER_QUANTUM`.
    WakeHold,
    End(TurnEnd),
    /// End: the thread waits or exited (never goes on, whatever its IRQL)
    Blocked,
    Stop(Stop),
}

/// What remains to do for an `sc` that left the CPU as `Exit::SystemCall`.
/// Some interpreter paths bypass the hook even when it was supplied.
enum PendingCall {
    Untried,
    Kernel,
    Fault(MemoryFault),
}

impl System {
    /// [`System::run`] with guest threads on `WORKERS` host threads: runs of at most
    /// `RUN_TIME_LIMIT` (the workers start again for each) until the threads together ran
    /// `max_steps` instructions or the run stopped.
    pub(super) fn run_parallel(&mut self, max_steps: u64) -> Stop {
        let mut done = 0;
        loop {
            let (stop, steps) = self.run_workers(max_steps - done, RUN_TIME_LIMIT);
            done += steps;
            if !matches!(stop, Stop::StepLimit) || done >= max_steps {
                return stop;
            }
        }
    }

    /// [`System::run`] for about `time` of the host's clock. With workers, one run of them:
    /// stopping them stops every guest thread, so the host's turn should be rare. A step limit
    /// of a few million instructions ended their runs after 2 ms on Android, 500 times a
    /// second: video frames dropped and audio underran. Pads come through `controls` meanwhile.
    pub fn run_for(&mut self, time: Duration, steps_otherwise: u64) -> Stop {
        if enabled() && self.kernel.graphics.gpu_thread.is_some() {
            return self.run_workers(u64::MAX / 2, time).0;
        }
        self.memory.mark_watched_range();
        self.run_serial(steps_otherwise, Some(time))
    }

    /// Give scripted input and capture a turn even when most guest threads
    /// are waiting and the instruction budget would take seconds to exhaust.
    pub fn run_slice(&mut self, max_steps: u64) -> Stop {
        self.memory.mark_watched_range();
        if enabled() && self.kernel.graphics.gpu_thread.is_some() {
            return self.run_workers(max_steps, RUN_TIME_LIMIT).0;
        }
        self.run_serial(max_steps, Some(RUN_TIME_LIMIT))
    }

    /// The kernel's turn before a pick: clock, graphics interrupts, timers and wakes (as
    /// `run`); the current time
    /// Waits satisfied since the last look (timers, sign-in, signalled objects) make their
    /// threads ready; the workers that now have a thread to run (`ready_workers`)
    fn settle_waits(&mut self, now: u64, idle: &mut idle::Idle) -> Result<Readied, Stop> {
        self.settle_waits_after(
            now,
            None,
            crate::kernel::scheduler::WakeCheck::Scheduler,
            idle,
        )
    }

    /// Settle waits after a kernel call. Signalled peers wait for the caller's
    /// quantum to end (`WakeHold`). Independently elapsed waits can run now.
    fn settle_waits_after(
        &mut self,
        now: u64,
        waker: Option<usize>,
        check: crate::kernel::scheduler::WakeCheck,
        idle: &mut idle::Idle,
    ) -> Result<Readied, Stop> {
        let hold = waker.map(|waker| WakeHold {
            waker,
            quanta: self.kernel.scheduler.threads[waker].quanta,
            until: now + WAKE_HOLD_TICKS,
        });
        let targeted_signal = check.target().is_some();
        if !targeted_signal {
            self.kernel
                .timers
                .fire(&mut self.memory, now)
                .map_err(fault_stop)?;
            self.kernel
                .service_signin(&mut self.memory)
                .map_err(fault_stop)?;
        }
        let summary = self
            .kernel
            .scheduler
            .wake_held(&mut self.memory, now, hold, check)
            .map_err(fault_stop)?;
        // A full check also covers Nt/KeResumeThread, including a wait
        // that was suspended when the previous minimum was computed.
        if !targeted_signal {
            idle.next_wait = summary.next_deadline;
            self.checked_waits(now);
        }
        // A targeted signal usually hands off at quantum end. It can also
        // uncover a timeout, e.g. one object was set but WaitAll needs more.
        // That worker needs notification now. A running waiter owns its worker.
        if targeted_signal && hold.is_some() && !summary.immediate {
            return Ok(Readied::default());
        }
        Ok(self.ready_workers(now, idle))
    }

    /// Route new work to sleeping workers and preempt lower-priority
    /// execution independently. A registered input timer needs no reminder.
    fn ready_workers(&self, now: u64, idle: &idle::Idle) -> Readied {
        let (wake, preempt) =
            self.kernel
                .scheduler
                .worker_masks::<WORKERS>(now, |worker, index, thread| {
                    idle.covers(
                        worker,
                        index,
                        thread,
                        self.kernel.scheduler.eligible_at(thread),
                        now,
                        &self.memory,
                    )
                });
        Readied { wake, preempt }
    }

    /// The current time, and the workers to wake when waits were settled
    fn housekeeping(&mut self, idle: &mut idle::Idle) -> Result<(u64, Readied), Stop> {
        if let Some(reason) = self.memory.gpu_failure() {
            return Err(Stop::RendererFailed(reason.into()));
        }
        self.kernel.clock.refresh();
        let now = self.kernel.clock.system_time();
        if self.housekeeping_seen != 0 && now - self.housekeeping_seen > self.housekeeping_gap.0 {
            self.housekeeping_gap = (
                now - self.housekeeping_seen,
                self.kernel.clock.elapsed_nanos() as f32 / 1e9,
            );
        }
        self.housekeeping_seen = now;
        // While running, newly eligible waits come from a worker return or
        // a resume (which requests a full sweep). No thread scan per pick.
        debug_assert!(self
            .kernel
            .scheduler
            .earliest_deadline()
            .is_none_or(|t| idle.next_wait.is_some_and(|bound| bound <= t)));
        let gpu_irq = self
            .kernel
            .graphics
            .gpu_thread
            .as_ref()
            .is_some_and(|thread| thread.has_interrupts());
        let ready = self.service_at(now, gpu_irq, idle)?;
        Ok((now, ready))
    }

    fn service_at(
        &mut self,
        now: u64,
        gpu_irq: bool,
        idle: &mut idle::Idle,
    ) -> Result<Readied, Stop> {
        let due = !self.wake_pending
            && (self
                .next_device_event()
                .is_some_and(|deadline| deadline <= now)
                || idle.next_wait.is_some_and(|deadline| deadline <= now));
        // An early IRQ neither shifts device boundaries nor counts as a wait check.
        let first = self.last_housekeeping == 0;
        let previous = self.last_housekeeping / HOUSEKEEPING_TICKS;
        let current = now / HOUSEKEEPING_TICKS;
        let periodic = now >= self.next_wait_check;
        if !first && previous == current && !self.wake_pending && !gpu_irq && !due && !periodic {
            if super::profile_hints() {
                self.kernel.scheduler.sync_stats.rechecks.skipped_service += 1;
            }
            return Ok(Readied::default());
        }
        self.last_housekeeping = now;
        if let Some(controls) = &self.controls {
            self.kernel.input.service(controls, now);
        }
        let interrupt = self.poll_graphics(now).map_err(fault_stop)?;
        if std::mem::take(&mut self.wake_pending) || due || periodic {
            return self.settle_waits(now, idle);
        }
        if let Some(event) = interrupt {
            // A GPU signal by itself is local to the interrupt stub. It
            // cannot move the deadline for unannounced guest stores.
            let check = crate::kernel::scheduler::WakeCheck::GraphicsInterrupt(event);
            return self.settle_waits_after(now, None, check, idle);
        }
        Ok(Readied::default())
    }

    /// How long idle `worker` may sleep: until the nearest deadline, timer, vertical blank, or
    /// its own held/polling thread expiry, rounded up to at least 1 µs so sub-microsecond
    /// remainders never spin-hammer the kernel lock with `Duration::ZERO`.
    fn idle_wait_for(&self, worker: usize, now: u64) -> Duration {
        let nearest = self
            .next_device_event()
            .into_iter()
            .chain(self.kernel.scheduler.idle_deadline(worker, WORKERS, now))
            .min()
            .unwrap_or(u64::MAX);
        idle::until(now, nearest).min(IDLE_WAIT)
    }
}

fn fault_stop(fault: frey_cpu::memory::MemoryFault) -> Stop {
    Stop::Cpu {
        exit: Exit::MemoryFault(fault),
        pc: 0,
        thread: 0,
    }
}

/// One worker: pick a thread, run its quantum, give it back, until the run stops
fn run_worker(
    worker: usize,
    mut view: GuestMemory,
    cpu: &mut SharedJitWorker<GuestMemory>,
    observer: &mut Observer,
    ring: &mut Ring,
    counts: &mut Vec<u64>,
    run: &Run,
) {
    // Guest stores in program order as other workers see them (titles count on it)
    frey_cpu::jit::set_ordered_stores(true);
    WORKER_NUMBER.with(|number| number.set(Some(worker)));
    let sampler = stall_stacks::enabled()
        .then(|| stall_stacks::register(worker))
        .flatten();
    let mut dispatch = Dispatch::default();
    // Worker-local boxed ThreadState swapped in O(1) with `thread.state` at pick/finish.
    let mut state = Box::new(ThreadState::default());
    run.fast.reset_counts(counts);
    // The lock kept from giving a thread back to the next pick: one round trip a quantum
    let mut held = None;
    loop {
        if view.xma_ready() {
            drop(held.take());
            match view.service_xma() {
                Ok(service) => {
                    if service.wrote_memory {
                        // Context words and the output ring can change without
                        // a guest thread blocked in XMABlockWhileInUse.
                        run.wake.notify_cpu(&view, run.fast, false);
                    }
                    if service.wake {
                        let mut guard = run.lock();
                        guard.system.wake_pending = true;
                        held = Some(guard);
                    }
                }
                Err(fault) => {
                    run.lock().stop.get_or_insert(fault_stop(fault));
                    run.wake.notify_all();
                    return;
                }
            }
        }
        let seen = run.wake.seen(worker);
        let (choice, began) = pick(run, held.take(), worker, &mut dispatch, &mut state);
        let timeout = |duration| WaitTime { began, duration };
        match choice {
            Pick::Stop => return,
            Pick::Backoff(wait) => {
                idle(run, worker, seen, timeout(wait), SleepKind::Backoff, &view);
                let current = run.wake.seen(worker);
                dispatch.probe =
                    current.progress != seen.progress || current.cpu_progress != seen.cpu_progress;
                crate::kernel::sync_stats::recheck(current.worker != seen.worker, dispatch.probe);
            }
            Pick::Idle(wait) => idle(run, worker, seen, timeout(wait), SleepKind::Idle, &view),
            Pick::Retry => continue,
            Pick::Fence(wait, fence) => {
                idle(
                    run,
                    worker,
                    seen,
                    timeout(wait),
                    SleepKind::Fence(fence.watch),
                    &view,
                );
                dispatch.fence = Some((seen, fence));
            }
            Pick::Observed(wait, inputs) => {
                doing(worker, 3);
                let since = now();
                run.wake
                    .wait_for_inputs(worker, seen, timeout(wait), inputs, &view, run.fast);
                WorkerTime::add(&run.time.idle, since);
            }
            Pick::Thread {
                stack,
                tick,
                observe_resume,
                index,
                kthread,
                sliced,
                probing,
            } => {
                crate::kernel::sync_stats::set_thread(
                    WORKER_STATES[worker].thread_id.load(Ordering::Relaxed),
                );
                observer.reset(stack, tick);
                if observe_resume {
                    observer.begin_continuation(&state, &view);
                }
                // Debugging (env FREY_PARALLEL_SERIAL=1): one quantum at a time (the workers'
                // scheduling without guest code running at once)
                let _serial =
                    serial().then(|| SERIAL.lock().unwrap_or_else(|poison| poison.into_inner()));
                ring.record(Event::Pick { thread: index });
                doing(worker, RUNNING_GUEST_CODE);
                if let Some(lock) = super::spin_trace::target() {
                    use frey_cpu::memory::Memory;
                    let kthread = view
                        .read_u32(state.gpr[13] as u32 + crate::kernel::layout::pcr::CURRENT_THREAD)
                        .unwrap_or(0);
                    if view
                        .read_u32(lock)
                        .is_ok_and(|owner| owner == kthread && owner != 0)
                    {
                        super::spin_trace::note(lock, kthread, || {
                            format!(
                                "holder resumed on worker {worker} (index {index}, pc {:08X})",
                                state.pc
                            )
                        });
                    }
                }
                if let Some(sampler) = &sampler {
                    sampler.quantum_began();
                }
                let quantum = run_quantum(
                    run, worker, cpu, &mut view, ring, counts, index, kthread, &mut state,
                    observer, sliced, probing,
                );
                let stacks = sampler
                    .as_ref()
                    .and_then(|sampler| sampler.quantum_ended(cpu.host_code_range()));
                for record in frey_cpu::jit::trace::take_traces() {
                    ring.record_at(
                        record.nanos,
                        Event::Trace {
                            thread: index,
                            record,
                        },
                    );
                }
                for write in crate::memory::watched::take_watched_writes() {
                    ring.record_at(
                        write.nanos,
                        Event::Write {
                            thread: index,
                            write,
                        },
                    );
                }
                if quantum.nanos >= 100_000_000 {
                    super::spin_trace::dump(&format!(
                        "worker {worker}, guest thread index {index}: a quantum of {:.0} ms",
                        quantum.nanos as f64 / 1e6
                    ));
                }
                journal(quantum.nanos, WORKER_JOURNAL_NANOS, || {
                    format!(
                        "worker {worker} ran guest thread index {index} {:.1} ms ({} instructions, ended at {:08X}, spin lock {}; compiled {} blocks in {:.1} ms, interpreted {}, slow reads {}, slow writes {}); others now: {}",
                        quantum.nanos as f64 / 1e6,
                        quantum.steps,
                        state.pc,
                        crate::system::fast_calls::last_contended_spin_lock(),
                        quantum.slow.compiles,
                        quantum.slow.compile_nanos as f64 / 1e6,
                        quantum.slow.fallbacks,
                        quantum.slow.slow_reads,
                        quantum.slow.slow_writes,
                        others(worker)
                    ) + &stacks.map_or(String::new(), |stacks| format!("; host stacks:{stacks}"))
                });
                ring.record(Event::GiveBack {
                    thread: index,
                    pc: state.pc,
                    steps: quantum.steps,
                });
                held = Some(finish(run, index, &mut state, quantum));
            }
        }
    }
}

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> bool {
    static SERIAL_RUN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SERIAL_RUN.get_or_init(|| std::env::var("FREY_PARALLEL_SERIAL").as_deref() == Ok("1"))
}

/// Sleeps until an event after `seen` or `wait` (none for zero), timed
fn idle(run: &Run, worker: usize, seen: Seen, wait: WaitTime, kind: SleepKind, view: &GuestMemory) {
    if wait.duration.is_zero() {
        return;
    }
    doing(worker, 3);
    let since = now();
    run.wake.wait_after(worker, seen, wait, kind, view);
    let slept = now().saturating_sub(since);
    journal(slept, WORKER_JOURNAL_NANOS, || {
        format!(
            "worker {worker} slept {:.1} ms (asked {:.1} ms)",
            slept as f64 / 1e6,
            wait.duration.as_secs_f64() * 1e3
        )
    });
    WorkerTime::add(&run.time.idle, since);
}

#[derive(Default)]
struct Dispatch {
    /// Diagnostic only. Do not join picks across a worker run boundary.
    previous_empty: bool,
    cursor: usize,
    probe: bool,
    /// Valid for the very next scheduling decision only.
    fence: Option<(Seen, idle::FenceWait)>,
}

impl Dispatch {
    fn choose(
        &mut self,
        system: &System,
        worker: usize,
        now: u64,
    ) -> Result<Option<(usize, bool)>, Pick> {
        let scheduler = &system.kernel.scheduler;
        let mut cursor = self.cursor;
        let probe = std::mem::take(&mut self.probe);
        let Some((index, sliced)) = scheduler.pick_for(now, worker, WORKERS, &mut cursor) else {
            return Ok(None);
        };
        let thread = &scheduler.threads[index];
        if thread.tick_wait.is_none() && thread.backoff_until > now {
            // A speculative CPU handoff already led straight back to this
            // delay. Only suppress further speculation on a lone caller.
            if thread.delay_probe.repeated && !scheduler.has_ready_peer(index, worker, WORKERS, now)
            {
                let retry = idle::until(now, thread.backoff_until);
                return Err(Pick::Idle(retry.min(system.idle_wait_for(worker, now))));
            }
            if probe {
                self.cursor = cursor;
                return Ok(Some((index, sliced)));
            }
            // A timer, hold or input deadline can precede this worker's
            // first backoff expiry. Reconsider all of them before committing.
            let earliest = scheduler
                .threads
                .iter()
                .filter(|t| {
                    t.runs_on(worker, WORKERS)
                        && t.runnable()
                        && !t.running()
                        && scheduler.eligible_at(t) <= now
                        && t.backoff_until > now
                })
                .map(|t| t.backoff_until)
                .min()
                .unwrap_or(scheduler.threads[index].backoff_until);
            let delay = idle::until(now, earliest);
            return Err(Pick::Backoff(delay.min(system.idle_wait_for(worker, now))));
        }
        self.cursor = cursor;
        Ok(Some((index, sliced)))
    }
}

/// Return the scheduling decision and its monotonic origin. The sample
/// immediately precedes the guest clock refresh under the kernel lock.
fn pick<'s, 'a>(
    run: &Run<'s, 'a>,
    held: Option<Held<'s, 'a>>,
    worker: usize,
    dispatch: &mut Dispatch,
    state: &mut Box<ThreadState>,
) -> (Pick, u64) {
    let mut guard = held.unwrap_or_else(|| run.lock());
    let began = now();
    doing_at(worker, 2, began);
    let skipped_before = guard
        .system
        .kernel
        .scheduler
        .sync_stats
        .rechecks
        .skipped_service;
    let pick = pick_locked(run, &mut guard, worker, dispatch, state, began);
    guard.idle.record_pick(worker, &pick);
    let ended = now();
    let held = ended.saturating_sub(began);
    run.time.locked_picks.fetch_add(held, Ordering::Relaxed);
    note_hold(guard.system, 0, held, ended);
    if super::profile_hints() {
        let empty = !matches!(pick, Pick::Thread { .. } | Pick::Stop);
        if empty && dispatch.previous_empty {
            let r = &mut guard.system.kernel.scheduler.sync_stats.rechecks;
            r.after_empty(r.skipped_service != skipped_before, held);
        }
        dispatch.previous_empty = empty;
    }
    let counter = if matches!(pick, Pick::Thread { .. }) {
        &run.time.picks
    } else {
        let counts = &mut guard.system.kernel.scheduler.sync_stats.no_dispatch;
        counts[match pick {
            Pick::Idle(_) => 0,
            Pick::Backoff(_) => 1,
            Pick::Observed(..) => 2,
            Pick::Fence(..) => 3,
            Pick::Retry => 4,
            Pick::Stop => 5,
            Pick::Thread { .. } => unreachable!(),
        }] += 1;
        &run.time.idle_picks
    };
    counter.fetch_add(1, Ordering::Relaxed);
    (pick, began)
}

/// Records a hold of the workers' lock (`System::longest_hold`, `System::long_holds`): `site`
/// the call site, 0 for a pick
fn note_hold(system: &mut System, site: u32, nanos: u64, ended: u64) {
    // The freeze journal: holds of 5 ms and more stop every other worker's kernel calls
    if nanos >= 5_000_000 {
        let end = frey_gpu::freeze_journal::seconds();
        let name = system.site_name(site);
        frey_gpu::freeze_journal::note(end - nanos as f64 / 1e9, end, || {
            format!("kernel lock held by {name}")
        });
    }
    let at = ended as f32 / 1e9;
    let longest = system.longest_hold.entry(site).or_default();
    if nanos > longest.0 {
        *longest = (nanos, at);
    }
    if nanos >= super::LONG_HOLD_NANOS {
        if system.long_holds.len() == super::LONG_HOLDS_KEPT {
            system.long_holds.pop_front();
        }
        system.long_holds.push_back((site, nanos, at));
    }
}

/// Under the lock: whether another worker is still in a quantum it began before `over` (when
/// the run was first found over). The run then goes on for the other workers until that
/// quantum ends: stopping at once left them idle all that time, with every guest timer, wait
/// and frame behind it (NFS MW on the phone: a 740-instruction quantum took 88 ms of host time
/// while its host thread was off its core, the five other workers waited for it 58 ms and the
/// picture froze 68 ms). Quanta begun later do not extend the run, so it ends at most one
/// quantum after the long one.
fn another_quantum_before(locked: &Locked, over: u64, worker: usize) -> bool {
    locked
        .quantum_began
        .iter()
        .enumerate()
        .any(|(other, &began)| other != worker && began != 0 && began <= over)
}

fn pick_locked(
    run: &Run,
    guard: &mut Held,
    worker: usize,
    dispatch: &mut Dispatch,
    state: &mut Box<ThreadState>,
    began: u64,
) -> Pick {
    if guard.stop.is_some() {
        return Pick::Stop;
    }
    if run.over_at(began) && !another_quantum_before(guard, run.over_since(began), worker) {
        guard.stop = Some(Stop::StepLimit);
        run.wake.notify_all();
        return Pick::Stop;
    }
    let locked = &mut **guard;
    let now = match locked.system.housekeeping(&mut locked.idle) {
        Ok((now, ready)) => {
            if run.wake.load_ready() {
                run.check_completed_load(worker, guard);
            } else {
                run.notify_ready(guard.system, ready, worker);
            }
            now
        }
        Err(stop) => {
            guard.stop = Some(stop);
            run.wake.notify_all();
            return Pick::Stop;
        }
    };
    let system = &mut *guard.system;
    let fence = dispatch.fence.take();
    let choice = dispatch.choose(system, worker, now);
    if let Err(pick) = choice {
        let guard = &mut **guard;
        if let Some(next) = guard.idle.leave(worker) {
            guard.idle.handoff(next, now, guard.system, run.wake);
        }
        return pick;
    }
    let Ok(Some((index, sliced))) = choice else {
        let plan = guard.idle.plan(guard.system, worker, now);
        let shared = plan
            .global
            .into_iter()
            .chain(guard.system.next_device_event())
            .min();
        guard.idle.notify(plan.ready, run.wake);
        return Pick::Idle(guard.idle.enter(worker, now, shared, plan.local, run.wake));
    };
    let guard = &mut **guard;
    let system = &mut *guard.system;
    if let Some((seen, fence)) = fence {
        if run.wake.fence_uninterrupted(worker, seen) {
            if let Some(plan) = fence.remaining(system, worker, index, now) {
                system.kernel.scheduler.sync_stats.fence_continuations += 1;
                let wait = guard
                    .idle
                    .enter(worker, now, plan.global, plan.local, run.wake);
                return Pick::Fence(wait, fence);
            }
        }
    }
    // A peer taking this turn must also disarm its own expired RAM watch
    // and refresh the timestamp before its first guest instruction.
    let (index, sliced) = match system.take_fence_action(worker, index, now, &mut dispatch.cursor) {
        Some(idle::FenceAction::Wait(plan, fence)) => {
            let wait = guard
                .idle
                .enter(worker, now, plan.global, plan.local, run.wake);
            return Pick::Fence(wait, fence);
        }
        Some(idle::FenceAction::RunPeer { index, sliced }) => (index, sliced),
        None => (index, sliced),
    };
    if let Some(next) = guard.idle.leave(worker) {
        guard.idle.handoff(next, now, system, run.wake);
    }
    if let Some(wait) = system.kernel.scheduler.threads[index].tick_wait.as_ref() {
        let remaining = system.kernel.scheduler.threads[index]
            .backoff_until
            .saturating_sub(now);
        if remaining > 0 && wait.valid(&system.memory, run.fast) {
            if let Some(pick) = system.observed_pick(run.fast, worker, index, now) {
                return pick;
            }
        }
        system.kernel.scheduler.threads[index].cancel_tick_wait();
        // Housekeeping may be throttled across a millisecond boundary.
        if remaining == 0 {
            if let Err(fault) = system.refresh_time_stamp(now) {
                guard.stop = Some(fault_stop(fault));
                run.wake.notify_all();
                return Pick::Stop;
            }
        }
    }
    let time_base_anchor = system.kernel.clock.time_base_anchor();
    // The highest ready thread can yield this turn to a peer at a GPU fence.
    run.wake.dispatched(worker);
    let thread = &mut system.kernel.scheduler.threads[index];
    system
        .kernel
        .scheduler
        .issue
        .begin(thread.processor(), &system.kernel.clock, now);
    thread.dispatched();
    thread.start_on_worker();
    if matches!(thread.status, ThreadStatus::PendingLoad(_)) {
        thread.status = ThreadStatus::Ready;
    }
    thread.held_for = None;
    let kthread = thread.block.kthread;
    let shown = &WORKER_STATES[worker];
    shown.kthread.store(kthread, Ordering::Relaxed);
    shown.thread_id.store(thread.block.id, Ordering::Relaxed);
    guard.quantum_began[worker] = began;
    let probing = thread.backoff_until > 0;
    std::mem::swap(&mut thread.state, state);
    state.time_base = time_base_anchor;
    Pick::Thread {
        stack: [thread.block.stack_limit, thread.block.stack_base],
        tick: system.kernel.variables.tick_count_address(),
        observe_resume: thread.observe_resume,
        index,
        kthread,

        sliced,
        probing,
    }
}

/// Guest code of thread `index` for a quantum, without the lock except for its kernel calls
#[allow(clippy::too_many_arguments)]
fn run_quantum(
    run: &Run,
    worker: usize,
    cpu: &mut SharedJitWorker<GuestMemory>,
    view: &mut GuestMemory,
    ring: &mut Ring,
    counts: &mut [u64],
    index: usize,
    kthread: u32,
    state: &mut ThreadState,
    observer: &mut Observer,
    sliced: bool,
    probing: bool,
) -> Quantum {
    let began = now();
    RUN_BEGAN.set(began);
    frey_cpu::jit::take_slow_work();
    // The quantum's time outside the kernel's lock counts as guest code (`ended`)
    let kernel_before = run.time.in_kernel();
    let ended = |run: &Run| {
        let nanos = now().saturating_sub(began);
        let kernel = run.time.in_kernel().saturating_sub(kernel_before);
        run.time
            .guest
            .fetch_add(nanos.saturating_sub(kernel), Ordering::Relaxed);
        nanos
    };
    let before = state.retired_instructions;
    let mut steps = 0;
    let mut reason = TurnEnd::Budget;
    let mut pending_load = None;
    let mut stop = None;
    let mut spin_hints = 0;
    let mut previous_fence = None;
    let initial_budget = if probing { QUANTUM } else { WORKER_QUANTUM };
    let mut budget = initial_budget;
    let slice = if sliced { PREEMPTION_SLICE } else { u64::MAX };
    // A thread of a higher priority is ready for the processor and this one may be switched
    // out (not at DPC level: NT switches threads below it only)
    let preempted = |state: &ThreadState, view: &mut GuestMemory| {
        run.higher_priority_ready(worker, sliced) && !raised_irql(state, view)
    };
    // A failed spin lock of an earlier quantum says nothing about this one
    crate::system::fast_calls::clear_contended_spin_lock();
    if !observer.observing() {
        observer.begin_resume(state, view, |site| run.fast.at(site));
    }
    loop {
        if steps >= budget {
            // At DPC level no other thread of the processor may run (code guards per-processor
            // data by raising the IRQL alone): the quantum goes on until it is lowered
            if budget < RAISED_IRQL_LIMIT && raised_irql(state, view) {
                budget += WORKER_QUANTUM;
                continue;
            }
            break;
        }
        // A handled call stays in guest code. Only the `sc` that exits can leave work pending.
        let mut sc = PendingCall::Untried;
        let mut call =
            |observer: &mut Observer, state: &mut ThreadState, view: &mut GuestMemory, site| {
                call_at_sc(
                    run, ring, counts, index, kthread, state, view, site, observer, &mut sc,
                )
            };
        let (ran, exit) = if observer.observing() {
            observer.run_step(state, view, call)
        } else if CALLS_AT_SC.with(|on| *on) {
            let mut hook = |state: &mut ThreadState, view: &mut GuestMemory, site| {
                call(observer, state, view, site)
            };
            cpu.run_with_calls(state, view, (budget - steps).min(slice), Some(&mut hook))
        } else {
            cpu.run(state, view, (budget - steps).min(slice))
        };
        steps += ran;
        // Retired instructions already include the hints. Keep their count
        // separate so a faster host cannot hide extra spins in useful work.
        let hints = std::mem::take(&mut state.yield_hints);
        spin_hints += hints;
        // A taken branch can call a helper, replace the address or change
        // a counter before reaching the next hint. Only offer the fence to
        // the scheduler after another real turn confirms the same inputs.
        let load = std::mem::take(&mut state.poll_load);
        let Some(exit) = exit else {
            if load[0] != 0 {
                if state.reservation.size == 0
                    && view.peek_u32(state.pc) == Some(frey_cpu::state::YIELD_HINT)
                    && super::poll::passive_irql(state, view).is_some()
                {
                    let current = (
                        crate::kernel::scheduler::RetryRegisters::from(&*state),
                        load,
                    );
                    if previous_fence.as_ref() == Some(&current)
                        && view
                            .fence_watch(load)
                            .is_some_and(|watch| watch.unchanged(view))
                    {
                        state.poll_load = load;
                        break;
                    }
                    previous_fence = Some(current);
                } else {
                    previous_fence = None;
                }
                if ran == 0 && hints == 0 && steps < budget {
                    continue;
                }
            } else {
                previous_fence = None;
            }
            // A slice ran out before the budget: the quantum goes on unless it is preempted
            if steps < budget && (ran > 0 || hints > 0) {
                if preempted(state, view) {
                    PREEMPTIONS.fetch_add(1, Ordering::Relaxed);
                    reason = TurnEnd::Preempted;
                    break;
                }
                // Generated code consumed a guest yield hint. Check the real
                // path at this existing preemption boundary before continuing.
                if hints != 0 && !observer.observing() && load[0] == 0 {
                    observer.begin_ram(state, view);
                }
                continue;
            }
            // The budget ran out in guest code: at DPC level the quantum goes on (the check
            // above extends the budget), as after a reported hint. Ending it there took the
            // processor from a thread holding a spin lock: another thread of the processor
            // then spun out its whole extension on that lock (GoW: 150–200 ms freezes)
            if (ran > 0 || hints > 0) && steps < RAISED_IRQL_LIMIT && raised_irql(state, view) {
                continue;
            }
            break;
        };
        previous_fence = None;
        // Keep the load at its original PC, with no retired step or spin penalty.
        // Other threads on this processor may run only below dispatch level.
        if let Exit::PendingLoad { page } = exit {
            let wake = (!raised_irql(state, view)).then(|| {
                let ready = Arc::new(AtomicBool::new(false));
                pending_load = Some(ready.clone());
                let workers = run.wake.clone();
                move || {
                    ready.store(true, Ordering::Release);
                    workers.notify_load(worker);
                }
            });
            view.await_load(page, wake);
            if let Some(reason) = view.gpu_failure() {
                pending_load = None;
                stop = Some(Stop::RendererFailed(reason.into()));
                break;
            }
            if pending_load.is_some() {
                break;
            }
            continue;
        }
        if !exit.after_instruction() {
            steps += 1;
        }
        if exit == Exit::Yield {
            spin_hints += 1;
            if observer.pending.is_some() {
                reason = TurnEnd::Handoff;
                break;
            }
            if steps < budget {
                observer.after_hint(state, view);
            }
        }
        let handled = matches!(exit, Exit::CallHandled { .. });
        match handle_exit(
            run, worker, view, ring, counts, index, kthread, state, exit, sc,
        ) {
            // Back from a kernel call: a look for a preemption costs nothing here
            AfterExit::Continue | AfterExit::WakeHold if preempted(state, view) => {
                PREEMPTIONS.fetch_add(1, Ordering::Relaxed);
                reason = TurnEnd::Preempted;
                break;
            }
            AfterExit::Continue => doing(worker, RUNNING_GUEST_CODE),
            AfterExit::WakeHold => {
                budget = budget.min(steps + QUANTUM);
                doing(worker, RUNNING_GUEST_CODE);
            }
            // Yields and spin lock retries at DPC level go on too (waits at DPC level do not
            // occur: NT forbids them)
            AfterExit::End(_) if steps < RAISED_IRQL_LIMIT && raised_irql(state, view) => {
                doing(worker, RUNNING_GUEST_CODE)
            }
            AfterExit::End(end) => {
                reason = if handled { observer.turn_end } else { end };
                break;
            }
            AfterExit::Blocked => {
                reason = TurnEnd::Blocked;
                break;
            }
            AfterExit::Stop(reason) => {
                stop = Some(reason);
                break;
            }
        }
    }
    Quantum {
        nanos: ended(run),
        slow: frey_cpu::jit::take_slow_work(),
        before,
        steps,
        hints: spin_hints,
        reason: if stop.is_some() {
            TurnEnd::Stop
        } else if pending_load.is_some() {
            TurnEnd::PendingLoad
        } else {
            reason
        },
        tick_wait: observer.pending.take(),
        stop,
        pending_load,
    }
}

/// An exit of guest code: spin hints cost part of the quantum (no lock); debug prints and
/// kernel calls go to the kernel under the lock; anything else stops the run
/// Whether the thread runs at DPC level or above (its PCR's IRQL byte)
fn raised_irql(state: &ThreadState, view: &mut GuestMemory) -> bool {
    use frey_cpu::memory::Memory;
    let address = state.gpr[13] as u32 + crate::kernel::layout::pcr::CURRENT_IRQL;
    view.read_u8(address)
        .is_ok_and(|irql| irql >= DISPATCH_LEVEL)
}

#[allow(clippy::too_many_arguments)]
/// A wait made at raised IRQL (NT forbids it; titles may still do it): logged once per call
/// site, with the caller
fn note_raised_wait(site: u32, lr: u32) {
    static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|poison| poison.into_inner());
    if !seen.contains(&site) {
        seen.push(site);
        eprintln!("warning: a thread waited at raised IRQL (call at {site:08X}, lr {lr:08X})");
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_exit(
    run: &Run,
    worker: usize,
    view: &mut GuestMemory,
    ring: &mut Ring,
    counts: &mut [u64],
    index: usize,
    kthread: u32,
    state: &mut ThreadState,
    exit: Exit,
    pending: PendingCall,
) -> AfterExit {
    if let Exit::CallHandled { .. } = exit {
        return AfterExit::End(TurnEnd::Handoff);
    }
    if exit == Exit::Yield {
        return AfterExit::Continue;
    }
    if let Exit::SystemCall { .. } = exit {
        let site = state.pc.wrapping_sub(4);
        WORKER_STATES[worker]
            .call_site
            .store(site, Ordering::Relaxed);
        let arguments = [
            state.gpr[3] as u32,
            state.gpr[4] as u32,
            state.gpr[5] as u32,
        ];
        let fast = run.fast.has(site);
        ring.record(Event::Call {
            thread: index,
            site,
            arguments,
            fast,
        });
        let result = match pending {
            PendingCall::Untried => {
                run.fast
                    .run(site, Some(kthread), state, view, counts, run.time)
            }
            PendingCall::Kernel => None,
            PendingCall::Fault(fault) => Some(Err(fault)),
        };
        if let Some(result) = result {
            return match result {
                Ok(
                    FastExit::Continue
                    | FastExit::Query(_)
                    | FastExit::NotifyEmpty { .. }
                    | FastExit::Released
                    | FastExit::Acquired { .. }
                    | FastExit::AcquiredFirst { .. }
                    | FastExit::Missed { .. },
                ) => AfterExit::Continue,
                Ok(FastExit::EndQuantum) => AfterExit::End(TurnEnd::LockRetry),
                Ok(FastExit::Yield { delay, .. }) => AfterExit::End(if delay {
                    TurnEnd::DelayZero
                } else {
                    TurnEnd::Yield
                }),
                Err(fault) => AfterExit::Stop(Stop::Cpu {
                    exit: Exit::MemoryFault(fault),
                    pc: site,
                    thread: run.lock().system.kernel.scheduler.threads[index].block.id,
                }),
            };
        }
    }
    let mut guard = run.lock();
    doing(worker, 5);
    let locked = &mut *guard;
    let system = &mut *locked.system;
    if exit
        == (Exit::Trap {
            word: DEBUG_PRINT_TRAP,
        })
    {
        system.debug_print(state);
        state.pc = state.pc.wrapping_add(4);
        return AfterExit::Continue;
    }
    let thread = system.kernel.scheduler.threads[index].block.id;
    if let Exit::MemoryFault(fault) = exit {
        if system.resolve_user_fault(index, state, fault) {
            return AfterExit::Continue;
        }
    }
    let Exit::SystemCall { .. } = exit else {
        return AfterExit::Stop(Stop::Cpu {
            exit,
            pc: state.pc,
            thread,
        });
    };
    run.time.calls.fetch_add(1, Ordering::Relaxed);
    let call_site = state.pc.wrapping_sub(4);
    let caller = state.lr as u32;
    let first_argument = state.gpr[3] as u32;
    let import_slot = system.import_by_site.get(&call_site).copied();
    let began = now();
    // Disk reads (NtReadFile / NtReadFileScatter) can take tens of milliseconds on mobile
    // storage: prepare file state under the kernel lock, then release the lock for storage I/O
    // and guest memory writes so the other 5 CPU workers do not stall.
    let read_target =
        if !system.trace.imports_enabled() && call_site != system.kernel.thread_exit_stub {
            import_slot.and_then(|slot| match system.imports[slot].import.name {
                Some("NtReadFile") => Some((
                    slot,
                    crate::hle::xboxkrnl::files::FileBuffer::Buffer(state.gpr[8] as u32),
                )),
                Some("NtReadFileScatter") => Some((
                    slot,
                    crate::hle::xboxkrnl::files::FileBuffer::Segments(state.gpr[8] as u32),
                )),
                _ => None,
            })
        } else {
            None
        };
    if let Some((slot, target)) = read_target {
        system.imports[slot].calls += 1;
        if matches!(target, crate::hle::xboxkrnl::files::FileBuffer::Segments(_)) {
            system.kernel.note_once(
                "NtReadFileScatter: 4 KiB per element, the address in its low word (assumed as on Win32)",
            );
        }
        let prepared = {
            let mut call = crate::hle::Call {
                state,
                memory: &mut system.memory,
                data: &mut system.data,
                kernel: &mut system.kernel,
                image: &system.image,
            };
            crate::hle::xboxkrnl::files::prepare_read_file(&mut call, target)
        };
        let held = now().saturating_sub(began);
        let entry = system.locked_call_time.entry(call_site).or_default();
        entry.0 += 1;
        entry.1 += held;
        note_hold(system, call_site, held, run.started);
        let to_stop = |failure: crate::hle::Failure, system: Option<&System>| -> AfterExit {
            let import = || match system {
                Some(system) => system.imports[slot].import.clone(),
                None => run.lock().system.imports[slot].import.clone(),
            };
            AfterExit::Stop(match failure {
                crate::hle::Failure::Memory(fault) => Stop::Cpu {
                    exit: Exit::MemoryFault(fault),
                    pc: call_site,
                    thread,
                },
                crate::hle::Failure::Unsupported(reason) => Stop::ImportFailed {
                    import: import(),
                    reason,
                    thread,
                },
                crate::hle::Failure::TitleStopped(reason) => Stop::TitleStopped {
                    import: import(),
                    reason,
                    caller,
                    thread,
                },
            })
        };
        match prepared {
            Ok(Ok(prepared)) => {
                drop(guard);
                if let Err(failure) =
                    crate::hle::xboxkrnl::files::execute_prepared_read(&prepared, view)
                {
                    return to_stop(failure, None);
                }
                if prepared.notify.needed() {
                    let mut guard = run.lock();
                    let locked = &mut *guard;
                    let system = &mut *locked.system;
                    let event = system.kernel.handles.object(prepared.notify.event);
                    match crate::hle::xboxkrnl::files::finish_prepared_read(
                        &prepared,
                        &mut system.memory,
                        &mut system.kernel,
                    ) {
                        Ok(crate::hle::Outcome::Return(value)) => {
                            state.gpr[3] = value;
                            state.pc = caller;
                            let now = system.kernel.clock.deadline_time();
                            let check = crate::kernel::scheduler::WakeCheck::FileCompletion {
                                thread,
                                site: call_site,
                                caller,
                                event,
                            };
                            match system.settle_waits_after(now, None, check, &mut locked.idle) {
                                Ok(ready) => run.notify_ready(system, ready, worker),
                                Err(stop) => return AfterExit::Stop(stop),
                            }
                        }
                        Ok(_) => {}
                        Err(failure) => return to_stop(failure, Some(system)),
                    }
                    return AfterExit::Continue;
                }
                state.gpr[3] = if prepared.pending {
                    crate::hle::status::PENDING as u64
                } else {
                    crate::hle::status::SUCCESS as u64
                };
                state.pc = caller;
                return AfterExit::Continue;
            }
            Ok(Err(crate::hle::Outcome::Return(value))) => {
                state.gpr[3] = value;
                state.pc = caller;
                return AfterExit::Continue;
            }
            Ok(Err(_)) => return AfterExit::Continue,
            Err(failure) => return to_stop(failure, Some(system)),
        }
    }
    let mut after = if call_site == system.kernel.thread_exit_stub {
        match system.exit_thread(index, state.gpr[3] as u32) {
            Some(stop) => AfterExit::Stop(stop),
            None => AfterExit::Blocked,
        }
    } else {
        match system.call_import(index, state, call_site) {
            AfterCall::Continue => AfterExit::Continue,
            // A wait (the scheduler holds the thread as waiting) ends the quantum even at
            // raised IRQL: going on ran guest code the scheduler thought stopped, and the
            // stale wait later wrote its status into r3 in the middle of other code
            AfterCall::EndQuantum(_) if !system.kernel.scheduler.threads[index].runnable() => {
                if raised_irql(state, view) {
                    note_raised_wait(call_site, state.lr as u32);
                }
                AfterExit::Blocked
            }
            AfterCall::EndQuantum(reason) => AfterExit::End(reason),
            AfterCall::Stop(stop) => AfterExit::Stop(stop),
        }
    };
    // The call may have readied threads: their waits are settled now and only the workers
    // that got one to run are woken (this one looks for itself at its next pick)
    if std::mem::take(&mut system.wake_pending) {
        let now = system.kernel.clock.deadline_time();
        let import = import_slot.and_then(|slot| system.imports[slot].import.name);
        let event = match (import, &after) {
            (
                Some("KeSetEvent" | "KeReleaseSemaphore" | "KeReleaseMutant"),
                AfterExit::Continue,
            ) => Some(first_argument),
            (
                Some("NtSetEvent" | "NtReleaseSemaphore" | "NtReleaseMutant"),
                AfterExit::Continue,
            ) if state.gpr[3] == u64::from(crate::hle::status::SUCCESS) => {
                system.kernel.handles.object(first_argument)
            }
            _ => None,
        };
        use crate::kernel::scheduler::WakeCheck;
        // Only a handoff yields. Recursive and uncontended releases return normally.
        let check = if matches!(
            (import, &after),
            (Some("RtlLeaveCriticalSection"), AfterExit::End(_))
        ) {
            WakeCheck::SectionReleased {
                thread,
                caller,
                section: first_argument,
            }
        } else {
            WakeCheck::GuestCall {
                thread,
                site: call_site,
                caller,
                event,
            }
        };
        match system.settle_waits_after(now, Some(index), check, &mut locked.idle) {
            Ok(ready) => run.notify_ready(system, ready, worker),
            Err(stop) => return AfterExit::Stop(stop),
        }
        let quanta = system.kernel.scheduler.threads[index].quanta;
        if matches!(after, AfterExit::Continue)
            && system.kernel.scheduler.held_for_quantum(index, quanta)
        {
            after = AfterExit::WakeHold;
        }
    }
    let ended = now();
    let held = ended.saturating_sub(began);
    let entry = system.locked_call_time.entry(call_site).or_default();
    entry.0 += 1;
    entry.1 += held;
    note_hold(system, call_site, held, ended);
    after
}

thread_local! {
    /// Fast kernel calls made at their `sc` (`call_at_sc`); off with FREY_NO_CALLS_AT_SC=1
    static CALLS_AT_SC: bool = std::env::var("FREY_NO_CALLS_AT_SC").is_err();
}

/// The JIT's call hook (`frey_cpu::jit::CallHook`): a call with a fast form made where its `sc`
/// runs. On a decline or fault, let `handle_exit` journal the call and finish it once.
#[allow(clippy::too_many_arguments)]
fn call_at_sc(
    run: &Run,
    ring: &mut Ring,
    counts: &mut [u64],
    index: usize,
    kthread: u32,
    state: &mut ThreadState,
    view: &mut GuestMemory,
    site: u32,
    observer: &mut Observer,
    pending: &mut PendingCall,
) -> CallAnswer {
    let arguments = [
        state.gpr[3] as u32,
        state.gpr[4] as u32,
        state.gpr[5] as u32,
    ];
    *pending = match run
        .fast
        .run(site, Some(kthread), state, view, counts, run.time)
    {
        // The call has completed and its import counter has already advanced.
        // Do not read the host clock or populate the fault ring for ordinary
        // successes. An intervening call still invalidates any open proof.
        Some(Ok(FastExit::Continue)) if !ring.detailed() => {
            observer.cancel();
            return CallAnswer::Continue;
        }
        Some(Ok(exit)) => {
            let answer = observer.call(exit, arguments[0], state, view, run.fast);
            ring.record(Event::Call {
                thread: index,
                site,
                arguments,
                fast: true,
            });
            return answer;
        }
        // The object may already have changed before an output pointer faulted.
        Some(Err(fault)) => PendingCall::Fault(fault),
        None => PendingCall::Kernel,
    };
    observer.cancel();
    CallAnswer::NotHandled
}

/// Under the lock: thread `index`'s registers back to the scheduler, its accounting, the
/// run's stop
fn finish<'s, 'a>(
    run: &Run<'s, 'a>,
    index: usize,
    state: &mut Box<ThreadState>,
    quantum: Quantum,
) -> Held<'s, 'a> {
    let mut guard = run.lock();
    let began = self::now();
    let locked = &mut *guard;
    let system = &mut *locked.system;
    let now = system.kernel.clock.deadline_time();
    let instructions = state.retired_instructions - quantum.before;
    let stats = &mut system.kernel.scheduler.sync_stats;
    stats.spin_hints += quantum.hints;
    quantum.reason.record(stats, quantum.tick_wait.is_some());
    let thread = &mut system.kernel.scheduler.threads[index];
    let (id, pc) = (thread.block.id, state.pc);
    std::mem::swap(&mut thread.state, state);
    system
        .kernel
        .scheduler
        .issue
        .finish(thread.processor(), &system.kernel.clock, instructions);
    let migrated = thread.return_from_worker(&mut system.memory);
    if let (Some(ready), ThreadStatus::Ready) = (quantum.pending_load, &thread.status) {
        thread.status = ThreadStatus::PendingLoad(ready);
    }
    // Only a completed guest turn may offer the counter to the next pick.
    if quantum.reason.yielded() || quantum.stop.is_some() || !thread.runnable() {
        thread.state.poll_load = [0; 2];
    }
    thread.take_satisfied_wait();
    if let Some(worker) = WORKER_ID.get() {
        let shown = &WORKER_STATES[worker];
        shown.kthread.store(0, Ordering::Relaxed);
        shown.thread_id.store(0, Ordering::Relaxed);
        locked.quantum_began[worker] = 0;
    }
    // A wait that began in this quantum may already be satisfied (signals while the registers
    // were out wait for this, `Scheduler::wake`): checked at the next pick
    let waiting = matches!(
        thread.status,
        ThreadStatus::Waiting(_) | ThreadStatus::PendingLoad(_)
    );
    thread.observe_resume = (quantum.reason == TurnEnd::Budget || quantum.tick_wait.is_some())
        && thread.runnable()
        && !waiting
        && quantum.stop.is_none();
    thread.quanta += 1;
    thread.note_end(crate::kernel::scheduler::QuantumEnd {
        at: now,
        pc,
        lr: thread.state.lr as u32,
        steps: quantum.steps,
        nanos: quantum.nanos,
        worker: WORKER_ID.get().map_or(u8::MAX, |worker| worker as u8),
        waiting,
        yielded: quantum.reason.yielded(),
    });
    // Debugging (FREY_SPIN_TRACE): the quantum of the traced lock's holder ended
    if let Some(lock) = super::spin_trace::target() {
        use frey_cpu::memory::Memory;
        let kthread = thread.block.kthread;
        if system
            .memory
            .read_u32(lock)
            .is_ok_and(|owner| owner == kthread)
        {
            let irql = system
                .memory
                .read_u8(thread.state.gpr[13] as u32 + crate::kernel::layout::pcr::CURRENT_IRQL)
                .unwrap_or(0xFF);
            let (steps, yielded, nanos) = (quantum.steps, quantum.reason.yielded(), quantum.nanos);
            let line = format!(
                "quantum ended holding it: thread {id} index {index}, waiting {waiting}, irql {irql}, pc {pc:08X}, lr {:08X}, {steps} instructions in {:.1} ms, yielded {yielded}",
                thread.state.lr as u32,
                nanos as f64 / 1e6
            );
            super::spin_trace::note(lock, kthread, || line);
        }
    }
    let spinning = !system.kernel.clock.paused()
        && quantum.reason.backoff()
        && thread.runnable()
        && !waiting
        && thread.poll_until == 0;
    let progress = (!spinning || thread.backoff_until == 0) && locked.idle.take_progress_waiters();
    if progress {
        system.kernel.scheduler.sync_stats.progress_signals += 1;
    }
    run.wake.notify_cpu(&system.memory, run.fast, progress);
    thread.delay_probe.update(
        (spinning && quantum.reason == TurnEnd::DelayZero).then_some((&thread.state, instructions)),
        thread.backoff_until > now,
    );
    if super::profile_hints() {
        let r = &mut system.kernel.scheduler.sync_stats.rechecks;
        r.repeated_zero += u64::from(thread.delay_probe.repeated);
        r.turn(id, &thread.state, quantum.hints, instructions);
    }
    thread.backoff_until = if spinning {
        // One opportunity for a peer to publish work. An earlier progress
        // signal permits a probe, and no new host timer outlives TickCount.
        system.kernel.clock.next_tick(now)
    } else {
        0
    };
    if let Some(wait) = quantum
        .tick_wait
        .filter(|_| quantum.reason.yielded() && thread.runnable() && !system.kernel.clock.paused())
    {
        let clock = &mut system.kernel.clock;
        clock.refresh();
        if let Some(left) = wait.remaining(clock.interrupt_time()) {
            thread.backoff_until = clock.system_time() + left;
            thread.tick_wait = Some(wait);
        } else {
            thread.backoff_until = 0;
            system.wake_pending = true;
        }
    }
    system.retired_instructions += instructions;
    if quantum.hints != 0 && super::profile_hints() {
        system.kernel.scheduler.sync_stats.hint_turn(
            thread.state.poll_load[0] != 0,
            quantum.hints,
            instructions,
            quantum.nanos,
        );
        *system.yield_hints.entry((id, pc)).or_default() += quantum.hints;
    }
    *system.samples.entry((id, pc)).or_default() += instructions;
    let entry = system.thread_time.entry(id).or_default();
    entry.0 += 1;
    entry.1 += instructions;
    entry.2 += quantum.nanos;
    run.steps.fetch_add(quantum.steps, Ordering::Relaxed);
    // (settled at this worker's pick, which follows with the lock still held; threads held
    // for this quantum's end run now, `WakeHold`)
    let ended = system.kernel.scheduler.threads[index].quanta - 1;
    if waiting {
        let parked = &system.kernel.scheduler.threads[index];
        locked.idle.returned(parked);
        if !system.wake_pending {
            match &parked.status {
                ThreadStatus::Waiting(wait)
                    if wait.kind == crate::kernel::scheduler::WaitKind::Delay => {}
                ThreadStatus::Waiting(wait) if wait.still_clear(&system.memory) => {
                    system.kernel.scheduler.sync_stats.clear_returns += 1;
                }
                _ => system.wake_pending = true,
            }
        }
    }
    let released = system
        .kernel
        .scheduler
        .released_workers::<WORKERS>(index, ended);
    let moved = matches!(migrated, Ok(true));
    if moved || released != 0 {
        let worker = WORKER_ID.get().unwrap_or(usize::MAX);
        let mut ready = system.ready_workers(now, &locked.idle);
        if !moved {
            ready.wake &= released;
            ready.preempt &= released;
        }
        run.notify_ready(system, ready, worker);
    }
    if let Some(stop) = quantum.stop.or_else(|| migrated.err().map(fault_stop)) {
        guard.stop.get_or_insert(stop);
        run.wake.notify_all();
    }
    run.time
        .locked_finishes
        .fetch_add(self::now().saturating_sub(began), Ordering::Relaxed);
    guard
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_earlier_peer_quanta_of_the_same_run_extend_it() {
        let mut first = crate::system::audit_deep::empty_system();
        let mut second = crate::system::audit_deep::empty_system();
        let mut a = Locked::new(&mut first);
        let mut b = Locked::new(&mut second);
        a.quantum_began[1] = 10;
        assert!(another_quantum_before(&a, 10, 0));
        assert!(!another_quantum_before(&a, 10, 1));
        assert!(!another_quantum_before(&b, 10, 0));
        b.quantum_began[1] = 11;
        assert!(!another_quantum_before(&b, 10, 0));
        assert!(another_quantum_before(&a, 10, 0));
        a.quantum_began[1] = 0;
        assert!(!another_quantum_before(&a, 10, 0));
        assert!(another_quantum_before(&b, 11, 0));
    }

    #[test]
    fn wait_bound_tracks_worker_return_targeted_signals_and_resume() {
        use crate::kernel::scheduler::{Wait, WakeCheck};
        let (mut system, _) = crate::system::audit_deep::import_test_system();
        let other = crate::system::create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            0x1000,
            0x2000,
            &[],
            false,
        )
        .unwrap();
        system.kernel.scheduler.park(0, Wait::delay(200));
        system.kernel.scheduler.threads[other].start_on_worker();
        system.kernel.scheduler.park(other, Wait::delay(100));
        let mut idle = idle::Idle::for_run(&system);
        assert_eq!(idle.next_wait, Some(200));
        let peer = &mut system.kernel.scheduler.threads[other];
        peer.return_from_worker(&mut system.memory).unwrap();
        idle.returned(peer);
        assert_eq!(idle.next_wait, Some(100));
        let signal = WakeCheck::GuestCall {
            thread: 1,
            site: 0,
            caller: 0,
            event: Some(0x1000),
        };
        system
            .settle_waits_after(30, None, signal, &mut idle)
            .unwrap();
        assert_eq!(idle.next_wait, Some(100));
        assert_eq!(system.next_wait_check, 0);
        system.kernel.scheduler.threads[other].suspend_count = 1;
        system.settle_waits(40, &mut idle).unwrap();
        assert_eq!(idle.next_wait, Some(200));
        assert_eq!(system.next_wait_check, 40 + TICKS_PER_MILLISECOND);
        system.kernel.scheduler.threads[other].suspend_count = 0;
        system.settle_waits(50, &mut idle).unwrap();
        assert_eq!(idle.next_wait, Some(100));
        system.settle_waits(100, &mut idle).unwrap();
        assert!(system.kernel.scheduler.threads[other].runnable());
        assert_eq!(idle.next_wait, Some(200));
        system.settle_waits(200, &mut idle).unwrap();
        assert_eq!(idle.next_wait, None);
    }

    #[test]
    fn periodic_sweep_counts_idle_time_between_checks() {
        let (mut system, _) = crate::system::audit_deep::import_test_system();
        system.wake_pending = false;
        system.last_housekeeping = system.kernel.clock.system_time() - TICKS_PER_MILLISECOND;
        system.checked_waits(system.last_housekeeping);
        assert_eq!(system.next_event_time(), None);
        let (now, ready) = system.housekeeping(&mut idle::Idle::default()).unwrap();
        assert_eq!(ready.wake, 1);
        assert_eq!(system.next_wait_check, now + TICKS_PER_MILLISECOND);
    }

    #[test]
    fn early_irqs_service_devices_without_advancing_or_delaying_the_sweep() {
        let (mut system, _) = crate::system::audit_deep::import_test_system();
        let mut idle = idle::Idle::default();
        let period = TICKS_PER_MILLISECOND;
        let start = system.kernel.clock.system_time().next_multiple_of(period);
        // The empty command ring records one idle round per device service.
        let rounds = |s: &System| {
            s.kernel
                .graphics
                .processor_states
                .get(&None)
                .copied()
                .unwrap_or(0)
        };
        let mut service = |now, irq| {
            let before = rounds(&system);
            let ready = system.service_at(now, irq, &mut idle).unwrap();
            (rounds(&system) - before, ready.wake)
        };
        assert_eq!(service(start, false), (1, 1));
        assert_eq!(service(start, false), (0, 0));
        for _ in 0..HOUSEKEEPING_TICKS {
            assert_eq!(service(start + 1, true), (1, 0));
        }
        assert_eq!(service(start + HOUSEKEEPING_TICKS - 1, false), (0, 0));
        assert_eq!(service(start + HOUSEKEEPING_TICKS, false), (1, 0));
        assert_eq!(service(start + period - 1, true), (1, 0));
        assert_eq!(service(start + period, false), (1, 1));
        assert_eq!(service(start + period, true), (1, 0));
    }

    #[test]
    fn late_service_covers_a_full_tick_even_across_a_device_boundary() {
        let (mut system, _) = crate::system::audit_deep::import_test_system();
        let mut idle = idle::Idle::default();
        let period = TICKS_PER_MILLISECOND;
        let start = system.kernel.clock.system_time().next_multiple_of(period);
        let mut service = |now| system.service_at(now, false, &mut idle).unwrap().wake;
        assert_eq!(service(start), 1);
        let next = start + 3 * period;
        assert_eq!(service(next - 1), 1);
        assert_eq!(service(next - 1), 0);
        assert_eq!(service(next), 0);
        assert_eq!(service(next + period - 2), 0);
        assert_eq!(service(next + period - 1), 1);
    }

    #[test]
    fn deadlines_and_pending_wakes_bypass_the_device_interval() {
        use crate::kernel::scheduler::Wait;
        let (mut system, _) = crate::system::audit_deep::import_test_system();
        let now = system
            .kernel
            .clock
            .system_time()
            .next_multiple_of(HOUSEKEEPING_TICKS);
        system.last_housekeeping = now;
        system.checked_waits(now);
        system.kernel.scheduler.park(0, Wait::delay(now + 1));
        let mut idle = idle::Idle::for_run(&system);
        assert_eq!(system.service_at(now, false, &mut idle).unwrap().wake, 0);
        assert_eq!(
            system.service_at(now + 1, false, &mut idle).unwrap().wake,
            1
        );
        assert!(system.kernel.scheduler.threads[0].runnable());
        assert_eq!(idle.next_wait, None);
        system.wake_pending = true;
        assert_eq!(
            system.service_at(now + 1, false, &mut idle).unwrap().wake,
            1
        );
        assert!(!system.wake_pending);
    }

    #[test]
    fn idle_wait_tracks_the_earliest_enabled_event() {
        let mut system = crate::system::audit_deep::empty_system();
        let now = 100;
        system.kernel.graphics.next_vblank = now + 1;
        assert_eq!(system.next_event_time(), None);
        assert_eq!(system.idle_wait_for(0, now), IDLE_WAIT);

        let deadline = now + 2 * TICKS_PER_MICROSECOND + 1;
        system.kernel.timers.arm(1, deadline, 0);
        assert_eq!(system.idle_wait_for(0, now), Duration::from_micros(3));
        system.kernel.graphics.interrupt_callback = Some((1, 0));
        assert_eq!(system.next_event_time(), Some(now + 1));
        system.kernel.graphics.next_vblank = deadline + 1;
        assert_eq!(system.next_event_time(), Some(deadline));
        assert_eq!(system.idle_wait_for(0, deadline), Duration::from_micros(1));
    }

    #[test]
    fn backoff_reserves_no_thread_and_never_outranks_new_work() {
        use crate::system::audit_deep::import_test_system;
        let (mut system, _) = import_test_system();
        let peer = crate::system::create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            0x1000,
            0x2000,
            &[],
            false,
        )
        .unwrap();
        let mut dispatch = Dispatch::default();
        system.kernel.scheduler.threads[0].backoff_until = 2100;
        system.kernel.scheduler.threads[0].priority = 10;
        system.kernel.scheduler.threads[peer].poll_until = 600;
        // This branch routes input deadline registration to its worker.
        // Neither the delayed peer nor the backoff may preempt it.
        assert_eq!(
            system
                .kernel
                .scheduler
                .worker_masks::<WORKERS>(100, |_, _, _| false),
            (1, 0)
        );
        assert!(
            matches!(dispatch.choose(&system,0,100), Err(Pick::Backoff(d)) if d == Duration::from_micros(50))
        );
        assert!(system.kernel.scheduler.threads.iter().all(|t| !t.running()));
        assert_eq!(dispatch.cursor, 0);
        dispatch.probe = true;
        assert!(matches!(dispatch.choose(&system,0,600),Ok(Some((i,_))) if i == peer));
        assert!(!dispatch.probe);
        system.kernel.scheduler.threads[peer].poll_until = 9999;
        assert!(matches!(
            dispatch.choose(&system, 0, 601),
            Err(Pick::Backoff(_))
        ));
        dispatch.probe = true;
        assert!(matches!(dispatch.choose(&system, 0, 601), Ok(Some((0, _)))));
        assert!(matches!(
            dispatch.choose(&system, 0, 2100),
            Ok(Some((0, _)))
        ));
    }

    fn peer_on_worker(system: &mut System, worker: usize) -> usize {
        let index = crate::system::create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            0x1000,
            0x2000,
            &[],
            false,
        )
        .unwrap();
        system.kernel.scheduler.threads[index].affinity = 1 << worker;
        index
    }

    #[test]
    fn a_guest_call_that_observes_elapsed_deadlines_does_not_hold_the_waiters() {
        use crate::kernel::scheduler::{Wait, WaitKind, WakeCheck};
        let (mut system, _) = crate::system::audit_deep::import_test_system();
        let peer = peer_on_worker(&mut system, 1);
        let select = peer_on_worker(&mut system, 2);
        let scheduler = &mut system.kernel.scheduler;
        scheduler.threads[0].start_on_worker();
        scheduler.park(peer, Wait::delay(100));
        scheduler.park(
            select,
            Wait {
                kind: WaitKind::Select([0; 3]),
                objects: vec![],
                deadline: Some(100),
            },
        );
        let mut idle = idle::Idle::for_run(&system);
        let check = WakeCheck::GuestCall {
            thread: 1,
            site: 0,
            caller: 0,
            event: None,
        };
        let ready = system
            .settle_waits_after(100, Some(0), check, &mut idle)
            .unwrap();
        let scheduler = &system.kernel.scheduler;
        assert_eq!(ready.wake, (1 << 1) | (1 << 2));
        for index in [peer, select] {
            assert!(scheduler.threads[index].runnable());
            assert_eq!(scheduler.threads[index].state.gpr[3], 0);
        }
        assert!(!scheduler.held_for_quantum(0, 0));
        assert_eq!(idle.next_wait, None);
    }

    #[test]
    fn a_partial_signal_releases_an_expired_wait_all_but_holds_the_consumer() {
        use crate::hle::status;
        use crate::kernel::objects::{self, ObjectType};
        use crate::kernel::scheduler::{Wait, WaitKind, WakeCheck};
        let (mut system, _) = crate::system::audit_deep::import_test_system();
        let expired = peer_on_worker(&mut system, 1);
        let consumer = peer_on_worker(&mut system, 2);
        let [event, other] = std::array::from_fn(|_| {
            let object = system
                .data
                .allocate(&mut system.memory, objects::EVENT_SIZE)
                .unwrap();
            objects::initialize(
                &mut system.memory,
                object,
                ObjectType::SynchronizationEvent,
                0,
            )
            .unwrap();
            object
        });
        let scheduler = &mut system.kernel.scheduler;
        scheduler.threads[0].start_on_worker();
        let all = Wait {
            objects: vec![event, other],
            kind: WaitKind::All,
            deadline: Some(100),
        };
        let kthread = scheduler.threads[expired].block.kthread;
        assert_eq!(
            scheduler
                .evaluate_marking(&mut system.memory, &all, kthread, 99)
                .unwrap(),
            None
        );
        scheduler.park(expired, all);
        // The other waiter can actually acquire the event at the same deadline.
        let mut single = scheduler.wait_for_signal(event);
        single.deadline = Some(100);
        scheduler.park(consumer, single);
        let mut idle = idle::Idle::for_run(&system);
        objects::set_signal_state(&mut system.memory, event, 1).unwrap();
        let check = WakeCheck::GuestCall {
            thread: 1,
            site: 0,
            caller: 0,
            event: Some(event),
        };
        let ready = system
            .settle_waits_after(100, Some(0), check, &mut idle)
            .unwrap();
        let scheduler = &system.kernel.scheduler;
        assert_eq!((ready.wake, ready.preempt), (1 << 1, 0));
        assert!(!scheduler.held(expired, 100));
        assert_eq!(
            scheduler.threads[expired].state.gpr[3],
            u64::from(status::TIMEOUT)
        );
        assert!(scheduler.held(consumer, 100));
        assert_eq!(
            scheduler.threads[consumer].state.gpr[3],
            u64::from(status::WAIT_0)
        );
        assert_eq!(scheduler.released_workers::<WORKERS>(0, 0), 1 << 2);
        assert!(!scheduler.has_waiters(event));
        assert!(!scheduler.has_waiters(other));
        assert_eq!(objects::signal_state(&mut system.memory, event).unwrap(), 0);
    }

    #[test]
    fn a_targeted_signal_only_releases_its_own_workers() {
        use crate::kernel::objects::{self, ObjectType};
        use crate::kernel::scheduler::WakeCheck;
        use crate::system::audit_deep::import_test_system;
        let (mut system, _) = import_test_system();
        let event = system
            .data
            .allocate(&mut system.memory, objects::EVENT_SIZE)
            .unwrap();
        objects::initialize(&mut system.memory, event, ObjectType::NotificationEvent, 1).unwrap();
        for worker in [1, 2] {
            let i = crate::system::create_thread(
                &mut system.memory,
                &mut system.data,
                &mut system.kernel,
                0x1000,
                0x2000,
                &[],
                false,
            )
            .unwrap();
            let scheduler = &mut system.kernel.scheduler;
            scheduler.threads[i].affinity = 1 << worker;
            if worker == 1 {
                scheduler.park(i, scheduler.wait_for_signal(event));
            }
        }
        let ready = system
            .settle_waits_after(
                100,
                Some(0),
                WakeCheck::GuestCall {
                    thread: 1,
                    site: 0,
                    caller: 0,
                    event: Some(event),
                },
                &mut idle::Idle::default(),
            )
            .unwrap();
        assert_eq!((ready.wake, ready.preempt), (0, 0));
        let s = &mut system.kernel.scheduler;
        s.threads[0].quanta += 1;
        assert_eq!(s.released_workers::<WORKERS>(0, 0), 1 << 1);
        assert_eq!(s.released_workers::<WORKERS>(0, 1), 0);
        assert_eq!(s.worker_masks::<WORKERS>(101, |_, _, _| false).0 & 6, 6);
    }

    #[test]
    fn published_ram_change_dispatches_immediately() {
        use crate::system::audit_deep::import_test_system;
        use frey_cpu::memory::Memory;
        let (mut system, _) = import_test_system();
        let word = 0xa000_3000;
        system.memory.write_u32(word, 0).unwrap();
        let worker = system.kernel.scheduler.threads[0].processor() as usize;
        let wait = TickWait::fixture(&system.memory, word);
        let thread = &mut system.kernel.scheduler.threads[0];
        thread.tick_wait = Some(wait);
        thread.backoff_until = u64::MAX;
        system.memory.write_u32(word, 7).unwrap();
        let fast = FastCalls::new(&system);
        let run = Run {
            shared: &Mutex::new(Locked::new(&mut system)),
            time: &WorkerTime::default(),
            fast: &fast,
            wake: &Arc::default(),
            steps: &AtomicU64::new(0),
            max_steps: 100,
            limit: Duration::from_secs(5),
            started: now(),
            over_at: &AtomicU64::new(0),
        };
        let mut state = Box::default();
        assert!(matches!(
            pick(&run, None, worker, &mut Dispatch::default(), &mut state).0,
            Pick::Thread { index: 0, .. }
        ));
    }

    #[test]
    fn repeated_yields_never_delay_the_next_guest_instruction() {
        use crate::system::audit_deep::{add_test_import, import_test_system};
        use frey_cpu::memory::Memory;
        for parallel in [false, true] {
            let (mut system, _) = import_test_system();
            let site = add_test_import(&mut system, "NtYieldExecution");
            system.memory.map(site, 4096).unwrap();
            system.memory.write_u32(site, crate::loader::SC).unwrap();
            system.memory.write_u32(site + 4, 0x4bff_fffc).unwrap();
            system.kernel.clock.pause();
            let stop = if parallel {
                system.run_workers(64, Duration::from_secs(2)).0
            } else {
                system.run(64)
            };
            assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
            let t = &system.kernel.scheduler.threads[0];
            assert_eq!(t.backoff_until, 0);
            assert_eq!(t.poll_until, 0);
            assert!(system.imports[0].calls >= 32);
        }
    }

    /// Short runs must not leave a delay behind for a later run.
    #[test]
    fn sole_yielder_makes_progress_across_runs() {
        use crate::system::audit_deep::{add_test_import, import_test_system};
        use frey_cpu::memory::Memory;
        let (mut system, _) = import_test_system();
        let site = add_test_import(&mut system, "NtYieldExecution");
        system.memory.map(site, 4096).unwrap();
        system.memory.write_u32(site, crate::loader::SC).unwrap();
        system.memory.write_u32(site + 4, 0x4bff_fffc).unwrap();
        system.kernel.clock.pause();
        for _ in 0..4 {
            let (stop, steps) = system.run_workers(1, Duration::from_secs(2));
            assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
            assert!(steps > 0, "a sole yielder must still make progress");
        }
        let t = &system.kernel.scheduler.threads[0];
        assert_eq!(t.backoff_until, 0);
        assert_eq!(t.poll_until, 0);
    }

    #[test]
    fn a_repeated_zero_delay_does_not_consume_every_peer_handoff() {
        let (mut system, _) = crate::system::audit_deep::import_test_system();
        let mut dispatch = Dispatch::default();
        let now = system.kernel.clock.deadline_time();
        let until = system.kernel.clock.next_tick(now);
        let thread = &mut system.kernel.scheduler.threads[0];
        thread.backoff_until = until;
        thread.delay_probe.update(Some((&thread.state, 7)), false);
        dispatch.probe = true;
        assert!(matches!(dispatch.choose(&system, 0, now), Ok(Some(_))));
        let thread = &mut system.kernel.scheduler.threads[0];
        thread.delay_probe.update(Some((&thread.state, 7)), true);
        dispatch.probe = true;
        assert!(
            matches!(dispatch.choose(&system, 0, now), Err(Pick::Idle(wait)) if wait <= idle::until(now, until))
        );
        assert!(matches!(dispatch.choose(&system, 0, until), Ok(Some(_))));
        let thread = &mut system.kernel.scheduler.threads[0];
        thread.delay_probe.update(Some((&thread.state, 8)), true);
        assert!(!thread.delay_probe.repeated);
        thread.state.lr += 4;
        thread.delay_probe.update(Some((&thread.state, 8)), true);
        assert!(!thread.delay_probe.repeated);
        thread.state.gpr[8] += 1;
        thread.delay_probe.update(Some((&thread.state, 8)), true);
        assert!(!thread.delay_probe.repeated);
        thread.delay_probe.update(None, true);
        assert!(!thread.delay_probe.repeated);
    }

    #[test]
    fn voluntary_retries_follow_the_guest_tick_and_leave_work_runnable() {
        use crate::kernel::timers::TICKS_PER_MILLISECOND;
        use crate::system::audit_deep::import_test_system;
        let (mut system, _) = import_test_system();
        let clock = &mut system.kernel.clock;
        clock.refresh();
        let now = clock.system_time();
        let next = clock.next_tick(now);
        assert!(next > now);
        assert!(next - now <= TICKS_PER_MILLISECOND);
        assert_eq!(clock.next_tick(next - 1), next);
        assert_eq!(clock.next_tick(next), next + TICKS_PER_MILLISECOND);
        assert_eq!(
            (clock.interrupt_time() + next - now) % TICKS_PER_MILLISECOND,
            0
        );
    }

    #[test]
    fn ordinary_work_never_acquires_a_pacing_deadline() {
        use crate::system::audit_deep::import_test_system;
        use frey_cpu::memory::Memory;
        for priority in [-2, 0, 16] {
            let (mut system, state) = import_test_system();
            system.memory.map(state.pc, 4096).unwrap();
            system.memory.write_u32(state.pc, 0x3863_0001).unwrap(); // addi r3,r3,1
            system.memory.write_u32(state.pc + 4, 0x4bff_fffc).unwrap(); // b -4
            system.kernel.scheduler.threads[0].priority = priority;
            let (stop, steps) = system.run_workers(WORKER_QUANTUM, Duration::from_secs(5));
            assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
            assert!(steps >= WORKER_QUANTUM);
            let thread = &system.kernel.scheduler.threads[0];
            assert_eq!(thread.backoff_until, 0);
            assert_eq!(thread.poll_until, 0);
        }
    }

    #[test]
    fn worker_times_merge_once_without_sharing_a_cache_line() {
        let workers: [WorkerTime; WORKERS] = std::array::from_fn(|index| {
            let time = WorkerTime::default();
            for (part, counter) in [
                &time.guest,
                &time.lock_wait,
                &time.locked,
                &time.idle,
                &time.calls,
            ]
            .into_iter()
            .enumerate()
            {
                counter.store((index * 10 + part + 1) as u64, Ordering::Relaxed);
            }
            time
        });
        let total = WorkerTime::default();
        total.guest.store(7, Ordering::Relaxed); // Preserve totals from earlier worker runs.
        for worker in &workers {
            total.merge(worker);
        }
        for (part, counter) in [
            &total.guest,
            &total.lock_wait,
            &total.locked,
            &total.idle,
            &total.calls,
        ]
        .into_iter()
        .enumerate()
        {
            let expected: u64 = (0..WORKERS)
                .map(|index| (index * 10 + part + 1) as u64)
                .sum();
            assert_eq!(
                counter.load(Ordering::Relaxed),
                expected + if part == 0 { 7 } else { 0 }
            );
        }
        let first = &workers[0] as *const WorkerTime as usize;
        let second = &workers[1] as *const WorkerTime as usize;
        let alignment = std::mem::align_of::<WorkerTime>();
        assert_eq!(first % alignment, 0);
        assert!(second - first >= alignment);
    }
}
