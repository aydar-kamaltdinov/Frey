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
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use frey_cpu::interpreter::Exit;
use frey_cpu::jit::SharedJitWorker;
use frey_cpu::state::ThreadState;

use super::fast_calls::{FastCalls, FastExit, YIELDS_PER_TURN};
use super::journal::{Event, Ring};
use super::{
    AfterCall, Stop, System, DEBUG_PRINT_TRAP, IDLE_TURN_INSTRUCTIONS, QUANTUM, SPIN_BACKOFF_TICKS,
    TICKS_PER_MICROSECOND, WAKE_CHECK_TURNS, YIELD_HINT_COST,
};
use crate::kernel::scheduler::{ThreadStatus, WakeHold, WAKE_HOLD_TICKS};
use crate::memory::GuestMemory;

mod guest_profile;
mod stall_stacks;
mod workers;

pub(super) use workers::Workers;

/// Host threads running guest code: one per hardware thread of the console
const WORKERS: usize = 6;
/// IRQL of DPC level (NT): no thread switch on the processor at or above it
const DISPATCH_LEVEL: u8 = 2;
/// Most instructions a quantum runs on while the thread keeps its IRQL raised
const RAISED_IRQL_LIMIT: u64 = 16 * WORKER_QUANTUM;
/// Instructions a worker runs a thread between looks at the scheduler. Threads run at once on
/// their workers, so a turn need not be short; each end of one takes the kernel's lock (with
/// `QUANTUM`, 100000 times a second per worker).
const WORKER_QUANTUM: u64 = 16 * QUANTUM;
/// Longest an idle worker sleeps before looking again (wake-ups also come from timeouts and
/// devices that do not notify)
const IDLE_WAIT: Duration = Duration::from_millis(1);
/// Instructions a thread runs between looks for a preemption while a thread of a higher
/// priority shares its processor (`Scheduler::outranked`): ~22 µs at ~900M inst/s, cutting
/// JIT re-entries in half while still preempting well within a millisecond.
const PREEMPTION_SLICE: u64 = 2 * QUANTUM;
/// How often (FILETIME ticks, 100 µs) workers service graphics interrupts and check waits
/// when nothing readied a thread
const HOUSEKEEPING_TICKS: u64 = 100 * TICKS_PER_MICROSECOND;
/// Longest one `run_parallel` call runs before giving the host its turn (input, display)
const RUN_TIME_LIMIT: Duration = Duration::from_millis(16);

/// The display's refresh rate in Hz: set once when the app starts (`set_display_hz`)
static DISPLAY_HZ: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(DEFAULT_DISPLAY_HZ);
const DEFAULT_DISPLAY_HZ: u32 = 60;
/// FILETIME ticks a second
const TICKS_PER_SECOND: u64 = 1_000_000 * TICKS_PER_MICROSECOND;

/// The refresh rate polls for a video frame keep to: a frame cannot show sooner
pub fn set_display_hz(hz: u32) {
    if hz > 0 {
        DISPLAY_HZ.store(hz, Ordering::Relaxed);
    }
}

fn display_period_ticks() -> u64 {
    TICKS_PER_SECOND / DISPLAY_HZ.load(Ordering::Relaxed) as u64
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
        ] {
            total.fetch_add(part.load(Ordering::Relaxed), Ordering::Relaxed);
        }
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
}

// SAFETY: only used while the mutex is held (one worker at a time)
unsafe impl Send for Locked<'_> {}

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
    /// When its current quantum was picked (`now()`; 0: none), set and cleared under the
    /// kernel's lock: a run found over goes on while another worker is in a quantum begun
    /// before that (`another_quantum_before`)
    quantum_began: AtomicU64,
    /// A thread of a higher priority is ready for its processor: its quantum ends at the next
    /// look (`run_quantum`). Set and cleared under the kernel's lock
    preempt: AtomicBool,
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
        quantum_began: AtomicU64::new(0),
        preempt: AtomicBool::new(false),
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

/// The KTHREAD the calling host thread runs as a worker (0: not a worker, or between threads)
pub(crate) fn current_kthread() -> u32 {
    WORKER_ID
        .get()
        .map_or(0, |worker| WORKER_STATES[worker].kthread.load(Ordering::Relaxed))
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

/// The wake-ups of idle workers, one each: a count of events under a lock of its own, read
/// before the worker looks at the kernel and slept on until it changes (an event between the
/// look and the sleep is not lost).
///
/// A worker is woken when a thread of its processor can run (`System::ready_workers`), not
/// for every event: with one wake-up for all, each signalled event woke every idle worker to
/// take the kernel's lock and find nothing (14 million of 34 million picks in a Forza Horizon
/// 2 run, and the workers waited for the lock longer than they held it).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum SleepKind {
    #[default]
    Awake,
    /// Sleeping with no runnable thread on this worker (`Pick::Idle`)
    Idle,
    /// Waiting out a spinning/polling thread's backoff (`Pick::Thread { delay }`)
    Backoff,
}

#[derive(Default)]
pub(super) struct Wake {
    workers: [WorkerWake; WORKERS],
    /// Incremented by events that may unblock spinning threads (`notify_backoff`): wakes only
    /// workers currently sleeping in `SleepKind::Backoff` without locking any mutex when none are.
    backoff_seq: AtomicU64,
    /// Bit `worker` is set while that worker is sleeping in `SleepKind::Backoff` (Dekker SeqCst).
    backoff_sleepers: AtomicU8,
}

#[derive(Default)]
struct WorkerWake {
    /// Incremented by events that may ready a parked thread (`notify*`)
    wake_seq: AtomicU64,
    /// Current sleep state; updates to `wake_seq` serialize under this mutex so an event
    /// arriving between `seen` and `wait_after` is never missed
    sleeping: Mutex<SleepKind>,
    changed: Condvar,
}

impl WorkerWake {
    fn sleeping(&self) -> MutexGuard<'_, SleepKind> {
        self.sleeping
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Wakes any sleep (`Idle` or `Backoff`); returns true if this worker was sleeping in `Idle`.
    /// The count goes up under the lock: a worker between its look (`wait_after`) and its
    /// sleep holds it, so it either sees the new count or is asleep when this reads its state
    fn notify_checking_idle(&self) -> bool {
        let sleeping = self.sleeping();
        self.wake_seq.fetch_add(1, Ordering::Release);
        let kind = *sleeping;
        if kind != SleepKind::Awake {
            self.changed.notify_all();
        }
        kind == SleepKind::Idle
    }

    fn notify(&self) {
        let _ = self.notify_checking_idle();
    }
}

impl Wake {
    /// Wakes every worker: stops, and global state transitions
    pub(super) fn notify_all(&self) {
        self.workers.iter().for_each(WorkerWake::notify);
    }

    /// GPU ring progress or finished work without an interrupt: wakes only workers in spin
    /// backoff. Fast-paths with zero mutex acquisitions when no worker is in `SleepKind::Backoff`.
    pub(super) fn notify_backoff(&self) {
        self.backoff_seq.fetch_add(1, Ordering::SeqCst);
        let sleepers = self.backoff_sleepers.load(Ordering::SeqCst);
        if sleepers == 0 {
            return;
        }
        for (worker, wake) in self.workers.iter().enumerate() {
            if sleepers & (1 << worker) != 0 {
                let sleeping = wake.sleeping();
                if *sleeping == SleepKind::Backoff {
                    wake.changed.notify_all();
                }
            }
        }
    }

    /// GPU interrupt raised: wakes any workers in spin backoff plus `preferred` (the graphics
    /// interrupt processor's worker); if `preferred` is not currently sleeping in `Idle`, wakes
    /// at most one other `Idle` worker so `housekeeping` delivers the interrupt immediately.
    pub(super) fn notify_gpu_interrupt(&self, preferred: usize) {
        self.notify_backoff();
        let target = preferred % WORKERS;
        if self.workers[target].notify_checking_idle() {
            return;
        }
        for (worker, wake) in self.workers.iter().enumerate() {
            if worker != target && *wake.sleeping() == SleepKind::Idle {
                if wake.notify_checking_idle() {
                    break;
                }
            }
        }
    }

    /// Wakes the workers with a thread to run but `except` (the caller looks itself), and
    /// asks those running a thread of a lower priority to end its quantum
    fn notify_workers(&self, readied: Readied, except: usize) {
        for (worker, wake) in self.workers.iter().enumerate() {
            if readied.preempt & (1 << worker) != 0 {
                WORKER_STATES[worker].preempt.store(true, Ordering::Relaxed);
            }
            if worker != except && readied.wake & (1 << worker) != 0 {
                wake.notify();
            }
        }
    }

    #[inline]
    fn seen(&self, worker: usize) -> (u64, u64) {
        let wake = &self.workers[worker];
        (
            wake.wake_seq.load(Ordering::Acquire),
            self.backoff_seq.load(Ordering::Acquire),
        )
    }

    fn wait_after(&self, worker: usize, seen: (u64, u64), timeout: Duration, kind: SleepKind) {
        let wake = &self.workers[worker];
        let mut sleeping = wake.sleeping();
        let unchanged = || {
            wake.wake_seq.load(Ordering::Acquire) == seen.0
                && (kind != SleepKind::Backoff || self.backoff_seq.load(Ordering::SeqCst) == seen.1)
        };
        if !unchanged() {
            return;
        }
        *sleeping = kind;
        let bit = 1u8 << worker;
        if kind == SleepKind::Backoff {
            self.backoff_sleepers.fetch_or(bit, Ordering::SeqCst);
        }
        let (mut sleeping, _) = wake
            .changed
            .wait_timeout_while(sleeping, timeout, |_| unchanged())
            .unwrap_or_else(|poison| poison.into_inner());
        if kind == SleepKind::Backoff {
            self.backoff_sleepers.fetch_and(!bit, Ordering::Relaxed);
        }
        *sleeping = SleepKind::Awake;
    }
}

/// A worker's choice
enum Pick {
    Stop,
    /// Nothing to run: sleep at most this long
    Idle(Duration),
    /// Run thread `index` (its boxed registers swapped into the worker's slot); first wait this
    /// long when it spins, and probe with a base `QUANTUM` while in backoff
    Thread {
        index: usize,
        kthread: u32,
        delay: Duration,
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
    /// Initial instruction budget of this quantum (`QUANTUM` when probing, else `WORKER_QUANTUM`)
    budget: u64,
    /// Instructions counted against the budget
    steps: u64,
    /// Ended by a yield or a call that ends the quantum
    yielded: bool,
    /// Ended polling a module: runs again at the display's next refresh
    poll_wait: bool,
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
    End,
    /// End: the thread waits or exited (never goes on, whatever its IRQL)
    Blocked,
    /// End, and the thread runs again at the display's next refresh
    PollWait,
    Stop(Stop),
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
        self.run(steps_otherwise)
    }

    /// The kernel's turn before a pick: clock, graphics interrupts, timers and wakes (as
    /// `run`); the current time
    /// Waits satisfied since the last look (timers, sign-in, signalled objects) make their
    /// threads ready; the workers that now have a thread to run (`ready_workers`)
    fn settle_waits(&mut self, now: u64) -> Result<Readied, Stop> {
        self.settle_waits_after(now, None, crate::kernel::scheduler::WakeCheck::Scheduler)
    }

    /// [`System::settle_waits`] after a kernel call of thread `waker`: the threads it readied
    /// wait for the end of its quantum (`WakeHold`)
    fn settle_waits_after(
        &mut self,
        now: u64,
        waker: Option<usize>,
        check: crate::kernel::scheduler::WakeCheck,
    ) -> Result<Readied, Stop> {
        let hold = waker.map(|waker| WakeHold {
            waker,
            quanta: self.kernel.scheduler.threads[waker].quanta,
            until: now + WAKE_HOLD_TICKS,
        });
        let targeted_signal = matches!(
            check,
            crate::kernel::scheduler::WakeCheck::GuestCall { event: Some(_), .. }
        );
        if !targeted_signal {
            self.kernel
                .timers
                .fire(&mut self.memory, now)
                .map_err(fault_stop)?;
            self.kernel
                .service_signin(&mut self.memory)
                .map_err(fault_stop)?;
        }
        self.kernel
            .scheduler
            .wake_held(&mut self.memory, now, hold, check)
            .map_err(fault_stop)?;
        Ok(self.ready_workers(now))
    }

    /// The workers that have a thread that can run and is on no worker now, and those of them
    /// that run a thread of a lower priority. Every way a thread becomes ready shows here
    /// (waits, new and resumed threads), whatever made it so
    fn ready_workers(&self, now: u64) -> Readied {
        let (wake, preempt) = self.kernel.scheduler.worker_masks::<WORKERS>(now);
        Readied { wake, preempt }
    }

    /// The current time, and the workers to wake when waits were settled
    fn housekeeping(&mut self) -> Result<(u64, Readied), Stop> {
        self.kernel.clock.refresh();
        let now = self.kernel.clock.system_time();
        if self.housekeeping_seen != 0 && now - self.housekeeping_seen > self.housekeeping_gap.0 {
            self.housekeeping_gap = (
                now - self.housekeeping_seen,
                self.kernel.clock.elapsed_nanos() as f32 / 1e9,
            );
        }
        self.housekeeping_seen = now;
        let due = [
            self.kernel.timers.earliest(),
            self.kernel.scheduler.earliest_deadline(),
            self.kernel
                .graphics
                .interrupt_callback
                .map(|_| self.kernel.graphics.next_vblank),
        ]
        .into_iter()
        .flatten()
        .any(|deadline| deadline <= now);
        let gpu_irq = self
            .kernel
            .graphics
            .gpu_thread
            .as_ref()
            .is_some_and(|thread| thread.has_interrupts());
        // Graphics interrupts and periodic wake checks every HOUSEKEEPING_TICKS; at once when a
        // kernel call, GPU interrupt, vblank or deadline may have readied threads
        if !self.wake_pending
            && !gpu_irq
            && !due
            && now < self.last_housekeeping + HOUSEKEEPING_TICKS
        {
            return Ok((now, Readied::default()));
        }
        self.last_housekeeping = now;
        if let Some(controls) = &self.controls {
            let controls = *controls.lock().unwrap_or_else(|poison| poison.into_inner());
            self.kernel.input.pads[0].apply(controls);
        }
        self.service_graphics(now).map_err(fault_stop)?;
        self.turns += 1;
        let mut ready = Readied::default();
        if std::mem::take(&mut self.wake_pending) || due || self.turns % WAKE_CHECK_TURNS == 0 {
            ready = self.settle_waits(now)?;
        }
        Ok((now, ready))
    }

    /// How long idle `worker` may sleep: until the nearest deadline, timer, vertical blank, or
    /// its own held/polling thread expiry, rounded up to at least 1 µs so sub-microsecond
    /// remainders never spin-hammer the kernel lock with `Duration::ZERO`.
    fn idle_wait_for(&self, worker: usize, now: u64) -> Duration {
        let events = [
            self.kernel.scheduler.earliest_deadline(),
            self.kernel
                .scheduler
                .earliest_hold_end_for(worker, WORKERS, now),
            self.kernel
                .scheduler
                .earliest_poll_end_for(worker, WORKERS, now),
            self.kernel.timers.earliest(),
            self.kernel
                .graphics
                .interrupt_callback
                .map(|_| self.kernel.graphics.next_vblank),
        ];
        let nearest = events.into_iter().flatten().min().unwrap_or(u64::MAX);
        let micros = nearest
            .saturating_sub(now)
            .div_ceil(TICKS_PER_MICROSECOND)
            .max(1);
        Duration::from_micros(micros).min(IDLE_WAIT)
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
    let _profiled = guest_profile::enabled()
        .then(|| guest_profile::register(worker))
        .flatten();
    let mut cursor = 0;
    // Worker-local boxed ThreadState swapped in O(1) with `thread.state` at pick/finish.
    let mut state = Box::new(ThreadState::default());
    run.fast.reset_counts(counts);
    // The lock kept from giving a thread back to the next pick: one round trip a quantum
    let mut held = None;
    loop {
        let seen = run.wake.seen(worker);
        match pick(run, held.take(), worker, &mut cursor, &mut state) {
            Pick::Stop => return,
            Pick::Idle(wait) => idle(run, worker, seen, wait, SleepKind::Idle),
            Pick::Thread {
                index,
                kthread,
                delay,
                sliced,
                probing,
            } => {
                idle(run, worker, seen, delay, SleepKind::Backoff);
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
                    run, worker, cpu, &mut view, ring, counts, index, kthread, &mut state, sliced,
                    probing,
                );
                let stacks = sampler.as_ref().and_then(|sampler| sampler.quantum_ended());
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

/// Whether a quantum's end may have made ready what spinning threads poll for, so that those
/// waiting out their backoff look again at once: a quantum that did work, or the first spin
/// after work (`previous_backoff` 0: the work it finished, Far Cry 3's jobs, is done in
/// memory, with no kernel event to wake anyone). The frame thread polled its jobs through
/// 200 µs backoffs for 23% of its time while half the workers were idle. Threads that keep
/// spinning do not wake one another
fn wakes_spinners(spinning: bool, previous_backoff: u64) -> bool {
    !spinning || previous_backoff == 0
}

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> bool {
    static SERIAL_RUN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SERIAL_RUN.get_or_init(|| std::env::var("FREY_PARALLEL_SERIAL").as_deref() == Ok("1"))
}

/// Sleeps until an event after `seen` or `wait` (none for zero), timed
fn idle(run: &Run, worker: usize, seen: (u64, u64), wait: Duration, kind: SleepKind) {
    if wait.is_zero() {
        return;
    }
    doing(worker, 3);
    let since = now();
    run.wake.wait_after(worker, seen, wait, kind);
    let slept = now().saturating_sub(since);
    journal(slept, WORKER_JOURNAL_NANOS, || {
        format!(
            "worker {worker} slept {:.1} ms (asked {:.1} ms)",
            slept as f64 / 1e6,
            wait.as_secs_f64() * 1e3
        )
    });
    WorkerTime::add(&run.time.idle, since);
}

/// Under the lock: the kernel's turn, then a thread for `worker`
fn pick<'s, 'a>(
    run: &Run<'s, 'a>,
    held: Option<Held<'s, 'a>>,
    worker: usize,
    cursor: &mut usize,
    state: &mut Box<ThreadState>,
) -> Pick {
    let mut guard = held.unwrap_or_else(|| run.lock());
    let began = now();
    doing_at(worker, 2, began);
    let pick = pick_locked(run, &mut guard, worker, cursor, state, began);
    let ended = now();
    let held = ended.saturating_sub(began);
    run.time.locked_picks.fetch_add(held, Ordering::Relaxed);
    note_hold(guard.system, 0, held, ended);
    let counter = if matches!(pick, Pick::Thread { .. }) {
        &run.time.picks
    } else {
        &run.time.idle_picks
    };
    counter.fetch_add(1, Ordering::Relaxed);
    pick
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
fn another_quantum_before(over: u64, worker: usize) -> bool {
    (0..WORKERS).filter(|&other| other != worker).any(|other| {
        let began = WORKER_STATES[other].quantum_began.load(Ordering::Relaxed);
        began != 0 && began <= over
    })
}

fn pick_locked(
    run: &Run,
    guard: &mut Held,
    worker: usize,
    cursor: &mut usize,
    state: &mut Box<ThreadState>,
    began: u64,
) -> Pick {
    if guard.stop.is_some() {
        return Pick::Stop;
    }
    if run.over_at(began) && !another_quantum_before(run.over_since(began), worker) {
        guard.stop = Some(Stop::StepLimit);
        run.wake.notify_all();
        return Pick::Stop;
    }
    let now = match guard.system.housekeeping() {
        Ok((now, ready)) => {
            run.wake.notify_workers(ready, worker);
            now
        }
        Err(stop) => {
            guard.stop = Some(stop);
            run.wake.notify_all();
            return Pick::Stop;
        }
    };
    let system = &mut *guard.system;
    let Some(index) = system
        .kernel
        .scheduler
        .next_runnable_for(now, worker, WORKERS, cursor)
    else {
        return Pick::Idle(system.idle_wait_for(worker, now));
    };
    let time_base_anchor = system.kernel.clock.time_base_anchor();
    // The thread picked is the highest ready one of the processor: nothing preempts it yet
    WORKER_STATES[worker].preempt.store(false, Ordering::Relaxed);
    let sliced = system.kernel.scheduler.outranked(index, WORKERS);
    let thread = &mut system.kernel.scheduler.threads[index];
    thread.running = true;
    if matches!(thread.status, ThreadStatus::PendingLoad(_)) {
        thread.status = ThreadStatus::Ready;
    }
    thread.held_for = None;
    let kthread = thread.block.kthread;
    let shown = &WORKER_STATES[worker];
    shown.kthread.store(kthread, Ordering::Relaxed);
    shown.thread_id.store(thread.block.id, Ordering::Relaxed);
    shown.quantum_began.store(began, Ordering::Relaxed);
    // A spinning thread waits out its backoff here (events cut it short): on the console it
    // would spin on a hardware thread of its own; here it would take the worker's host core,
    // and wakeups probe with a base `QUANTUM` rather than burning a full `WORKER_QUANTUM`.
    let probing = thread.backoff_until > 0;
    let delay =
        Duration::from_micros(thread.backoff_until.saturating_sub(now) / TICKS_PER_MICROSECOND)
            .min(IDLE_WAIT);
    std::mem::swap(&mut thread.state, state);
    state.time_base = time_base_anchor;
    Pick::Thread {
        index,
        kthread,
        delay,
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
    let mut yielded = false;
    let mut poll_wait = false;
    let mut pending_load = None;
    let mut stop = None;
    let initial_budget = if probing { QUANTUM } else { WORKER_QUANTUM };
    let mut budget = initial_budget;
    let slice = if sliced { PREEMPTION_SLICE } else { u64::MAX };
    // A thread of a higher priority is ready for the processor and this one may be switched
    // out (not at DPC level: NT switches threads below it only)
    let preempted = |state: &ThreadState, view: &mut GuestMemory| {
        WORKER_STATES[worker].preempt.load(Ordering::Relaxed) && !raised_irql(state, view)
    };
    // A failed spin lock of an earlier quantum says nothing about this one
    crate::system::fast_calls::take_failed_spin_owner();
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
        // Kernel calls with a fast form are made at their `sc` (`call_at_sc`): no exit from
        // guest code and no way back into it through the run loop for each
        let (ran, exit) = if CALLS_AT_SC.with(|on| *on) {
            let mut hook = |state: &mut ThreadState, view: &mut GuestMemory, site: u32| {
                call_at_sc(run, ring, counts, index, kthread, state, view, site)
            };
            cpu.run_with_calls(state, view, (budget - steps).min(slice), Some(&mut hook))
        } else {
            cpu.run(state, view, (budget - steps).min(slice))
        };
        steps += ran;
        // Spin-wait hints generated code counted: each costs what a reported one does
        // (`handle_exit`), and a quantum they used up ended in a yield
        let hints = std::mem::take(&mut state.yield_hints);
        steps += hints * YIELD_HINT_COST;
        let Some(exit) = exit else {
            // A slice ran out before the budget: the quantum goes on unless it is preempted
            if steps < budget && (ran > 0 || hints > 0) {
                if preempted(state, view) {
                    PREEMPTIONS.fetch_add(1, Ordering::Relaxed);
                    break;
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
            if hints > 0 && steps >= initial_budget {
                yielded = true;
            }
            break;
        };
        // Keep the load at its original PC, with no retired step or spin penalty.
        // Other threads on this processor may run only below dispatch level.
        if let Exit::PendingLoad { page } = exit {
            let wake = (!raised_irql(state, view)).then(|| {
                let ready = Arc::new(AtomicBool::new(false));
                pending_load = Some(ready.clone());
                let workers = run.wake.clone();
                move || {
                    ready.store(true, Ordering::Release);
                    workers.workers[worker].notify();
                }
            });
            view.await_load(page, wake);
            if pending_load.is_some() {
                break;
            }
            continue;
        }
        if !exit.after_instruction() {
            steps += 1;
        }
        match handle_exit(
            run, worker, view, ring, counts, index, kthread, state, exit, &mut steps,
        ) {
            // Back from a kernel call: a look for a preemption costs nothing here
            AfterExit::Continue | AfterExit::WakeHold if preempted(state, view) => {
                PREEMPTIONS.fetch_add(1, Ordering::Relaxed);
                break;
            }
            AfterExit::Continue => doing(worker, RUNNING_GUEST_CODE),
            AfterExit::WakeHold => {
                budget = budget.min(steps + QUANTUM);
                doing(worker, RUNNING_GUEST_CODE);
            }
            // Yields and spin lock retries at DPC level go on too (waits at DPC level do not
            // occur: NT forbids them)
            AfterExit::End if steps < RAISED_IRQL_LIMIT && raised_irql(state, view) => {
                doing(worker, RUNNING_GUEST_CODE)
            }
            AfterExit::End | AfterExit::Blocked => {
                yielded = true;
                break;
            }
            AfterExit::PollWait => {
                yielded = true;
                poll_wait = true;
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
        budget: initial_budget,
        steps,
        yielded,
        poll_wait,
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
    steps: &mut u64,
) -> AfterExit {
    if let Exit::CallHandled { poll } = exit {
        return if poll {
            AfterExit::PollWait
        } else {
            AfterExit::End
        };
    }
    if exit == Exit::Yield {
        *steps += YIELD_HINT_COST;
        return if *steps >= WORKER_QUANTUM {
            AfterExit::End
        } else {
            AfterExit::Continue
        };
    }
    if let Exit::SystemCall { .. } = exit {
        let site = state.pc.wrapping_sub(4);
        WORKER_STATES[worker].call_site.store(site, Ordering::Relaxed);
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
        if let Some(after) = fast_call(run, view, kthread, state, counts) {
            return after;
        }
    }
    let mut guard = run.lock();
    doing(worker, 5);
    let system = &mut *guard.system;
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
                if prepared.event != 0 {
                    let mut guard = run.lock();
                    let system = &mut *guard.system;
                    let event = system.kernel.handles.object(prepared.event);
                    match crate::hle::xboxkrnl::files::finish_prepared_read(
                        &prepared,
                        &mut system.memory,
                        &system.kernel.handles,
                        &system.kernel.scheduler.contended,
                    ) {
                        Ok(crate::hle::Outcome::Return(value)) => {
                            state.gpr[3] = value;
                            state.pc = caller;
                            let now = system.kernel.clock.system_time();
                            let check = crate::kernel::scheduler::WakeCheck::FileCompletion {
                                thread,
                                site: call_site,
                                caller,
                                event,
                            };
                            match system.settle_waits_after(now, None, check) {
                                Ok(ready) => run.wake.notify_workers(ready, worker),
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
            AfterCall::EndQuantum if !system.kernel.scheduler.threads[index].runnable() => {
                if raised_irql(state, view) {
                    note_raised_wait(call_site, state.lr as u32);
                }
                AfterExit::Blocked
            }
            AfterCall::EndQuantum => AfterExit::End,
            AfterCall::Stop(stop) => AfterExit::Stop(stop),
        }
    };
    // The call may have readied threads: their waits are settled now and only the workers
    // that got one to run are woken (this one looks for itself at its next pick)
    if std::mem::take(&mut system.wake_pending) {
        let now = system.kernel.clock.system_time();
        let import = import_slot.and_then(|slot| system.imports[slot].import.name);
        let event = match (import, &after) {
            (Some("KeSetEvent"), AfterExit::Continue) => Some(first_argument),
            (Some("NtSetEvent" | "NtReleaseSemaphore"), AfterExit::Continue)
                if state.gpr[3] == u64::from(crate::hle::status::SUCCESS) =>
            {
                system.kernel.handles.object(first_argument)
            }
            _ => None,
        };
        let check = crate::kernel::scheduler::WakeCheck::GuestCall {
            thread,
            site: call_site,
            caller,
            event,
        };
        match system.settle_waits_after(now, Some(index), check) {
            Ok(ready) => run.wake.notify_workers(ready, worker),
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
/// runs, journaled as `handle_exit` journals it; anything else (no fast form, the fast form
/// declined, a fault) leaves guest code as before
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
) -> frey_cpu::jit::CallAnswer {
    use frey_cpu::jit::CallAnswer;
    let arguments = [
        state.gpr[3] as u32,
        state.gpr[4] as u32,
        state.gpr[5] as u32,
    ];
    let answer = match run.fast.run(site, Some(kthread), state, view, counts) {
        Some(Ok(FastExit::Continue)) => CallAnswer::Continue,
        Some(Ok(FastExit::EndQuantum)) => CallAnswer::EndQuantum,
        Some(Ok(FastExit::PollWait)) => CallAnswer::PollWait,
        None | Some(Err(_)) => return CallAnswer::NotHandled,
    };
    ring.record(Event::Call {
        thread: index,
        site,
        arguments,
        fast: true,
    });
    answer
}

/// A kernel call with a fast form (`fast_calls`), made without the lock
fn fast_call(
    run: &Run,
    view: &mut GuestMemory,
    kthread: u32,
    state: &mut ThreadState,
    counts: &mut [u64],
) -> Option<AfterExit> {
    let call_site = state.pc.wrapping_sub(4);
    Some(
        match run
            .fast
            .run(call_site, Some(kthread), state, view, counts)?
        {
            Ok(FastExit::Continue) => AfterExit::Continue,
            Ok(FastExit::EndQuantum) => AfterExit::End,
            Ok(FastExit::PollWait) => AfterExit::PollWait,
            Err(fault) => AfterExit::Stop(Stop::Cpu {
                exit: Exit::MemoryFault(fault),
                pc: call_site,
                thread: 0,
            }),
        },
    )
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
    let system = &mut *guard.system;
    let now = system.kernel.clock.system_time();
    let instructions = state.retired_instructions - quantum.before;
    let thread = &mut system.kernel.scheduler.threads[index];
    let (id, pc) = (thread.block.id, state.pc);
    std::mem::swap(&mut thread.state, state);
    thread.running = false;
    if let (Some(ready), ThreadStatus::Ready) = (quantum.pending_load, &thread.status) {
        thread.status = ThreadStatus::PendingLoad(ready);
    }
    thread.take_satisfied_wait();
    if let Some(worker) = WORKER_ID.get() {
        let shown = &WORKER_STATES[worker];
        shown.kthread.store(0, Ordering::Relaxed);
        shown.thread_id.store(0, Ordering::Relaxed);
        shown.quantum_began.store(0, Ordering::Relaxed);
    }
    // A wait that began in this quantum may already be satisfied (signals while the registers
    // were out wait for this, `Scheduler::wake`): checked at the next pick
    let waiting = matches!(
        thread.status,
        ThreadStatus::Waiting(_) | ThreadStatus::PendingLoad(_)
    );
    if waiting {
        thread.quantum_end_count = 0;
    }
    thread.quanta += 1;
    thread.note_end(crate::kernel::scheduler::QuantumEnd {
        at: now,
        pc,
        lr: thread.state.lr as u32,
        steps: quantum.steps,
        nanos: quantum.nanos,
        worker: WORKER_ID.get().map_or(u8::MAX, |worker| worker as u8),
        waiting,
        yielded: quantum.yielded,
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
            let (steps, yielded, nanos) = (quantum.steps, quantum.yielded, quantum.nanos);
            let line = format!(
                "quantum ended holding it: thread {id} index {index}, waiting {waiting}, irql {irql}, pc {pc:08X}, lr {:08X}, {steps} instructions in {:.1} ms, yielded {yielded}",
                thread.state.lr as u32,
                nanos as f64 / 1e6
            );
            // At once too: a holder off its processor is what makes others spin
            eprintln!(
                "spin trace: {:.4} {kthread:08X} {line}",
                frey_gpu::freeze_journal::seconds()
            );
            super::spin_trace::note(lock, kthread, || line);
        }
    }
    // A yield after (almost) no work, or full quanta ending in the same loop: spinning
    // (and that loop stores no results: a computing loop ends its quanta in one place too)
    let polling = if quantum.steps >= quantum.budget {
        let stores = crate::kernel::spin_loops::loop_stores(&system.memory, pc);
        system.kernel.scheduler.threads[index].note_quantum_end(pc, stores)
    } else {
        false
    };
    let thread = &mut system.kernel.scheduler.threads[index];
    // (a fast yield only reaches here after `YIELDS_PER_TURN` of them: the turn's steps are that
    // many spins, not work)
    let idle_steps = IDLE_TURN_INSTRUCTIONS * YIELDS_PER_TURN as u64;
    let spinning = quantum.yielded && quantum.steps <= idle_steps || polling;
    if wakes_spinners(spinning, thread.backoff_until) {
        run.wake.notify_backoff();
    }
    thread.backoff_until = if spinning {
        now + SPIN_BACKOFF_TICKS
    } else {
        0
    };
    thread.poll_until = if quantum.poll_wait {
        now + display_period_ticks()
    } else {
        0
    };
    system.retired_instructions += instructions;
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
        system.wake_pending = true;
    } else if system.kernel.scheduler.held_for_quantum(index, ended) {
        let worker = WORKER_ID.get().unwrap_or(usize::MAX);
        run.wake.notify_workers(system.ready_workers(now), worker);
    }
    if let Some(stop) = quantum.stop {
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
    fn work_and_the_first_spin_after_it_wake_spinners_but_spinning_on_does_not() {
        // A quantum that did work
        assert!(wakes_spinners(false, 0));
        assert!(wakes_spinners(false, SPIN_BACKOFF_TICKS));
        // The first spin after work: the work just finished
        assert!(wakes_spinners(true, 0));
        // Spinning on: nothing new
        assert!(!wakes_spinners(true, SPIN_BACKOFF_TICKS));
    }

    #[test]
    fn a_worker_in_backoff_wakes_on_notify_backoff_before_its_timeout() {
        let wake = std::sync::Arc::new(Wake::default());
        let sleeper = {
            let wake = wake.clone();
            std::thread::spawn(move || {
                let seen = wake.seen(0);
                let began = std::time::Instant::now();
                wake.wait_after(0, seen, Duration::from_secs(10), SleepKind::Backoff);
                began.elapsed()
            })
        };
        // Until it sleeps
        while *wake.workers[0].sleeping() != SleepKind::Backoff {
            std::thread::yield_now();
        }
        wake.notify_backoff();
        assert!(sleeper.join().unwrap() < Duration::from_secs(5));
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
