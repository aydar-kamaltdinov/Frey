//! Guest threads on several host threads ("workers"), as the console runs them on its six
//! hardware threads at once (Fable II mixes its audio on processor 5 while the game runs on
//! the others: taking turns on one host thread, audio took a third of it).
//!
//! Each worker has its own JIT and memory view (`GuestMemory::view`). Guest code runs without
//! any lock; the kernel (calls, scheduling, timers, graphics interrupts) is the `System` behind
//! one lock (a "big kernel lock"), taken to pick a thread, for each kernel call and to give
//! the thread back. A thread with an affinity runs on its processor's worker, one without on
//! any (`GuestThread::runs_on`). Design after Loki's `parallel.rs`.
//!
//! Invariants: a thread's registers are out on at most one worker (`GuestThread::running`);
//! they go back to the scheduler under the lock before another worker may pick it.
//!
//! On with env `FREY_PARALLEL=1` and the GPU on its own thread (`gpu_thread`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use frey_cpu::interpreter::Exit;
use frey_cpu::jit::Jit;
use frey_cpu::state::ThreadState;

use super::fast_calls::{FastCalls, FastExit};
use super::journal::{Event, Ring};
use super::{
    AfterCall, Stop, System, DEBUG_PRINT_TRAP, IDLE_TURN_INSTRUCTIONS, QUANTUM,
    SPIN_BACKOFF_TICKS, TICKS_PER_MICROSECOND, WAKE_CHECK_TURNS, YIELD_HINT_COST,
};
use crate::memory::GuestMemory;

/// Host threads running guest code: one per hardware thread of the console
const WORKERS: usize = 6;
/// IRQL of DPC level (NT): no thread switch on the processor at or above it
const DISPATCH_LEVEL: u8 = 2;
/// Most instructions a quantum runs on while the thread keeps its IRQL raised
const RAISED_IRQL_LIMIT: u64 = 16 * QUANTUM;
/// Longest an idle worker sleeps before looking again (wake-ups also come from timeouts and
/// devices that do not notify)
const IDLE_WAIT: Duration = Duration::from_millis(1);
/// How often (FILETIME ticks, 100 µs) workers service graphics interrupts and check waits
/// when nothing readied a thread
const HOUSEKEEPING_TICKS: u64 = 100 * TICKS_PER_MICROSECOND;
/// Longest one `run_parallel` call runs before giving the host its turn (input, display)
const RUN_TIME_LIMIT: Duration = Duration::from_millis(16);

/// Where workers' host time went (nanoseconds, all workers), for reports
#[derive(Default)]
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
}

impl WorkerTime {
    fn add(counter: &AtomicU64, since: Instant) {
        counter.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Whether runs use workers: env `FREY_PARALLEL=1` (read once)
pub fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("FREY_PARALLEL").as_deref() == Ok("1"))
}

/// The system and the stop the workers agreed on, only touched with the lock held
struct Locked<'a> {
    system: &'a mut System,
    stop: Option<Stop>,
}

// SAFETY: only used while the mutex is held (one worker at a time)
unsafe impl Send for Locked<'_> {}

/// What workers share: the kernel behind its lock, the wake-up of idle workers, the work done
struct Run<'s, 'a> {
    shared: &'s Mutex<Locked<'a>>,
    time: &'s WorkerTime,
    fast: &'s FastCalls,
    wake: &'s Wake,
    steps: &'s AtomicU64,
    max_steps: u64,
    started: Instant,
}

impl<'s, 'a> Run<'s, 'a> {
    fn lock(&self) -> Held<'s, 'a> {
        let asked = Instant::now();
        let guard = self.shared.lock().unwrap_or_else(|poison| poison.into_inner());
        WorkerTime::add(&self.time.lock_wait, asked);
        Held { guard, since: Instant::now(), time: self.time }
    }

    fn over(&self) -> bool {
        self.steps.load(Ordering::Relaxed) >= self.max_steps || self.started.elapsed() >= RUN_TIME_LIMIT
    }
}

/// The kernel's lock held, timed (`WorkerTime::locked`)
struct Held<'s, 'a> {
    guard: MutexGuard<'s, Locked<'a>>,
    since: Instant,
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
        WorkerTime::add(&self.time.locked, self.since);
    }
}

/// The wake-up of idle workers: a count of events under a lock of its own, read before a
/// worker looks at the kernel and slept on until it changes (an event between the look and the
/// sleep is not lost)
#[derive(Default)]
struct Wake {
    events: Mutex<u64>,
    changed: Condvar,
}

impl Wake {
    fn events(&self) -> MutexGuard<'_, u64> {
        self.events.lock().unwrap_or_else(|poison| poison.into_inner())
    }

    fn notify_all(&self) {
        *self.events() += 1;
        self.changed.notify_all();
    }

    fn seen(&self) -> u64 {
        *self.events()
    }

    fn wait_after(&self, seen: u64, timeout: Duration) {
        let events = self.events();
        drop(self.changed.wait_timeout_while(events, timeout, |events| *events == seen));
    }
}

/// A worker's choice
enum Pick {
    Stop,
    /// Nothing to run: sleep at most this long
    Idle(Duration),
    /// Run thread `index` (its registers taken out); first wait this long when it spins
    Thread { index: usize, state: ThreadState, delay: Duration },
}

/// How a quantum ended
struct Quantum {
    state: ThreadState,
    /// The thread's retired instruction count when the quantum began
    before: u64,
    /// Instructions counted against the budget
    steps: u64,
    /// Ended by a yield or a call that ends the quantum
    yielded: bool,
    stop: Option<Stop>,
}

/// What an exit means for the quantum
enum AfterExit {
    Continue,
    End,
    Stop(Stop),
}

impl System {
    /// [`System::run`] with guest threads on `WORKERS` host threads: runs of at most
    /// `RUN_TIME_LIMIT` (the workers start again for each) until the threads together ran
    /// `max_steps` instructions or the run stopped.
    pub(super) fn run_parallel(&mut self, max_steps: u64) -> Stop {
        let mut done = 0;
        loop {
            let (stop, steps) = self.run_workers(max_steps - done);
            done += steps;
            if !matches!(stop, Stop::StepLimit) || done >= max_steps {
                return stop;
            }
        }
    }

    /// One run of the workers: until `max_steps`, `RUN_TIME_LIMIT` or a stop; the stop and
    /// the instructions counted
    fn run_workers(&mut self, max_steps: u64) -> (Stop, u64) {
        let views: Vec<GuestMemory> = (0..WORKERS).map(|_| self.memory.view()).collect();
        let wake = Arc::new(Wake::default());
        let notified = wake.clone();
        self.set_gpu_waker(Some(Arc::new(move || notified.notify_all())));
        let time = std::mem::take(&mut self.worker_time);
        let fast = FastCalls::new(self);
        self.memory.mark_watched_range();
        let mut rings = std::mem::take(&mut self.journal);
        if rings.is_empty() {
            rings = (0..WORKERS).map(Ring::new).collect();
        }
        let shared = Mutex::new(Locked { system: &mut *self, stop: None });
        let steps = AtomicU64::new(0);
        let run = Run {
            shared: &shared,
            time: &time,
            fast: &fast,
            wake: &wake,
            steps: &steps,
            max_steps,
            started: Instant::now(),
        };
        let rings: Vec<Ring> = std::thread::scope(|scope| {
            let workers: Vec<_> = views
                .into_iter()
                .zip(rings)
                .enumerate()
                .map(|(worker, (view, ring))| {
                    let run = &run;
                    scope.spawn(move || run_worker(worker, view, ring, run))
                })
                .collect();
            workers.into_iter().map(|worker| worker.join().expect("worker")).collect()
        });
        let stop = shared.into_inner().unwrap_or_else(|poison| poison.into_inner()).stop;
        if let Some(stop) = &stop {
            self.print_journal(&rings, stop);
        }
        self.journal = rings;
        self.worker_time = time;
        fast.book(self);
        self.set_gpu_waker(None);
        (stop.unwrap_or(Stop::StepLimit), steps.into_inner())
    }

    fn set_gpu_waker(&self, waker: Option<crate::gpu_thread::Waker>) {
        if let Some(gpu) = &self.kernel.graphics.gpu_thread {
            gpu.set_waker(waker);
        }
    }

    /// The kernel's turn before a pick: clock, graphics interrupts, timers and wakes (as
    /// `run`); the current time
    fn housekeeping(&mut self) -> Result<u64, Stop> {
        self.kernel.clock.refresh();
        let now = self.kernel.clock.system_time();
        let due = [self.kernel.timers.earliest(), self.kernel.scheduler.earliest_deadline()]
            .into_iter()
            .flatten()
            .any(|deadline| deadline <= now);
        // Graphics interrupts and periodic wake checks every HOUSEKEEPING_TICKS; at once when a
        // kernel call or a deadline may have readied threads
        if !self.wake_pending && !due && now < self.last_housekeeping + HOUSEKEEPING_TICKS {
            return Ok(now);
        }
        self.last_housekeeping = now;
        self.service_graphics(now).map_err(fault_stop)?;
        self.turns += 1;
        if std::mem::take(&mut self.wake_pending) || due || self.turns % WAKE_CHECK_TURNS == 0 {
            self.kernel
                .timers
                .fire(&mut self.memory, now)
                .and_then(|()| self.kernel.service_signin(&mut self.memory))
                .and_then(|()| self.kernel.scheduler.wake(&mut self.memory, now))
                .map_err(fault_stop)?;
        }
        Ok(now)
    }

    /// How long an idle worker may sleep: until the nearest deadline, timer or vertical blank,
    /// at most `IDLE_WAIT`
    fn idle_wait(&self, now: u64) -> Duration {
        let events = [
            self.kernel.scheduler.earliest_deadline(),
            self.kernel.timers.earliest(),
            self.kernel.graphics.interrupt_callback.map(|_| self.kernel.graphics.next_vblank),
        ];
        let nearest = events.into_iter().flatten().min().unwrap_or(u64::MAX);
        Duration::from_micros(nearest.saturating_sub(now) / TICKS_PER_MICROSECOND).min(IDLE_WAIT)
    }
}

fn fault_stop(fault: frey_cpu::memory::MemoryFault) -> Stop {
    Stop::Cpu { exit: Exit::MemoryFault(fault), pc: 0, thread: 0 }
}

/// One worker: pick a thread, run its quantum, give it back, until the run stops
fn run_worker(worker: usize, mut view: GuestMemory, mut ring: Ring, run: &Run) -> Ring {
    // Guest stores in program order as other workers see them (titles count on it)
    frey_cpu::jit::set_ordered_stores(true);
    let mut cpu: Jit<GuestMemory> = Jit::new();
    let mut cursor = 0;
    // The lock kept from giving a thread back to the next pick: one round trip a quantum
    let mut held = None;
    loop {
        let seen = run.wake.seen();
        match pick(run, held.take(), worker, &mut cursor) {
            Pick::Stop => return ring,
            Pick::Idle(wait) => idle(run, seen, wait),
            Pick::Thread { index, state, delay } => {
                idle(run, seen, delay);
                // Debugging (env FREY_PARALLEL_SERIAL=1): one quantum at a time (the workers'
                // scheduling without guest code running at once)
                let _serial = serial().then(|| SERIAL.lock().unwrap_or_else(|poison| poison.into_inner()));
                ring.record(Event::Pick { thread: index });
                let quantum = run_quantum(run, &mut cpu, &mut view, &mut ring, index, state);
                for record in frey_cpu::jit::trace::take_traces() {
                    ring.record_at(record.nanos, Event::Trace { thread: index, record });
                }
                for write in crate::memory::watched::take_watched_writes() {
                    ring.record_at(write.nanos, Event::Write { thread: index, write });
                }
                ring.record(Event::GiveBack { thread: index, pc: quantum.state.pc, steps: quantum.steps });
                held = Some(finish(run, index, quantum));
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
fn idle(run: &Run, seen: u64, wait: Duration) {
    if wait.is_zero() {
        return;
    }
    let since = Instant::now();
    run.wake.wait_after(seen, wait);
    WorkerTime::add(&run.time.idle, since);
}

/// Under the lock: the kernel's turn, then a thread for `worker`
fn pick<'s, 'a>(run: &Run<'s, 'a>, held: Option<Held<'s, 'a>>, worker: usize, cursor: &mut usize) -> Pick {
    let mut guard = held.unwrap_or_else(|| run.lock());
    if guard.stop.is_some() {
        return Pick::Stop;
    }
    if run.over() {
        guard.stop = Some(Stop::StepLimit);
        run.wake.notify_all();
        return Pick::Stop;
    }
    let now = match guard.system.housekeeping() {
        Ok(now) => now,
        Err(stop) => {
            guard.stop = Some(stop);
            run.wake.notify_all();
            return Pick::Stop;
        }
    };
    let system = &mut *guard.system;
    let Some(index) = system.kernel.scheduler.next_runnable_for(now, worker, WORKERS, cursor) else {
        return Pick::Idle(system.idle_wait(now));
    };
    let time_base = system.kernel.clock.time_base();
    let thread = &mut system.kernel.scheduler.threads[index];
    thread.running = true;
    // A spinning thread waits out its backoff here (events cut it short): on the console it
    // would spin on a hardware thread of its own; here it would take the worker's host core
    let delay = Duration::from_micros(thread.backoff_until.saturating_sub(now) / TICKS_PER_MICROSECOND)
        .min(IDLE_WAIT);
    let mut state = std::mem::take(&mut thread.state);
    state.time_base = time_base;
    Pick::Thread { index, state, delay }
}

/// Guest code of thread `index` for a quantum, without the lock except for its kernel calls
fn run_quantum(
    run: &Run,
    cpu: &mut Jit<GuestMemory>,
    view: &mut GuestMemory,
    ring: &mut Ring,
    index: usize,
    mut state: ThreadState,
) -> Quantum {
    let before = state.retired_instructions;
    let mut steps = 0;
    let mut yielded = false;
    let mut budget = QUANTUM;
    loop {
        if steps >= budget {
            // At DPC level no other thread of the processor may run (code guards per-processor
            // data by raising the IRQL alone): the quantum goes on until it is lowered
            if budget < RAISED_IRQL_LIMIT && raised_irql(&state, view) {
                budget += QUANTUM;
                continue;
            }
            break;
        }
        let since = Instant::now();
        let (ran, exit) = cpu.run(&mut state, view, budget - steps);
        WorkerTime::add(&run.time.guest, since);
        steps += ran;
        let Some(exit) = exit else {
            break;
        };
        if !exit.after_instruction() {
            steps += 1;
        }
        match handle_exit(run, view, ring, index, &mut state, exit, &mut steps) {
            AfterExit::Continue => {}
            // Yields and spin lock retries at DPC level go on too (waits at DPC level do not
            // occur: NT forbids them)
            AfterExit::End if steps < RAISED_IRQL_LIMIT && raised_irql(&state, view) => {}
            AfterExit::End => {
                yielded = true;
                break;
            }
            AfterExit::Stop(stop) => return Quantum { state, before, steps, yielded, stop: Some(stop) },
        }
    }
    Quantum { state, before, steps, yielded, stop: None }
}

/// An exit of guest code: spin hints cost part of the quantum (no lock); debug prints and
/// kernel calls go to the kernel under the lock; anything else stops the run
/// Whether the thread runs at DPC level or above (its PCR's IRQL byte)
fn raised_irql(state: &ThreadState, view: &mut GuestMemory) -> bool {
    use frey_cpu::memory::Memory;
    let address = state.gpr[13] as u32 + crate::kernel::layout::pcr::CURRENT_IRQL;
    view.read_u8(address).is_ok_and(|irql| irql >= DISPATCH_LEVEL)
}

#[allow(clippy::too_many_arguments)]
fn handle_exit(
    run: &Run,
    view: &mut GuestMemory,
    ring: &mut Ring,
    index: usize,
    state: &mut ThreadState,
    exit: Exit,
    steps: &mut u64,
) -> AfterExit {
    if exit == Exit::Yield {
        *steps += YIELD_HINT_COST;
        return if *steps >= QUANTUM { AfterExit::End } else { AfterExit::Continue };
    }
    if let Exit::SystemCall { .. } = exit {
        let site = state.pc.wrapping_sub(4);
        let arguments = [state.gpr[3] as u32, state.gpr[4] as u32, state.gpr[5] as u32];
        let fast = run.fast.has(site);
        ring.record(Event::Call { thread: index, site, arguments, fast });
        if let Some(after) = fast_call(run, view, state) {
            return after;
        }
    }
    let mut guard = run.lock();
    let system = &mut *guard.system;
    if exit == (Exit::Trap { word: DEBUG_PRINT_TRAP }) {
        system.debug_print(state);
        state.pc = state.pc.wrapping_add(4);
        return AfterExit::Continue;
    }
    let thread = system.kernel.scheduler.threads[index].block.id;
    let Exit::SystemCall { .. } = exit else {
        return AfterExit::Stop(Stop::Cpu { exit, pc: state.pc, thread });
    };
    run.time.calls.fetch_add(1, Ordering::Relaxed);
    let call_site = state.pc.wrapping_sub(4);
    let after = if call_site == system.kernel.thread_exit_stub {
        match system.exit_thread(index, state.gpr[3] as u32) {
            Some(stop) => AfterExit::Stop(stop),
            None => AfterExit::End,
        }
    } else {
        match system.call_import(index, state, call_site) {
            AfterCall::Continue => AfterExit::Continue,
            AfterCall::EndQuantum => AfterExit::End,
            AfterCall::Stop(stop) => AfterExit::Stop(stop),
        }
    };
    // The call may have readied threads other workers run
    if system.wake_pending {
        run.wake.notify_all();
    }
    after
}

/// A kernel call with a fast form (`fast_calls`), made without the lock
fn fast_call(run: &Run, view: &mut GuestMemory, state: &mut ThreadState) -> Option<AfterExit> {
    let call_site = state.pc.wrapping_sub(4);
    Some(match run.fast.run(call_site, state, view)? {
        Ok(FastExit::Continue) => AfterExit::Continue,
        Ok(FastExit::EndQuantum) => AfterExit::End,
        Err(fault) => AfterExit::Stop(Stop::Cpu { exit: Exit::MemoryFault(fault), pc: call_site, thread: 0 }),
    })
}

/// Under the lock: thread `index`'s registers back to the scheduler, its accounting, the
/// run's stop
fn finish<'s, 'a>(run: &Run<'s, 'a>, index: usize, quantum: Quantum) -> Held<'s, 'a> {
    let mut guard = run.lock();
    let system = &mut *guard.system;
    let now = system.kernel.clock.system_time();
    let instructions = quantum.state.retired_instructions - quantum.before;
    let thread = &mut system.kernel.scheduler.threads[index];
    let (id, pc) = (thread.block.id, quantum.state.pc);
    thread.state = quantum.state;
    thread.running = false;
    // A wait that began in this quantum may already be satisfied (signals while the registers
    // were out wait for this, `Scheduler::wake`): checked at the next pick
    let waiting = matches!(thread.status, crate::kernel::scheduler::ThreadStatus::Waiting(_));
    // A yield after (almost) no work, or full quanta ending in the same loop: spinning
    let polling = quantum.steps >= QUANTUM && thread.note_quantum_end(pc);
    let spinning = quantum.yielded && quantum.steps <= IDLE_TURN_INSTRUCTIONS || polling;
    thread.backoff_until = if spinning { now + SPIN_BACKOFF_TICKS } else { 0 };
    system.retired_instructions += instructions;
    *system.samples.entry((id, pc)).or_default() += instructions;
    let entry = system.thread_time.entry(id).or_default();
    entry.0 += 1;
    entry.1 += instructions;
    run.steps.fetch_add(quantum.steps, Ordering::Relaxed);
    if waiting {
        system.wake_pending = true;
        run.wake.notify_all();
    }
    if let Some(stop) = quantum.stop {
        guard.stop.get_or_insert(stop);
        run.wake.notify_all();
    }
    guard
}
