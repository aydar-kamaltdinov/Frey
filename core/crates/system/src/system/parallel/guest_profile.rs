// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Wall-time profile by guest thread (env `FREY_GUEST_PROFILE=<file>`).
//!
//! Why: the instruction profile (`FREY_HOT_FILE`) weighs where quanta end, and host profilers
//! see host threads, while a guest thread moves between workers. In Far Cry 3 neither could
//! say whether the busiest guest thread worked or polled an empty job queue. A watcher sends
//! every worker a signal each `SAMPLE_EVERY`; the handler stores the interrupted host pc and
//! the guest thread the worker runs (async-signal-safe: atomics only). The watcher drains the
//! samples and rewrites `<file>` once a second: one line per (guest thread, what the worker
//! did, host location) with its count, the busiest first. Generated code is `generated
//! <host address>`: the JIT block map (`FREY_JIT_MAP`) turns it into guest code.
//!
//! A diagnostic, off by default. The worker session owns the watcher and its counts.
//! It sleeps between runs and writes a final report before the next session can start.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::stall_stacks::{interrupted_pc, native_frame};
use super::{DOING_NAMES, WORKERS, WORKER_STATES};

/// `DOING_NAMES` of a worker in guest code
const RUNNING: &str = "running guest code";
/// How often each worker is sampled
const SAMPLE_EVERY: Duration = Duration::from_millis(1);
/// How often the profile file is rewritten
const WRITE_EVERY: Duration = Duration::from_secs(1);
/// The signal that asks a worker for a sample (unused by the runtime and by stall stacks)
const PROFILE_SIGNAL: libc::c_int = libc::SIGPROF;

/// One worker's latest sample, written by its handler and taken by the watcher
struct Slot {
    /// Samples written (the watcher remembers the last one it took)
    written: AtomicU64,
    pc: AtomicU64,
    thread: AtomicU32,
    doing: AtomicU32,
    /// The worker's latest system call (`WorkerState::call_site`)
    site: AtomicU32,
}

static SLOTS: [Slot; WORKERS] = [const {
    Slot {
        written: AtomicU64::new(0),
        pc: AtomicU64::new(0),
        thread: AtomicU32::new(0),
        doing: AtomicU32::new(0),
        site: AtomicU32::new(0),
    }
}; WORKERS];

// The signal slots are process-wide. Only one session may sample them at a time.
enum Phase {
    Idle,
    Watching,
    Closing,
}

struct Registry {
    phase: Phase,
    // Registered pthreads (0: none). Signal under the registry lock.
    owners: [usize; WORKERS],
}

impl Registry {
    fn should_park(&self) -> bool {
        matches!(self.phase, Phase::Watching) && self.owners == [0; WORKERS]
    }
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry {
    phase: Phase::Idle,
    owners: [0; WORKERS],
});
static ACTIVE: Condvar = Condvar::new();
#[cfg(test)]
static SAMPLED: Condvar = Condvar::new();

fn registry() -> MutexGuard<'static, Registry> {
    REGISTRY.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    /// The worker slot of this host thread (`usize::MAX`: none); read by the signal handler
    static SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

pub(super) struct Profile(Option<JoinHandle<()>>);

impl Profile {
    pub(super) fn start() -> Option<Self> {
        Self::start_at(std::env::var("FREY_GUEST_PROFILE").ok()?)
    }

    fn start_at(path: String) -> Option<Self> {
        let mut workers = registry();
        if !matches!(workers.phase, Phase::Idle) || !install_handler() {
            return None;
        }
        // Ignore the previous session's last samples without racing the first registration.
        let taken = std::array::from_fn(|i| SLOTS[i].written.load(Ordering::Acquire));
        let watcher = std::thread::Builder::new()
            .name("frey-guest-profile".into())
            .spawn(move || watch(&path, taken))
            .ok()?;
        workers.phase = Phase::Watching;
        Some(Self(Some(watcher)))
    }

    pub(super) fn register(&self, worker: usize) -> Registration<'_> {
        let mut workers = registry();
        let first = workers.should_park();
        SLOT.with(|slot| slot.set(worker));
        workers.owners[worker] = unsafe { libc::pthread_self() } as usize;
        if first {
            ACTIVE.notify_one();
        }
        Registration {
            worker,
            _profile: self,
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        registry().phase = Phase::Closing;
        ACTIVE.notify_one();
        if let Some(watcher) = self.0.take() {
            let _ = watcher.join();
        }
        registry().phase = Phase::Idle;
    }
}

pub(super) struct Registration<'a> {
    worker: usize,
    _profile: &'a Profile,
    // Registration affects the calling thread's signal handling.
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl Drop for Registration<'_> {
    fn drop(&mut self) {
        let mut workers = registry();
        SLOT.with(|slot| slot.set(usize::MAX));
        workers.owners[self.worker] = 0;
    }
}

fn install_handler() -> bool {
    static INSTALLED: OnceLock<bool> = OnceLock::new();
    *INSTALLED.get_or_init(|| {
        // SAFETY: a handler that only reads its context and stores atomics
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = handler as *const () as usize;
            action.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
            libc::sigemptyset(&mut action.sa_mask);
            libc::sigaction(PROFILE_SIGNAL, &action, std::ptr::null_mut()) == 0
        }
    })
}

/// Samples counted by (guest thread, what the worker did, host pc)
type Counts = BTreeMap<(u32, u32, u64), u64>;

fn watch(path: &str, mut taken: [u64; WORKERS]) {
    let mut counts = Counts::new();
    let mut written = Instant::now();
    loop {
        let closing = {
            let workers = ACTIVE
                .wait_while(registry(), |r| r.should_park())
                .unwrap_or_else(|e| e.into_inner());
            let (workers, _) = ACTIVE
                .wait_timeout_while(workers, SAMPLE_EVERY, |r| {
                    matches!(r.phase, Phase::Watching)
                })
                .unwrap_or_else(|e| e.into_inner());
            for (worker, &thread) in workers.owners.iter().enumerate() {
                let slot = &SLOTS[worker];
                // The previous signal's sample, if its handler has run
                let count = slot.written.load(Ordering::Acquire);
                if count != taken[worker] {
                    taken[worker] = count;
                    let doing = slot.doing.load(Ordering::Relaxed);
                    // Generated or host code: the host pc; the kernel: the call
                    let place = if DOING_NAMES.get(doing as usize) == Some(&RUNNING) {
                        slot.pc.load(Ordering::Relaxed)
                    } else {
                        u64::from(slot.site.load(Ordering::Relaxed))
                    };
                    let key = (slot.thread.load(Ordering::Relaxed), doing, place);
                    *counts.entry(key).or_default() += 1;
                    // Only the watcher can notify. The signal handler must stay lock-free.
                    #[cfg(test)]
                    SAMPLED.notify_one();
                }
                if thread != 0 {
                    // SAFETY: registered workers unregister under this lock before exiting
                    unsafe {
                        libc::pthread_kill(thread as libc::pthread_t, PROFILE_SIGNAL);
                    }
                }
            }
            matches!(workers.phase, Phase::Closing)
        };
        if closing || written.elapsed() >= WRITE_EVERY {
            written = Instant::now();
            let _ = std::fs::write(path, report(&counts));
        }
        if closing {
            return;
        }
    }
}

/// The profile's text: per guest thread its samples, then each location's share
fn report(counts: &Counts) -> String {
    let mut by_place: BTreeMap<(u32, String), u64> = BTreeMap::new();
    let mut by_thread: BTreeMap<u32, u64> = BTreeMap::new();
    for (&(thread, doing, pc), &count) in counts {
        let doing = DOING_NAMES.get(doing as usize).unwrap_or(&"?");
        let place = match *doing {
            // Keep the raw PC format for offline lookup in FREY_JIT_MAP.
            RUNNING => native_frame(pc).unwrap_or_else(|| format!("generated {pc:#x}")),
            "picking" | "starting" => (*doing).to_string(),
            // Sleeping with a thread: its backoff (a spinning thread waits before it runs)
            _ => format!("{doing}, latest system call at {pc:08X}"),
        };
        *by_place.entry((thread, place)).or_default() += count;
        *by_thread.entry(thread).or_default() += count;
    }
    let total: u64 = by_thread.values().sum();
    let mut threads: Vec<_> = by_thread.into_iter().collect();
    threads.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
    let mut text = format!(
        "guest profile: {total} samples, one per worker every {} ms (thread 0: no guest thread)\n",
        SAMPLE_EVERY.as_millis()
    );
    for (thread, samples) in threads {
        text.push_str(&format!("thread {thread}: {samples} samples\n"));
        let mut places: Vec<_> = by_place
            .iter()
            .filter(|((owner, _), _)| *owner == thread)
            .collect();
        places.sort_by_key(|&(_, &count)| std::cmp::Reverse(count));
        for ((_, place), &count) in places {
            text.push_str(&format!("  {count:8}  {place}\n"));
        }
    }
    text
}

extern "C" fn handler(
    _signal: libc::c_int,
    _info: *mut libc::siginfo_t,
    context: *mut libc::c_void,
) {
    let worker = SLOT.with(std::cell::Cell::get);
    let Some(slot) = SLOTS.get(worker) else {
        return;
    };
    // SAFETY: the kernel's signal frame of this thread
    let pc = unsafe { interrupted_pc(context) };
    slot.pc.store(pc, Ordering::Relaxed);
    slot.thread.store(
        WORKER_STATES[worker].thread_id.load(Ordering::Relaxed),
        Ordering::Relaxed,
    );
    slot.doing.store(
        WORKER_STATES[worker].doing.load(Ordering::Relaxed) as u32,
        Ordering::Relaxed,
    );
    slot.site.store(
        WORKER_STATES[worker].call_site.load(Ordering::Relaxed),
        Ordering::Relaxed,
    );
    slot.written.fetch_add(1, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_watcher_parks_until_a_worker_registers_or_the_session_ends() {
        let mut workers = Registry {
            phase: Phase::Watching,
            owners: [0; WORKERS],
        };
        assert!(workers.should_park());
        workers.owners[WORKERS - 1] = 1;
        assert!(!workers.should_park());
        workers.owners[WORKERS - 1] = 0;
        assert!(workers.should_park());
        workers.phase = Phase::Closing;
        assert!(!workers.should_park());
    }

    #[test]
    fn samples_span_worker_runs_but_not_sessions() {
        let path = std::env::temp_dir().join(format!("frey-guest-profile-{}", std::process::id()));
        let start = || Profile::start_at(path.to_str().unwrap().into());
        let profile = start().unwrap();
        assert!(start().is_none());
        let written = || SLOTS[0].written.load(Ordering::Acquire);
        for _ in 0..2 {
            let before = written();
            let worker = profile.register(0);
            const SAMPLE_TIMEOUT: Duration = Duration::from_secs(2);
            let (guard, _) = SAMPLED
                .wait_timeout_while(registry(), SAMPLE_TIMEOUT, |_| written() == before)
                .unwrap();
            drop(guard);
            drop(worker);
            assert!(written() > before);
        }
        drop(profile);
        let samples = || {
            std::fs::read_to_string(&path)
                .unwrap()
                .split_whitespace()
                .nth(2)
                .unwrap()
                .parse::<u64>()
                .unwrap()
        };
        assert!(samples() >= 2);
        drop(start().unwrap());
        assert_eq!(samples(), 0);
        std::fs::remove_file(path).unwrap();
    }
}
