// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Per-worker sleep and notification. Snapshot events before picking a thread,
//! then recheck under the sleep lock after registering. CPU progress can skip
//! unchanged fences, but targeted wakeups and GPU interrupts always take priority.

use super::{Readied, WORKERS, WORKER_STATES};
use crate::memory::{FenceWatch, GuestMemory};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

/// The wake-ups of idle workers, one each: a count of events under a lock of its own, read
/// before the worker looks at the kernel and slept on until it changes (an event between the
/// look and the sleep is not lost).
///
/// A worker is woken when a thread of its processor can run (`System::ready_workers`), not
/// for every event: with one wake-up for all, each signalled event woke every idle worker to
/// take the kernel's lock and find nothing (14 million of 34 million picks in a Forza Horizon
/// 2 run, and the workers waited for the lock longer than they held it).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum SleepKind {
    #[default]
    Awake,
    /// Sleeping with no runnable thread on this worker (`Pick::Idle`)
    Idle,
    /// Waiting out a spinning/polling thread's backoff (`Pick::Thread { delay }`)
    Backoff,
    /// Recheck observed RAM under the sleep lock after a write.
    Observed,
    Fence(FenceWatch),
}

impl SleepKind {
    fn is_backoff(self) -> bool {
        matches!(self, Self::Backoff | Self::Observed | Self::Fence(_))
    }

    fn needs_retry(self, memory: Option<&GuestMemory>) -> bool {
        match self {
            Self::Fence(watch) => !memory.is_some_and(|view| watch.unchanged(view)),
            Self::Backoff | Self::Observed => true,
            _ => false,
        }
    }
}

/// One snapshot before picking work. GPU interrupts always break a fence wait,
/// even on a worker other than the interrupt processor.
#[derive(Clone, Copy)]
pub(super) struct Seen {
    worker: u64,
    pub(super) progress: u64,
    interrupt: u64,
}

#[derive(Default)]
pub(super) struct Wake {
    interrupt_seq: AtomicU64,
    workers: [WorkerWake; WORKERS],
    /// Incremented by events that may unblock spinning threads (`notify_backoff`): wakes only
    /// workers currently sleeping in spin backoff without locking any mutex when none are.
    backoff_seq: AtomicU64,
    /// Bit `worker` is set while that worker is sleeping in spin backoff (Dekker SeqCst).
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
    pub(super) fn notify_worker(&self, worker: usize) {
        self.workers[worker].notify();
    }

    /// Wakes every worker: stops, and global state transitions
    pub(super) fn notify_all(&self) {
        self.workers.iter().for_each(WorkerWake::notify);
    }

    /// Progress without an interrupt. With no spinning sleepers, no mutex is needed.
    pub(super) fn notify_backoff(&self, memory: Option<&GuestMemory>) {
        // CPU quanta finish much more often than GPU counters change. Check
        // their RAM view before waking the host thread. GPU callbacks have
        // no CPU view; the sleeper checks again before running guest code.
        self.backoff_seq.fetch_add(1, Ordering::SeqCst);
        self.notify_sleepers(|kind| kind.needs_retry(memory));
    }

    /// Publish the page invalidation before checking registration. A worker
    /// missed by this scan must see the invalidation on its second check.
    pub(super) fn notify_observed(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        self.notify_sleepers(|kind| kind == SleepKind::Observed);
    }

    #[inline]
    fn notify_sleepers(&self, retry: impl Fn(SleepKind) -> bool) {
        let sleepers = self.backoff_sleepers.load(Ordering::SeqCst);
        if sleepers == 0 {
            return;
        }
        for (worker, wake) in self.workers.iter().enumerate() {
            if sleepers & (1 << worker) != 0 {
                let sleeping = wake.sleeping();
                if retry(*sleeping) {
                    wake.changed.notify_all();
                }
            }
        }
    }

    /// GPU interrupt raised: wakes any workers in spin backoff plus `preferred` (the graphics
    /// interrupt processor's worker); if `preferred` is not currently sleeping in `Idle`, wakes
    /// at most one other `Idle` worker so `housekeeping` delivers the interrupt immediately.
    pub(super) fn notify_gpu_interrupt(&self, preferred: usize) {
        self.interrupt_seq.fetch_add(1, Ordering::Release);
        self.notify_backoff(None);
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
    pub(super) fn notify_workers(&self, readied: Readied, except: usize) {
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
    pub(super) fn seen(&self, worker: usize) -> Seen {
        Seen {
            worker: self.workers[worker].wake_seq.load(Ordering::Acquire),
            progress: self.backoff_seq.load(Ordering::Acquire),
            interrupt: self.interrupt_seq.load(Ordering::Acquire),
        }
    }

    pub(super) fn wait_after(
        &self,
        worker: usize,
        seen: Seen,
        timeout: Duration,
        kind: SleepKind,
        view: &GuestMemory,
    ) {
        self.wait_if(worker, seen, timeout, kind, |progress| match kind {
            SleepKind::Fence(watch) => {
                self.interrupt_seq.load(Ordering::Acquire) == seen.interrupt
                    && watch.unchanged(view)
            }
            SleepKind::Backoff => progress == seen.progress,
            SleepKind::Observed => unreachable!("use wait_observed with a RAM predicate"),
            _ => true,
        });
    }

    /// The predicate runs under the worker lock and must only read shared state.
    pub(super) fn wait_observed(
        &self,
        worker: usize,
        seen: Seen,
        timeout: Duration,
        unchanged: impl Fn() -> bool,
    ) {
        self.wait_if(worker, seen, timeout, SleepKind::Observed, |_| {
            self.interrupt_seq.load(Ordering::Acquire) == seen.interrupt && unchanged()
        });
    }

    fn wait_if(
        &self,
        worker: usize,
        seen: Seen,
        timeout: Duration,
        kind: SleepKind,
        retry_later: impl Fn(u64) -> bool,
    ) {
        let wake = &self.workers[worker];
        let mut sleeping = wake.sleeping();
        let unchanged = || {
            if wake.wake_seq.load(Ordering::Acquire) != seen.worker {
                return false;
            }
            if !kind.is_backoff() {
                return true;
            }
            // Pair with notify_backoff even for a fence: it may have published
            // between the counter load and registration in backoff_sleepers.
            let progress = self.backoff_seq.load(Ordering::SeqCst);
            retry_later(progress)
        };
        if !unchanged() {
            return;
        }
        *sleeping = kind;
        let bit = 1u8 << worker;
        if kind.is_backoff() {
            self.backoff_sleepers.fetch_or(bit, Ordering::SeqCst);
        }
        let (mut sleeping, _) = wake
            .changed
            .wait_timeout_while(sleeping, timeout, |_| unchanged())
            .unwrap_or_else(|poison| poison.into_inner());
        if kind.is_backoff() {
            self.backoff_sleepers.fetch_and(!bit, Ordering::Relaxed);
        }
        *sleeping = SleepKind::Awake;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn a_worker_in_backoff_wakes_on_notify_backoff_before_its_timeout() {
        let wake = std::sync::Arc::new(Wake::default());
        let sleeper = {
            let wake = wake.clone();
            std::thread::spawn(move || {
                let seen = wake.seen(0);
                let began = std::time::Instant::now();
                wake.wait_after(
                    0,
                    seen,
                    Duration::from_secs(10),
                    SleepKind::Backoff,
                    &GuestMemory::new(),
                );
                began.elapsed()
            })
        };
        let began = std::time::Instant::now();
        while *wake.workers[0].sleeping() != SleepKind::Backoff {
            assert!(began.elapsed() < Duration::from_secs(5));
            std::thread::yield_now();
        }
        wake.notify_backoff(None);
        assert!(sleeper.join().unwrap() < Duration::from_secs(5));
    }

    #[test]
    fn a_fence_arriving_before_registration_prevents_sleep() {
        use frey_gpu::bus::GpuBus;
        let mut memory = GuestMemory::new();
        let mut gpu = memory.gpu_view();
        let wake = Wake::default();
        gpu.write_fence(0x3000, 7);
        let seen = wake.seen(0);
        let watch = memory.fence_watch([0xc000_3000, 7]).unwrap();
        gpu.write_fence(0x3000, 9);
        wake.notify_backoff(None);
        let began = std::time::Instant::now();
        wake.wait_after(
            0,
            seen,
            Duration::from_secs(5),
            SleepKind::Fence(watch),
            &memory,
        );
        assert!(began.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn only_unchanged_cpu_progress_can_skip_a_fence_wakeup() {
        use frey_cpu::memory::Memory;
        use frey_gpu::bus::GpuBus;
        let mut memory = GuestMemory::new();
        let mut gpu = memory.gpu_view();
        let wake = Wake::default();
        gpu.write_fence(0x3000, 7);
        let kind = SleepKind::Fence(memory.fence_watch([0xc000_3000, 7]).unwrap());
        assert!(!kind.needs_retry(Some(&memory)));
        assert!(kind.needs_retry(None));
        let must_return = |seen| {
            let began = std::time::Instant::now();
            wake.wait_after(0, seen, Duration::from_secs(5), kind, &memory);
            assert!(began.elapsed() < Duration::from_secs(2));
        };
        let seen = wake.seen(0);
        wake.notify_gpu_interrupt(1);
        must_return(seen);
        let seen = wake.seen(0);
        wake.notify_workers(
            Readied {
                wake: 1,
                preempt: 0,
            },
            1,
        );
        must_return(seen);
        let seen = wake.seen(0);
        wake.notify_all();
        must_return(seen);
        memory.write_u32(0xe000_2000, 9).unwrap();
        assert!(kind.needs_retry(Some(&memory)));
    }

    #[test]
    fn two_workers_observe_one_fence_and_ignore_unrelated_progress() {
        use frey_gpu::bus::GpuBus;
        let mut memory = GuestMemory::new();
        let mut gpu = memory.gpu_view();
        let wake = Arc::new(Wake::default());
        let publish = wake.clone();
        gpu.set_fence_waker(move || publish.notify_backoff(None));
        gpu.write_fence(0x3000, 7);
        let (ready, subscribed) = std::sync::mpsc::channel();
        let handles = [0xc000_3000, 0xe000_2000]
            .into_iter()
            .enumerate()
            .map(|(worker, address)| {
                let view = memory.view();
                let ready = ready.clone();
                let wake = wake.clone();
                std::thread::spawn(move || {
                    let seen = wake.seen(worker);
                    let watch = view.fence_watch([address, 7]).unwrap();
                    assert!(watch.unchanged(&view));
                    ready.send(worker).unwrap();
                    wake.wait_after(
                        worker,
                        seen,
                        Duration::from_secs(5),
                        SleepKind::Fence(watch),
                        &view,
                    );
                    view.peek_u32(address)
                })
            })
            .collect::<Vec<_>>();
        drop(ready);
        for _ in 0..2 {
            subscribed.recv_timeout(Duration::from_secs(3)).unwrap();
        }
        let began = std::time::Instant::now();
        while wake.backoff_sleepers.load(Ordering::Acquire) & 3 != 3 {
            assert!(began.elapsed() < Duration::from_secs(2));
            std::thread::yield_now();
        }
        gpu.write_fence(0x3004, 9);
        wake.notify_backoff(None);
        gpu.write_fence(0x3000, 11);
        for handle in handles {
            assert_eq!(handle.join().unwrap(), Some(11));
        }
        assert!(began.elapsed() < Duration::from_secs(3));
        assert_eq!(wake.backoff_sleepers.load(Ordering::Acquire), 0);
    }
}

#[cfg(test)]
mod observed_tests {
    use super::*;
    use frey_cpu::memory::Memory;
    use std::sync::Arc;
    use std::time::Instant;

    const WORD: u32 = 0x10000;
    const PAGE: u32 = 4096;
    const LIMIT: Duration = Duration::from_secs(3);

    fn fixture() -> (GuestMemory, Arc<Wake>) {
        let mut memory = GuestMemory::new();
        memory.map(WORD, PAGE).unwrap();
        memory.write_u32(WORD, 7).unwrap();
        memory.write_u32(WORD + 4, 42).unwrap();
        let wake = Arc::new(Wake::default());
        let observer = wake.clone();
        memory.set_poll_waker(Some(Arc::new(move || observer.notify_observed())));
        (memory, wake)
    }

    fn wait_registered(wake: &Wake, worker: usize) {
        let start = Instant::now();
        while *wake.workers[worker].sleeping() != SleepKind::Observed {
            assert!(start.elapsed() < LIMIT);
            std::thread::yield_now();
        }
    }

    #[test]
    fn changed_second_word_before_registration_prevents_sleep() {
        let (mut memory, wake) = fixture();
        let seen = wake.seen(0);
        memory.write_u32(WORD + 4, 0).unwrap();
        let start = Instant::now();
        wake.wait_observed(0, seen, LIMIT, || {
            memory.checked_word(WORD) == Some(7) && memory.checked_word(WORD + 4) == Some(42)
        });
        assert!(start.elapsed() < LIMIT);
    }

    #[test]
    fn registration_rechecks_a_change_missed_by_the_sleepers_mask() {
        let (memory, wake) = fixture();
        let guard = memory.observe_word(WORD).unwrap();
        let writer = std::cell::RefCell::new(Some(memory.view()));
        let start = Instant::now();
        wake.wait_observed(0, wake.seen(0), LIMIT, || {
            let unchanged = guard.unchanged();
            // Simulate a store after sampling but before setting the sleeper bit.
            if let Some(mut writer) = writer.take() {
                writer.write_u32(WORD, 8).unwrap();
            }
            unchanged
        });
        assert!(start.elapsed() < LIMIT);
        assert!(!guard.unchanged());
    }

    fn check_wakeup(observe: bool, change: impl FnOnce(&Wake, &mut GuestMemory)) {
        let (mut memory, wake) = fixture();
        let guard = observe.then(|| memory.observe_word(WORD).unwrap());
        let view = memory.view();
        std::thread::scope(|scope| {
            let wake = &*wake;
            let slept = scope.spawn(move || {
                let start = Instant::now();
                wake.wait_observed(0, wake.seen(0), LIMIT, || {
                    guard.as_ref().is_none_or(|guard| guard.unchanged())
                        && view.checked_word(WORD) == Some(7)
                        && view.checked_word(WORD + 4) == Some(42)
                });
                start.elapsed()
            });
            wait_registered(wake, 0);
            change(wake, &mut memory);
            assert!(slept.join().unwrap() < LIMIT);
        });
        assert_eq!(wake.backoff_sleepers.load(Ordering::Acquire), 0);
    }

    #[test]
    fn progress_rechecks_unprotected_words() {
        check_wakeup(false, |wake, memory| {
            memory.write_u32(WORD, 8).unwrap();
            wake.notify_backoff(Some(memory));
        });
    }

    #[test]
    fn observed_notification_rechecks_the_second_word() {
        check_wakeup(false, |wake, memory| {
            memory.write_u32(WORD + 4, 0).unwrap();
            wake.notify_observed();
        });
    }

    #[test]
    fn targeted_wake_without_store() {
        check_wakeup(true, |wake, _| wake.notify_worker(0));
    }

    #[test]
    fn gpu_interrupt_without_store() {
        check_wakeup(true, |wake, _| wake.notify_gpu_interrupt(1));
    }

    #[test]
    fn unmap_wakes_the_observer() {
        check_wakeup(true, |_, memory| {
            memory.unmap(WORD, PAGE);
        });
    }

    #[test]
    fn restored_inputs_on_separate_pages_wake_both_observers_without_progress() {
        let (mut memory, wake) = fixture();
        let addresses = [WORD, WORD + PAGE];
        memory.map(addresses[1], PAGE).unwrap();
        memory.write_u32(addresses[1], 7).unwrap();
        let guards = addresses.map(|address| memory.observe_word(address).unwrap());
        std::thread::scope(|scope| {
            let wake = &*wake;
            for (worker, guard) in guards.iter().enumerate() {
                scope.spawn(move || {
                    let start = Instant::now();
                    wake.wait_observed(worker, wake.seen(worker), LIMIT, || guard.unchanged());
                    assert!(start.elapsed() < LIMIT);
                    assert!(!guard.unchanged());
                });
                wait_registered(wake, worker);
            }
            assert!(memory.observe_word(WORD).is_none());
            for (worker, address) in addresses.into_iter().enumerate() {
                assert!(guards[worker].unchanged());
                memory.write_u32(address, 9).unwrap();
                memory.write_u32(address, 7).unwrap();
                assert!(!guards[worker].unchanged());
            }
        });
        drop(guards);
        assert!(memory.observe_word(WORD).is_some());
        assert_eq!(memory.checked_word(addresses[1]), Some(7));
    }
}
