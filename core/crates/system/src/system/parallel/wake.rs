// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Per-worker sleep and notification. Snapshot events before picking a thread,
//! then recheck under the sleep lock after registering. CPU progress can skip
//! unchanged fences, but targeted wakeups and GPU interrupts always take priority.

use super::{idle::Observed, FastCalls, Readied, WORKERS};
use crate::memory::{FenceWatch, GuestMemory};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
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
    /// Recheck observed RAM under the sleep lock after a write.
    Observed,
    Backoff,
    Fence(FenceWatch),
}

impl SleepKind {
    fn is_backoff(self) -> bool {
        matches!(self, Self::Backoff | Self::Observed | Self::Fence(_))
    }

    fn needs_retry(self, memory: Option<&GuestMemory>) -> bool {
        match self {
            Self::Fence(watch) => !memory.is_some_and(|view| watch.unchanged(view)),
            Self::Observed | Self::Backoff => true,
            _ => false,
        }
    }
}

/// Only snapshots cross the sleep lock. Page guards stay with the scheduler.
#[derive(Default)]
struct Sleeping {
    kind: SleepKind,
    observed: Option<Observed>,
}

impl Sleeping {
    fn needs_cpu_wake(&self, memory: &GuestMemory, fast: &FastCalls, progress: bool) -> bool {
        match self.kind {
            SleepKind::Backoff => progress,
            SleepKind::Observed => self
                .observed
                .as_ref()
                .is_none_or(|inputs| !inputs.stable(memory, fast)),
            _ => self.kind.needs_retry(Some(memory)),
        }
    }
}

/// One snapshot before picking work. GPU interrupts always break a fence wait,
/// even on a worker other than the interrupt processor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Seen {
    pub(super) worker: u64,
    timer: u64,
    pub(super) progress: u64,
    pub(super) cpu_progress: u64,
    interrupt: u64,
}

/// Time allowed from the pick, including the gap before parking. The
/// timestamp uses the same monotonic nanoseconds as worker accounting.
#[derive(Clone, Copy)]
pub(super) struct WaitTime {
    pub(super) began: u64,
    pub(super) duration: Duration,
}

impl WaitTime {
    fn remaining(self, now: u64) -> Duration {
        self.duration
            .saturating_sub(Duration::from_nanos(now.saturating_sub(self.began)))
    }

    #[cfg(test)]
    pub(super) fn starting_now(duration: Duration) -> Self {
        Self {
            began: super::now(),
            duration,
        }
    }
}

#[derive(Default)]
pub(super) struct Wake {
    /// The system loop may park indefinitely between GPU notifications when
    /// the single-CPU scheduler has no timer or vertical blank to service.
    pub(super) host: std::sync::OnceLock<std::thread::Thread>,
    /// A GPU load became runnable without the kernel lock. Check its current
    /// affinity and priority under that lock before asking a worker to yield.
    load_ready: AtomicBool,
    interrupt_seq: AtomicU64,
    workers: [WorkerWake; WORKERS],
    /// Incremented by events that may unblock spinning threads (`notify_backoff`): wakes only
    /// workers currently sleeping in spin backoff without locking any mutex when none are.
    backoff_seq: AtomicU64,
    /// CPU handoffs only interrupt explicit HLE backoff, separately from GPU wakes.
    cpu_progress: AtomicU64,
    /// One bit per worker, published before the final predicate check.
    /// A CPU handoff without progress still checks RAM and fence inputs.
    watched_sleepers: AtomicU8,
    yield_sleepers: AtomicU8,
}

// Dispatch writes the preemption flag on every quantum. Keep peers off its line.
#[repr(align(128))]
#[derive(Default)]
struct WorkerWake {
    /// Set and cleared under the kernel lock, checked at slice boundaries.
    preempt: AtomicBool,
    /// Incremented by events that may ready a parked thread (`notify*`)
    wake_seq: AtomicU64,
    /// Timer duty needs another scheduler pass even when the guest is
    /// still waiting on exactly the same GPU counter.
    timer_seq: AtomicU64,
    /// Current sleep state; updates to `wake_seq` serialize under this mutex so an event
    /// arriving between `seen` and `wait_after` is never missed
    sleeping: Mutex<Sleeping>,
    changed: Condvar,
    // Test observers must never consume a worker's own notification.
    #[cfg(test)]
    entered_idle: Condvar,
}

impl WorkerWake {
    fn sleeping(&self) -> MutexGuard<'_, Sleeping> {
        self.sleeping
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Return whether the worker was parked. Every sleep returns to the
    /// scheduler on a targeted notification, including a fence or poll.
    /// The count goes up under the lock: a worker between its look (`wait_after`) and its
    /// sleep holds it, so it either sees the new count or is asleep when this reads its state
    fn notify(&self) -> bool {
        let sleeping = self.sleeping();
        self.notify_locked(&sleeping)
    }

    fn notify_locked(&self, sleeping: &Sleeping) -> bool {
        self.wake_seq.fetch_add(1, Ordering::Release);
        let kind = sleeping.kind;
        if kind != SleepKind::Awake {
            self.changed.notify_all();
        }
        kind != SleepKind::Awake
    }
}

impl Wake {
    #[cfg(test)]
    pub(super) fn wait_until_all_idle(&self) {
        const IDLE_TIMEOUT: Duration = Duration::from_secs(3);
        let deadline = std::time::Instant::now() + IDLE_TIMEOUT;
        while let Some(worker) = self
            .workers
            .iter()
            .find(|worker| worker.sleeping().kind != SleepKind::Idle)
        {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            assert!(!left.is_zero(), "workers failed to park");
            let (_guard, _) = worker
                .entered_idle
                .wait_timeout_while(worker.sleeping(), left, |s| s.kind != SleepKind::Idle)
                .unwrap();
        }
    }

    pub(super) fn notify_worker(&self, worker: usize) {
        self.workers[worker].notify();
    }

    /// Serialize with the final sleep predicate. A handoff is independent
    /// of targeted work, so neither event can hide the other.
    pub(super) fn notify_timer(&self, worker: usize) {
        let wake = &self.workers[worker];
        let sleeping = wake.sleeping();
        wake.timer_seq.fetch_add(1, Ordering::Release);
        if sleeping.kind != SleepKind::Awake {
            wake.changed.notify_one();
        }
    }

    pub(super) fn notify_load(&self, worker: usize) {
        // One acquire must cover every completion coalesced before it.
        self.load_ready.fetch_or(true, Ordering::Release);
        self.notify_worker(worker);
    }

    pub(super) fn load_ready(&self) -> bool {
        self.load_ready.load(Ordering::Relaxed)
    }

    pub(super) fn take_ready_load(&self) -> bool {
        self.load_ready.swap(false, Ordering::Acquire)
    }

    pub(super) fn dispatched(&self, worker: usize) {
        self.workers[worker].preempt.store(false, Ordering::Relaxed);
    }

    pub(super) fn preempted(&self, worker: usize) -> bool {
        self.workers[worker].preempt.load(Ordering::Relaxed)
    }

    /// Wakes every worker: stops, and global state transitions
    pub(super) fn notify_all(&self) {
        for worker in &self.workers {
            worker.notify();
        }
    }

    /// Progress without an interrupt. With no spinning sleepers, no mutex is needed.
    pub(super) fn notify_backoff(&self, memory: Option<&GuestMemory>) {
        // A progress callback can belong to a different counter.
        // Without a view the only safe choice is to retry every fence.
        self.backoff_seq.fetch_add(1, Ordering::SeqCst);
        self.notify_sleepers(true, 0, |sleep| sleep.kind.needs_retry(memory));
    }

    /// Publish the handoff before checking registrations. A repeated yield can
    /// still change a watched input, but only progress interrupts HLE backoff.
    /// Check both kinds under one lock per registered worker.
    pub(super) fn notify_cpu(&self, memory: &GuestMemory, fast: &FastCalls, progress: bool) {
        if progress {
            self.cpu_progress.fetch_add(1, Ordering::SeqCst);
        } else {
            std::sync::atomic::fence(Ordering::SeqCst);
        }
        self.notify_sleepers(progress, 0, |sleep| {
            sleep.needs_cpu_wake(memory, fast, progress)
        });
    }

    /// Publish the page invalidation before checking registration. A worker
    /// missed by this scan must see the invalidation on its second check.
    pub(super) fn notify_observed(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        self.notify_sleepers(false, 0, |sleep| sleep.kind == SleepKind::Observed);
    }

    #[inline]
    fn notify_sleepers(
        &self,
        include_yields: bool,
        already_notified: u8,
        retry: impl Fn(&Sleeping) -> bool,
    ) {
        let mut sleepers = self.watched_sleepers.load(Ordering::SeqCst);
        if include_yields {
            sleepers |= self.yield_sleepers.load(Ordering::SeqCst);
        }
        sleepers &= !already_notified;
        while sleepers != 0 {
            let worker = sleepers.trailing_zeros() as usize;
            sleepers &= sleepers - 1;
            let wake = &self.workers[worker];
            let sleeping = wake.sleeping();
            if retry(&sleeping) {
                wake.changed.notify_one();
            }
        }
    }

    /// Wake the worker hosting the interrupt stub, plus all backoff
    /// sleepers. Only a busy target needs a spare worker for housekeeping.
    pub(super) fn notify_gpu_interrupt(&self, preferred: usize) {
        self.interrupt_seq.fetch_add(1, Ordering::Release);
        self.backoff_seq.fetch_add(1, Ordering::SeqCst);
        let target = preferred % WORKERS;
        let parked = self.workers[target].notify();
        // The target's own sequence also covers a simultaneous registration.
        self.notify_sleepers(true, 1 << target, |sleep| sleep.kind.is_backoff());
        if parked {
            return;
        }
        for (worker, wake) in self.workers.iter().enumerate() {
            if worker != target {
                let sleeping = wake.sleeping();
                if sleeping.kind == SleepKind::Idle {
                    wake.notify_locked(&sleeping);
                    break;
                }
            }
        }
    }

    /// Wakes the workers with a thread to run but `except` (the caller looks itself), and
    /// asks those running a thread of a lower priority to end its quantum
    pub(super) fn notify_workers(
        &self,
        readied: Readied,
        except: usize,
        covered: impl Fn(usize, &Observed) -> bool,
    ) {
        if readied.wake == 0 && readied.preempt == 0 {
            return;
        }
        for (worker, wake) in self.workers.iter().enumerate() {
            if readied.preempt & (1 << worker) != 0 {
                wake.preempt.store(true, Ordering::Relaxed);
            }
            if worker != except && readied.wake & (1 << worker) != 0 {
                // Before registration always advance the sequence. Once a
                // worker is asleep, check its actual inputs under this lock.
                let sleeping = wake.sleeping();
                if readied.preempt & (1 << worker) == 0
                    && sleeping
                        .observed
                        .as_ref()
                        .is_some_and(|inputs| covered(worker, inputs))
                {
                    continue;
                }
                wake.notify_locked(&sleeping);
            }
        }
    }

    #[inline]
    pub(super) fn sequence(&self, worker: usize) -> u64 {
        self.workers[worker].wake_seq.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn seen(&self, worker: usize) -> Seen {
        Seen {
            worker: self.sequence(worker),
            timer: self.workers[worker].timer_seq.load(Ordering::Acquire),
            progress: self.backoff_seq.load(Ordering::Acquire),
            cpu_progress: self.cpu_progress.load(Ordering::Acquire),
            interrupt: self.interrupt_seq.load(Ordering::Acquire),
        }
    }

    /// A shared timer may have returned the worker to the kernel while
    /// its own fence was pending. Never absorb an IRQ or a targeted wake.
    pub(super) fn fence_uninterrupted(&self, worker: usize, seen: Seen) -> bool {
        self.sequence(worker) == seen.worker
            && self.interrupt_seq.load(Ordering::Acquire) == seen.interrupt
    }

    pub(super) fn wait_after(
        &self,
        worker: usize,
        seen: Seen,
        timeout: WaitTime,
        kind: SleepKind,
        view: &GuestMemory,
    ) {
        self.wait_if(
            worker,
            seen,
            timeout,
            kind,
            None,
            |progress, _| match kind {
                SleepKind::Backoff => {
                    progress == seen.progress
                        && self.cpu_progress.load(Ordering::SeqCst) == seen.cpu_progress
                }
                SleepKind::Fence(watch) => {
                    self.interrupt_seq.load(Ordering::Acquire) == seen.interrupt
                        && watch.unchanged(view)
                }
                SleepKind::Observed => unreachable!("use wait_for_inputs for observed polls"),
                _ => true,
            },
        );
    }

    pub(super) fn wait_for_inputs(
        &self,
        worker: usize,
        seen: Seen,
        timeout: WaitTime,
        inputs: Observed,
        view: &GuestMemory,
        fast: &FastCalls,
    ) {
        self.wait_if(
            worker,
            seen,
            timeout,
            SleepKind::Observed,
            Some(inputs),
            |_, observed| {
                self.interrupt_seq.load(Ordering::Acquire) == seen.interrupt
                    && observed.unwrap().stable(view, fast)
            },
        );
    }

    #[cfg(test)]
    /// The predicate runs under the worker lock and must only read shared state.
    pub(super) fn wait_observed(
        &self,
        worker: usize,
        seen: Seen,
        timeout: Duration,
        unchanged: impl Fn() -> bool,
    ) {
        self.wait_if(
            worker,
            seen,
            WaitTime::starting_now(timeout),
            SleepKind::Observed,
            None,
            |_, _| self.interrupt_seq.load(Ordering::Acquire) == seen.interrupt && unchanged(),
        );
    }

    fn wait_if(
        &self,
        worker: usize,
        seen: Seen,
        timeout: WaitTime,
        kind: SleepKind,
        inputs: Option<Observed>,
        retry_later: impl Fn(u64, Option<&Observed>) -> bool,
    ) {
        let wake = &self.workers[worker];
        let mut sleeping = wake.sleeping();
        let unchanged = |observed: Option<&Observed>| {
            if wake.wake_seq.load(Ordering::Acquire) != seen.worker
                || wake.timer_seq.load(Ordering::Acquire) != seen.timer
            {
                return false;
            }
            if !kind.is_backoff() {
                return true;
            }
            // Pair with notify_backoff even for a fence: it may have published
            // between the counter load and registration in the sleeper mask.
            let progress = self.backoff_seq.load(Ordering::SeqCst);
            retry_later(progress, observed)
        };
        if !unchanged(inputs.as_ref()) {
            return;
        }
        *sleeping = Sleeping {
            kind,
            observed: inputs,
        };
        #[cfg(test)]
        if kind == SleepKind::Idle {
            wake.entered_idle.notify_one();
        }
        let bit = 1u8 << worker;
        let mask = match kind {
            SleepKind::Backoff => Some(&self.yield_sleepers),
            SleepKind::Observed | SleepKind::Fence(_) => Some(&self.watched_sleepers),
            SleepKind::Idle | SleepKind::Awake => None,
        };
        if let Some(mask) = mask {
            mask.fetch_or(bit, Ordering::SeqCst);
        }
        // Acquiring the sleep lock or checking the observed inputs may
        // itself have taken the remainder of a shared timer's budget.
        let left = timeout.remaining(super::now());
        if !left.is_zero() {
            (sleeping, _) = wake
                .changed
                .wait_timeout_while(sleeping, left, |sleep| unchanged(sleep.observed.as_ref()))
                .unwrap_or_else(|poison| poison.into_inner());
        }
        if let Some(mask) = mask {
            mask.fetch_and(!bit, Ordering::Relaxed);
        }
        *sleeping = Sleeping::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn time_before_parking_counts_towards_the_selected_deadline() {
        use frey_gpu::bus::GpuBus;
        let wait = WaitTime {
            began: 1_000,
            duration: Duration::from_micros(100),
        };
        assert_eq!(wait.remaining(81_000), Duration::from_micros(20));
        assert_eq!(wait.remaining(101_000), Duration::ZERO);
        assert_eq!(wait.remaining(120_000), Duration::ZERO);
        let wake = Wake::default();
        let mut memory = GuestMemory::new();
        memory.gpu_view().write_fence(0x3000, 7);
        let watch = memory.fence_watch([0xc000_3000, 7]).unwrap();
        let due = WaitTime::starting_now(Duration::ZERO);
        for kind in [SleepKind::Idle, SleepKind::Backoff, SleepKind::Fence(watch)] {
            wake.wait_after(0, wake.seen(0), due, kind, &memory);
            assert!(wake.workers[0].sleeping().kind == SleepKind::Awake);
            assert_eq!(wake.watched_sleepers.load(Ordering::Acquire), 0);
            assert_eq!(wake.yield_sleepers.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn preemption_belongs_to_the_worker_of_one_session() {
        let (first, second) = (Wake::default(), Wake::default());
        first.notify_workers(
            Readied {
                wake: 0,
                preempt: 1,
            },
            0,
            |_, _| false,
        );
        assert!(!second.preempted(0));
        second.dispatched(0);
        assert!(first.preempted(0));
        assert!(!first.preempted(1));
        first.dispatched(0);
        assert!(!first.preempted(0));
    }

    #[test]
    fn timer_handoff_interrupts_parking_without_invalidating_a_fence() {
        use frey_gpu::bus::GpuBus;
        let mut memory = GuestMemory::new();
        memory.gpu_view().write_fence(0x3000, 7);
        let watch = memory.fence_watch([0xc000_3000, 7]).unwrap();
        let wake = Wake::default();
        let seen = wake.seen(0);
        wake.notify_timer(0);
        let began = std::time::Instant::now();
        wake.wait_after(
            0,
            seen,
            WaitTime::starting_now(Duration::from_secs(5)),
            SleepKind::Fence(watch),
            &memory,
        );
        assert!(began.elapsed() < Duration::from_secs(2));
        assert!(wake.fence_uninterrupted(0, seen));
        wake.notify_worker(0);
        wake.notify_timer(0);
        assert!(!wake.fence_uninterrupted(0, seen));
    }

    #[test]
    fn interrupt_uses_a_parked_dispatcher_before_waking_a_spare_worker() {
        let wake = Wake::default();
        wake.workers[0].sleeping().kind = SleepKind::Idle;
        for kind in [SleepKind::Idle, SleepKind::Backoff, SleepKind::Observed] {
            wake.workers[1].sleeping().kind = kind;
            let before = wake.seen(1);
            wake.notify_gpu_interrupt(1);
            assert_ne!(wake.sequence(1), before.worker);
            assert_ne!(wake.seen(1).progress, before.progress);
            assert_eq!(wake.sequence(0), 0);
        }
        wake.workers[1].sleeping().kind = SleepKind::Awake;
        wake.workers[2].sleeping().kind = SleepKind::Idle;
        wake.notify_gpu_interrupt(1);
        assert_eq!(wake.sequence(0), 1);
        assert_eq!(wake.sequence(2), 0);
    }

    #[test]
    fn fence_continuation_rejects_a_targeted_wake_or_an_irq() {
        let wake = Wake::default();
        let seen = wake.seen(0);
        wake.notify_worker(1);
        assert!(wake.fence_uninterrupted(0, seen));
        wake.notify_worker(0);
        assert!(!wake.fence_uninterrupted(0, seen));
        let seen = wake.seen(0);
        wake.notify_gpu_interrupt(1);
        assert!(!wake.fence_uninterrupted(0, seen));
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
            WaitTime::starting_now(Duration::from_secs(5)),
            SleepKind::Fence(watch),
            &memory,
        );
        assert!(began.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn only_unchanged_progress_can_skip_a_fence_wakeup() {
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
            wake.wait_after(
                0,
                seen,
                WaitTime::starting_now(Duration::from_secs(5)),
                kind,
                &memory,
            );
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
            |_, _| false,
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
        let publications = memory.view();
        gpu.set_fence_waker(move || publish.notify_backoff(Some(&publications)));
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
                        WaitTime::starting_now(Duration::from_secs(5)),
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
        while wake.watched_sleepers.load(Ordering::Acquire) & 3 != 3 {
            assert!(began.elapsed() < Duration::from_secs(2));
            std::thread::yield_now();
        }
        gpu.write_fence(0x3004, 9);
        wake.notify_backoff(Some(&memory));
        gpu.write_fence(0x3000, 11);
        for handle in handles {
            assert_eq!(handle.join().unwrap(), Some(11));
        }
        assert!(began.elapsed() < Duration::from_secs(3));
        assert_eq!(wake.watched_sleepers.load(Ordering::Acquire), 0);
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

    fn wait_registered(wake: &Wake, worker: usize, kind: SleepKind) {
        let start = Instant::now();
        while wake.workers[worker].sleeping().kind != kind {
            assert!(start.elapsed() < LIMIT);
            std::thread::yield_now();
        }
    }

    #[test]
    fn ready_sweeps_preserve_registered_waits_but_not_new_work() {
        use crate::system::{
            audit_deep::import_test_system, create_thread, parallel::Pick, poll::TickWait,
        };
        let (mut system, _) = import_test_system();
        let peer = create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            PAGE,
            0x1000,
            &[],
            false,
        )
        .unwrap();
        system.kernel.scheduler.threads[peer].suspend_count = 1;
        let fast = FastCalls::new(&system);
        system.memory.map(WORD, PAGE).unwrap();
        let now = system.kernel.clock.system_time();
        let thread = &mut system.kernel.scheduler.threads[0];
        let worker = thread.processor() as usize;
        thread.tick_wait = Some(TickWait::fixture(&system.memory, WORD));
        thread.backoff_until = now + 500;
        let Some(Pick::Observed(_, inputs)) = system.observed_pick(&fast, worker, 0, now) else {
            panic!("expected an observed wait");
        };
        let wake = Wake::default();
        let sweep = |system: &crate::system::System| {
            wake.notify_workers(
                system.ready_workers(now, &crate::system::parallel::idle::Idle::default()),
                usize::MAX,
                |id, observed| observed.covers_ready(system, &fast, id),
            );
        };
        let before = wake.sequence(worker);
        sweep(&system);
        assert_ne!(wake.sequence(worker), before, "registration race");
        *wake.workers[worker].sleeping() = Sleeping {
            kind: SleepKind::Observed,
            observed: Some(inputs),
        };
        let registered = wake.sequence(worker);
        sweep(&system);
        assert_eq!(wake.sequence(worker), registered);
        system.kernel.scheduler.threads[peer].suspend_count = 0;
        sweep(&system);
        assert_ne!(wake.sequence(worker), registered, "new runnable peer");
        system.kernel.scheduler.threads[peer].suspend_count = 1;
        let before_write = wake.sequence(worker);
        system.memory.write_u32(WORD, 1).unwrap();
        sweep(&system);
        assert_ne!(wake.sequence(worker), before_write, "changed input");
    }

    #[test]
    fn sibling_polls_share_the_earliest_deadline_and_wake_on_either_input() {
        use crate::system::{
            audit_deep::import_test_system, create_thread, parallel::Pick, poll::TickWait,
        };
        let (mut system, _) = import_test_system();
        let peer = create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            PAGE,
            0x1000,
            &[],
            false,
        )
        .unwrap();
        let fast = FastCalls::new(&system);
        system.memory.map(WORD, 2 * PAGE).unwrap();
        let now = 100;
        let worker = system.kernel.scheduler.threads[0].processor() as usize;
        for (index, word, delay) in [(0, WORD, 500), (peer, WORD + PAGE, 200)] {
            let thread = &mut system.kernel.scheduler.threads[index];
            thread.tick_wait = Some(TickWait::fixture(&system.memory, word));
            thread.backoff_until = now + delay;
        }
        let Some(Pick::Observed(duration, inputs)) = system.observed_pick(&fast, worker, 0, now)
        else {
            panic!("both polls should sleep");
        };
        assert_eq!(duration, Duration::from_micros(20));
        let sleeping = Sleeping {
            kind: SleepKind::Observed,
            observed: Some(inputs),
        };
        {
            assert!(!sleeping.needs_cpu_wake(&system.memory, &fast, true));
        }
        system.memory.write_u32(WORD + PAGE, 1).unwrap();
        assert!(sleeping.needs_cpu_wake(&system.memory, &fast, true));
        assert!(matches!(
            system.observed_pick(&fast, worker, 0, now),
            Some(Pick::Retry)
        ));
        assert_eq!(system.kernel.scheduler.threads[peer].backoff_until, 0);
        assert!(system.observed_pick(&fast, worker, 0, now).is_none());
        system.kernel.scheduler.threads[peer].suspend_count = 1;
        let Some(Pick::Observed(_, inputs)) = system.observed_pick(&fast, worker, 0, now) else {
            panic!("suspended peer should be ignored");
        };
        assert!(inputs.stable(&system.memory, &fast));
        system.memory.write_u32(WORD, 1).unwrap();
        assert!(!inputs.stable(&system.memory, &fast));
    }

    #[test]
    fn only_progress_interrupts_hle_backoff_across_registration() {
        let (system, _) = crate::system::audit_deep::import_test_system();
        let fast = FastCalls::new(&system);
        let wake = Wake::default();
        let seen = wake.seen(0);
        wake.notify_cpu(&system.memory, &fast, false);
        assert_eq!(wake.seen(0), seen);
        wake.notify_cpu(&system.memory, &fast, true);
        let start = Instant::now();
        wake.wait_after(
            0,
            seen,
            WaitTime::starting_now(LIMIT),
            SleepKind::Backoff,
            &system.memory,
        );
        assert!(start.elapsed() < LIMIT);
        std::thread::scope(|scope| {
            let view = system.memory.worker_view();
            let wake = &wake;
            let sleeper = scope.spawn(move || {
                let start = Instant::now();
                wake.wait_after(
                    0,
                    wake.seen(0),
                    WaitTime::starting_now(LIMIT),
                    SleepKind::Backoff,
                    &view,
                );
                start.elapsed()
            });
            wait_registered(wake, 0, SleepKind::Backoff);
            assert_eq!(wake.watched_sleepers.load(Ordering::Acquire), 0);
            assert_eq!(wake.yield_sleepers.load(Ordering::Acquire), 1);
            wake.notify_cpu(&system.memory, &fast, true);
            assert!(sleeper.join().unwrap() < LIMIT);
        });
    }

    #[test]
    fn ram_wait_wakes_at_cpu_handoff_without_protecting_the_page() {
        use crate::system::{audit_deep::import_test_system, parallel::Pick, poll::Observer};
        let (mut system, mut state) = import_test_system();
        let fast = FastCalls::new(&system);
        system.memory.map(WORD, PAGE).unwrap();
        system.memory.map(state.pc, PAGE).unwrap();
        // ld r7,0(r4), b -4
        system.memory.write_u32(state.pc, 0xe8e4_0000).unwrap();
        system.memory.write_u32(state.pc + 4, 0x4bff_fffc).unwrap();
        state.gpr[4] = WORD.into();
        state.gpr[7] = 0;
        let mut observer = Observer::default();
        observer.begin_ram(&state, &system.memory);
        while observer.observing() {
            observer.run_step(&mut state, &mut system.memory, |_, _, _, _| unreachable!());
        }
        let thread = &mut system.kernel.scheduler.threads[0];
        let worker = thread.processor() as usize;
        thread.tick_wait = Some(observer.pending.take().unwrap());
        thread.backoff_until = 1000;
        let Some(Pick::Observed(_, inputs)) = system.observed_pick(&fast, worker, 0, 1) else {
            panic!("missing wait")
        };
        let wake = Wake::default();
        let view = system.memory.worker_view();
        std::thread::scope(|scope| {
            let (wake, fast) = (&wake, &fast);
            let sleeper = scope.spawn(move || {
                let start = Instant::now();
                wake.wait_for_inputs(
                    worker,
                    wake.seen(worker),
                    WaitTime::starting_now(LIMIT),
                    inputs,
                    &view,
                    fast,
                );
                start.elapsed()
            });
            wait_registered(wake, worker, SleepKind::Observed);
            system.memory.write_u32(WORD + 8, 1).unwrap();
            wake.notify_cpu(&system.memory, fast, true);
            assert!(wake.workers[worker].sleeping().kind == SleepKind::Observed);
            system.memory.write_u32(WORD + 4, 1).unwrap();
            wake.notify_cpu(&system.memory, fast, false);
            assert!(sleeper.join().unwrap() < LIMIT);
        });
    }

    #[test]
    fn restored_word_invalidates_the_worker_snapshot_before_registration() {
        use crate::system::{audit_deep::import_test_system, parallel::Pick, poll::TickWait};
        let (mut system, _) = import_test_system();
        let fast = FastCalls::new(&system);
        system.memory.map(WORD, PAGE).unwrap();
        system.memory.write_u32(WORD, 7).unwrap();
        let now = system.kernel.clock.system_time();
        let thread = &mut system.kernel.scheduler.threads[0];
        let worker = thread.processor() as usize;
        thread.tick_wait = Some(TickWait::fixture(&system.memory, WORD));
        thread.backoff_until = now + 500;
        let Some(Pick::Observed(_, inputs)) = system.observed_pick(&fast, worker, 0, now) else {
            panic!("expected an observed wait");
        };
        assert!(inputs.stable(&system.memory, &fast));
        system.memory.write_u32(WORD, 9).unwrap();
        system.memory.write_u32(WORD, 7).unwrap();
        // The value is restored, but the page is poll-dirty: checked_word rejects it (the
        // scheduler must re-pick), while the raw read confirms the restore.
        assert_eq!(system.memory.peek_u32(WORD), Some(7));
        assert_eq!(system.memory.checked_word(WORD), None);
        assert!(!inputs.stable(&system.memory, &fast));
        // A worker holding the snapshot must not retain the page protection.
        system.kernel.scheduler.threads[0].cancel_tick_wait();
        assert!(system.memory.observe_word(WORD).is_some());
        drop(inputs);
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
            wait_registered(wake, 0, SleepKind::Observed);
            change(wake, &mut memory);
            assert!(slept.join().unwrap() < LIMIT);
        });
        assert_eq!(wake.watched_sleepers.load(Ordering::Acquire), 0);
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
                wait_registered(wake, worker, SleepKind::Observed);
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
