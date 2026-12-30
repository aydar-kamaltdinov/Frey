// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! One idle worker checks shared timers. Each worker keeps its own poll and
//! hold deadlines. All changes happen under the kernel lock before sleeping,
//! so a targeted wake between a pick and registration is covered by Wake::seen.

use super::{
    Duration, FastCalls, GuestMemory, Inputs, Pick, System, Wake, IDLE_WAIT, RUN_TIME_LIMIT,
    TICKS_PER_MICROSECOND, WORKERS,
};

use crate::kernel::scheduler::{GuestThread, IdlePlan};
use crate::memory::FenceWatch;
use std::sync::Arc;

/// One explicit GPU counter wait. The slot stays runnable and its registers
/// stay in the scheduler. Another worker may migrate it or run a new quantum
/// before this worker wakes, so never suppress a notification by slot alone.
#[derive(Clone, Copy)]
pub(super) struct FenceWait {
    index: usize,
    quanta: u64,
    pc: u32,
    /// Original deadline for re-executing the guest, never extended.
    retry_at: u64,
    pub(super) watch: FenceWatch,
}

impl FenceWait {
    /// A different processor's timeout requires a scheduler pass. If that
    /// pass found no new work here, keep the same watch up to its original
    /// deadline. No additional guest iteration is needed to read the word.
    pub(super) fn remaining(
        &self,
        system: &System,
        worker: usize,
        index: usize,
        now: u64,
    ) -> Option<IdlePlan> {
        let thread = &system.kernel.scheduler.threads[index];
        if now >= self.retry_at
            || self.index != index
            || self.quanta != thread.quanta
            || self.pc != thread.state.pc
            || thread.state.reservation.size != 0
            || !self.watch.unchanged(&system.memory)
        {
            return None;
        }
        crate::system::poll::passive_irql(&thread.state, &system.memory)?;
        system.fence_plan(worker, index, now, self.retry_at)
    }
}

pub(super) enum FenceAction {
    Wait(IdlePlan, FenceWait),
    RunPeer { index: usize, sliced: bool },
}

/// RAM snapshots shared with the waking CPU.
pub(super) struct Observed {
    first: Arc<Inputs>,
    peers: Vec<Arc<Inputs>>,
}

impl Observed {
    /// A scheduler sweep includes runnable threads already waiting here.
    /// Only suppress its notification if *every* runnable thread on this
    /// worker still owns the same registered inputs. A new peer, migration,
    /// expired deadline or changed word must cause another pick.
    pub(super) fn covers_ready(&self, system: &System, fast: &FastCalls, worker: usize) -> bool {
        let now = system.kernel.clock.system_time();
        let mut covered = false;
        for thread in &system.kernel.scheduler.threads {
            if !thread.runnable() || thread.running() || !thread.runs_on(worker, WORKERS) {
                continue;
            }
            let Some(wait) = &thread.tick_wait else {
                return false;
            };
            if thread.backoff_until <= now
                || !(Arc::ptr_eq(&self.first, &wait.inputs)
                    || self
                        .peers
                        .iter()
                        .any(|peer| Arc::ptr_eq(peer, &wait.inputs)))
                || !wait.valid(&system.memory, fast)
            {
                return false;
            }
            covered = true;
        }
        covered
    }

    pub(super) fn stable(&self, memory: &GuestMemory, fast: &FastCalls) -> bool {
        self.first.stable(memory, fast) && self.peers.iter().all(|peer| peer.stable(memory, fast))
    }
}

impl System {
    /// Consume the JIT's taken counter branch once. Only an explicit PowerPC
    /// hint with a matching EVENT_WRITE_SHD publication may yield the host.
    /// No guest registers leave the scheduler while waiting. A ready peer,
    /// interrupt or device deadline always gets another scheduling decision.
    pub(super) fn take_fence_action(
        &mut self,
        worker: usize,
        index: usize,
        now: u64,
        cursor: &mut usize,
    ) -> Option<FenceAction> {
        let load = std::mem::take(&mut self.kernel.scheduler.threads[index].state.poll_load);
        let scheduler = &self.kernel.scheduler;
        if load[0] == 0 {
            return None;
        }
        let thread = &scheduler.threads[index];
        let state = &thread.state;
        if state.reservation.size != 0
            || self.memory.peek_u32(state.pc) != Some(frey_cpu::state::YIELD_HINT)
        {
            return None;
        }
        crate::system::poll::passive_irql(state, &self.memory)?;
        let watch = self.memory.fence_watch(load)?;
        if !watch.unchanged(&self.memory) {
            return None;
        }
        let retry_at = now.saturating_add(ticks(IDLE_WAIT));
        let Some(plan) = self.fence_plan(worker, index, now, retry_at) else {
            let mut next = *cursor;
            let (peer, sliced) =
                scheduler.pick_except(now, worker, WORKERS, &mut next, Some(index))?;
            // An unexpired backoff is eligible for a speculative probe only.
            // Do not steal its deadline or park the whole worker on this fence.
            if scheduler.threads[peer].backoff_until > now {
                return None;
            }
            *cursor = next;
            return Some(FenceAction::RunPeer {
                index: peer,
                sliced,
            });
        };
        let fence = FenceWait {
            index,
            quanta: thread.quanta,
            pc: state.pc,
            retry_at: plan.local.expect("the fence always has a retry deadline"),
            watch,
        };
        Some(FenceAction::Wait(plan, fence))
    }

    /// A GPU wait can share another processor's timer check. Its own retry,
    /// device deadlines and local holds still bound its private wait.
    /// Only a peer on this processor can take the waiter's turn. Collect
    /// that fact with the deadlines and rank candidates only if one exists.
    fn fence_plan(&self, worker: usize, index: usize, now: u64, retry_at: u64) -> Option<IdlePlan> {
        let mut plan =
            self.kernel
                .scheduler
                .idle_plan_for(worker, WORKERS, now, |owner, peer, _| {
                    owner == worker && peer != index
                });
        if plan.ready != 0 {
            return None;
        }
        plan.local = Some(
            plan.local
                .into_iter()
                .chain(self.next_device_event())
                .fold(retry_at, u64::min),
        );
        Some(plan)
    }

    /// The selected thread has a valid watch. Peers polling on this same
    /// processor can share a sleep until the first change or deadline.
    /// Keep the common single-thread path free of extra allocations.
    pub(super) fn observed_pick(
        &mut self,
        fast: &FastCalls,
        worker: usize,
        index: usize,
        now: u64,
    ) -> Option<Pick> {
        let scheduler = &mut self.kernel.scheduler;
        let mut deadline = scheduler.threads[index].backoff_until;
        let mut peers = Vec::new();
        for (i, thread) in scheduler.threads.iter().enumerate() {
            if i == index
                || !thread.runnable()
                || thread.running()
                || !thread.runs_on(worker, WORKERS)
                || scheduler.eligible_at(thread) > now
                || scheduler.held(i, now)
            {
                continue;
            }
            let wait = thread.tick_wait.as_ref()?;
            if thread.backoff_until <= now || !wait.valid(&self.memory, fast) {
                // Promote the changed peer out of backoff before ranking again.
                // Otherwise a higher-priority poller can keep winning every pick.
                scheduler.threads[i].cancel_tick_wait();
                return Some(Pick::Retry);
            }
            deadline = deadline.min(thread.backoff_until);
            peers.push(wait.inputs.clone());
        }
        let inputs = scheduler.threads[index].tick_wait.as_ref()?.inputs.clone();
        let duration = until(now, deadline).min(self.idle_wait_for(worker, now));
        Some(Pick::Observed(
            duration,
            Observed {
                first: inputs,
                peers,
            },
        ))
    }
}

#[derive(Default)]
pub(super) struct Idle {
    /// A lower bound on guest wait deadlines for this worker run. A targeted
    /// release may leave an early bound. The next full sweep replaces it.
    pub(super) next_wait: Option<u64>,
    /// Voluntary backoffs awaiting the first CPU handoff after their pick.
    /// This registration precedes dropping the kernel lock and parking.
    progress_waiters: u32,
    /// Workers waiting for work or a fence, including the registration gap.
    mask: u32,
    /// Per-worker notifications observed at the last idle pick under the kernel lock.
    wake_at_pick: [u64; WORKERS],
    /// Earliest local deadline covered by each idle pick, zero when unarmed.
    /// The kernel lock protects registration even before the condvar wait.
    armed: [u64; WORKERS],
    /// End of each idle wait, including rounding and any previous timer duty.
    /// A displaced timer still wakes at the time its worker was asked to check.
    check_at: [u64; WORKERS],
    /// Present only from a fence pick until this worker's next pick.
    fences: [Option<FenceWait>; WORKERS],
    /// Worker covering the next device or guest deadline, and when it will check.
    timer: Option<(usize, u64)>,
}

impl Idle {
    pub(super) fn for_run(system: &System) -> Self {
        Self {
            next_wait: system.kernel.scheduler.earliest_deadline(),
            ..Self::default()
        }
    }

    /// The deadline becomes eligible when the worker returns the registers.
    pub(super) fn returned(&mut self, thread: &GuestThread) {
        if let Some(time) = thread.wait_deadline() {
            self.next_wait = Some(time.min(self.next_wait.unwrap_or(u64::MAX)));
        }
    }

    pub(super) fn record_pick(&mut self, worker: usize, pick: &Pick) {
        self.set_backoff(worker, matches!(pick, Pick::Backoff(_)));
        self.fences[worker] = match pick {
            Pick::Fence(_, fence) => Some(*fence),
            _ => None,
        };
    }

    /// The private wake sequence must advance for any uncovered peer.
    /// GPU interrupts, load completions and global stops bypass this check.
    pub(super) fn covers(
        &self,
        worker: usize,
        index: usize,
        thread: &GuestThread,
        eligible: u64,
        now: u64,
        memory: &GuestMemory,
    ) -> bool {
        let armed = self.armed[worker];
        let check = self.check_at[worker];
        // A shared check can precede the local timer. It stays in force even if timer
        // duty moves: only a new pick replaces both deadlines, under the lock.
        if eligible > now
            && ((armed != 0 && armed <= eligible) || (now < check && check <= eligible))
        {
            return true;
        }
        self.fences[worker].as_ref().is_some_and(|fence| {
            fence.index == index
                && fence.quanta == thread.quanta
                && fence.pc == thread.state.pc
                && fence.watch.unchanged(memory)
        })
    }

    fn set_backoff(&mut self, worker: usize, waiting: bool) {
        let bit = 1 << worker;
        if waiting {
            self.progress_waiters |= bit;
        } else {
            self.progress_waiters &= !bit;
        }
    }

    /// The sequence is level-triggered until a fresh pick. Additional
    /// handoffs cannot make an already interrupted worker more runnable.
    pub(super) fn take_progress_waiters(&mut self) -> bool {
        std::mem::take(&mut self.progress_waiters) != 0
    }

    /// A fence leaves its guest runnable. Exclude only the covered guest
    /// while collecting deadlines so a peer can still wake the same worker.
    pub(super) fn plan(&self, system: &System, worker: usize, now: u64) -> IdlePlan {
        system
            .kernel
            .scheduler
            .idle_plan_for(worker, WORKERS, now, |owner, index, thread| {
                owner != worker
                    && self.mask & (1 << owner) != 0
                    && !self.covers(
                        owner,
                        index,
                        thread,
                        system.kernel.scheduler.eligible_at(thread),
                        now,
                        &system.memory,
                    )
            })
    }

    /// An independent local deadline or a displaced shared timer can
    /// cover the next check. Expired and interrupted waits cannot.
    fn covering_timer(&self, now: u64, next: u64, wake: &Wake) -> Option<(usize, u64)> {
        self.check_at
            .iter()
            .copied()
            .enumerate()
            .find(|&(peer, due)| {
                now < due && due <= next && self.wake_at_pick[peer] == wake.sequence(peer)
            })
    }

    pub(super) fn enter(
        &mut self,
        worker: usize,
        now: u64,
        shared: Option<u64>,
        local: Option<u64>,
        wake: &Wake,
    ) -> Duration {
        self.mask |= 1 << worker;
        // The previous wait on this worker has ended.
        self.check_at[worker] = 0;
        self.armed[worker] = local.unwrap_or(0);
        self.wake_at_pick[worker] = wake.sequence(worker);
        let next = next_check(now, shared);
        let mut deadline = local.unwrap_or(u64::MAX);
        if self
            .timer
            .is_none_or(|(owner, due)| owner == worker || next < due || due <= now)
        {
            // A local wait or a previous timer can already cover the new
            // deadline. The owner must pass the duty on even if it wakes
            // early and immediately finds work (see leave).
            if let Some(timer) = self.covering_timer(now, next, wake) {
                self.timer = Some(timer);
            } else {
                self.timer = Some((worker, next));
                deadline = deadline.min(next);
            }
        }
        // Stop and GPU interrupts also signal these workers. Bound the fallback
        // in case the worker checking timers is descheduled by the host.
        let wait = until(now, deadline).min(RUN_TIME_LIMIT);
        self.check_at[worker] = now.saturating_add(ticks(wait));
        wait
    }

    /// A targeted notification since the idle pick already forces a new pick,
    /// even if the worker has yet to register for sleep. It cannot park again
    /// without first refreshing its sequence under the same kernel lock.
    pub(super) fn notify(&self, workers: u32, wake: &Wake) {
        let mut pending = workers & self.mask;
        while pending != 0 {
            let worker = pending.trailing_zeros() as usize;
            if self.wake_at_pick[worker] == wake.sequence(worker) {
                wake.notify_worker(worker);
            }
            pending &= pending - 1;
        }
    }

    pub(super) fn handoff(&mut self, worker: usize, now: u64, system: &System, wake: &Wake) {
        // The owner just serviced the old timer and found work. Reuse an
        // already armed check before waking the provisional successor.
        // next_wait can be stale only in the conservative direction.
        let shared = self
            .next_wait
            .into_iter()
            .chain(system.next_device_event())
            .min();
        if let Some(timer) = self.covering_timer(now, next_check(now, shared), wake) {
            self.timer = Some(timer);
            return;
        }
        // A targeted wake already forces a fresh pick, even on a fence.
        // Keep ownership provisional until that pick arms a timer or
        // passes it on. Another idle pick can still arm an earlier check.
        if let Some(peer) = (0..WORKERS).find(|&peer| {
            self.mask & (1 << peer) != 0 && self.wake_at_pick[peer] != wake.sequence(peer)
        }) {
            self.timer = Some((peer, u64::MAX));
            return;
        }
        if self.fences[worker].is_some() {
            wake.notify_timer(worker);
        } else {
            self.notify(1 << worker, wake);
        }
    }

    /// A worker about to run guest code may spend a long time outside the
    /// kernel lock. Pass timer duty to an idle peer before releasing the lock.
    pub(super) fn leave(&mut self, worker: usize) -> Option<usize> {
        self.mask &= !(1 << worker);
        self.armed[worker] = 0;
        self.check_at[worker] = 0;
        if self.timer.is_some_and(|(owner, _)| owner == worker) {
            // The successor can find work too, before it ever parks again.
            // Give it ownership now so it will pass the duty on in that case.
            // Prefer a worker with no guest ready over one watching a fence.
            let next = (self.mask != 0).then(|| {
                (0..WORKERS)
                    .find(|&peer| self.mask & (1 << peer) != 0 && self.fences[peer].is_none())
                    .unwrap_or_else(|| self.mask.trailing_zeros() as usize)
            });
            self.timer = next.map(|worker| (worker, u64::MAX));
            return next;
        }
        None
    }
}

fn next_check(now: u64, shared: Option<u64>) -> u64 {
    shared
        .unwrap_or(u64::MAX)
        .min(now.saturating_add(ticks(IDLE_WAIT)))
}

fn ticks(duration: Duration) -> u64 {
    duration.as_micros() as u64 * TICKS_PER_MICROSECOND
}

/// Round up so a sub-microsecond remainder never spins on the kernel lock.
pub(super) fn until(now: u64, deadline: u64) -> Duration {
    Duration::from_micros(
        deadline
            .saturating_sub(now)
            .div_ceil(TICKS_PER_MICROSECOND)
            .max(1),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_earlier_shared_check_covers_issue_only_until_the_next_pick() {
        let (mut system, _) = crate::system::audit_deep::import_test_system();
        let worker = system.kernel.scheduler.threads[0].processor() as usize;
        let bit = 1 << worker;
        let clock = &system.kernel.clock;
        let now = clock.next_tick(clock.system_time());
        let due = clock.next_tick(now);
        let check = now + ticks(Duration::from_micros(300));
        let wake = Wake::default();
        let mut idle = Idle::default();
        idle.enter(worker, now, Some(check), Some(due + 100), &wake);
        let sibling = (worker ^ 1) as u32;
        system.kernel.scheduler.issue.begin(sibling, clock, now);
        system.kernel.scheduler.issue.finish(
            sibling,
            clock,
            crate::kernel::scheduler::issue::CORE_SLOTS,
        );
        assert_eq!(system.ready_workers(now, &idle).wake, 0);

        // Another worker takes timer duty. The original check still runs.
        idle.enter(worker ^ 1, now, Some(check - 100), None, &wake);
        assert_eq!(system.ready_workers(now, &idle).wake, 0);
        // At the next pick a later local timer no longer covers this core.
        idle.enter(worker, check, None, Some(due + 100), &wake);
        assert_eq!(system.ready_workers(check, &idle).wake, bit);
        idle.enter(worker, check, None, Some(due), &wake);
        assert_eq!(system.ready_workers(check, &idle).wake, 0);
        assert_eq!(system.ready_workers(due, &idle).wake, bit);
    }

    #[test]
    fn fence_requires_a_hint_a_live_gpu_word_and_no_ready_peer() {
        use crate::system::{audit_deep::import_test_system, create_thread};
        use frey_cpu::memory::Memory;
        use frey_gpu::bus::GpuBus;

        let (mut system, state) = import_test_system();
        let worker = system.kernel.scheduler.threads[0].processor() as usize;
        system.memory.map(state.pc, 4096).unwrap();
        let mut gpu = system.memory.gpu_view();
        let load = [0xe000_2000, 7];
        gpu.write_fence(0x3000, 7);
        let pick = |system: &mut System| {
            system.kernel.scheduler.threads[0].state.poll_load = load;
            system.take_fence_action(worker, 0, 100, &mut 0)
        };
        system.memory.write_u32(state.pc, 0x6000_0000).unwrap();
        assert!(pick(&mut system).is_none());
        system
            .memory
            .write_u32(state.pc, frey_cpu::state::YIELD_HINT)
            .unwrap();
        let Some(FenceAction::Wait(_, fence)) = pick(&mut system) else {
            panic!("published counter at a guest hint");
        };
        assert!(system.take_fence_action(worker, 0, 100, &mut 0).is_none());
        gpu.write_fence(0x3000, 8);
        assert!(!fence.watch.unchanged(&system.memory));
        assert!(pick(&mut system).is_none());
        gpu.write_fence(0x3000, 7);
        create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            4096,
            4096,
            &[],
            false,
        )
        .unwrap();
        system.kernel.scheduler.threads[0].priority =
            system.kernel.scheduler.threads[1].priority + 1;
        assert!(matches!(
            pick(&mut system),
            Some(FenceAction::RunPeer {
                index: 1,
                sliced: true
            })
        ));
        // After the handoff the previous candidate is consumed.
        assert!(system.take_fence_action(worker, 0, 100, &mut 0).is_none());
        // An input deadline is a hard gate. Sleep only up to the peer's
        // deadline. A voluntary backoff alone must still permit a probe.
        system.kernel.scheduler.threads[1].poll_until = 100 + TICKS_PER_MICROSECOND;
        assert!(
            matches!(pick(&mut system), Some(FenceAction::Wait(plan, _)) if plan.local == Some(100 + TICKS_PER_MICROSECOND))
        );
        system.kernel.scheduler.threads[1].poll_until = 0;
        system.kernel.scheduler.threads[1].backoff_until = 100 + TICKS_PER_MICROSECOND;
        assert!(pick(&mut system).is_none());
    }

    #[test]
    fn shared_timeout_keeps_a_fence_only_until_the_original_retry() {
        use crate::kernel::scheduler::Wait;
        use crate::system::{audit_deep::import_test_system, create_thread};
        use frey_cpu::memory::Memory;
        use frey_gpu::bus::GpuBus;

        let (mut system, state) = import_test_system();
        let worker = system.kernel.scheduler.threads[0].processor() as usize;
        system.memory.map(state.pc, 4096).unwrap();
        system
            .memory
            .write_u32(state.pc, frey_cpu::state::YIELD_HINT)
            .unwrap();
        let mut gpu = system.memory.gpu_view();
        let load = [0xe000_2000, 7];
        gpu.write_fence(0x3000, load[1]);
        create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            4096,
            4096,
            &[],
            false,
        )
        .unwrap();
        let now = system.kernel.clock.system_time();
        let short = TICKS_PER_MICROSECOND;
        system.kernel.scheduler.park(1, Wait::delay(now + short));
        system.kernel.scheduler.threads[0].state.poll_load = load;
        let Some(FenceAction::Wait(plan, fence)) = system.take_fence_action(worker, 0, now, &mut 0)
        else {
            panic!("expected the published fence");
        };
        let mut idle = Idle::default();
        let wake = Wake::default();
        let wait = idle.enter(worker, now, plan.global, plan.local, &wake);
        assert_eq!(wait, Duration::from_micros(1));
        // A second worker covering the same global timeout lets the
        // fence owner wait until its original retry. If that worker
        // finds work first, its handoff still wakes the fence owner.
        let peer = (worker + 1) % WORKERS;
        let mut shared = Idle::for_run(&system);
        assert_eq!(shared.enter(peer, now, plan.global, None, &wake), wait);
        let delay = shared.enter(worker, now, plan.global, plan.local, &wake);
        assert_eq!(delay, IDLE_WAIT);
        shared.record_pick(worker, &Pick::Fence(delay, fence));
        let seen = wake.seen(worker);
        let ready = shared.plan(&system, peer, now).ready;
        assert_eq!(ready, 0);
        shared.notify(ready, &wake);
        assert_eq!(wake.seen(worker), seen);
        let next = shared.leave(peer).unwrap();
        shared.handoff(next, now, &system, &wake);
        assert_ne!(wake.seen(worker), seen);
        assert!(wake.fence_uninterrupted(worker, seen));
        // A timed poll cannot use this turn yet. As soon as it expires
        // the peer may run, even during a voluntary backoff.
        system.kernel.scheduler.threads[1].status = crate::kernel::scheduler::ThreadStatus::Ready;
        system.kernel.scheduler.threads[1].poll_until = now + short;
        system.kernel.scheduler.threads[1].backoff_until = fence.retry_at;
        let plan = fence.remaining(&system, worker, 0, now).unwrap();
        assert_eq!(plan.local, Some(now + short));
        assert!(fence.remaining(&system, worker, 0, now + short).is_none());
        system.kernel.scheduler.threads[1].status =
            crate::kernel::scheduler::ThreadStatus::Exited(0);
        let plan = fence.remaining(&system, worker, 0, now + short).unwrap();
        assert_eq!(
            idle.enter(worker, now + short, plan.global, plan.local, &wake),
            IDLE_WAIT - wait
        );
        assert!(fence
            .remaining(&system, worker, 0, fence.retry_at)
            .is_none());
        system.kernel.scheduler.threads[0].quanta += 1;
        assert!(fence.remaining(&system, worker, 0, now + short).is_none());
        system.kernel.scheduler.threads[0].quanta -= 1;
        gpu.write_fence(0x3000, load[1]); // Same value, new publication.
        assert!(fence.remaining(&system, worker, 0, now + short).is_none());
    }

    #[test]
    fn unrelated_sweeps_do_not_interrupt_a_registered_fence() {
        use crate::system::{audit_deep::import_test_system, create_thread};
        use frey_cpu::memory::Memory;
        use frey_gpu::bus::GpuBus;

        let (mut system, state) = import_test_system();
        let peer = create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            4096,
            4096,
            &[],
            false,
        )
        .unwrap();
        system.kernel.scheduler.threads[peer].suspend_count = 1;
        let worker = system.kernel.scheduler.threads[0].processor() as usize;
        let bit = 1 << worker;
        system.memory.map(state.pc, 4096).unwrap();
        system
            .memory
            .write_u32(state.pc, frey_cpu::state::YIELD_HINT)
            .unwrap();
        let mut gpu = system.memory.gpu_view();
        gpu.write_fence(0x3000, 7);
        let mut idle = Idle::default();
        let wake = Wake::default();
        let survey = |system: &System, idle: &Idle| {
            let ready = system.ready_workers(100, idle);
            let plan = idle.plan(system, (worker + 1) % WORKERS, 100);
            assert_eq!(plan.ready, ready.wake & idle.mask);
            wake.notify_workers(ready, usize::MAX, |_, _| false);
            ready.wake
        };
        let arm = |system: &mut System, idle: &mut Idle| {
            system.kernel.scheduler.threads[0].state.poll_load = [0xe000_2000, 7];
            let Some(FenceAction::Wait(plan, fence)) =
                system.take_fence_action(worker, 0, 100, &mut 0)
            else {
                panic!("expected an idle worker");
            };
            let wait = idle.enter(worker, 100, plan.global, plan.local, &wake);
            idle.record_pick(worker, &Pick::Fence(wait, fence));
        };

        // Include the gap between the kernel pick and condvar registration.
        assert_eq!(survey(&system, &idle), bit);
        let seen = wake.sequence(worker);
        arm(&mut system, &mut idle);
        for _ in 0..128 {
            assert_eq!(survey(&system, &idle), 0);
        }
        assert_eq!(wake.sequence(worker), seen);

        system.kernel.scheduler.threads[peer].suspend_count = 0;
        let before = wake.sequence(worker);
        let ready = idle.plan(&system, (worker + 1) % WORKERS, 100).ready;
        assert_eq!(ready, bit);
        idle.notify(ready, &wake);
        assert_ne!(wake.sequence(worker), before);
        assert_eq!(survey(&system, &idle), bit);
        assert_ne!(wake.sequence(worker), seen);
        // A ready peer preceding the fence owner must keep its wake bit.
        // Restore the original slots before continuing the invalidation checks.
        system.kernel.scheduler.threads.swap(0, peer);
        idle.fences[worker].as_mut().unwrap().index = peer;
        assert_eq!(survey(&system, &idle), bit);
        system.kernel.scheduler.threads[0].poll_until = 101;
        assert_eq!(idle.plan(&system, (worker + 1) % WORKERS, 100).ready, 0);
        assert_eq!(idle.plan(&system, (worker + 1) % WORKERS, 101).ready, bit);
        system.kernel.scheduler.threads[0].poll_until = 0;
        system.kernel.scheduler.threads.swap(0, peer);
        idle.fences[worker].as_mut().unwrap().index = 0;
        system.kernel.scheduler.threads[peer].suspend_count = 1;
        system.kernel.scheduler.threads[0].quanta += 1;
        assert_eq!(survey(&system, &idle), bit);
        arm(&mut system, &mut idle);
        system.kernel.scheduler.threads[0].state.pc += 4;
        assert_eq!(survey(&system, &idle), bit);
        system.kernel.scheduler.threads[0].state.pc -= 4;
        idle.record_pick(worker, &Pick::Retry);
        assert_eq!(survey(&system, &idle), bit);

        // A CPU write through an alias and a same-value GPU republication
        // both invalidate the original wait.
        arm(&mut system, &mut idle);
        system.memory.write_u32(0xc000_3000, 8).unwrap();
        assert_eq!(survey(&system, &idle), bit);
        gpu.write_fence(0x3000, 7);
        arm(&mut system, &mut idle);
        gpu.write_fence(0x3000, 7);
        assert_eq!(survey(&system, &idle), bit);
    }

    #[test]
    fn one_progress_notification_covers_each_batch_of_registered_backoffs() {
        let mut idle = Idle::default();
        assert!(!idle.take_progress_waiters());
        idle.set_backoff(0, true);
        idle.set_backoff(1, true);
        idle.set_backoff(0, false);
        assert!(idle.take_progress_waiters());
        assert!(!idle.take_progress_waiters());
        idle.set_backoff(0, true);
        idle.set_backoff(0, false);
        assert!(!idle.take_progress_waiters());
        idle.set_backoff(1, true);
        assert!(idle.take_progress_waiters());
    }

    #[test]
    fn scheduled_input_does_not_interrupt_idle_until_the_deadline_changes() {
        use crate::system::{audit_deep::import_test_system, create_thread};
        let (mut system, _) = import_test_system();
        let wake = Wake::default();
        let mut idle = Idle::default();
        let peer = create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            0x1000,
            0x2000,
            &[],
            false,
        )
        .unwrap();
        system.kernel.scheduler.threads[peer].suspend_count = 1;
        system.kernel.scheduler.threads[0].poll_until = 600;
        let worker = system.kernel.scheduler.threads[0].processor() as usize;
        let bit = 1 << worker;
        assert_eq!(system.ready_workers(100, &idle).wake, bit);
        let plan = system.kernel.scheduler.idle_plan(worker, WORKERS, 100);
        assert_eq!(
            idle.enter(worker, 100, plan.global, plan.local, &wake),
            Duration::from_micros(50)
        );
        assert_eq!(system.ready_workers(101, &idle).wake, 0);
        assert_eq!(system.ready_workers(600, &idle).wake, bit);
        system.kernel.scheduler.threads[0].poll_until = 599;
        assert_eq!(system.ready_workers(101, &idle).wake, bit);
        system.kernel.scheduler.threads[0].poll_until = 610;
        assert_eq!(system.ready_workers(101, &idle).wake, 0);
        system.kernel.scheduler.threads[peer].suspend_count = 0;
        assert_eq!(system.ready_workers(101, &idle).wake, bit);
        system.kernel.scheduler.threads[peer].suspend_count = 1;
        idle.leave(worker);
        assert_eq!(system.ready_workers(101, &idle).wake, bit);
    }

    #[test]
    fn a_successor_that_finds_work_also_hands_off() {
        let wake = Wake::default();
        let mut idle = Idle::default();
        for worker in 0..3 {
            idle.enter(worker, 100, None, None, &wake);
        }
        assert_eq!(idle.leave(0), Some(1));
        assert_eq!(idle.leave(1), Some(2));
        assert_eq!(idle.enter(2, 101, None, None, &wake), IDLE_WAIT);
    }

    #[test]
    fn handoff_uses_a_pending_pick_before_waking_another_worker() {
        let (system, _) = crate::system::audit_deep::import_test_system();
        let now = system.kernel.clock.system_time();
        let wake = Wake::default();
        let mut idle = Idle::default();
        for worker in 0..3 {
            idle.enter(worker, now, None, None, &wake);
        }
        wake.notify_worker(2);
        let pending = wake.seen(2);
        let asleep = wake.seen(1);
        let next = idle.leave(0).unwrap();
        assert_eq!(next, 1);
        idle.handoff(next, now, &system, &wake);
        assert_eq!(wake.seen(1), asleep);
        assert_eq!(wake.seen(2), pending);

        // Worker 2 has work. Its old wake no longer covers the timer.
        let next = idle.leave(2).unwrap();
        assert_eq!(next, 1);
        idle.handoff(next, now, &system, &wake);
        assert_ne!(wake.seen(1), asleep);
    }

    #[test]
    fn an_interrupted_fence_can_take_over_an_earlier_shared_deadline() {
        use frey_gpu::bus::GpuBus;
        let (mut system, _) = crate::system::audit_deep::import_test_system();
        let now = system.kernel.clock.system_time();
        let wake = Wake::default();
        let mut idle = Idle::default();
        let delay = Duration::from_micros(20);
        let due = Some(now + ticks(delay));
        idle.next_wait = due;
        idle.enter(0, now, due, None, &wake);
        idle.enter(1, now, due, None, &wake);
        system.memory.gpu_view().write_fence(0x3000, 7);
        let fence = FenceWait {
            index: 0,
            quanta: 0,
            pc: 0,
            retry_at: now + ticks(IDLE_WAIT),
            watch: system.memory.fence_watch([0xe000_2000, 7]).unwrap(),
        };
        let wait = idle.enter(2, now, due, Some(fence.retry_at), &wake);
        idle.record_pick(2, &Pick::Fence(wait, fence));
        let asleep = wake.seen(1);
        let before = wake.seen(2);
        wake.notify_worker(2);
        let pending = wake.seen(2);
        let next = idle.leave(0).unwrap();
        idle.handoff(next, now, &system, &wake);
        assert_eq!(wake.seen(1), asleep);
        assert_eq!(wake.seen(2), pending);
        assert!(!wake.fence_uninterrupted(2, before));
        assert_eq!(idle.enter(2, now, due, Some(fence.retry_at), &wake), delay);
    }

    #[test]
    fn handoff_between_pick_and_park_is_not_lost() {
        use super::super::SleepKind;
        use crate::memory::GuestMemory;
        let wake = Wake::default();
        let mut idle = Idle::default();
        idle.enter(0, 100, None, None, &wake);
        let seen = wake.seen(1);
        idle.enter(1, 100, None, None, &wake);
        let next = idle.leave(0).unwrap();
        idle.notify(1 << next, &wake);
        let memory = GuestMemory::new();
        let start = std::time::Instant::now();
        wake.wait_after(
            1,
            seen,
            super::super::WaitTime::starting_now(Duration::from_secs(3)),
            SleepKind::Idle,
            &memory,
        );
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn one_targeted_wake_covers_ready_and_handoff_until_the_next_idle_pick() {
        let wake = Wake::default();
        let mut idle = Idle::default();
        for worker in 0..3 {
            idle.enter(worker, 100, None, None, &wake);
        }

        // A signal from the guest already requested a new pick on worker 1.
        wake.notify_worker(1);
        let pending = wake.seen(1);
        let sleeping = wake.seen(2);
        idle.notify((1 << 1) | (1 << 2), &wake);
        assert_eq!(wake.seen(1), pending);
        assert_ne!(wake.seen(2), sleeping);

        let next = idle.leave(0).unwrap();
        assert_eq!(next, 1);
        idle.notify(1 << next, &wake);
        assert_eq!(wake.seen(1), pending);

        // A new idle pick takes timer duty and must receive a fresh signal.
        assert_eq!(idle.enter(1, 101, None, None, &wake), IDLE_WAIT);
        wake.notify_backoff(None);
        let asleep_again = wake.seen(1);
        idle.notify(1 << 1, &wake);
        assert_ne!(wake.seen(1), asleep_again);
    }

    #[test]
    fn an_idle_pick_can_cover_the_timer_while_the_successor_wakes() {
        let wake = Wake::default();
        let mut idle = Idle::default();
        idle.enter(0, 100, None, None, &wake);
        idle.enter(1, 100, None, None, &wake);
        assert_eq!(idle.leave(0), Some(1));

        let wait = Duration::from_micros(40);
        let due = Some(100 + ticks(wait));
        assert_eq!(idle.enter(2, 100, due, None, &wake), wait);
        assert_eq!(idle.enter(1, 100, due, None, &wake), RUN_TIME_LIMIT);
    }

    #[test]
    fn a_local_check_can_cover_a_shared_timer_and_pass_it_on_before_running() {
        let wake = Wake::default();
        let mut idle = Idle::default();
        let now = 100;
        let local = Duration::from_micros(20);
        let shared = Duration::from_micros(40);
        let due = Some(now + ticks(shared));
        idle.enter(0, now, None, None, &wake);
        assert_eq!(
            idle.enter(1, now, None, Some(now + ticks(local)), &wake),
            local
        );
        assert_eq!(idle.enter(2, now, due, None, &wake), RUN_TIME_LIMIT);
        // The local check owns the timer even before parking. If a
        // notification gives it work, the shared deadline still matters.
        wake.notify_worker(1);
        assert_eq!(idle.leave(1), Some(0));
        idle.notify(1, &wake);
        assert_eq!(idle.enter(0, now, due, None, &wake), shared);
    }

    #[test]
    fn handoff_reuses_a_displaced_timer_only_if_it_covers_the_next_event() {
        use crate::system::audit_deep::import_test_system;
        let (mut system, _) = import_test_system();
        let start = system.kernel.clock.system_time();
        let now = start + ticks(Duration::from_micros(10));
        let due = start + ticks(Duration::from_micros(20));
        let earlier = due - TICKS_PER_MICROSECOND;
        let setup = |wake: &Wake| {
            let mut idle = Idle::default();
            idle.enter(0, start, Some(due), None, wake);
            idle.enter(1, start, Some(now), None, wake);
            idle.enter(2, start, Some(now), None, wake);
            assert_eq!(idle.leave(1), Some(0));
            idle
        };
        let wake = Wake::default();
        let mut idle = setup(&wake);
        let seen = wake.seen(0);
        idle.next_wait = Some(due);
        idle.handoff(0, now, &system, &wake);
        assert_eq!(idle.timer, Some((0, due)));
        assert_eq!(wake.seen(0), seen);
        assert_eq!(idle.leave(0), Some(2));

        let mut idle = setup(&wake);
        idle.next_wait = Some(earlier);
        idle.handoff(0, now, &system, &wake);
        assert_ne!(wake.seen(0), seen);

        let mut idle = setup(&wake);
        let seen = wake.seen(0);
        system.kernel.timers.arm(1, earlier, 0);
        idle.handoff(0, now, &system, &wake);
        assert_ne!(wake.seen(0), seen);
    }

    #[test]
    fn a_displaced_timer_still_checks_devices_but_an_earlier_event_takes_over() {
        let wake = Wake::default();
        let mut idle = Idle::default();
        let now = 100;
        let early = Duration::from_micros(20);
        let due = Some(now + ticks(early));
        assert_eq!(idle.enter(0, now, None, None, &wake), IDLE_WAIT);
        assert_eq!(idle.enter(1, now, due, None, &wake), early);
        // The original device check is still due before another tick elapses.
        let later = now + ticks(early);
        assert_eq!(idle.enter(1, later, None, None, &wake), RUN_TIME_LIMIT);
        assert_eq!(idle.timer, Some((0, now + ticks(IDLE_WAIT))));
        let sooner = Some(later + ticks(early));
        assert_eq!(idle.enter(2, later, sooner, None, &wake), early);
        assert_eq!(idle.leave(0), None);
    }

    #[test]
    fn only_a_future_uninterrupted_check_can_cover_the_timer() {
        let wake = Wake::default();
        let mut idle = Idle::default();
        let now = 100;
        idle.enter(0, now, None, None, &wake);
        idle.enter(1, now, None, Some(now + 1), &wake);
        // A one-tick wait rounds up to a microsecond. It cannot cover
        // an earlier deadline measured from a different starting tick.
        let next = now + 2;
        assert_eq!(
            idle.enter(0, now, Some(next), None, &wake),
            Duration::from_micros(1)
        );
        wake.notify_worker(1);
        assert_eq!(idle.enter(0, next, None, None, &wake), IDLE_WAIT);
        let expired = next + ticks(IDLE_WAIT);
        assert_eq!(idle.enter(2, expired, None, None, &wake), IDLE_WAIT);
    }

    #[test]
    fn only_one_idle_worker_polls_devices_and_new_deadlines_can_take_over() {
        let wake = Wake::default();
        let mut idle = Idle::default();
        let now = 123;
        assert_eq!(idle.enter(2, now, None, None, &wake), IDLE_WAIT);
        assert_eq!(idle.enter(3, now, None, None, &wake), RUN_TIME_LIMIT);
        let timer = now + ticks(Duration::from_micros(40));
        let poll = now + ticks(Duration::from_micros(15));
        assert_eq!(
            idle.enter(4, now, Some(timer), None, &wake),
            Duration::from_micros(40)
        );
        assert_eq!(
            idle.enter(5, now, Some(timer), Some(poll), &wake),
            Duration::from_micros(15)
        );
        assert_eq!(idle.leave(5), None);
        assert_eq!(idle.leave(2), None);
        assert_eq!(idle.leave(4), Some(3));
        assert_eq!(
            idle.enter(3, now, Some(timer), None, &wake),
            Duration::from_micros(40)
        );
        assert_eq!(idle.leave(3), None);
        assert_eq!(idle.mask, 0);
    }
}
