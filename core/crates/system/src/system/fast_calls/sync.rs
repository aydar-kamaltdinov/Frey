// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Immediate dispatcher calls, following `hle::xboxkrnl::sync`. Workers serialize object
//! changes with the scheduler's waiter set. Resolve handles again under that lock after
//! any unlocked checks. Only the kernel may block, wake waiters or deliver APCs.

use super::{current_thread, FastCall, FastCalls};
use crate::kernel::objects::{self, Dispatcher, ObjectType, Signal};
use crate::memory::GuestMemory;
use frey_cpu::memory::{Memory, MemoryFault};
use frey_cpu::state::ThreadState;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// What became of a fast-call candidate mutant wait or release (report: `mutant_report`)
#[derive(Clone, Copy)]
pub(super) enum MutantOutcome {
    Answered,
    Alertable,
    NewHandle,
    HandleClosed,
    OtherObject,
    HeldByOther,
    ReleaseNeedsKernel,
}

use MutantOutcome::*;
const MUTANT_OUTCOMES: [(MutantOutcome, &str); 7] = [
    (Answered, "answered without the lock"),
    (Alertable, "alertable"),
    (NewHandle, "handle opened during the run"),
    (HandleClosed, "a handle closed during the run"),
    (OtherObject, "not a mutant"),
    (HeldByOther, "held by another thread"),
    (ReleaseNeedsKernel, "release with waiters or not the owner"),
];

/// Counts by `MutantOutcome`, [waits, releases], in shards of their own cache line: the
/// fast mutant calls run ~77k/s on all workers, and one shared counter line bounced between
/// their cores on every call. A thread counts in its own shard (`MUTANT_SHARD`); the report
/// adds them up
#[repr(align(64))]
struct MutantShard([[AtomicU64; MUTANT_OUTCOMES.len()]; 2]);

/// Shards: at least the parallel workers, so each counts on a line of its own
const MUTANT_SHARDS: usize = 8;

static MUTANT_COUNTS: [MutantShard; MUTANT_SHARDS] =
    [const { MutantShard([const { [const { AtomicU64::new(0) }; MUTANT_OUTCOMES.len()] }; 2]) };
        MUTANT_SHARDS];

/// Hands out shards to threads in turn
static NEXT_MUTANT_SHARD: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// This thread's shard of `MUTANT_COUNTS`
    static MUTANT_SHARD: usize =
        NEXT_MUTANT_SHARD.fetch_add(1, Ordering::Relaxed) % MUTANT_SHARDS;
}

fn count_mutant(release: bool, outcome: MutantOutcome) {
    let shard = MUTANT_SHARD.with(|shard| *shard);
    MUTANT_COUNTS[shard].0[release as usize][outcome as usize].fetch_add(1, Ordering::Relaxed);
}

/// Report lines: mutant waits and releases workers made, by what became of them (a call
/// through the kernel takes its lock: `kernel calls under the lock`)
pub(crate) fn mutant_report() -> Vec<String> {
    [
        "mutant waits (NtWaitForSingleObjectEx on parallel workers)",
        "mutant releases (NtReleaseMutant on parallel workers)",
    ]
    .iter()
    .enumerate()
    .filter_map(|(release, what)| {
        let counts = MUTANT_OUTCOMES.map(|(outcome, name)| {
            let count: u64 = MUTANT_COUNTS
                .iter()
                .map(|shard| shard.0[release][outcome as usize].load(Ordering::Relaxed))
                .sum();
            (name, count)
        });
        let total: u64 = counts.iter().map(|(_, count)| count).sum();
        (total > 0).then(|| {
            let parts = counts.map(|(name, count)| format!("{name} {count}"));
            format!("{what}: {total}: {}", parts.join(", "))
        })
    })
    .collect()
}

/// Nt calls write the old value after dropping the dispatcher lock.
pub(super) fn report_previous(
    memory: &mut GuestMemory,
    out: u32,
    previous: i32,
) -> Result<u64, MemoryFault> {
    if out != 0 {
        memory.write_u32(out, previous as u32)?;
    }
    Ok(crate::hle::status::SUCCESS as u64)
}

impl FastCalls {
    pub(super) fn wait(
        &self,
        call: FastCall,
        kthread: Option<u32>,
        state: &ThreadState,
        memory: &mut GuestMemory,
    ) -> Result<Option<(u64, bool)>, MemoryFault> {
        let target = state.gpr[3] as u32;
        let by_handle = matches!(call, FastCall::WaitForSingleObject);
        let timeout = if by_handle {
            if state.gpr[5] != 0 {
                count_mutant(false, MutantOutcome::Alertable);
                return Ok(None);
            }
            if let Err(outcome) = self.live_object(target) {
                count_mutant(false, outcome);
                return Ok(None);
            }
            state.gpr[6] as u32
        } else {
            if target == 0 || state.gpr[6] != 0 {
                return Ok(None);
            }
            state.gpr[7] as u32
        };
        let poll = timeout != 0 && memory.read_u64(timeout)? == 0;
        let thread = current_thread(kthread, state, memory)?;
        let mut held = self.contended.lock().unwrap_or_else(|p| p.into_inner());
        if !by_handle {
            return Ok(try_wait_object(memory, &mut held, target, thread, poll)?
                .ok()
                .map(|(status, _)| (status, false)));
        }
        let result = match self.live_object(target) {
            Ok(object) => try_wait_object(memory, &mut held, object, thread, poll)?,
            Err(outcome) => Err(outcome),
        };
        drop(held);
        if let Ok((status, kind)) = result {
            crate::kernel::sync_stats::fast_wait(status, poll, state.lr as u32, target, kind);
        }
        count_mutant(false, result.err().unwrap_or(MutantOutcome::Answered));
        Ok(result.ok().map(|(status, _)| (status, poll)))
    }

    pub(super) fn release_mutant(
        &self,
        handle: u32,
        kthread: Option<u32>,
        state: &ThreadState,
        memory: &mut GuestMemory,
    ) -> Result<Option<i32>, MemoryFault> {
        if let Err(outcome) = self.live_object(handle) {
            count_mutant(true, outcome);
            return Ok(None);
        }
        let thread = current_thread(kthread, state, memory)?;
        let mut held = self.contended.lock().unwrap_or_else(|p| p.into_inner());
        // The last release clears ownership. A contended release needs the kernel to wake waiters.
        let result = match self.live_object(handle) {
            Err(outcome) => Err(outcome),
            Ok(object) if objects::object_type(memory, object)? != objects::ObjectType::Mutant => {
                Err(MutantOutcome::OtherObject)
            }
            Ok(object) if held.mutant_has_waiters(object) => Err(MutantOutcome::ReleaseNeedsKernel),
            Ok(object) => held
                .release_mutant(memory, object, thread, false)?
                .ok_or(MutantOutcome::ReleaseNeedsKernel),
        };
        drop(held);
        count_mutant(true, result.err().unwrap_or(MutantOutcome::Answered));
        Ok(result.ok())
    }

    pub(super) fn release_semaphore(
        &self,
        handle: u32,
        count: i32,
        memory: &mut GuestMemory,
    ) -> Result<Option<i32>, MemoryFault> {
        if count <= 0 || self.live_object(handle).is_err() {
            return Ok(None);
        }
        let held = self.contended.lock().unwrap_or_else(|p| p.into_inner());
        let Ok(object) = self.live_object(handle) else {
            return Ok(None);
        };
        if objects::object_type(memory, object)? != objects::ObjectType::Semaphore
            || held.waiters.contains(&object)
        {
            return Ok(None);
        }
        let previous = objects::signal_state(memory, object)?;
        let limit = memory.read_u32(object + objects::SEMAPHORE_LIMIT)? as i32;
        let Some(next) = previous.checked_add(count).filter(|&n| n <= limit) else {
            return Ok(None);
        };
        objects::set_signal_state(memory, object, next)?;
        Ok(Some(previous))
    }

    /// A reset between the kernel's set and wake would strand the waiter.
    pub(super) fn event(
        &self,
        call: FastCall,
        target: u32,
        out: u32,
        memory: &mut GuestMemory,
    ) -> Result<Option<u64>, MemoryFault> {
        let by_handle = matches!(call, FastCall::SetEvent | FastCall::ClearEvent);
        if (by_handle && self.live_object(target).is_err()) || (!by_handle && target == 0) {
            return Ok(None);
        }
        let held = self.contended.lock().unwrap_or_else(|p| p.into_inner());
        let object = if by_handle {
            let Ok(object) = self.live_object(target) else {
                return Ok(None);
            };
            object
        } else {
            target
        };
        if !is_event(memory, object)? || held.waiters.contains(&object) {
            return Ok(None);
        }
        if matches!(call, FastCall::ClearEvent) {
            objects::set_signal_state(memory, object, 0)?;
            return Ok(Some(crate::hle::status::SUCCESS as u64));
        }
        let previous = objects::signal_state(memory, object)?;
        let set = !matches!(call, FastCall::KeResetEvent);
        objects::set_signal_state(memory, object, i32::from(set))?;
        drop(held);
        if by_handle {
            return report_previous(memory, out, previous).map(Some);
        }
        Ok(Some(previous as u64))
    }

    pub(in crate::system) fn object_for_poll(&self, handle: u32) -> Option<u32> {
        self.live_object(handle).ok()
    }

    /// The live object of `handle` from the lock-free handle view, or why it needs the kernel.
    #[inline]
    pub(super) fn live_object(&self, handle: u32) -> Result<u32, MutantOutcome> {
        match self.handles.load(handle) {
            crate::kernel::handles::LIVE_UNOPENED => Err(MutantOutcome::NewHandle),
            crate::kernel::handles::LIVE_CLOSED => Err(MutantOutcome::HandleClosed),
            object => Ok(object),
        }
    }
}

fn try_wait_object(
    memory: &mut GuestMemory,
    held: &mut Dispatcher,
    object: u32,
    thread: u32,
    poll_zero: bool,
) -> Result<Result<(u64, ObjectType), MutantOutcome>, MemoryFault> {
    let signal = Signal::read(memory, object)?;
    match signal.kind {
        ObjectType::NotificationTimer | ObjectType::SynchronizationTimer
            if poll_zero && signal.value == 0 =>
        {
            return Ok(Ok((crate::hle::status::TIMEOUT.into(), signal.kind)))
        }
        ObjectType::NotificationEvent => {}
        ObjectType::SynchronizationEvent | ObjectType::Semaphore => {
            // Only the scheduler can hand a free permit to one of several waiters.
            if signal.value > 0 && held.waiters.contains(&object) {
                return Ok(Err(MutantOutcome::OtherObject));
            }
        }
        ObjectType::Mutant => {
            if signal.value > 0 && held.mutant_has_waiters(object) {
                return Ok(Err(MutantOutcome::OtherObject));
            }
        }
        _ => return Ok(Err(MutantOutcome::OtherObject)),
    }
    if signal.available(memory, thread)? {
        return Ok(Ok((
            held.acquire_signal(memory, signal, thread)?.into(),
            signal.kind,
        )));
    }
    if poll_zero {
        return Ok(Ok((crate::hle::status::TIMEOUT as u64, signal.kind)));
    }
    Ok(Err(if signal.kind == ObjectType::Mutant {
        MutantOutcome::HeldByOther
    } else {
        MutantOutcome::OtherObject
    }))
}

fn is_event(memory: &mut GuestMemory, object: u32) -> Result<bool, MemoryFault> {
    Ok(matches!(
        objects::object_type(memory, object)?,
        objects::ObjectType::NotificationEvent | objects::ObjectType::SynchronizationEvent
    ))
}
