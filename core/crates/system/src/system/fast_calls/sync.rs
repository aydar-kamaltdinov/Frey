// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Immediate dispatcher calls, following `hle::xboxkrnl::sync`. Workers serialize object
//! changes with the scheduler's waiter set. Resolve handles again under that lock after
//! any unlocked checks. Only the kernel may block, wake waiters or deliver APCs.

use super::{current_thread, FastCall, FastCalls};
use crate::kernel::objects::{self, header, MUTANT_OWNER};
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
        let held = self.contended.lock().unwrap_or_else(|p| p.into_inner());
        if !by_handle {
            return Ok(try_wait_object(memory, &held, target, thread, poll)?
                .ok()
                .map(|status| (status, false)));
        }
        let result = match self.live_object(target) {
            Ok(object) => try_wait_object(memory, &held, object, thread, poll)?,
            Err(outcome) => Err(outcome),
        };
        drop(held);
        count_mutant(false, result.err().unwrap_or(MutantOutcome::Answered));
        Ok(result.ok().map(|status| (status, poll)))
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
        let held = self.contended.lock().unwrap_or_else(|p| p.into_inner());
        // The last release clears ownership. A contended release needs the kernel to wake waiters.
        let result = match self.live_object(handle) {
            Err(outcome) => Err(outcome),
            Ok(object) if objects::object_type(memory, object)? != objects::ObjectType::Mutant => {
                Err(MutantOutcome::OtherObject)
            }
            Ok(object)
                if held.contains(&object) || memory.read_u32(object + MUTANT_OWNER)? != thread =>
            {
                Err(MutantOutcome::ReleaseNeedsKernel)
            }
            Ok(object) => {
                let previous = objects::signal_state(memory, object)?;
                memory.write_u32(object + header::SIGNAL_STATE, (previous + 1) as u32)?;
                if previous + 1 > 0 {
                    memory.write_u32(object + MUTANT_OWNER, 0)?;
                }
                Ok(previous)
            }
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
            || held.contains(&object)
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
        if !is_event(memory, object)? || held.contains(&object) {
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
    held: &frey_gpu::fast_hash::FastSet<u32>,
    object: u32,
    thread: u32,
    poll_zero: bool,
) -> Result<Result<u64, MutantOutcome>, MemoryFault> {
    let kind = objects::object_type(memory, object)?;
    let signal = objects::signal_state(memory, object)?;
    // Taking the signal of an object other threads wait for decides who gets it: the kernel's
    // work. A poll must not say TIMEOUT either: the object is signaled
    let taken_by_wait = matches!(
        kind,
        objects::ObjectType::SynchronizationEvent | objects::ObjectType::Semaphore
    );
    if taken_by_wait && signal > 0 && held.contains(&object) {
        return Ok(Err(MutantOutcome::OtherObject));
    }
    let satisfied = match kind {
        objects::ObjectType::NotificationEvent => signal > 0,
        objects::ObjectType::SynchronizationEvent => {
            if signal > 0 {
                objects::set_signal_state(memory, object, 0)?;
            }
            signal > 0
        }
        objects::ObjectType::Semaphore => {
            if signal > 0 {
                objects::set_signal_state(memory, object, signal - 1)?;
            }
            signal > 0
        }
        objects::ObjectType::Mutant => {
            let owner = memory.read_u32(object + MUTANT_OWNER)?;
            if signal > 0 || owner == thread {
                memory.write_u32(object + header::SIGNAL_STATE, (signal - 1) as u32)?;
                memory.write_u32(object + MUTANT_OWNER, thread)?;
                true
            } else {
                false
            }
        }
        _ => return Ok(Err(MutantOutcome::OtherObject)),
    };
    if satisfied {
        return Ok(Ok(crate::hle::status::WAIT_0 as u64));
    }
    if poll_zero {
        return Ok(Ok(crate::hle::status::TIMEOUT as u64));
    }
    Ok(Err(if kind == objects::ObjectType::Mutant {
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
