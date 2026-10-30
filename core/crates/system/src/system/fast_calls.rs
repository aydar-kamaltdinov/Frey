//! Kernel calls workers make without the kernel's lock (`parallel`): those that touch only the
//! calling thread's own PCR or one guest word with an atomic operation. Fable II makes ~2 of its
//! 5 million calls a minute to these (IRQL changes, spin locks, yields); through the lock six
//! workers queued for them.
//!
//! Semantics as the locked implementations (`hle::xboxkrnl::irql`, `threads`): a spin lock is
//! a guest word holding its owner (the KTHREAD) while taken, taken with compare-exchange by both
//! paths; a taken lock makes the call run again on the thread's next quantum.

use std::sync::atomic::{AtomicU64, Ordering};

use frey_cpu::memory::{Memory, MemoryFault};
use frey_cpu::state::ThreadState;

use super::System;
use crate::address_map::AddressMap;
use crate::kernel::layout::pcr;
use crate::memory::GuestMemory;

/// IRQL of DPC level (NT)
const DISPATCH_LEVEL: u64 = 2;

#[derive(Clone, Copy)]
pub(super) enum FastCall {
    RaiseIrqlToDpcLevel,
    RaiseIrql,
    LowerIrql,
    AcquireSpinLockAtRaisedIrql,
    TryToAcquireSpinLockAtRaisedIrql,
    ReleaseSpinLockFromRaisedIrql,
    AcquireSpinLock,
    ReleaseSpinLock,
    YieldExecution,
}

impl FastCall {
    fn by_name(name: &str) -> Option<Self> {
        Some(match name {
            "KeRaiseIrqlToDpcLevel" => Self::RaiseIrqlToDpcLevel,
            "KfRaiseIrql" => Self::RaiseIrql,
            "KfLowerIrql" => Self::LowerIrql,
            "KeAcquireSpinLockAtRaisedIrql" => Self::AcquireSpinLockAtRaisedIrql,
            "KeTryToAcquireSpinLockAtRaisedIrql" => Self::TryToAcquireSpinLockAtRaisedIrql,
            "KeReleaseSpinLockFromRaisedIrql" => Self::ReleaseSpinLockFromRaisedIrql,
            "KfAcquireSpinLock" => Self::AcquireSpinLock,
            "KfReleaseSpinLock" => Self::ReleaseSpinLock,
            "NtYieldExecution" => Self::YieldExecution,
            _ => return None,
        })
    }
}

/// How a fast call leaves the quantum
pub(super) enum FastExit {
    Continue,
    EndQuantum,
}

/// The fast calls of a run: by call site, with the import's slot; calls counted per slot
pub(super) struct FastCalls {
    sites: AddressMap<(FastCall, usize)>,
    counts: Vec<AtomicU64>,
}

impl FastCalls {
    /// The title's imports that have a fast form (none while imports are traced: the trace
    /// sees every call)
    pub(super) fn new(system: &System) -> Self {
        let mut sites = AddressMap::default();
        if system.trace_import.is_none() {
            for (&site, &slot) in system.import_by_site.iter() {
                let name = system.imports[slot].import.name;
                if let Some(call) = name.and_then(FastCall::by_name) {
                    sites.insert(site, (call, slot));
                }
            }
        }
        let counts = (0..system.imports.len()).map(|_| AtomicU64::new(0)).collect();
        Self { sites, counts }
    }

    /// Whether the call at `call_site` has a fast form
    pub(super) fn has(&self, call_site: u32) -> bool {
        self.sites.get(&call_site).is_some()
    }

    /// Runs the call at `call_site` when it has a fast form
    pub(super) fn run(
        &self,
        call_site: u32,
        state: &mut ThreadState,
        memory: &mut GuestMemory,
    ) -> Option<Result<FastExit, MemoryFault>> {
        let &(call, slot) = self.sites.get(&call_site)?;
        self.counts[slot].fetch_add(1, Ordering::Relaxed);
        Some(run(call, call_site, state, memory))
    }

    /// The calls made, added to the imports' counts
    pub(super) fn book(&self, system: &mut System) {
        for (slot, count) in self.counts.iter().enumerate() {
            system.imports[slot].calls += count.load(Ordering::Relaxed);
        }
    }
}

fn run(
    call: FastCall,
    call_site: u32,
    state: &mut ThreadState,
    memory: &mut GuestMemory,
) -> Result<FastExit, MemoryFault> {
    let argument = |index: usize| state.gpr[3 + index];
    let result = match call {
        FastCall::RaiseIrqlToDpcLevel => swap_irql(state, memory, DISPATCH_LEVEL)?,
        FastCall::RaiseIrql | FastCall::LowerIrql => swap_irql(state, memory, argument(0))?,
        FastCall::AcquireSpinLockAtRaisedIrql | FastCall::AcquireSpinLock => {
            if !take_spin_lock(state, memory, argument(0) as u32)? {
                // Again on the thread's next quantum
                state.pc = call_site;
                return Ok(FastExit::EndQuantum);
            }
            match call {
                FastCall::AcquireSpinLock => swap_irql(state, memory, DISPATCH_LEVEL)?,
                _ => 0,
            }
        }
        FastCall::TryToAcquireSpinLockAtRaisedIrql => {
            take_spin_lock(state, memory, argument(0) as u32)? as u64
        }
        FastCall::ReleaseSpinLockFromRaisedIrql => {
            release_spin_lock(memory, argument(0) as u32)?;
            0
        }
        FastCall::ReleaseSpinLock => {
            let irql = argument(1);
            release_spin_lock(memory, argument(0) as u32)?;
            swap_irql(state, memory, irql)?;
            0
        }
        FastCall::YieldExecution => {
            state.gpr[3] = crate::hle::status::SUCCESS as u64;
            return Ok(FastExit::EndQuantum);
        }
    };
    state.gpr[3] = result;
    Ok(FastExit::Continue)
}

/// Sets the calling thread's IRQL (a byte of its PCR); the previous one
fn swap_irql(state: &ThreadState, memory: &mut GuestMemory, irql: u64) -> Result<u64, MemoryFault> {
    let address = state.gpr[13] as u32 + pcr::CURRENT_IRQL;
    let previous = memory.read_u8(address)?;
    memory.write_u8(address, irql as u8)?;
    Ok(previous as u64)
}

/// Takes spin lock `lock` for the calling thread (or it holds it already); false when another
/// thread holds it
pub fn take_spin_lock(state: &ThreadState, memory: &mut GuestMemory, lock: u32) -> Result<bool, MemoryFault> {
    let thread = memory.read_u32(state.gpr[13] as u32 + pcr::CURRENT_THREAD)?;
    if memory.compare_exchange(lock, 4, 0, thread as u64)? {
        return Ok(true);
    }
    Ok(memory.read_u32(lock)? == thread)
}

/// Releases spin lock `lock`: the guarded stores before are seen first
pub fn release_spin_lock(memory: &mut GuestMemory, lock: u32) -> Result<(), MemoryFault> {
    std::sync::atomic::fence(Ordering::Release);
    memory.write_u32(lock, 0)
}
