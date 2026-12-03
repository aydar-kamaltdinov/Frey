// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Kernel calls workers make without the kernel's lock (`parallel`): those that touch only the
//! calling thread's own PCR or one guest word with an atomic operation, and those that work
//! on the caller's buffers alone as guest code would (string conversions: Gears of War 3
//! converts every path it opens). Fable II makes ~2 of its
//! 5 million calls a minute to these (IRQL changes, spin locks, yields), Forza Horizon 2
//! 260000 critical sections a second; through the lock six workers queued for them. A call
//! that needs the kernel after all (a held section) goes through the lock as usual.
//!
//! Semantics as the locked implementations (`hle::xboxkrnl::irql`, `threads`): a spin lock is
//! a guest word holding its owner (the KTHREAD) while taken, taken with compare-exchange by both
//! paths; a taken lock makes the call run again on the thread's next quantum.

use frey_gpu::fast_hash::FastMap as HashMap;
use std::sync::atomic::Ordering;

use frey_cpu::memory::{Memory, MemoryFault};
use frey_cpu::state::ThreadState;

use super::System;
use crate::address_map::AddressMap;
use crate::hle::xboxkrnl::strings::{self, Conversion};
use crate::hle::{leave_section_uncontended, try_enter_section};
use crate::kernel::layout::pcr;
use crate::kernel::objects::{self, header, MUTANT_OWNER};
use crate::kernel::tls::{Tls, TlsSlots};
use crate::memory::GuestMemory;

/// Users a console signs in
const USERS: usize = 4;
/// Highest ordinal looked for in a module's exports (they are few and low)
const EXPORT_ORDINALS: u32 = 0x400;
/// NtYieldExecution calls a worker answers itself for one that goes to its scheduler
pub(super) const YIELDS_PER_TURN: u32 = 64;
/// NtYieldExecution: nothing else ran (`STATUS_NO_YIELD_PERFORMED`)
const NO_YIELD_PERFORMED: u64 = 0x4000_0024;

/// Export lookup and yield rounds in a row that make a poll: a title asking a module for its
/// next video frame looks up the export, calls it and yields until there is one (Forza
/// Horizon 2: 77000 rounds a second). Plain spin waits on locks look nothing up
const POLLS_BEFORE_WAIT: u32 = 8;

thread_local! {
    /// Mutant waits and releases without the kernel's lock (`FastCall::WaitForMutant`); off with
    /// FREY_NO_FAST_MUTANTS=1
    static FAST_MUTANTS: bool = std::env::var("FREY_NO_FAST_MUTANTS").is_err();
    /// The PCR of the thread that looked up an export since its last yield on this worker
    static LOOKED_UP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Rounds in a row of an export lookup and a yield on this worker
    static POLLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// NtYieldExecution calls on this worker, modulo `YIELDS_PER_TURN`
    static YIELDS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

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
    EnterCriticalSection,
    TryEnterCriticalSection,
    LeaveCriticalSection,
    GetProcedureAddress,
    UserDeviceContext,
    VoiceIsActiveProcess,
    UserXuid,
    NotifyGetNext,
    PerformanceFrequency,
    QuerySystemTime,
    CurrentProcessType,
    TlsGetValue,
    WaitForMutant,
    ReleaseMutant,
    MultiByteToUnicodeN,
    UnicodeToMultiByteN,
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
            "RtlEnterCriticalSection" => Self::EnterCriticalSection,
            "RtlTryEnterCriticalSection" => Self::TryEnterCriticalSection,
            "RtlLeaveCriticalSection" => Self::LeaveCriticalSection,
            "XexGetProcedureAddress" => Self::GetProcedureAddress,
            "XamUserGetDeviceContext" => Self::UserDeviceContext,
            "XamVoiceIsActiveProcess" => Self::VoiceIsActiveProcess,
            "XamUserGetXUID" => Self::UserXuid,
            "XNotifyGetNext" => Self::NotifyGetNext,
            "KeQueryPerformanceFrequency" => Self::PerformanceFrequency,
            "KeQuerySystemTime" => Self::QuerySystemTime,
            "KeGetCurrentProcessType" => Self::CurrentProcessType,
            "KeTlsGetValue" => Self::TlsGetValue,
            "NtWaitForSingleObjectEx" => Self::WaitForMutant,
            "NtReleaseMutant" => Self::ReleaseMutant,
            "RtlMultiByteToUnicodeN" => Self::MultiByteToUnicodeN,
            "RtlUnicodeToMultiByteN" => Self::UnicodeToMultiByteN,
            _ => return None,
        })
    }
}

/// How a fast call leaves the quantum
pub(super) enum FastExit {
    Continue,
    EndQuantum,
    /// The thread polls a module (`POLLS_BEFORE_WAIT`): its next look waits for the display
    PollWait,
}

/// The fast calls of a run: by call site, with the import's slot. Workers count calls in
/// private vectors, merged once they join; shared atomic counters would make workers trade
/// cache lines on the same hot critical-section import hundreds of thousands of times/sec.
pub(super) struct FastCalls {
    sites: AddressMap<(FastCall, usize)>,
    slots: usize,
    tls: TlsSlots,
    clock: crate::kernel::time::ClockView,
    /// Exports of the modules loaded when the run began, by (handle, ordinal): Forza Horizon 2
    /// asks for one on every look for a video frame, tens of thousands of times a second
    exports: HashMap<(u32, u32), u32>,
    /// The XUIDs signed in when the run began. Titles ask for these and for the devices below
    /// all the time, while they change on events; a run of the workers is short
    xuids: [Option<u64>; USERS],
    /// Whether any listener had a notification when the run began; posted later: next run
    notifications_pending: bool,
    /// The handle table when the run began and the closes counted then: good while no handle
    /// was closed (`crate::kernel::handles::closes`); a newer handle goes through the kernel
    handles: AddressMap<u32>,
    handle_closes: u64,
    /// Change-detection watermarks so `refresh` rebuilds tables only when kernel state changed
    modules_loaded: usize,
    handles_generation: u64,
    tracing_imports: bool,
    /// Objects with waiters and the lock of mutant state (`crate::kernel::scheduler::Contended`)
    contended: crate::kernel::scheduler::Contended,
}

impl FastCalls {
    /// The title's imports that have a fast form (none while imports are traced: the trace
    /// sees every call)
    pub(super) fn new(system: &System) -> Self {
        let mut fast = Self {
            sites: AddressMap::default(),
            slots: 0,
            tls: system.kernel.tls.allocation_view(),
            clock: system.kernel.clock.view(),
            exports: HashMap::default(),
            xuids: [None; USERS],
            notifications_pending: false,
            handles: AddressMap::default(),
            handle_closes: 0,
            modules_loaded: usize::MAX,
            handles_generation: u64::MAX,
            tracing_imports: !system.trace_import.is_some(),
            contended: system.kernel.scheduler.contended.clone(),
        };
        fast.refresh(system);
        fast
    }

    /// Incrementally updates cached tables before a worker run, skipping rebuilds of
    /// `sites`, `exports`, `audio_frame_sites`, and `handles` when their kernel sources
    /// have not changed since the previous run.
    pub(super) fn refresh(&mut self, system: &System) {
        let tracing = system.trace_import.is_some();
        if self.slots != system.imports.len() || self.tracing_imports != tracing {
            self.sites = AddressMap::default();
            if !tracing {
                for (&site, &slot) in system.import_by_site.iter() {
                    let name = system.imports[slot].import.name;
                    if let Some(call) = name.and_then(FastCall::by_name) {
                        self.sites.insert(site, (call, slot));
                    }
                }
            }
            self.slots = system.imports.len();
            self.tracing_imports = tracing;
        }
        let modules_loaded = system.kernel.modules.loaded.len();
        if self.modules_loaded != modules_loaded {
            self.exports = system
                .kernel
                .modules
                .loaded
                .iter()
                .flat_map(|module| {
                    (0..EXPORT_ORDINALS).filter_map(|ordinal| {
                        Some(((module.handle, ordinal), module.exports.address(ordinal)?))
                    })
                })
                .collect();
            self.modules_loaded = modules_loaded;
        }
    }

    /// Whether the call at `call_site` has a fast form
    pub(super) fn has(&self, call_site: u32) -> bool {
        self.sites.get(&call_site).is_some()
    }

    /// Counters owned by one worker. No other worker writes this vector during a run.
    pub(super) fn new_counts(&self) -> Vec<u64> {
        vec![0; self.slots]
    }

    /// Runs the call at `call_site` when it has a fast form that does not need the kernel now
    pub(super) fn run(
        &self,
        call_site: u32,
        state: &mut ThreadState,
        memory: &mut GuestMemory,
        counts: &mut [u64],
    ) -> Option<Result<FastExit, MemoryFault>> {
        let &(call, slot) = self.sites.get(&call_site)?;
        let done = run(call, call_site, state, memory, self).transpose()?;
        counts[slot] += 1;
        Some(done)
    }

    /// Adds one worker's completed run to the imports' counts, after workers have joined.
    pub(super) fn book(&self, counts: &[u64], system: &mut System) {
        debug_assert_eq!(counts.len(), self.slots);
        for (slot, count) in counts.iter().enumerate() {
            system.imports[slot].calls += count;
        }
    }
}

fn run(
    call: FastCall,
    call_site: u32,
    state: &mut ThreadState,
    memory: &mut GuestMemory,
    answers: &FastCalls,
) -> Result<Option<FastExit>, MemoryFault> {
    let argument = |index: usize| state.gpr[3 + index];
    let result = match call {
        // Both answers are properties of the emulated console/title, not the clock or
        // scheduler. Taking the kernel lock cannot make either answer more current.
        FastCall::PerformanceFrequency => crate::kernel::time::TIME_BASE_FREQUENCY,
        FastCall::QuerySystemTime => {
            let out = argument(0) as u32;
            memory.write_u64(out, answers.clock.system_time())?;
            0
        }
        FastCall::CurrentProcessType => crate::hle::PROCESS_TYPE_TITLE,
        FastCall::TlsGetValue => {
            let slot = argument(0) as u32;
            if !answers.tls.is_allocated(slot) {
                0
            } else {
                let tls_data = memory.read_u32(state.gpr[13] as u32 + pcr::TLS_DATA)?;
                memory.read_u32(Tls::slot_address(tls_data, slot))? as u64
            }
        }
        FastCall::RaiseIrqlToDpcLevel => swap_irql(state, memory, DISPATCH_LEVEL)?,
        FastCall::RaiseIrql | FastCall::LowerIrql => swap_irql(state, memory, argument(0))?,
        FastCall::AcquireSpinLockAtRaisedIrql | FastCall::AcquireSpinLock => {
            if !take_spin_lock(state, memory, argument(0) as u32)? {
                // Again on the thread's next quantum
                state.pc = call_site;
                return Ok(Some(FastExit::EndQuantum));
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
            let looked_up = LOOKED_UP.with(|pcr| pcr.replace(0)) == state.gpr[13];
            let polls = POLLS.with(|polls| {
                polls.set(if looked_up {
                    polls.get().saturating_add(1)
                } else {
                    0
                });
                polls.get()
            });
            if polls >= POLLS_BEFORE_WAIT {
                state.gpr[3] = crate::hle::status::SUCCESS as u64;
                return Ok(Some(FastExit::PollWait));
            }
            // A spin on SwitchToThread: a look at the scheduler takes the kernel's lock, and
            // the thread it would run is the spinner again unless others wait on this worker
            let yields = YIELDS.with(|yields| {
                yields.set((yields.get() + 1) % YIELDS_PER_TURN);
                yields.get()
            });
            if yields != 0 {
                state.gpr[3] = NO_YIELD_PERFORMED;
                return Ok(Some(FastExit::Continue));
            }
            state.gpr[3] = crate::hle::status::SUCCESS as u64;
            return Ok(Some(FastExit::EndQuantum));
        }
        // No headset or voice exists here: the answer never changes
        FastCall::UserDeviceContext => {
            let out = argument(2) as u32;
            if out != 0 {
                memory.write_u32(out, 0)?;
            }
            0
        }
        FastCall::VoiceIsActiveProcess => 0,
        FastCall::UserXuid => {
            let Some(&Some(xuid)) = answers.xuids.get(argument(0) as usize) else {
                return Ok(None);
            };
            memory.write_u64(argument(2) as u32, xuid)?;
            0
        }
        FastCall::NotifyGetNext => {
            if answers.notifications_pending {
                return Ok(None);
            }
            0
        }
        FastCall::GetProcedureAddress => {
            let key = (argument(0) as u32, argument(1) as u32);
            let Some(&address) = answers.exports.get(&key) else {
                return Ok(None);
            };
            let out = argument(2) as u32;
            if out != 0 {
                memory.write_u32(out, address)?;
            }
            LOOKED_UP.with(|pcr| pcr.set(state.gpr[13]));
            crate::hle::status::SUCCESS as u64
        }
        // A mutant free or the thread's own: taken as `scheduler::evaluate` takes it. Anything
        // else (another object, held by another thread, alertable: APCs) through the kernel
        FastCall::WaitForMutant => {
            if argument(2) != 0 {
                return Ok(None);
            }
            let Some(object) = answers.mutant_object(argument(0) as u32) else {
                return Ok(None);
            };
            let thread = current_thread(state, memory)?;
            let _held = answers.contended.lock().unwrap_or_else(|p| p.into_inner());
            if !is_mutant(memory, object)? {
                return Ok(None);
            }
            let signal = memory.read_u32(object + header::SIGNAL_STATE)? as i32;
            let owner = memory.read_u32(object + MUTANT_OWNER)?;
            if signal <= 0 && owner != thread {
                return Ok(None);
            }
            // No waiter can be readied by a take: the signal count needs no note
            memory.write_u32(object + header::SIGNAL_STATE, (signal - 1) as u32)?;
            memory.write_u32(object + MUTANT_OWNER, thread)?;
            crate::hle::status::WAIT_0 as u64
        }
        // The owner gives a mutant back that no thread waits on (`Contended`), as
        // `sync::release_mutant`; with waiters through the kernel (it wakes them)
        FastCall::ReleaseMutant => {
            let Some(object) = answers.mutant_object(argument(0) as u32) else {
                return Ok(None);
            };
            let thread = current_thread(state, memory)?;
            let held = answers.contended.lock().unwrap_or_else(|p| p.into_inner());
            if held.contains(&object) || !is_mutant(memory, object)? {
                return Ok(None);
            }
            if memory.read_u32(object + MUTANT_OWNER)? != thread {
                return Ok(None);
            }
            let previous = memory.read_u32(object + header::SIGNAL_STATE)? as i32;
            memory.write_u32(object + header::SIGNAL_STATE, (previous + 1) as u32)?;
            if previous + 1 > 0 {
                memory.write_u32(object + MUTANT_OWNER, 0)?;
            }
            drop(held);
            let out = argument(1) as u32;
            if out != 0 {
                memory.write_u32(out, previous as u32)?;
            }
            crate::hle::status::SUCCESS as u64
        }
        FastCall::EnterCriticalSection => {
            let thread = current_thread(state, memory)?;
            if !try_enter_section(memory, argument(0) as u32, thread)? {
                return Ok(None);
            }
            0
        }
        FastCall::TryEnterCriticalSection => {
            let thread = current_thread(state, memory)?;
            try_enter_section(memory, argument(0) as u32, thread)? as u64
        }
        FastCall::LeaveCriticalSection => {
            if !leave_section_uncontended(memory, argument(0) as u32)? {
                return Ok(None);
            }
            0
        }
        FastCall::MultiByteToUnicodeN => {
            let conversion = Conversion::from_arguments(|index| argument(index) as u32);
            strings::multi_byte_to_unicode(memory, &conversion)?;
            crate::hle::status::SUCCESS as u64
        }
        FastCall::UnicodeToMultiByteN => {
            let conversion = Conversion::from_arguments(|index| argument(index) as u32);
            strings::unicode_to_multi_byte(memory, &conversion)?;
            crate::hle::status::SUCCESS as u64
        }
    };
    state.gpr[3] = result;
    Ok(Some(FastExit::Continue))
}

impl FastCalls {
    /// The object of `handle` from the run's copy of the handle table, while no handle has
    /// been closed since
    fn mutant_object(&self, handle: u32) -> Option<u32> {
        let object = *self.handles.get(&handle)?;
        (crate::kernel::handles::closes() == self.handle_closes).then_some(object)
    }
}

fn is_mutant(memory: &mut GuestMemory, object: u32) -> Result<bool, MemoryFault> {
    Ok(matches!(
        objects::object_type(memory, object)?,
        objects::ObjectType::Mutant
    ))
}

/// The calling thread's KTHREAD
fn current_thread(state: &ThreadState, memory: &mut GuestMemory) -> Result<u32, MemoryFault> {
    memory.read_u32(state.gpr[13] as u32 + pcr::CURRENT_THREAD)
}

/// Sets the calling thread's IRQL (a byte of its PCR); the previous one
fn swap_irql(state: &ThreadState, memory: &mut GuestMemory, irql: u64) -> Result<u64, MemoryFault> {
    let address = state.gpr[13] as u32 + pcr::CURRENT_IRQL;
    let previous = memory.read_u8(address)?;
    memory.write_u8(address, irql as u8)?;
    Ok(previous as u64)
}

thread_local! {
    /// The last spin lock this thread found taken: (lock, owner, taker)
    static CONTENDED: std::cell::Cell<(u32, u32, u32)> = const { std::cell::Cell::new((0, 0, 0)) };
}

thread_local! {
    /// The owner of the spin lock the last acquire on this host thread failed on (0: none
    /// since `take_failed_spin_owner`)
    static FAILED_OWNER: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The owner (KTHREAD) of the spin lock this host thread last failed to take; both it and the
/// lock the freeze journal names are cleared (a new quantum: an earlier one's failure, often of
/// another thread, said nothing about it)
pub fn take_failed_spin_owner() -> u32 {
    CONTENDED.with(|last| last.set((0, 0, 0)));
    FAILED_OWNER.with(|failed| failed.replace(0))
}

/// The last spin lock this host thread found taken in this quantum, for the freeze journal
pub fn last_contended_spin_lock() -> String {
    let (lock, owner, taker) = CONTENDED.with(std::cell::Cell::get);
    if lock == 0 {
        return "none taken".into();
    }
    format!("{lock:08X} owned by {owner:08X}, wanted by {taker:08X}")
}

/// Takes spin lock `lock` for the calling thread (or it holds it already); false when another
/// thread holds it
pub fn take_spin_lock(
    state: &ThreadState,
    memory: &mut GuestMemory,
    lock: u32,
) -> Result<bool, MemoryFault> {
    let thread = current_thread(state, memory)?;
    if memory.compare_exchange(lock, 4, 0, thread as u64)? {
        super::spin_trace::note(lock, thread, || {
            format!("took it (lr {:08X})", state.lr as u32)
        });
        return Ok(true);
    }
    let owner = memory.read_u32(lock)?;
    if owner != thread {
        super::spin_trace::failed(lock, thread);
        CONTENDED.with(|last| last.set((lock, owner, thread)));
        FAILED_OWNER.with(|failed| failed.set(owner));
    }
    Ok(owner == thread)
}

/// Releases spin lock `lock`: the guarded stores before are seen first
pub fn release_spin_lock(memory: &mut GuestMemory, lock: u32) -> Result<(), MemoryFault> {
    if super::spin_trace::target() == Some(lock) {
        let owner = memory.read_u32(lock)?;
        super::spin_trace::note(lock, owner, || {
            "released it (the owner before the release)".into()
        });
    }
    std::sync::atomic::fence(Ordering::Release);
    memory.write_u32(lock, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::{Call, Outcome};

    /// Fast calls of a run with no call sites and empty kernel tables
    fn no_answers() -> FastCalls {
        FastCalls {
            sites: Default::default(),
            slots: 0,
            tls: Default::default(),
            clock: Default::default(),
            exports: HashMap::default(),
            xuids: [None; USERS],
            notifications_pending: false,
            handles: Default::default(),
            handle_closes: crate::kernel::handles::closes(),
            modules_loaded: 0,
            handles_generation: 0,
            tracing_imports: false,
            contended: Default::default(),
        }
    }

    #[test]
    fn constant_queries_match_hle_without_accessing_guest_memory() {
        let answers = no_answers();
        for name in ["KeQueryPerformanceFrequency", "KeGetCurrentProcessType"] {
            // No memory is mapped: even arbitrary argument and PCR register values must
            // not become guest memory accesses for a query with no pointer arguments.
            let mut memory = GuestMemory::new();
            let mut state = ThreadState::default();
            state.gpr = std::array::from_fn(|index| 0xDEAD_0000 + index as u64);
            state.pc = 0x1000;
            state.lr = 0x2000;
            state.cr = 0x1234_5678;
            let mut expected = state.clone();
            let mut data = Default::default();
            let mut kernel = Default::default();
            let image = Default::default();
            let outcome = crate::hle::find("xboxkrnl.exe", name).unwrap()(&mut Call {
                state: &mut expected,
                memory: &mut memory,
                data: &mut data,
                kernel: &mut kernel,
                image: &image,
            })
            .unwrap();
            let Outcome::Return(value) = outcome else {
                panic!("constant query did not return")
            };
            expected.gpr[3] = value;

            let exit = run(
                FastCall::by_name(name).unwrap(),
                0x1000,
                &mut state,
                &mut memory,
                &answers,
            )
            .unwrap();
            assert!(matches!(exit, Some(FastExit::Continue)), "{name}");
            assert_eq!(state.gpr, expected.gpr, "{name}");
            assert_eq!(state.pc, expected.pc, "{name}");
            assert_eq!(state.lr, expected.lr, "{name}");
            assert_eq!(state.cr, expected.cr, "{name}");
        }
    }

    #[test]
    fn workers_count_calls_independently_and_only_when_handled() {
        let mut answers = FastCalls {
            sites: Default::default(),
            slots: 1,
            tls: Default::default(),
            clock: Default::default(),
            exports: HashMap::default(),
            xuids: [None; USERS],
            notifications_pending: false,
            handles: Default::default(),
            handle_closes: crate::kernel::handles::closes(),
            modules_loaded: 0,
            handles_generation: 0,
            tracing_imports: false,
            contended: Default::default(),
        };
        let site = 0x1000;
        answers
            .sites
            .insert(site, (FastCall::PerformanceFrequency, 0));
        let mut first = answers.new_counts();
        let mut second = answers.new_counts();
        let mut state = ThreadState::default();
        let mut memory = GuestMemory::new();
        assert!(answers
            .run(site, &mut state, &mut memory, &mut first)
            .unwrap()
            .is_ok());
        assert!(answers
            .run(site + 4, &mut state, &mut memory, &mut first)
            .is_none());
        assert_eq!(first, [1]);
        assert_eq!(second, [0]);
        assert!(answers
            .run(site, &mut state, &mut memory, &mut second)
            .unwrap()
            .is_ok());
        assert_eq!(first, [1]);
        assert_eq!(second, [1]);

        // An export cache miss falls back to the kernel, which counts the call there.
        answers
            .sites
            .insert(site, (FastCall::GetProcedureAddress, 0));
        assert!(answers
            .run(site, &mut state, &mut memory, &mut first)
            .is_none());
        assert_eq!(first, [1]);
    }

    #[test]
    fn tls_reads_thread_local_values_and_observes_later_allocation_changes() {
        const PCRS: [u32; 2] = [0x1000, 0x2000];
        const TLS_DATA: [u32; 2] = [0x3100, 0x4100];
        const VALUES: [u32; 2] = [0x1122_3344, 0x5566_7788];
        let mut tls = Tls::new(Default::default());
        let answers = FastCalls {
            tls: tls.allocation_view(),
            ..no_answers()
        };
        let mut memory = GuestMemory::new();
        memory.map(0, 0x10000).unwrap();
        for index in 0..PCRS.len() {
            memory
                .write_u32(PCRS[index] + pcr::TLS_DATA, TLS_DATA[index])
                .unwrap();
            memory
                .write_u32(Tls::slot_address(TLS_DATA[index], 0), VALUES[index])
                .unwrap();
        }
        let read = |memory: &mut GuestMemory, pcr: u32, slot: u64| {
            let mut state = ThreadState::default();
            state.gpr[13] = pcr as u64;
            state.gpr[3] = slot;
            run(FastCall::TlsGetValue, 0, &mut state, memory, &answers).unwrap();
            state.gpr[3]
        };
        // Not allocated: returns zero without dereferencing an invalid PCR.
        assert_eq!(read(&mut memory, 0xDEAD_0000, 0), 0);
        assert_eq!(tls.allocate(), 0);
        for index in 0..PCRS.len() {
            assert_eq!(read(&mut memory, PCRS[index], 0), VALUES[index] as u64);
        }
        assert!(tls.free(0, &mut memory, []).unwrap());
        assert_eq!(read(&mut memory, 0xDEAD_0000, 0), 0);
        assert_eq!(read(&mut memory, 0xDEAD_0000, u32::MAX as u64), 0);
        assert_eq!(tls.allocate(), 0);
        // No thread blocks were given to `free` here (KeTlsFree clears the slot in every
        // thread's block): the fast path reads whatever the block holds once reallocated.
        assert_eq!(read(&mut memory, PCRS[0], 0), VALUES[0] as u64);
    }
    #[test]
    fn mutants_are_taken_and_given_back_as_the_kernel_does() {
        const PCRS: [u32; 2] = [0x1000, 0x2000];
        const THREADS: [u32; 2] = [0x5000, 0x6000];
        const MUTANT: u32 = 0x7000;
        const HANDLE: u32 = 0xF000_0010;
        const PREVIOUS_OUT: u32 = 0x8000;
        let mut answers = no_answers();
        answers.handles.insert(HANDLE, MUTANT);
        let mut memory = GuestMemory::new();
        memory.map(0, 0x10000).unwrap();
        for index in 0..2 {
            memory
                .write_u32(PCRS[index] + pcr::CURRENT_THREAD, THREADS[index])
                .unwrap();
        }
        objects::initialize(&mut memory, MUTANT, objects::ObjectType::Mutant, 1).unwrap();
        let call =
            |memory: &mut GuestMemory, which: FastCall, thread: usize, answers: &FastCalls| {
                let mut state = ThreadState::default();
                state.gpr[13] = PCRS[thread] as u64;
                state.gpr[3] = HANDLE as u64;
                state.gpr[4] = if matches!(which, FastCall::ReleaseMutant) {
                    PREVIOUS_OUT as u64
                } else {
                    0
                };
                let exit = run(which, 0, &mut state, memory, answers).unwrap();
                exit.map(|_| state.gpr[3])
            };
        let words = |memory: &mut GuestMemory| {
            (
                memory.read_u32(MUTANT + header::SIGNAL_STATE).unwrap() as i32,
                memory.read_u32(MUTANT + MUTANT_OWNER).unwrap(),
            )
        };
        // Free: taken; again by its owner (recursion); another thread goes to the kernel
        assert_eq!(
            call(&mut memory, FastCall::WaitForMutant, 0, &answers),
            Some(0)
        );
        assert_eq!(words(&mut memory), (0, THREADS[0]));
        assert_eq!(
            call(&mut memory, FastCall::WaitForMutant, 0, &answers),
            Some(0)
        );
        assert_eq!(words(&mut memory), (-1, THREADS[0]));
        assert_eq!(
            call(&mut memory, FastCall::WaitForMutant, 1, &answers),
            None
        );
        // Given back by another thread: through the kernel (MUTANT_NOT_OWNED there)
        assert_eq!(
            call(&mut memory, FastCall::ReleaseMutant, 1, &answers),
            None
        );
        // By the owner: the previous count written, owned until the last release
        assert_eq!(
            call(&mut memory, FastCall::ReleaseMutant, 0, &answers),
            Some(0)
        );
        assert_eq!(words(&mut memory), (0, THREADS[0]));
        assert_eq!(memory.read_u32(PREVIOUS_OUT).unwrap() as i32, -1);
        // A waiter marked: the release goes through the kernel, which wakes it
        answers.contended.lock().unwrap().insert(MUTANT);
        assert_eq!(
            call(&mut memory, FastCall::ReleaseMutant, 0, &answers),
            None
        );
        answers.contended.lock().unwrap().clear();
        assert_eq!(
            call(&mut memory, FastCall::ReleaseMutant, 0, &answers),
            Some(0)
        );
        assert_eq!(words(&mut memory), (1, 0));
        // Not a mutant: through the kernel
        objects::initialize(
            &mut memory,
            MUTANT,
            objects::ObjectType::SynchronizationEvent,
            1,
        )
        .unwrap();
        assert_eq!(
            call(&mut memory, FastCall::WaitForMutant, 0, &answers),
            None
        );
    }

    /// 300 characters (more than one conversion step) across a page boundary, widened and
    /// narrowed back into a buffer of 290 with one character beyond Latin-1
    #[test]
    fn string_conversions_go_in_steps_across_pages() {
        const BYTES: u32 = 0x1F80;
        const UNICODE: u32 = 0x2800;
        const NARROWED: u32 = 0x3800;
        const WRITTEN: u32 = 0x1000;
        const ROOM: usize = 290;
        let answers = no_answers();
        let mut memory = GuestMemory::new();
        memory.map(0x1000, 0x4000).unwrap();
        let text: Vec<u8> = (0..300).map(|index| index as u8).collect();
        let length = text.len() as u64;
        memory.write_bytes(BYTES, &text).unwrap();
        let convert = |call, arguments: [u64; 5], memory: &mut GuestMemory| {
            let mut state = ThreadState::default();
            state.gpr[3..8].copy_from_slice(&arguments);
            let exit = run(call, 0, &mut state, memory, &answers).unwrap();
            assert!(matches!(exit, Some(FastExit::Continue)));
            assert_eq!(state.gpr[3], crate::hle::status::SUCCESS as u64);
        };

        let widen = [
            UNICODE.into(),
            2 * length,
            WRITTEN.into(),
            BYTES.into(),
            length,
        ];
        convert(FastCall::MultiByteToUnicodeN, widen, &mut memory);
        assert_eq!(memory.read_u32(WRITTEN).unwrap(), 2 * text.len() as u32);
        for (index, &byte) in text.iter().enumerate() {
            let unit = memory.read_u16(UNICODE + 2 * index as u32).unwrap();
            assert_eq!(unit, u16::from(byte), "character {index}");
        }

        memory.write_u16(UNICODE + 2 * 5, 0x0410).unwrap();
        let narrow = [NARROWED.into(), ROOM as u64, 0, UNICODE.into(), 2 * length];
        convert(FastCall::UnicodeToMultiByteN, narrow, &mut memory);
        let mut narrowed = [0u8; ROOM + 1];
        memory.read(NARROWED, &mut narrowed).unwrap();
        let mut expected = text[..ROOM].to_vec();
        expected[5] = b'?';
        expected.push(0);
        assert_eq!(
            narrowed[..],
            expected[..],
            "nothing past the room is written"
        );
    }
}
