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
//!
//! `System::run_workers` refreshes kernel snapshots before dispatch while it exclusively
//! owns `System`. Workers read immutable snapshots; live TLS allocation flags and the handle
//! close watermark invalidate answers that cannot wait until the next run. Queued
//! notifications fall back to the kernel, which owns and consumes their queues.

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

/// What became of a fast-call candidate mutant wait or release (report: `mutant_report`)
#[derive(Clone, Copy)]
enum MutantOutcome {
    /// Answered without the kernel's lock
    Answered,
    /// An alertable wait (APCs may run): the kernel's
    Alertable,
    /// The handle is not in the run's copy of the table (opened during the run)
    NewHandle,
    /// A handle was closed during the run: the copy is no longer trusted
    HandleClosed,
    /// The object is no mutant (an event, a semaphore, a thread...): the kernel's
    OtherObject,
    /// Held by another thread: the caller waits in the kernel
    HeldByOther,
    /// Released while threads wait on it, or by a thread that does not own it
    ReleaseNeedsKernel,
}

const MUTANT_OUTCOMES: [(MutantOutcome, &str); 7] = [
    (MutantOutcome::Answered, "answered without the lock"),
    (MutantOutcome::Alertable, "alertable"),
    (MutantOutcome::NewHandle, "handle opened during the run"),
    (
        MutantOutcome::HandleClosed,
        "a handle closed during the run",
    ),
    (MutantOutcome::OtherObject, "not a mutant"),
    (MutantOutcome::HeldByOther, "held by another thread"),
    (
        MutantOutcome::ReleaseNeedsKernel,
        "release with waiters or not the owner",
    ),
];

/// Counts by `MutantOutcome`, [waits, releases], in shards of their own cache line: the
/// fast mutant calls run ~77k/s on all workers, and one shared counter line bounced between
/// their cores on every call. A thread counts in its own shard (`MUTANT_SHARD`); the report
/// adds them up
#[repr(align(64))]
struct MutantShard([[std::sync::atomic::AtomicU64; MUTANT_OUTCOMES.len()]; 2]);

/// Shards: at least the parallel workers, so each counts on a line of its own
const MUTANT_SHARDS: usize = 8;

static MUTANT_COUNTS: [MutantShard; MUTANT_SHARDS] = [const {
    MutantShard(
        [const { [const { std::sync::atomic::AtomicU64::new(0) }; MUTANT_OUTCOMES.len()] }; 2],
    )
}; MUTANT_SHARDS];

/// Hands out shards to threads in turn
static NEXT_MUTANT_SHARD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    /// This thread's shard of `MUTANT_COUNTS`
    static MUTANT_SHARD: usize =
        NEXT_MUTANT_SHARD.fetch_add(1, Ordering::Relaxed) % MUTANT_SHARDS;
}

fn count_mutant(release: bool, outcome: MutantOutcome) {
    let shard = MUTANT_SHARD.with(|shard| *shard);
    MUTANT_COUNTS[shard].0[release as usize][outcome as usize].fetch_add(1, Ordering::Relaxed);
}

/// `outcome`'s count of waits (`release` false) or releases over all shards
fn mutant_count(release: usize, outcome: usize) -> u64 {
    MUTANT_COUNTS
        .iter()
        .map(|shard| shard.0[release][outcome].load(Ordering::Relaxed))
        .sum()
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
        let total: u64 = (0..MUTANT_OUTCOMES.len())
            .map(|outcome| mutant_count(release, outcome))
            .sum();
        (total > 0).then(|| {
            let parts: Vec<String> = MUTANT_OUTCOMES
                .iter()
                .map(|&(outcome, name)| {
                    format!("{name} {}", mutant_count(release, outcome as usize))
                })
                .collect();
            format!("{what}: {total}: {}", parts.join(", "))
        })
    })
    .collect()
}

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
    WaitForSingleObject,
    KeWaitForSingleObject,
    ReleaseMutant,
    ReleaseSemaphore,
    SetCurrentStackPointers,
    DelayExecution,
    SetEvent,
    ClearEvent,
    KeSetEvent,
    KeResetEvent,
    AudioSubmitFrame,
    AudioVolumeChangeMask,
    AudioVoiceVolume,
    AudioSpeakerConfig,
    InputGetCapabilities,
    MultiByteToUnicodeN,
    UnicodeToMultiByteN,
    /// A question about or an enable of one XMA context (`xma::XmaQuery`): under the
    /// contexts' own lock
    Xma(crate::hle::xboxkrnl::xma::XmaQuery),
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
            "NtWaitForSingleObjectEx" => Self::WaitForSingleObject,
            "KeWaitForSingleObject" => Self::KeWaitForSingleObject,
            "NtReleaseMutant" => Self::ReleaseMutant,
            "NtReleaseSemaphore" => Self::ReleaseSemaphore,
            "KeSetCurrentStackPointers" => Self::SetCurrentStackPointers,
            "KeDelayExecutionThread" => Self::DelayExecution,
            "NtSetEvent" => Self::SetEvent,
            "NtClearEvent" => Self::ClearEvent,
            "KeSetEvent" => Self::KeSetEvent,
            "KeResetEvent" => Self::KeResetEvent,
            "XAudioSubmitRenderDriverFrame" => Self::AudioSubmitFrame,
            "XAudioGetVoiceCategoryVolumeChangeMask" => Self::AudioVolumeChangeMask,
            "XAudioGetVoiceCategoryVolume" => Self::AudioVoiceVolume,
            "XAudioGetSpeakerConfig" => Self::AudioSpeakerConfig,
            "XamInputGetCapabilities" | "XamInputGetCapabilitiesEx" => Self::InputGetCapabilities,
            "RtlMultiByteToUnicodeN" => Self::MultiByteToUnicodeN,
            "RtlUnicodeToMultiByteN" => Self::UnicodeToMultiByteN,
            _ => return crate::hle::xboxkrnl::xma::XmaQuery::by_name(name).map(Self::Xma),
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
    /// Connected controller slots when the run began (for XamInputGetCapabilities)
    pads_connected: [bool; USERS],
    /// Shared lock-free/queued host audio output sink (for XAudioSubmitRenderDriverFrame)
    audio_output: std::sync::Arc<crate::kernel::audio::AudioOutput>,
    /// Whether any listener had a notification when the run began; posted later: next run
    notifications_pending: bool,
    /// Lock-free per-handle atomic view shared with `Handles`: closing an unrelated file or
    /// event handle updates only its own slot without invalidating open mutant handles
    handles: crate::kernel::handles::LiveHandles,
    /// Change-detection watermarks so `refresh` rebuilds tables only when kernel state changed
    modules_loaded: usize,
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
            pads_connected: [false; USERS],
            audio_output: system.kernel.audio.output.clone(),
            notifications_pending: false,
            handles: system.kernel.handles.live(),
            modules_loaded: usize::MAX,
            tracing_imports: !system.trace.imports_enabled(),
            contended: system.kernel.scheduler.contended.clone(),
        };
        fast.refresh(system);
        fast
    }

    /// Updates snapshots before a worker run. Call-site, export and handle tables are rebuilt
    /// only when their sources change; small profile and notification snapshots refresh each run.
    pub(super) fn refresh(&mut self, system: &System) {
        let tracing = system.trace.imports_enabled();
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
        self.xuids = std::array::from_fn(|index| {
            system
                .kernel
                .profiles
                .user(index as u32)
                .map(|profile| profile.xuid)
        });
        self.pads_connected = std::array::from_fn(|index| {
            system
                .kernel
                .input
                .pads
                .get(index)
                .is_some_and(|pad| pad.connected)
        });
        self.notifications_pending = system.kernel.notifications.has_queued();
    }

    /// Whether the call at `call_site` has a fast form
    pub(super) fn has(&self, call_site: u32) -> bool {
        self.sites.get(&call_site).is_some()
    }

    /// Clears one worker's counters for the current import snapshot, reusing its buffer.
    pub(super) fn reset_counts(&self, counts: &mut Vec<u64>) {
        counts.clear();
        counts.resize(self.slots, 0);
    }

    /// Runs the call at `call_site` when it has a fast form that does not need the kernel now
    pub(super) fn run(
        &self,
        call_site: u32,
        kthread: Option<u32>,
        state: &mut ThreadState,
        memory: &mut GuestMemory,
        counts: &mut [u64],
    ) -> Option<Result<FastExit, MemoryFault>> {
        let &(call, slot) = self.sites.get(&call_site)?;
        let done = run_with_kthread(call, call_site, kthread, state, memory, self).transpose()?;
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

#[cfg(test)]
fn run(
    call: FastCall,
    call_site: u32,
    state: &mut ThreadState,
    memory: &mut GuestMemory,
    answers: &FastCalls,
) -> Result<Option<FastExit>, MemoryFault> {
    run_with_kthread(call, call_site, None, state, memory, answers)
}

fn run_with_kthread(
    call: FastCall,
    call_site: u32,
    kthread: Option<u32>,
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
        // Non-alertable single-object waits (mutants, events, semaphores) that complete
        // immediately (signaled object or zero-timeout poll): answered under `Contended` without
        // taking the big kernel lock. Alertable waits, blocking waits, and other object types
        // fall back to the kernel.
        FastCall::WaitForSingleObject
        | FastCall::KeWaitForSingleObject
        | FastCall::ReleaseMutant
            if !FAST_MUTANTS.with(|on| *on) =>
        {
            return Ok(None);
        }
        FastCall::WaitForSingleObject => {
            if argument(2) != 0 {
                count_mutant(false, MutantOutcome::Alertable);
                return Ok(None);
            }
            let handle = argument(0) as u32;
            if let Err(outcome) = answers.mutant_object(handle) {
                count_mutant(false, outcome);
                return Ok(None);
            }
            let timeout = argument(3) as u32;
            let poll_zero = timeout != 0 && memory.read_u64(timeout)? == 0;
            let thread = current_thread(kthread, state, memory)?;
            let held = answers.contended.lock().unwrap_or_else(|p| p.into_inner());
            let object = match answers.mutant_object(handle) {
                Ok(object) => object,
                Err(outcome) => {
                    count_mutant(false, outcome);
                    return Ok(None);
                }
            };
            match try_wait_object(memory, &held, object, thread, poll_zero)? {
                Ok(status) => {
                    count_mutant(false, MutantOutcome::Answered);
                    status
                }
                Err(outcome) => {
                    count_mutant(false, outcome);
                    return Ok(None);
                }
            }
        }
        FastCall::KeWaitForSingleObject => {
            let object = argument(0) as u32;
            if object == 0 || argument(3) != 0 {
                return Ok(None);
            }
            let timeout = argument(4) as u32;
            let poll_zero = timeout != 0 && memory.read_u64(timeout)? == 0;
            let thread = current_thread(kthread, state, memory)?;
            let held = answers.contended.lock().unwrap_or_else(|p| p.into_inner());
            let Ok(status) = try_wait_object(memory, &held, object, thread, poll_zero)? else {
                return Ok(None);
            };
            status
        }
        // The owner gives a mutant back that no thread waits on (`Contended`), as
        // `sync::release_mutant`; with waiters through the kernel (it wakes them)
        FastCall::ReleaseMutant => {
            let handle = argument(0) as u32;
            if let Err(outcome) = answers.mutant_object(handle) {
                count_mutant(true, outcome);
                return Ok(None);
            }
            let thread = current_thread(kthread, state, memory)?;
            let previous = {
                let held = answers.contended.lock().unwrap_or_else(|p| p.into_inner());
                let object = match answers.mutant_object(handle) {
                    Ok(object) => object,
                    Err(outcome) => {
                        count_mutant(true, outcome);
                        return Ok(None);
                    }
                };
                if !is_mutant(memory, object)? {
                    count_mutant(true, MutantOutcome::OtherObject);
                    return Ok(None);
                }
                if held.contains(&object) || memory.read_u32(object + MUTANT_OWNER)? != thread {
                    count_mutant(true, MutantOutcome::ReleaseNeedsKernel);
                    return Ok(None);
                }
                count_mutant(true, MutantOutcome::Answered);
                let prev = memory.read_u32(object + header::SIGNAL_STATE)? as i32;
                memory.write_u32(object + header::SIGNAL_STATE, (prev + 1) as u32)?;
                if prev + 1 > 0 {
                    memory.write_u32(object + MUTANT_OWNER, 0)?;
                }
                prev
            };
            let out = argument(1) as u32;
            if out != 0 {
                memory.write_u32(out, previous as u32)?;
            }
            crate::hle::status::SUCCESS as u64
        }
        FastCall::ReleaseSemaphore => {
            let (handle, count, out) = (argument(0) as u32, argument(1) as i32, argument(2) as u32);
            if count <= 0 || answers.mutant_object(handle).is_err() {
                return Ok(None);
            }
            let previous = {
                let held = answers.contended.lock().unwrap_or_else(|p| p.into_inner());
                let Ok(object) = answers.mutant_object(handle) else {
                    return Ok(None);
                };
                if objects::object_type(memory, object)? != objects::ObjectType::Semaphore
                    || held.contains(&object)
                {
                    return Ok(None);
                }
                let prev = objects::signal_state(memory, object)?;
                let limit = memory.read_u32(object + objects::SEMAPHORE_LIMIT)? as i32;
                let Some(next) = prev.checked_add(count).filter(|&n| n <= limit) else {
                    return Ok(None);
                };
                objects::set_signal_state(memory, object, next)?;
                prev
            };
            if out != 0 {
                memory.write_u32(out, previous as u32)?;
            }
            crate::hle::status::SUCCESS as u64
        }
        FastCall::SetCurrentStackPointers => {
            use crate::kernel::layout::thread;
            let (stack_pointer, kthread) = (argument(0) as u32, argument(1) as u32);
            let (base, limit) = (argument(3) as u32, argument(4) as u32);
            let pcr_address = state.gpr[13] as u32;
            memory.write_u32(kthread + thread::STACK_BASE, base)?;
            memory.write_u32(kthread + thread::STACK_LIMIT, limit)?;
            memory.write_u32(pcr_address + pcr::STACK_BASE, base)?;
            memory.write_u32(pcr_address + pcr::STACK_LIMIT, limit)?;
            state.gpr[1] = u64::from(stack_pointer);
            0
        }
        FastCall::EnterCriticalSection => {
            let thread = current_thread(kthread, state, memory)?;
            if !try_enter_section(memory, argument(0) as u32, thread)? {
                return Ok(None);
            }
            0
        }
        FastCall::TryEnterCriticalSection => {
            let thread = current_thread(kthread, state, memory)?;
            try_enter_section(memory, argument(0) as u32, thread)? as u64
        }
        FastCall::LeaveCriticalSection => {
            if !leave_section_uncontended(memory, argument(0) as u32)? {
                return Ok(None);
            }
            0
        }
        // Sleep(0) (non-alertable zero-interval delay) gives up the quantum without taking
        // the kernel lock; non-zero or alertable delays go to the scheduler/APC path.
        FastCall::DelayExecution => {
            if argument(1) as u32 != 0 {
                return Ok(None);
            }
            let interval = argument(2) as u32;
            if interval != 0 && memory.read_u64(interval)? != 0 {
                return Ok(None);
            }
            state.gpr[3] = crate::hle::status::SUCCESS as u64;
            return Ok(Some(FastExit::EndQuantum));
        }
        // Uncontended event sets and resets serialize through `Contended`: when a waiter is
        // parked on the event, setting it falls back to the kernel so `wake_held` runs, and so
        // does resetting it: between the kernel's set and its wake, a reset here would take the
        // signal and leave the waiter asleep.
        FastCall::SetEvent => {
            let handle = argument(0) as u32;
            if answers.mutant_object(handle).is_err() {
                return Ok(None);
            }
            let held = answers.contended.lock().unwrap_or_else(|p| p.into_inner());
            let Ok(object) = answers.mutant_object(handle) else {
                return Ok(None);
            };
            if !is_event(memory, object)? || held.contains(&object) {
                return Ok(None);
            }
            let previous = objects::signal_state(memory, object)?;
            objects::set_signal_state(memory, object, 1)?;
            drop(held);
            let out = argument(1) as u32;
            if out != 0 {
                memory.write_u32(out, previous as u32)?;
            }
            crate::hle::status::SUCCESS as u64
        }
        FastCall::ClearEvent => {
            let handle = argument(0) as u32;
            if answers.mutant_object(handle).is_err() {
                return Ok(None);
            }
            let held = answers.contended.lock().unwrap_or_else(|p| p.into_inner());
            let Ok(object) = answers.mutant_object(handle) else {
                return Ok(None);
            };
            if !is_event(memory, object)? || held.contains(&object) {
                return Ok(None);
            }
            objects::set_signal_state(memory, object, 0)?;
            crate::hle::status::SUCCESS as u64
        }
        FastCall::KeSetEvent => {
            let object = argument(0) as u32;
            if object == 0 {
                return Ok(None);
            }
            let held = answers.contended.lock().unwrap_or_else(|p| p.into_inner());
            if !is_event(memory, object)? || held.contains(&object) {
                return Ok(None);
            }
            let previous = objects::signal_state(memory, object)?;
            objects::set_signal_state(memory, object, 1)?;
            previous as u64
        }
        FastCall::KeResetEvent => {
            let object = argument(0) as u32;
            if object == 0 {
                return Ok(None);
            }
            let held = answers.contended.lock().unwrap_or_else(|p| p.into_inner());
            if !is_event(memory, object)? || held.contains(&object) {
                return Ok(None);
            }
            let previous = objects::signal_state(memory, object)?;
            objects::set_signal_state(memory, object, 0)?;
            previous as u64
        }
        FastCall::AudioSubmitFrame => {
            if crate::hle::xboxkrnl::xaudio::audio_dump_path().is_some() {
                return Ok(None);
            }
            crate::hle::xboxkrnl::xaudio::submit_render_driver_frame(
                memory,
                &answers.audio_output,
                argument(0) as u32,
                argument(1) as u32,
            )?;
            answers.audio_output.note_fast_frame_submitted();
            crate::hle::status::SUCCESS as u64
        }
        FastCall::AudioVolumeChangeMask => {
            crate::hle::xboxkrnl::xaudio::write_volume_change_mask(memory, argument(1) as u32)?;
            crate::hle::status::SUCCESS as u64
        }
        FastCall::AudioVoiceVolume => {
            crate::hle::xboxkrnl::xaudio::write_category_volume(memory, argument(1) as u32)?;
            crate::hle::status::SUCCESS as u64
        }
        FastCall::AudioSpeakerConfig => {
            crate::hle::xboxkrnl::xaudio::write_speaker_config(memory, argument(0) as u32)?;
            0
        }
        FastCall::Xma(query) => {
            crate::hle::xboxkrnl::xma::answer(memory, query, argument(0) as u32)? as u64
        }
        FastCall::InputGetCapabilities => {
            let user = argument(0);
            let connected = usize::try_from(user)
                .ok()
                .and_then(|index| answers.pads_connected.get(index).copied())
                .unwrap_or(false);
            if !connected {
                crate::hle::xam::input::ERROR_DEVICE_NOT_CONNECTED
            } else {
                crate::hle::xam::input::write_capabilities(memory, argument(2) as u32)?;
                crate::hle::xam::input::ERROR_SUCCESS
            }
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
    /// The live object of `handle` from the lock-free handle view, or why it needs the kernel.
    #[inline]
    fn mutant_object(&self, handle: u32) -> Result<u32, MutantOutcome> {
        match self.handles.load(handle) {
            crate::kernel::handles::LIVE_UNOPENED => Err(MutantOutcome::NewHandle),
            crate::kernel::handles::LIVE_CLOSED => Err(MutantOutcome::HandleClosed),
            object => Ok(object),
        }
    }
}

fn is_mutant(memory: &mut GuestMemory, object: u32) -> Result<bool, MemoryFault> {
    Ok(matches!(
        objects::object_type(memory, object)?,
        objects::ObjectType::Mutant
    ))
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

/// The calling thread's KTHREAD (uses the scheduler's cached `kthread` on worker threads).
#[inline(always)]
fn current_thread(
    kthread: Option<u32>,
    state: &ThreadState,
    memory: &mut GuestMemory,
) -> Result<u32, MemoryFault> {
    match kthread {
        Some(thread) if thread != 0 => Ok(thread),
        _ => memory.read_u32(state.gpr[13] as u32 + pcr::CURRENT_THREAD),
    }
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
    let thread = current_thread(None, state, memory)?;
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
            pads_connected: [false; USERS],
            audio_output: Default::default(),
            notifications_pending: false,
            handles: Default::default(),
            modules_loaded: 0,
            tracing_imports: false,
            contended: Default::default(),
        }
    }

    #[test]
    fn refresh_keeps_queued_notifications_on_the_kernel_path() {
        use crate::kernel::notifications::{Listener, XN_SYS_SIGNINCHANGED};

        const EVENT: u32 = 0x2000;
        const ID_OUT: u32 = 0x3000;
        const PARAMETER_OUT: u32 = 0x3004;
        let mut system = crate::system::audit_deep::empty_system();
        system.memory.map(0x1000, 0x3000).unwrap();
        objects::initialize(
            &mut system.memory,
            EVENT,
            objects::ObjectType::NotificationEvent,
            0,
        )
        .unwrap();
        system.kernel.notifications.insert_listener(
            EVENT,
            Listener {
                areas: 1,
                ..Listener::default()
            },
        );
        let handle = system.kernel.handles.insert(EVENT);
        let mut answers = FastCalls::new(&system);
        let mut state = ThreadState::default();
        let prepare = |state: &mut ThreadState| {
            state.gpr[3..7].copy_from_slice(&[
                handle as u64,
                0,
                ID_OUT as u64,
                PARAMETER_OUT as u64,
            ]);
        };
        prepare(&mut state);
        assert!(matches!(
            run(
                FastCall::NotifyGetNext,
                0,
                &mut state,
                &mut system.memory,
                &answers
            )
            .unwrap(),
            Some(FastExit::Continue),
        ));
        assert_eq!(state.gpr[3], 0);

        // Real kernel state changes between worker runs must reach the cached fast path.
        system
            .kernel
            .notifications
            .post(&mut system.memory, XN_SYS_SIGNINCHANGED, 1)
            .unwrap();
        answers.refresh(&system);
        prepare(&mut state);
        assert!(run(
            FastCall::NotifyGetNext,
            0,
            &mut state,
            &mut system.memory,
            &answers
        )
        .unwrap()
        .is_none());
        let outcome = crate::hle::find("xam.xex", "XNotifyGetNext").unwrap()(&mut Call {
            state: &mut state,
            memory: &mut system.memory,
            data: &mut system.data,
            kernel: &mut system.kernel,
            image: &system.image,
        })
        .unwrap();
        assert!(matches!(outcome, Outcome::Return(1)));
        assert_eq!(
            system.memory.read_u32(ID_OUT).unwrap(),
            XN_SYS_SIGNINCHANGED
        );
        assert_eq!(system.memory.read_u32(PARAMETER_OUT).unwrap(), 1);

        // Once the kernel consumed the queue, the next run can answer an empty poll itself.
        answers.refresh(&system);
        prepare(&mut state);
        assert!(matches!(
            run(
                FastCall::NotifyGetNext,
                0,
                &mut state,
                &mut system.memory,
                &answers
            )
            .unwrap(),
            Some(FastExit::Continue),
        ));
        assert_eq!(state.gpr[3], 0);
    }

    #[test]
    fn refresh_observes_profile_and_handle_table_changes() {
        use crate::kernel::profiles::Profile;

        const XUID_OUT: u32 = 0x1000;
        const FIRST_OBJECT: u32 = 0x2000;
        const NEXT_OBJECT: u32 = 0x3000;
        let mut system = crate::system::audit_deep::empty_system();
        system.memory.map(XUID_OUT, 0x1000).unwrap();
        system.kernel.profiles.signed_in = [Some(Profile::local("First")), None, None, None];
        let handle = system.kernel.handles.insert(FIRST_OBJECT);
        let mut answers = FastCalls::new(&system);
        let read_xuid = |answers: &FastCalls, memory: &mut GuestMemory| {
            let mut state = ThreadState::default();
            state.gpr[3] = 0;
            state.gpr[5] = XUID_OUT as u64;
            let exit = run(FastCall::UserXuid, 0, &mut state, memory, answers).unwrap();
            exit.map(|_| memory.read_u64(XUID_OUT).unwrap())
        };
        assert_eq!(
            read_xuid(&answers, &mut system.memory),
            Some(Profile::local("First").xuid),
        );
        assert_eq!(answers.mutant_object(handle).ok(), Some(FIRST_OBJECT));

        system.kernel.profiles.signed_in[0] = Some(Profile::local("Next"));
        assert!(system.kernel.handles.repoint(FIRST_OBJECT, NEXT_OBJECT));
        let added = system.kernel.handles.insert(NEXT_OBJECT);
        // Newly opened and repointed handles are immediately visible via LiveHandles.
        assert_eq!(answers.mutant_object(handle).ok(), Some(NEXT_OBJECT));
        assert_eq!(answers.mutant_object(added).ok(), Some(NEXT_OBJECT));
        answers.refresh(&system);
        assert_eq!(
            read_xuid(&answers, &mut system.memory),
            Some(Profile::local("Next").xuid),
        );

        system.kernel.profiles.signed_in[0] = None;
        assert!(system.kernel.handles.close(added));
        // Closing `added` marks `added` as HandleClosed while preserving unrelated open `handle`.
        assert!(matches!(
            answers.mutant_object(added),
            Err(MutantOutcome::HandleClosed)
        ));
        assert_eq!(answers.mutant_object(handle).ok(), Some(NEXT_OBJECT));
        answers.refresh(&system);
        assert_eq!(answers.mutant_object(added).ok(), None);
        assert_eq!(answers.mutant_object(handle).ok(), Some(NEXT_OBJECT));
        assert_eq!(read_xuid(&answers, &mut system.memory), None);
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
    fn xma_calls_drive_the_decoder_of_the_context() {
        use crate::hle::xboxkrnl::xma::{self, XmaQuery};
        const SLOT: u32 = 0x1000;
        const INIT: u32 = 0x1100;
        const RING_BLOCKS: u32 = 24;
        assert!(matches!(
            FastCall::by_name("XMAGetOutputBufferWriteOffset"),
            Some(FastCall::Xma(XmaQuery::OutputBufferWriteOffset))
        ));
        let mut system = crate::system::audit_deep::empty_system();
        system.memory.map(0x1000, 0x1000).unwrap();
        let buffers = system
            .memory
            .allocate_physical_range(0x4000, 0x1000, 0, u32::MAX)
            .unwrap();
        let (input, ring) = (buffers, buffers + 0x2000);
        // A packet of one frame that goes on past it: no frames before, length 0x7F00
        let window = crate::memory::map::PHYSICAL_64K_BASE;
        system.memory.write_u32(window | input, 0).unwrap();
        system
            .memory
            .write_u32(window | (input + 4), 0x7F00 << 17)
            .unwrap();
        for (index, value) in [input, 1, 0, 0, 32, ring, RING_BLOCKS, 0, 4, 0, 48_000]
            .into_iter()
            .enumerate()
        {
            system
                .memory
                .write_u32(INIT + 4 * index as u32, value)
                .unwrap();
        }
        let call = |system: &mut crate::system::System,
                    function: crate::hle::Function,
                    arguments: &[u32]| {
            let mut state = ThreadState::default();
            for (index, &argument) in arguments.iter().enumerate() {
                state.gpr[3 + index] = argument as u64;
            }
            let outcome = function(&mut crate::hle::Call {
                state: &mut state,
                memory: &mut system.memory,
                data: &mut system.data,
                kernel: &mut system.kernel,
                image: &system.image,
            });
            assert!(matches!(outcome, Ok(crate::hle::Outcome::Return(0))));
        };
        call(&mut system, xma::xma_create_context, &[SLOT]);
        let context = system.memory.read_u32(SLOT).unwrap();
        call(&mut system, xma::xma_initialize_context, &[context, INIT]);
        call(&mut system, xma::xma_set_output_buffer_valid, &[context]);
        call(&mut system, xma::xma_set_input_buffer0_valid, &[context]);
        let answers = FastCalls::new(&system);
        let mut ask = |query, context: u32| {
            let mut state = ThreadState::default();
            state.gpr[3] = context as u64;
            let memory = &mut system.memory;
            let exit = run(FastCall::Xma(query), 0, &mut state, memory, &answers).unwrap();
            assert!(matches!(exit, Some(FastExit::Continue)));
            state.gpr[3]
        };
        // Not enabled yet: the input waits
        assert_eq!(ask(XmaQuery::IsInputBuffer0Valid, context), 1);
        assert_eq!(ask(XmaQuery::OutputBufferWriteOffset, context), 0);
        // The first frame gives its 512 samples (4 blocks of mono) at once, as the console's
        // decoder does, and the used-up input goes back to the title
        ask(XmaQuery::Enable, context);
        assert_eq!(ask(XmaQuery::IsInputBuffer0Valid, context), 0);
        assert_eq!(ask(XmaQuery::OutputBufferWriteOffset, context), 4);
        assert_eq!(ask(XmaQuery::IsOutputBufferValid, context), 1);
        // An unknown context answers 0
        assert_eq!(ask(XmaQuery::IsOutputBufferValid, context + 4), 0);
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
            pads_connected: [false; USERS],
            audio_output: Default::default(),
            notifications_pending: false,
            handles: Default::default(),
            modules_loaded: 0,
            tracing_imports: false,
            contended: Default::default(),
        };
        let site = 0x1000;
        answers
            .sites
            .insert(site, (FastCall::PerformanceFrequency, 0));
        let mut first = Vec::new();
        let mut second = Vec::new();
        answers.reset_counts(&mut first);
        answers.reset_counts(&mut second);
        let mut state = ThreadState::default();
        let mut memory = GuestMemory::new();
        assert!(answers
            .run(site, None, &mut state, &mut memory, &mut first)
            .unwrap()
            .is_ok());
        assert!(answers
            .run(site + 4, None, &mut state, &mut memory, &mut first)
            .is_none());
        assert_eq!(first, [1]);
        assert_eq!(second, [0]);
        assert!(answers
            .run(site, None, &mut state, &mut memory, &mut second)
            .unwrap()
            .is_ok());
        assert_eq!(first, [1]);
        assert_eq!(second, [1]);

        // An export cache miss falls back to the kernel, which counts the call there.
        answers
            .sites
            .insert(site, (FastCall::GetProcedureAddress, 0));
        assert!(answers
            .run(site, None, &mut state, &mut memory, &mut first)
            .is_none());
        assert_eq!(first, [1]);

        // Reset only this worker for another run, including a changed import count.
        answers.slots = 2;
        answers.reset_counts(&mut first);
        assert_eq!(first, [0, 0]);
        assert_eq!(second, [1]);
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
    fn fast_handle_snapshots_only_observe_closes_in_their_own_table() {
        let mut own = crate::kernel::handles::Handles::default();
        let mut other = crate::kernel::handles::Handles::default();
        let address = 0x1000;
        let handle = own.insert(address);
        let sibling = own.insert(0x2000);
        let other_handle = other.insert(address);
        let mut answers = no_answers();
        answers.handles = own.live();

        assert!(other.close(other_handle));
        assert_eq!(answers.mutant_object(handle).ok(), Some(address));
        // Closing an unrelated handle in the same table keeps `handle` on the fast path!
        assert!(own.close(sibling));
        assert_eq!(answers.mutant_object(handle).ok(), Some(address));
        assert!(own.close(handle));
        assert!(matches!(
            answers.mutant_object(handle),
            Err(MutantOutcome::HandleClosed)
        ));
    }

    #[test]
    fn mutants_are_taken_and_given_back_as_the_kernel_does() {
        const PCRS: [u32; 2] = [0x1000, 0x2000];
        const THREADS: [u32; 2] = [0x5000, 0x6000];
        const MUTANT: u32 = 0x7000;
        const HANDLE: u32 = crate::kernel::handles::FIRST_HANDLE + 0x10;
        const PREVIOUS_OUT: u32 = 0x8000;
        let answers = no_answers();
        answers.handles.store(HANDLE, MUTANT);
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
            call(&mut memory, FastCall::WaitForSingleObject, 0, &answers),
            Some(0)
        );
        assert_eq!(words(&mut memory), (0, THREADS[0]));
        assert_eq!(
            call(&mut memory, FastCall::WaitForSingleObject, 0, &answers),
            Some(0)
        );
        assert_eq!(words(&mut memory), (-1, THREADS[0]));
        assert_eq!(
            call(&mut memory, FastCall::WaitForSingleObject, 1, &answers),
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
        // Signaled synchronization event is acquired and reset without the kernel lock;
        // once unsignaled, a blocking wait falls back while a zero-timeout poll returns TIMEOUT.
        objects::initialize(
            &mut memory,
            MUTANT,
            objects::ObjectType::SynchronizationEvent,
            1,
        )
        .unwrap();
        assert_eq!(
            call(&mut memory, FastCall::WaitForSingleObject, 0, &answers),
            Some(0)
        );
        assert_eq!(objects::signal_state(&mut memory, MUTANT).unwrap(), 0);
        assert_eq!(
            call(&mut memory, FastCall::WaitForSingleObject, 0, &answers),
            None
        );
        const ZERO_TIMEOUT: u32 = 0x8100;
        memory.write_u64(ZERO_TIMEOUT, 0).unwrap();
        let mut poll = ThreadState::default();
        poll.gpr[13] = PCRS[0] as u64;
        poll.gpr[3] = HANDLE as u64;
        poll.gpr[6] = ZERO_TIMEOUT as u64;
        assert!(matches!(
            run(
                FastCall::WaitForSingleObject,
                0,
                &mut poll,
                &mut memory,
                &answers
            )
            .unwrap(),
            Some(FastExit::Continue)
        ));
        assert_eq!(poll.gpr[3], crate::hle::status::TIMEOUT as u64);

        // Semaphore wait and uncontended ReleaseSemaphore both run without the kernel lock.
        objects::initialize(&mut memory, MUTANT, objects::ObjectType::Semaphore, 0).unwrap();
        memory
            .write_u32(MUTANT + objects::SEMAPHORE_LIMIT, 2)
            .unwrap();
        let mut rel = ThreadState::default();
        rel.gpr[3..6].copy_from_slice(&[HANDLE as u64, 2, PREVIOUS_OUT as u64]);
        assert!(matches!(
            run(
                FastCall::ReleaseSemaphore,
                0,
                &mut rel,
                &mut memory,
                &answers
            )
            .unwrap(),
            Some(FastExit::Continue)
        ));
        assert_eq!(rel.gpr[3], crate::hle::status::SUCCESS as u64);
        assert_eq!(memory.read_u32(PREVIOUS_OUT).unwrap(), 0);
        assert_eq!(objects::signal_state(&mut memory, MUTANT).unwrap(), 2);
        assert_eq!(
            call(&mut memory, FastCall::WaitForSingleObject, 0, &answers),
            Some(0)
        );
        assert_eq!(objects::signal_state(&mut memory, MUTANT).unwrap(), 1);

        // Unsupported dispatcher objects (e.g. timers) still fall back to the kernel.
        objects::initialize(
            &mut memory,
            MUTANT,
            objects::ObjectType::SynchronizationTimer,
            1,
        )
        .unwrap();
        assert_eq!(
            call(&mut memory, FastCall::WaitForSingleObject, 0, &answers),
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

    #[test]
    fn a_signaled_object_with_a_waiter_is_left_to_the_kernel() {
        const OBJECT: u32 = 0x2000;
        const ZERO_TIMEOUT: u32 = 0x2100;
        const PCR: u32 = 0x3000;
        const HANDLE: u32 = crate::kernel::handles::FIRST_HANDLE + 4;
        let answers = no_answers();
        answers.handles.store(HANDLE, OBJECT);
        answers.contended.lock().unwrap().insert(OBJECT);
        let mut memory = GuestMemory::new();
        memory.map(0x1000, 0x4000).unwrap();
        let call = |memory: &mut GuestMemory, which: FastCall, arguments: [u32; 5]| {
            let mut state = ThreadState::default();
            state.gpr[13] = PCR as u64;
            for (index, argument) in arguments.into_iter().enumerate() {
                state.gpr[3 + index] = argument as u64;
            }
            let exit = run(which, 0, &mut state, memory, &answers).unwrap();
            exit.map(|_| state.gpr[3] as u32)
        };
        let poll_handle = [HANDLE, 0, 0, ZERO_TIMEOUT, 0];
        let poll_object = [OBJECT, 0, 0, 0, ZERO_TIMEOUT];
        for kind in [
            objects::ObjectType::SynchronizationEvent,
            objects::ObjectType::Semaphore,
        ] {
            objects::initialize(&mut memory, OBJECT, kind, 1).unwrap();
            // Another thread waits for this object and one more, so it stays signaled: a poll
            // takes it, which only the kernel may do here. It is not a timeout
            for (which, arguments) in [
                (FastCall::WaitForSingleObject, poll_handle),
                (FastCall::KeWaitForSingleObject, poll_object),
            ] {
                assert_eq!(call(&mut memory, which, arguments), None, "{kind:?}");
            }
            assert_eq!(objects::signal_state(&mut memory, OBJECT).unwrap(), 1);
            // Not signaled: a poll times out whoever waits
            objects::set_signal_state(&mut memory, OBJECT, 0).unwrap();
            assert_eq!(
                call(&mut memory, FastCall::WaitForSingleObject, poll_handle),
                Some(crate::hle::status::TIMEOUT)
            );
        }
        // Set through the kernel, the waiter not woken yet: a reset here would take its signal
        objects::initialize(
            &mut memory,
            OBJECT,
            objects::ObjectType::SynchronizationEvent,
            1,
        )
        .unwrap();
        for (which, argument) in [
            (FastCall::ClearEvent, HANDLE),
            (FastCall::KeResetEvent, OBJECT),
        ] {
            assert_eq!(call(&mut memory, which, [argument, 0, 0, 0, 0]), None);
            assert_eq!(objects::signal_state(&mut memory, OBJECT).unwrap(), 1);
        }
    }

    #[test]
    fn uncontended_events_and_zero_delays_match_kernel_and_defer_waiters() {
        const EVENT: u32 = 0x2000;
        const PREV_OUT: u32 = 0x2100;
        const INTERVAL: u32 = 0x2200;
        const CAPS_FAST: u32 = 0x2300;
        const CAPS_HLE: u32 = 0x2400;
        const HANDLE: u32 = crate::kernel::handles::FIRST_HANDLE + 4;

        let mut answers = no_answers();
        answers.handles.store(HANDLE, EVENT);
        answers.pads_connected[0] = true;
        let mut memory = GuestMemory::new();
        memory.map(0x1000, 0x3000).unwrap();
        objects::initialize(
            &mut memory,
            EVENT,
            objects::ObjectType::SynchronizationEvent,
            0,
        )
        .unwrap();

        // NtSetEvent on an uncontended event sets signal=1 and writes previous=0
        let mut state = ThreadState::default();
        state.gpr[3] = HANDLE as u64;
        state.gpr[4] = PREV_OUT as u64;
        assert!(matches!(
            run(FastCall::SetEvent, 0, &mut state, &mut memory, &answers).unwrap(),
            Some(FastExit::Continue)
        ));
        assert_eq!(state.gpr[3], crate::hle::status::SUCCESS as u64);
        assert_eq!(memory.read_u32(PREV_OUT).unwrap(), 0);
        assert_eq!(objects::signal_state(&mut memory, EVENT).unwrap(), 1);

        // KeSetEvent returns previous=1 when already signaled; KeResetEvent clears to 0
        state.gpr[3] = EVENT as u64;
        assert!(matches!(
            run(FastCall::KeSetEvent, 0, &mut state, &mut memory, &answers).unwrap(),
            Some(FastExit::Continue)
        ));
        assert_eq!(state.gpr[3], 1);
        state.gpr[3] = EVENT as u64;
        assert!(matches!(
            run(FastCall::KeResetEvent, 0, &mut state, &mut memory, &answers).unwrap(),
            Some(FastExit::Continue)
        ));
        assert_eq!(state.gpr[3], 1);
        assert_eq!(objects::signal_state(&mut memory, EVENT).unwrap(), 0);

        // Once contended (a thread waits on EVENT), SetEvent and KeSetEvent fall back to kernel
        answers.contended.lock().unwrap().insert(EVENT);
        state.gpr[3] = HANDLE as u64;
        state.gpr[4] = 0;
        assert!(
            run(FastCall::SetEvent, 0, &mut state, &mut memory, &answers)
                .unwrap()
                .is_none()
        );
        state.gpr[3] = EVENT as u64;
        assert!(
            run(FastCall::KeSetEvent, 0, &mut state, &mut memory, &answers)
                .unwrap()
                .is_none()
        );

        // Sleep(0) ends the quantum without kernel lock; non-zero or alertable delays fall back
        memory.write_u64(INTERVAL, 0).unwrap();
        state.gpr[3..6].copy_from_slice(&[1, 0, INTERVAL as u64]);
        assert!(matches!(
            run(
                FastCall::DelayExecution,
                0,
                &mut state,
                &mut memory,
                &answers
            )
            .unwrap(),
            Some(FastExit::EndQuantum)
        ));
        assert_eq!(state.gpr[3], crate::hle::status::SUCCESS as u64);
        state.gpr[4] = 1; // alertable
        assert!(run(
            FastCall::DelayExecution,
            0,
            &mut state,
            &mut memory,
            &answers
        )
        .unwrap()
        .is_none());
        state.gpr[4] = 0;
        memory.write_u64(INTERVAL, (-10_000i64) as u64).unwrap();
        assert!(run(
            FastCall::DelayExecution,
            0,
            &mut state,
            &mut memory,
            &answers
        )
        .unwrap()
        .is_none());

        // XamInputGetCapabilities fast path matches HLE byte-for-byte
        state.gpr[3..6].copy_from_slice(&[0, 0, CAPS_FAST as u64]);
        assert!(matches!(
            run(
                FastCall::InputGetCapabilities,
                0,
                &mut state,
                &mut memory,
                &answers
            )
            .unwrap(),
            Some(FastExit::Continue)
        ));
        assert_eq!(state.gpr[3], 0);
        let mut hle_state = ThreadState::default();
        hle_state.gpr[3..6].copy_from_slice(&[0, 0, CAPS_HLE as u64]);
        let mut data = Default::default();
        let mut kernel = Default::default();
        let image = Default::default();
        let outcome = crate::hle::find("xam.xex", "XamInputGetCapabilities").unwrap()(&mut Call {
            state: &mut hle_state,
            memory: &mut memory,
            data: &mut data,
            kernel: &mut kernel,
            image: &image,
        })
        .unwrap();
        assert!(matches!(outcome, Outcome::Return(0)));
        let (mut fast_bytes, mut hle_bytes) = ([0u8; 20], [0u8; 20]);
        memory.read(CAPS_FAST, &mut fast_bytes).unwrap();
        memory.read(CAPS_HLE, &mut hle_bytes).unwrap();
        assert_eq!(fast_bytes, hle_bytes);
    }
}
