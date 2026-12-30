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
//! notifications fall back to the kernel, which owns and consumes their queues. XUID queries
//! also use the kernel because a sign-in can change the profile during a worker run.

mod multiple;
mod spin;
mod sync;
mod xma_repeats;
pub(crate) use sync::mutant_report;
pub(crate) use xma_repeats::XmaRepeats;

use frey_gpu::fast_hash::FastMap as HashMap;
use std::sync::atomic::Ordering;

use frey_cpu::memory::{Memory, MemoryFault};
use frey_cpu::state::ThreadState;

use super::spin_trace::Action;
use super::System;
use crate::address_map::AddressMap;
use crate::hle::xam::{input, net};
use crate::hle::xboxkrnl::strings::{self, Conversion};
use crate::hle::{leave_section_uncontended, try_enter_section};
use crate::kernel::input::MAX_PADS;
use crate::kernel::layout::pcr;
use crate::kernel::notifications::Poll as NotifyPoll;
use crate::kernel::tls::{Tls, TlsSlots};
use crate::memory::GuestMemory;

/// Highest ordinal looked for in a module's exports (they are few and low)
const EXPORT_ORDINALS: u32 = 0x400;
thread_local! {
    /// Mutant waits and releases without the kernel's lock (`FastCall::WaitForSingleObject`); off with
    /// FREY_NO_FAST_MUTANTS=1
    static FAST_MUTANTS: bool = std::env::var("FREY_NO_FAST_MUTANTS").is_err();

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
    UserSigninState,
    UserCheckPrivilege,
    FixedQuery(u64),
    NuiStatus,
    NetworkAddress,
    LogonStatus,
    NotifyGetNext,
    OverlappedResult,
    TaskShouldExit,
    ContentDeviceState,
    PerformanceFrequency,
    QuerySystemTime,
    CurrentProcessType,
    TlsGetValue,
    WaitForMultiple(multiple::Api),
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
    InputGetState,
    InputSetState,
    InputGetCapabilities,
    MultiByteToUnicodeN,
    UnicodeToMultiByteN,
    /// A question about or an enable of one XMA context (`xma::XmaQuery`): under the
    /// contexts' own lock
    Xma(crate::hle::xboxkrnl::xma::XmaQuery),
}

impl FastCall {
    /// Only read-only replies may close an executed loop. Never infer a
    /// wait from repeated calls or from an unchanged output buffer.
    #[inline]
    pub(super) fn query_exit(
        self,
        memory: &GuestMemory,
        arg: u32,
        result: u64,
    ) -> Option<FastExit> {
        use crate::hle::xam::overlapped::{
            ERROR_IO_INCOMPLETE, ERROR_IO_PENDING, OVERLAPPED_RESULT,
        };
        let word = match self {
            Self::FixedQuery(value) if value == result => None,
            Self::Xma(query) => Some(query.dependency(memory, arg, result)?),
            Self::OverlappedResult if result == u64::from(ERROR_IO_INCOMPLETE) => {
                let address = arg.checked_add(OVERLAPPED_RESULT)?;
                if memory.checked_word(address)? != ERROR_IO_PENDING as u32 {
                    return None;
                }
                Some((address, ERROR_IO_PENDING as u32))
            }
            _ => return None,
        };
        Some(FastExit::Query(word))
    }

    pub(super) fn by_name(name: &str) -> Option<Self> {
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
            "XamUserGetSigninState" => Self::UserSigninState,
            "XamUserCheckPrivilege" => Self::UserCheckPrivilege,
            "XamUserGetDeviceContext" => Self::UserDeviceContext,
            "XamInputGetKeystroke" | "XamInputGetKeystrokeEx" => {
                Self::FixedQuery(input::ERROR_EMPTY as u64)
            }
            "XamVoiceIsActiveProcess"
            | "XamVoiceHeadsetPresent"
            | "NetDll_XNetGetBroadcastVersionStatus"
            | "NetDll_XNetGetEthernetLinkStatus" => Self::FixedQuery(0),
            "XamGetSystemVersion" => Self::FixedQuery(crate::hle::xam::SYSTEM_VERSION as u64),
            "NetDll_XNetGetConnectStatus" => Self::FixedQuery(net::XNET_CONNECT_STATUS_LOST),
            "XamNuiCameraElevationGetAngle"
            | "XamNuiCameraElevationSetAngle"
            | "XamNuiCameraElevationStopMovement"
            | "XamNuiCameraRememberFloor"
            | "XamNuiCameraTiltGetStatus"
            | "XamNuiCameraTiltReportStatus"
            | "XamNuiCameraTiltSetCallback"
            | "XamNuiIdentityGetSessionId"
            | "XamUserNuiEnableBiometric"
            | "XamUserNuiGetEnrollmentIndex"
            | "XamUserNuiGetUserIndex" => Self::FixedQuery(input::NO_DEVICE_HRESULT),
            "XamNuiGetDeviceStatus" => Self::NuiStatus,
            "NetDll_XNetGetTitleXnAddr" | "NetDll_XNetGetDebugXnAddr" => Self::NetworkAddress,
            "NetDll_XnpLogonGetStatus" => Self::LogonStatus,
            "XamTaskShouldExit" => Self::TaskShouldExit,
            "XamContentGetDeviceState" => Self::ContentDeviceState,
            "VdQueryVideoFlags" => Self::FixedQuery(crate::kernel::video::video_flags().into()),
            "VdIsHSIOTrainingSucceeded" => Self::FixedQuery(1),
            "XamGetOverlappedResult" => Self::OverlappedResult,
            "XNotifyGetNext" => Self::NotifyGetNext,
            "KeQueryPerformanceFrequency" => Self::PerformanceFrequency,
            "KeQuerySystemTime" => Self::QuerySystemTime,
            "KeGetCurrentProcessType" => Self::CurrentProcessType,
            "KeTlsGetValue" => Self::TlsGetValue,
            "NtWaitForMultipleObjectsEx" => Self::WaitForMultiple(multiple::Api::Nt),
            "KeWaitForMultipleObjects" => Self::WaitForMultiple(multiple::Api::Ke),
            "NetDll_WSAWaitForMultipleEvents" => Self::WaitForMultiple(multiple::Api::Wsa),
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
            "XamInputGetState" => Self::InputGetState,
            "XamInputSetState" => Self::InputSetState,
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
    /// XNotifyGetNext returned false on an empty listener. Revalidate before parking.
    NotifyEmpty {
        event: u32,
        wanted: u32,
    },
    /// Successful handle wait with an explicitly zero timeout.
    Acquired {
        timeout: u32,
    },
    /// Zero wait on a handle that found it clear
    Missed {
        timeout: u32,
    },
    /// Wait on several handles that took the first one of the list at `list`
    AcquiredFirst {
        handle: u32,
        list: u32,
    },
    /// Last release of an uncontended mutant, without an output pointer.
    Released,
    Query(Option<(u32, u32)>),
    Yield {
        interval: u32,
        delay: bool,
    },
    EndQuantum,
}

/// The fast calls of a run: by call site, with the import's slot. Workers count calls in
/// private vectors, merged once they join; shared atomic counters would make workers trade
/// cache lines on the same hot critical-section import hundreds of thousands of times/sec.
pub(super) struct FastCalls {
    spin: spin::Signals,
    /// Stable across refreshes, unique to this profiled worker session.
    xma_session: Option<std::sync::Arc<()>>,
    sites: AddressMap<(FastCall, usize)>,
    slots: usize,
    tls: TlsSlots,
    clock: crate::kernel::time::ClockView,
    /// Exports of the modules loaded when the run began, by (handle, ordinal): Forza Horizon 2
    /// asks for one on every look for a video frame, tens of thousands of times a second
    exports: HashMap<(u32, u32), u32>,
    /// Connection snapshot and live reports. No guest wait on controller I/O.
    pads: std::sync::Arc<[crate::kernel::input::Pad; MAX_PADS]>,
    pads_connected: [bool; MAX_PADS],
    signin: crate::kernel::profiles::SigninMask,
    /// Shared lock-free/queued host audio output sink (for XAudioSubmitRenderDriverFrame)
    audio_output: std::sync::Arc<crate::kernel::audio::AudioOutput>,
    notifications: crate::kernel::notifications::Pending,
    cancelled_tasks: crate::kernel::tasks::CancelledTasks,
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
            spin: Default::default(),
            xma_session: super::profile_hints().then(|| std::sync::Arc::new(())),
            sites: AddressMap::default(),
            slots: 0,
            tls: system.kernel.tls.allocation_view(),
            clock: system.kernel.clock.view(),
            exports: HashMap::default(),
            pads: system.kernel.input.pads.clone(),
            signin: system.kernel.profiles.signin_view(),
            pads_connected: [false; MAX_PADS],
            audio_output: system.kernel.audio.output.clone(),
            notifications: system.kernel.notifications.pending(),
            cancelled_tasks: system.kernel.cancelled_tasks.clone(),
            handles: system.kernel.handles.live(),
            modules_loaded: usize::MAX,
            tracing_imports: !system.trace.imports_enabled(),
            contended: system.kernel.scheduler.contended.clone(),
        };
        fast.refresh(system);
        fast
    }

    /// Updates snapshots before a worker run. Call-site and export tables are rebuilt
    /// only when their sources change. Controller connections refresh each run.
    pub(super) fn refresh(&mut self, system: &System) {
        let tracing = system.trace.imports_enabled();
        if self.slots != system.imports.len() || self.tracing_imports != tracing {
            self.sites = AddressMap::default();
            if !tracing {
                for (&site, &slot) in system.import_by_site.iter() {
                    // The scheduler owns admission and retries for paced imports.
                    if system.imports[slot].input_poll.is_some() {
                        continue;
                    }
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
        self.pads_connected = system.kernel.input.connected;
        self.pads.clone_from(&system.kernel.input.pads);
    }

    pub(super) fn at(&self, site: u32) -> Option<FastCall> {
        self.sites.get(&site).map(|&(call, _)| call)
    }

    /// A duplicate may keep the listener alive after the polled handle closes.
    pub(super) fn notify_empty(&self, handle: u32, event: u32, wanted: u32) -> bool {
        self.notifications.poll(event, wanted) == NotifyPoll::Empty
            && self.object_for_poll(handle) == Some(event)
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
        time: &super::parallel::WorkerTime,
    ) -> Option<Result<FastExit, MemoryFault>> {
        let &(call, slot) = self.sites.get(&call_site)?;
        let done = run_with_kthread(call, call_site, kthread, state, memory, self).transpose()?;
        // This import ends a quantum only when the same sc must be retried.
        // Releases cannot distinguish contention from recursive acquisition.
        if matches!(call, FastCall::AcquireSpinLockAtRaisedIrql) && done.is_ok() {
            use std::sync::atomic::Ordering::Relaxed;
            time.raised_spin_attempts.fetch_add(1, Relaxed);
            if matches!(done, Ok(FastExit::EndQuantum)) {
                time.raised_spin_retries.fetch_add(1, Relaxed);
                let (lock, owner, _) = CONTENDED.with(std::cell::Cell::get);
                if let Some(timeout) = super::parallel::peer_lock_timeout(owner) {
                    self.spin.wait(memory, lock, owner, timeout);
                }
            }
        }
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
pub(super) fn run(
    call: FastCall,
    call_site: u32,
    state: &mut ThreadState,
    memory: &mut GuestMemory,
    answers: &FastCalls,
) -> Result<Option<FastExit>, MemoryFault> {
    run_with_kthread(call, call_site, None, state, memory, answers)
}

/// Controller calls use the worker snapshot directly. In particular a
/// disconnected slot needs neither the general kernel dispatch frame nor
/// any access to the caller's buffer. Keep the same path for unit tests.
#[inline]
fn run_with_kthread(
    call: FastCall,
    call_site: u32,
    kthread: Option<u32>,
    state: &mut ThreadState,
    memory: &mut GuestMemory,
    answers: &FastCalls,
) -> Result<Option<FastExit>, MemoryFault> {
    if !matches!(
        call,
        FastCall::InputGetState | FastCall::InputSetState | FastCall::InputGetCapabilities
    ) {
        return dispatch_kernel_call(call, call_site, kthread, state, memory, answers);
    }
    let user = state.gpr[3] as u32 as usize;
    if !answers.pads_connected.get(user).copied().unwrap_or(false) {
        state.gpr[3] = input::ERROR_DEVICE_NOT_CONNECTED;
        return Ok(Some(FastExit::Continue));
    }
    let address = state.gpr[5] as u32;
    match call {
        FastCall::InputGetState => {
            memory.write_u128(address, u128::from_be_bytes(answers.pads[user].state()))?
        }
        FastCall::InputSetState => answers.pads[user].request_motors(memory.read_u32(address)?),
        _ => input::write_capabilities(memory, address)?,
    }
    state.gpr[3] = input::ERROR_SUCCESS;
    Ok(Some(FastExit::Continue))
}

fn dispatch_kernel_call(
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
            release_spin_lock(state, memory, argument(0) as u32)?;
            answers.spin.release(memory, argument(0) as u32);
            0
        }
        FastCall::ReleaseSpinLock => {
            let irql = argument(1);
            release_spin_lock(state, memory, argument(0) as u32)?;
            answers.spin.release(memory, argument(0) as u32);
            swap_irql(state, memory, irql)?;
            0
        }
        FastCall::YieldExecution => {
            state.gpr[3] = crate::hle::status::SUCCESS as u64;
            return Ok(Some(FastExit::Yield {
                interval: 0,
                delay: false,
            }));
        }
        FastCall::UserSigninState => answers.signin.state(argument(0) as u32).into(),
        FastCall::UserCheckPrivilege => crate::hle::xam::check_local_privilege(
            memory,
            answers.signin.state(argument(0) as u32),
            argument(2) as u32,
        )?,
        // No headset or voice exists here: the answer never changes
        FastCall::UserDeviceContext => {
            let out = argument(2) as u32;
            if out != 0 {
                memory.write_u32(out, 0)?;
            }
            0
        }
        FastCall::FixedQuery(value) => {
            state.gpr[3] = value;
            return Ok(Some(FastExit::Query(None)));
        }
        FastCall::NuiStatus => {
            input::clear_nui_status(memory, argument(0) as u32)?;
            0
        }
        FastCall::NetworkAddress => net::offline_address(memory, argument(1) as u32)?,
        FastCall::LogonStatus => {
            net::clear_logon_status(memory, argument(1) as u32)?;
            0
        }
        FastCall::TaskShouldExit => {
            // Call::current_thread reads the live PCR. Let the kernel handle
            // an inaccessible PCR, including its fallback to the PCR address.
            let pcr_word = (state.gpr[13] as u32).wrapping_add(pcr::CURRENT_THREAD);
            let Some(thread) = memory.checked_word(pcr_word) else {
                return Ok(None);
            };
            let cancelled = answers.cancelled_tasks.contains(&thread);
            state.gpr[3] = cancelled as u64;
            return Ok(Some(FastExit::Continue));
        }
        FastCall::ContentDeviceState => {
            // Asynchronous requests must complete their overlap and signal its event.
            if argument(1) as u32 != 0 {
                return Ok(None);
            }
            state.gpr[3] = crate::hle::xam::device_state(argument(0) as u32);
            return Ok(Some(FastExit::Continue));
        }
        FastCall::OverlappedResult => {
            use crate::hle::xam::overlapped::{
                ERROR_IO_INCOMPLETE, ERROR_IO_PENDING, OVERLAPPED_RESULT,
            };
            // Only a pending operation leaves the output untouched. Completion
            // and non-RAM accesses keep the kernel's ordering and fault handling.
            let Some(address) = (argument(0) as u32).checked_add(OVERLAPPED_RESULT) else {
                return Ok(None);
            };
            let value = ERROR_IO_PENDING as u32;
            if memory.checked_word(address) != Some(value) {
                return Ok(None);
            }
            state.gpr[3] = ERROR_IO_INCOMPLETE.into();
            return Ok(Some(FastExit::Query(Some((address, value)))));
        }
        FastCall::NotifyGetNext => {
            let handle = argument(0) as u32;
            let wanted = argument(1) as u32;
            let exit = match answers.object_for_poll(handle) {
                Some(event) => match answers.notifications.poll(event, wanted) {
                    NotifyPoll::Empty => FastExit::NotifyEmpty { event, wanted },
                    NotifyPoll::NoMatch => FastExit::Continue,
                    NotifyPoll::NeedsKernel => return Ok(None),
                },
                None if !answers.notifications.any() => FastExit::Continue,
                None => return Ok(None),
            };
            state.gpr[3] = 0;
            return Ok(Some(exit));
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
            crate::hle::status::SUCCESS as u64
        }
        FastCall::WaitForMultiple(api) => {
            if !FAST_MUTANTS.with(|on| *on) {
                return Ok(None);
            }
            let Some(status) = multiple::WaitList::answer(api, kthread, state, memory, answers)?
            else {
                return Ok(None);
            };
            let list = argument(1) as u32;
            state.gpr[3] = status.into();
            let first = (api == multiple::Api::Nt && status == crate::hle::status::WAIT_0)
                .then(|| memory.checked_word(list))
                .flatten();
            return Ok(Some(match first {
                Some(handle) => FastExit::AcquiredFirst { handle, list },
                None => FastExit::Continue,
            }));
        }
        FastCall::WaitForSingleObject
        | FastCall::KeWaitForSingleObject
        | FastCall::ReleaseMutant
            if !FAST_MUTANTS.with(|on| *on) =>
        {
            return Ok(None);
        }
        FastCall::WaitForSingleObject | FastCall::KeWaitForSingleObject => {
            let Some((status, poll)) = answers.wait(call, kthread, state, memory)? else {
                return Ok(None);
            };
            if poll && status == 0 {
                state.gpr[3] = status;
                return Ok(Some(FastExit::Acquired {
                    timeout: state.gpr[6] as u32,
                }));
            }
            if poll && status == u64::from(crate::hle::status::TIMEOUT) {
                state.gpr[3] = status;
                return Ok(Some(FastExit::Missed {
                    timeout: state.gpr[6] as u32,
                }));
            }
            status
        }
        FastCall::ReleaseMutant => {
            let handle = argument(0) as u32;
            let Some(previous) = answers.release_mutant(handle, kthread, state, memory)? else {
                return Ok(None);
            };
            if previous == 0 && argument(1) as u32 == 0 {
                state.gpr[3] = crate::hle::status::SUCCESS as u64;
                return Ok(Some(FastExit::Released));
            }
            sync::report_previous(memory, argument(1) as u32, previous)?
        }
        FastCall::ReleaseSemaphore => {
            let (handle, count) = (argument(0) as u32, argument(1) as i32);
            let Some(previous) = answers.release_semaphore(handle, count, memory)? else {
                return Ok(None);
            };
            sync::report_previous(memory, argument(2) as u32, previous)?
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
            crate::kernel::sync_stats::fast_delay(interval == 0, state.lr as u32);
            return Ok(Some(FastExit::Yield {
                interval,
                delay: true,
            }));
        }
        FastCall::SetEvent
        | FastCall::ClearEvent
        | FastCall::KeSetEvent
        | FastCall::KeResetEvent => {
            let Some(status) =
                answers.event(call, argument(0) as u32, argument(1) as u32, memory)?
            else {
                return Ok(None);
            };
            status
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
            use crate::hle::xboxkrnl::xma::{self, XmaQuery};
            let context = argument(0) as u32;
            if query == XmaQuery::Disable {
                // Even a disable that falls back can finish queued decoding.
                if let Some(session) = &answers.xma_session {
                    xma_repeats::record(session, context, query, 0, &FastExit::Continue);
                }
                if !xma::try_disable(memory, context, argument(1) as u32 != 0)? {
                    return Ok(None);
                }
                state.gpr[3] = 0;
                return Ok(Some(FastExit::Continue));
            }
            let result = xma::answer(memory, query, context)?.into();
            state.gpr[3] = result;
            let exit = call
                .query_exit(memory, context, result)
                .unwrap_or(FastExit::Continue);
            if let Some(session) = &answers.xma_session {
                xma_repeats::record(session, context, query, result, &exit);
            }
            return Ok(Some(exit));
        }
        FastCall::InputGetState | FastCall::InputSetState | FastCall::InputGetCapabilities => {
            unreachable!("controller calls are handled before kernel dispatch")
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

/// The journal must never attribute a previous quantum's failure to another thread.
pub(super) fn clear_contended_spin_lock() {
    CONTENDED.with(|last| last.set((0, 0, 0)));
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
    let lr = state.lr as u32;
    // A busy RAM lock needs only an acquire load. Do not enter the DMA
    // and reservation write paths until there is a free word to claim.
    // Always use the original atomic operation for special mappings.
    let owner = if let Some(owner) = memory.checked_word(lock).filter(|v| *v != 0) {
        owner
    } else if memory.compare_exchange(lock, 4, 0, thread as u64)? {
        super::spin_trace::event(memory, lock, thread, Action::Took, lr);
        return Ok(true);
    } else {
        memory.read_u32(lock)?
    };
    if owner != thread {
        super::spin_trace::failed(lock);
        CONTENDED.with(|last| last.set((lock, owner, thread)));
        return Ok(false);
    }
    super::spin_trace::event(memory, lock, thread, Action::TookAgain, lr);
    Ok(true)
}

/// Releases spin lock `lock`: the guarded stores before are seen first
pub fn release_spin_lock(
    state: &ThreadState,
    memory: &mut GuestMemory,
    lock: u32,
) -> Result<(), MemoryFault> {
    if super::spin_trace::target() == Some(lock) {
        let thread = current_thread(None, state, memory)?;
        super::spin_trace::event(memory, lock, thread, Action::Releases, state.lr as u32);
    }
    std::sync::atomic::fence(Ordering::Release);
    memory.write_u32(lock, 0)
}

#[cfg(test)]
mod tests {
    use super::sync::MutantOutcome;
    use super::*;
    use crate::hle::{Call, Outcome};
    use crate::kernel::objects::{self, header, MUTANT_OWNER};

    /// Fast calls of a run with no call sites and empty kernel tables
    fn no_answers() -> FastCalls {
        FastCalls {
            spin: Default::default(),
            xma_session: None,
            sites: Default::default(),
            slots: 0,
            tls: Default::default(),
            clock: Default::default(),
            exports: HashMap::default(),
            pads: Default::default(),
            signin: Default::default(),
            pads_connected: [false; MAX_PADS],
            audio_output: Default::default(),
            notifications: Default::default(),
            cancelled_tasks: Default::default(),
            handles: Default::default(),
            modules_loaded: 0,
            tracing_imports: false,
            contended: Default::default(),
        }
    }

    #[test]
    fn a_notification_posted_during_a_worker_run_is_visible_immediately() {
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
        let answers = FastCalls::new(&system);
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
        state.gpr[4] = XN_SYS_SIGNINCHANGED.into();
        system.memory.write_u32(ID_OUT, u32::MAX).unwrap();
        system.memory.write_u32(PARAMETER_OUT, u32::MAX).unwrap();
        assert!(matches!(
            run(
                FastCall::NotifyGetNext,
                0,
                &mut state,
                &mut system.memory,
                &answers
            )
            .unwrap(),
            Some(FastExit::NotifyEmpty {
                event: EVENT,
                wanted: XN_SYS_SIGNINCHANGED,
            }),
        ));
        assert_eq!(state.gpr[3], 0);
        assert_eq!(system.memory.read_u32(ID_OUT).unwrap(), u32::MAX);
        assert_eq!(system.memory.read_u32(PARAMETER_OUT).unwrap(), u32::MAX);
        assert!(answers.notify_empty(handle, EVENT, XN_SYS_SIGNINCHANGED));

        // A title may poll as soon as the event is signalled, in this same run.
        system
            .kernel
            .notifications
            .post(&mut system.memory, XN_SYS_SIGNINCHANGED, 1)
            .unwrap();
        assert!(!answers.notify_empty(handle, EVENT, XN_SYS_SIGNINCHANGED));
        assert!(!answers.notify_empty(handle, EVENT, 0));
        prepare(&mut state);
        state.gpr[4] = crate::kernel::notifications::XN_SYS_UI.into();
        assert!(matches!(
            run(
                FastCall::NotifyGetNext,
                0,
                &mut state,
                &mut system.memory,
                &answers
            )
            .unwrap(),
            Some(FastExit::Continue)
        ));
        assert_eq!(state.gpr[3], 0);
        assert_eq!(objects::signal_state(&mut system.memory, EVENT).unwrap(), 1);
        assert!(!answers.notify_empty(handle, EVENT, crate::kernel::notifications::XN_SYS_UI));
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

        // The same workers can answer empty polls again after the last pop.
        assert_eq!(objects::signal_state(&mut system.memory, EVENT).unwrap(), 0);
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
            Some(FastExit::NotifyEmpty {
                event: EVENT,
                wanted: 0,
            }),
        ));
        assert_eq!(state.gpr[3], 0);
        assert!(answers.notify_empty(handle, EVENT, 0));
    }

    #[test]
    fn only_a_live_handle_to_the_same_registered_listener_can_park() {
        const EVENT: u32 = 0x2000;
        const OTHER: u32 = 0x3000;
        let mut system = crate::system::audit_deep::empty_system();
        let handle = system.kernel.handles.insert(EVENT);
        let duplicate = system.kernel.handles.insert(EVENT);
        let other = system.kernel.handles.insert(OTHER);
        let answers = FastCalls::new(&system);
        let poll = |handle: u32, memory: &mut GuestMemory| {
            let mut state = ThreadState::default();
            state.gpr[3] = handle.into();
            let result = run(FastCall::NotifyGetNext, 0, &mut state, memory, &answers).unwrap();
            assert_eq!(state.gpr[3], 0);
            result
        };
        assert!(matches!(
            poll(handle, &mut system.memory),
            Some(FastExit::Continue)
        ));
        assert!(!answers.notify_empty(handle, EVENT, 0));
        system
            .kernel
            .notifications
            .insert_listener(EVENT, Default::default());
        assert!(!answers.notify_empty(other, EVENT, 0));
        assert!(system.kernel.handles.close(handle));
        assert!(matches!(
            poll(handle, &mut system.memory),
            Some(FastExit::Continue)
        ));
        assert!(!answers.notify_empty(handle, EVENT, 0));
        assert!(answers.notify_empty(duplicate, EVENT, 0));
        system.kernel.notifications.remove_listener(EVENT);
        assert!(!answers.notify_empty(duplicate, EVENT, 0));
    }

    #[test]
    fn signin_changes_the_xuid_within_the_same_worker_run() {
        use crate::kernel::profiles::Profile;
        use crate::loader::Import;
        use crate::system::{audit_deep::import_test_system, AfterCall};

        const SITE: u32 = 0x1000;
        const XUID_OUT: u32 = 0x2000;
        let (mut system, mut state) = import_test_system();
        system.memory.map(XUID_OUT, 0x1000).unwrap();
        system.kernel.modules.new_thunks.push((
            SITE,
            Import {
                library: "xam.xex".into(),
                name: Some("XamUserGetXUID"),
                ordinal: 0,
            },
        ));
        system.bind_module_thunks();
        system
            .kernel
            .profiles
            .set_user(0, Some(Profile::local("First")));
        let answers = FastCalls::new(&system);
        let mut counts = Vec::new();
        answers.reset_counts(&mut counts);
        let mut read_xuid = |system: &mut System| {
            state.gpr[3..6].copy_from_slice(&[0, 0, XUID_OUT as u64]);
            match answers.run(
                SITE,
                None,
                &mut state,
                &mut system.memory,
                &mut counts,
                &Default::default(),
            ) {
                Some(result) => assert!(matches!(result, Ok(FastExit::Continue))),
                None => assert!(matches!(
                    system.call_import(0, &mut state, SITE),
                    AfterCall::Continue
                )),
            }
            assert_eq!(state.gpr[3], 0);
            system.memory.read_u64(XUID_OUT).unwrap()
        };
        assert_eq!(read_xuid(&mut system), Profile::local("First").xuid);
        system.kernel.profiles.prompt_open = true;
        {
            let mut signin = system.kernel.profiles.signin.lock().unwrap();
            let id = signin.open();
            signin.answer(id, Some("Next".into()));
        }
        system.kernel.service_signin(&mut system.memory).unwrap();
        assert_eq!(read_xuid(&mut system), Profile::local("Next").xuid);
    }

    #[test]
    fn live_handles_observe_repoint_and_close() {
        const FIRST_OBJECT: u32 = 0x2000;
        const NEXT_OBJECT: u32 = 0x3000;
        let mut system = crate::system::audit_deep::empty_system();
        let handle = system.kernel.handles.insert(FIRST_OBJECT);
        let mut answers = FastCalls::new(&system);
        assert_eq!(answers.live_object(handle).ok(), Some(FIRST_OBJECT));

        assert!(system.kernel.handles.repoint(FIRST_OBJECT, NEXT_OBJECT));
        let added = system.kernel.handles.insert(NEXT_OBJECT);
        // Newly opened and repointed handles are immediately visible via LiveHandles.
        assert_eq!(answers.live_object(handle).ok(), Some(NEXT_OBJECT));
        assert_eq!(answers.live_object(added).ok(), Some(NEXT_OBJECT));

        assert!(system.kernel.handles.close(added));
        // Closing `added` marks `added` as HandleClosed while preserving unrelated open `handle`.
        assert!(matches!(
            answers.live_object(added),
            Err(MutantOutcome::HandleClosed)
        ));
        assert_eq!(answers.live_object(handle).ok(), Some(NEXT_OBJECT));
        answers.refresh(&system);
        assert_eq!(answers.live_object(added).ok(), None);
        assert_eq!(answers.live_object(handle).ok(), Some(NEXT_OBJECT));
    }

    #[test]
    fn constant_queries_match_hle_without_accessing_guest_memory() {
        let answers = no_answers();
        for name in [
            "KeQueryPerformanceFrequency",
            "KeGetCurrentProcessType",
            "VdQueryVideoFlags",
            "VdIsHSIOTrainingSucceeded",
        ] {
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
            if matches!(FastCall::by_name(name), Some(FastCall::FixedQuery(_))) {
                assert!(matches!(exit, Some(FastExit::Query(None))), "{name}");
            } else {
                assert!(matches!(exit, Some(FastExit::Continue)), "{name}");
            }
            assert_eq!(state.gpr, expected.gpr, "{name}");
            assert_eq!(state.pc, expected.pc, "{name}");
            assert_eq!(state.lr, expected.lr, "{name}");
            assert_eq!(state.cr, expected.cr, "{name}");
        }
    }

    fn xam_result(system: &mut System, state: &mut ThreadState, name: &str) -> u64 {
        let outcome = crate::hle::find("xam.xex", name).unwrap()(&mut Call {
            state,
            memory: &mut system.memory,
            data: &mut system.data,
            kernel: &mut system.kernel,
            image: &system.image,
        })
        .unwrap();
        let Outcome::Return(value) = outcome else {
            panic!("{name} did not return")
        };
        value
    }

    #[test]
    fn privilege_uses_the_live_signin_mask_and_each_callers_buffer() {
        use crate::kernel::profiles::Profile;
        let mut system = crate::system::audit_deep::empty_system();
        let name = "XamUserCheckPrivilege";
        let call = FastCall::by_name(name).unwrap();
        let answers = FastCalls::new(&system);
        system.memory.map(0x2000, 4096).unwrap();
        for signed in [false, true, false] {
            system
                .kernel
                .profiles
                .set_user(2, signed.then(|| Profile::local("Peer")));
            for user in [2, 4, u32::MAX] {
                let mut s = ThreadState::default();
                s.gpr[3..6].copy_from_slice(&[user.into(), 7, 0x2000]);
                let mut expected = s.clone();
                expected.gpr[5] = 0x2004;
                system.memory.write_u64(0x2000, u64::MAX).unwrap();
                let result = xam_result(&mut system, &mut expected, name);
                let exit = run(call, 0, &mut s, &mut system.memory, &answers).unwrap();
                assert!(matches!(exit, Some(FastExit::Continue)));
                assert_eq!(s.gpr[3], result);
                let value = if signed && user == 2 { 0 } else { u32::MAX };
                assert_eq!(system.memory.read_u32(0x2000).unwrap(), value);
                assert_eq!(system.memory.read_u32(0x2004).unwrap(), value);
                s.gpr[3] = user.into();
                s.gpr[5] = 0x4000;
                assert_eq!(
                    run(call, 0, &mut s, &mut system.memory, &answers).is_err(),
                    signed && user == 2
                );
            }
        }
    }

    #[test]
    fn signin_answers_change_inside_one_worker_run() {
        use crate::kernel::profiles::Profile;
        let mut system = crate::system::audit_deep::empty_system();
        let name = "XamUserGetSigninState";
        let call = FastCall::by_name(name).unwrap();
        let answers = FastCalls::new(&system);
        for step in 0..5 {
            match step {
                1 => system.kernel.profiles.set_user(0, None),
                2 => {
                    system.kernel.profiles.prompt_open = true;
                    {
                        let mut ui = system.kernel.profiles.signin.lock().unwrap();
                        let id = ui.open();
                        ui.answer(id, Some("Player".into()));
                    }
                    system.kernel.service_signin(&mut system.memory).unwrap();
                    assert_eq!(system.kernel.profiles.signin_state(0), 1);
                }
                3 => system
                    .kernel
                    .profiles
                    .set_user(3, Some(Profile::local("Peer"))),
                4 => system.kernel.profiles.set_user(3, None),
                _ => {}
            }
            for user in [0, 1, 2, 3, 4, 32, u32::MAX as u64, 1u64 << 32] {
                let mut state = ThreadState::default();
                state.gpr[3] = user;
                let mut expected = state.clone();
                expected.gpr[3] = xam_result(&mut system, &mut expected, name);
                let exit = run(call, 0, &mut state, &mut system.memory, &answers).unwrap();
                assert!(matches!(exit, Some(FastExit::Continue)));
                assert_eq!(state.gpr, expected.gpr);
            }
        }
    }

    #[test]
    fn fixed_device_queries_match_xam_and_leave_dynamic_services_alone() {
        let mut system = crate::system::audit_deep::empty_system();
        let answers = FastCalls::new(&system);
        for &(name, _) in crate::hle::xam::FUNCTIONS {
            if !matches!(
                name,
                "XamVoiceIsActiveProcess"
                    | "XamInputGetKeystroke"
                    | "XamInputGetKeystrokeEx"
                    | "XamGetSystemVersion"
                    | "XamVoiceHeadsetPresent"
                    | "NetDll_XNetGetBroadcastVersionStatus"
                    | "NetDll_XNetGetEthernetLinkStatus"
                    | "NetDll_XNetGetConnectStatus"
            ) && !(name.starts_with("XamNuiCamera")
                || name.starts_with("XamUserNui")
                || name == "XamNuiIdentityGetSessionId")
            {
                continue;
            }
            let mut state = ThreadState::default();
            state.gpr.fill(u64::MAX);
            let mut expected = state.clone();
            expected.gpr[3] = xam_result(&mut system, &mut expected, name);
            let exit = run(
                FastCall::by_name(name).unwrap(),
                0,
                &mut state,
                &mut system.memory,
                &answers,
            )
            .unwrap();
            if matches!(FastCall::by_name(name), Some(FastCall::FixedQuery(_))) {
                assert!(matches!(exit, Some(FastExit::Query(None))), "{name}");
            } else {
                assert!(matches!(exit, Some(FastExit::Continue)), "{name}");
            }
            assert_eq!(state.gpr, expected.gpr, "{name}");
        }
        for name in [
            "NetDll_WSAGetLastError",
            "NetDll_XHttpStartup",
            "XamNuiUnknown",
        ] {
            assert!(FastCall::by_name(name).is_none(), "{name}");
        }
    }

    #[test]
    fn offline_status_writes_match_xam_including_null_and_faulting_pointers() {
        const PAGE: u32 = 0x2000;
        let mut system = crate::system::audit_deep::empty_system();
        system.memory.map(PAGE, 4096).unwrap();
        let answers = FastCalls::new(&system);
        for (name, arg) in [
            ("XamNuiGetDeviceStatus", 3),
            ("NetDll_XNetGetTitleXnAddr", 4),
            ("NetDll_XNetGetDebugXnAddr", 4),
            ("NetDll_XnpLogonGetStatus", 4),
        ] {
            let call = FastCall::by_name(name).unwrap();
            let mut state = ThreadState::default();
            state.gpr[arg] = (1u64 << 32) | u64::from(PAGE + 4);
            let mut expected = state.clone();
            system.memory.write_bytes(PAGE, &[0x55; 48]).unwrap();
            let value = xam_result(&mut system, &mut expected, name);
            let mut bytes = [0; 48];
            system.memory.read(PAGE, &mut bytes).unwrap();
            system.memory.write_bytes(PAGE, &[0x55; 48]).unwrap();
            let exit = run(call, 0, &mut state, &mut system.memory, &answers).unwrap();
            assert!(matches!(exit, Some(FastExit::Continue)), "{name}");
            assert_eq!(state.gpr[3], value);
            let mut actual = [0; 48];
            system.memory.read(PAGE, &mut actual).unwrap();
            assert_eq!(actual, bytes, "{name}");
            state.gpr[arg] = 0x4000;
            assert!(run(call, 0, &mut state, &mut system.memory, &answers).is_err());
            state.gpr[arg] = 0;
            let result = run(call, 0, &mut state, &mut system.memory, &answers);
            assert_eq!(result.is_err(), name == "XamNuiGetDeviceStatus", "{name}");
        }
    }

    #[test]
    fn input_connection_answers_match_xam_without_touching_guest_pointers() {
        let mut system = crate::system::audit_deep::empty_system();
        let mut answers = FastCalls::new(&system);
        // No memory is mapped. Reuse the worker session across disconnect and reconnect.
        for connected in [true, false, true] {
            system.kernel.input.connected[0] = connected;
            answers.refresh(&system);
            for name in ["XamInputGetState", "XamInputSetState"] {
                for user in [0, 1, MAX_PADS as u64, u32::MAX as u64, 1_u64 << 32] {
                    if connected && user as u32 == 0 {
                        continue;
                    }
                    let mut state = ThreadState::default();
                    state.gpr[3..6].copy_from_slice(&[user, 7, 0xDEAD_0000]);
                    let mut expected = state.clone();
                    expected.gpr[3] = xam_result(&mut system, &mut expected, name);
                    let exit = run(
                        FastCall::by_name(name).unwrap(),
                        0,
                        &mut state,
                        &mut system.memory,
                        &answers,
                    )
                    .unwrap();
                    assert!(matches!(exit, Some(FastExit::Continue)));
                    assert_eq!(state.gpr, expected.gpr, "{name} user={user:#x}");
                }
            }
        }
    }

    #[test]
    fn unpaced_get_state_reads_live_input_and_counts_once() {
        use crate::kernel::input::{button, Controls};

        const SITE: u32 = 0x1000;
        const OUT: u32 = 0x2000;
        let mut system = crate::system::audit_deep::empty_system();
        system.memory.map(OUT, 4096).unwrap();
        let name = "XamInputGetState";
        system.import_by_site.insert(SITE, 0);
        let import = crate::loader::Import {
            library: "xam.xex".into(),
            ordinal: 0x0191,
            name: Some(name),
        };
        let mut slot = crate::system::ImportSlot::bind(import);
        slot.input_poll = None;
        system.imports.push(slot);
        let answers = FastCalls::new(&system);
        assert!(answers.has(SITE));
        let mut counts = [0];
        for (packet, buttons) in [(1, button::A), (2, 0)] {
            system.kernel.input.pads[0].apply(Controls {
                buttons,
                ..Default::default()
            });
            let mut state = ThreadState::default();
            state.gpr[3..6].copy_from_slice(&[1_u64 << 32, 0, OUT as u64]);
            assert!(answers
                .run(
                    SITE,
                    None,
                    &mut state,
                    &mut system.memory,
                    &mut counts,
                    &Default::default()
                )
                .is_some());
            assert_eq!(counts[0] as u32, packet);
            assert_eq!(state.gpr[3], 0);
            assert_eq!(system.memory.read_u32(OUT).unwrap(), packet);
            assert_eq!(system.memory.read_u16(OUT + 4).unwrap(), buttons);
        }
    }

    #[test]
    fn repeated_input_calls_complete_even_with_a_frozen_clock() {
        use crate::kernel::input::{button, Controls, HostControls};
        let mut system = crate::system::audit_deep::empty_system();
        let host = HostControls::default();
        system.kernel.clock.pause();
        system.kernel.input.service(&host, 0);
        let answers = FastCalls::new(&system);
        system.memory.map(0x2000, 4096).unwrap();
        system.kernel.input.pads[0].apply(Controls {
            buttons: button::A,
            ..Default::default()
        });
        let mut state = ThreadState::default();
        // Alternate output buffers and reuse each one for a motor command.
        // Every transfer completes. Only the device publishes on a deadline.
        for n in 0..1024 {
            let buffer = 0x2000 + 16 * (n % 2);
            state.gpr[5] = buffer.into();
            for call in [FastCall::InputGetState, FastCall::InputSetState] {
                let exit = run(call, 0, &mut state, &mut system.memory, &answers).unwrap();
                assert!(matches!(exit, Some(FastExit::Continue)));
                assert_eq!(state.gpr[3], 0);
                if matches!(call, FastCall::InputGetState) {
                    assert_eq!(system.memory.read_u32(buffer).unwrap(), 1);
                    assert_eq!(system.memory.read_u16(buffer + 4).unwrap(), button::A);
                    system.memory.write_u32(buffer, n).unwrap();
                }
            }
        }
        assert_eq!(host.vibration(), [0, 0]);
        system
            .kernel
            .input
            .service(&host, 8 * crate::kernel::timers::TICKS_PER_MILLISECOND);
        assert_eq!(host.vibration(), [0, 1023]);
    }

    #[test]
    fn vibration_reads_each_callers_buffer_before_returning() {
        use crate::kernel::{input::HostControls, timers::TICKS_PER_MILLISECOND};
        const BUFFER: u32 = 0x2000;
        let mut system = crate::system::audit_deep::empty_system();
        system.memory.map(BUFFER, 4096).unwrap();
        let host = HostControls::default();
        let answers = FastCalls::new(&system);
        let mut state = ThreadState::default();
        state.gpr[5] = BUFFER as u64;
        system.memory.write_u32(BUFFER, 0x1234_5678).unwrap();
        let exit = run(
            FastCall::InputSetState,
            0,
            &mut state,
            &mut system.memory,
            &answers,
        )
        .unwrap();
        assert!(matches!(exit, Some(FastExit::Continue)));
        assert_eq!(state.gpr[3], 0);
        system.memory.write_u32(BUFFER, 0).unwrap();
        system.kernel.input.service(&host, 0);
        assert_eq!(host.vibration(), [0x1234, 0x5678]);
        assert_eq!(xam_result(&mut system, &mut state, "XamInputSetState"), 0);
        system
            .kernel
            .input
            .service(&host, 8 * TICKS_PER_MILLISECOND);
        assert_eq!(host.vibration(), [0, 0]);
    }

    #[test]
    fn cancellation_is_visible_on_the_next_call() {
        let (mut system, mut state) = crate::system::audit_deep::import_test_system();
        let answers = FastCalls::new(&system);
        let poll = FastCall::by_name("XamTaskShouldExit").unwrap();
        let Some(FastExit::Continue) =
            run(poll, 0, &mut state, &mut system.memory, &answers).unwrap()
        else {
            panic!("expected task reply")
        };
        assert_eq!(state.gpr[3], 0);
        state.gpr[3] = system.kernel.scheduler.threads[0].handle.into();
        assert_eq!(xam_result(&mut system, &mut state, "XamTaskCancel"), 0);
        assert!(run(poll, 0, &mut state, &mut system.memory, &answers)
            .unwrap()
            .is_some());
        assert_eq!(state.gpr[3], 1);
    }

    #[test]
    fn storage_polls_leave_async_completion_to_the_kernel() {
        let mut system = crate::system::audit_deep::empty_system();
        let answers = FastCalls::new(&system);
        let call = FastCall::by_name("XamContentGetDeviceState").unwrap();
        let mut state = ThreadState::default();
        for device in [0, 1, 2] {
            state.gpr[3] = device;
            let expected = xam_result(&mut system, &mut state, "XamContentGetDeviceState");
            assert!(matches!(
                run(call, 0, &mut state, &mut system.memory, &answers).unwrap(),
                Some(FastExit::Continue)
            ));
            assert_eq!(state.gpr[3], expected);
        }
        state.gpr[4] = 0x1000;
        assert!(run(call, 0, &mut state, &mut system.memory, &answers)
            .unwrap()
            .is_none());
    }

    #[test]
    fn pending_overlapped_poll_defers_completion_and_faults_to_the_kernel() {
        use crate::hle::xam::overlapped::{ERROR_IO_INCOMPLETE, ERROR_IO_PENDING};
        let mut system = crate::system::audit_deep::empty_system();
        let answers = FastCalls::new(&system);
        let call = FastCall::by_name("XamGetOverlappedResult").unwrap();
        const IO: u32 = 0x1000;
        let mut state = ThreadState::default();
        state.gpr[3..6].copy_from_slice(&[IO.into(), (IO + 32).into(), 1]);
        assert!(run(call, 0, &mut state, &mut system.memory, &answers)
            .unwrap()
            .is_none());
        system.memory.map(IO, 4096).unwrap();
        system
            .memory
            .write_u32(IO, ERROR_IO_PENDING as u32)
            .unwrap();
        system.memory.write_u32(IO + 32, 42).unwrap();
        let exit = run(call, 0, &mut state, &mut system.memory, &answers).unwrap();
        assert!(
            matches!(exit, Some(FastExit::Query(Some((IO, value)))) if value == ERROR_IO_PENDING as u32)
        );
        assert_eq!(state.gpr[3], ERROR_IO_INCOMPLETE as u64);
        assert_eq!(system.memory.read_u32(IO + 32).unwrap(), 42);
        system.memory.write_u32(IO, 0).unwrap();
        system.memory.write_u32(IO + 4, 7).unwrap();
        state.gpr[3] = IO.into();
        assert!(run(call, 0, &mut state, &mut system.memory, &answers)
            .unwrap()
            .is_none());
        assert_eq!(
            xam_result(&mut system, &mut state, "XamGetOverlappedResult"),
            0
        );
        assert_eq!(system.memory.read_u32(IO + 32).unwrap(), 7);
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
        let offset = XmaQuery::OutputBufferWriteOffset;
        let before = offset.dependency(&system.memory, context, 0).unwrap();
        let valid_context = context;
        let mut ask = |query, context: u32| {
            let mut state = ThreadState::default();
            state.gpr[3] = context as u64;
            let memory = &mut system.memory;
            let exit = run(FastCall::Xma(query), 0, &mut state, memory, &answers).unwrap();
            if query == XmaQuery::Enable || context != valid_context {
                assert!(matches!(exit, Some(FastExit::Continue)));
            } else {
                assert!(matches!(exit, Some(FastExit::Query(Some(_)))));
            }
            if query == XmaQuery::Enable {
                assert!(memory.xma().in_use(0));
                let service = memory.service_xma().unwrap();
                assert!(service.wrote_memory && !service.wake);
                assert!(!memory.xma().in_use(0));
            }
            state.gpr[3]
        };
        assert_eq!(ask(XmaQuery::InputBufferReadOffset, context), 32);
        // Not enabled yet: the input waits
        assert_eq!(ask(XmaQuery::IsInputBuffer0Valid, context), 1);
        assert_eq!(ask(XmaQuery::OutputBufferWriteOffset, context), 0);
        // After servicing the kick, 512 samples (4 mono blocks) are ready.
        ask(XmaQuery::Enable, context);
        assert_eq!(ask(XmaQuery::IsInputBuffer0Valid, context), 0);
        assert_eq!(ask(XmaQuery::OutputBufferWriteOffset, context), 4);
        assert_eq!(ask(XmaQuery::IsOutputBufferValid, context), 1);
        // An unknown context answers 0
        assert_eq!(ask(XmaQuery::IsOutputBufferValid, context + 4), 0);
        // Decoder completion invalidates the previous answer. A stale
        // result or an invalid context cannot establish a dependency.
        assert_eq!(offset.dependency(&system.memory, context, 0), None);
        let after = offset.dependency(&system.memory, context, 4).unwrap();
        assert_eq!(before.0, after.0);
        assert_ne!(before.1, after.1);
        assert_eq!(offset.dependency(&system.memory, context + 4, 0), None);
        for query in [XmaQuery::Enable, XmaQuery::Disable] {
            assert_eq!(query.dependency(&system.memory, context, 0), None);
        }

        // A driver that takes the context back in the quantum of its kick gets the samples:
        // through the kernel's call, the disable register, or the lock register
        use crate::memory::map::XMA_REGISTERS_BASE;
        let disable = |system: &mut crate::system::System| {
            let mut state = ThreadState::default();
            state.gpr[3] = context.into();
            state.gpr[4] = 1;
            let call = FastCall::Xma(XmaQuery::Disable);
            let exit = run(call, 0, &mut state, &mut system.memory, &answers).unwrap();
            assert!(matches!(exit, Some(FastExit::Continue)));
        };
        let register = |system: &mut crate::system::System, offset: u32, value: u32| {
            let address = XMA_REGISTERS_BASE + offset;
            system
                .memory
                .write_u32(address, value.swap_bytes())
                .unwrap();
        };
        for way in 0..3 {
            call(&mut system, xma::xma_initialize_context, &[context, INIT]);
            call(&mut system, xma::xma_set_output_buffer_valid, &[context]);
            call(&mut system, xma::xma_set_input_buffer0_valid, &[context]);
            system.memory.update_xma(|hw| hw.enable(0));
            assert!(system.memory.xma().in_use(0));
            match way {
                0 => disable(&mut system),
                1 => register(&mut system, 0x1A40, 1),
                _ => register(&mut system, 0x1804, 2),
            }
            assert!(!system.memory.xma().in_use(0));
            let written = xma::answer(&mut system.memory, offset, context).unwrap();
            assert_eq!(written, 4, "way {way}");
            // The next worker tells observers of the context about it, once
            let service = system.memory.service_xma().unwrap();
            assert!(service.wrote_memory && !service.wake);
            assert!(!system.memory.xma_ready());
        }
    }

    #[test]
    fn xma_disable_preserves_the_call_when_the_kernel_has_to_wait_or_wake() {
        use crate::hle::xboxkrnl::xma::XmaQuery;
        use crate::memory::map::PHYSICAL_64K_BASE;
        let mut system = crate::system::audit_deep::empty_system();
        let answers = FastCalls::new(&system);
        let memory = &mut system.memory;
        let context = PHYSICAL_64K_BASE | memory.xma_context_array();
        let disable = |memory: &mut GuestMemory, wait: bool| {
            let mut state = ThreadState::default();
            state.gpr[3] = context.into();
            state.gpr[4] = u64::from(wait);
            let exit = run(
                FastCall::Xma(XmaQuery::Disable),
                0,
                &mut state,
                memory,
                &answers,
            )
            .unwrap();
            assert_eq!(state.gpr[4], u64::from(wait));
            match exit {
                Some(FastExit::Continue) => {
                    assert_eq!(state.gpr[3], 0);
                    true
                }
                None => {
                    assert_eq!(state.gpr[3], u64::from(context));
                    false
                }
                _ => panic!("unexpected XMA disable exit"),
            }
        };
        assert!(disable(memory, true));
        memory.update_xma(|hw| hw.enable(0));
        assert!(disable(memory, true));
        assert!(!memory.xma_ready());
        memory.update_xma(|hw| hw.enable(0));
        assert!(memory.xma().begin(0));
        assert!(!disable(memory, true));
        assert!(memory.xma().enabled.contains(0));
        assert!(disable(memory, false));
        assert!(memory.xma().in_use(0));
        assert!(!memory.xma().end());

        // A queued context is finished first, and its waiter is told
        memory.update_xma(|hw| hw.enable(0));
        assert!(memory.xma().wait_while_in_use(0));
        assert!(disable(memory, false));
        assert!(!memory.xma().in_use(0));
        assert!(memory.service_xma().unwrap().wake);

        // The driver's lock keeps the decoder off it: the kernel has to cancel the wait
        memory.update_xma(|hw| {
            hw.lock = crate::memory::xma::LOCKED;
            hw.enable(0);
        });
        assert!(memory.xma().wait_while_in_use(0));
        assert!(!disable(memory, false));
        assert!(memory.xma().in_use(0));
        memory.update_xma(|hw| hw.disable(0));
        assert!(memory.service_xma().unwrap().wake);
    }

    #[test]
    fn raised_spin_counts_retries_not_recursive_takes_or_faults() {
        use std::sync::atomic::Ordering::Relaxed;
        const SITE: u32 = 0x1000;
        const PCR: u32 = 0x20000;
        const LOCK: u32 = 0x21000;
        const OWNER: u32 = 0x30000;
        const PEER: u32 = 0x40000;
        let mut system = crate::system::audit_deep::empty_system();
        let mut answers = FastCalls::new(&system);
        answers
            .sites
            .insert(SITE, (FastCall::AcquireSpinLockAtRaisedIrql, 0));
        let memory = &mut system.memory;
        memory.map(PCR, 0x2000).unwrap();
        memory.write_u32(PCR + pcr::CURRENT_THREAD, OWNER).unwrap();
        let mut state = ThreadState::default();
        state.gpr[13] = PCR.into();
        let mut counts = [0];
        let time = Default::default();
        for owner in [PEER, PEER, 0, OWNER] {
            memory.write_u32(LOCK, owner).unwrap();
            state.gpr[3] = LOCK.into();
            state.pc = SITE + 4;
            let exit = answers
                .run(SITE, None, &mut state, memory, &mut counts, &time)
                .unwrap()
                .unwrap();
            assert_eq!(matches!(exit, FastExit::EndQuantum), owner == PEER);
            assert_eq!(state.pc == SITE, owner == PEER);
        }
        state.gpr[3] = 0x50000;
        assert!(answers
            .run(SITE, None, &mut state, memory, &mut counts, &time)
            .unwrap()
            .is_err());
        assert_eq!(time.raised_spin_attempts.load(Relaxed), 4);
        assert_eq!(time.raised_spin_retries.load(Relaxed), 2);
    }

    #[test]
    fn workers_count_calls_independently_and_only_when_handled() {
        let mut answers = FastCalls {
            spin: Default::default(),
            xma_session: None,
            sites: Default::default(),
            slots: 1,
            tls: Default::default(),
            clock: Default::default(),
            exports: HashMap::default(),
            pads: Default::default(),
            signin: Default::default(),
            pads_connected: [false; MAX_PADS],
            audio_output: Default::default(),
            notifications: Default::default(),
            cancelled_tasks: Default::default(),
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
            .run(
                site,
                None,
                &mut state,
                &mut memory,
                &mut first,
                &Default::default()
            )
            .unwrap()
            .is_ok());
        assert!(answers
            .run(
                site + 4,
                None,
                &mut state,
                &mut memory,
                &mut first,
                &Default::default()
            )
            .is_none());
        assert_eq!(first, [1]);
        assert_eq!(second, [0]);
        assert!(answers
            .run(
                site,
                None,
                &mut state,
                &mut memory,
                &mut second,
                &Default::default()
            )
            .unwrap()
            .is_ok());
        assert_eq!(first, [1]);
        assert_eq!(second, [1]);

        // An export cache miss falls back to the kernel, which counts the call there.
        answers
            .sites
            .insert(site, (FastCall::GetProcedureAddress, 0));
        assert!(answers
            .run(
                site,
                None,
                &mut state,
                &mut memory,
                &mut first,
                &Default::default()
            )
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
        assert_eq!(answers.live_object(handle).ok(), Some(address));
        // Closing an unrelated handle in the same table keeps `handle` on the fast path!
        assert!(own.close(sibling));
        assert_eq!(answers.live_object(handle).ok(), Some(address));
        assert!(own.close(handle));
        assert!(matches!(
            answers.live_object(handle),
            Err(MutantOutcome::HandleClosed)
        ));
    }

    #[test]
    fn only_a_stable_clock_poll_can_park() {
        use crate::system::poll::Observer;
        use frey_cpu::jit::CallAnswer;

        const HANDLE: u32 = crate::kernel::handles::FIRST_HANDLE;
        const OBJECT: u32 = 0x7000;
        const TICK: u32 = 0x4000;
        let fast = no_answers();
        fast.handles.store(HANDLE, OBJECT);
        let mut memory = GuestMemory::new();
        memory.map(0, 0x10000).unwrap();
        objects::initialize(&mut memory, OBJECT, objects::ObjectType::Mutant, 1).unwrap();
        memory.write_u32(0x3000, 0x80640000).unwrap(); // lwz r3,0(r4)
        let mut state = ThreadState::default();
        state.pc = 0x3000;
        state.gpr[4] = TICK.into();
        state.gpr[13] = 0x1000;
        let mut observer = Observer::default();
        observer.reset([0x8000, 0x9000], Some(TICK));
        let pair = |o: &mut Observer, s: &ThreadState, m: &GuestMemory| {
            let acquired = FastExit::Acquired { timeout: 0x8000 };
            assert!(matches!(
                o.call(acquired, HANDLE, s, m, &fast),
                CallAnswer::Continue
            ));
            o.call(FastExit::Released, HANDLE, s, m, &fast)
        };
        assert!(matches!(
            pair(&mut observer, &state, &memory),
            CallAnswer::Continue
        ));
        for change in [true, false] {
            assert!(matches!(
                pair(&mut observer, &state, &memory),
                CallAnswer::EndSlice
            ));
            let (ran, exit) =
                observer.run_step(&mut state, &mut memory, |_, _, _, _| unreachable!());
            assert!(exit.is_none() && ran == 1);
            state.pc = 0x3000;
            if change {
                state.gpr[5] += 1;
                assert!(matches!(
                    pair(&mut observer, &state, &memory),
                    CallAnswer::Continue
                ));
                assert!(observer.pending.is_none());
            }
        }
        assert!(matches!(
            pair(&mut observer, &state, &memory),
            CallAnswer::EndQuantum
        ));
        let wait = observer.pending.unwrap();
        assert!(wait.valid(&memory, &fast));
        assert_eq!(wait.remaining(9999), Some(1));
        assert_eq!(wait.remaining(10000), None);
        assert_eq!(wait.remaining((1u64 << 32) * 10000), Some(10000));
        for addr in [
            TICK,
            0x8004,
            OBJECT + objects::MUTANT_OWNER,
            OBJECT + objects::MUTANT_ABANDONED,
            0x1000 + (pcr::CURRENT_IRQL & !3),
        ] {
            memory.write_u32(addr, 1).unwrap();
            assert!(!wait.valid(&memory, &fast));
            memory.write_u32(addr, 0).unwrap();
        }
        assert!(wait.valid(&memory, &fast));
        fast.handles.store(HANDLE, OBJECT + 0x100);
        assert!(!wait.valid(&memory, &fast));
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
        answers.contended.lock().unwrap().waiters.insert(MUTANT);
        assert_eq!(
            call(&mut memory, FastCall::ReleaseMutant, 0, &answers),
            None
        );
        answers.contended.lock().unwrap().waiters.clear();
        assert_eq!(
            call(&mut memory, FastCall::ReleaseMutant, 0, &answers),
            Some(0)
        );
        assert_eq!(words(&mut memory), (1, 0));
        // An owner can exit inside a recursive acquisition. The next wait
        // consumes the abandonment once, and owns the mutant at depth one.
        for _ in 0..2 {
            assert_eq!(
                call(&mut memory, FastCall::WaitForSingleObject, 0, &answers),
                Some(0)
            );
        }
        answers
            .contended
            .lock()
            .unwrap()
            .abandon_thread(&mut memory, THREADS[0])
            .unwrap();
        assert_eq!(words(&mut memory), (1, 0));
        assert_eq!(
            call(&mut memory, FastCall::WaitForSingleObject, 1, &answers),
            Some(crate::hle::status::ABANDONED_WAIT_0.into())
        );
        assert_eq!(words(&mut memory), (0, THREADS[1]));
        assert_eq!(
            call(&mut memory, FastCall::WaitForSingleObject, 1, &answers),
            Some(0)
        );
        for _ in 0..2 {
            assert_eq!(
                call(&mut memory, FastCall::ReleaseMutant, 1, &answers),
                Some(0)
            );
        }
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
            Some(FastExit::Missed { .. })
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

        // A signaled timer still needs the kernel to acquire it.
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
        objects::set_signal_state(&mut memory, MUTANT, 0).unwrap();
        poll.gpr[3] = HANDLE.into();
        assert!(matches!(
            run(
                FastCall::WaitForSingleObject,
                0,
                &mut poll,
                &mut memory,
                &answers
            )
            .unwrap(),
            Some(FastExit::Missed { .. })
        ));
        assert_eq!(poll.gpr[3], crate::hle::status::TIMEOUT as u64);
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
        answers.contended.lock().unwrap().waiters.insert(OBJECT);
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
        for kind in [
            objects::ObjectType::SynchronizationEvent,
            objects::ObjectType::Semaphore,
        ] {
            // NtWait uses r5/r6 for alertable/timeout, KeWait uses r6/r7.
            for (which, mut args, alertable) in [
                (
                    FastCall::WaitForSingleObject,
                    [HANDLE, 0, 0, ZERO_TIMEOUT, 0],
                    2,
                ),
                (
                    FastCall::KeWaitForSingleObject,
                    [OBJECT, 0, 0, 0, ZERO_TIMEOUT],
                    3,
                ),
            ] {
                // A poll taking a signal from a pending multi-object wait needs the kernel.
                objects::initialize(&mut memory, OBJECT, kind, 1).unwrap();
                assert_eq!(call(&mut memory, which, args), None, "{kind:?}");
                assert_eq!(objects::signal_state(&mut memory, OBJECT).unwrap(), 1);
                objects::set_signal_state(&mut memory, OBJECT, 0).unwrap();
                assert_eq!(
                    call(&mut memory, which, args),
                    Some(crate::hle::status::TIMEOUT)
                );
                // Alertable waits must defer even a poll. Do not touch the timeout first.
                args[alertable] = 1;
                assert_eq!(call(&mut memory, which, args), None);
                args[alertable + 1] = 0x9000; // unmapped
                assert_eq!(call(&mut memory, which, args), None);
            }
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
        answers.contended.lock().unwrap().waiters.insert(EVENT);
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
            Some(FastExit::Yield {
                interval: INTERVAL,
                delay: true
            })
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

        // XAM ignores the upper half of the argument register.
        let user_zero = 1_u64 << 32;
        state.gpr[3..6].copy_from_slice(&[user_zero, 0, CAPS_FAST as u64]);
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
        hle_state.gpr[3..6].copy_from_slice(&[user_zero, 0, CAPS_HLE as u64]);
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
