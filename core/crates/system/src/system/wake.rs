// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Whether an HLE call may ready waiting threads. The default is conservative: only the
//! explicit calls below, checked against their current HLE implementations, skip the
//! scheduler notification. Query output stores still go through GuestMemory normally.
//!
//! These calls never signal dispatcher objects, queue an APC, create a thread or
//! complete an overlap. Device work such as XMA decoding publishes its own completions.
//! Keep this list in step with those implementations if they gain such side effects.

use crate::loader::Import;

/// Resolve once when binding a title or a newly loaded module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Wake {
    /// No change to dispatcher objects or runnable threads.
    Never,
    /// A dispatcher signal is the only way this call can ready another thread.
    OnSignal,
    /// May create or resume threads, deliver an APC, complete I/O, or
    /// otherwise change scheduling. Also the default for unknown imports.
    Always,
}

impl Wake {
    pub(super) fn for_import(import: &Import) -> Self {
        let Some(name) = import.name else {
            return Self::Always;
        };
        if import.library.eq_ignore_ascii_case("xboxkrnl.exe") {
            match name {
                "NtYieldExecution"
                | "KeQueryPerformanceFrequency"
                | "KeGetCurrentProcessType"
                | "KeTlsGetValue"
                | "MmQueryAddressProtect"
                | "XexGetProcedureAddress"
                | "VdQueryVideoFlags"
                | "VdIsHSIOTrainingSucceeded"
                | "XAudioQueryDriverPerformance"
                // Decoder completions publish their own wake. A slow disable
                // can also release a pending waiter during the call itself.
                | "XMAEnableContext"
                | "XMABlockWhileInUse"
                | "XMAIsInputBuffer0Valid"
                | "XMAIsInputBuffer1Valid"
                | "XMAIsOutputBufferValid"
                | "XMAGetOutputBufferReadOffset"
                | "XMAGetOutputBufferWriteOffset"
                | "XMAGetInputBufferReadOffset"
                | "VdGetCurrentDisplayGamma"
                | "XAudioGetVoiceCategoryVolumeChangeMask"
                | "XAudioGetVoiceCategoryVolume"
                | "XAudioGetSpeakerConfig"
                | "XAudioSubmitRenderDriverFrame"
                | "KeEnableFpuExceptions"
                | "VdGetSystemCommandBuffer"
                | "VdRetrainEDRAM" => Self::Never,
                "NtWaitForSingleObjectEx"
                | "NtWaitForMultipleObjectsEx"
                | "KeWaitForSingleObject"
                | "KeWaitForMultipleObjects"
                | "NtReleaseMutant"
                | "KeReleaseMutant"
                | "NtSetEvent"
                | "KeSetEvent"
                | "NtClearEvent"
                | "KeResetEvent"
                | "NtReleaseSemaphore"
                | "KeReleaseSemaphore"
                | "RtlEnterCriticalSection"
                | "RtlLeaveCriticalSection"
                | "RtlTryEnterCriticalSection"
                | "KeDelayExecutionThread"
                | "KeQuerySystemTime"
                | "NtAllocateVirtualMemory"
                | "NtFreeVirtualMemory"
                | "NtQueryVirtualMemory"
                | "MmAllocatePhysicalMemoryEx"
                | "MmFreePhysicalMemory"
                | "MmGetPhysicalAddress"
                | "MmQueryAllocationSize" => Self::OnSignal,
                _ => Self::Always,
            }
        } else if import.library.eq_ignore_ascii_case("xam.xex") {
            match name {
                "XamUserGetDeviceContext"
                | "XamVoiceIsActiveProcess"
                | "XamTaskShouldExit"
                | "XamGetOverlappedResult"
                | "XamUserGetSigninState"
                | "XamUserGetXUID"
                | "XamInputGetCapabilities"
                | "XamInputGetCapabilitiesEx"
                | "XamInputGetState"
                | "XamInputSetState"
                | "XamInputGetKeystroke"
                | "XamInputGetKeystrokeEx"
                | "NetDll_XNetGetBroadcastVersionStatus"
                | "NetDll_XNetGetEthernetLinkStatus" => Self::Never,
                _ => Self::Always,
            }
        } else {
            Self::Always
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(library: &str, name: Option<&'static str>) -> Wake {
        Wake::for_import(&Import {
            library: library.into(),
            ordinal: 0,
            name,
        })
    }

    #[test]
    fn only_reviewed_queries_skip_the_notification() {
        for name in [
            "KeQueryPerformanceFrequency",
            "KeGetCurrentProcessType",
            "KeTlsGetValue",
            "XMAEnableContext",
            "XMABlockWhileInUse",
            "MmQueryAddressProtect",
            "XexGetProcedureAddress",
            "VdGetCurrentDisplayGamma",
            "KeEnableFpuExceptions",
            "VdRetrainEDRAM",
            "VdGetSystemCommandBuffer",
        ] {
            assert_eq!(policy("XBOXKRNL.EXE", Some(name)), Wake::Never, "{name}");
        }
        for name in [
            "XamUserGetDeviceContext",
            "XamVoiceIsActiveProcess",
            "XamUserGetXUID",
            "XamUserGetSigninState",
            "XamTaskShouldExit",
            "XamGetOverlappedResult",
            "NetDll_XNetGetBroadcastVersionStatus",
            "NetDll_XNetGetEthernetLinkStatus",
        ] {
            assert_eq!(policy("XAM.XEX", Some(name)), Wake::Never, "{name}");
        }
    }

    #[test]
    fn only_dispatcher_operations_may_depend_on_the_signal_counter() {
        for name in [
            "KeSetEvent",
            "NtSetEvent",
            "NtReleaseMutant",
            "NtReleaseSemaphore",
            "NtWaitForSingleObjectEx",
            "NtAllocateVirtualMemory",
        ] {
            assert_eq!(policy("xboxkrnl.exe", Some(name)), Wake::OnSignal, "{name}");
        }
        for name in [
            "ExCreateThread",
            "NtResumeThread",
            "XMADisableContext",
            "NtReadFile",
            "KeInsertQueueApc",
            "UnreviewedQuery",
        ] {
            assert_eq!(policy("xboxkrnl.exe", Some(name)), Wake::Always, "{name}");
        }
        assert_eq!(policy("xboxkrnl.exe", None), Wake::Always);
        assert_eq!(policy("xam.xex", Some("NtReleaseMutant")), Wake::Always);
        assert_eq!(policy("other.dll", Some("KeTlsGetValue")), Wake::Always);
        assert_eq!(policy("xam.xex", Some("KeTlsGetValue")), Wake::Always);
    }
}
