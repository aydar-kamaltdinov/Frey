// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Whether an HLE call may ready waiting threads. The default is conservative: only the
//! explicit queries below, checked against their current HLE implementations, skip the
//! scheduler notification. Query output stores still go through GuestMemory normally.
//!
//! These calls return constants or read TLS, allocation, module and profile state; none
//! signals dispatcher objects, queues an APC, creates a thread or completes an overlap.
//! Keep this list in step with those implementations if they gain such side effects.

use crate::loader::Import;

pub(super) fn may_signal_waiters(import: &Import) -> bool {
    let Some(name) = import.name else { return true };
    if import.library.eq_ignore_ascii_case("xboxkrnl.exe") {
        !matches!(
            name,
            "KeQueryPerformanceFrequency"
                | "KeGetCurrentProcessType"
                | "KeTlsGetValue"
                | "MmQueryAddressProtect"
                | "XexGetProcedureAddress"
                | "VdGetCurrentDisplayGamma"
                | "XAudioGetVoiceCategoryVolumeChangeMask"
                | "XAudioGetVoiceCategoryVolume"
                | "XAudioGetSpeakerConfig"
                | "XAudioSubmitRenderDriverFrame"
        )
    } else if import.library.eq_ignore_ascii_case("xam.xex") {
        !matches!(
            name,
            "XamUserGetDeviceContext"
                | "XamVoiceIsActiveProcess"
                | "XamUserGetXUID"
                | "XamInputGetCapabilities"
                | "XamInputGetCapabilitiesEx"
                | "XamInputGetState"
                | "XamInputSetState"
                | "XamInputGetKeystroke"
                | "XamInputGetKeystrokeEx"
        )
    } else {
        true
    }
}

/// Calls that can ready another thread only by changing a dispatcher object's signal state
/// (`kernel::objects::signals`): waits, releases and sets, critical sections, delays and
/// memory. The hot ones (a thread spinning on a mutant, a heap growing) then wake the
/// scheduler only when they did signal something. Checked against their implementations:
/// none creates or resumes a thread, queues an APC or completes I/O. A wake missed here would
/// still come from the workers' periodic look at the waits.
pub(super) fn signals_only(import: &Import) -> bool {
    let Some(name) = import.name else {
        return false;
    };
    import.library.eq_ignore_ascii_case("xboxkrnl.exe")
        && matches!(
            name,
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
                | "MmQueryAllocationSize"
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn import(library: &str, name: Option<&'static str>) -> Import {
        Import {
            library: library.into(),
            ordinal: 0,
            name,
        }
    }

    #[test]
    fn only_reviewed_queries_skip_the_notification() {
        for name in [
            "KeQueryPerformanceFrequency",
            "KeGetCurrentProcessType",
            "KeTlsGetValue",
            "MmQueryAddressProtect",
            "XexGetProcedureAddress",
            "VdGetCurrentDisplayGamma",
        ] {
            assert!(
                !may_signal_waiters(&import("XBOXKRNL.EXE", Some(name))),
                "{name}"
            );
        }
        for name in [
            "XamUserGetDeviceContext",
            "XamVoiceIsActiveProcess",
            "XamUserGetXUID",
        ] {
            assert!(
                !may_signal_waiters(&import("XAM.XEX", Some(name))),
                "{name}"
            );
        }
        for name in [
            "KeSetEvent",
            "NtSetEvent",
            "NtReleaseMutant",
            "NtReleaseSemaphore",
            "NtWaitForSingleObjectEx",
            "ExCreateThread",
            "UnreviewedQuery",
        ] {
            assert!(
                may_signal_waiters(&import("xboxkrnl.exe", Some(name))),
                "{name}"
            );
        }
        assert!(may_signal_waiters(&import("xboxkrnl.exe", None)));
        // Readying only through a signal: decided by the signal count after the call
        for name in [
            "NtReleaseMutant",
            "NtWaitForSingleObjectEx",
            "NtAllocateVirtualMemory",
        ] {
            assert!(signals_only(&import("xboxkrnl.exe", Some(name))), "{name}");
        }
        for name in [
            "ExCreateThread",
            "NtResumeThread",
            "NtReadFile",
            "KeInsertQueueApc",
        ] {
            assert!(!signals_only(&import("xboxkrnl.exe", Some(name))), "{name}");
        }
        assert!(!signals_only(&import("xam.xex", Some("NtReleaseMutant"))));
        assert!(may_signal_waiters(&import(
            "other.dll",
            Some("KeTlsGetValue")
        )));
        assert!(may_signal_waiters(&import(
            "xam.xex",
            Some("KeTlsGetValue")
        )));
    }
}
