// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! CPU time scheduled on the calling host thread (POSIX `CLOCK_THREAD_CPUTIME_ID`).
//! Unlike the command round's wall timer, this excludes time blocked in the driver or
//! parked. It does not measure hardware GPU execution. Unsupported clocks return None.

const NANOS_PER_SECOND: u64 = 1_000_000_000;

#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
fn thread_cpu_nanos() -> Option<u64> {
    let mut time = std::mem::MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: clock_gettime initializes our timespec on success; this clock always refers
    // to the calling thread, so no other thread's lifetime or handle is involved.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, time.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: the successful clock_gettime call initialized the timespec.
    let time = unsafe { time.assume_init() };
    let seconds = u64::try_from(time.tv_sec).ok()?;
    let nanos = u64::try_from(time.tv_nsec).ok()?;
    if nanos >= NANOS_PER_SECOND {
        return None;
    }
    seconds.checked_mul(NANOS_PER_SECOND)?.checked_add(nanos)
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
fn thread_cpu_nanos() -> Option<u64> {
    None
}

pub(super) struct ThreadCpuTime {
    baseline: Option<u64>,
    previous: Option<u64>,
}

impl ThreadCpuTime {
    pub(super) fn new() -> Self {
        let initial = thread_cpu_nanos();
        Self {
            baseline: initial,
            previous: initial,
        }
    }

    /// Exactly one clock read per completed command round. A timing reset includes the
    /// whole crossing round, as the existing round-wall counter does; its baseline is the
    /// preceding CPU snapshot. CPU spent between rounds is also part of this thread's time.
    pub(super) fn finish_round(&mut self, reset: bool) -> Option<u64> {
        self.record(thread_cpu_nanos(), reset)
    }

    fn record(&mut self, current: Option<u64>, reset: bool) -> Option<u64> {
        if reset {
            self.baseline = self.previous;
        }
        self.previous = current;
        let (baseline, current) = self.baseline.zip(current)?;
        current.checked_sub(baseline)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cumulative_cpu_time_and_reset_include_the_crossing_round() {
        let mut time = ThreadCpuTime {
            baseline: Some(100),
            previous: Some(100),
        };
        assert_eq!(time.record(Some(130), false), Some(30));
        assert_eq!(time.record(Some(170), true), Some(40));
        assert_eq!(time.record(Some(190), false), Some(60));
    }

    #[test]
    fn missing_or_backwards_clock_is_unavailable_instead_of_zero_cpu() {
        let mut time = ThreadCpuTime {
            baseline: None,
            previous: None,
        };
        assert_eq!(time.record(None, false), None);
        assert_eq!(time.record(Some(100), false), None);
        assert_eq!(time.record(Some(120), true), Some(20));
        assert_eq!(time.record(Some(90), false), None);
        assert_eq!(time.record(None, true), None);
    }

    #[test]
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
    fn host_thread_clock_is_available_and_monotonic() {
        let before = thread_cpu_nanos().expect("host thread CPU clock");
        let after = thread_cpu_nanos().expect("host thread CPU clock");
        assert!(after >= before);
    }
}
