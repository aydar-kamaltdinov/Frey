//! Time as the guest sees it: system time (NT FILETIME, 100 ns since 1601-01-01) and the CPU
//! time base read by mftb.
//!
//! Both come from one host clock started with the title, so they advance together. The host
//! clock is read once per scheduler round (`refresh`), not per query: guest spin loops ask for
//! the time millions of times a second and every quantum boundary refreshes it anyway.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// 100 ns intervals between 1601-01-01 and 1970-01-01
const FILETIME_UNIX_EPOCH: u64 = 116_444_736_000_000_000;
const FILETIME_TICKS_PER_SECOND: u64 = 10_000_000;
/// Xenon time base frequency (assumption: 49.875 MHz, to confirm by measuring a title's timing)
pub const TIME_BASE_FREQUENCY: u64 = 49_875_000;

/// Lock-free read-only handle to the emulated system clock (for `FastCall::QuerySystemTime`).
#[derive(Clone)]
pub struct ClockView {
    start_filetime: u64,
    elapsed: Arc<AtomicU64>,
}

impl Default for ClockView {
    fn default() -> Self {
        Self {
            start_filetime: FILETIME_UNIX_EPOCH,
            elapsed: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl ClockView {
    #[inline]
    pub fn system_time(&self) -> u64 {
        self.start_filetime + self.elapsed.load(Ordering::Acquire) / 100
    }
}

pub struct Clock {
    started: Instant,
    /// FILETIME when `started` was taken
    start_filetime: u64,
    /// Nanoseconds since `started` at the last refresh (shared lock-free with `ClockView`)
    elapsed: Arc<AtomicU64>,
}

impl Default for Clock {
    fn default() -> Self {
        let since_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let ticks = since_unix.as_secs() * FILETIME_TICKS_PER_SECOND
            + since_unix.subsec_nanos() as u64 / 100;
        Self {
            started: Instant::now(),
            start_filetime: FILETIME_UNIX_EPOCH + ticks,
            elapsed: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl Clock {
    /// Returns a lock-free read-only view of this clock for worker fast-calls.
    pub fn view(&self) -> ClockView {
        ClockView {
            start_filetime: self.start_filetime,
            elapsed: self.elapsed.clone(),
        }
    }

    /// Reads the host clock.
    pub fn refresh(&mut self) {
        self.elapsed
            .store(self.started.elapsed().as_nanos() as u64, Ordering::Release);
    }

    /// Host nanoseconds since the title started, as of the last refresh
    pub fn elapsed_nanos(&self) -> u64 {
        self.elapsed.load(Ordering::Relaxed)
    }

    pub fn system_time(&self) -> u64 {
        self.start_filetime + self.elapsed.load(Ordering::Relaxed) / 100
    }

    /// The system time at host instant `at` (the title's start for an instant before it)
    pub fn system_time_at(&self, at: Instant) -> u64 {
        self.start_filetime + at.saturating_duration_since(self.started).as_nanos() as u64 / 100
    }

    /// 100 ns intervals since the title started (KeTimeStampBundle.InterruptTime)
    pub fn interrupt_time(&self) -> u64 {
        self.elapsed.load(Ordering::Relaxed) / 100
    }

    pub fn time_base(&self) -> u64 {
        (self.elapsed.load(Ordering::Relaxed) as u128 * TIME_BASE_FREQUENCY as u128 / 1_000_000_000)
            as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_time_is_after_2020() {
        // 2020-01-01 as FILETIME
        assert!(Clock::default().system_time() > 132_223_104_000_000_000);
    }
}
