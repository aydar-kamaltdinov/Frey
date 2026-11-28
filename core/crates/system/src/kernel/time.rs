// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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
/// How long the console has been on when the title starts: the clocks that count from power-on
/// (KeTimeStampBundle's InterruptTime and TickCount, the time base) start here, not at zero.
/// On the console a title never starts right after power-on: the system and the dashboard
/// boot first. Fallout: New Vegas takes a tick count below 3 s after its zero start time for
/// "the intro is still playing" and asked for a movie player it had not made yet. The value is
/// an assumption (no document gives one); any value of several seconds or more reads the same.
const UPTIME_BEFORE_TITLE_NANOS: u64 = 60_000_000_000;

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

    /// Nanoseconds since power-on, as of the last refresh
    fn since_power_on(&self) -> u64 {
        UPTIME_BEFORE_TITLE_NANOS + self.elapsed.load(Ordering::Relaxed)
    }

    /// 100 ns intervals since power-on (KeTimeStampBundle.InterruptTime)
    pub fn interrupt_time(&self) -> u64 {
        self.since_power_on() / 100
    }

    /// The time base (mftb), counting since power-on
    pub fn time_base(&self) -> u64 {
        (self.since_power_on() as u128 * TIME_BASE_FREQUENCY as u128 / 1_000_000_000) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_on_clocks_do_not_start_at_zero() {
        let clock = Clock::default();
        assert_eq!(clock.elapsed_nanos(), 0);
        assert_eq!(clock.interrupt_time(), UPTIME_BEFORE_TITLE_NANOS / 100);
        assert!(clock.time_base() > 0);
    }

    #[test]
    fn system_time_is_after_2020() {
        // 2020-01-01 as FILETIME
        assert!(Clock::default().system_time() > 132_223_104_000_000_000);
    }
}
