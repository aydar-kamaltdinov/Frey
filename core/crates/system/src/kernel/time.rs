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
/// One NT FILETIME unit is 100 ns.
pub(crate) const NANOS_PER_TICK: u64 = 100;
pub(crate) const TICKS_PER_MICROSECOND: u64 = 1_000 / NANOS_PER_TICK;
const FILETIME_TICKS_PER_SECOND: u64 = 1_000_000_000 / NANOS_PER_TICK;
/// Xenon time base frequency (49.875 MHz)
pub const TIME_BASE_FREQUENCY: u64 = frey_cpu::state::GUEST_TIME_BASE_HZ;
/// How long the console has been on when the title starts: the clocks that count from power-on
/// (KeTimeStampBundle's InterruptTime and TickCount, the time base) start here, not at zero.
/// On the console a title never starts right after power-on: the system and the dashboard
/// boot first. Fallout: New Vegas takes a tick count below 3 s after its zero start time for
/// "the intro is still playing" and asked for a movie player it had not made yet. The value is
/// an assumption (no document gives one); any value of several seconds or more reads the same.
const UPTIME_BEFORE_TITLE_NANOS: u64 = 60_000_000_000;
const INITIAL_TIME_BASE: u64 =
    (UPTIME_BEFORE_TITLE_NANOS as u128 * TIME_BASE_FREQUENCY as u128 / 1_000_000_000) as u64;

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
        self.start_filetime + self.elapsed.load(Ordering::Acquire) / NANOS_PER_TICK
    }
}

pub struct Clock {
    /// Active time excludes intervals when Android stopped the game.
    started: Option<Instant>,
    /// Live guest Time Base anchor (`INITIAL_TIME_BASE` + host counter origin).
    time_base: frey_cpu::state::TimeBase,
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
            + since_unix.subsec_nanos() as u64 / NANOS_PER_TICK;
        Self {
            started: Some(Instant::now()),
            time_base: frey_cpu::state::TimeBase::live_now(INITIAL_TIME_BASE),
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

    /// Live FILETIME for MMIO between scheduler refreshes. A frozen
    /// clock has no host anchor and stays at its last published value.
    pub(crate) fn display_anchor(&self) -> (Option<Instant>, u64) {
        (
            self.started,
            if self.started.is_some() {
                self.start_filetime
            } else {
                self.system_time()
            },
        )
    }

    /// A deadline in guest time cannot elapse on a frozen clock.
    pub(crate) fn paused(&self) -> bool {
        self.started.is_none()
    }

    /// One live sample for conversion and evaluation. Paused titles keep their FILETIME.
    pub(crate) fn deadline_time(&self) -> u64 {
        self.live_system_time()
            .unwrap_or_else(|| self.system_time())
    }

    /// Next change of KeTimeStampBundle.TickCount, in absolute FILETIME.
    /// Use the same power-on origin as interrupt_time, even between refreshes.
    pub(crate) fn next_tick(&self, now: u64) -> u64 {
        let boot =
            UPTIME_BEFORE_TITLE_NANOS / NANOS_PER_TICK + now.saturating_sub(self.start_filetime);
        now.saturating_add(super::timers::until_next_tick(boot))
    }

    /// Sample the running clock for an admission deadline within a quantum.
    /// A frozen clock cannot make a deferred call runnable.
    pub(crate) fn live_system_time(&self) -> Option<u64> {
        self.started
            .map(|start| self.start_filetime + start.elapsed().as_nanos() as u64 / NANOS_PER_TICK)
    }

    /// Simulate elapsed host time on the live FILETIME clock before its next refresh.
    #[cfg(test)]
    pub(crate) fn advance_filetime(&mut self, ticks: u64) {
        *self.started.as_mut().expect("clock is running") -=
            std::time::Duration::from_nanos(ticks * NANOS_PER_TICK);
    }

    /// Reads the host clock.
    pub fn refresh(&mut self) {
        if let Some(started) = self.started {
            self.elapsed
                .store(started.elapsed().as_nanos() as u64, Ordering::Release);
        }
    }

    /// Called between runs, after the workers have returned their guest states.
    pub fn pause(&mut self) {
        if self.started.is_some() {
            self.refresh();
            self.time_base = frey_cpu::state::TimeBase::fixed(self.time_base.current());
            self.started = None;
        }
    }

    /// Re-anchor both clocks together. Workers take the new time base at dispatch.
    pub fn resume(&mut self) -> bool {
        if self.started.is_some() {
            return false;
        }
        self.started = Some(Instant::now() - std::time::Duration::from_nanos(self.elapsed_nanos()));
        self.time_base = frey_cpu::state::TimeBase::live_now(self.time_base.current());
        true
    }

    /// Host nanoseconds since the title started, as of the last refresh
    pub fn elapsed_nanos(&self) -> u64 {
        self.elapsed.load(Ordering::Relaxed)
    }

    pub fn system_time(&self) -> u64 {
        self.start_filetime + self.elapsed.load(Ordering::Relaxed) / NANOS_PER_TICK
    }

    /// Nanoseconds since power-on, as of the last refresh
    fn since_power_on(&self) -> u64 {
        UPTIME_BEFORE_TITLE_NANOS + self.elapsed.load(Ordering::Relaxed)
    }

    /// 100 ns intervals since power-on (KeTimeStampBundle.InterruptTime)
    pub fn interrupt_time(&self) -> u64 {
        self.since_power_on() / NANOS_PER_TICK
    }

    /// Live `TimeBase` anchor for guest `ThreadState`.
    #[inline]
    pub fn time_base_anchor(&self) -> frey_cpu::state::TimeBase {
        self.time_base
    }

    /// The live 49.875 MHz time base (`mftb`), counting continuously since power-on.
    pub fn time_base(&self) -> u64 {
        self.time_base.current()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_on_clocks_do_not_start_at_zero() {
        let clock = Clock::default();
        assert_eq!(clock.elapsed_nanos(), 0);
        assert_eq!(
            clock.interrupt_time(),
            UPTIME_BEFORE_TITLE_NANOS / NANOS_PER_TICK
        );
        assert!(clock.time_base() >= INITIAL_TIME_BASE);
    }

    #[test]
    fn a_pause_freezes_both_guest_clocks_and_the_fast_call_view() {
        let mut clock = Clock::default();
        let view = clock.view();
        assert!(!clock.resume());
        clock.pause();
        let ticks = clock.time_base();
        let wall = clock.system_time();
        let uptime = clock.interrupt_time();
        assert_eq!(clock.live_system_time(), None);
        assert_eq!(clock.time_base_anchor().origin, 0);
        clock.refresh();
        clock.pause();
        assert_eq!(clock.time_base(), ticks);
        assert_eq!(clock.interrupt_time(), uptime);
        assert_eq!(view.system_time(), wall);
        assert!(clock.resume());
        assert!(!clock.resume());
        assert_eq!(clock.time_base_anchor().base, ticks);
        assert_eq!(view.system_time(), wall);
        #[cfg(target_arch = "aarch64")]
        assert_ne!(clock.time_base_anchor().origin, 0);
        clock.advance_filetime(1);
        assert!(clock.deadline_time() > wall);
        assert_eq!(view.system_time(), wall);
        clock.refresh();
        assert!(view.system_time() > wall);
        assert_eq!(clock.system_time(), view.system_time());
    }

    #[test]
    fn system_time_is_after_2020() {
        // 2020-01-01 as FILETIME
        assert!(Clock::default().system_time() > 132_223_104_000_000_000);
    }
}
