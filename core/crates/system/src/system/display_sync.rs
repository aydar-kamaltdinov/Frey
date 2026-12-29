// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Pacing the guest's 60 Hz vblank to the host panel's real refresh rate.
//!
//! Source: `VK_GOOGLE_display_timing` (`vkGetRefreshCycleDurationGOOGLE` for the nominal
//! seed, `vkGetPastPresentationTimingGOOGLE` `actualPresentTime` in CLOCK_MONOTONIC
//! nanoseconds for real hardware scanout timestamps).
//!
//! Why: titles pace frames by the vblank interrupt (e.g. Fable II presents every 2nd vblank
//! for 30 fps). A free-running 60.000 Hz timer drifts against a real 59.846 Hz panel, causing
//! a periodic one-refresh hitch every few seconds. Nominal refresh durations reported by the
//! driver can also differ from the true panel rate (60.000 Hz reported vs 59.846 Hz actual on
//! Odin 3).
//!
//! Invariants:
//! - Consecutive `actualPresentTime` intervals within `[1, MAX_GAP_REFRESHES]` refreshes (and
//!   within `INTEGER_TOLERANCE` of an integer multiple of the current refresh estimate) are
//!   accumulated into `(total_nanos, refreshes)`. Long pauses or stalls rebase `latest`
//!   without corrupting the refresh count.
//! - The guest vblank period is `k * refresh` only if dividing the panel rate by a
//!   whole `k` gives close to 60 Hz (`k = 1` at 60 Hz, `k = 2` at 120 Hz).
//!   Other rates keep the 60 Hz timer while measurement continues.
//! - `vblank_period_ticks()` carries sub-100ns fractions across calls so long-term vblank
//!   frequency matches `k * refresh` with zero cumulative rounding drift and continuous phase.

use std::sync::Mutex;

#[cfg(unix)]
fn clock_monotonic_nanos() -> u64 {
    let mut time = std::mem::MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: clock_gettime initializes `time` on success.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, time.as_mut_ptr()) } != 0 {
        return 0;
    }
    // SAFETY: initialized by clock_gettime above.
    let time = unsafe { time.assume_init() };
    (time.tv_sec as u64) * 1_000_000_000 + (time.tv_nsec as u64)
}

#[cfg(not(unix))]
fn clock_monotonic_nanos() -> u64 {
    0
}

/// The guest's nominal vblank period: 60 Hz (nanoseconds)
const VBLANK_NANOS: f64 = 1e9 / 60.0;
/// Measured rates include 59.85 Hz on Odin 3 and 60.73 Hz on Xiaomi. Allow 1.5% drift
/// after division by k. Over 16 refreshes this is still less than 0.25 refresh from
/// an exact 60 Hz multiple, within the interval counter's tolerance.
const MAX_VBLANK_RATE_ERROR: f64 = 0.015;
/// Sane physical panel refresh bounds: 20 Hz .. 500 Hz (nanoseconds)
const MIN_REFRESH_NANOS: u64 = 2_000_000;
const MAX_REFRESH_NANOS: u64 = 50_000_000;
/// Longest consecutive-present gap (in refreshes) folded into the running baseline. Longer
/// gaps (pauses, stalls) could round off by a refresh against an unrefined nominal estimate,
/// so they rebase `latest` instead.
const MAX_GAP_REFRESHES: f64 = 16.0;
/// Maximum fractional deviation from a whole number of refreshes for an interval to be accepted
const INTEGER_TOLERANCE: f64 = 0.25;
/// Nanoseconds per NT FILETIME tick
const TICKS_NANOS: f64 = 100.0;

/// Whole refreshes per vblank, or `None` if the resulting guest rate is too far from 60 Hz.
fn refreshes_per_vblank(period: f64) -> Option<f64> {
    if period <= 0.0 {
        return None;
    }
    let ratio = VBLANK_NANOS / period;
    let k = ratio.round();
    (k >= 1.0 && (ratio - k).abs() <= k * MAX_VBLANK_RATE_ERROR).then_some(k)
}

#[derive(Clone, Copy)]
struct State {
    /// Whether a swapchain with display timing is currently active
    active: bool,
    /// Nominal refresh duration in nanoseconds (seeds refresh counting before samples arrive)
    nominal: f64,
    /// Last accepted hardware display timestamp (CLOCK_MONOTONIC nanoseconds)
    latest: Option<u64>,
    /// Accumulated nanoseconds and refreshes across clean consecutive intervals
    total_nanos: u64,
    refreshes: u64,
    /// Clean actualPresentTime gaps spanning 1, 2, 3 or 4+ physical refreshes.
    intervals: [u64; 4],
    /// Positive gaps excluded from the estimate, counted separately from clean intervals.
    long: u64,
    off_grid: u64,
    /// Sub-tick fraction carried from one `vblank_period_ticks` call to the next
    carry: f64,
}

const EMPTY: State = State {
    active: false,
    nominal: 0.0,
    latest: None,
    total_nanos: 0,
    refreshes: 0,
    intervals: [0; 4],
    long: 0,
    off_grid: 0,
    carry: 0.0,
};

static STATE: Mutex<State> = Mutex::new(EMPTY);

impl State {
    fn reset(&mut self, nominal_nanos: u64) {
        if nominal_nanos == 0 {
            // Presenting stopped (e.g. session closing): stop steering vblank, but keep the
            // measured stats intact so the end-of-session report still shows them.
            self.active = false;
            self.latest = None;
            return;
        }
        let valid = (MIN_REFRESH_NANOS..=MAX_REFRESH_NANOS).contains(&nominal_nanos);
        *self = Self {
            active: valid,
            nominal: if valid { nominal_nanos as f64 } else { 0.0 },
            ..EMPTY
        };
    }

    fn note_displayed(&mut self, displayed_nanos: u64) {
        if !self.active || displayed_nanos == 0 {
            return;
        }
        let Some(prev) = self.latest else {
            self.latest = Some(displayed_nanos);
            return;
        };
        if displayed_nanos <= prev {
            return;
        }
        let estimate = self.refresh();
        self.latest = Some(displayed_nanos);
        if estimate <= 0.0 {
            return;
        }
        let delta = displayed_nanos - prev;
        let ratio = delta as f64 / estimate;
        let n = ratio.round();
        if n >= 1.0 && n <= MAX_GAP_REFRESHES && (ratio - n).abs() < INTEGER_TOLERANCE {
            self.total_nanos = self.total_nanos.saturating_add(delta);
            self.refreshes = self.refreshes.saturating_add(n as u64);
            let bin = (n as usize).min(self.intervals.len()) - 1;
            self.intervals[bin] += 1;
        } else if n > MAX_GAP_REFRESHES {
            self.long += 1;
        } else {
            self.off_grid += 1;
        }
    }

    /// Measured refresh period in nanoseconds, or the nominal seed before two samples arrive
    fn refresh(&self) -> f64 {
        if self.refreshes > 0 {
            self.total_nanos as f64 / self.refreshes as f64
        } else {
            self.nominal
        }
    }

    /// Guest vblank period in nanoseconds (`k * refresh`), or `None` without a whole `k`
    fn vblank_nanos(&self) -> Option<f64> {
        let refresh = self.refresh();
        refreshes_per_vblank(refresh).map(|k| k * refresh)
    }

    fn next_period_ticks(&mut self) -> Option<u64> {
        if !self.active {
            return None;
        }
        let mut period = self.vblank_nanos()?;
        // Smoothly lock guest vblank phase to the real hardware VSync grid (target: half a
        // refresh before scanout so frames finish with consistent margin).
        if let Some(latest) = self.latest {
            let now = clock_monotonic_nanos();
            if now > latest && now - latest < 1_000_000_000 {
                let refresh = self.refresh();
                if refresh > 0.0 {
                    let phase = ((now - latest) as f64) % refresh;
                    // Target phase: 0.5 * refresh (halfway between VSyncs). Error in [-0.5, +0.5) * refresh.
                    let error = phase - 0.5 * refresh;
                    let max_nudge = 0.02 * period;
                    period -= (error * 0.05).clamp(-max_nudge, max_nudge);
                }
            }
        }
        let ticks = period / TICKS_NANOS + self.carry;
        let whole = ticks.floor();
        self.carry = ticks - whole;
        Some(whole as u64)
    }
}

/// Starts a new swapchain measurement. Zero stops pacing and keeps the final report.
pub fn set_nominal_refresh(nanos: u64) {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).reset(nanos);
}

/// Records that a presented frame reached the screen at `displayed_nanos` (CLOCK_MONOTONIC ns).
pub fn note_displayed(displayed_nanos: u64) {
    STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .note_displayed(displayed_nanos);
}

/// Next vblank period in 100 ns FILETIME ticks (carrying sub-tick fractions); `None` keeps
/// the default 60 Hz timer.
pub fn vblank_period_ticks() -> Option<u64> {
    STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .next_period_ticks()
}

/// Snapshot under the existing lock so formatting never holds up a display callback.
pub fn summary() -> String {
    let state = *STATE.lock().unwrap_or_else(|e| e.into_inner());
    format_summary(&state)
}

fn format_summary(state: &State) -> String {
    if state.nominal <= 0.0 {
        return "vblank: 60 Hz timer (no display timing)".into();
    }
    let measured = if state.refreshes > 0 {
        format!(
            "{:.4} Hz measured over {} refreshes",
            1e9 / state.refresh(),
            state.refreshes
        )
    } else {
        "not measured yet".into()
    };
    let vblank = match state.vblank_nanos() {
        Some(period) => format!(
            "vblank: display nominal {:.3} Hz, {measured}; vblank every {:.4} ms ({:.4} Hz)",
            1e9 / state.nominal,
            period / 1e6,
            1e9 / period
        ),
        None => format!(
            "vblank: display nominal {:.3} Hz, {measured}; no whole number of refreshes per 60 Hz period: 60 Hz timer",
            1e9 / state.nominal
        ),
    };
    let swapchain = if state.active { "current" } else { "last" };
    let [one, two, three, more] = state.intervals;
    format!(
        "{vblank}\ndisplayed intervals ({swapchain} swapchain, actualPresentTime) by refresh count: 1={one} 2={two} 3={three} 4+={more}, excluded (over {MAX_GAP_REFRESHES}={}, off-grid={})",
        state.long, state.off_grid
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(nominal_hz: f64) -> State {
        let mut s = EMPTY;
        s.reset((1e9 / nominal_hz).round() as u64);
        s
    }

    #[test]
    fn displayed_intervals_count_only_clean_gaps_in_physical_refreshes() {
        let mut s = state(100.0); // One refresh every 10 ms, independent of guest vblank.
        for ms in [0, 100, 100, 90, 110, 130, 160, 200, 360, 530, 545, 555] {
            s.note_displayed(ms * 1_000_000);
        }
        assert_eq!(s.intervals, [2, 1, 1, 2]);
        assert_eq!((s.long, s.off_grid), (1, 1));
        assert_eq!((s.refreshes, s.total_nanos), (27, 270_000_000));
        let report = format_summary(&s);
        assert!(report.starts_with("vblank: display nominal 100.000 Hz, "));
        assert!(report.contains("\ndisplayed intervals (current swapchain, actualPresentTime)"));
        assert!(report.ends_with("1=2 2=1 3=1 4+=2, excluded (over 16=1, off-grid=1)"));
    }

    #[test]
    fn stopped_swapchain_keeps_its_report_until_the_next_measurement() {
        let mut s = state(60.0);
        s.note_displayed(1_000_000_000);
        s.note_displayed(1_033_333_334);
        s.note_displayed(1_058_333_334);
        s.note_displayed(1_558_333_334);
        s.reset(0);
        s.note_displayed(1_600_000_000);
        s.note_displayed(1_616_666_667);
        assert_eq!(s.intervals, [0, 1, 0, 0]);
        assert_eq!((s.long, s.off_grid), (1, 1));
        assert!(format_summary(&s).contains("last swapchain"));
        s.reset(8_333_333);
        s.note_displayed(2_000_000_000);
        assert_eq!(s.intervals, [0; 4]);
        assert_eq!((s.long, s.off_grid, s.refreshes), (0, 0, 0));
        assert_eq!(
            format_summary(&EMPTY),
            "vblank: 60 Hz timer (no display timing)"
        );
    }

    /// Display times of a 59.846 Hz panel two refreshes apart (a 30 fps title) measure its
    /// true period even though the nominal duration reports 60.000 Hz.
    #[test]
    fn measures_the_real_refresh() {
        let mut s = state(60.0);
        let real = 1e9 / 59.846;
        let base = 1_000_000_000u64;
        for frame in 0..2000u64 {
            s.note_displayed(base + (frame as f64 * 2.0 * real).round() as u64);
        }
        assert!(
            (s.refresh() - real).abs() < 1.0,
            "measured {} ns, real {real}",
            s.refresh()
        );
        assert!((s.vblank_nanos().unwrap() - real).abs() < 1.0);
    }

    /// A 119.88 Hz panel pairs 2 refreshes per vblank (59.94 Hz).
    #[test]
    fn measures_120_hz_panel_with_k_2() {
        let mut s = state(120.0);
        let real = 1e9 / 119.88;
        let base = 1_000_000_000u64;
        for frame in 0..1000u64 {
            s.note_displayed(base + (frame as f64 * 2.0 * real).round() as u64);
        }
        assert!((s.refresh() - real).abs() < 1.0);
        assert!((s.vblank_nanos().unwrap() - 2.0 * real).abs() < 2.0);
    }

    /// A 5-second pause mid-run is skipped instead of corrupting the refresh count via
    /// rounding against a slightly inaccurate nominal seed.
    #[test]
    fn pause_gap_does_not_corrupt_refresh_count() {
        let mut s = state(60.0);
        let real = 1e9 / 59.846;
        let mut t: f64 = 1_000_000_000.0;
        for _ in 0..50 {
            s.note_displayed(t.round() as u64);
            t += 2.0 * real;
        }
        // 5-second pause (would drift ~0.8 refreshes against 60.000 Hz nominal)
        t += 5_000_000_000.0;
        for _ in 0..500 {
            s.note_displayed(t.round() as u64);
            t += 2.0 * real;
        }
        assert!(
            (s.refresh() - real).abs() < 1.0,
            "pause corrupted refresh: measured {} ns, real {real}",
            s.refresh()
        );
    }

    /// Sub-tick fractional carry keeps long-term vblank period exact within 1 tick.
    #[test]
    fn fractional_carry_matches_long_term_period() {
        let mut s = state(60.0);
        let real = 1e9 / 59.846;
        let base = 1_000_000_000u64;
        for frame in 0..200u64 {
            s.note_displayed(base + (frame as f64 * real).round() as u64);
        }
        let expected_period = s.vblank_nanos().unwrap() / TICKS_NANOS;
        let total_ticks: u64 = (0..6000).map(|_| s.next_period_ticks().unwrap()).sum();
        let expected_total = (6000.0 * expected_period).floor() as u64;
        assert!(
            total_ticks.abs_diff(expected_total) <= 1,
            "got {total_ticks}, expected {expected_total}"
        );
    }

    /// Keep measured panel drift, but never pace the guest at 50, 72 or 108/2 Hz.
    #[test]
    fn whole_refreshes_only() {
        for (hz, k) in [
            (59.812, 1.0),
            (59.94, 1.0),
            (60.0, 1.0),
            (60.7298, 1.0),
            (119.88, 2.0),
            (120.0, 2.0),
            (121.46, 2.0),
            (239.76, 4.0),
        ] {
            let s = state(hz);
            assert_eq!(s.vblank_nanos(), Some(k * s.nominal), "{hz} Hz");
        }
        for hz in [48., 50., 59., 61., 72., 90., 108., 118., 122., 144., 165.] {
            assert_eq!(state(hz).next_period_ticks(), None, "{hz} Hz");
        }
    }

    #[test]
    fn an_off_rate_sample_falls_back_without_stopping_measurement() {
        let mut s = state(120.0);
        assert!(s.next_period_ticks().is_some());
        s.note_displayed(1_000_000_000);
        s.note_displayed(1_009_259_259); // First interval suggests 108 Hz.
        assert!(s.next_period_ticks().is_none());
        s.note_displayed(1_016_666_667); // Two intervals average 120 Hz.
        assert_eq!(s.refreshes, 2);
        assert!(s.next_period_ticks().is_some());

        s.reset(0);
        assert!(s.next_period_ticks().is_none());
        s.reset(20_000_000); // 50 Hz swapchain
        assert!(s.next_period_ticks().is_none());
        s.reset(16_666_667);
        assert_eq!(s.next_period_ticks(), Some(166_666));
    }

    /// Invalid nominal values and zero/non-monotonic timestamps are ignored safely.
    #[test]
    fn rejects_invalid_nominal_and_zero_timestamps() {
        let mut s = state(60.0);
        s.reset(0);
        assert!(s.next_period_ticks().is_none());
        s.reset(100); // > 500 Hz, bogus
        assert!(s.vblank_nanos().is_none());

        let mut s = state(60.0);
        s.note_displayed(0);
        assert_eq!(s.refreshes, 0);
        s.note_displayed(1_000_000_000);
        s.note_displayed(900_000_000); // backwards
        assert_eq!(s.refreshes, 0);
    }
}
