//! The guest's vblank on the display's vsync.
//!
//! The way Android schedules a frame: its Choreographer calls the app back "when the
//! application should begin rendering the next frame" (NDK Choreographer reference); the
//! app (`VsyncFeed`) passes each call's frame time and the system's vsync period (the step
//! between two consecutive frame timelines' expected presentation times, API 33). The guest's
//! vblank falls on every k-th of those vsyncs (`note_vsync`, `next_vblank`), k the whole
//! number of vsyncs in a 60 Hz period. The app says when the feed stops (`vsync_stopped`).
//!
//! Without vsync callbacks (API before 33 gives no period, headless runs give none), the
//! period alone comes from the panel's measured refresh below (`vblank_period_ticks`):
//!
//! The title paces its frames by the vblank interrupt (Fable II: a frame every second one at
//! 60 Hz). A vblank on its own 60.000 Hz timer drifts against the panel's real refresh, so
//! every few seconds a frame stayed on screen one refresh longer: "short frames followed by
//! long frames are perceived by the player as stuttering" (Android frame pacing guide,
//! developer.android.com/games/sdk/frame-pacing). The Odin 3 reports a 60.000 Hz refresh
//! cycle (vkGetRefreshCycleDurationGOOGLE) while its vsyncs came at 59.846 Hz, so the nominal
//! duration does not do: the period is measured from the times frames reached the screen
//! (VK_GOOGLE_display_timing actualPresentTime, CLOCK_MONOTONIC), each one a panel refresh.
//!
//! The measure: between consecutive display times, the whole number of refreshes (the
//! interval over the current estimate, rounded; the nominal duration seeds it); the period is
//! all the time between the first and the latest display time over all those refreshes. No
//! filter or weight: the estimate only gets a longer baseline.
//!
//! The vblank period is k refreshes, k the whole number nearest to the refreshes in a 60 Hz
//! period (1 at 60 Hz, 2 at 120 Hz). Its phase is left alone: the vblank goes on from where it
//! was with the new period. A panel whose refreshes per 60 Hz period lie nearer a half than a
//! whole number (90 Hz: 1.5) has no such k and keeps the 60 Hz timer, as do runs without
//! display times (headless).

use std::sync::Mutex;
use std::time::Instant;

/// The guest's vblank period: 60 Hz
const VBLANK_NANOS: f64 = 1e9 / 60.0;
/// Refreshes per 60 Hz period this far from a whole number lie nearer a half (halfway
/// between a whole number and a half)
const WHOLE_LIMIT: f64 = 0.25;

/// The app's vsyncs: the latest, the system's period, the vsyncs counted since the first
struct Vsync {
    latest: Instant,
    period: f64,
    count: u64,
}

static VSYNC: Mutex<Option<Vsync>> = Mutex::new(None);

/// The whole number of `period`s in a 60 Hz period, None when that number lies nearer a half
fn refreshes_per_vblank(period: f64) -> Option<f64> {
    if period <= 0.0 {
        return None;
    }
    let ratio = VBLANK_NANOS / period;
    let k = ratio.round();
    (k >= 1.0 && (ratio - k).abs() < WHOLE_LIMIT).then_some(k)
}

/// An app vsync at `vsync`, the system's vsync period `period_nanos` (0: unknown, the panel's
/// measured refresh stands in)
pub fn note_vsync(vsync: Instant, period_nanos: u64) {
    let measured = STATE.lock().unwrap_or_else(|e| e.into_inner()).refresh();
    let mut feed = VSYNC.lock().unwrap_or_else(|e| e.into_inner());
    let period = if period_nanos > 0 { period_nanos as f64 } else { measured };
    match feed.as_mut() {
        Some(last) if vsync > last.latest && period > 0.0 => {
            let interval = vsync.duration_since(last.latest).as_nanos() as f64;
            last.count += (interval / period).round().max(1.0) as u64;
            last.latest = vsync;
            last.period = period;
        }
        Some(_) => {}
        None => *feed = Some(Vsync { latest: vsync, period, count: 0 }),
    }
}

/// The app's vsyncs stopped (app paused): vblanks go back to the timer
pub fn vsync_stopped() {
    *VSYNC.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// The first vblank after `now` on the vsync grid (every k-th vsync); None without vsyncs
pub fn next_vblank(now: Instant) -> Option<Instant> {
    let feed = VSYNC.lock().unwrap_or_else(|e| e.into_inner());
    let vsync = feed.as_ref()?;
    let k = refreshes_per_vblank(vsync.period)?;
    let step = k * vsync.period;
    let anchor = vsync.latest.checked_sub(std::time::Duration::from_nanos(((vsync.count % k as u64) as f64 * vsync.period) as u64))?;
    let since = now.saturating_duration_since(anchor).as_nanos() as f64;
    let steps = (since / step).floor() + 1.0;
    Some(anchor + std::time::Duration::from_nanos((steps * step) as u64))
}

struct State {
    /// The nominal refresh duration (seeds the count of the first intervals)
    nominal: f64,
    /// The first and the latest display time, and the refreshes counted between them
    first: Option<Instant>,
    latest: Option<Instant>,
    refreshes: u64,
    /// Fraction of a 100 ns tick carried from one vblank period to the next
    carry: f64,
}

static STATE: Mutex<State> = Mutex::new(State { nominal: 0.0, first: None, latest: None, refreshes: 0, carry: 0.0 });

impl State {
    /// The refresh period measured so far (the nominal one before two display times)
    fn refresh(&self) -> f64 {
        match (self.first, self.latest) {
            (Some(first), Some(latest)) if self.refreshes > 0 => {
                latest.duration_since(first).as_nanos() as f64 / self.refreshes as f64
            }
            _ => self.nominal,
        }
    }

    /// The vblank period in nanoseconds, None without a whole k
    fn vblank_nanos(&self) -> Option<f64> {
        let refresh = self.refresh();
        refreshes_per_vblank(refresh).map(|k| k * refresh)
    }
}

/// The swapchain's nominal refresh duration (nanoseconds); 0 when presenting stopped: the
/// measure starts over
pub fn set_nominal_refresh(nanos: u64) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    *state = State { nominal: nanos as f64, first: None, latest: None, refreshes: 0, carry: state.carry };
}

/// A presented frame reached the screen at `displayed` (a panel refresh)
pub fn note_displayed(displayed: Instant) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(latest) = state.latest else {
        state.first = Some(displayed);
        state.latest = Some(displayed);
        return;
    };
    if displayed <= latest {
        return;
    }
    let refresh = state.refresh();
    if refresh <= 0.0 {
        return;
    }
    let interval = displayed.duration_since(latest).as_nanos() as f64;
    state.refreshes += (interval / refresh).round().max(1.0) as u64;
    state.latest = Some(displayed);
}

/// The next vblank period in 100 ns ticks (the fraction carried to the next one); None: keep
/// the 60 Hz timer
pub fn vblank_period_ticks() -> Option<u64> {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let ticks = state.vblank_nanos()? / 100.0 + state.carry;
    let whole = ticks.floor();
    state.carry = ticks - whole;
    Some(whole as u64)
}

/// One report line: the vsync feed, the refresh measured and the vblank period used
pub fn summary() -> String {
    let feed = match VSYNC.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        Some(v) => format!("vsync feed: period {:.4} ms ({:.4} Hz), {} vsyncs; ", v.period / 1e6, 1e9 / v.period.max(1.0), v.count),
        None => "vsync feed: none; ".into(),
    };
    feed + &timing_summary()
}

fn timing_summary() -> String {
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if state.nominal <= 0.0 {
        return "vblank: 60 Hz timer (no display times)".into();
    }
    let measured = if state.refreshes > 0 {
        format!("{:.4} Hz measured over {} refreshes", 1e9 / state.refresh(), state.refreshes)
    } else {
        "not measured yet".into()
    };
    match state.vblank_nanos() {
        Some(period) => format!(
            "vblank: display nominal {:.3} Hz, {measured}; vblank every {:.4} ms ({:.4} Hz)",
            1e9 / state.nominal,
            period / 1e6,
            1e9 / period
        ),
        None => format!("vblank: display nominal {:.3} Hz, {measured}; no whole number of refreshes per 60 Hz period: 60 Hz timer", 1e9 / state.nominal),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn state(nominal_hz: f64) -> State {
        State { nominal: 1e9 / nominal_hz, first: None, latest: None, refreshes: 0, carry: 0.0 }
    }

    /// Display times of a 59.846 Hz panel two refreshes apart (a 30 frames/s title) measure
    /// its period although the nominal duration says 60 Hz
    #[test]
    fn measures_the_real_refresh() {
        let mut s = state(60.0);
        let real = 1e9 / 59.846;
        let start = Instant::now();
        for frame in 0..2000u64 {
            let displayed = start + Duration::from_nanos((frame as f64 * 2.0 * real) as u64);
            let Some(latest) = s.latest else {
                s.first = Some(displayed);
                s.latest = Some(displayed);
                continue;
            };
            let interval = displayed.duration_since(latest).as_nanos() as f64;
            s.refreshes += (interval / s.refresh()).round().max(1.0) as u64;
            s.latest = Some(displayed);
        }
        assert!((s.refresh() - real).abs() < 1.0, "measured {} ns, real {real}", s.refresh());
        assert!((s.vblank_nanos().unwrap() - real).abs() < 1.0);
    }

    /// A 120 Hz vsync feed with the system's period: the vblank falls on every second vsync
    #[test]
    fn vblank_on_every_second_vsync_at_120_hz() {
        let period = 1e9 / 120.0;
        let start = Instant::now();
        let at = |n: u64| start + Duration::from_nanos((n as f64 * period) as u64);
        for n in 0..10 {
            note_vsync(at(n), period as u64);
        }
        // After vsync 9: vsyncs 0, 2, 4.. are the grid, so the next vblank is vsync 10
        let next = next_vblank(at(9) + Duration::from_micros(100)).expect("on the vsync grid");
        let error = next.max(at(10)) - next.min(at(10));
        assert!(error < Duration::from_micros(2), "off the vsync by {error:?}");
        vsync_stopped();
        assert!(next_vblank(at(9)).is_none());
    }

    /// 60 and 120 Hz panels give k = 1 and 2; 90 Hz (1.5 refreshes per 60 Hz period) none
    #[test]
    fn whole_refreshes_only() {
        assert_eq!(state(60.0).vblank_nanos().map(|p| (p / 1e3).round()), Some(16_667.0));
        assert_eq!(state(120.0).vblank_nanos().map(|p| (p / 1e3).round()), Some(16_667.0));
        assert!(state(90.0).vblank_nanos().is_none());
    }
}
