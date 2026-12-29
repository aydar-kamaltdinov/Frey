// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Frame pacing at the command processor's PM4 swap markers. Each executable
//! starts with a fresh clock and no previous frame. The live line and optional
//! per-second report count a gap in the window containing its second marker.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use frey_gpu::command_processor::CommandProcessor;

pub(super) const LATE_GAP_MS: u64 = 40;
const REPORT_GAP_MS: u64 = 50;

#[derive(Default)]
pub(super) struct Window {
    pub frames: u64,
    pub intervals: u64,
    pub longest: Duration,
    pub late: u64,
}

impl Window {
    fn record(&mut self, gap: Option<Duration>, threshold_ms: u64) {
        self.frames += 1;
        if let Some(gap) = gap {
            self.intervals += 1;
            self.longest = self.longest.max(gap);
            self.late += u64::from(gap > Duration::from_millis(threshold_ms));
        }
    }
}

#[derive(Default)]
struct Samples {
    previous: Option<Duration>,
    live: Window,
    seconds: Option<Vec<(u64, Window)>>,
}

impl Samples {
    fn frame(&mut self, at: Duration) {
        let gap = self.previous.replace(at).map(|last| at - last);
        self.live.record(gap, LATE_GAP_MS);
        if let Some(seconds) = &mut self.seconds {
            let second = at.as_secs();
            if seconds.last().is_none_or(|(n, _)| *n != second) {
                seconds.push((second, Window::default()));
            }
            seconds.last_mut().unwrap().1.record(gap, REPORT_GAP_MS);
        }
    }
}

/// The CLI takes a snapshot without locking the command processor. Never
/// hold the samples lock while printing or querying the system.
pub(super) struct Pacing(Arc<Mutex<Samples>>);

impl Pacing {
    pub fn attach(cp: &mut CommandProcessor) -> Self {
        let samples = Arc::new(Mutex::new(Samples {
            seconds: std::env::var("FREY_PACING").is_ok().then(Vec::new),
            ..Samples::default()
        }));
        let writer = samples.clone();
        let start = Instant::now();
        cp.on_frame = Some(Box::new(move |_| {
            let at = start.elapsed();
            writer.lock().unwrap_or_else(|e| e.into_inner()).frame(at);
        }));
        Self(samples)
    }

    pub fn take_window(&self) -> Window {
        let mut samples = self.0.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut samples.live)
    }

    pub fn report(&self) {
        let seconds = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .seconds
            .take();
        let Some(seconds) = seconds else { return };
        println!("pacing (second: frames, longest interval ms, intervals > {REPORT_GAP_MS} ms):");
        for (second, window) in seconds {
            println!(
                "  {second:>4}: {:>3} {:>6.1} {:>3}",
                window.frames,
                window.longest.as_secs_f64() * 1e3,
                window.late,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_window_keeps_the_previous_marker_but_a_new_title_does_not() {
        let pacing = Pacing(Arc::default());
        let frame = |ms| pacing.0.lock().unwrap().frame(Duration::from_millis(ms));
        frame(0);
        frame(40);
        let first = pacing.take_window();
        assert_eq!((first.frames, first.intervals, first.late), (2, 1, 0));
        frame(81);
        let next = pacing.take_window();
        assert_eq!((next.frames, next.intervals, next.late), (1, 1, 1));
        assert_eq!(next.longest, Duration::from_millis(41));
        let mut fresh = Samples::default();
        fresh.frame(Duration::from_millis(200));
        assert_eq!((fresh.live.frames, fresh.live.intervals), (1, 0));
        assert!(fresh.seconds.is_none());
    }

    #[test]
    fn report_includes_the_partial_second_and_uses_its_own_threshold() {
        let mut samples = Samples {
            seconds: Some(Vec::new()),
            ..Samples::default()
        };
        for ms in [950, 1000, 1051] {
            samples.frame(Duration::from_millis(ms));
        }
        let rows = samples.seconds.unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].0, rows[0].1.frames), (0, 1));
        let (second, last) = &rows[1];
        assert_eq!(
            (*second, last.frames, last.intervals, last.late),
            (1, 2, 2, 1)
        );
        assert_eq!(last.longest, Duration::from_millis(51));
        assert_eq!(samples.live.late, 2);
    }
}
