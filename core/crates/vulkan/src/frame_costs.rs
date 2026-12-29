// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Where a long frame's time went on the GPU thread, for finding stutters: at each frame end the
//! renderer compares its counters with the previous frame end, and a frame that took longer
//! than `LONG_FRAME_MS` is described in the report (the last `KEPT` of them).
//!
//! The interval is the GPU thread's wall time between two frame ends: a long one with little
//! renderer work in it waited for the title (the emulated CPU, the kernel) or for the
//! recording thread.

use std::collections::VecDeque;

/// A frame longer than this is described: the freeze journal's hitch (`FREEZE_MS`)
pub(crate) const LONG_FRAME_MS: f64 = frey_gpu::freeze_journal::FREEZE_MS;
/// Long frames described at most (the latest)
const KEPT: usize = 64;

/// Nanoseconds on a monotonic clock, cheap enough to read around every draw: on ARM64 the
/// processor's counter (CNTVCT_EL0, user-readable on Linux, Android and macOS)
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn now_nanos() -> u64 {
    /// (first count, nanoseconds a count in 32.32 fixed point)
    static START: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    let count = || {
        let value: u64;
        // SAFETY: reads a counter register user mode may read; no memory, no flags
        unsafe {
            std::arch::asm!("mrs {}, cntvct_el0", out(reg) value, options(nomem, nostack, preserves_flags))
        };
        value
    };
    let &(first, scale) = START.get_or_init(|| {
        let frequency: u64;
        // SAFETY: as above, the counter's frequency register
        unsafe { std::arch::asm!("mrs {}, cntfrq_el0", out(reg) frequency, options(nomem, nostack, preserves_flags)) };
        (count(), ((1_000_000_000u128 << 32) / frequency.max(1) as u128) as u64)
    });
    ((count().wrapping_sub(first) as u128 * scale as u128) >> 32) as u64
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn now_nanos() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_nanos() as u64
}

/// Counters of the renderer, compared between frame ends
#[derive(Clone, Copy, Default)]
pub(crate) struct Counters {
    /// Host time inside the renderer's calls (draws, resolves, frame ends)
    pub busy: u64,
    pub shader_nanos: u64,
    pub shaders: u64,
    pub pipeline_nanos: u64,
    pub pipelines: u64,
    pub texture_nanos: u64,
    pub textures: u64,
    pub outputs: u64,
    pub submissions: u64,
    pub draws: u64,
    /// The recording thread's busy time
    pub recording: u64,
    /// The command processor's waits for the recorder to submit and for submitted fences.
    pub submission_waits: u64,
    pub fence_waits: u64,
    /// The recorder's waits for pipeline compilation.
    pub pipeline_waits: u64,
    /// Completed device timestamp intervals, in nanoseconds.
    pub gpu_work: u64,
}

/// GPU-thread wall time per frame. The phase totals are disjoint. Submission and
/// fence waits can happen inside any phase and are reported as nested durations.
#[derive(Default)]
pub(crate) struct UploadCosts {
    pub materialize: u64,
    pub watch: u64,
    pub read: u64,
    pub prepare: u64,
    pub image: u64,
    pub record: u64,
    pub submit_wait: u64,
    pub fence_wait: u64,
    pub longest: (u64, u32, u32, u32),
}

impl UploadCosts {
    fn describe(&self, total: u64) -> String {
        let (longest, format, width, height) = self.longest;
        if longest == 0 {
            return String::new();
        }
        let parts =
            self.materialize + self.watch + self.read + self.prepare + self.image + self.record;
        let ms = |ns: u64| ns as f64 / 1e6;
        format!(
            "; texture ms: materialize {:.2}, watch {:.2}, read {:.2}, prepare {:.2}, image {:.2}, record {:.2}, other {:.2}; included waits: submit {:.2}, fence {:.2}; longest {:.2} ms fmt {format} {width}x{height}",
            ms(self.materialize), ms(self.watch), ms(self.read), ms(self.prepare), ms(self.image),
            ms(self.record), ms(total.saturating_sub(parts)), ms(self.submit_wait), ms(self.fence_wait),
            ms(longest)
        )
    }
}

#[derive(Default)]
pub(crate) struct FrameCosts {
    pub(crate) uploads: UploadCosts,
    last_end: Option<std::time::Instant>,
    at_last_end: Counters,
    long_frames: u64,
    frames: u64,
    described: VecDeque<String>,
    /// The current second's start: time, counters, frames (`second_summary`)
    second: Option<(std::time::Instant, Counters, u64)>,
}

/// Length of a summary window (`second_summary`)
const SUMMARY_WINDOW: std::time::Duration = std::time::Duration::from_secs(1);

impl FrameCosts {
    /// A frame ended with the counters `now`
    /// `presenting`: frames reach a screen (else a long frame is the freeze, `freeze_journal`)
    pub(crate) fn frame_end(&mut self, now: Counters, frame: u64, presenting: bool) {
        self.frame_end_at(std::time::Instant::now(), now, frame, presenting);
    }

    fn frame_end_at(
        &mut self,
        time: std::time::Instant,
        now: Counters,
        frame: u64,
        presenting: bool,
    ) {
        let before = std::mem::replace(&mut self.at_last_end, now);
        let uploads = std::mem::take(&mut self.uploads);
        let Some(last) = self.last_end.replace(time) else {
            return;
        };
        self.frames += 1;
        self.second_summary(time, now);
        let interval = time.duration_since(last).as_secs_f64() * 1e3;
        if interval < LONG_FRAME_MS {
            return;
        }
        self.long_frames += 1;
        let ms = |nanos: u64| nanos as f64 / 1e6;
        let mut line = format!(
            "frame {frame}: {interval:.0} ms; outside the renderer (commands, waiting for the title) {:.1} ms; renderer {:.1} ms (submission wait {:.1} ms, fence wait {:.1} ms), shaders {} ({:.1} ms), pipelines {} ({:.1} ms), texture uploads {} ({:.1} ms), resolve outputs made {}, submissions {}, draws {}, recording thread {:.1} ms, pipeline waits reported {:.1} ms, completed device intervals {:.1} ms",
            (interval - ms(now.busy - before.busy)).max(0.0),
            ms(now.busy - before.busy),
            ms(now.submission_waits - before.submission_waits),
            ms(now.fence_waits - before.fence_waits),
            now.shaders - before.shaders,
            ms(now.shader_nanos - before.shader_nanos),
            now.pipelines - before.pipelines,
            ms(now.pipeline_nanos - before.pipeline_nanos),
            now.textures - before.textures,
            ms(now.texture_nanos - before.texture_nanos),
            now.outputs - before.outputs,
            now.submissions - before.submissions,
            now.draws - before.draws,
            ms(now.recording - before.recording),
            ms(now.pipeline_waits - before.pipeline_waits),
            ms(now.gpu_work - before.gpu_work),
        );
        line += &uploads.describe(now.texture_nanos - before.texture_nanos);
        let end = frey_gpu::freeze_journal::seconds();
        // Debugging (env FREY_LONG_FRAME_LOG=1): every long frame printed as it ends (frey-run
        // has no freeze journal)
        if std::env::var_os("FREY_LONG_FRAME_LOG").is_some() {
            eprintln!("long frame at {end:.2} s: {line}");
        }
        if !presenting {
            frey_gpu::freeze_journal::freeze(end - interval / 1e3, end);
        }
        frey_gpu::freeze_journal::note(end - interval / 1e3, end, || format!("GPU thread {line}"));
        if self.described.len() == KEPT {
            self.described.pop_front();
        }
        self.described.push_back(line);
    }

    /// Every second: where the GPU thread's time went a frame, and the GPU work the frames'
    /// submissions took by their own timestamps (not other processes' GPU work, which the
    /// driver's busy figure includes), for the report's history (`freeze_journal::set_second`)
    fn second_summary(&mut self, time: std::time::Instant, now: Counters) {
        let Some((start, before, frames)) = self.second else {
            self.second = Some((time, now, self.frames));
            return;
        };
        let elapsed = time.duration_since(start);
        if elapsed < SUMMARY_WINDOW {
            return;
        }
        self.second = Some((time, now, self.frames));
        let count = (self.frames - frames).max(1) as f64;
        let per_frame = |nanos: u64| nanos as f64 / 1e6 / count;
        let interval = elapsed.as_secs_f64() * 1e3 / count;
        let renderer = per_frame(now.busy - before.busy);
        frey_gpu::freeze_journal::set_second(format!(
            "GPU thread a frame: commands and waiting for the title {:.1} ms, renderer {:.1} ms (submission wait {:.1} ms, fence wait {:.1} ms); recording thread {:.1} ms; summed device intervals {:.1} ms",
            (interval - renderer).max(0.0),
            renderer,
            per_frame(now.submission_waits - before.submission_waits),
            per_frame(now.fence_waits - before.fence_waits),
            per_frame(now.recording - before.recording),
            per_frame(now.gpu_work - before.gpu_work),
        ));
    }

    pub(crate) fn report(&self) -> String {
        let mut text = format!(
            "\n  GPU thread frames over {LONG_FRAME_MS:.0} ms: {} of {}",
            self.long_frames, self.frames
        );
        for line in &self.described {
            text += "\n    ";
            text += line;
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_waits_are_included_and_short_frames_reset_the_peak() {
        let mut costs = FrameCosts::default();
        costs.uploads.longest = (9_000_000, 6, 32, 32);
        costs.frame_end(Counters::default(), 1, true);
        assert!(costs.uploads.describe(0).is_empty());
        costs.uploads.longest = (5_000_000, 18, 512, 256);
        costs.uploads.watch = 1_000_000;
        costs.uploads.read = 3_000_000;
        costs.uploads.submit_wait = 2_000_000;
        let detail = costs.uploads.describe(5_000_000);
        assert!(detail.contains("other 1.00; included waits: submit 2.00"));
        assert!(detail.contains("longest 5.00 ms fmt 18 512x256"));
    }

    #[test]
    fn only_long_frames_are_described_with_their_own_costs() {
        use std::time::{Duration, Instant};

        let mut costs = FrameCosts::default();
        let start = Instant::now();
        let threshold = Duration::from_secs_f64(LONG_FRAME_MS / 1e3);
        let short_end = start + threshold - Duration::from_nanos(1);
        costs.frame_end_at(start, Counters::default(), 1, true);
        costs.frame_end_at(
            short_end,
            Counters {
                draws: 10,
                ..Default::default()
            },
            2,
            true,
        );
        assert_eq!(costs.long_frames, 0, "a short frame");
        costs.frame_end_at(
            short_end + threshold,
            Counters {
                draws: 25,
                pipelines: 2,
                submission_waits: 11_200_000,
                fence_waits: 3_400_000,
                ..Default::default()
            },
            3,
            true,
        );
        assert_eq!(costs.long_frames, 1);
        let line = costs.described.back().unwrap();
        assert!(
            line.contains("frame 3")
                && line.contains("pipelines 2")
                && line.contains("draws 15")
                && line.contains("submission wait 11.2 ms, fence wait 3.4 ms"),
            "{line}"
        );
    }
}
