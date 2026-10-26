//! One game running in the core for the app: loaded from a dump path, run in slices of real
//! time on the caller's thread, its frames shown in a window.
//!
//! Every presented frame (a new VdSwap) is taken from the copy of the front buffer the
//! renderer makes at the end of each frame (no extra GPU wait) and left for the display thread
//! (`window::Display`), at most `MAX_SHOWN_PER_SECOND` a second.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use frey_formats::game;
use frey_formats::storage::{FileStorage, ReadAt};
use frey_formats::volume::Volume;
use frey_formats::xex::Xex;
use frey_system::kernel::input::Controls;
use frey_system::{Stop, System};

use crate::window::{Display, Frame};

/// Instructions per `System::run` call: short enough to check the clock and frames often.
const SLICE_STEPS: u64 = 2_000_000;
/// Frames shown per second at most; presented frames in between are not read back.
const MAX_SHOWN_PER_SECOND: u32 = 60;

pub struct Session {
    system: System,
    /// The renderer's device, for the report.
    renderer: String,
    /// Set from the UI thread while `run` goes on the emulation thread.
    display: Arc<Mutex<Option<Display>>>,
    /// The controller as the app last set it (any thread); copied to pad 0 between slices
    controls: Arc<Mutex<Controls>>,
    /// Frames the GPU presented (swap markers executed), readable from any thread.
    presented: Arc<AtomicU64>,
    /// Swaps counted when the last frame was shown.
    shown_swaps: u64,
    last_shown: Option<Instant>,
    frames_shown: u64,
    stop: Option<String>,
    running_time: Duration,
    /// The previous report's snapshot (frames, running time, host ns per guest thread): the
    /// report shows what happened since, so a movie and a menu read apart
    last_report: Option<(u64, Duration, std::collections::HashMap<u32, u64>, u64)>,
    /// The per-window lines so far (the newest `HISTORY_LINES`), oldest first
    history: std::collections::VecDeque<String>,
}

/// Window lines kept in the report (about two minutes at one report a second)
const HISTORY_LINES: usize = 120;

fn load(path: &Path) -> Result<(Xex, Option<Arc<dyn Volume>>), String> {
    let error = |e: frey_formats::Error| e.to_string();
    if let Some(dump) = game::open(path).map_err(error)? {
        let volume: Arc<dyn Volume> = Arc::from(dump.open_volume().map_err(error)?);
        let xex = Xex::read(volume.open(game::EXECUTABLE).map_err(error)?.as_ref())
            .map_err(error)?;
        return Ok((xex, Some(volume)));
    }
    let storage: Arc<dyn ReadAt> = Arc::new(FileStorage::open(path).map_err(error)?);
    Ok((Xex::read(storage.as_ref()).map_err(error)?, None))
}

impl Session {
    /// Loads the dump at `path` (folder, disc image, package or a bare XEX) with the Vulkan
    /// renderer.
    pub fn open(path: &Path) -> Result<Self, String> {
        let (xex, disc) = load(path)?;
        let mut system = System::load(&xex, disc).map_err(|e| format!("load: {e:?}"))?;
        let renderer = frey_vulkan::renderer::VulkanRenderer::new()?;
        let name = renderer.device_name().to_string();
        system.kernel.graphics.processor.renderer = Some(Box::new(renderer));
        Ok(Self {
            system,
            renderer: name,
            display: Arc::default(),
            presented: Arc::default(),
            controls: Arc::default(),
            shown_swaps: 0,
            last_shown: None,
            frames_shown: 0,
            stop: None,
            running_time: Duration::ZERO,
            last_report: None,
            history: Default::default(),
        })
    }

    /// Where frames go, settable from any thread while the session runs.
    pub fn display(&self) -> Arc<Mutex<Option<Display>>> {
        self.display.clone()
    }

    /// Where the app puts the controller state, from any thread.
    pub fn controls(&self) -> Arc<Mutex<Controls>> {
        self.controls.clone()
    }

    /// The presented-frame counter, for the FPS counter on the UI thread.
    pub fn presented(&self) -> Arc<AtomicU64> {
        self.presented.clone()
    }

    /// Runs for about `time`; false once the game has stopped.
    pub fn run(&mut self, time: Duration) -> bool {
        if self.stop.is_some() {
            return false;
        }
        let started = Instant::now();
        while started.elapsed() < time {
            let controls = *self
                .controls
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            self.system.kernel.input.pads[0].apply(controls);
            let stop = self.system.run(SLICE_STEPS);
            self.show_new_frame();
            self.presented
                .store(self.system.kernel.graphics.processor.frames, Ordering::Relaxed);
            if !matches!(stop, Stop::StepLimit) {
                self.stop = Some(format!("{stop:?}"));
                break;
            }
        }
        self.running_time += started.elapsed();
        self.stop.is_none()
    }

    fn show_new_frame(&mut self) {
        let swaps = self.system.kernel.graphics.swaps_requested;
        if swaps == self.shown_swaps || self.lock_display().is_none() {
            return;
        }
        let interval = Duration::from_secs(1) / MAX_SHOWN_PER_SECOND;
        if self.last_shown.is_some_and(|last| last.elapsed() < interval) {
            return;
        }
        self.shown_swaps = swaps;
        self.last_shown = Some(Instant::now());
        if let Some(frame) = self.front_buffer() {
            self.frames_shown += 1;
            if let Some(display) = self.lock_display().as_ref() {
                display.show(&Arc::new(frame));
            }
        }
    }

    fn lock_display(&self) -> std::sync::MutexGuard<'_, Option<Display>> {
        self.display.lock().unwrap_or_else(|poison| poison.into_inner())
    }

    /// The front buffer of the last frame the GPU finished (copied at its end).
    fn front_buffer(&mut self) -> Option<Frame> {
        let renderer = self.system.kernel.graphics.processor.renderer.as_mut()?;
        let (width, height, rgba) = renderer.latest_frame()?;
        Some(Frame {
            width,
            height,
            rgba,
        })
    }

    pub fn report(&mut self) -> String {
        let graphics = &self.system.kernel.graphics;
        let seconds = self.running_time.as_secs_f64().max(1e-9);
        let mut lines = vec![
            format!("renderer: {}", self.renderer),
            format!(
                "frames: {} presented, {} shown, {:.1} presented/s",
                graphics.processor.frames,
                self.frames_shown,
                graphics.processor.frames as f64 / seconds
            ),
            format!(
                "cpu: {} instructions in {:.1} s ({:.0} M/s)",
                self.system.retired_instructions,
                seconds,
                self.system.retired_instructions as f64 / seconds / 1e6
            ),
        ];
        // Since the previous report: frames per second and where host time went by thread
        let threads: std::collections::HashMap<u32, u64> = self
            .system
            .thread_time
            .iter()
            .map(|(&thread, &(_, _, nanos))| (thread, nanos))
            .collect();
        if let Some((frames, time, previous, graphics_before)) = &self.last_report {
            let window = self.running_time.saturating_sub(*time).as_secs_f64().max(1e-9);
            let mut shares: Vec<(u32, f64)> = threads
                .iter()
                .map(|(&thread, &nanos)| {
                    let before = previous.get(&thread).copied().unwrap_or(0);
                    (thread, nanos.saturating_sub(before) as f64 / 1e9 / window)
                })
                .filter(|(_, share)| *share > 0.01)
                .collect();
            shares.sort_by(|a, b| b.1.total_cmp(&a.1));
            let listed: Vec<String> = shares
                .iter()
                .take(6)
                .map(|(thread, share)| format!("t{thread} {:.0}%", share * 100.0))
                .collect();
            if self.history.len() == HISTORY_LINES {
                self.history.pop_front();
            }
            let graphics_share =
                self.system.graphics_nanos.saturating_sub(*graphics_before) as f64 / 1e9 / window;
            self.history.push_back(format!(
                "{:>6.1} s: {:>5.1} frames/s; GPU commands+renderer {:.0}%; host time by guest thread (incl. renderer): {}",
                self.running_time.as_secs_f64(),
                (graphics.processor.frames - frames) as f64 / window,
                graphics_share * 100.0,
                listed.join(", ")
            ));
        }
        if let Some(stop) = &self.stop {
            lines.push(format!("stopped: {stop}"));
        }
        if let Some(renderer) = &graphics.processor.renderer {
            lines.push(renderer.report());
        }
        for (warning, count) in &graphics.processor.warnings {
            lines.push(format!("missing {count} x {warning}"));
        }
        self.last_report = Some((
            graphics.processor.frames,
            self.running_time,
            threads,
            self.system.graphics_nanos,
        ));
        lines.push("history (running time: frames/s, host time by guest thread):".into());
        lines.extend(self.history.iter().cloned());
        lines.join("\n")
    }
}
