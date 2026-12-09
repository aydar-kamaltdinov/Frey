// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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
use frey_system::kernel::graphics::Graphics;
use frey_system::kernel::input::Controls;
use frey_system::{Stop, System};

use crate::window::{Display, Frame};

/// Instructions per `System::run` call: short enough to check the clock and frames often.
const SLICE_STEPS: u64 = 2_000_000;
/// How often workers stop for the host's turn (`System::run_for`)
const HOST_TURN_EVERY: Duration = Duration::from_millis(50);
/// The same while the frames shown go through `show_new_frame`
const HOST_TURN_FOR_FRAMES: Duration = Duration::from_millis(16);
/// Frames shown per second at most; presented frames in between are not read back.
const MAX_SHOWN_PER_SECOND: u32 = 60;

pub struct Session {
    system: System,
    /// The sound output stream while the session lives (none on the desktop or without an
    /// audio device)
    #[cfg(target_os = "android")]
    _sound: Option<crate::sound::Sound>,
    /// The renderer's device, for the report.
    renderer: String,
    /// Set from the UI thread while `run` goes on the emulation thread.
    display: Arc<Mutex<Option<Display>>>,
    /// The controller as the app last set it (any thread); copied to pad 0 between slices
    controls: Arc<Mutex<Controls>>,
    /// Guest swap markers processed, readable from any thread.
    presented: Arc<AtomicU64>,
    /// A RenderDoc capture asked for from the UI thread, taken by `run`
    capture: Arc<std::sync::atomic::AtomicBool>,
    /// RenderDoc capture requests: refused (RenderDoc not in the process), taken
    captures: [u32; 2],
    /// Last VdSwap request seen by a UI poll while native presentation was active.
    native_swaps_seen: u64,
    /// Last completed guest swap handed to the CPU display.
    cpu_frame_shown: u64,
    last_shown: Option<Instant>,
    native_swap_observations: u64,
    cpu_frames_queued: u64,
    /// Shown frames that were (almost) all black after the first lit one: running time and
    /// the swap count then (the latest `BLACK_FRAMES_LISTED`), and how many in all
    black_frames: std::collections::VecDeque<(Duration, u64)>,
    black_frame_count: u64,
    /// The latest frames handed to the display (it queues a few)
    recent_frames: std::collections::VecDeque<Arc<Frame>>,
    lit_frame_seen: bool,
    stop: Option<String>,
    running_time: Duration,
    /// The previous report's snapshot (frames, running time, host ns per guest thread): the
    /// report shows what happened since, so a movie and a menu read apart
    last_report: Option<(u64, Duration, frey_gpu::fast_hash::FastMap<u32, u64>, u64)>,
    /// The per-window lines so far (the newest `HISTORY_LINES`), oldest first
    history: std::collections::VecDeque<String>,
    /// Device temperatures and clocks added to each history line
    heat: frey_system::device_heat::DeviceHeat,
    /// The kernel's log and file requests written to the app's log so far
    log_lines: crate::log_lines::LogLines,
}

/// Shown frames kept until the display (which queues up to 3) has surely let go of them
const RECENT_FRAMES: usize = 5;
/// Black shown frames listed in the report
const BLACK_FRAMES_LISTED: usize = 32;
/// Points sampled across a shown frame (a grid), and the brightest channel value they may
/// all stay below to count as black
const BLACK_GRID: usize = 16;
const BLACK_LEVEL: u8 = 8;

/// Window lines kept in the report (20 minutes of one-second lines: a whole run, so heat and
/// throttling over time stay visible)
const HISTORY_LINES: usize = 1200;
/// Interval between lightweight per-second history samples recorded during `Session::run`.
const HISTORY_INTERVAL: Duration = Duration::from_secs(1);

/// Keep polling an executed swap until the picture with its own sequence is ready.
fn next_cpu_frame<T>(
    shown: &mut u64,
    executed: u64,
    read: impl FnOnce(u64) -> Option<(u64, T)>,
) -> Option<(u64, T)> {
    if executed <= *shown {
        return None;
    }
    let (sequence, frame) = read(*shown)?;
    if sequence <= *shown {
        return None;
    }
    *shown = sequence;
    Some((sequence, frame))
}

#[cfg(test)]
mod tests {
    use super::next_cpu_frame;

    #[test]
    fn an_older_readback_does_not_consume_a_newer_executed_swap() {
        let mut shown = 6;
        // Swap 8's marker executed, but only swap 7's readback has retired.
        let executed = 8;
        let older = next_cpu_frame(&mut shown, executed, |after| {
            assert_eq!(after, 6);
            Some((7, [7u8; 4]))
        });
        assert_eq!(older, Some((7, [7; 4])));
        assert_eq!(shown, 7);

        assert_eq!(
            next_cpu_frame(&mut shown, executed, |_| Some((7, [7; 4]))),
            None
        );
        let newer = next_cpu_frame(&mut shown, executed, |after| {
            assert_eq!(after, 7);
            Some((8, [8u8; 4]))
        });
        assert_eq!(newer, Some((8, [8; 4])));
        assert_eq!(shown, 8);
        assert_eq!(
            next_cpu_frame::<[u8; 4]>(&mut shown, executed, |_| panic!("duplicate readback")),
            None
        );
    }
}

fn load(path: &Path) -> Result<(Xex, Option<Arc<dyn Volume>>), String> {
    let error = |e: frey_formats::Error| e.to_string();
    if let Some(dump) = game::open(path).map_err(error)? {
        let volume: Arc<dyn Volume> = Arc::from(dump.open_volume().map_err(error)?);
        let xex =
            Xex::read(volume.open(game::EXECUTABLE).map_err(error)?.as_ref()).map_err(error)?;
        return Ok((xex, Some(volume)));
    }
    let storage: Arc<dyn ReadAt> = Arc::new(FileStorage::open(path).map_err(error)?);
    Ok((Xex::read(storage.as_ref()).map_err(error)?, None))
}

/// Everything a loaded executable needs before it runs in the app: the live view, the Vulkan
/// renderer (or its recording) and the GPU thread; the renderer's device name
fn prepare(system: &mut System) -> Result<String, String> {
    // The live view on the device's loopback (reach it with adb forward); a busy port only
    // leaves it off
    let _ = system.start_live(frey_system::live::DEFAULT_PORT, "");
    let renderer = frey_vulkan::renderer::VulkanRenderer::new()?;
    let name = renderer.device_name().to_string();
    system
        .kernel
        .graphics
        .attach_renderer(match recording_spec() {
            Some((path, when, frames)) => {
                let after = match when {
                    When::Seconds(seconds) => Duration::from_secs_f64(seconds),
                    _ => Duration::ZERO,
                };
                let recorder = frey_gpu::replay::RecordingRenderer::new(
                    Box::new(renderer),
                    &path,
                    after,
                    frames,
                );
                Box::new(match when {
                    When::File(trigger) => recorder.when_file(&trigger),
                    When::Frames(frame) => recorder.after_frames(frame),
                    When::Seconds(_) => recorder,
                })
            }
            None => Box::new(renderer),
        });
    if frey_system::gpu_thread::wanted() {
        system.start_gpu_thread();
    }
    Ok(name)
}

impl Session {
    /// Loads the dump at `path` (folder, disc image, package or a bare XEX) with the Vulkan
    /// renderer.
    pub fn open(path: &Path) -> Result<Self, String> {
        let (xex, disc) = load(path)?;
        // The freeze journal starts fresh with each title session
        frey_gpu::freeze_journal::reset();
        frey_gpu::freeze_journal::start_host_probe();
        let mut system = System::load(&xex, disc).map_err(|e| format!("load: {e:?}"))?;
        // The app shows sign-in prompts (a name field with the system keyboard)
        system
            .kernel
            .profiles
            .signin
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .host = true;
        let name = prepare(&mut system)?;
        #[cfg(target_os = "android")]
        let sound = crate::sound::Sound::start(system.kernel.audio.output.clone());
        let controls: Arc<Mutex<Controls>> = Arc::default();
        system.controls = Some(controls.clone());
        Ok(Self {
            #[cfg(target_os = "android")]
            _sound: sound,
            system,
            renderer: name,
            display: Arc::default(),
            presented: Arc::default(),
            capture: Arc::default(),
            captures: [0; 2],
            controls,
            native_swaps_seen: 0,
            cpu_frame_shown: 0,
            last_shown: None,
            native_swap_observations: 0,
            cpu_frames_queued: 0,
            black_frames: Default::default(),
            black_frame_count: 0,
            recent_frames: Default::default(),
            lit_frame_seen: false,
            stop: None,
            running_time: Duration::ZERO,
            last_report: None,
            history: Default::default(),
            heat: frey_system::device_heat::DeviceHeat::find(),
            log_lines: Default::default(),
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

    /// The sign-in prompt the app answers, from any thread.
    pub fn signin(&self) -> Arc<Mutex<frey_system::kernel::profiles::SigninExchange>> {
        self.system.kernel.profiles.signin.clone()
    }

    /// The presented-frame counter, for the FPS counter on the UI thread.
    pub fn presented(&self) -> Arc<AtomicU64> {
        self.presented.clone()
    }

    /// A title that starts another executable in its place (XamLoaderLaunchTitle, Far Cry 4's
    /// installer starting the game): the new one is loaded from the same disc with the launch
    /// data and the packages the title made, and keeps the app's sign-in exchange, sound
    /// output and controller. False when the title asked for none; a load failure stops the
    /// session with its reason
    fn relaunch(&mut self) -> Option<bool> {
        let launch = match self.system.take_launch()? {
            Ok(launch) => launch,
            Err(error) => {
                self.stop = Some(format!("launch: {error}"));
                return Some(false);
            }
        };
        eprintln!("frey: the title starts {:?} in its place", launch.path);
        let signin = self.system.kernel.profiles.signin.clone();
        let output = self.system.kernel.audio.output.clone();
        // The old executable's renderer and GPU thread go before the new ones start
        self.system.release_graphics();
        let mut system = match System::load_launch(launch) {
            Ok(system) => system,
            Err(error) => {
                self.stop = Some(format!("launch: load: {error:?}"));
                return Some(false);
            }
        };
        system.kernel.profiles.signin = signin;
        system.kernel.audio.output = output;
        match prepare(&mut system) {
            Ok(name) => self.renderer = name,
            Err(error) => {
                self.stop = Some(format!("launch: renderer: {error}"));
                return Some(false);
            }
        }
        system.controls = Some(self.controls.clone());
        self.system = system;
        self.native_swaps_seen = 0;
        self.cpu_frame_shown = 0;
        self.native_swap_observations = 0;
        self.cpu_frames_queued = 0;
        Some(true)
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
            if self.capture.swap(false, Ordering::Relaxed) {
                let taken = self.request_capture();
                self.captures[taken as usize] += 1;
            }
            // A picture copied here needs the host's turn for each frame
            let turn = if frey_vulkan::present::cpu_path_allowed() {
                HOST_TURN_FOR_FRAMES
            } else {
                HOST_TURN_EVERY
            };
            let stop = self.system.run_for(turn, SLICE_STEPS);
            self.dump_frame_on_request();
            self.show_new_frame();
            self.presented
                .store(self.system.kernel.graphics.frames(), Ordering::Relaxed);
            if matches!(stop, Stop::TitleStopped { .. }) && self.relaunch() == Some(true) {
                continue;
            }
            if !matches!(stop, Stop::StepLimit) {
                // A failed relaunch has already given its reason
                self.stop.get_or_insert_with(|| format!("{stop:?}"));
                break;
            }
        }
        self.running_time += started.elapsed();
        self.record_history_if_due();
        self.log_lines
            .write_new(&self.system, &mut std::io::stderr().lock());
        self.stop.is_none()
    }

    /// Records a lightweight 1-second history snapshot without locking the command processor or
    /// formatting the full Vulkan renderer report.
    fn record_history_if_due(&mut self) {
        let due = match &self.last_report {
            None => true,
            Some((_, time, _, _)) => self.running_time.saturating_sub(*time) >= HISTORY_INTERVAL,
        };
        if !due {
            return;
        }
        let graphics = &self.system.kernel.graphics;
        let threads: frey_gpu::fast_hash::FastMap<u32, u64> = self
            .system
            .thread_time
            .iter()
            .map(|(&thread, &(_, _, nanos))| (thread, nanos))
            .collect();
        if let Some((frames, time, previous, graphics_before)) = &self.last_report {
            let window = self
                .running_time
                .saturating_sub(*time)
                .as_secs_f64()
                .max(1e-9);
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
            let graphics_share = self
                .system
                .graphics_busy_nanos()
                .saturating_sub(*graphics_before) as f64
                / 1e9
                / window;
            // What the CPU thread did not spend running guest threads: idle waits, scheduling
            let guest: f64 = shares.iter().map(|(_, share)| share).sum();
            self.history.push_back(format!(
                "{:>6.1} s: {:>5.1} frames/s; GPU commands+renderer {:.0}%; {}; CPU thread not in guest code {:.0}%; host time by guest thread (incl. renderer): {}; {}",
                self.running_time.as_secs_f64(),
                (graphics.frames() - frames) as f64 / window,
                graphics_share * 100.0,
                frey_gpu::freeze_journal::second(),
                (1.0 - guest).max(0.0) * 100.0,
                listed.join(", "),
                self.heat.sample()
            ));
        }
        self.last_report = Some((
            graphics.frames(),
            self.running_time,
            threads,
            self.system.graphics_busy_nanos(),
        ));
    }

    fn show_new_frame(&mut self) {
        // The renderer presents into the window itself (or has not tried it yet): no frame
        // is read back and copied here
        if !frey_vulkan::present::cpu_path_allowed() {
            let swaps = self.system.kernel.graphics.swaps_requested;
            if swaps != self.native_swaps_seen {
                self.native_swaps_seen = swaps;
                self.native_swap_observations += 1;
            }
            return;
        }
        if self.lock_display().is_none() {
            return;
        }
        let interval = Duration::from_secs(1) / MAX_SHOWN_PER_SECOND;
        if self
            .last_shown
            .is_some_and(|last| last.elapsed() < interval)
        {
            return;
        }
        let graphics = &self.system.kernel.graphics;
        let frame = next_cpu_frame(&mut self.cpu_frame_shown, graphics.frames(), |after| {
            Self::front_buffer(graphics, Some(after))
        });
        if let Some((sequence, frame)) = frame {
            self.last_shown = Some(Instant::now());
            self.note_black(&frame, sequence);
            let frame = Arc::new(frame);
            let queued = self.lock_display().as_ref().is_some_and(|display| {
                display.show(&frame);
                true
            });
            self.cpu_frames_queued += u64::from(queued);
            // Frames the display has let go of: their vectors go back to the GPU thread
            self.recent_frames.push_back(frame);
            while self.recent_frames.len() > RECENT_FRAMES {
                let old = self.recent_frames.pop_front().expect("non-empty");
                if let (Ok(old), Some(thread)) = (
                    Arc::try_unwrap(old),
                    &self.system.kernel.graphics.gpu_thread,
                ) {
                    thread.recycle(old.rgba);
                }
            }
        }
    }

    /// Counts a shown frame that is black on a grid of points, once frames have been lit
    /// (boot and fades before the first picture do not count): a flash of black in play
    fn note_black(&mut self, frame: &Frame, sequence: u64) {
        let (width, height) = (frame.width as usize, frame.height as usize);
        if width == 0 || height == 0 || frame.rgba.len() < width * height * 4 {
            return;
        }
        let black = (0..BLACK_GRID * BLACK_GRID).all(|point| {
            let x = (point % BLACK_GRID * 2 + 1) * width / (BLACK_GRID * 2);
            let y = (point / BLACK_GRID * 2 + 1) * height / (BLACK_GRID * 2);
            let at = (y * width + x) * 4;
            frame.rgba[at..at + 3]
                .iter()
                .all(|&channel| channel < BLACK_LEVEL)
        });
        if !black {
            self.lit_frame_seen = true;
        } else if self.lit_frame_seen {
            self.black_frame_count += 1;
            if self.black_frames.len() == BLACK_FRAMES_LISTED {
                self.black_frames.pop_front();
            }
            self.black_frames.push_back((self.running_time, sequence));
        }
    }

    fn lock_display(&self) -> std::sync::MutexGuard<'_, Option<Display>> {
        self.display
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// The front buffer of the last frame the GPU finished (copied at its end).
    /// Debugging (env `FREY_DUMP_PRESENT=<folder>`): when `<folder>/dump-now` appears (`adb
    /// shell touch`), the frame the game presents now is saved as `<folder>/present-<frame>.ppm`
    /// (the front buffer before the display gamma and the window), its size logged
    fn dump_frame_on_request(&mut self) {
        static FOLDER: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        let Some(folder) = FOLDER
            .get_or_init(|| std::env::var("FREY_DUMP_PRESENT").ok().map(Into::into))
            .clone()
        else {
            return;
        };
        let trigger = folder.join("dump-now");
        if !trigger.exists() || std::fs::remove_file(&trigger).is_err() {
            return;
        }
        let graphics = &self.system.kernel.graphics;
        let frame = graphics.frames();
        // Frames shown straight through the swapchain are not read back: the front buffer's
        // resolve output is read from the renderer instead
        let picture = Self::front_buffer(graphics, None).or_else(|| {
            let mut processor = graphics.processor();
            let address = processor.last_front_buffer;
            let (width, height, rgba) = processor.renderer.as_mut()?.capture(address)?;
            eprintln!("present dump: front buffer {address:08X} read from its resolve output");
            Some((
                frame,
                Frame {
                    width,
                    height,
                    rgba,
                },
            ))
        });
        let Some((frame, picture)) = picture else {
            eprintln!("present dump at frame {frame}: no frame readable");
            return;
        };
        let path = folder.join(format!("present-{frame}.ppm"));
        let mut bytes = format!("P6\n{} {}\n255\n", picture.width, picture.height).into_bytes();
        for pixel in picture.rgba.chunks_exact(4) {
            bytes.extend_from_slice(&pixel[..3]);
        }
        match std::fs::write(&path, bytes) {
            Ok(()) => eprintln!(
                "present dump at frame {frame}: {}x{} into {}",
                picture.width,
                picture.height,
                path.display()
            ),
            Err(error) => eprintln!("present dump at frame {frame}: {error}"),
        }
    }

    fn front_buffer(graphics: &Graphics, after: Option<u64>) -> Option<(u64, Frame)> {
        let (info, rgba) = match &graphics.gpu_thread {
            // Handed over by the GPU thread (its lock may be held for a while)
            Some(thread) => thread.latest_frame()?,
            None => {
                let mut rgba = Vec::new();
                let info = graphics
                    .processor()
                    .renderer
                    .as_mut()?
                    .latest_frame_after(after, &mut rgba)?;
                (info, rgba)
            }
        };
        Some((
            info.sequence,
            Frame {
                width: info.width,
                height: info.height,
                rgba,
            },
        ))
    }

    /// Where the run stands: the GPU's wait, each thread's place and status, the hottest code
    /// and kernel calls (what a hang or a slow scene needs, without a desktop rerun).
    fn state_lines(&mut self) -> Vec<String> {
        const HOT_SPOTS: usize = 12;
        const CALLS: usize = 12;
        let backtraces: Vec<Vec<u32>> = (0..self.system.kernel.scheduler.threads.len())
            .map(|index| self.system.backtrace(index))
            .collect();
        let system = &self.system;
        let mut lines = vec![match system.kernel.graphics.try_processor() {
            Some(processor) => format!(
                "gpu waiting on: {:?} at {:?}",
                processor.waiting_on, processor.waiting_at
            ),
            None => format!(
                "gpu: busy (holds the command processor): {}",
                frey_vulkan::stall::describe()
            ),
        }];
        lines.push("threads (id, instructions, pc, lr, status):".into());
        for (thread, calls) in system.kernel.scheduler.threads.iter().zip(&backtraces) {
            if matches!(
                thread.status,
                frey_system::kernel::scheduler::ThreadStatus::Exited(_)
            ) {
                continue;
            }
            let calls: Vec<String> = calls.iter().map(|a| format!("{a:08X}")).collect();
            lines.push(format!(
                "  t{:<2} {:>6.2}G  pc {:08X}  lr {:08X}  {:?}  calls {}",
                thread.block.id,
                thread.state.retired_instructions as f64 / 1e9,
                thread.state.pc,
                thread.state.lr,
                thread.status,
                calls.join(" ")
            ));
        }
        let mut samples: Vec<_> = system.samples.iter().collect();
        samples.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
        lines.push("hot spots (count, thread, pc at quantum end):".into());
        for ((thread, pc), count) in samples.iter().take(HOT_SPOTS) {
            lines.push(format!("  {count:>12}  t{thread:<2} {pc:08X}"));
        }
        let mut calls: Vec<_> = system
            .imports
            .iter()
            .filter(|slot| slot.calls > 0)
            .map(|slot| (slot.import.display_name(), slot.calls))
            .collect();
        calls.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        lines.push("kernel calls (most frequent):".into());
        for (name, count) in calls.iter().take(CALLS) {
            lines.push(format!("  {count:>12}  {name}"));
        }
        lines
    }

    /// The capture request flag, set from the UI thread (`captureFrame`).
    pub fn capture_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        self.capture.clone()
    }

    /// Asks the renderer for a RenderDoc capture of the next whole frame (false without
    /// RenderDoc in the process or a renderer).
    fn request_capture(&mut self) -> bool {
        self.system
            .kernel
            .graphics
            .processor()
            .renderer
            .as_mut()
            .is_some_and(|renderer| renderer.request_capture())
    }

    pub fn report(&mut self) -> String {
        let graphics = &self.system.kernel.graphics;
        let audio = &self.system.kernel.audio;
        let pcm = audio.output.stats();
        let seconds = self.running_time.as_secs_f64().max(1e-9);
        let mut lines = vec![
            format!("renderer: {}", self.renderer),
            format!(
                "guest swaps: {} processed, {:.1}/s",
                graphics.frames(),
                graphics.frames() as f64 / seconds
            ),
            format!(
                "UI updates: {} native swap observations, {} CPU fallback frames queued",
                self.native_swap_observations, self.cpu_frames_queued,
            ),
            frey_system::system::display_sync::summary(),
            format!(
                "cpu: {} instructions in {:.1} s ({:.0} M/s)",
                self.system.retired_instructions,
                seconds,
                self.system.retired_instructions as f64 / seconds / 1e6
            ),
            format!(
                "audio frames: {} called, {} submitted; {} came after their time (latest by {:.1} ms), schedule restarted {} times",
                audio.frames_called, audio.frames_submitted, audio.frames_late,
                audio.latest_frame_ticks as f64 / 1e4, audio.schedule_restarts
            ),
            format!(
                "audio PCM16 samples (both channels): {} produced, {} consumed, {} requested; silence_empty {}, silence_lock {}, overflow_discarded {}",
                pcm.produced, pcm.consumed, pcm.requested,
                pcm.silence_empty, pcm.silence_lock, pcm.overflow_discarded
            ),
            format!(
                "audio output after the first samples: {} host requests, {} met a short queue (gaps), {} refused by the lock; queued at a request: mean {:.0}, least {} samples",
                pcm.requests, pcm.gaps, pcm.lock_gaps,
                pcm.queued_sum as f64 / pcm.requests.max(1) as f64, pcm.queued_least
            ),
            {
                let xma = self.system.memory.xma_decoder();
                format!(
                    "xma: {} packets decoded, {} failed; {} stream ends drained ({} samples of last frames recovered, {} of silence completing a block)",
                    xma.counts.packets, xma.errors, xma.counts.drains, xma.counts.drained_samples, xma.counts.padded_samples
                )
            },
            {
                let xma = self.system.memory.xma_decoder();
                let counts = xma.counts;
                format!(
                    "xma streams: {} begun ({} ask for loops: not applied; {} start inside a packet; {} without a decoder), most contexts at once {}; {} frames decoded, the largest {} samples; cut by reset or release with samples left: {} ({} samples), of them after their input ended {} ({} samples) and with nothing delivered {}; contexts enabled that the decoder left alone (disabled again or locked): {}; output rings filled: {}",
                    counts.streams, counts.looping_streams, counts.mid_packet_starts, counts.decoder_failures, counts.most_active, counts.frames, counts.largest_frame,
                    counts.cut_streams, counts.cut_samples, counts.cut_after_input_end, counts.cut_after_input_end_samples, counts.cut_unheard, counts.left_alone, counts.rings_filled
                )
            },
        ];
        // Refresh the 1-second history window if due without duplicating work done in `run`
        let workers = &self.system.worker_time;
        let seconds = |counter: &std::sync::atomic::AtomicU64| {
            counter.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9
        };
        let sixty_four_bit = frey_cpu::jit::interpreted_in_64_bit_mode();
        if sixty_four_bit > 0 {
            lines.push(format!(
                "warning: jit: {sixty_four_bit} instructions interpreted in 64-bit mode (blocks are translated for 32-bit code)"
            ));
        }
        lines.push(format!(
            "workers: guest code {:.1} s, kernel lock held {:.1} s, waited for {:.1} s, idle {:.1} s",
            seconds(&workers.guest),
            seconds(&workers.locked),
            seconds(&workers.lock_wait),
            seconds(&workers.idle)
        ));
        lines.extend(self.system.lock_report());
        lines.extend(self.system.timeout_report());
        lines.push(frey_gpu::freeze_journal::report());
        if let Some(stop) = &self.stop {
            // A fault prints the journal (threads, registers, last calls) into the log
            let journal = if stop.contains("MemoryFault") {
                " (why: the journal at the end of log.txt next to this report)"
            } else {
                ""
            };
            lines.push(format!("stopped: {stop}{journal}"));
        }
        if self.black_frame_count > 0 {
            let listed: Vec<String> = self
                .black_frames
                .iter()
                .map(|(time, swaps)| format!("{:.1} s (swap {swaps})", time.as_secs_f64()))
                .collect();
            lines.push(format!(
                "black frames shown: {} (the latest: {})",
                self.black_frame_count,
                listed.join(", ")
            ));
        }
        if self.captures != [0; 2] {
            lines.push(format!(
                "RenderDoc captures: {} taken, {} refused (the app was not started from RenderDoc)",
                self.captures[1], self.captures[0]
            ));
        }
        if let Some(thread) = &graphics.gpu_thread {
            lines.extend(thread.time_report());
        }
        // Without waiting: a GPU thread hung in the renderer holds the processor, and the
        // report must still come out (with what the render threads wait for)
        lines.push(format!(
            "render threads: {}",
            frey_vulkan::stall::describe()
        ));
        match graphics.try_processor() {
            Some(processor) => {
                if let Some(renderer) = &processor.renderer {
                    lines.push(renderer.report());
                }
                for (warning, count) in processor.warning_list() {
                    lines.push(format!("missing {count} x {warning}"));
                }
                if processor.statistics.predicated_skipped > 0 {
                    let ops: Vec<String> = processor
                        .statistics
                        .predicated_skipped_by_opcode
                        .iter()
                        .enumerate()
                        .filter(|(_, &c)| c > 0)
                        .map(|(op, c)| format!("{op:#04x}:{c}"))
                        .collect();
                    lines.push(format!(
                        "pm4 predicated skipped: {} ({})",
                        processor.statistics.predicated_skipped,
                        ops.join(", ")
                    ));
                }
            }
            None => {
                lines.push("renderer report as last published (the GPU thread holds the command processor):".into());
                lines.push(frey_vulkan::stall::published_report());
            }
        }
        self.record_history_if_due();
        lines.push("history (running time: frames/s, host time by guest thread):".into());
        lines.extend(self.history.iter().cloned());
        lines.extend(self.state_lines());
        lines.join("\n")
    }
}

/// When a recording begins (`recording_spec`)
enum When {
    Seconds(f64),
    Frames(u64),
    /// At the first frame end after this file appears
    File(String),
}

/// Debugging (env `FREY_RECORD=<file>,<seconds | f<frame> | file:<trigger>>,<frames>`, set
/// through the `debug.frey.env` property): record the renderer's inputs for frey-replay, as
/// frey-run does; `file:` begins when the trigger file appears (`adb shell touch` once the
/// player reached the scene; a relative trigger lies next to the recording)
fn recording_spec() -> Option<(String, When, u32)> {
    let spec = std::env::var("FREY_RECORD").ok()?;
    let mut parts = spec.split(',');
    let path = parts.next()?.to_string();
    let when = parts.next()?;
    let when = if let Some(trigger) = when.strip_prefix("file:") {
        // A relative trigger lies next to the recording (the property holds 92 bytes)
        let trigger = std::path::Path::new(&path)
            .parent()
            .filter(|_| !trigger.starts_with('/'))
            .map_or(trigger.into(), |folder| folder.join(trigger));
        When::File(trigger.to_string_lossy().into_owned())
    } else if let Some(frame) = when.strip_prefix('f') {
        When::Frames(frame.parse().ok()?)
    } else {
        When::Seconds(when.parse().ok()?)
    };
    let frames = parts.next().and_then(|n| n.parse().ok()).unwrap_or(1);
    Some((path, when, frames))
}
