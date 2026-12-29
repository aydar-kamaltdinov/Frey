// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! One game running in the core for the app: loaded from a dump path, run in slices of real
//! time on the caller's thread, its frames shown in a window.
//!
//! Every presented frame (a new VdSwap) is taken from the copy of the front buffer the
//! renderer makes at the end of each frame (no extra GPU wait) and left for the display thread
//! (`window::Display`), at most `MAX_SHOWN_PER_SECOND` a second.

use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use frey_formats::game;
use frey_formats::storage::{FileStorage, ReadAt};
use frey_formats::volume::Volume;
use frey_formats::xex::Xex;
use frey_system::kernel::graphics::Graphics;
use frey_system::kernel::input::HostControls;
use frey_system::loader::LoadError;
use frey_system::memory::GuestMemory;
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

/// A new executable restarts its swap and instruction counters at zero. Keep
/// the Android counter monotonic while measuring each executable separately.
#[derive(Default)]
struct GuestSwaps {
    total: Arc<AtomicU64>,
    previous: u64,
    title_start: Duration,
}

impl GuestSwaps {
    fn publish(&self, current: u64) {
        self.total
            .store(self.previous.saturating_add(current), Ordering::Relaxed);
    }

    fn relaunch(&mut self, elapsed: Duration) {
        self.previous = self.total.load(Ordering::Relaxed);
        self.title_start = elapsed;
    }
}

pub struct Session {
    _journal: frey_gpu::freeze_journal::JournalSession,
    system: System,
    /// The sound output stream while the session lives (none on the desktop or without an
    /// audio device)
    #[cfg(target_os = "android")]
    sound: Option<crate::sound::Sound>,
    /// The renderer's device, for the report.
    renderer: String,
    /// Set from the UI thread while `run` goes on the emulation thread.
    display: Arc<Mutex<Option<Display>>>,
    /// The controller as the app last set it (any thread); copied to pad 0 between slices
    controls: Arc<HostControls>,
    /// Guest swap markers processed, readable from any thread.
    swaps: GuestSwaps,
    /// A RenderDoc capture asked for from the UI thread, taken by `run`
    capture: Arc<std::sync::atomic::AtomicBool>,
    /// The frames of a recording asked for from the UI thread (`recordFrames`; 0: none), taken
    /// by the recorder at the next frame end
    record: Arc<AtomicU32>,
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
    save_error: Option<String>,
    running_time: Duration,
    /// The previous report's snapshot (frames, running time, host ns per guest thread): the
    /// report shows what happened since, so a movie and a menu read apart
    last_report: Option<(u64, Duration, ThreadTotals, u64)>,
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

/// Busiest guest threads listed in a history line
const HISTORY_THREADS: usize = 10;

/// Guest thread → (instructions, host nanoseconds) since the start
type ThreadTotals = frey_gpu::fast_hash::FastMap<u32, (u64, u64)>;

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
    use super::{next_cpu_frame, Duration, GuestSwaps, Ordering};

    #[test]
    fn switching_executables_preserves_the_ui_swap_counter() {
        let mut swaps = GuestSwaps::default();
        let ui = swaps.total.clone();
        swaps.publish(100);
        swaps.publish(150);
        let before = ui.load(Ordering::Relaxed);
        swaps.relaunch(Duration::from_secs(5));
        swaps.publish(0);
        assert_eq!(ui.load(Ordering::Relaxed), before);
        swaps.publish(3);
        assert_eq!(ui.load(Ordering::Relaxed) - before, 3);
        swaps.relaunch(Duration::from_secs(6));
        swaps.publish(1);
        assert_eq!(ui.load(Ordering::Relaxed), 154);
        assert_eq!(swaps.title_start, Duration::from_secs(6));
    }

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

/// Import RAM before loading the executable. Both the initial title and a
/// replacement executable must use the allocation owned by their own renderer.
fn prepare(
    load: impl FnOnce(GuestMemory) -> Result<System, LoadError>,
    record: &Arc<AtomicU32>,
) -> Result<(System, String), String> {
    let mut renderer = frey_vulkan::renderer::VulkanRenderer::new()?;
    let (memory, backing) = renderer.guest_memory();
    eprintln!("guest RAM: {backing}");
    let mut system = load(memory).map_err(|e| format!("load: {e:?}"))?;
    let name = format!("{}\nguest RAM: {backing}", renderer.device_name());
    // A busy loopback port only leaves the live view off.
    let _ = system.start_live(frey_system::live::DEFAULT_PORT, "");
    system.attach_renderer(crate::frame_recording::wrap(Box::new(renderer), record));
    system.kernel.graphics.processor().on_frame = frey_vulkan::present::pm4_observer();
    if frey_system::gpu_thread::wanted() {
        system.start_gpu_thread();
    }
    Ok((system, name))
}

impl Session {
    /// Loads the dump at `path` (folder, disc image, package or a bare XEX) with the Vulkan
    /// renderer.
    pub fn open(path: &Path) -> Result<Self, String> {
        let (xex, disc) = load(path)?;
        // The freeze journal starts fresh with each title session
        let journal = frey_gpu::freeze_journal::begin_session();
        let record = Arc::default();
        let (mut system, name) = prepare(|memory| System::load_into(&xex, disc, memory), &record)?;
        // The app shows sign-in prompts (a name field with the system keyboard)
        system
            .kernel
            .profiles
            .signin
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .host = true;
        #[cfg(target_os = "android")]
        let sound = crate::sound::Sound::start(system.kernel.audio.output.clone());
        let controls: Arc<HostControls> = Arc::default();
        system.controls = Some(controls.clone());
        Ok(Self {
            _journal: journal,
            #[cfg(target_os = "android")]
            sound,
            system,
            renderer: name,
            display: Arc::default(),
            swaps: GuestSwaps::default(),
            capture: Arc::default(),
            record,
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
            save_error: None,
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
    pub fn controls(&self) -> Arc<HostControls> {
        self.controls.clone()
    }

    /// The sign-in prompt the app answers, from any thread.
    pub fn signin(&self) -> Arc<Mutex<frey_system::kernel::profiles::SigninExchange>> {
        self.system.kernel.profiles.signin.clone()
    }

    /// Guest swaps across all executables, for the FPS counter on the UI thread.
    pub fn presented(&self) -> Arc<AtomicU64> {
        self.swaps.total.clone()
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
        // The next executable owns fresh kernel and file logs with independent cursors.
        self.log_lines
            .write_new(&self.system, &mut std::io::stderr().lock());
        eprintln!("frey: the title starts {:?} in its place", launch.path);
        let signin = self.system.kernel.profiles.signin.clone();
        let output = self.system.kernel.audio.output.clone();
        output.reset_for_launch();
        // Release the loopback port before prepare() binds the new live view.
        self.system.live = None;
        self.system.release_graphics();
        let loaded = prepare(|memory| System::load_launch(launch, memory), &self.record);
        let (mut system, name) = match loaded {
            Ok(loaded) => loaded,
            Err(error) => {
                self.stop = Some(format!("launch: {error}"));
                return Some(false);
            }
        };
        self.renderer = name;
        system.kernel.profiles.signin = signin;
        system.kernel.audio.output = output;
        system.controls = Some(self.controls.clone());
        self.system = system;
        self.log_lines = Default::default();
        self.native_swaps_seen = 0;
        self.cpu_frame_shown = 0;
        self.native_swap_observations = 0;
        self.cpu_frames_queued = 0;
        Some(true)
    }

    /// Keep the title loaded while Android has no visible activity. Dropping
    /// the audio stream also stops its callbacks and discards queued samples.
    pub fn pause(&mut self) {
        self.system.kernel.clock.pause();
        #[cfg(target_os = "android")]
        {
            self.sound = None;
        }
    }

    /// Runs for about `time`; false once the game has stopped.
    pub fn run(&mut self, time: Duration) -> bool {
        if self.stop.is_some() {
            return false;
        }
        if self.system.kernel.clock.resume() {
            #[cfg(target_os = "android")]
            {
                self.sound = crate::sound::Sound::start(self.system.kernel.audio.output.clone());
            }
        }
        let started = Instant::now();
        while started.elapsed() < time {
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
            self.swaps.publish(self.system.kernel.graphics.frames());
            if matches!(stop, Stop::TitleStopped { .. }) && self.relaunch() == Some(true) {
                self.swaps.relaunch(self.running_time + started.elapsed());
                // Thread IDs and GPU busy time belong to the previous System too.
                self.last_report = None;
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
        let frames_now = self.system.kernel.graphics.frames();
        let threads: ThreadTotals = self
            .system
            .thread_time
            .iter()
            .map(|(&thread, &(_, instructions, nanos))| (thread, (instructions, nanos)))
            .collect();
        if let Some((frames, time, previous, graphics_before)) = &self.last_report {
            let window = self
                .running_time
                .saturating_sub(*time)
                .as_secs_f64()
                .max(1e-9);
            // (thread, share of a core, million instructions a second)
            let mut shares: Vec<(u32, f64, f64)> = threads
                .iter()
                .map(|(&thread, &(instructions, nanos))| {
                    let before = previous.get(&thread).copied().unwrap_or_default();
                    (
                        thread,
                        nanos.saturating_sub(before.1) as f64 / 1e9 / window,
                        instructions.saturating_sub(before.0) as f64 / 1e6 / window,
                    )
                })
                .filter(|(_, share, _)| *share > 0.01)
                .collect();
            shares.sort_by(|a, b| b.1.total_cmp(&a.1));
            let listed: Vec<String> = shares
                .iter()
                .take(HISTORY_THREADS)
                .map(|(thread, share, rate)| {
                    format!("t{thread} {:.0}% {rate:.0}M/s", share * 100.0)
                })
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
            let guest: f64 = shares.iter().map(|(_, share, _)| share).sum();
            self.history.push_back(format!(
                "{:>6.1} s: {:>5.1} frames/s; GPU commands+renderer {:.0}%; {}; CPU thread not in guest code {:.0}%; host time by guest thread (incl. renderer): {}; {}",
                self.running_time.as_secs_f64(),
                frames_now.saturating_sub(*frames) as f64 / window,
                graphics_share * 100.0,
                frey_gpu::freeze_journal::second(),
                (1.0 - guest).max(0.0) * 100.0,
                listed.join(", "),
                self.heat.sample()
            ));
        }
        self.last_report = Some((
            frames_now,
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
        let section_waits = self.system.critical_section_waits();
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
        lines.push("threads (id, processor, priority, instructions, pc, lr, status):".into());
        for (thread, calls) in system.kernel.scheduler.threads.iter().zip(&backtraces) {
            if matches!(
                thread.status,
                frey_system::kernel::scheduler::ThreadStatus::Exited(_)
            ) {
                continue;
            }
            let calls: Vec<String> = calls.iter().map(|a| format!("{a:08X}")).collect();
            lines.push(format!(
                "  t{:<2} cpu {} prio {:>3} {:>6.2}G  pc {:08X}  lr {:08X}  {:?}  calls {}",
                thread.block.id,
                thread.processor(),
                thread.priority,
                thread.state.retired_instructions as f64 / 1e9,
                thread.state.pc,
                thread.state.lr,
                thread.status,
                calls.join(" ")
            ));
        }
        lines.extend(section_waits);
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

    /// The frame recording request flag, set from the UI thread (`recordFrames`).
    pub fn record_flag(&self) -> Arc<AtomicU32> {
        self.record.clone()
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

    /// The host calls this once between the last run and the final report.
    /// Keep a storage failure separate from the reason emulation stopped.
    pub fn flush_saves(&mut self) -> bool {
        self.save_error = self
            .system
            .flush_saves()
            .err()
            .map(|error| error.to_string());
        self.log_lines
            .write_new(&self.system, &mut std::io::stderr().lock());
        self.save_error.is_none()
    }

    pub fn report(&mut self) -> String {
        let graphics = &self.system.kernel.graphics;
        let audio = &self.system.kernel.audio;
        let pcm = audio.output.stats();
        let seconds = self
            .running_time
            .saturating_sub(self.swaps.title_start)
            .as_secs_f64()
            .max(1e-9);
        let frames = graphics.frames();
        let mut lines = vec![
            format!("renderer: {}", self.renderer),
            format!("title ID: {:08X}", self.system.image.title_id),
            format!(
                "guest swaps: {} processed, {:.1}/s",
                frames,
                frames as f64 / seconds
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
                    "xma: {} packets decoded, {} failed",
                    xma.counts.packets, xma.errors
                )
            },
            {
                let xma = self.system.memory.xma_decoder();
                let counts = xma.counts;
                format!(
                    "xma streams: {} begun ({} ask for loops: not applied; {} start inside a packet; {} without a decoder), most contexts at once {}; {} frames decoded, the largest {} samples; cut by reset or release with samples left: {} ({} samples), of them after their input ended {} ({} samples) and with nothing delivered {}; contexts enabled that the decoder left alone (disabled again or locked): {}, decoded as their driver took them back: {}; output rings filled: {}",
                    counts.streams, counts.looping_streams, counts.mid_packet_starts, counts.decoder_failures, counts.most_active, counts.frames, counts.largest_frame,
                    counts.cut_streams, counts.cut_samples, counts.cut_after_input_end, counts.cut_after_input_end_samples, counts.cut_unheard, counts.left_alone, counts.read_back_early, counts.rings_filled
                )
            },
        ];
        if let Some(error) = &self.save_error {
            lines.insert(0, format!("saving game data on exit failed: {error}"));
        }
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
        if audio.schedule_restarts != 0 {
            lines.push(format!(
                "audio restarts: {} client periods skipped, latest {} (freeze journal clock)",
                audio.skipped_periods,
                audio.recent_restarts.len()
            ));
            lines.extend(audio.recent_restarts.iter().cloned());
        }
        lines.extend(self.system.lock_report());
        lines.extend(self.system.sync_report());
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
