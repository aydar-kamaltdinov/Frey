// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! `frey-run`: run a game's main thread on the interpreter until it stops.
//!
//! ```text
//! frey-run <dump|file.xex> [max steps]
//! ```
//!
//! Prints why it stopped (the first unimplemented import with its arguments, a CPU exit, ...),
//! the instruction count and how often each import was called — the next step of the
//! bring-up loop.

use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use frey_cpu::isa::disasm;
use frey_cpu::memory::Memory;
use frey_formats::game;
use frey_formats::storage::{FileStorage, ReadAt};
use frey_formats::volume::Volume;
use frey_formats::xex::Xex;
use frey_formats::{Error, Result};
use frey_system::{Stop, System};

const DEFAULT_STEPS: u64 = 100_000_000;
const CONTEXT_WORDS: u32 = 4;
const FILE_LOG_SHOWN: usize = 400;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

/// The executable and, for a game dump, its volume (mounted as the disc).
fn load(path: &Path) -> Result<(Xex, Option<Arc<dyn Volume>>)> {
    if let Ok(Some(dump)) = game::open(path) {
        let volume: Arc<dyn Volume> = Arc::from(dump.open_volume()?);
        let xex = Xex::read(volume.open(game::EXECUTABLE)?.as_ref())?;
        return Ok((xex, Some(volume)));
    }
    let storage: Arc<dyn ReadAt> = Arc::new(FileStorage::open(path)?);
    Ok((Xex::read(storage.as_ref())?, None))
}

/// Return addresses up the guest stack: each frame's back chain is at 0(r1), and the caller saved
/// its LR at -8 of the frame above (`stw r12,-8(r1)` before `stwu r1,-n(r1)`).
fn backtrace(memory: &mut frey_system::memory::GuestMemory, stack: u32) -> Vec<u32> {
    const MAX_FRAMES: usize = 16;
    let mut frames = Vec::new();
    let mut frame = stack;
    while frames.len() < MAX_FRAMES {
        let Ok(next) = memory.read_u32(frame) else {
            break;
        };
        if next <= frame {
            break;
        }
        match memory.read_u32(next.wrapping_sub(8)) {
            Ok(address) if address != 0 => frames.push(address),
            _ => break,
        }
        frame = next;
    }
    frames
}

/// Writes the ring buffer and the indirect buffers it calls, packet by packet (env
/// `FREY_DUMP_RING` = output file), for reading the command stream offline.
/// The packets before the one the command processor waits on: from the buffer start (indirect
/// buffer) or the last 0x80 dwords (ring; packet boundaries found by decoding from there may be
/// off until they resynchronize).
fn print_wait_context(system: &mut System, base: u32, size: u32, index: u32, ring: bool) {
    use frey_gpu::bus::GpuBus;
    use frey_gpu::pm4::Packet;
    println!(
        "  waiting in {} {base:08X} ({size:#x} dwords) at {index:#x}:",
        if ring { "ring" } else { "indirect buffer" }
    );
    let mut at = if ring { index.saturating_sub(0x80) } else { 0 };
    let address = |at: u32| base.wrapping_add(4 * if ring { at % size.max(1) } else { at });
    while at <= index {
        let packet = Packet::decode(system.memory.read_physical(address(at)));
        let words: Vec<String> = (0..packet.payload_words().min(8))
            .map(|i| format!("{:08X}", system.memory.read_physical(address(at + 1 + i))))
            .collect();
        println!("    {at:5x}: {packet:?} {}", words.join(" "));
        at += 1 + packet.payload_words();
    }
}

fn dump_ring(system: &mut System, path: &str) -> std::io::Result<()> {
    use frey_gpu::bus::GpuBus;
    use frey_gpu::pm4::{opcodes, Packet};
    use std::fmt::Write as _;
    let Some(ring) = system.kernel.graphics.processor().ring else {
        return Ok(());
    };
    let end = system
        .memory
        .gpu_registers
        .get(frey_gpu::registers::CP_RB_WPTR);
    let mut text = String::new();
    let mut pending = vec![("ring".to_string(), ring.base, end, 0u32)];
    let mut seen = 0;
    while let Some((name, base, size, depth)) = pending.pop() {
        seen += 1;
        if seen > 64 {
            break;
        }
        let _ = writeln!(text, "== {name} {base:08X} ({size:#x} dwords)");
        let mut index = 0;
        while index < size {
            let header = system.memory.read_physical(base + 4 * index);
            let packet = Packet::decode(header);
            let words: Vec<u32> = (0..packet.payload_words().min(16))
                .map(|i| system.memory.read_physical(base + 4 * (index + 1 + i)))
                .collect();
            let _ = writeln!(
                text,
                "  {index:5x}: {packet:?} {}",
                words
                    .iter()
                    .map(|w| format!("{w:08X}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            if let Packet::Type3 { opcode, .. } = packet {
                if (opcode == opcodes::INDIRECT_BUFFER || opcode == opcodes::INDIRECT_BUFFER_PFD)
                    && depth < 2
                {
                    pending.push((
                        format!("ib from {base:08X}+{index:x}"),
                        words[0] & 0x1FFF_FFFC,
                        words[1] & 0xF_FFFF,
                        depth + 1,
                    ));
                }
            }
            index += 1 + packet.payload_words();
        }
    }
    std::fs::write(path, text)
}

/// Instructions per slice when the CPU use is limited
const SLICE_STEPS: u64 = 2_000_000;

/// Runs `steps` instructions; with `FREY_CPU_LIMIT=<percent>` it sleeps after each slice so the
/// process uses about that share of one core (the user works on the same machine).
/// Runs in slices and saves the front buffer as PNG after each slice that presented a new frame
/// (env `FREY_FRAMES_DIR`; at most `FREY_FRAMES_MAX`, default 16).
fn run_with_frames(system: &mut System, steps: u64, directory: &str) -> Stop {
    const FRAME_SLICE: u64 = 200_000_000;
    let max: u64 = std::env::var("FREY_FRAMES_MAX")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(16);
    // Every n-th presented frame only (env `FREY_FRAMES_EVERY`, default 1): long runs
    let every: u64 = std::env::var("FREY_FRAMES_EVERY")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(1)
        .max(1);
    let _ = std::fs::create_dir_all(directory);
    let started = Instant::now();
    let mut saved = 0;
    let mut last_swaps = 0;
    let script = PressScript::from_env();
    let slice = if script.is_some() {
        SCRIPT_SLICE
    } else {
        FRAME_SLICE
    };
    let mut remaining = steps;
    loop {
        if let Some(script) = &script {
            script.apply(system);
        }
        let before = system.retired_instructions;
        let stop = system.run(remaining.min(slice));
        remaining -= (system.retired_instructions - before).min(remaining);
        let swaps = system.kernel.graphics.swaps_requested;
        if swaps / every != last_swaps / every && saved < max {
            last_swaps = swaps;
            let path = format!("{directory}/frame-{swaps:05}.png");
            match save_front_buffer(system, &path) {
                Ok(summary) => println!(
                    "frame {swaps} at {:.1} s: {path} ({summary})",
                    started.elapsed().as_secs_f64()
                ),
                Err(reason) => println!("frame {swaps}: not saved: {reason}"),
            }
            saved += 1;
        }
        if !matches!(stop, Stop::StepLimit) || remaining == 0 || out_of_time(started) {
            return stop;
        }
    }
}

/// True once the run took `FREY_SECONDS` of real time (the run then stops like a step limit).
fn out_of_time(started: Instant) -> bool {
    std::env::var("FREY_SECONDS")
        .ok()
        .and_then(|text| text.parse::<f64>().ok())
        .is_some_and(|limit| started.elapsed().as_secs_f64() >= limit)
}

/// Scripted controller presses (env `FREY_PRESS`): `BUTTON@seconds[:hold]`, comma-separated,
/// seconds of real time since the run started, hold 0.25 s by default; e.g. `START@25,A@30:0.5`.
/// `BUTTON@f<frame>[:<frames>]` times a press by frames the game presented instead (hold 15
/// frames by default): independent of the host's speed, as scenarios need
/// (frey-private/scenarios, tools/refshots.py). `LT` / `RT` pull a trigger fully.
struct PressScript {
    /// Button bits, or `LEFT_TRIGGER` / `RIGHT_TRIGGER` above them
    presses: Vec<(u32, When)>,
    started: Instant,
}

/// When a scripted press is held: real seconds from the start, or presented frames
#[derive(Clone, Copy)]
enum When {
    Seconds(f64, f64),
    Frames(u64, u64),
}

/// Scripted triggers, above the 16 button bits (`PressScript::presses`)
const LEFT_TRIGGER: u32 = 1 << 16;
const RIGHT_TRIGGER: u32 = 1 << 17;
/// Sticks pushed fully, as press script names (LSUP..RSRIGHT): bits 18.. in the order of
/// `STICK_NAMES`, each (thumb index, value) in `STICK_PUSH`
use frey_system::live::{STICK_FIRST, STICK_NAMES};
const STICK_PUSH: [(usize, i16); 8] = [
    (1, i16::MAX),
    (1, -i16::MAX),
    (0, -i16::MAX),
    (0, i16::MAX),
    (3, i16::MAX),
    (3, -i16::MAX),
    (2, -i16::MAX),
    (2, i16::MAX),
];

/// Frames a frame-timed press is held unless given
const DEFAULT_HOLD_FRAMES: u64 = 15;

/// Screenshots at presented frames (env `FREY_SHOTS` = `name@f<frame>,...`, saved as
/// `FREY_SHOTS_DIR/<name>.png`); the run stops once all are taken. `FREY_SHOTS_MEMORY=1`
/// also saves guest memory with each shot (`GuestMemory::dump`).
struct Shots {
    pending: Vec<(String, u64)>,
    directory: String,
    /// The run's start, for the time of each shot (the frames between two shots over the
    /// seconds between them: the speed of a scene)
    started: Instant,
    /// At the previous shot: its frame, time, host threads' CPU time and guest threads' host
    /// time, for the frame budget between two shots (`budget`)
    last: Option<BudgetPoint>,
}

/// Times at a shot (`Shots::budget`)
struct BudgetPoint {
    frame: u64,
    at: Instant,
    /// Host thread name -> CPU nanoseconds (/proc/self/task; empty where there is none)
    host: std::collections::BTreeMap<String, u64>,
    /// Guest thread -> (host nanoseconds running it, guest instructions retired)
    guest: std::collections::BTreeMap<u32, (u64, u64)>,
    gpu_busy: u64,
    /// Host CPU time of the command processor, when the GPU thread exposes it.
    command_cpu: Option<u64>,
    renderer: Option<frey_gpu::renderer::RendererWork>,
}

impl BudgetPoint {
    fn now(system: &System) -> Self {
        let mut host = std::collections::BTreeMap::new();
        // Clock ticks of each host thread (utime + stime, fields 14 and 15 of stat), summed
        // by name (frey-cpu-0 .. frey-gpu, frey-record ...)
        let tick_nanos =
            1_000_000_000 / (unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as u64);
        if let Ok(tasks) = std::fs::read_dir("/proc/self/task") {
            for task in tasks.flatten() {
                let path = task.path();
                let (Ok(stat), Ok(comm)) = (
                    std::fs::read_to_string(path.join("stat")),
                    std::fs::read_to_string(path.join("comm")),
                ) else {
                    continue;
                };
                // Fields after the ")" that ends the name
                let Some(rest) = stat.rsplit_once(')').map(|(_, rest)| rest) else {
                    continue;
                };
                let fields: Vec<&str> = rest.split_whitespace().collect();
                let ticks = |i: usize| {
                    fields
                        .get(i)
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0)
                };
                // rest starts at field 3 (state): utime is field 14, stime 15
                *host.entry(comm.trim().to_string()).or_default() +=
                    (ticks(11) + ticks(12)) * tick_nanos;
            }
        }
        let guest = system
            .thread_time
            .iter()
            .map(|(&thread, &(_, instructions, nanos))| (thread, (nanos, instructions)))
            .collect();
        let graphics = &system.kernel.graphics;
        let (frame, renderer) = {
            let processor = graphics.processor();
            let work = processor
                .renderer
                .as_ref()
                .and_then(|renderer| renderer.completed_work());
            (processor.frames, work)
        };
        Self {
            frame,
            at: Instant::now(),
            host,
            guest,
            gpu_busy: system.graphics_busy_nanos(),
            command_cpu: graphics
                .gpu_thread
                .as_ref()
                .and_then(frey_system::gpu_thread::GpuThread::cpu_nanos),
            renderer,
        }
    }
}

impl Shots {
    fn from_env() -> Option<Self> {
        let text = std::env::var("FREY_SHOTS").ok()?;
        let directory = std::env::var("FREY_SHOTS_DIR").unwrap_or_else(|_| ".".into());
        let _ = std::fs::create_dir_all(&directory);
        let mut pending: Vec<(String, u64)> = text
            .split(',')
            .filter_map(|item| {
                let (name, frame) = item.trim().split_once("@f")?;
                Some((name.to_string(), frame.parse().ok()?))
            })
            .collect();
        pending.sort_by_key(|(_, frame)| *frame);
        Some(Self {
            pending,
            directory,
            started: Instant::now(),
            last: None,
        })
    }

    /// Takes the shots whose frame has come; true once none are left.
    fn take(&mut self, system: &mut System) -> bool {
        let frame = system.kernel.graphics.frames();
        while self.pending.first().is_some_and(|(_, at)| *at <= frame) {
            let (name, at) = self.pending.remove(0);
            let path = format!("{}/{name}.png", self.directory);
            match save_front_buffer(system, &path) {
                Ok(_) => println!(
                    "shot {name} at frame {frame} (asked {at}) after {:.2} s (cpu {:.2} s): {path}",
                    self.started.elapsed().as_secs_f64(),
                    process_cpu_seconds()
                ),
                Err(reason) => println!("shot {name} at frame {frame} not saved: {reason}"),
            }
            self.budget(system);
            if std::env::var("FREY_SHOTS_MEMORY").is_ok_and(|value| value == "1") {
                let base = format!("{}/{name}", self.directory);
                if let Err(reason) = system.memory.dump(&base) {
                    println!("memory of shot {name} not saved: {reason}");
                }
            }
        }
        self.pending.is_empty()
    }
}

impl Shots {
    /// The frame budget since the previous shot: milliseconds a frame of each host thread's
    /// CPU time and of each guest thread's running time (the target: every thread a frame
    /// depends on well under 33.3 ms, ideally 16.7)
    fn budget(&mut self, system: &System) {
        let now = BudgetPoint::now(system);
        if let Some(last) = &self.last {
            let frames = now.frame.saturating_sub(last.frame).max(1) as f64;
            let per_frame = |nanos: u64| nanos as f64 / 1e6 / frames;
            println!(
                "frame budget, frames {}..{}: {:.1} ms/frame wall; GPU thread {:.1} ms/frame elapsed in commands and waits",
                last.frame,
                now.frame,
                per_frame(now.at.duration_since(last.at).as_nanos() as u64),
                per_frame(now.gpu_busy.saturating_sub(last.gpu_busy)),
            );
            if let Some((current, previous)) = now.command_cpu.zip(last.command_cpu) {
                println!(
                    "  command processor: {:.2} ms/frame CPU time",
                    per_frame(current.saturating_sub(previous)),
                );
            }
            if let Some((current, previous)) = now.renderer.zip(last.renderer) {
                if let Some((current, previous)) =
                    current.device_elapsed_ns.zip(previous.device_elapsed_ns)
                {
                    println!(
                        "  GPU: {:.2} ms/frame summed device intervals",
                        per_frame(current.saturating_sub(previous)),
                    );
                }
                println!(
                    "  submission wait: {:.2} ms/frame elapsed, fence wait: {:.2} ms/frame elapsed",
                    per_frame(
                        current
                            .submission_wait_ns
                            .saturating_sub(previous.submission_wait_ns),
                    ),
                    per_frame(current.fence_wait_ns.saturating_sub(previous.fence_wait_ns)),
                );
            }
            let mut host: Vec<(String, f64)> = now
                .host
                .iter()
                .map(|(name, &nanos)| {
                    (
                        name.clone(),
                        per_frame(nanos.saturating_sub(last.host.get(name).copied().unwrap_or(0))),
                    )
                })
                .filter(|(_, ms)| *ms >= 0.1)
                .collect();
            host.sort_by(|a, b| b.1.total_cmp(&a.1));
            let listed: Vec<String> = host.iter().map(|(n, ms)| format!("{n} {ms:.1}")).collect();
            println!("  host threads, CPU ms a frame: {}", listed.join(", "));
            // Per guest thread: host ms a frame, guest instructions a frame (millions) and host
            // nanoseconds an instruction (the JIT's speed, apart from how much the title runs)
            let mut guest: Vec<(u32, f64, f64, f64)> = now
                .guest
                .iter()
                .map(|(&t, &(nanos, instructions))| {
                    let (before_nanos, before_instructions) =
                        last.guest.get(&t).copied().unwrap_or((0, 0));
                    let (nanos, instructions) = (
                        nanos.saturating_sub(before_nanos),
                        instructions.saturating_sub(before_instructions),
                    );
                    let ns = if instructions > 0 {
                        nanos as f64 / instructions as f64
                    } else {
                        0.0
                    };
                    (t, per_frame(nanos), instructions as f64 / frames / 1e6, ns)
                })
                .filter(|(_, ms, _, _)| *ms >= 0.1)
                .collect();
            guest.sort_by(|a, b| b.1.total_cmp(&a.1));
            let listed: Vec<String> = guest
                .iter()
                .take(10)
                .map(|(t, ms, mi, ns)| format!("t{t} {ms:.1} ({mi:.2} M instr, {ns:.2} ns each)"))
                .collect();
            println!(
                "  guest threads, host ms a frame running them: {}",
                listed.join(", ")
            );
        }
        self.last = Some(now);
    }
}

/// User and system CPU time of the process so far: speed comparisons that other programs
/// competing for the cores disturb less than wall time
fn process_cpu_seconds() -> f64 {
    // SAFETY: getrusage fills the zeroed struct it is given
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut usage);
        usage
    };
    let seconds = |time: libc::timeval| time.tv_sec as f64 + time.tv_usec as f64 / 1e6;
    seconds(usage.ru_utime) + seconds(usage.ru_stime)
}

impl PressScript {
    const DEFAULT_HOLD: f64 = 0.25;

    fn from_env() -> Option<Self> {
        let text = std::env::var("FREY_PRESS").ok()?;
        let presses = text
            .split(',')
            .filter_map(|item| {
                let (name, when) = item.trim().split_once('@')?;
                let (at, hold) = match when.split_once(':') {
                    Some((at, hold)) => (at, Some(hold)),
                    None => (when, None),
                };
                let when = match at.strip_prefix('f') {
                    Some(frame) => When::Frames(
                        frame.parse().ok()?,
                        hold.map_or(Some(DEFAULT_HOLD_FRAMES), |h| h.parse().ok())?,
                    ),
                    None => When::Seconds(
                        at.parse().ok()?,
                        hold.map_or(Some(Self::DEFAULT_HOLD), |h| h.parse().ok())?,
                    ),
                };
                let button = match name.to_ascii_uppercase().as_str() {
                    "LT" => Some(LEFT_TRIGGER),
                    "RT" => Some(RIGHT_TRIGGER),
                    stick if STICK_NAMES.contains(&stick) => STICK_NAMES
                        .iter()
                        .position(|known| *known == stick)
                        .map(|index| 1 << (STICK_FIRST + index as u32)),
                    _ => frey_system::kernel::input::button_named(name).map(u32::from),
                };
                if button.is_none() {
                    println!("FREY_PRESS: unknown button {name}");
                }
                Some((button?, when))
            })
            .collect();
        Some(Self {
            presses,
            started: Instant::now(),
        })
    }

    /// Sets pad 0 to the buttons held now.
    fn apply(&self, system: &mut System) {
        let now = self.started.elapsed().as_secs_f64();
        let frame = system.kernel.graphics.frames();
        let held = self
            .presses
            .iter()
            .filter(|(_, when)| match *when {
                When::Seconds(at, hold) => (at..at + hold).contains(&now),
                When::Frames(at, hold) => (at..at + hold).contains(&frame),
            })
            .fold(0, |buttons, (button, _)| buttons | button)
            | system.live.as_ref().map_or(0, |live| live.held_buttons());
        let trigger = |bit: u32| if held & bit != 0 { u8::MAX } else { 0 };
        let mut thumbs = [0i16; 4];
        for (index, &(thumb, value)) in STICK_PUSH.iter().enumerate() {
            if held & (1 << (STICK_FIRST + index as u32)) != 0 {
                thumbs[thumb] = value;
            }
        }
        system.kernel.input.pads[0].apply(frey_system::kernel::input::Controls {
            buttons: held as u16,
            left_trigger: trigger(LEFT_TRIGGER),
            right_trigger: trigger(RIGHT_TRIGGER),
            thumbs,
        });
    }
}

/// Instructions per slice between scripted input updates
const SCRIPT_SLICE: u64 = 20_000_000;

/// The registers of every live thread when frames stopped (`FREY_STALL_DUMP`)
fn print_stall(system: &System, frame: u64, seconds: f64) {
    println!("stall: no frame after {frame} for {seconds} s");
    for thread in &system.kernel.scheduler.threads {
        if matches!(
            thread.status,
            frey_system::kernel::scheduler::ThreadStatus::Exited(_)
        ) {
            continue;
        }
        let state = &thread.state;
        let registers: Vec<String> = (0..32)
            .map(|index| format!("r{index}={:08X}", state.gpr[index] as u32))
            .collect();
        println!(
            "stall thread {} pc {:08X} lr {:08X} ctr {:08X} {:?}\n  {}",
            thread.block.id,
            state.pc,
            state.lr as u32,
            state.ctr as u32,
            thread.status,
            registers.join(" ")
        );
        let now = system.kernel.clock.system_time();
        for end in thread.recent_ends() {
            println!(
                "  quantum ended {:.3} ms ago on worker {}: pc {:08X} lr {:08X}, {} instructions in {:.3} ms{}{}",
                now.saturating_sub(end.at) as f64 / 10_000.0,
                end.worker,
                end.pc,
                end.lr,
                end.steps,
                end.nanos as f64 / 1e6,
                if end.waiting { ", waiting" } else { "" },
                if end.yielded { ", yielded" } else { "" },
            );
        }
    }
}

fn run_limited(system: &mut System, steps: u64) -> Stop {
    if let Ok(directory) = std::env::var("FREY_FRAMES_DIR") {
        return run_with_frames(system, steps, &directory);
    }
    let mut shots = Shots::from_env();
    let script = PressScript::from_env().or_else(|| {
        // A real-time limit, screenshots or the live view (its presses) alone run in slices too
        (std::env::var("FREY_SECONDS").is_ok() || shots.is_some() || system.live.is_some()).then(
            || PressScript {
                presses: Vec::new(),
                started: Instant::now(),
            },
        )
    });
    // FREY_STALL_DUMP=<seconds>: frames stopped that long → print every thread's registers
    // and stop (rare hangs caught unattended)
    let stall_limit = std::env::var("FREY_STALL_DUMP")
        .ok()
        .and_then(|text| text.parse::<f64>().ok());
    let mut last_frame = (0u64, Instant::now());
    if let Some(script) = script {
        let mut remaining = steps;
        let mut seconds = SecondLines::new(system);
        loop {
            seconds.tick(system);
            if let Some(limit) = stall_limit {
                let frame = system.kernel.graphics.frames();
                if frame != last_frame.0 {
                    last_frame = (frame, Instant::now());
                } else if last_frame.1.elapsed().as_secs_f64() > limit {
                    print_stall(system, frame, limit);
                    return Stop::StepLimit;
                }
            }
            script.apply(system);
            let before = system.retired_instructions;
            let stop = system.run(remaining.min(SCRIPT_SLICE));
            remaining -= (system.retired_instructions - before).min(remaining);
            let shots_done = shots.as_mut().is_some_and(|shots| shots.take(system));
            if !matches!(stop, Stop::StepLimit)
                || remaining == 0
                || out_of_time(script.started)
                || shots_done
            {
                return stop;
            }
        }
    }
    let limit = std::env::var("FREY_CPU_LIMIT")
        .ok()
        .and_then(|text| text.parse::<u32>().ok())
        .filter(|percent| (1..100).contains(percent));
    let Some(percent) = limit else {
        return system.run(steps);
    };
    let mut remaining = steps;
    loop {
        let slice = remaining.min(SLICE_STEPS);
        let before = system.retired_instructions;
        let started = Instant::now();
        let stop = system.run(slice);
        let busy = started.elapsed();
        std::thread::sleep(busy * (100 - percent) / percent);
        remaining -= (system.retired_instructions - before).min(remaining);
        if !matches!(stop, Stop::StepLimit) || remaining == 0 {
            return stop;
        }
    }
}

/// Saves the front buffer of the last VdSwap as PNG (env `FREY_SCREENSHOT` = file). Only
/// 8:8:8:8 buffers are converted (tiled or linear); the texel order is taken as A,R,G,B words.
fn save_front_buffer(system: &mut System, path: &str) -> std::result::Result<String, String> {
    use frey_gpu::bus::GpuBus;
    use frey_gpu::texture::{FetchConstant, FORMAT_8_8_8_8, WORDS};
    let address = system
        .kernel
        .graphics
        .front_buffer_constant
        .ok_or("no VdSwap yet")?;
    let mut words = [0u32; WORDS];
    for (index, word) in words.iter_mut().enumerate() {
        *word = system
            .memory
            .read_u32(address + 4 * index as u32)
            .map_err(|e| format!("{e:?}"))?;
    }
    let constant = FetchConstant::decode(&words);
    // The frame the renderer copied at its end (the app's path), else a capture
    if let Some((width, height, mut rgba)) = system
        .kernel
        .graphics
        .processor()
        .renderer
        .as_mut()
        .and_then(|renderer| {
            renderer.finish();
            renderer.latest_frame()
        })
    {
        for pixel in rgba.chunks_exact_mut(4) {
            pixel[3] = 0xFF;
        }
        let png = frey_formats::png::encode(width, height, &rgba);
        std::fs::write(path, png).map_err(|e| e.to_string())?;
        return Ok(format!("{width}x{height}, the renderer's last frame"));
    }
    // The renderer keeps resolves on the GPU: capture its image of the front buffer
    if let Some(renderer) = system.kernel.graphics.processor().renderer.as_mut() {
        if let Some((width, height, mut rgba)) = renderer.capture(constant.base) {
            for pixel in rgba.chunks_exact_mut(4) {
                pixel[3] = 0xFF;
            }
            let png = frey_formats::png::encode(width, height, &rgba);
            std::fs::write(path, png).map_err(|e| e.to_string())?;
            return Ok(format!("{width}x{height} from the renderer"));
        }
    }
    if constant.format != FORMAT_8_8_8_8 {
        return Err(format!(
            "front buffer format {} not converted ({constant:?})",
            constant.format
        ));
    }
    let mut rgba = Vec::with_capacity((constant.width * constant.height * 4) as usize);
    let mut nonzero = 0u64;
    for y in 0..constant.height {
        for x in 0..constant.width {
            let pitch = constant.pitch.max(constant.width);
            let index = if constant.tiled {
                frey_gpu::tiling::tiled_offset_32(x, y, pitch)
            } else {
                y * pitch + x
            };
            let texel = system.memory.read_physical(constant.base + 4 * index);
            nonzero += (texel != 0) as u64;
            let [a, r, g, b] = texel.to_be_bytes();
            rgba.extend_from_slice(&[r, g, b, a | 0xFF]);
            let _ = a;
        }
    }
    let png = frey_formats::png::encode(constant.width, constant.height, &rgba);
    std::fs::write(path, png).map_err(|e| e.to_string())?;
    Ok(format!("{constant:?}, {nonzero} non-zero texels"))
}

/// Index of the thread with this id (ids start at 1 in creation order)
fn thread_index(system: &System, id: u32) -> usize {
    system
        .kernel
        .scheduler
        .threads
        .iter()
        .position(|thread| thread.block.id == id)
        .unwrap_or(0)
}

/// Everything a loaded title needs before it runs: the log of its image, the live view, the
/// renderer (and recording), draw logging and the GPU thread, as the environment asks
fn prepare(system: &mut System) {
    println!(
        "image {:08X}+{:#x}, entry {:08X}, {} import thunks, {} variables",
        system.image.base,
        system.image.size,
        system.image.entry_point,
        system.image.thunks.len(),
        system.image.variables.len()
    );
    for (import, block) in &system.image.variables {
        println!("variable {:<32} {block:08X}", import.display_name());
    }
    // Functions the title imports that are not implemented: it stops at the first it calls
    let missing: Vec<String> = system
        .imports
        .iter()
        .filter(|slot| slot.function.is_none())
        .map(|slot| slot.import.display_name())
        .collect();
    if !missing.is_empty() {
        println!(
            "imports not implemented: {}: {}",
            missing.len(),
            missing.join(", ")
        );
    }
    // FREY_LIVE=<port> (empty: the default): the live view at http://127.0.0.1:<port>/, with
    // the watches of FREY_LIVE_WATCH (`;`-separated)
    if let Ok(port) = std::env::var("FREY_LIVE") {
        let port = port.parse().unwrap_or(frey_system::live::DEFAULT_PORT);
        let watches = std::env::var("FREY_LIVE_WATCH").unwrap_or_default();
        match system.start_live(port, &watches) {
            Ok(()) => eprintln!("live view: http://127.0.0.1:{port}/"),
            Err(error) => eprintln!("live view: port {port}: {error}"),
        }
    }
    if let Some(hz) = std::env::var("FREY_VBLANK_HZ")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
    {
        system.kernel.graphics.vblank_ticks = 10_000_000 / hz.max(1);
    }
    if std::env::var("FREY_RENDER").is_ok_and(|value| value == "1") {
        match frey_vulkan::renderer::VulkanRenderer::new() {
            Ok(renderer) => {
                println!("renderer: vulkan on {}", renderer.device_name());
                // FREY_RECORD=<file>,<seconds or f<frame>>,<frames>: record the renderer's inputs
                // for frey-replay, beginning at the first frame end after <seconds> (or after
                // that many presented frames: independent of the host's speed)
                let recording = std::env::var("FREY_RECORD").ok().and_then(|spec| {
                    let mut parts = spec.split(',');
                    let path = parts.next()?.to_string();
                    let when = parts.next()?;
                    let (seconds, after_frames) = match when.strip_prefix('f') {
                        Some(frame) => (0.0, frame.parse().ok()?),
                        None => (when.parse().ok()?, 0u64),
                    };
                    let frames: u32 = parts.next().and_then(|n| n.parse().ok()).unwrap_or(1);
                    Some((path, seconds, frames, after_frames))
                });
                system.kernel.graphics.attach_renderer(match recording {
                    Some((path, seconds, frames, after_frames)) => Box::new(
                        frey_gpu::replay::RecordingRenderer::new(
                            Box::new(renderer),
                            &path,
                            std::time::Duration::from_secs_f64(seconds),
                            frames,
                        )
                        .after_frames(after_frames),
                    ),
                    None => Box::new(renderer),
                });
            }
            Err(reason) => println!("renderer: none ({reason})"),
        }
    }
    if let Ok(count) = std::env::var("FREY_LOG_DRAWS") {
        system.kernel.graphics.processor().draw_log_remaining = count.parse().unwrap_or(64);
        // FREY_LOG_DRAWS_FROM=<frame>: describe draws from that presented frame on
        if let Some(frame) = std::env::var("FREY_LOG_DRAWS_FROM")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            system.kernel.graphics.processor().draw_log_from = frame;
        }
    }
    if frey_system::gpu_thread::wanted() {
        system.start_gpu_thread();
        println!("gpu: on its own thread");
    }
}

fn run(arguments: &[String]) -> Result<()> {
    let path = arguments
        .first()
        .ok_or_else(|| Error::malformed("usage: frey-run <dump|xex> [max steps]"))?;
    let steps = arguments
        .get(1)
        .and_then(|text| text.parse().ok())
        .unwrap_or(DEFAULT_STEPS);
    let (xex, disc) = load(Path::new(path))?;
    // The freeze journal's clock starts with the title
    frey_gpu::freeze_journal::seconds();
    frey_gpu::freeze_journal::start_host_probe();
    let mut system =
        System::load(&xex, disc).map_err(|error| Error::malformed(format!("load: {error:?}")))?;
    prepare(&mut system);
    let started = Instant::now();
    let mut stop = run_limited(&mut system, steps);
    // A title that starts another executable in its place (XamLoaderLaunchTitle) goes on
    // with it, from the same disc and with its launch data. Frame-timed presses and shots
    // count from the new executable's first frame.
    while matches!(stop, Stop::TitleStopped { .. }) {
        let Some(launch) = system.take_launch() else {
            break;
        };
        let launch = launch.map_err(|error| Error::malformed(format!("launch: {error}")))?;
        println!(
            "launch: the title starts {:?} in its place (launch data: {} bytes)",
            launch.path,
            launch.launch_data.as_ref().map_or(0, Vec::len)
        );
        print_outgoing_title(&system);
        drop(system);
        system = System::load_launch(launch)
            .map_err(|error| Error::malformed(format!("load: {error:?}")))?;
        prepare(&mut system);
        stop = run_limited(&mut system, steps);
    }
    let elapsed = started.elapsed();
    let retired = system.retired_instructions;
    println!(
        "ran {retired} instructions in {:.2} s ({:.1} M/s)",
        elapsed.as_secs_f64(),
        retired as f64 / elapsed.as_secs_f64().max(1e-9) / 1e6
    );
    for (pc, hits) in frey_cpu::jit::trace::hit_counts() {
        println!("traced pc {pc:08X}: ran {hits} times");
    }
    // FREY_WATCH_RANGE: the code sites that stored into the range (the live view lists them too)
    for (pc, site) in frey_system::memory::watched::sites() {
        println!(
            "watched range: pc {pc:08X} (lr {:08X}) stored {} times, last {:#x} ({} bytes) at {:08X}",
            site.lr, site.count, site.value, site.bytes, site.address
        );
    }
    for (pc, value, lr, count) in frey_cpu::jit::trace::distinct_values() {
        println!("traced distinct {pc:08X}: value {value:08X} lr {lr:08X} x {count}");
    }
    println!(
        "decode cache flushes: {}",
        system.interpreter().decode_cache_flushes()
    );
    let jit = system.jit_statistics();
    let profile = frey_cpu::jit::fallback_profile();
    if !profile.is_empty() {
        // By mnemonic: what the JIT should translate natively next
        let mut by_mnemonic: std::collections::HashMap<&str, u64> = Default::default();
        let decoder = system.cpu().interpreter().decoder();
        for (word, count) in &profile {
            let name = decoder
                .decode(*word)
                .map(|instruction| instruction.opcode.mnemonic)
                .unwrap_or("?");
            *by_mnemonic.entry(name).or_default() += count;
        }
        // FREY_JIT_PROFILE_FILE=<path>: every interpreted word with its count and mnemonic
        // (rare instructions with unverified semantics show up by address in a listing)
        if let Ok(path) = std::env::var("FREY_JIT_PROFILE_FILE") {
            let lines: String = profile
                .iter()
                .map(|(word, count)| {
                    let name = decoder
                        .decode(*word)
                        .map(|i| i.opcode.mnemonic)
                        .unwrap_or("?");
                    format!("{word:08X} {count} {name}\n")
                })
                .collect();
            let _ = std::fs::write(&path, lines);
        }
        let total: u64 = by_mnemonic.values().sum();
        let mut sorted: Vec<_> = by_mnemonic.into_iter().collect();
        sorted.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        println!("jit fallbacks: {total} in all");
        for (name, count) in sorted.iter().take(40) {
            println!(
                "  {name:<14} {count:>12}  {:>5.1}%",
                *count as f64 * 100.0 / total.max(1) as f64
            );
        }
    }
    if system.cpu().enabled() {
        println!(
            "jit: {} blocks, {} guest instructions ({:.1} per block), {} KiB code, {} flushes; code ring: {} parts dropped with {} blocks, {} blocks compiled again after a drop",
            jit.blocks,
            jit.guest_instructions,
            jit.guest_instructions as f64 / jit.blocks.max(1) as f64,
            jit.code_bytes / 1024,
            jit.flushes,
            jit.dropped_parts,
            jit.dropped_blocks,
            jit.regenerated_blocks
        );
        println!(
            "jit code: {:.1} host instructions a guest instruction on main paths; memory accesses {:.1}% of guest instructions at {:.1} host instructions each ({:.0}% of main path code)",
            jit.main_words as f64 / jit.guest_instructions.max(1) as f64,
            100.0 * jit.memory_accesses as f64 / jit.guest_instructions.max(1) as f64,
            jit.memory_words as f64 / jit.memory_accesses.max(1) as f64,
            100.0 * jit.memory_words as f64 / jit.main_words.max(1) as f64
        );
        println!(
            "fastmem: {} faults sent to slow paths, {} accesses made branches to them; by address top nibble {:?}",
            frey_cpu::fastmem::faults(),
            jit.hot_accesses,
            frey_cpu::fastmem::faults_by_region()
        );
        let sixty_four_bit = frey_cpu::jit::interpreted_in_64_bit_mode();
        if sixty_four_bit > 0 {
            println!(
                "warning: jit: {sixty_four_bit} instructions interpreted in 64-bit mode (blocks are translated for 32-bit code)"
            );
        }
    } else {
        println!("jit: off (interpreter)");
    }
    let mut focus = 0usize;
    match &stop {
        Stop::UnimplementedImport {
            import,
            arguments,
            caller,
            thread,
        } => {
            println!(
                "stop: unimplemented import {} (thread {thread}, called from {caller:08X})",
                import.display_name()
            );
            println!(
                "  r3-r10: {}",
                arguments.map(|a| format!("{a:X}")).join(" ")
            );
            focus = thread_index(&system, *thread);
        }
        Stop::Cpu { thread, .. } | Stop::ImportFailed { thread, .. } => {
            println!("stop: {stop:?}");
            focus = thread_index(&system, *thread);
        }
        other => println!("stop: {other:?}"),
    }
    let threads: Vec<_> = system
        .kernel
        .scheduler
        .threads
        .iter()
        .map(|thread| (thread.block.id, thread.state.gpr[1] as u32))
        .collect();
    for (id, stack) in threads {
        let frames = backtrace(&mut system.memory, stack);
        println!(
            "thread {id:>2} backtrace: {}",
            frames
                .iter()
                .map(|f| format!("{f:08X}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    // FREY_PEEK=addr[+off][>...]: follow pointers; e.g. 9F080670>2890> reads [[9F080670]+2890]
    if let Ok(path) = std::env::var("FREY_PEEK") {
        for expression in path.split(',') {
            let mut address = 0u32;
            let mut text = String::new();
            for (step, part) in expression.split('>').enumerate() {
                let offset = u32::from_str_radix(part.trim(), 16).unwrap_or(0);
                address = if step == 0 {
                    offset
                } else {
                    address.wrapping_add(offset)
                };
                let value = system.memory.read_u32(address).unwrap_or(0xDEAD_DEAD);
                text.push_str(&format!(" [{address:08X}]={value:08X}"));
                address = value;
            }
            println!("peek {expression}:{text}");
        }
    }
    if let Some(id) = std::env::var("FREY_DUMP_REGS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
    {
        if let Some(thread) = system
            .kernel
            .scheduler
            .threads
            .iter()
            .find(|t| t.block.id == id)
        {
            let gprs: Vec<String> = thread
                .state
                .gpr
                .iter()
                .enumerate()
                .map(|(i, v)| format!("r{i}={:08X}", *v as u32))
                .collect();
            println!("thread {id} registers: {}", gprs.join(" "));
        }
    }
    for index in 0..system.kernel.scheduler.threads.len() {
        let calls = system.backtrace(index);
        let thread = &system.kernel.scheduler.threads[index];
        let calls: Vec<String> = calls.iter().map(|a| format!("{a:08X}")).collect();
        println!(
            "thread {:>2}  {:>6.2}G instr  kthread {:08X}  processor {} mask {:02X}  priority {}  pc {:08X}  lr {:08X}  suspend {}  {:?}  calls {}",
            thread.block.id,
            thread.state.retired_instructions as f64 / 1e9,
            thread.block.kthread,
            thread.processor(),
            thread.affinity,
            thread.priority,
            thread.state.pc,
            thread.state.lr,
            thread.suspend_count,
            thread.status,
            calls.join(" ")
        );
    }
    let state = &system.kernel.scheduler.threads[focus].state;
    let pc = state.pc;
    println!(
        "thread {} pc {pc:08X}  lr {:08X}  r1 {:08X}",
        focus + 1,
        state.lr,
        state.gpr[1]
    );
    let decoder = frey_cpu::isa::Decoder::new();
    for offset in 0..CONTEXT_WORDS {
        let address = pc.wrapping_add(4 * offset);
        if let Ok(word) = system.memory.read_u32(address) {
            let text = decoder
                .decode(word)
                .map(|instruction| disasm::format(&instruction, address))
                .unwrap_or_else(|| format!(".long {word:08X}"));
            println!("  {address:08X}  {text}");
        }
    }
    let processor = system.kernel.graphics.processor.clone();
    let processor = processor.lock().unwrap_or_else(|e| e.into_inner());
    let graphics = &system.kernel.graphics;
    let statistics = &processor.statistics;
    println!(
        "gpu: {} packets, {} register writes, {} draws, rptr {:#x}, vblanks {}, swaps {}",
        statistics.packets,
        statistics.register_writes,
        statistics.draws,
        processor.read_pointer,
        graphics.vblanks,
        graphics.swaps_requested
    );
    let mut runs: Vec<_> = statistics.indirect_runs.iter().collect();
    runs.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
    println!(
        "  indirect buffers: {} distinct, most run: {:X?}",
        runs.len(),
        runs.iter().take(6).collect::<Vec<_>>()
    );
    let top_buffers: Vec<u32> = runs.iter().take(4).map(|(base, _)| **base).collect();
    let mut states: Vec<_> = graphics.processor_states.iter().collect();
    states.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
    for (state, count) in states.iter().take(6) {
        match state {
            Some(wait) => println!("  processor state {count:>9}: {wait}"),
            None => println!("  processor state {count:>9}: idle (ring empty)"),
        }
    }
    println!(
        "  predicated packets skipped: {}",
        statistics.predicated_skipped
    );
    for (opcode, count) in statistics
        .predicated_skipped_by_opcode
        .iter()
        .enumerate()
        .filter(|(_, c)| **c > 0)
    {
        println!("    skipped type-3 {opcode:#04x}: {count}");
    }
    println!(
        "  frames the GPU presented (swap markers executed): {}",
        processor.frames
    );
    println!(
        "  ring: {} dwords written by the CPU, {} consumed",
        statistics.ring_written, statistics.ring_consumed
    );
    println!(
        "  interrupts delivered: vblank {}, command processor {}; pending {}",
        graphics.delivered[0],
        graphics.delivered[1],
        graphics.pending.len()
    );
    println!(
        "  wptr {:#x}, waiting on: {}",
        system
            .memory
            .gpu_registers
            .get(frey_gpu::registers::CP_RB_WPTR),
        processor
            .waiting_on
            .map_or("nothing".to_string(), |wait| wait.to_string())
    );
    if let Some(renderer) = &processor.renderer {
        println!("  {}", renderer.report());
    } else {
        // The GPU thread holds the renderer: its report as last published (every few frames)
        println!(
            "  renderer report as last published: {}",
            frey_vulkan::stall::published_report()
        );
    }
    if let Some(thread) = &system.kernel.graphics.gpu_thread {
        for line in thread.time_report() {
            println!("  {line}");
        }
    }
    let wait_at = processor.waiting_on.as_ref().and(processor.waiting_at);
    for (opcode, count) in statistics
        .type3
        .iter()
        .enumerate()
        .filter(|(_, count)| **count > 0)
    {
        println!("  type-3 {opcode:#04x}: {count}");
    }
    let mut missing = processor.warning_list();
    missing.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    for (reason, count) in missing {
        println!("  missing {count:>9} x {reason}");
    }
    // The helpers below lock the processor themselves
    drop(processor);
    if let Some(watch) = system.memory.watch {
        let log = &system.memory.watch_log;
        let gpu = log.iter().filter(|(by_gpu, _)| *by_gpu).count();
        println!(
            "watch {watch:08X}: {} writes ({gpu} by the GPU), the last:",
            log.len()
        );
        for (by_gpu, value) in log.iter().skip(log.len().saturating_sub(12)) {
            println!("  {} {value:#x}", if *by_gpu { "gpu" } else { "cpu" });
        }
        // The code behind the CPU writes (interpreter runs only): count, pc, lr, last value
        let mut sites: std::collections::BTreeMap<
            (u32, u32),
            (usize, u32, std::collections::BTreeSet<u32>),
        > = Default::default();
        for &(pc, lr, value) in &system.memory.watch_sites {
            let site = sites.entry((pc, lr)).or_default();
            site.0 += 1;
            site.1 = value;
            if site.2.len() < 64 {
                site.2.insert(value);
            }
        }
        for ((pc, lr), (count, value, values)) in sites {
            println!("  written at pc {pc:08X} (lr {lr:08X}): {count} times, last {value:#x}, values {values:08X?}");
        }
    }
    for site in &system.memory.watch_value_sites {
        println!(
            "watched value at pc {:08X} (lr {:08X}): {} writes, first {:08X} at {:08X}",
            site.pc, site.lr, site.count, site.value, site.address
        );
    }
    for line in &system.kernel.log {
        println!("kernel: {line}");
    }
    if std::env::var("FREY_SHOW_TOP_IBS").is_ok() {
        for base in &top_buffers {
            print_wait_context(&mut system, *base, 0x40, 0x40, false);
        }
    }
    if let Some((base, size, index, ring)) = wait_at {
        print_wait_context(&mut system, base, size, index, ring);
    }
    if let Ok(path) = std::env::var("FREY_DRAW_LOG_FILE") {
        let text = system.kernel.graphics.processor().draw_log.join("\n");
        let _ = std::fs::write(&path, text);
        println!(
            "draw log: {} draws in {path}",
            system.kernel.graphics.processor().draw_log.len()
        );
    }
    let workers = &system.worker_time;
    let seconds = |counter: &std::sync::atomic::AtomicU64| {
        counter.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9
    };
    if workers.calls.load(std::sync::atomic::Ordering::Relaxed) > 0 {
        println!(
            "workers: guest code {:.1} s, kernel lock held {:.1} s, waited for {:.1} s, idle {:.1} s; {} kernel calls",
            seconds(&workers.guest),
            seconds(&workers.locked),
            seconds(&workers.lock_wait),
            seconds(&workers.idle),
            workers.calls.load(std::sync::atomic::Ordering::Relaxed)
        );
        for line in system.lock_report() {
            println!("{line}");
        }
    }
    if !system.kernel.audio.render_clients.is_empty() {
        let audio = &system.kernel.audio;
        println!(
            "audio: {} frames called back, {} submitted; {} came after their time (latest by {:.1} ms), schedule restarted {} times",
            audio.frames_called,
            audio.frames_submitted,
            audio.frames_late,
            audio.latest_frame_ticks as f64 / 1e4,
            audio.schedule_restarts
        );
        let xma = system.memory.xma_decoder();
        let counts = xma.counts;
        println!(
            "xma: {} packets decoded, {} failed; {} stream ends drained",
            counts.packets, xma.errors, counts.drains
        );
        println!(
            "xma streams: {} begun ({} ask for loops: not applied; {} start inside a packet; {} without a decoder), most contexts at once {}; {} frames decoded, the largest {} samples; cut by reset or release with samples left: {} ({} samples), of them after their input ended {} ({} samples) and with nothing delivered {}; contexts enabled that the decoder left alone (disabled again or locked): {}; output rings filled: {}",
            counts.streams, counts.looping_streams, counts.mid_packet_starts, counts.decoder_failures, counts.most_active, counts.frames, counts.largest_frame,
            counts.cut_streams, counts.cut_samples, counts.cut_after_input_end, counts.cut_after_input_end_samples, counts.cut_unheard, counts.left_alone, counts.rings_filled
        );
        drop(xma);
    }
    let contexts = system
        .kernel
        .audio
        .contexts
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if !contexts.is_empty() {
        println!("xma contexts:");
        let mut contexts: Vec<_> = contexts.iter().collect();
        contexts.sort_by_key(|(address, _)| **address);
        for (address, context) in contexts {
            println!("  {address:08X} {context:?}");
        }
    }
    drop(contexts);
    if let Ok(path) = std::env::var("FREY_RENDER_LOG_FILE") {
        if let Some(renderer) = system.kernel.graphics.processor().renderer.as_ref() {
            let _ = std::fs::write(&path, renderer.log_lines().join("\n"));
        }
    }
    if let Ok(directory) = std::env::var("FREY_DUMP_RESOLVES") {
        let _ = std::fs::create_dir_all(&directory);
        if let Some(renderer) = system.kernel.graphics.processor().renderer.as_mut() {
            for (address, width, height, mut rgba) in renderer.resolved_images() {
                let nonzero = rgba.chunks_exact(4).filter(|p| p[..3] != [0, 0, 0]).count();
                for pixel in rgba.chunks_exact_mut(4) {
                    pixel[3] = 0xFF;
                }
                let path = format!("{directory}/resolve-{address:08x}-{width}x{height}.png");
                let _ = std::fs::write(&path, frey_formats::png::encode(width, height, &rgba));
                println!("resolve {address:08x} {width}x{height}: {nonzero} non-black pixels");
            }
        }
    }
    if let Ok(directory) = std::env::var("FREY_DUMP_SHADERS") {
        use frey_gpu::shader::disasm::{disassemble, Stage};
        let _ = std::fs::create_dir_all(&directory);
        let shaders = &system.kernel.graphics.processor().loaded_shaders;
        for (hash, (pixel, words)) in shaders {
            let stage = if *pixel { Stage::Pixel } else { Stage::Vertex };
            let name = format!("{}-{hash:016x}", if *pixel { "ps" } else { "vs" });
            let raw: String = words
                .chunks(3)
                .enumerate()
                .map(|(i, c)| {
                    format!(
                        "{i:3x}: {}\n",
                        c.iter()
                            .map(|w| format!("{w:08x}"))
                            .collect::<Vec<_>>()
                            .join(" ")
                    )
                })
                .collect();
            let text = format!("{}\n-- raw slots\n{raw}", disassemble(words, stage));
            let _ = std::fs::write(format!("{directory}/{name}.txt"), text);
        }
        println!("shaders: {} written to {directory}", shaders.len());
    }
    if let Ok(path) = std::env::var("FREY_SCREENSHOT") {
        match save_front_buffer(&mut system, &path) {
            Ok(summary) => println!("front buffer saved to {path}: {summary}"),
            Err(reason) => println!("front buffer not saved: {reason}"),
        }
    }
    if let Ok(path) = std::env::var("FREY_DUMP_RING") {
        dump_ring(&mut system, &path)?;
        println!("ring dumped to {path}");
    }
    let log = &system.kernel.files.log;
    // FREY_FILE_LOG=<file>: every file request, not only the last ones
    if let Ok(path) = std::env::var("FREY_FILE_LOG") {
        let lines: Vec<&str> = log.iter().map(String::as_str).collect();
        let _ = std::fs::write(&path, lines.join("\n"));
    }
    println!(
        "file requests: {} (older ones dropped: {})",
        log.len(),
        log.dropped
    );
    for line in log.iter().rev().take(FILE_LOG_SHOWN).rev() {
        println!("  {line}");
    }
    // Saves: every content package call and write, wherever they are in the log
    let saves: Vec<&String> = log.saves.iter().collect();
    if !saves.is_empty() {
        println!("save requests: {}", saves.len());
        for line in saves.iter().take(FILE_LOG_SHOWN) {
            println!("  {line}");
        }
    }
    let display = system.memory.gpu_registers.display();
    if !display.counts.is_empty() {
        let gamma = &display.gamma;
        println!(
            "gamma ramp: {:?} shown, {} data writes",
            gamma.shown(),
            gamma.generation
        );
        for kind in [
            frey_gpu::display::LutKind::Table,
            frey_gpu::display::LutKind::Pwl,
        ] {
            let samples: Vec<String> = [0u32, 64, 128, 256, 384, 512, 640, 768, 896, 1023]
                .iter()
                .map(|&input| {
                    let out = |channel| gamma.output_of(kind, channel, input);
                    format!("{input}:{}/{}/{}", out(0), out(1), out(2))
                })
                .collect();
            println!("  {kind:?} (input:r/g/b of 1023): {}", samples.join(" "));
        }
        println!("display register writes (byte offset: count, last value):");
        for (register, (count, value)) in &display.counts {
            println!("  {:04X}: {count:>5}  {value:08X}", register * 4);
        }
    }
    for ((select, ran), count) in &system
        .kernel
        .graphics
        .processor()
        .statistics
        .predicated_draws
    {
        println!(
            "  predicated draws, bin select {select:016X}: {count} {}",
            if *ran { "drawn" } else { "skipped" }
        );
    }
    if std::env::var("FREY_PACING").is_ok() {
        // Per second: frames presented, longest interval, intervals over 50 ms
        let times = &system.kernel.graphics.present_times;
        let mut second = 0u64;
        let (mut count, mut longest, mut long) = (0u32, 0u64, 0u32);
        println!("pacing (second: frames, longest interval ms, intervals > 50 ms):");
        for pair in times.windows(2) {
            let at = pair[1] / 1_000_000_000;
            if at != second {
                println!(
                    "  {second:>4}: {count:>3} {:>6.1} {long:>3}",
                    longest as f64 / 1e6
                );
                (second, count, longest, long) = (at, 0, 0, 0);
            }
            let interval = pair[1] - pair[0];
            count += 1;
            longest = longest.max(interval);
            long += (interval > 50_000_000) as u32;
        }
    }
    let mut turns: Vec<_> = system.thread_time.iter().collect();
    turns.sort_by_key(|(_, (_, _, nanos))| std::cmp::Reverse(*nanos));
    println!("host time by thread (turns, instructions, instructions per turn, seconds):");
    for (thread, (count, instructions, nanos)) in turns.iter().take(16) {
        println!(
            "  thread {thread:>2}  {count:>10}  {:>7.2}G  {:>7}  {:>7.2} s",
            *instructions as f64 / 1e9,
            instructions / (*count).max(1),
            *nanos as f64 / 1e9
        );
    }
    let mut waits: Vec<_> = system.kernel.scheduler.wait_profile.iter().collect();
    waits.sort_by_key(|(_, totals)| std::cmp::Reverse(totals.ticks));
    println!("{}", frey_gpu::freeze_journal::report());
    for line in system.timeout_report() {
        println!("{line}");
    }
    println!("waits (thread, call, caller: count, total ms, longest ms, timed out):");
    for ((thread, call, caller), t) in waits.iter().take(24) {
        println!(
            "  thread {thread:>2}  {call:08X} {caller:08X}  {:>8}  {:>9.1} ms  {:>7.1} ms  {}",
            t.count,
            t.ticks as f64 / 10_000.0,
            t.longest as f64 / 10_000.0,
            t.timeouts
        );
    }
    let mut samples: Vec<_> = system.samples.iter().collect();
    samples.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
    // FREY_HOT_FILE=<path>: all of them, "count thread pc" (hex) a line
    if let Ok(path) = std::env::var("FREY_HOT_FILE") {
        let lines: Vec<String> = samples
            .iter()
            .map(|((thread, pc), count)| format!("{count} {thread} {pc:08x}"))
            .collect();
        let hints: Vec<String> = system
            .yield_hints
            .iter()
            .map(|((thread, pc), count)| format!("{count} {thread} {pc:08x}"))
            .collect();
        let _ = std::fs::write(format!("{path}.hints"), hints.join("\n"));
        let callers: Vec<String> = system
            .import_callers
            .iter()
            .map(|((slot, thread, lr), count)| {
                let name = system.imports[*slot as usize].import.display_name();
                format!("{count} {thread} {lr:08x} {name}")
            })
            .collect();
        let _ = std::fs::write(format!("{path}.calls"), callers.join("\n"));
        let _ = std::fs::write(path, lines.join("\n"));
    }
    println!("hot spots (thread, pc at quantum end):");
    for ((thread, pc), count) in samples.iter().take(16) {
        println!("  {count:>7}  thread {thread:>2}  {pc:08X}");
    }
    let mut calls: Vec<_> = system
        .imports
        .iter()
        .filter(|slot| slot.calls > 0)
        .map(|slot| (slot.import.display_name(), slot.calls))
        .collect();
    calls.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    println!("imports called: {}", calls.len());
    for (name, count) in calls.iter() {
        println!("  {count:>8}  {name}");
    }
    Ok(())
}

/// One stderr line a second while a scripted run goes: presented frames per second, the
/// GPU thread's busy share and the device heat (`frey_system::device_heat`). The same numbers
/// as the app report's history, so headless phone runs can be compared with app runs.
struct SecondLines {
    heat: frey_system::device_heat::DeviceHeat,
    started: Instant,
    /// Time, presented frames and GPU thread busy nanoseconds at the previous line
    last: (Instant, u64, u64),
}

impl SecondLines {
    fn new(system: &System) -> Self {
        let now = Instant::now();
        Self {
            heat: frey_system::device_heat::DeviceHeat::find(),
            started: now,
            last: (
                now,
                system.kernel.graphics.frames(),
                system.graphics_busy_nanos(),
            ),
        }
    }

    fn tick(&mut self, system: &System) {
        let window = self.last.0.elapsed().as_secs_f64();
        if window < 1.0 {
            return;
        }
        let (frames, busy) = (
            system.kernel.graphics.frames(),
            system.graphics_busy_nanos(),
        );
        let (paced, longest, late) = frey_gpu::command_processor::frame_gaps::take();
        let frame_count = (frames - self.last.1).max(1) as f64;
        eprintln!(
            "second {:>6.1} s: {:>5.1} frames/s; longest frame {:.1} ms, {} of {} over {} ms; GPU thread {:.1} ms a frame ({:.0}%); {}",
            self.started.elapsed().as_secs_f64(),
            (frames - self.last.1) as f64 / window,
            longest,
            late,
            paced,
            frey_gpu::command_processor::frame_gaps::LATE_GAP_MS,
            busy.saturating_sub(self.last.2) as f64 / 1e6 / frame_count,
            busy.saturating_sub(self.last.2) as f64 / 1e9 / window * 100.0,
            self.heat.sample()
        );
        self.last = (Instant::now(), frames, busy);
    }
}

/// The kernel log and the last file and save requests of an executable the title replaces
/// (XamLoaderLaunchTitle): the report at the end shows only the last one's
fn print_outgoing_title(system: &System) {
    for line in &system.kernel.log {
        println!("  kernel: {line}");
    }
    let log = &system.kernel.files.log;
    for line in log.iter().rev().take(FILE_LOG_SHOWN).rev() {
        println!("  file: {line}");
    }
    for line in log.saves.iter().take(FILE_LOG_SHOWN) {
        println!("  save: {line}");
    }
}
