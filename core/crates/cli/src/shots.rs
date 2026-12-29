// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Capture named frames and measure intervals between frame markers.
//! Saving a PNG pauses guest execution while the video clock keeps advancing.
//! Use FREY_SHOTS=@f30,@f210 to measure without image or memory captures.
//! Unnamed markers also report CLOCK_MONOTONIC for joining device power
//! readings and simpleperf samples from the same boot.

use super::{save_front_buffer, System};
use std::time::Instant;

/// Screenshots at presented frames (env `FREY_SHOTS` = `name@f<frame>,...`, saved as
/// `FREY_SHOTS_DIR/<name>.png`); the run stops once all are taken. `FREY_SHOTS_MEMORY=1`
/// also saves guest memory with each shot (`GuestMemory::dump`).
pub(super) struct Shots {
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
        let mut counters = system.repeat_profile();
        let graphics = &system.kernel.graphics;
        let (frame, renderer) = {
            let processor = graphics.processor();
            if let Some(rows) = counters.as_mut() {
                let stats = &processor.statistics;
                rows.extend([
                    ("gpu.draws".to_owned(), stats.draws),
                    ("gpu.packets".to_owned(), stats.packets),
                    ("gpu.process".to_owned(), stats.process_calls),
                    ("gpu.no_packet".to_owned(), stats.no_packet_polls),
                    ("gpu.wait".to_owned(), stats.wait_checks),
                    ("gpu.blocked".to_owned(), stats.wait_blocked),
                    ("gpu.retry".to_owned(), stats.wait_retries),
                    ("gpu.same_wait".to_owned(), stats.wait_retries_unchanged),
                ]);
            }
            let work = processor
                .renderer
                .as_ref()
                .and_then(|renderer| renderer.completed_work());
            (processor.frames, work)
        };
        if let Some(mut rows) = counters {
            use std::fmt::Write;
            rows.sort_unstable();
            let mut output = String::new();
            for (key, n) in rows {
                writeln!(output, "repeat\t{frame}\t{key}\t{n}").unwrap();
            }
            print!("{output}");
        }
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

fn parse_points(text: &str) -> Vec<(String, u64)> {
    let mut pending: Vec<(String, u64)> = text
        .split(',')
        .filter_map(|item| {
            let (name, frame) = item.trim().split_once("@f")?;
            Some((name.to_string(), frame.parse().ok()?))
        })
        .collect();
    pending.sort_by_key(|(_, frame)| *frame);
    pending
}

impl Shots {
    pub(super) fn from_env() -> Option<Self> {
        let text = std::env::var("FREY_SHOTS").ok()?;
        let directory = std::env::var("FREY_SHOTS_DIR").unwrap_or_else(|_| ".".into());
        let pending = parse_points(&text);
        if pending.iter().any(|(name, _)| !name.is_empty()) {
            let _ = std::fs::create_dir_all(&directory);
        }
        Some(Self {
            pending,
            directory,
            started: Instant::now(),
            last: None,
        })
    }

    /// Takes the shots whose frame has come; true once none are left.
    pub(super) fn take(&mut self, system: &mut System) -> bool {
        let frame = system.kernel.graphics.frames();
        while self.pending.first().is_some_and(|(_, at)| *at <= frame) {
            let (name, at) = self.pending.remove(0);
            if name.is_empty() {
                let stamp = monotonic_nanos();
                println!(
                    "mark at frame {frame} (asked {at}) after {:.6} s (cpu {:.6} s)",
                    self.started.elapsed().as_secs_f64(),
                    process_cpu_seconds()
                );
                if let Some(ns) = stamp {
                    println!("frame clock {frame} monotonic_ns {ns}");
                }
                self.budget(system);
                continue;
            }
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

fn monotonic_nanos() -> Option<u128> {
    let mut time = std::mem::MaybeUninit::uninit();
    // SAFETY: clock_gettime initializes the timespec on success.
    let time = unsafe {
        if libc::clock_gettime(libc::CLOCK_MONOTONIC, time.as_mut_ptr()) != 0 {
            return None;
        }
        time.assume_init()
    };
    Some(std::time::Duration::new(time.tv_sec as u64, time.tv_nsec as u32).as_nanos())
}

#[test]
fn frame_markers_use_the_device_monotonic_clock() {
    let first = monotonic_nanos().unwrap();
    assert!(monotonic_nanos().unwrap() >= first);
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

#[test]
fn markers_and_captures_keep_frame_order() {
    assert_eq!(
        parse_points("end@f210, @f30,bad@fx,@f210"),
        vec![
            (String::new(), 30),
            ("end".into(), 210),
            (String::new(), 210)
        ]
    );
}
