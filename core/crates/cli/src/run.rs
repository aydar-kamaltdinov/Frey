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
    let Some(ring) = system.kernel.graphics.processor.ring else {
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
    let _ = std::fs::create_dir_all(directory);
    let mut saved = 0;
    let mut last_swaps = 0;
    let mut remaining = steps;
    loop {
        let before = system.retired_instructions;
        let stop = system.run(remaining.min(FRAME_SLICE));
        remaining -= (system.retired_instructions - before).min(remaining);
        let swaps = system.kernel.graphics.swaps_requested;
        if swaps != last_swaps && saved < max {
            last_swaps = swaps;
            let path = format!("{directory}/frame-{swaps:05}.png");
            match save_front_buffer(system, &path) {
                Ok(summary) => println!("frame {swaps}: {path} ({summary})"),
                Err(reason) => println!("frame {swaps}: not saved: {reason}"),
            }
            saved += 1;
        }
        if !matches!(stop, Stop::StepLimit) || remaining == 0 {
            return stop;
        }
    }
}

fn run_limited(system: &mut System, steps: u64) -> Stop {
    if let Ok(directory) = std::env::var("FREY_FRAMES_DIR") {
        return run_with_frames(system, steps, &directory);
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
    // The renderer keeps resolves on the GPU: capture its image of the front buffer
    if let Some(renderer) = system.kernel.graphics.processor.renderer.as_mut() {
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

fn run(arguments: &[String]) -> Result<()> {
    let path = arguments
        .first()
        .ok_or_else(|| Error::malformed("usage: frey-run <dump|xex> [max steps]"))?;
    let steps = arguments
        .get(1)
        .and_then(|text| text.parse().ok())
        .unwrap_or(DEFAULT_STEPS);
    let (xex, disc) = load(Path::new(path))?;
    let mut system =
        System::load(&xex, disc).map_err(|error| Error::malformed(format!("load: {error:?}")))?;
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
                system.kernel.graphics.processor.renderer = Some(Box::new(renderer));
            }
            Err(reason) => println!("renderer: none ({reason})"),
        }
    }
    if let Ok(count) = std::env::var("FREY_LOG_DRAWS") {
        system.kernel.graphics.processor.draw_log_remaining = count.parse().unwrap_or(64);
    }
    let started = Instant::now();
    let stop = run_limited(&mut system, steps);
    let elapsed = started.elapsed();
    let retired = system.retired_instructions;
    println!(
        "ran {retired} instructions in {:.2} s ({:.1} M/s)",
        elapsed.as_secs_f64(),
        retired as f64 / elapsed.as_secs_f64().max(1e-9) / 1e6
    );
    println!(
        "decode cache flushes: {}",
        system.interpreter().decode_cache_flushes()
    );
    let jit = system.cpu().statistics();
    if system.cpu().enabled() {
        println!(
            "jit: {} blocks, {} guest instructions ({:.1} per block), {} KiB code, {} flushes",
            jit.blocks,
            jit.guest_instructions,
            jit.guest_instructions as f64 / jit.blocks.max(1) as f64,
            jit.code_bytes / 1024,
            jit.flushes
        );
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
    for thread in &system.kernel.scheduler.threads {
        println!(
            "thread {:>2}  {:>6.2}G instr  kthread {:08X}  pc {:08X}  lr {:08X}  suspend {}  {:?}",
            thread.block.id,
            thread.state.retired_instructions as f64 / 1e9,
            thread.block.kthread,
            thread.state.pc,
            thread.state.lr,
            thread.suspend_count,
            thread.status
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
    let graphics = &system.kernel.graphics;
    let statistics = &graphics.processor.statistics;
    println!(
        "gpu: {} packets, {} register writes, {} draws, rptr {:#x}, vblanks {}, swaps {}",
        statistics.packets,
        statistics.register_writes,
        statistics.draws,
        graphics.processor.read_pointer,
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
        println!("  processor state {count:>9}: {state}");
    }
    println!(
        "  predicated packets skipped: {}",
        statistics.predicated_skipped
    );
    println!(
        "  frames the GPU presented (swap markers executed): {}",
        graphics.processor.frames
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
        graphics
            .processor
            .waiting_on
            .as_deref()
            .unwrap_or("nothing")
    );
    if let Some(renderer) = &graphics.processor.renderer {
        println!("  {}", renderer.report());
    }
    let wait_at = graphics
        .processor
        .waiting_on
        .as_ref()
        .and(graphics.processor.waiting_at);
    for (opcode, count) in statistics
        .type3
        .iter()
        .enumerate()
        .filter(|(_, count)| **count > 0)
    {
        println!("  type-3 {opcode:#04x}: {count}");
    }
    let mut missing: Vec<_> = graphics.processor.warnings.iter().collect();
    missing.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
    for (reason, count) in missing {
        println!("  missing {count:>9} x {reason}");
    }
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
        let text = system.kernel.graphics.processor.draw_log.join("\n");
        let _ = std::fs::write(&path, text);
        println!(
            "draw log: {} draws in {path}",
            system.kernel.graphics.processor.draw_log.len()
        );
    }
    if let Ok(path) = std::env::var("FREY_RENDER_LOG_FILE") {
        if let Some(renderer) = system.kernel.graphics.processor.renderer.as_ref() {
            let _ = std::fs::write(&path, renderer.log_lines().join("\n"));
        }
    }
    if let Ok(directory) = std::env::var("FREY_DUMP_RESOLVES") {
        let _ = std::fs::create_dir_all(&directory);
        if let Some(renderer) = system.kernel.graphics.processor.renderer.as_mut() {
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
        let shaders = &system.kernel.graphics.processor.loaded_shaders;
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
    println!("file requests: {}", log.len());
    for line in log.iter().rev().take(FILE_LOG_SHOWN).rev() {
        println!("  {line}");
    }
    let mut samples: Vec<_> = system.samples.iter().collect();
    samples.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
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
