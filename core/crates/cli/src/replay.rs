// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! frey-replay: runs a recording of the renderer's inputs (`FREY_RECORD` in frey-run) through a
//! fresh Vulkan renderer, without the CPU, kernel or the game's way to the scene.
//!
//! Usage: `frey-replay <recording> <out.png> [last-frame]` — the front buffer of the last frame. The
//! renderer's debugging switches (FREY_SKIP_SHADER, FREY_LOG_DRAW_STATE, FREY_DUMP_DRAW, …)
//! work as in frey-run; FREY_REPLAY_FRAMES=<dir> also saves every frame;
//! FREY_RENDER_LOG_FILE=<file> writes the renderer's log lines; FREY_DUMP_RESOLVES=<dir> saves
//! every resolve output at the end; FREY_REPLAY_REPEAT=<n> replays it n more times;
//! FREY_REPLAY_DISASM=<dir> writes a listing of every shader drawn with.
//! An optional 1-based last frame stops the stream at a complete frame. The prefix
//! is needed for render targets, caches and earlier GPU writes. FREY_REPLAY_COMMANDS=N
//! logs ordered renderer calls for frame N without forcing an intermediate fence.

mod shader_early;

use std::collections::BTreeMap;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use frey_gpu::renderer::{Draw, Renderer};
use frey_gpu::replay::{Call, Replay};

fn save(renderer: &mut dyn Renderer, path: &str) -> bool {
    let Some((width, height, rgba)) = renderer.latest_frame() else {
        return false;
    };
    std::fs::write(path, frey_formats::png::encode(width, height, &rgba)).is_ok()
}

fn frame_number(value: &str) -> Result<u32, String> {
    value
        .parse::<u32>()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("expected a positive recording frame, got {value:?}"))
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().collect();
    let (Some(recording), Some(out)) = (arguments.get(1), arguments.get(2)) else {
        eprintln!("usage: frey-replay <recording> <out.png> [last-frame]");
        return ExitCode::from(2);
    };
    let last = arguments.get(3).map(|v| frame_number(v)).transpose();
    let log = std::env::var("FREY_REPLAY_COMMANDS")
        .ok()
        .map(|v| frame_number(&v))
        .transpose();
    let (last, log) = match (last, log) {
        (Ok(last), Ok(log)) => (last, log),
        (Err(error), _) | (_, Err(error)) => {
            eprintln!("{error}");
            return ExitCode::from(2);
        }
    };
    let mut replay = match Replay::open(recording) {
        Ok(replay) => replay,
        Err(error) => {
            eprintln!("{recording}: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut renderer = match frey_vulkan::renderer::VulkanRenderer::new() {
        Ok(renderer) => renderer,
        Err(reason) => {
            eprintln!("renderer: {reason}");
            return ExitCode::FAILURE;
        }
    };
    let frames_dir = std::env::var("FREY_REPLAY_FRAMES").ok();
    if let Some(directory) = &frames_dir {
        let _ = std::fs::create_dir_all(directory);
    }
    // FREY_REPLAY_REPEAT=n: the recording n more times on the same renderer (profiling)
    let mut repeats: u32 = std::env::var("FREY_REPLAY_REPEAT")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(0);
    let started = Instant::now();
    let (mut draws, mut frames) = (0u64, 0u32);
    // Host time inside the renderer's calls (the rest is reading the recording)
    // These calls run serially. Worker and device timings overlap them.
    let mut draw_time = Duration::ZERO;
    let mut idle = Duration::ZERO;
    let mut read_wait = Duration::ZERO;
    let mut read = Duration::ZERO;
    let mut sample_count = Duration::ZERO;
    let mut frame_end = Duration::ZERO;
    let mut frame_draws = 0;
    let trace = frey_gpu::renderer::pipeline_trace_enabled();
    let mut dropped: BTreeMap<String, u64> = BTreeMap::new();
    // FREY_REPLAY_SHADERS: the draws by (vertex, pixel) shader hash prefix, for FREY_SKIP_SHADER
    let list_shaders = std::env::var("FREY_REPLAY_SHADERS").is_ok();
    let mut shader_pairs: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    // FREY_REPLAY_DISASM=<dir>: a listing of every shader the recording draws with
    let disasm_dir = std::env::var("FREY_REPLAY_DISASM").ok();
    let mut listed: std::collections::HashSet<u64> = std::collections::HashSet::new();
    // Measuring (env FREY_REPLAY_SHADER_EARLY=1): which shaders the game's memory already held
    // when the recording began, against the frame each was first drawn with
    let mut early = std::env::var_os("FREY_REPLAY_SHADER_EARLY")
        .is_some()
        .then(crate::shader_early::EarlyShaders::default);
    loop {
        let call = match replay.next() {
            Ok(Some(call)) => call,
            Ok(None) if repeats > 0 => {
                repeats -= 1;
                match Replay::open(recording) {
                    Ok(again) => replay = again,
                    Err(error) => {
                        eprintln!("{recording}: {error}");
                        return ExitCode::FAILURE;
                    }
                }
                continue;
            }
            Ok(None) if last.is_some() => {
                eprintln!("{recording}: requested frame beyond end ({frames} complete frames)");
                return ExitCode::FAILURE;
            }
            Ok(None) => {
                if let Some(early) = early.take() {
                    early.report();
                }
                break;
            }
            Err(error) => {
                eprintln!("{recording}: {error}");
                return ExitCode::FAILURE;
            }
        };
        let frame = frames + 1;
        let logging = log == Some(frame);
        match call {
            Call::VizQuery(word) => renderer.viz_query(word),
            Call::Draw {
                viz,
                opcode,
                initiator,
                payload,
                vertex_shader,
                pixel_shader,
            } => {
                draws += 1;
                let draw = Draw {
                    opcode,
                    initiator,
                    payload: &payload,
                    vertex_shader: &vertex_shader,
                    pixel_shader: &pixel_shader,
                    vertex_hash: frey_gpu::renderer::shader_hash(&vertex_shader),
                    pixel_hash: frey_gpu::renderer::shader_hash(&pixel_shader),
                };
                frame_draws += 1;
                if let Some(early) = early.as_mut() {
                    early.drawn(&replay.bus, frame, draw.vertex_hash, &vertex_shader, false);
                    early.drawn(&replay.bus, frame, draw.pixel_hash, &pixel_shader, true);
                }
                if logging {
                    eprintln!("replay draw frame={frame} index={frame_draws} global={draws} opcode={opcode:02x} initiator={initiator:08x} vs={:016x} ps={:016x}",draw.vertex_hash,draw.pixel_hash);
                }
                if let Some(directory) = &disasm_dir {
                    use frey_gpu::shader::disasm::{disassemble, Stage};
                    for (words, hash, stage, prefix) in [
                        (&vertex_shader, draw.vertex_hash, Stage::Vertex, "vs"),
                        (&pixel_shader, draw.pixel_hash, Stage::Pixel, "ps"),
                    ] {
                        if listed.insert(hash) {
                            let _ = std::fs::create_dir_all(directory);
                            let path = format!("{directory}/{prefix}-{hash:016x}.txt");
                            // The raw words too, in frey-run's FREY_DUMP_SHADERS layout (tests
                            // translate shaders from such listings)
                            let raw: String = words
                                .chunks(3)
                                .enumerate()
                                .map(|(i, c)| {
                                    let words: Vec<String> =
                                        c.iter().map(|w| format!("{w:08x}")).collect();
                                    format!("{i:3x}: {}\n", words.join(" "))
                                })
                                .collect();
                            let text =
                                format!("{}\n-- raw slots\n{raw}", disassemble(words, stage));
                            let _ = std::fs::write(&path, text);
                        }
                    }
                }
                if list_shaders {
                    *shader_pairs
                        .entry((draw.vertex_hash >> 32, draw.pixel_hash >> 32))
                        .or_default() += 1;
                }
                let began = Instant::now();
                let result = match viz {
                    Some(word) => renderer.draw_viz(&mut replay.bus, &draw, word),
                    None => renderer.draw(&mut replay.bus, &draw),
                };
                if let Err(reason) = result {
                    if !dropped.contains_key(&reason) {
                        eprintln!(
                            "draw dropped: {reason}; the first: vs {:016x} ps {:016x} initiator {:08X}",
                            draw.vertex_hash, draw.pixel_hash, draw.initiator
                        );
                    }
                    *dropped.entry(reason).or_default() += 1;
                }
                draw_time += began.elapsed();
            }
            Call::Idle => {
                let began = Instant::now();
                renderer.idle(&mut replay.bus);
                idle += began.elapsed();
            }
            Call::GpuRead { physical, wait } => {
                let began = Instant::now();
                if wait {
                    renderer.materialize_gpu_read(&mut replay.bus, physical);
                } else {
                    renderer.request_gpu_read(&mut replay.bus, physical);
                }
                let elapsed = began.elapsed();
                if wait {
                    read_wait += elapsed;
                } else {
                    read += elapsed;
                }
                if logging || trace {
                    eprintln!("replay readback frame={frame} after_draw={frame_draws} physical={physical:08x} wait={wait} call_ms={:.3}", elapsed.as_secs_f64()*1000.0);
                }
            }
            Call::SampleCount { address } => {
                if logging {
                    eprintln!("replay sample frame={frame} after_draw={frame_draws} address={address:08x}");
                }
                let began = Instant::now();
                renderer.sample_count(&mut replay.bus, address);
                // Debugging (env FREY_REPLAY_IDLE): the command processor idle after each
                // sample count, as live runs are while the title polls for the count (idle
                // calls are not recorded)
                if std::env::var_os("FREY_REPLAY_IDLE").is_some() {
                    renderer.idle(&mut replay.bus);
                }
                sample_count += began.elapsed();
            }
            Call::FrameEnd { front_buffer } => {
                let began = Instant::now();
                renderer.frame_end(&mut replay.bus, front_buffer);
                frame_end += began.elapsed();
                frames += 1;
                if trace || logging {
                    eprintln!("replay end frame={frame} draws={frame_draws} front={front_buffer:08x} at_s={:.6}",frey_gpu::freeze_journal::seconds());
                }
                frame_draws = 0;
                if let Some(directory) = &frames_dir {
                    renderer.finish();
                    save(&mut renderer, &format!("{directory}/frame-{frames:03}.png"));
                    // FREY_REPLAY_RESOLVES: every resolve output after each frame too
                    // (`=<frame>`: that frame only)
                    let resolves = std::env::var("FREY_REPLAY_RESOLVES").ok();
                    if resolves.as_deref().is_some_and(|v| {
                        v.parse::<u64>()
                            .map_or(true, |frame| frame == frames as u64)
                    }) {
                        // FREY_REPLAY_ALPHA: alpha kept (passes that write only alpha)
                        let keep_alpha = std::env::var("FREY_REPLAY_ALPHA").is_ok();
                        for (address, width, height, mut rgba) in renderer.resolved_images() {
                            for pixel in rgba.chunks_exact_mut(4) {
                                if keep_alpha {
                                    pixel.copy_from_slice(&[pixel[3], pixel[3], pixel[3], 0xFF]);
                                } else {
                                    pixel[3] = 0xFF;
                                }
                            }
                            let path = format!(
                                "{directory}/frame-{frames:03}-resolve-{address:08x}-{width}x{height}.png"
                            );
                            let _ = std::fs::write(
                                &path,
                                frey_formats::png::encode(width, height, &rgba),
                            );
                        }
                    }
                }
                if last == Some(frames) {
                    break;
                }
            }
        }
    }
    // A final fence may still own timestamps for the last frame.
    let began = Instant::now();
    renderer.finish();
    let finish = began.elapsed();
    let rendering = draw_time + idle + read_wait + read + sample_count + frame_end + finish;
    println!(
        "replayed {frames} frames, {draws} draws in {:.2} s ({:.2} s in renderer calls including waits, {:.2} µs a draw)",
        started.elapsed().as_secs_f64(),
        rendering.as_secs_f64(),
        rendering.as_secs_f64() * 1e6 / draws.max(1) as f64
    );
    let ms = |time: Duration| time.as_secs_f64() * 1000.0;
    println!(
        "renderer calls (ms, including waits): draw {:.3}, idle {:.3}, read(wait) {:.3}, read(no wait) {:.3}, sample count {:.3}, frame end {:.3}, final finish {:.3}",
        ms(draw_time), ms(idle), ms(read_wait), ms(read), ms(sample_count), ms(frame_end), ms(finish)
    );
    for ((vertex, pixel), count) in &shader_pairs {
        println!("  shaders vs {vertex:08x} ps {pixel:08x}: {count} draws");
    }
    for (reason, count) in &dropped {
        println!("  dropped {count:>8} x {reason}");
    }
    println!("{}", renderer.report());
    if let Ok(path) = std::env::var("FREY_RENDER_LOG_FILE") {
        let _ = std::fs::write(&path, renderer.log_lines().join("\n"));
    }
    if let Ok(directory) = std::env::var("FREY_DUMP_RESOLVES") {
        let _ = std::fs::create_dir_all(&directory);
        for (address, width, height, mut rgba) in renderer.resolved_images() {
            for pixel in rgba.chunks_exact_mut(4) {
                pixel[3] = 0xFF;
            }
            let path = format!("{directory}/resolve-{address:08x}-{width}x{height}.png");
            let _ = std::fs::write(&path, frey_formats::png::encode(width, height, &rgba));
        }
    }
    if save(&mut renderer, out) {
        println!("last frame saved to {out}");
        ExitCode::SUCCESS
    } else {
        eprintln!("no frame to save");
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_numbers_start_at_one() {
        assert_eq!(frame_number("17").unwrap(), 17);
        for bad in ["", "-1", "0", "2.5", "4294967296"] {
            assert!(frame_number(bad).is_err());
        }
    }
}
