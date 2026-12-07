// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! frey-replay: runs a recording of the renderer's inputs (`FREY_RECORD` in frey-run) through a
//! fresh Vulkan renderer, without the CPU, kernel or the game's way to the scene.
//!
//! Usage: `frey-replay <recording> <out.png>` — the front buffer of the last frame. The
//! renderer's debugging switches (FREY_SKIP_SHADER, FREY_LOG_DRAW_STATE, FREY_DUMP_DRAW, …)
//! work as in frey-run; FREY_REPLAY_FRAMES=<dir> also saves every frame;
//! FREY_RENDER_LOG_FILE=<file> writes the renderer's log lines; FREY_DUMP_RESOLVES=<dir> saves
//! every resolve output at the end; FREY_REPLAY_REPEAT=<n> replays it n more times;
//! FREY_REPLAY_DISASM=<dir> writes a listing of every shader drawn with.

use std::collections::BTreeMap;
use std::process::ExitCode;
use std::time::Instant;

use frey_gpu::renderer::{Draw, Renderer};
use frey_gpu::replay::{Call, Replay};

fn save(renderer: &mut dyn Renderer, path: &str) -> bool {
    let Some((width, height, rgba)) = renderer.latest_frame() else {
        return false;
    };
    std::fs::write(path, frey_formats::png::encode(width, height, &rgba)).is_ok()
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().collect();
    let (Some(recording), Some(out)) = (arguments.get(1), arguments.get(2)) else {
        eprintln!("usage: frey-replay <recording> <out.png>");
        return ExitCode::from(2);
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
    let mut rendering = std::time::Duration::ZERO;
    let mut dropped: BTreeMap<String, u64> = BTreeMap::new();
    // FREY_REPLAY_SHADERS: the draws by (vertex, pixel) shader hash prefix, for FREY_SKIP_SHADER
    let list_shaders = std::env::var("FREY_REPLAY_SHADERS").is_ok();
    let mut shader_pairs: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    // FREY_REPLAY_DISASM=<dir>: a listing of every shader the recording draws with
    let disasm_dir = std::env::var("FREY_REPLAY_DISASM").ok();
    let mut listed: std::collections::HashSet<u64> = std::collections::HashSet::new();
    loop {
        let call = match replay.next() {
            Ok(Some(call)) => call,
            Ok(None) if repeats > 0 => {
                repeats -= 1;
                match Replay::open(recording) {
                    Ok(again) => replay = again,
                    Err(error) => {
                        eprintln!("{recording}: {error}");
                        break;
                    }
                }
                continue;
            }
            Ok(None) => break,
            Err(error) => {
                eprintln!("{recording}: {error}");
                break;
            }
        };
        match call {
            Call::Draw {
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
                if let Err(reason) = renderer.draw(&mut replay.bus, &draw) {
                    *dropped.entry(reason).or_default() += 1;
                }
                rendering += began.elapsed();
            }
            Call::SampleCount { address } => {
                let began = Instant::now();
                renderer.sample_count(&mut replay.bus, address);
                // Debugging (env FREY_REPLAY_IDLE): the command processor idle after each
                // sample count, as live runs are while the title polls for the count (idle
                // calls are not recorded)
                if std::env::var_os("FREY_REPLAY_IDLE").is_some() {
                    renderer.idle(&mut replay.bus);
                }
                rendering += began.elapsed();
            }
            Call::FrameEnd { front_buffer } => {
                let began = Instant::now();
                renderer.frame_end(&mut replay.bus, front_buffer);
                rendering += began.elapsed();
                frames += 1;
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
            }
        }
    }
    // A final fence may still own timestamps for the last frame.
    let began = Instant::now();
    renderer.finish();
    rendering += began.elapsed();
    println!(
        "replayed {frames} frames, {draws} draws in {:.2} s ({:.2} s in renderer calls including waits, {:.2} µs a draw)",
        started.elapsed().as_secs_f64(),
        rendering.as_secs_f64(),
        rendering.as_secs_f64() * 1e6 / draws.max(1) as f64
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
