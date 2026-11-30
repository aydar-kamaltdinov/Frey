// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Measurement: how early the game's memory holds the shaders it draws with.
//!
//! Run once with FREY_SHADER_LOG=<file>: each shader's first IM_LOAD is written there as
//! `frame address size hash kind`. Run again with FREY_SHADER_WATCH=<that file>: every
//! WATCH_INTERVAL frames each listed (address, size) is hashed, and the first frame its bytes
//! match is printed (`shader present`) next to the frame it was first used. The gap is the time
//! the shaders could be compiled before their first draw.

use std::sync::Mutex;

use crate::bus::GpuBus;

/// Frames between memory checks of the watched shaders
const WATCH_INTERVAL: u64 = 10;

struct Watched {
    address: u32,

    hash: u64,
    used_at: u64,
    present_at: Option<u64>,
    words: Vec<u32>,
}

#[derive(Default)]
struct State {
    log: Option<std::fs::File>,
    logged: crate::fast_hash::FastSet<u64>,
    watched: Vec<Watched>,
    loaded: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with_state(work: impl FnOnce(&mut State)) {
    let mut guard = STATE.lock().unwrap_or_else(|p| p.into_inner());
    let state = guard.get_or_insert_with(|| {
        let mut state = State::default();
        if let Some(path) = std::env::var_os("FREY_SHADER_LOG") {
            state.log = std::fs::File::create(path).ok();
        }
        if let Some(path) = std::env::var_os("FREY_SHADER_WATCH") {
            let text = std::fs::read_to_string(path).unwrap_or_default();
            for line in text.lines() {
                let f: Vec<&str> = line.split_whitespace().collect();
                if f.len() < 4 {
                    continue;
                }
                let (Ok(used_at), Ok(address), Ok(_size), Ok(hash)) = (
                    f[0].parse(),
                    u32::from_str_radix(f[1], 16),
                    f[2].parse::<u32>(),
                    u64::from_str_radix(f[3], 16),
                ) else {
                    continue;
                };
                let words: Vec<u32> = f
                    .get(5)
                    .map(|t| {
                        t.split(',')
                            .filter_map(|w| u32::from_str_radix(w, 16).ok())
                            .collect()
                    })
                    .unwrap_or_default();
                state.watched.push(Watched {
                    address,
                    hash,
                    used_at,
                    present_at: None,
                    words,
                });
            }
        }
        state.loaded = true;
        state
    });
    work(state);
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("FREY_SHADER_LOG").is_some()
            || std::env::var_os("FREY_SHADER_WATCH").is_some()
    })
}

/// A shader loaded by IM_LOAD from guest memory
pub(crate) fn note_load(
    frame: u64,
    address: u32,
    size: u32,
    hash: u64,
    pixel: bool,
    words: &[u32],
) {
    if !enabled() {
        return;
    }
    with_state(|state| {
        if state.logged.insert(hash) {
            if let Some(log) = state.log.as_mut() {
                use std::io::Write;
                let text: Vec<String> = words.iter().map(|w| format!("{w:08x}")).collect();
                let _ = writeln!(
                    log,
                    "{frame} {address:08x} {size} {hash:016x} {} {}",
                    if pixel { "ps" } else { "vs" },
                    text.join(",")
                );
            }
        }
    });
}

/// Bytes of guest physical memory searched
const PHYSICAL_BYTES: u32 = 512 << 20;
/// Shader places are 32-byte aligned (GoW: all 322)
const SHADER_ALIGN: usize = 32;
/// Words of a shader's start used to find it
const KEY_WORDS: usize = 4;

/// A frame ended: every WATCH_INTERVAL frames all of guest memory is searched (32-byte steps)
/// for the watched shaders' words, wherever the game put them this time
pub(crate) fn frame(bus: &mut dyn GpuBus, frame: u64) {
    if !enabled() || frame % WATCH_INTERVAL != 0 {
        return;
    }
    with_state(|state| {
        let mut starts: crate::fast_hash::FastMap<[u32; KEY_WORDS], Vec<usize>> =
            Default::default();
        for (i, w) in state.watched.iter().enumerate() {
            if w.present_at.is_none() && w.words.len() >= KEY_WORDS {
                starts
                    .entry(w.words[..KEY_WORDS].try_into().expect("key"))
                    .or_default()
                    .push(i);
            }
        }
        if starts.is_empty() {
            return;
        }
        const CHUNK: u32 = 1 << 20;
        let word =
            |b: &[u8], at: usize| u32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        let mut found = Vec::new();
        for base in (0..PHYSICAL_BYTES).step_by(CHUNK as usize) {
            let Some(bytes) = bus.physical_bytes(base, CHUNK as usize) else {
                continue;
            };
            for at in (0..bytes.len() - 4 * KEY_WORDS).step_by(SHADER_ALIGN) {
                let key = [
                    word(bytes, at),
                    word(bytes, at + 4),
                    word(bytes, at + 8),
                    word(bytes, at + 12),
                ];
                let Some(list) = starts.get(&key) else {
                    continue;
                };
                for &i in list {
                    let w = &state.watched[i];
                    let end = at + 4 * w.words.len();
                    if end <= bytes.len()
                        && (0..w.words.len()).all(|k| word(bytes, at + 4 * k) == w.words[k])
                    {
                        found.push((i, base + at as u32));
                    }
                }
            }
        }
        for (i, address) in found {
            let w = &mut state.watched[i];
            if w.present_at.is_some() {
                continue;
            }
            w.present_at = Some(frame);
            eprintln!(
                "shader present {:016x} at frame {frame}, first used at frame {} ({} frames early) at {address:08x} (used from {:08x})",
                w.hash, w.used_at, w.used_at as i64 - frame as i64, w.address
            );
        }
    });
}
