// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Measuring (env FREY_REPLAY_SHADER_EARLY=1): could the shaders be compiled before their
//! first draw? The game's memory as the recording begins is kept; at the end every shader the
//! recording draws with is looked for in it. A shader first drawn at a late frame whose
//! microcode was already there was in memory that many frames before it was needed.

use std::collections::HashMap;

use frey_gpu::replay::ReplayBus;

/// Words of a shader's start used to find it
const KEY_WORDS: usize = 4;
/// Words printed before each shader found
const BEFORE_WORDS: usize = 48;

struct Seen {
    first_frame: u32,
    pixel: bool,
    words: Vec<u32>,
}

#[derive(Default)]
pub struct EarlyShaders {
    /// Physical memory at the first draw
    start: Option<Vec<u8>>,
    shaders: HashMap<u64, Seen>,
}

impl EarlyShaders {
    /// A draw used `words` (hash `hash`) in `frame`
    pub fn drawn(&mut self, bus: &ReplayBus, frame: u32, hash: u64, words: &[u32], pixel: bool) {
        if self.start.is_none() {
            self.start = Some(bus.memory_copy());
        }
        self.shaders.entry(hash).or_insert_with(|| Seen {
            first_frame: frame,
            pixel,
            words: words.to_vec(),
        });
    }

    /// Prints which shaders were in memory at the start, by the frame they were first drawn in
    pub fn report(self) {
        let Some(memory) = self.start else {
            return;
        };
        // FREY_REPLAY_SHADER_EARLY_DUMP=<file>: that memory, for offline study
        if let Some(path) = std::env::var_os("FREY_REPLAY_SHADER_EARLY_DUMP") {
            let _ = std::fs::write(path, &memory);
        }
        let mut by_key: HashMap<[u32; KEY_WORDS], Vec<u64>> = HashMap::new();
        for (hash, seen) in &self.shaders {
            if seen.words.len() >= KEY_WORDS {
                by_key
                    .entry(seen.words[..KEY_WORDS].try_into().expect("key"))
                    .or_default()
                    .push(*hash);
            }
        }
        let word = |at: usize| {
            u32::from_be_bytes([memory[at], memory[at + 1], memory[at + 2], memory[at + 3]])
        };
        let mut found: HashMap<u64, u32> = HashMap::new();
        for at in (0..memory.len() - 4 * KEY_WORDS).step_by(4) {
            let key = [word(at), word(at + 4), word(at + 8), word(at + 12)];
            let Some(list) = by_key.get(&key) else {
                continue;
            };
            for hash in list {
                let words = &self.shaders[hash].words;
                let end = at + 4 * words.len();
                if end <= memory.len() && (0..words.len()).all(|k| word(at + 4 * k) == words[k]) {
                    found.entry(*hash).or_insert(at as u32);
                }
            }
        }
        let mut rows: Vec<(&u64, &Seen)> = self.shaders.iter().collect();
        rows.sort_by_key(|(hash, seen)| (seen.first_frame, **hash));
        for (hash, seen) in &rows {
            eprintln!(
                "shader early {hash:016x} {} first drawn in frame {} {} words: {}",
                if seen.pixel { "ps" } else { "vs" },
                seen.first_frame,
                seen.words.len(),
                match found.get(hash) {
                    Some(address) => format!("in memory at the start at {address:08x}"),
                    None => "not in memory at the start".to_string(),
                }
            );
            // The words before the shader: a container header would show here
            if let Some(&address) = found.get(hash) {
                let at = address as usize;
                let from = at.saturating_sub(4 * BEFORE_WORDS);
                let before: Vec<String> = (from..at)
                    .step_by(4)
                    .map(|a| format!("{:08x}", word(a)))
                    .collect();
                eprintln!(
                    "shader before {hash:016x} {address:08x}: {}",
                    before.join(" ")
                );
            }
        }
        report_found_by_shape(&memory, &self.shaders, &found);
        let late: Vec<_> = rows.iter().filter(|(_, s)| s.first_frame > 1).collect();
        let late_found = late.iter().filter(|(h, _)| found.contains_key(*h)).count();
        eprintln!(
            "shader early: {} shaders, {} in memory at the start; first drawn after frame 1: {}, of them in memory at the start: {}",
            rows.len(),
            found.len(),
            late.len(),
            late_found
        );
    }
}

/// Largest control region looked at, in 96-bit slots
const MAX_CONTROL_SLOTS: usize = 256;

/// A program found in memory by its shape alone: where, its words, whether it allocates a
/// position (vertex shader)
struct Shaped {
    address: usize,
    words: Vec<u32>,
    vertex: bool,
}

/// Whether the words at `at` start a Xenos shader program, judged by the hardware format
/// only (no game knowledge): control clauses up to an end clause fill the slots before the
/// first instruction, the EXEC clauses name the instruction slots after them one run after
/// another, and an ALLOC is among them. Returns the program's words.
fn shaped_program(
    word: &dyn Fn(usize) -> u32,
    at: usize,
    limit: usize,
) -> Option<(Vec<u32>, bool)> {
    use frey_gpu::shader::ucode::{cf_pair, AllocBuffer, CfOpcode, Slot};
    let slot = |index: usize| {
        let base = at + 12 * index;
        (base + 12 <= limit).then(|| Slot::from_words([word(base), word(base + 4), word(base + 8)]))
    };
    let (mut next, mut ended, mut alloc, mut vertex) = (0u32, false, false, false);
    let mut control_slots = None;
    for index in 0..MAX_CONTROL_SLOTS {
        if control_slots.is_some_and(|slots| index >= slots) {
            break;
        }
        for clause in cf_pair(slot(index)?) {
            let opcode = clause.opcode();
            if ended {
                // Padding after the end clause up to the first instruction
                if opcode != CfOpcode::Nop || clause.0 != 0 {
                    return None;
                }
                continue;
            }
            match opcode {
                CfOpcode::Alloc => {
                    alloc = true;
                    vertex |= clause.alloc_buffer() == AllocBuffer::Position;
                }
                op if op.is_exec() => {
                    if clause.absolute_address() {
                        return None;
                    }
                    let (address, count) = (clause.exec_address(), clause.exec_count());
                    if count > 0 {
                        if next == 0 {
                            control_slots = Some(address as usize);
                            next = address;
                        }
                        if address != next {
                            return None;
                        }
                        next += count;
                    }
                    ended = op.is_end();
                }
                _ => {}
            }
        }
        if ended && control_slots.is_some_and(|slots| index + 1 >= slots) {
            break;
        }
    }
    let slots = control_slots?;
    if !ended || !alloc || slots == 0 || next as usize <= slots {
        return None;
    }
    let words = 3 * next as usize;
    (at + 4 * words <= limit).then(|| ((0..words).map(|k| word(at + 4 * k)).collect(), vertex))
}

/// Looks for programs by their shape in `memory` and prints how many are shaders the
/// recording drew, how many of the drawn shaders it finds, and how many shapes are unknown
fn report_found_by_shape(memory: &[u8], drawn: &HashMap<u64, Seen>, found: &HashMap<u64, u32>) {
    let word = |at: usize| {
        u32::from_be_bytes([memory[at], memory[at + 1], memory[at + 2], memory[at + 3]])
    };
    let started = std::time::Instant::now();
    let mut shaped = Vec::new();
    let mut at = 0;
    while at + 12 <= memory.len() {
        if let Some((words, vertex)) = shaped_program(&word, at, memory.len()) {
            let size = 4 * words.len();
            shaped.push(Shaped {
                address: at,
                words,
                vertex,
            });
            at += size;
        } else {
            at += 4;
        }
    }
    let scan = started.elapsed();
    // A drawn shader is the program found at its address when its words start with the
    // program's (the load's size may round past the last instruction)
    let by_address: HashMap<usize, u64> = found
        .iter()
        .map(|(hash, address)| (*address as usize, *hash))
        .collect();
    let is_drawn = |program: &Shaped| {
        by_address.get(&program.address).filter(|hash| {
            let words = &drawn[*hash].words;
            words.len() >= program.words.len() && words[..program.words.len()] == program.words[..]
        })
    };
    let mut matched = std::collections::HashSet::new();
    let mut unknown = 0usize;
    for program in &shaped {
        match is_drawn(program) {
            Some(hash) => {
                matched.insert(*hash);
            }
            None => unknown += 1,
        }
    }
    let vertex = shaped.iter().filter(|p| p.vertex).count();
    eprintln!(
        "shader shape scan: {} MiB in {:.0} ms; {} programs by shape ({} vertex), {} of them drawn \
         shaders; drawn shaders in memory at the start {}, found by shape {}; shapes not drawn {}",
        memory.len() >> 20,
        scan.as_secs_f64() * 1e3,
        shaped.len(),
        vertex,
        shaped.len() - unknown,
        found.len(),
        matched.len(),
        unknown
    );
    for (hash, address) in found {
        if !matched.contains(hash) {
            eprintln!(
                "shader shape missed {hash:016x} at {address:08x}, {} words",
                drawn[hash].words.len()
            );
        }
    }
    for program in shaped.iter().filter(|p| is_drawn(p).is_none()).take(20) {
        eprintln!(
            "shader shape unknown at {:08x}: {} words, {}",
            program.address,
            program.words.len(),
            if program.vertex { "vertex" } else { "pixel" }
        );
    }
}
