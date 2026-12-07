// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Code-use journal (env `FREY_JIT_USAGE=<file>`): which compiled blocks ran in each period.
//!
//! Why: the code arena filled and was dropped whole (Fable II: every ~8 s on the phone, each
//! time compiling again all the code the game runs). Choosing what to drop, and when, needs
//! to know how long compiled code stays in use: code of a menu or a loading screen dies, the
//! game's main loop lives for the whole run. This journal records it for offline study
//! (eviction policies simulated against it): nothing in the emulator reads it.
//!
//! Each journaled block clears its own byte at every entry (`translate::Helpers::usage_mark`:
//! two to five instructions after the prologue, also when chained to). A thread of its own
//! collects the cleared bytes every `PERIOD`, sets them again and writes the period's block
//! ids. Without the variable no block carries the store and no thread starts.
//!
//! File lines (times in milliseconds of `trace::now_nanos`):
//! - `b <id> <guest pc> <main bytes> <slow bytes> <guest instructions> <ms> <background 0|1>
//!   <interpreted> <waited ms>`: a block placed in the arena; `interpreted`: how many times the
//!   workers ran its pc in the interpreter from its first miss until it was placed (the
//!   first miss included), `waited`: milliseconds from that first miss (0 for background
//!   compiling, which no miss requested)
//! - `r <ms> <reason>`: the arena was dropped whole (every block placed before is gone)
//! - `a <ms> <part>`: subsequent placements belong to this part (initially 0 after reset)
//! - `d <ms> <part> <blocks>`: one part of the arena's ring was dropped with its blocks
//! - `p <ms> <id> <id> ...`: the blocks that ran since the previous period line

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use super::trace::now_nanos;

/// How often the ran blocks are collected
const PERIOD: Duration = Duration::from_millis(500);
/// Most blocks journaled in one run (one byte each); later blocks are not journaled
const MOST_BLOCKS: usize = 1 << 23;
/// A block's byte: set = has not run since the last collection, cleared (0) = ran
const NOT_RUN: u8 = 1;
/// Requested pcs counted (by word: guest code lies in far less than 4 << 22 bytes, so two
/// pcs rarely share an entry)
const REQUESTS: usize = 1 << 22;

fn request(pc: u32) -> usize {
    (pc >> 2) as usize & (REQUESTS - 1)
}

struct Journal {
    marks: Box<[AtomicU8]>,
    /// Ids handed out (the next block's id)
    next: AtomicUsize,
    /// Per requested pc (`request`): runs in the interpreter since the first miss, and when
    /// that miss was (`now_nanos`, 0: none)
    interpreted: Box<[AtomicU32]>,
    missed_at: Box<[AtomicU64]>,
    file: Mutex<BufWriter<File>>,
}

fn journal() -> Option<&'static Journal> {
    static JOURNAL: OnceLock<Option<Journal>> = OnceLock::new();
    JOURNAL
        .get_or_init(|| {
            let path = std::env::var("FREY_JIT_USAGE").ok()?;
            let file = match File::create(&path) {
                Ok(file) => file,
                Err(error) => {
                    eprintln!("warning: jit: code-use journal {path} not created: {error}");
                    return None;
                }
            };
            let journal = Journal {
                marks: (0..MOST_BLOCKS).map(|_| AtomicU8::new(NOT_RUN)).collect(),
                next: AtomicUsize::new(0),
                interpreted: (0..REQUESTS).map(|_| AtomicU32::new(0)).collect(),
                missed_at: (0..REQUESTS).map(|_| AtomicU64::new(0)).collect(),
                file: Mutex::new(BufWriter::new(file)),
            };
            let _ = std::thread::Builder::new()
                .name("frey-jit-usage".into())
                .spawn(collect);
            Some(journal)
        })
        .as_ref()
}

fn write_line(journal: &Journal, line: std::fmt::Arguments) {
    let mut file = journal
        .file
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let _ = file.write_fmt(line);
}

fn millis() -> f64 {
    now_nanos() as f64 / 1e6
}

/// A block about to be translated: its id and the address of its byte, if journaled
pub(super) fn next_block() -> Option<(usize, u64)> {
    let journal = journal()?;
    let id = journal.next.fetch_add(1, Ordering::Relaxed);
    if id >= MOST_BLOCKS {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            eprintln!("warning: jit: code-use journal full at {MOST_BLOCKS} blocks: later blocks not journaled");
        });
        return None;
    }
    Some((id, journal.marks[id].as_ptr() as u64))
}

/// A worker's first miss of `pc`: it requested the block and runs the pc in the interpreter
#[inline]
pub(super) fn first_miss(pc: u32) {
    if let Some(journal) = journal() {
        journal.interpreted[request(pc)].store(1, Ordering::Relaxed);
        journal.missed_at[request(pc)].store(now_nanos().max(1), Ordering::Relaxed);
    }
}

/// A worker runs `pc` in the interpreter again: its block is requested and not placed yet
#[inline]
pub(super) fn missed_again(pc: u32) {
    if let Some(journal) = journal() {
        journal.interpreted[request(pc)].fetch_add(1, Ordering::Relaxed);
    }
}

/// The block with this id was placed in the arena
pub(super) fn placed(
    id: usize,
    pc: u32,
    main: usize,
    slow: usize,
    instructions: usize,
    background: bool,
) {
    if let Some(journal) = journal() {
        let interpreted = journal.interpreted[request(pc)].swap(0, Ordering::Relaxed);
        let missed_at = journal.missed_at[request(pc)].swap(0, Ordering::Relaxed);
        let now = now_nanos();
        let waited = if missed_at == 0 {
            0.0
        } else {
            now.saturating_sub(missed_at) as f64 / 1e6
        };
        write_line(
            journal,
            format_args!(
                "b {id} {pc:08x} {main} {slow} {instructions} {:.1} {} {interpreted} {waited:.1}\n",
                now as f64 / 1e6,
                background as u8
            ),
        );
    }
}

/// Every block placed so far was dropped with its arena
pub(super) fn dropped_all(reason: &str) {
    if let Some(journal) = journal() {
        write_line(journal, format_args!("r {:.1} {reason}\n", millis()));
    }
}

/// The compiler opened a part for subsequent placements.
pub(super) fn opened_part(part: usize) {
    if let Some(journal) = journal() {
        write_line(journal, format_args!("a {:.1} {part}\n", millis()));
    }
}

/// One part of the arena's ring was dropped
pub(super) fn dropped_part(part: usize, blocks: usize) {
    if let Some(journal) = journal() {
        write_line(journal, format_args!("d {:.1} {part} {blocks}\n", millis()));
    }
}

/// The collecting thread: the ids of the blocks that ran, every `PERIOD`
fn collect() {
    let journal = loop {
        // Started from inside `journal()`'s initialisation: wait until it is published
        if let Some(journal) = journal() {
            break journal;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let mut line = String::new();
    loop {
        std::thread::sleep(PERIOD);
        let handed = journal.next.load(Ordering::Relaxed).min(MOST_BLOCKS);
        line.clear();
        line.push_str(&format!("p {:.1}", millis()));
        for (id, mark) in journal.marks[..handed].iter().enumerate() {
            if mark.load(Ordering::Relaxed) != NOT_RUN {
                mark.store(NOT_RUN, Ordering::Relaxed);
                line.push_str(&format!(" {id}"));
            }
        }
        line.push('\n');
        let mut file = journal
            .file
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let _ = file.write_all(line.as_bytes());
        let _ = file.flush();
    }
}
