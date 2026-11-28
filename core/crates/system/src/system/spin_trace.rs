// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Debugging (env FREY_SPIN_TRACE=<hex address>): the history of one spin lock — takes,
//! failed takes (runs of them collapsed), releases, and quanta that ended while their thread
//! held it — printed to stderr when a quantum ran long (`dump`), so the lines before a freeze
//! show who held the lock and why the holder did not run.

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

/// Lines kept before a dump
const KEPT: usize = 600;

/// The traced lock's address
pub fn target() -> Option<u32> {
    static TARGET: OnceLock<Option<u32>> = OnceLock::new();
    *TARGET.get_or_init(|| {
        let text = std::env::var("FREY_SPIN_TRACE").ok()?;
        u32::from_str_radix(text.trim_start_matches("0x"), 16).ok()
    })
}

struct Log {
    lines: VecDeque<String>,
    /// The last failed take: (thread, count), collapsed into one line
    failing: Option<(u32, u64)>,
}

static LOG: Mutex<Log> = Mutex::new(Log {
    lines: VecDeque::new(),
    failing: None,
});

fn log() -> std::sync::MutexGuard<'static, Log> {
    LOG.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn push(log: &mut Log, line: String) {
    if let Some((thread, count)) = log.failing.take() {
        let at = frey_gpu::freeze_journal::seconds();
        push_line(
            log,
            format!("{at:.4} {thread:08X} failed to take it {count} times"),
        );
    }
    push_line(log, line);
}

fn push_line(log: &mut Log, line: String) {
    if log.lines.len() == KEPT {
        log.lines.pop_front();
    }
    log.lines.push_back(line);
}

/// `thread` (KTHREAD) did `what` on `lock` (a line when it is the traced one)
pub fn note(lock: u32, thread: u32, what: impl FnOnce() -> String) {
    if target() != Some(lock) {
        return;
    }
    let at = frey_gpu::freeze_journal::seconds();
    let line = format!("{at:.4} {thread:08X} {}", what());
    push(&mut log(), line);
}

/// `thread` failed to take `lock` (runs collapse into one line)
pub fn failed(lock: u32, thread: u32) {
    if target() != Some(lock) {
        return;
    }
    let mut log = log();
    match &mut log.failing {
        Some((failing, count)) if *failing == thread => *count += 1,
        _ => {
            let at = frey_gpu::freeze_journal::seconds();
            push(
                &mut log,
                format!("{at:.4} {thread:08X} began failing to take it"),
            );
            log.failing = Some((thread, 1));
        }
    }
}

/// Prints the history (`why` heads it) and starts a new one
pub fn dump(why: &str) {
    if target().is_none() {
        return;
    }
    let mut log = log();
    let lines: Vec<String> = log.lines.drain(..).collect();
    log.failing = None;
    eprintln!("spin trace ({why}):");
    for line in lines {
        eprintln!("  {line}");
    }
}
