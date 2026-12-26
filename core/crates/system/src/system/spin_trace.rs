// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Debugging (env FREY_SPIN_TRACE=<hex address>): the history of one spin lock: takes, failed
//! takes (counted, not kept one by one), releases, and quanta that ended while their thread held
//! it. Takes and releases show the lock and the words after it, where titles keep a nesting count
//! and an owner. The history goes to stderr when a quantum ran long (`dump`) or once nobody could
//! take the lock for `STUCK_SECONDS`.

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Mutex, OnceLock};

use frey_cpu::memory::Memory;

use crate::memory::GuestMemory;

/// Events kept before a dump
const KEPT: usize = 600;
/// The lock and the words after it that an event shows
const WORDS: usize = 4;
const WORD_BYTES: u32 = 4;
/// Notes kept between two events of the lock: a holder that spins ends quantum after quantum
const NOTES_PER_EVENT: u32 = 4;
/// Failed takes alone for this long: the lock will not come free by itself
const STUCK_SECONDS: f64 = 1.0;

/// The traced lock's address
pub fn target() -> Option<u32> {
    static TARGET: OnceLock<Option<u32>> = OnceLock::new();
    *TARGET.get_or_init(|| {
        let text = std::env::var("FREY_SPIN_TRACE").ok()?;
        u32::from_str_radix(text.trim_start_matches("0x"), 16).ok()
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// The words are those right after the take
    Took,
    /// The thread took a lock it held already
    TookAgain,
    /// The words are those right before the release
    Releases,
}

enum What {
    Lock {
        action: Action,
        lr: u32,
        words: [u32; WORDS],
        /// Takes by any thread that failed since the event before
        failed_before: u64,
    },
    Note(String),
}

struct Event {
    at: f64,
    thread: u32,
    what: What,
}

impl fmt::Display for Event {
    fn fmt(&self, out: &mut fmt::Formatter) -> fmt::Result {
        write!(out, "{:.6} {:08X} ", self.at, self.thread)?;
        match &self.what {
            What::Lock {
                action,
                lr,
                words,
                failed_before,
            } => write!(
                out,
                "{action:?} (lr {lr:08X}), words {words:08X?}, {failed_before} failed takes before"
            ),
            What::Note(text) => out.write_str(text),
        }
    }
}

struct Log {
    events: VecDeque<Event>,
    failed: u64,
    /// Notes since the last event
    notes: u32,
    /// The first failed take since the last event
    failing_since: Option<f64>,
    /// The history of this standstill is printed
    reported: bool,
}

static LOG: Mutex<Log> = Mutex::new(Log::new());

impl Log {
    const fn new() -> Self {
        Self {
            events: VecDeque::new(),
            failed: 0,
            notes: 0,
            failing_since: None,
            reported: false,
        }
    }

    fn push(&mut self, event: Event) {
        if self.events.len() == KEPT {
            self.events.pop_front();
        }
        self.events.push_back(event);
    }

    fn lock_event(&mut self, at: f64, thread: u32, action: Action, lr: u32, words: [u32; WORDS]) {
        let failed_before = std::mem::take(&mut self.failed);
        self.notes = 0;
        self.failing_since = None;
        self.reported = false;
        self.push(Event {
            at,
            thread,
            what: What::Lock {
                action,
                lr,
                words,
                failed_before,
            },
        });
    }

    /// Whether the note was kept
    fn note(&mut self, at: f64, thread: u32, text: String) -> bool {
        self.notes += 1;
        let kept = self.notes <= NOTES_PER_EVENT;
        if kept {
            let what = What::Note(text);
            self.push(Event { at, thread, what });
        }
        kept
    }

    /// Whether the lock has just turned out to be stuck
    fn failed(&mut self, at: f64) -> bool {
        self.failed += 1;
        let since = *self.failing_since.get_or_insert(at);
        let stuck = at - since > STUCK_SECONDS && !self.reported;
        self.reported |= stuck;
        stuck
    }

    fn print(&mut self, why: &str) {
        let left_out = self.notes.saturating_sub(NOTES_PER_EVENT);
        eprintln!(
            "spin trace ({why}, {} failed takes last, {left_out} notes left out):",
            self.failed
        );
        for event in self.events.drain(..) {
            eprintln!("  {event}");
        }
    }
}

fn log() -> std::sync::MutexGuard<'static, Log> {
    LOG.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// `thread` (KTHREAD) takes or releases `lock`, called from `lr`
pub fn event(memory: &mut GuestMemory, lock: u32, thread: u32, action: Action, lr: u32) {
    if target() != Some(lock) {
        return;
    }
    let words = std::array::from_fn(|index| {
        memory
            .read_u32(lock + index as u32 * WORD_BYTES)
            .unwrap_or_default()
    });
    let at = frey_gpu::freeze_journal::seconds();
    log().lock_event(at, thread, action, lr, words);
}

/// `thread` (KTHREAD) and `lock`: anything else worth a line, printed at once too
pub fn note(lock: u32, thread: u32, what: impl FnOnce() -> String) {
    if target() != Some(lock) {
        return;
    }
    let at = frey_gpu::freeze_journal::seconds();
    let text = what();
    if log().note(at, thread, text.clone()) {
        eprintln!("spin trace: {at:.4} {thread:08X} {text}");
    }
}

/// A thread failed to take `lock`
pub fn failed(lock: u32) {
    if target() != Some(lock) {
        return;
    }
    let at = frey_gpu::freeze_journal::seconds();
    let mut log = log();
    if log.failed(at) {
        log.print("the lock is stuck");
    }
}

/// Prints the history (`why` heads it) and starts a new one
pub fn dump(why: &str) {
    if target().is_some() {
        log().print(why);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_takes_never_push_out_the_history_and_report_once() {
        let mut log = Log::new();
        log.lock_event(1.0, 7, Action::Took, 0x100, [7, 0, 0, 0]);
        let mut reports = 0;
        for step in 0..10 * KEPT {
            let at = 1.0 + step as f64 * 0.01;
            log.note(at, 7, String::new());
            reports += u32::from(log.failed(at));
        }
        assert_eq!(reports, 1);
        assert_eq!(log.events.len(), 1 + NOTES_PER_EVENT as usize);
        log.lock_event(90.0, 7, Action::Releases, 0x104, [7, 1, 9, 0]);
        let last = log.events.back().unwrap().to_string();
        assert!(last.contains("Releases (lr 00000104)"), "{last}");
        assert!(last.contains("6000 failed takes before"), "{last}");
        assert!(!log.failed(91.0));
        assert!(log.failed(92.5));
    }
}
