// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The freeze journal: every pause of the picture over `FREEZE_MS` (time between two presents
//! on screen), with what happened in it — the GPU thread's frames, waits of the render threads,
//! long guest waits, long holds of the kernel's lock. Each source notes its events with start
//! and end on one clock (`seconds`); `report` lists each freeze with the events overlapping it.
//!
//! Events are rare (each over a threshold of its own), so one mutex is enough.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Instant;

/// The frame time of a 30 fps title (milliseconds), the slowest pace titles keep
const TITLE_FRAME_MS: f64 = 1000.0 / 30.0;
/// A pause of the picture this long is a hitch: a 30 fps frame shown late, held a display
/// refresh longer (milliseconds; at 50 ms only pauses of four refreshes and more were kept,
/// and the 50 ms hitches of a walk through a town were not in the report at all)
pub const FREEZE_MS: f64 = TITLE_FRAME_MS * 1.2;
/// Freezes and events kept (the last ones)
const FREEZES_KEPT: usize = 512;
const EVENTS_KEPT: usize = 4096;
/// Events listed under one freeze
const EVENTS_LISTED: usize = 24;

struct Event {
    start: f64,
    end: f64,
    what: String,
}

struct Journal {
    epoch: Option<Instant>,
    freezes: VecDeque<(f64, f64)>,
    events: VecDeque<Event>,
    count: u64,
}

static JOURNAL: Mutex<Journal> = Mutex::new(Journal {
    epoch: None,
    freezes: VecDeque::new(),
    events: VecDeque::new(),
    count: 0,
});

/// Clears recorded freezes and events and restarts the journal's clock for a new session.
pub fn reset() {
    let mut journal = journal();
    journal.epoch = Some(Instant::now());
    journal.freezes.clear();
    journal.events.clear();
    journal.count = 0;
}

/// Seconds on the journal's clock (from `reset` or its first use)
/// The renderer's summary of the last second (where its thread's time went a frame, its own
/// GPU work), read into the session report's history line
static SECOND: Mutex<String> = Mutex::new(String::new());

/// Sets the renderer's summary of the last second
pub fn set_second(line: String) {
    *SECOND.lock().unwrap_or_else(|p| p.into_inner()) = line;
}

/// The renderer's summary of the last second (empty before the first)
pub fn second() -> String {
    SECOND.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

pub fn seconds() -> f64 {
    let mut journal = journal();
    let epoch = *journal.epoch.get_or_insert_with(Instant::now);
    epoch.elapsed().as_secs_f64()
}

fn journal() -> std::sync::MutexGuard<'static, Journal> {
    JOURNAL.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// The picture paused from `start` to `end` (seconds); kept when over `FREEZE_MS`
pub fn freeze(start: f64, end: f64) {
    if (end - start) * 1e3 < FREEZE_MS {
        return;
    }
    let mut journal = journal();
    journal.count += 1;
    if journal.freezes.len() == FREEZES_KEPT {
        journal.freezes.pop_front();
    }
    journal.freezes.push_back((start, end));
}

/// Something that took from `start` to `end` (seconds), described by `what`
pub fn note(start: f64, end: f64, what: impl FnOnce() -> String) {
    let event = Event {
        start,
        end,
        what: what(),
    };
    let mut journal = journal();
    if journal.events.len() == EVENTS_KEPT {
        journal.events.pop_front();
    }
    journal.events.push_back(event);
}

/// Each freeze kept with the events overlapping it, longest overlap first
pub fn report() -> String {
    let journal = journal();
    let mut text = format!(
        "freeze journal: {} pauses of the picture over {FREEZE_MS:.0} ms (last {} listed; times in s from start, events: start..end, ms)",
        journal.count,
        journal.freezes.len()
    );
    for &(start, end) in &journal.freezes {
        text += &format!(
            "\n  freeze {:.0} ms, {start:.2}..{end:.2} s",
            (end - start) * 1e3
        );
        let mut overlapping: Vec<&Event> = journal
            .events
            .iter()
            .filter(|event| event.start < end && event.end > start)
            .collect();
        let overlap = |event: &Event| event.end.min(end) - event.start.max(start);
        overlapping.sort_by(|a, b| overlap(b).total_cmp(&overlap(a)));
        for event in overlapping.iter().take(EVENTS_LISTED) {
            text += &format!(
                "\n    {:.2}..{:.2} ({:.0} ms) {}",
                event.start,
                event.end,
                (event.end - event.start) * 1e3,
                event.what
            );
        }
        if overlapping.is_empty() {
            text += "\n    nothing journaled overlaps it";
        }
    }
    text
}

/// The host probe's period, and the oversleep it journals
const PROBE_PERIOD: std::time::Duration = std::time::Duration::from_millis(5);
const PROBE_LATE_MS: f64 = 30.0;

/// Starts the host probe (once): a thread sleeping `PROBE_PERIOD` at a time that journals
/// each oversleep over `PROBE_LATE_MS` — the whole process stood still (the host's scheduler,
/// memory reclaim), not one of our threads
pub fn start_host_probe() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("frey-probe".into())
            .spawn(|| loop {
                let start = seconds();
                std::thread::sleep(PROBE_PERIOD);
                let end = seconds();
                let late = (end - start) * 1e3 - PROBE_PERIOD.as_secs_f64() * 1e3;
                if late >= PROBE_LATE_MS {
                    note(start, end, || {
                        format!(
                            "host: a {:.0} ms sleep took {:.0} ms (the process stood still)",
                            PROBE_PERIOD.as_secs_f64() * 1e3,
                            (end - start) * 1e3
                        )
                    });
                }
            });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_freeze_lists_the_events_overlapping_it() {
        freeze(10.0, 10.2);
        freeze(20.0, 20.01);
        note(10.1, 10.15, || "inside".into());
        note(9.0, 10.05, || "begun before".into());
        note(11.0, 12.0, || "after".into());
        let text = report();
        assert!(text.contains("freeze 200 ms"));
        assert!(!text.contains("freeze 10 ms"), "under the threshold");
        assert!(
            text.contains("inside") && text.contains("begun before") && !text.contains("after")
        );
    }
}
