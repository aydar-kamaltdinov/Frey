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

/// Owns the journal's background diagnostics for one title, including loading.
/// Dropping the session stops and joins the worker, leaving the report readable.
#[must_use = "keep the journal session alive for the duration of the title"]
pub struct JournalSession {
    _probe: Option<HostProbe>,
}

/// Begin a fresh journal before loading the title.
pub fn begin_session() -> JournalSession {
    let mut journal = journal();
    journal.epoch = Some(Instant::now());
    journal.freezes.clear();
    journal.events.clear();
    journal.count = 0;
    drop(journal);
    set_second(String::new());
    JournalSession {
        _probe: start_host_probe(),
    }
}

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

fn epoch() -> Instant {
    *journal().epoch.get_or_insert_with(Instant::now)
}

/// Seconds on the journal's clock (from `begin_session` or its first use).
pub fn seconds() -> f64 {
    epoch().elapsed().as_secs_f64()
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

/// Optional host scheduling diagnostics. Stop before the next title resets the clock.
struct HostProbe {
    stop: std::sync::mpsc::Sender<()>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for HostProbe {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn probe_enabled(setting: Option<&str>, android: bool) -> bool {
    match setting {
        Some("0") => false,
        Some("1") => true,
        _ => !android,
    }
}

/// FREY_HOST_PROBE=1 enables the 5 ms timer on Android. Other journal sources
/// (including frame gaps and GPU waits) run independently of this thread.
fn start_host_probe() -> Option<HostProbe> {
    if !probe_enabled(
        std::env::var("FREY_HOST_PROBE").ok().as_deref(),
        cfg!(target_os = "android"),
    ) {
        return None;
    }
    spawn_probe()
}

fn spawn_probe() -> Option<HostProbe> {
    use std::sync::mpsc::{channel, RecvTimeoutError};
    let (stop, receiver) = channel();
    let epoch = epoch();
    let thread = std::thread::Builder::new()
        .name("frey-probe".into())
        .spawn(move || loop {
            let start = epoch.elapsed().as_secs_f64();
            if receiver.recv_timeout(PROBE_PERIOD) != Err(RecvTimeoutError::Timeout) {
                break;
            }
            let end = epoch.elapsed().as_secs_f64();
            let late = (end - start) * 1e3 - PROBE_PERIOD.as_secs_f64() * 1e3;
            if late >= PROBE_LATE_MS {
                note(start, end, || {
                    format!(
                        "host: a {:.0} ms wait took {:.0} ms",
                        PROBE_PERIOD.as_secs_f64() * 1e3,
                        (end - start) * 1e3
                    )
                });
            }
        })
        .ok()?;
    Some(HostProbe {
        stop,
        thread: Some(thread),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn android_probe_is_opt_in_and_desktop_can_opt_out() {
        assert!(!probe_enabled(None, true));
        assert!(probe_enabled(Some("1"), true));
        assert!(probe_enabled(None, false));
        assert!(!probe_enabled(Some("0"), false));
    }

    #[test]
    fn dropping_a_session_stops_its_probe() {
        for _ in 0..2 {
            let session = JournalSession {
                _probe: spawn_probe(),
            };
            let sender = session._probe.as_ref().unwrap().stop.clone();
            drop(session);
            assert!(sender.send(()).is_err());
        }
    }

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
