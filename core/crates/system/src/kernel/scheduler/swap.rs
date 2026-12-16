// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Account for the issuing guest thread between VdSwap calls. Worker time includes
//! HLE and host scheduling delays inside a quantum. Completed waits may overlap
//! the end of a quantum, so they are reported separately.

use frey_cpu::jit::trace::now_nanos;
use frey_cpu::state::ThreadState;
use frey_gpu::freeze_journal;

#[derive(Default)]
pub(crate) struct Swaps(Option<Sample>);

#[derive(Default)]
struct Sample {
    at: f64,
    counter: u64,
    thread: u32,
    retired: u64,
    worker_ns: Option<u64>,
    waits: u64,
    since: Option<u64>,
    wait_ns: u64,
    longest: u64,
    caller: u32,
}

impl Swaps {
    // The guest clock is sampled during housekeeping. Use the same monotonic
    // time as worker quanta even if the entire wait happens between samples.
    pub(crate) fn begin_wait(&mut self, thread: u32) {
        if let Some(s) = self.0.as_mut().filter(|s| s.thread == thread) {
            s.since = Some(now_nanos());
        }
    }

    pub(super) fn end_wait(&mut self, thread: u32, caller: u32) {
        if let Some(s) = self.0.as_mut().filter(|s| s.thread == thread) {
            if let Some(start) = s.since.take() {
                let ns = now_nanos().saturating_sub(start);
                s.waits += 1;
                s.wait_ns += ns;
                if s.waits == 1 || ns > s.longest {
                    s.longest = ns;
                    s.caller = caller;
                }
            }
        }
    }

    pub(crate) fn request(&mut self, thread: u32, state: &ThreadState, worker_ns: Option<u64>) {
        let at = freeze_journal::seconds();
        let current = Sample {
            at,
            counter: now_nanos(),
            thread,
            retired: state.retired_instructions,
            worker_ns,
            ..Default::default()
        };
        if let Some((start, text)) = self.advance(current, state.lr as u32) {
            freeze_journal::note(start, at, || text);
        }
    }

    fn advance(&mut self, current: Sample, lr: u32) -> Option<(f64, String)> {
        use std::fmt::Write;
        let thread = current.thread;
        let last = self.0.replace(current)?;
        let now = self.0.as_ref()?;
        let elapsed = now.at - last.at;
        if elapsed * 1e3 < freeze_journal::FREEZE_MS {
            return None;
        }
        let mut text =
            format!("title asked for no frame (VdSwap, from {lr:08X}), guest thread {thread}");
        if last.thread != thread {
            let _ = write!(text, ", previous guest thread {}", last.thread);
            return Some((last.at, text));
        }
        let instructions = now.retired.saturating_sub(last.retired);
        let _ = write!(text, ", {instructions} instructions");
        // On suspend the ARM counter can advance while the journal's Instant
        // stands still. Do not attribute that difference to the guest.
        const CLOCK_TOLERANCE_NS: u64 = 1_000_000;
        let delta = now.counter.saturating_sub(last.counter);
        if delta.abs_diff((elapsed * 1e9) as u64) > CLOCK_TOLERANCE_NS {
            text.push_str(", worker and wait timing omitted (clocks diverged)");
            return Some((last.at, text));
        }
        if let Some((end, start)) = now.worker_ns.zip(last.worker_ns) {
            let ms = end.saturating_sub(start) as f64 / 1e6;
            let _ = write!(text, ", {ms:.1} ms in worker quanta incl. HLE");
        }
        let waited = last.wait_ns as f64 / 1e6;
        let _ = write!(text, ", {} completed waits {waited:.1} ms", last.waits);
        if last.waits > 0 {
            let ms = last.longest as f64 / 1e6;
            let _ = write!(text, " (longest {ms:.1} ms, caller {:08X})", last.caller);
        }
        Some((last.at, text))
    }
}

#[test]
fn only_account_for_the_issuing_thread_since_the_last_swap() {
    let sample = |at: f64, retired, ns| Sample {
        at,
        retired,
        thread: 7,
        counter: (at * 1e9) as u64,
        worker_ns: Some(ns),
        ..Default::default()
    };
    let mut swaps = Swaps::default();
    assert!(swaps.advance(sample(1.0, 10, 0), 0).is_none());
    swaps.begin_wait(7);
    swaps.end_wait(7, 0);
    assert!(swaps.advance(sample(1.01, 20, 3_000_000), 0).is_none());
    swaps.begin_wait(7);
    swaps.end_wait(8, 1);
    swaps.end_wait(7, 2);
    swaps.end_wait(7, 3);
    let (_, text) = swaps.advance(sample(1.1, 70, 45_000_000), 0).unwrap();
    assert!(text.contains("50 instructions, 42.0 ms"));
    assert!(text.contains("1 completed waits") && text.ends_with("caller 00000002)"));
    let mut resumed = sample(1.2, 80, 1_070_000_000);
    resumed.counter += 1_000_000_000;
    let (_, text) = swaps.advance(resumed, 0).unwrap();
    assert!(text.contains("clocks diverged") && !text.contains("in worker quanta"));
    let mut other = sample(1.3, 5, 0);
    other.thread = 8;
    let (_, text) = swaps.advance(other, 0).unwrap();
    assert!(text.ends_with("guest thread 8, previous guest thread 7"));
}
