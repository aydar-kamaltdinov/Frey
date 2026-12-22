// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Account for the issuing guest thread between VdSwap calls. Worker time includes
//! HLE and host scheduling delays inside a quantum. Completed waits may overlap
//! the end of a quantum, so they are reported separately.

use super::{wait_trace::WaitStats, GuestThread};
use frey_cpu::jit::trace::now_nanos;
use frey_cpu::state::ThreadState;
use frey_gpu::freeze_journal;

#[derive(Default)]
pub(crate) struct Swaps(Option<Sample>);

struct Sample {
    at: f64,
    counter: u64,
    thread: u32,
    retired: u64,
    worker_ns: Option<u64>,
}

impl Swaps {
    pub(crate) fn request(
        &mut self,
        thread: &mut GuestThread,
        state: &ThreadState,
        worker_ns: Option<u64>,
    ) {
        let at = freeze_journal::seconds();
        let current = Sample {
            at,
            counter: now_nanos(),
            thread: thread.block.id,
            retired: state.retired_instructions,
            worker_ns,
        };
        let waits = thread.wait_stats.get_or_insert_with(Default::default);
        if let Some((start, text)) = self.advance(current, state.lr as u32, waits) {
            freeze_journal::note(start, at, || text);
        }
        **waits = WaitStats::default();
    }

    fn advance(&mut self, current: Sample, lr: u32, waits: &WaitStats) -> Option<(f64, String)> {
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
        let _ = write!(text, ", {waits}");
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
    };
    let mut swaps = Swaps::default();
    let waits = WaitStats::default();
    assert!(swaps.advance(sample(1.0, 10, 0), 0, &waits).is_none());
    assert!(swaps
        .advance(sample(1.01, 20, 3_000_000), 0, &waits)
        .is_none());
    let (_, text) = swaps
        .advance(sample(1.1, 70, 45_000_000), 0, &waits)
        .unwrap();
    assert!(text.contains("50 instructions, 42.0 ms"));
    assert!(text.contains("0 completed waits"));
    let mut resumed = sample(1.2, 80, 1_070_000_000);
    resumed.counter += 1_000_000_000;
    let (_, text) = swaps.advance(resumed, 0, &waits).unwrap();
    assert!(text.contains("clocks diverged") && !text.contains("in worker quanta"));
    let mut other = sample(1.3, 5, 0);
    other.thread = 8;
    let (_, text) = swaps.advance(other, 0, &waits).unwrap();
    assert!(text.ends_with("guest thread 8, previous guest thread 7"));
}
