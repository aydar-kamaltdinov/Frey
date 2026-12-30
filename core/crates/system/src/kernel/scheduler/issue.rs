// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! How much guest code a console core gets through in a millisecond.
//!
//! The peak is two instructions a cycle (Microsoft, Hot Chips 17, slide 6), but an
//! in-order core never sustains it. The rates here are measured on hardware: the 7-Zip
//! LZMA benchmark on the Cell PPE, a two-thread, dual-issue, in-order PowerPC core at the
//! same 3.2 GHz (https://www.7-cpu.com, "IBM Cell PPE", decompressing): 1060 MIPS on one
//! thread, 1500 MIPS on two. The Xenon's own figures are not published.
//!
//! Thread.SetProcessorAffinity (XNA) assigns processors 0/1, 2/3 and 4/5 in pairs.
//! One guest TickCount interval is the accounting window, independent of host speed.

use std::sync::LazyLock;

use crate::kernel::graphics::PROCESSORS;
use crate::kernel::time::Clock;
use crate::kernel::timers::TICKS_PER_MILLISECOND;

const SMT_WIDTH: usize = 2;
/// Instructions a millisecond, one hardware thread alone (1060 MIPS)
pub(crate) const THREAD_SLOTS: u64 = 1_060_000;
/// Instructions a millisecond, both hardware threads of a core (1500 MIPS)
pub(crate) const CORE_SLOTS: u64 = 1_500_000;
/// 3.2 GHz, two instructions a cycle: the hardware's peak
const PEAK_SLOTS: u64 = 6_400_000;

/// (thread, core) instructions a millisecond. `FREY_NO_GUEST_PACING=1` leaves only the
/// peak, for a comparison.
static SLOTS: LazyLock<(u64, u64)> = LazyLock::new(|| {
    if std::env::var("FREY_NO_GUEST_PACING").as_deref() == Ok("1") {
        (PEAK_SLOTS, PEAK_SLOTS)
    } else {
        (THREAD_SLOTS, CORE_SLOTS)
    }
});

/// Instructions run against the windows that have passed
#[derive(Default)]
struct Budget {
    end: u64,
    used: u64,
}

impl Budget {
    /// Move to the window ending at `end`. Returns the slots the old windows left unused;
    /// excess is carried on.
    fn advance(&mut self, end: u64, slots: u64) -> u64 {
        if end <= self.end {
            return 0;
        }
        let capacity = ((end - self.end) / TICKS_PER_MILLISECOND).saturating_mul(slots);
        let left = capacity.saturating_sub(self.used);
        self.used = self.used.saturating_sub(capacity);
        self.end = end;
        left
    }

    /// When the console would have room for more work (0: now)
    fn deadline(&self, slots: u64) -> u64 {
        if self.used < slots {
            return 0;
        }
        self.end + (self.used / slots - 1) * TICKS_PER_MILLISECOND
    }
}

#[derive(Default)]
struct Core {
    shared: Budget,
    lanes: [Budget; SMT_WIDTH],
    spare: [u64; SMT_WIDTH],
}

impl Core {
    fn begin(&mut self, lane: usize, end: u64) {
        let (thread, core) = *SLOTS;
        // Only the sibling can still own a dispatch from the old tick.
        // Retain spare slots for that dispatch alone. A later start on
        // that lane discards them, so idle capacity never accumulates.
        let left = self.shared.advance(end, core);
        let sibling = lane ^ 1;
        self.spare[sibling] = self.spare[sibling].saturating_add(left);
        self.spare[lane] = 0;
        self.lanes[lane].advance(end, thread);
    }

    fn finish(&mut self, lane: usize, instructions: u64) {
        self.shared.used += instructions.saturating_sub(self.spare[lane]);
        self.lanes[lane].used += instructions;
    }

    fn deadline(&self, lane: usize) -> u64 {
        let (thread, core) = *SLOTS;
        self.shared
            .deadline(core)
            .max(self.lanes[lane].deadline(thread))
    }
}

#[derive(Default)]
pub(crate) struct Issue {
    cores: [Core; PROCESSORS as usize / SMT_WIDTH],
}

impl Issue {
    pub(crate) fn begin(&mut self, processor: u32, clock: &Clock, now: u64) {
        if let Some(core) = self.cores.get_mut(processor as usize / SMT_WIDTH) {
            let end = if now >= core.shared.end {
                clock.next_tick(now)
            } else {
                core.shared.end
            };
            core.begin(processor as usize % SMT_WIDTH, end);
        }
    }

    pub(crate) fn finish(&mut self, processor: u32, clock: &Clock, instructions: u64) {
        if !clock.paused() {
            if let Some(core) = self.cores.get_mut(processor as usize / SMT_WIDTH) {
                core.finish(processor as usize % SMT_WIDTH, instructions);
            }
        }
    }

    pub(super) fn deadline(&self, processor: u32) -> u64 {
        self.cores
            .get(processor as usize / SMT_WIDTH)
            .map_or(0, |core| core.deadline(processor as usize % SMT_WIDTH))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TICK: u64 = TICKS_PER_MILLISECOND;

    #[test]
    fn excess_carries_forward_but_spare_slots_expire() {
        let mut budget = Budget::default();
        budget.advance(TICK, CORE_SLOTS);
        budget.used += CORE_SLOTS + 11;
        assert_eq!(budget.deadline(CORE_SLOTS), TICK);
        budget.advance(2 * TICK, CORE_SLOTS);
        budget.used += CORE_SLOTS - 12;
        assert_eq!(budget.deadline(CORE_SLOTS), 0);
        budget.used += 1;
        assert_eq!(budget.deadline(CORE_SLOTS), 2 * TICK);
        budget.advance(7 * TICK, CORE_SLOTS);
        budget.used += CORE_SLOTS * 2;
        assert_eq!(budget.deadline(CORE_SLOTS), 8 * TICK);
    }

    #[test]
    fn a_thread_alone_stops_before_the_core_is_full() {
        let mut core = Core::default();
        core.begin(0, TICK);
        core.finish(0, THREAD_SLOTS - 1);
        assert_eq!(core.deadline(0), 0);
        core.begin(0, TICK);
        core.finish(0, 1);
        assert_eq!((core.deadline(0), core.deadline(1)), (TICK, 0));
        // The sibling gets what the core has left, less than a thread alone gets
        core.begin(1, TICK);
        core.finish(1, CORE_SLOTS - THREAD_SLOTS);
        assert_eq!(core.deadline(1), TICK);
    }

    #[test]
    fn long_work_runs_at_the_measured_rate() {
        const QUANTUM: u64 = 160_000;
        let mut core = Core::default();
        let (mut now, mut ran) = (0, 0);
        // A host with no cost at all still needs the console's time
        while ran < 100 * THREAD_SLOTS {
            core.begin(0, (now / TICK + 1) * TICK);
            core.finish(0, QUANTUM);
            ran += QUANTUM;
            now = now.max(core.deadline(0));
        }
        assert!(now.abs_diff(100 * TICK) <= TICK, "{now}");
    }

    #[test]
    fn a_late_sibling_can_only_use_unspent_slots_from_its_own_dispatch() {
        for (used, carry) in [
            (CORE_SLOTS - 15, 0),
            (CORE_SLOTS - 3, 7),
            (CORE_SLOTS + 3, 13),
        ] {
            let mut core = Core::default();
            core.begin(1, TICK);
            core.begin(0, TICK);
            core.finish(0, used);
            core.begin(0, 2 * TICK);
            core.finish(0, 37);
            core.finish(1, 10);
            assert_eq!(core.shared.used, 37 + carry);
            core.begin(1, 2 * TICK);
            core.finish(1, 100);
            assert_eq!(core.shared.used, 137 + carry);
        }
    }

    #[test]
    fn a_frozen_clock_never_consumes_slots() {
        let mut clock = Clock::default();
        clock.pause();
        let mut issue = Issue::default();
        issue.begin(0, &clock, clock.system_time());
        issue.finish(0, &clock, CORE_SLOTS);
        assert_eq!(issue.deadline(0), 0);
    }
}
