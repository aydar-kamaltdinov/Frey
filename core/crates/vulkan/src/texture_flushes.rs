// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! When the title last emptied the texture cache. The console's GPU keeps texels it has read
//! until then, so bytes already checked need no second check before it.
//! Source: COHER_* and TC_CNTL_STATUS, frey_gpu::registers.
//!
//! The console's small cache also loses texels on its own, which hides a flush the title
//! forgot. A check is therefore trusted within one submission only.

use frey_gpu::bus::PHYSICAL_MASK;
use std::cell::Cell;
use std::collections::BTreeMap;

/// The moment of a check, compared with later flushes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct FlushMoment(u64);

#[derive(Default)]
pub(crate) struct TextureFlushes {
    /// Only a whole cache invalidation authorizes every range. Range
    /// invalidations never authorize unrelated or previously checked bytes.
    full: bool,
    checks: Cell<Checks>,
    pub(crate) verify: bool,
    now: u64,
    everything: u64,
    /// (Start, exclusive end) → last flush since `everything`.
    ranges: BTreeMap<(u64, u64), u64>,
}

impl TextureFlushes {
    pub(crate) fn new(verify: bool) -> Self {
        Self {
            verify,
            ..Self::default()
        }
    }

    pub(crate) fn flush_range(&mut self, address: u32, bytes: u32) {
        if bytes == 0 {
            return;
        }
        let start = u64::from(address);
        let end = start + u64::from(bytes);
        if end > u64::from(PHYSICAL_MASK) + 1 {
            // A wrapped request can also affect the first bytes of RAM.
            // Invalidate conservatively without granting any new trust.
            return self.forget();
        }
        self.now += 1;
        // A newer invalidation of the same range supersedes the older one.
        // Keep only distinct ranges in this submission, with no count cutoff.
        self.ranges.insert((start, end), self.now);
    }

    pub(crate) fn flush_all(&mut self) {
        self.forget();
        self.full = true;
    }

    /// The next submission must establish its own flush history.
    pub(crate) fn forget(&mut self) {
        self.full = false;
        self.now += 1;
        self.everything = self.now;
        self.ranges.clear();
    }

    pub(crate) fn moment(&self) -> FlushMoment {
        FlushMoment(self.now)
    }

    /// Whether bytes checked at `checked` still hold for the GPU.
    pub(crate) fn still_holds(&self, checked: FlushMoment, address: u32, bytes: u32) -> bool {
        let start = u64::from(address);
        let end = start + u64::from(bytes);
        if checked.0 < self.everything || end > u64::from(PHYSICAL_MASK) + 1 {
            return false;
        }
        let mut covered = self.full;
        for (&(left, right), &at) in self.ranges.range(..(end, 0)) {
            if at > checked.0 {
                if start < right {
                    return false;
                }
            } else if left <= start && end <= right {
                covered = true;
            }
        }
        covered
    }

    pub(crate) fn observe(&self, reusable: bool, verified: bool, changed: bool) {
        let mut counts = self.checks.get();
        counts.lookups += 1;
        counts.reusable += u64::from(reusable);
        counts.verified += u64::from(verified);
        counts.missed += u64::from(verified && changed);
        self.checks.set(counts);
    }

    pub(crate) fn report(&self) -> String {
        let c = self.checks.get();
        format!(
            "sparse lookups {}, reusable {}, verified {}, missed changes {}",
            c.lookups, c.reusable, c.verified, c.missed
        )
    }
}

#[derive(Clone, Copy, Default)]
struct Checks {
    lookups: u64,
    reusable: u64,
    verified: u64,
    missed: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_trusted_before_the_title_announces_a_flush() {
        let mut flushes = TextureFlushes::default();
        assert!(!flushes.still_holds(flushes.moment(), 0, 64));
        flushes.forget();
        assert!(!flushes.still_holds(flushes.moment(), 0, 64));
        flushes.flush_all();
        assert!(flushes.still_holds(flushes.moment(), 0, 64));
    }

    #[test]
    fn only_a_later_overlapping_flush_ends_the_trust() {
        let mut flushes = TextureFlushes::default();
        flushes.flush_range(0x2000, 0x1000);
        let checked = flushes.moment();
        assert!(flushes.still_holds(checked, 0x2000, 0x1000));
        flushes.flush_range(0x1000, 0x1000);
        flushes.flush_range(0x3000, 0x1000);
        assert!(flushes.still_holds(checked, 0x2000, 0x1000));
        flushes.flush_range(0x2FFF, 1);
        assert!(!flushes.still_holds(checked, 0x2000, 0x1000));
        assert!(flushes.still_holds(flushes.moment(), 0x2000, 0x1000));
    }

    #[test]
    fn a_full_flush_and_a_new_submission_end_every_trust() {
        let mut flushes = TextureFlushes::default();
        flushes.flush_all();
        let checked = flushes.moment();
        flushes.flush_all();
        assert!(!flushes.still_holds(checked, 0, 64));
        let checked = flushes.moment();
        flushes.forget();
        assert!(!flushes.still_holds(checked, 0, 64));
    }

    #[test]
    fn trust_requires_prior_coverage_in_this_submission() {
        let mut flushes = TextureFlushes::default();
        let before = flushes.moment();
        flushes.flush_range(0x2000, 0x1000);
        assert!(!flushes.still_holds(before, 0, 64));
        assert!(!flushes.still_holds(flushes.moment(), 0, 64));
        assert!(!flushes.still_holds(flushes.moment(), 0x2000, 0x1001));
        flushes.flush_all();
        flushes.forget();
        assert!(!flushes.still_holds(flushes.moment(), 0, 64));
    }

    #[test]
    fn repeated_ranges_supersede_the_old_moment_and_wrap_invalidates_both_ends() {
        let mut flushes = TextureFlushes::default();
        flushes.flush_range(0, 64);
        let first = flushes.moment();
        flushes.flush_range(0, 64);
        assert_eq!(flushes.ranges.len(), 1);
        assert!(!flushes.still_holds(first, 0, 64));
        flushes.flush_all();
        let checked = flushes.moment();
        flushes.flush_range(PHYSICAL_MASK, 2);
        assert!(!flushes.still_holds(checked, 0, 1));
        assert!(!flushes.still_holds(checked, PHYSICAL_MASK, 1));
    }
}
