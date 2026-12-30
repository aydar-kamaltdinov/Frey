// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Compiler-only reverse index. The decoder stops at the 4 KiB page boundary.
//! Every installed entry therefore has one contiguous physical source range,
//! even when the guest writes through an alias or later detaches the mapping.

use std::collections::BTreeMap;
use std::ops::Range;

use super::PAGE_SHIFT;

#[derive(Clone, Copy)]
struct Source {
    pc: u32,
    start: u32,
    last: u32,
}

#[derive(Default)]
pub(super) struct Sources {
    pages: BTreeMap<u32, Vec<Source>>,
    incomplete: bool,
}

impl Sources {
    /// Record the emitted instructions only. Loop discovery may have fetched
    /// further words. An unsupported entry depends on its first word.
    pub(super) fn record(&mut self, pc: u32, physical: Option<u32>, instructions: usize) {
        let Some(start) = physical else {
            self.incomplete = true;
            return;
        };
        let last = start + (instructions as u32 * 4 - 1);
        debug_assert_eq!(start >> PAGE_SHIFT, last >> PAGE_SHIFT);
        self.pages
            .entry(start >> PAGE_SHIFT)
            .or_default()
            .push(Source { pc, start, last });
    }

    pub(super) fn complete(&self) -> bool {
        !self.incomplete
    }

    /// Remove each affected entry exactly once, including all overlapping
    /// translations and any aliases. A large unmap visits only indexed pages.
    pub(super) fn take_overlaps(&mut self, changes: &[Range<u32>]) -> Vec<u32> {
        let mut removed = Vec::new();
        for change in changes.iter().filter(|r| !r.is_empty()) {
            let first = change.start >> PAGE_SHIFT;
            let last = (change.end - 1) >> PAGE_SHIFT;
            for (_, entries) in self.pages.range_mut(first..=last) {
                entries.retain(|source| {
                    let hit = source.start < change.end && change.start <= source.last;
                    if hit {
                        removed.push(source.pc);
                    }
                    !hit
                });
            }
        }
        removed
    }

    /// Ring rotation already sweeps outgoing branches. Discard sources for
    /// slots removed by that rotation before any replacement is installed.
    pub(super) fn retain(&mut self, live: impl Fn(u32) -> bool) {
        self.pages.retain(|_, entries| {
            entries.retain(|source| live(source.pc));
            !entries.is_empty()
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_writes_include_aliases_and_partial_words_once() {
        let mut sources = Sources::default();
        for (pc, address, count) in [
            (0x1000, 0x3000, 4),
            (0xa000_3000, 0x3000, 1),
            (0x1004, 0x3004, 3),
            (0x1010, 0x3010, 1),
            (0x2ffc, 0x4ffc, 1),
            (0x3000, 0x5000, 1),
        ] {
            sources.record(pc, Some(address), count);
        }
        assert_eq!(
            sources.take_overlaps(&[0x3003..0x3005, 0x3007..0x3010]),
            [0x1000, 0xa000_3000, 0x1004]
        );
        assert_eq!(sources.take_overlaps(&[0x4fff..0x5001]), [0x2ffc, 0x3000]);
        assert_eq!(sources.take_overlaps(&[0..0x6000]), [0x1010]);
    }
}
