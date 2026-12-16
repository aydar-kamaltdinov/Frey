// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Physical frames shared by all GuestMemory views. Allocation order is observable:
//! MmAllocatePhysicalMemoryEx can free a range and request exact subranges later.
//! Virtual memory prefers the highest frames never held by a physical allocation,
//! even if scattered. Only occupancy is cleared on release.

use super::map::PHYSICAL_PAGE_COUNT;
use std::ops::Range;

const BITS: usize = u64::BITS as usize;

#[derive(Default, Clone, Copy)]
struct Word {
    used: u64,
    dirty: u64,
    held_by_range: u64,
}

pub(super) struct PhysicalPool {
    words: Vec<Word>,
    /// All frames at or above this bound are occupied.
    top: usize,
}

/// The bits covered in each word. An empty interval selects no bits.
fn masks(range: Range<usize>) -> impl DoubleEndedIterator<Item = (usize, u64)> {
    (range.start / BITS..range.end.div_ceil(BITS)).map(move |i| {
        let base = i * BITS;
        let low = range.start.saturating_sub(base);
        let high = (base + BITS).saturating_sub(range.end);
        (i, (u64::MAX << low) & (u64::MAX >> high))
    })
}

impl PhysicalPool {
    pub(super) fn new() -> Self {
        Self {
            words: vec![Word::default(); PHYSICAL_PAGE_COUNT.div_ceil(BITS)],
            top: PHYSICAL_PAGE_COUNT,
        }
    }

    pub(super) fn used(&self) -> usize {
        self.words
            .iter()
            .map(|w| w.used.count_ones() as usize)
            .sum()
    }

    pub(super) fn release(&mut self, range: Range<usize>) {
        for (i, mask) in masks(range.clone()) {
            self.words[i].used &= !mask;
        }
        self.top = self.top.max(range.end);
    }

    /// Lowest aligned fit in [first, last). Jump across occupied words before
    /// testing a candidate. A busy bit inside it rules out every start up to it.
    pub(super) fn take_range(
        &mut self,
        first: usize,
        last: usize,
        count: usize,
        step: usize,
    ) -> Option<(usize, bool)> {
        let first = first.next_multiple_of(step);
        if count == 0 {
            return (first <= last).then_some((first, false));
        }
        let mut start = first;
        while start + count <= last {
            let free = masks(start..last).find_map(|(i, mask)| {
                let bits = mask & !self.words[i].used;
                (bits != 0).then(|| i * BITS + bits.trailing_zeros() as usize)
            })?;
            start = free.next_multiple_of(step);
            if start + count > last {
                return None;
            }
            let range = start..start + count;
            if let Some(busy) = self.highest(range.clone(), |w| w.used) {
                start = (busy + 1).next_multiple_of(step);
                continue;
            }
            let mut recycled = false;
            for (i, mask) in masks(range) {
                let w = &mut self.words[i];
                recycled |= w.dirty & mask != 0;
                w.used |= mask;
                w.dirty |= mask;
                w.held_by_range |= mask;
            }
            return Some((start, recycled));
        }
        None
    }

    fn highest(&self, range: Range<usize>, select: impl Fn(Word) -> u64) -> Option<usize> {
        masks(range).rev().find_map(|(i, mask)| {
            let bits = mask & select(self.words[i]);
            (bits != 0).then(|| (i + 1) * BITS - 1 - bits.leading_zeros() as usize)
        })
    }

    /// Highest contiguous run first (fewer host mappings), then the highest
    /// scattered frames in ascending order.
    fn frames(&self, count: usize, busy: impl Fn(Word) -> u64) -> Option<Vec<usize>> {
        let mut end = self.top;
        while end >= count && count != 0 {
            let Some(last) = self.highest(count - 1..end, |w| !busy(w)) else {
                break;
            };
            end = last + 1;
            let start = end - count;
            match self.highest(start..end, &busy) {
                Some(page) => end = page,
                None => return Some((start..end).collect()),
            }
        }
        // A hole at the top can be shorter than count. Start over so even
        // the frames skipped during the contiguous search remain eligible.
        let mut frames = Vec::new();
        end = self.top;
        while frames.len() < count {
            end = self.highest(0..end, |w| !busy(w))?;
            frames.push(end);
        }
        frames.reverse();
        Some(frames)
    }

    pub(super) fn take_virtual(&mut self, count: usize) -> Option<(Vec<usize>, bool)> {
        let frames = self
            .frames(count, |w| w.used | w.held_by_range)
            .or_else(|| self.frames(count, |w| w.used))?;
        let mut recycled = false;
        for &page in &frames {
            let word = &mut self.words[page / BITS];
            let mask = 1 << (page % BITS);
            recycled |= word.dirty & mask != 0;
            word.dirty |= mask;
            word.used |= mask;
        }
        self.top = self.highest(0..self.top, |w| !w.used).map_or(0, |p| p + 1);
        Some((frames, recycled))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_bounds_and_recycling_across_words() {
        let mut pool = PhysicalPool::new();
        assert_eq!(pool.take_range(62, 129, 66, 3), Some((63, false)));
        assert_eq!(pool.take_range(0, 64, 64, 1), None);
        assert_eq!(pool.take_range(0, 63, 63, 1), Some((0, false)));
        pool.release(64..128);
        assert_eq!(pool.take_range(62, 128, 64, 1), Some((64, true)));
        assert_eq!(pool.used(), 129);
        assert_eq!(pool.take_range(127, 192, 63, 1), Some((129, false)));
    }

    #[test]
    fn scattered_virtual_frames_win_over_reusing_an_exact_physical_range() {
        let mut pool = PhysicalPool::new();
        let n = PHYSICAL_PAGE_COUNT;
        pool.take_range(0, n, n - 5, 1).unwrap();
        pool.take_range(n - 4, n, 3, 1).unwrap();
        pool.release(0..64);
        assert_eq!(pool.take_virtual(2), Some((vec![n - 5, n - 1], false)));
        assert_eq!(pool.take_virtual(2), Some((vec![62, 63], true)));
        assert_eq!(pool.take_virtual(63), None);
        assert_eq!(pool.take_range(0, n, 62, 1), Some((0, true)));
        assert_eq!(pool.used(), n);
        assert_eq!(pool.take_virtual(1), None);
    }
}
