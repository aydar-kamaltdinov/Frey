// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Physical frames shared by all GuestMemory views. Allocation order is observable:
//! MmAllocatePhysicalMemoryEx can free a range and request exact subranges later.
//! Physical ranges come from the top of RAM down, virtual memory from the bottom up, as the
//! console's system and images lie at the bottom. UFC Undisputed 3 depends on both: it takes
//! 0x12F00000..0x1FC00000 as one block at start, and a block placed at that range's very
//! first page fails its own check (in the 4 KiB window its address is one page lower).
//! Virtual memory prefers the lowest frames never held by a physical allocation, even if
//! scattered. Only occupancy is cleared on release.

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
    /// All frames below this bound are occupied.
    bottom: usize,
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
            bottom: 0,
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
        self.bottom = self.bottom.min(range.start);
    }

    /// Highest aligned fit in [first, last). Jump across occupied words before
    /// testing a candidate. A busy bit inside it rules out every start down to it.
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
        let mut end = last;
        while first + count <= end {
            let free_end = self.highest(first..end, |w| !w.used)? + 1;
            let start = free_end.checked_sub(count)? / step * step;
            if start < first {
                return None;
            }
            let range = start..start + count;
            if let Some(busy) = self.lowest(range.clone(), |w| w.used) {
                end = busy;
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

    fn lowest(&self, range: Range<usize>, select: impl Fn(Word) -> u64) -> Option<usize> {
        masks(range).find_map(|(i, mask)| {
            let bits = mask & select(self.words[i]);
            (bits != 0).then(|| i * BITS + bits.trailing_zeros() as usize)
        })
    }

    /// Lowest contiguous run first (fewer host mappings), then the lowest
    /// scattered frames in ascending order.
    fn frames(&self, count: usize, busy: impl Fn(Word) -> u64) -> Option<Vec<usize>> {
        let mut start = self.bottom;
        while let Some(first) = self.lowest(start..PHYSICAL_PAGE_COUNT, |w| !busy(w)) {
            let range = first..first + count;
            if range.end > PHYSICAL_PAGE_COUNT {
                break;
            }
            match self.highest(range.clone(), &busy) {
                Some(page) => start = page + 1,
                None => return Some(range.collect()),
            }
        }
        // No run is long enough: start over so even the frames skipped during the
        // contiguous search remain eligible.
        let mut frames = Vec::new();
        start = self.bottom;
        while frames.len() < count {
            let frame = self.lowest(start..PHYSICAL_PAGE_COUNT, |w| !busy(w))?;
            frames.push(frame);
            start = frame + 1;
        }
        Some(frames)
    }

    /// Return frames and the length of the prefix through the last recycled
    /// frame. A small hole below the high-water mark should not force a large
    /// untouched tail into host RAM. One split also bounds the extra work
    /// when recycled and fresh frames alternate.
    pub(super) fn take_virtual(&mut self, count: usize) -> Option<(Vec<usize>, usize)> {
        if count == 0 {
            return Some((Vec::new(), 0));
        }
        if count > PHYSICAL_PAGE_COUNT - self.bottom {
            return None;
        }
        let frames = self
            .frames(count, |w| w.used | w.held_by_range)
            .or_else(|| self.frames(count, |w| w.used))?;
        let mut zero_prefix = 0;
        for (i, &page) in frames.iter().enumerate() {
            let word = &mut self.words[page / BITS];
            let mask = 1 << (page % BITS);
            if word.dirty & mask != 0 {
                zero_prefix = i + 1;
            }
            word.dirty |= mask;
            word.used |= mask;
        }
        self.bottom = self
            .lowest(self.bottom..PHYSICAL_PAGE_COUNT, |w| !w.used)
            .unwrap_or(PHYSICAL_PAGE_COUNT);
        Some((frames, zero_prefix))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_oversized_requests_leave_the_pool_unchanged() {
        let mut pool = PhysicalPool::new();
        assert_eq!(pool.take_virtual(0), Some((Vec::new(), 0)));
        assert_eq!(pool.take_virtual(1), Some((vec![0], 0)));
        assert_eq!(pool.take_virtual(usize::MAX), None);
        assert_eq!(pool.take_virtual(PHYSICAL_PAGE_COUNT), None);
        assert_eq!(pool.take_virtual(1), Some((vec![1], 0)));
    }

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
    fn physical_ranges_come_from_the_top_of_their_bounds() {
        let mut pool = PhysicalPool::new();
        assert_eq!(pool.take_range(16, 200, 4, 1), Some((196, false)));
        assert_eq!(pool.take_range(16, 200, 4, 16), Some((192, false)));
        // Below both, as no hole above is long enough
        assert_eq!(pool.take_range(16, 200, 16, 1), Some((176, false)));
        assert_eq!(pool.take_range(172, 200, 8, 1), None);
        assert_eq!(pool.take_range(172, 200, 4, 1), Some((172, false)));
    }

    #[test]
    fn zero_prefix_includes_every_reused_frame_but_not_the_fresh_tail() {
        let mut pool = PhysicalPool::new();
        assert_eq!(pool.take_virtual(96).unwrap().1, 0);
        pool.release(0..96);
        assert_eq!(pool.take_virtual(6416).unwrap().1, 96);
        pool.release(0..6416);
        assert_eq!(pool.take_virtual(6416).unwrap().1, 6416);
    }

    #[test]
    fn zero_prefix_is_a_count_even_for_scattered_frames() {
        let mut pool = PhysicalPool::new();
        let n = PHYSICAL_PAGE_COUNT;
        pool.take_range(1, n, n - 1, 1).unwrap();
        pool.release(3..4);
        pool.release(6..7);
        assert_eq!(pool.take_virtual(3), Some((vec![0, 3, 6], 3)));
    }

    #[test]
    fn scattered_virtual_frames_win_over_reusing_an_exact_physical_range() {
        let mut pool = PhysicalPool::new();
        let n = PHYSICAL_PAGE_COUNT;
        pool.take_range(5, n, n - 5, 1).unwrap();
        pool.take_range(1, 4, 3, 1).unwrap();
        pool.release(n - 64..n);
        assert_eq!(pool.take_virtual(2), Some((vec![0, 4], 0)));
        assert_eq!(pool.take_virtual(2), Some((vec![n - 64, n - 63], 2)));
        assert_eq!(pool.take_virtual(63), None);
        assert_eq!(pool.take_range(0, n, 62, 1), Some((n - 62, true)));
        assert_eq!(pool.used(), n);
        assert_eq!(pool.take_virtual(1), None);
    }
}
