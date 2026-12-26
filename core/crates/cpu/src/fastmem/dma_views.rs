// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Android DMA-BUF mappings can stay split after mprotect restores identical rights.
//! Track an upper bound on the number of VMAs. Re-map consecutive pieces of the
//! same file range with identical permissions, without touching the physical bytes.
//! Unmapped pages and the wrap at the end of the shifted window are hard boundaries.

use std::collections::BTreeMap;
use std::ops::Range;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct View {
    pub delta: i64,
    pub protection: i32,
}

pub(super) struct Layout {
    // Start of each piece -> physical offset minus guest address and access mode.
    spans: BTreeMap<usize, Option<View>>,
    cursor: usize,
    end: usize,
}
impl Layout {
    pub fn new(end: usize) -> Self {
        Self {
            spans: BTreeMap::from([(0, None)]),
            cursor: 0,
            end,
        }
    }

    pub fn count(&self) -> usize {
        self.spans.len()
    }

    fn cut(&mut self, at: usize) {
        if at == self.end {
            return;
        }
        let (&start, &view) = self.spans.range(..=at).next_back().unwrap();
        if start != at {
            self.spans.insert(at, view);
        }
    }

    pub fn map(&mut self, range: Range<usize>, view: Option<View>) {
        self.cut(range.end);
        while let Some((&at, _)) = self.spans.range(range.clone()).next() {
            self.spans.remove(&at);
        }
        self.spans.insert(range.start, view);
    }

    pub fn protect(&mut self, range: Range<usize>, mode: i32) {
        self.cut(range.start);
        self.cut(range.end);
        for (_, view) in self.spans.range_mut(range) {
            view.as_mut().unwrap().protection = mode;
        }
    }

    /// Scan a bounded part per operation, resuming after the last candidate.
    pub(super) fn next_join(&mut self, scan: usize, limit: usize) -> Option<(Range<usize>, View)> {
        let spans = self.spans.range(self.cursor..);
        let mut pairs = spans.clone().zip(spans.skip(1));
        for _ in 0..scan {
            let Some(((&start, &left), (&next, &right))) = pairs.next() else {
                self.cursor = 0;
                return None;
            };
            self.cursor = next;
            let Some(view) = left else { continue };
            if right == left {
                let end = self.join_end(start, next, view, limit);
                if end > next {
                    self.cursor = end;
                    return Some((start..end, view));
                }
            }
        }
        None
    }

    fn join_end(&self, start: usize, next: usize, view: View, limit: usize) -> usize {
        let mut end = next;
        let mut spans = self.spans.range(next..).peekable();
        while let Some((_, &other)) = spans.next() {
            let stop = spans.peek().map_or(self.end, |(&at, _)| at);
            if other != Some(view) || stop - start > limit {
                break;
            }
            end = stop;
        }
        end
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const RW: View = View {
        delta: 0,
        protection: 3,
    };
    #[test]
    fn restore_only_contiguous_aliases_with_equal_protection() {
        let mut l = Layout::new(8);
        l.map(0..4, Some(RW));
        l.map(4..8, Some(View { delta: -4, ..RW }));
        l.protect(1..3, 1);
        assert!(l.next_join(8, 8).is_none());
        l.protect(1..3, 3);
        assert_eq!(l.next_join(8, 8), Some((0..4, RW)));
        l.map(0..4, Some(RW));
        assert_eq!(l.count(), 2);
        l.map(2..6, None);
        assert!(l.next_join(8, 8).is_none());
        assert_eq!(l.count(), 3);
    }
    #[test]
    fn a_join_never_exceeds_the_remap_budget() {
        let mut l = Layout::new(8);
        for i in 0..8 {
            l.map(i..i + 1, Some(RW));
        }
        assert_eq!(l.next_join(8, 3), Some((0..3, RW)));
        assert_eq!(l.next_join(8, 3), Some((3..6, RW)));
        assert_eq!(l.next_join(8, 3), Some((6..8, RW)));
    }
}
