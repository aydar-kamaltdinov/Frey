// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Object waits in scheduler slot order. The dispatcher marks the object
//! before returning from an unsuccessful acquisition. Before releasing the
//! kernel lock, the scheduler attaches the slot here. Fast callers still
//! check the dispatcher's set under its own lock. They never use this index.
//!
//! Visit slots in ascending scheduler order. A machine word handles slots
//! 0..64 without a per-object allocation. Higher slots share the same ordering
//! via a sparse set, so a large slot number never requires a large bitmap.

use crate::address_map::AddressMap;
use std::collections::{hash_map::Entry, BTreeSet};

const INLINE_SLOTS: usize = u64::BITS as usize;

#[derive(Default)]
pub(super) struct WaitIndex(AddressMap<Slots>);

#[derive(Default)]
pub(crate) struct Slots {
    mask: u64,
    overflow: BTreeSet<usize>,
}

impl Slots {
    pub(super) fn insert(&mut self, index: usize) {
        if index < INLINE_SLOTS {
            self.mask |= 1 << index;
        } else {
            self.overflow.insert(index);
        }
    }

    fn remove(&mut self, index: usize) {
        if index < INLINE_SLOTS {
            self.mask &= !(1 << index);
        } else {
            self.overflow.remove(&index);
        }
    }

    pub(super) fn clear(&mut self) {
        self.mask = 0;
        self.overflow.clear();
    }

    pub(super) fn is_empty(&self) -> bool {
        self.mask == 0 && self.overflow.is_empty()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        inline(self.mask).chain(self.overflow.iter().copied())
    }
}

fn inline(mut bits: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if bits == 0 {
            return None;
        }
        let index = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        Some(index)
    })
}

impl WaitIndex {
    pub(super) fn insert(&mut self, object: u32, index: usize) {
        self.0.entry(object).or_default().insert(index);
    }

    /// One lookup per signal. The iterator owns the mask and only borrows
    /// the reusable spill buffer, so completion can edit the index in place.
    pub(super) fn snapshot<'a>(
        &self,
        object: u32,
        spill: &'a mut Vec<usize>,
    ) -> Option<impl Iterator<Item = usize> + 'a> {
        let slots = self.0.get(&object)?;
        spill.clear();
        spill.extend(slots.overflow.iter().copied());
        Some(inline(slots.mask).chain(spill.iter().copied()))
    }

    #[cfg(test)]
    pub(super) fn waiters(&self, object: u32) -> impl Iterator<Item = usize> + '_ {
        self.0.get(&object).into_iter().flat_map(Slots::iter)
    }

    /// Return true only if this removed the last registered waiter.
    pub(super) fn remove(&mut self, object: u32, index: usize) -> bool {
        let Entry::Occupied(mut entry) = self.0.entry(object) else {
            return false;
        };
        entry.get_mut().remove(index);
        if !entry.get().is_empty() {
            return false;
        }
        entry.remove();
        true
    }

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_and_sparse_slots_form_one_ordered_set() {
        let mut slots = Slots::default();
        for n in [64, usize::MAX, 63, 65, 64, 0, 63] {
            slots.insert(n);
        }
        assert!(slots.iter().eq([0, 63, 64, 65, usize::MAX]));
        slots.remove(64);
        assert!(slots.iter().eq([0, 63, 65, usize::MAX]));
        slots.clear();
        assert!(slots.is_empty());
    }

    #[test]
    fn stable_order_with_duplicates_shared_slots_and_reuse() {
        let mut index = WaitIndex::default();
        for slot in [129, 2, 8, 0, 3, 8, 0] {
            index.insert(1, slot);
        }
        index.insert(2, 8);
        let mut spill = Vec::new();
        let batch = index.snapshot(1, &mut spill).unwrap();
        let mut visited = Vec::new();
        for slot in batch {
            visited.push(slot);
            if slot != 3 {
                assert!(!index.remove(1, slot));
            }
        }
        assert_eq!(visited, [0, 2, 3, 8, 129]);
        assert_eq!(spill, [129]);
        assert!(index.snapshot(1, &mut spill).unwrap().eq([3]));
        assert!(spill.is_empty());
        assert!(index.remove(1, 3));
        assert!(index.waiters(2).eq([8]));
        assert!(index.remove(2, 8));
        assert!(index.is_empty());
        index.insert(3, 0);
        assert!(index.waiters(1).next().is_none());
        assert!(index.waiters(3).eq([0]));
    }
}
