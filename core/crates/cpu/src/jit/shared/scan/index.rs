// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! An immutable point-in-rectangle index per window of records. Only the data are
//! cached. VMX inputs, the starting position and the instruction budget stay dynamic.

use crate::memory::Memory;
use std::sync::{atomic::Ordering, Arc, Mutex};

pub(super) const WIDTH: usize = u64::BITS as usize;
const WORDS: usize = 8;
pub(super) const STRIDE: usize = WORDS * 4;
const CACHE_SLOTS: usize = 4;
const PAGE: usize = 1 << crate::jit::PAGE_SHIFT;

// For nonzero magnitudes at least 2^-102 even the spacing just below that
// threshold is normal. A positive difference cannot flush to zero in VSCR.NJ.
pub(super) fn coordinate(v: f32) -> bool {
    v == 0.0 || (v.is_finite() && v.abs() >= f32::from_bits(25 << 23))
}

struct Axis(Vec<(f32, bool, u64)>);

impl Axis {
    fn build(words: &[u32], axis: usize) -> Option<Self> {
        let mut edges = Vec::with_capacity(2 * words.len() / WORDS);
        for (i, r) in words.chunks_exact(WORDS).enumerate() {
            let lo = f32::from_bits(r[axis]);
            let hi = f32::from_bits(r[4 + axis]);
            if !coordinate(lo) || !coordinate(hi) || lo >= hi {
                return None;
            }
            edges.push((lo, true, 1u64 << i));
            edges.push((hi, false, 1u64 << i));
        }
        // Strict bounds: on equality, closing edges have fired and opening ones have not.
        edges.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
        let mut active = 0;
        for (_, _, bits) in &mut edges {
            active ^= *bits;
            *bits = active;
        }
        Some(Self(edges))
    }

    fn hits(&self, p: f32) -> u64 {
        let n = self
            .0
            .partition_point(|&(v, open, _)| v < p || (v == p && !open));
        if n == 0 {
            0
        } else {
            self.0[n - 1].2
        }
    }
}

pub(super) struct Table {
    base: u32,
    lanes: [usize; 2],
    words: Box<[u32]>,
    x: Axis,
    y: Axis,
}

// No persistent host pointer. Re-resolve every guest page on every use, including
// after an alias write, a remap or a GPU ownership change. Reads must not trigger
// device accesses or readbacks. No cache lock is held across memory operations.
fn visit(
    memory: &impl Memory,
    mut address: u32,
    mut count: usize,
    mut word: impl FnMut(u32) -> bool,
) -> Option<()> {
    let epoch = memory.direct_ram_epoch()?;
    while count != 0 {
        let n = count.min((PAGE - (address as usize & (PAGE - 1))) / 4);
        if n == 0 {
            return None;
        }
        let matched = memory.with_direct_ram_words(address, n, |src| {
            src.len() == n
                && src
                    .iter()
                    .all(|v| word(u32::from_be(v.load(Ordering::Acquire))))
        })?;
        if !matched {
            return None;
        }
        count -= n;
        if count != 0 {
            address = address.checked_add((n * 4) as u32)?;
        }
    }
    (memory.direct_ram_epoch() == Some(epoch)).then_some(())
}

impl Table {
    pub(super) fn misses(&self, x: f32, y: f32, offset: usize) -> usize {
        let cols = self.x.hits(x);
        if cols == 0 {
            return WIDTH - offset;
        }
        (((cols & self.y.hits(y)) >> offset).trailing_zeros() as usize).min(WIDTH - offset)
    }

    /// Validate the predicted prefix against plain RAM in guest load order. Include
    /// the candidate so an old early hit cannot keep a changed index in use.
    /// A hit itself will always be re-executed by the guest.
    pub(super) fn validate(
        &self,
        memory: &impl Memory,
        ptr: u32,
        offset: usize,
        n: usize,
    ) -> Option<(u128, u128)> {
        let mut src = self.words[offset * WORDS..].iter();
        let count = src.len().min((n + 1) * WORDS);
        visit(memory, ptr, count, |w| src.next() == Some(&w))?;
        if n == 0 {
            return Some((0, 0));
        }
        let last = &self.words[(offset + n - 1) * WORDS..];
        let vector = |start| {
            last[start..start + 4]
                .iter()
                .fold(0u128, |acc, &v| acc << 32 | u128::from(v))
        };
        Some((vector(0), vector(4)))
    }
}

#[derive(Default)]
pub(super) struct DataCache([Mutex<Option<Arc<Table>>>; CACHE_SLOTS]);

impl DataCache {
    fn slot(&self, base: u32) -> std::sync::MutexGuard<'_, Option<Arc<Table>>> {
        let key = base.wrapping_mul(0x9e3779b9) as usize >> (32 - CACHE_SLOTS.ilog2());
        self.0[key].lock().unwrap_or_else(|err| err.into_inner())
    }

    pub(super) fn invalidate(&self, old: &Arc<Table>) {
        let mut slot = self.slot(old.base);
        if slot.as_ref().is_some_and(|t| Arc::ptr_eq(old, t)) {
            *slot = None;
        }
    }

    /// Get a candidate only. No result may be committed without validate().
    pub(super) fn get(
        &self,
        memory: &impl Memory,
        base: u32,
        rows: usize,
        lanes: [usize; 2],
    ) -> Option<Arc<Table>> {
        let matches =
            |t: &&Arc<Table>| t.base == base && t.lanes == lanes && t.words.len() == rows * WORDS;
        if let Some(table) = self.slot(base).as_ref().filter(matches) {
            return Some(Arc::clone(table));
        }
        let mut scratch = [0; WIDTH * WORDS];
        let words = &mut scratch[..rows * WORDS];
        let mut dst = words.iter_mut();
        visit(memory, base, rows * WORDS, |w| {
            *dst.next().unwrap() = w;
            true
        })?;
        // Another worker may have prepared it while we read the source.
        let mut slot = self.slot(base);
        if let Some(table) = slot.as_ref().filter(matches) {
            return Some(Arc::clone(table));
        }
        let table = Arc::new(Table {
            base,
            lanes,
            x: Axis::build(words, lanes[0])?,
            y: Axis::build(words, lanes[1])?,
            words: words.into(),
        });
        *slot = Some(Arc::clone(&table));
        Some(table)
    }
}
