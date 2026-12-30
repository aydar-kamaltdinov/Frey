// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Predecoded instructions (decision F8): the handler and word of every executed instruction,
//! by guest page, so a step skips the fetch through the page table and the decode.
//!
//! The memory reports writes to pages holding decoded code by changing its
//! [`Memory::decode_epoch`]; the whole cache is then dropped. Code writes are rare (loader,
//! import patching), so a global flush is simpler than tracking pages back to addresses.

use super::Handler;
use crate::memory::Memory;

pub(super) const PAGE_SHIFT: u32 = 12;
const L2_BITS: usize = 10;
const L1_COUNT: usize = 1 << (32 - PAGE_SHIFT as usize - L2_BITS);
const L2_COUNT: usize = 1 << L2_BITS;
pub(super) const SLOTS: usize = 1 << (PAGE_SHIFT - 2);

/// Store the decoder row next to its handler and word. The u16 fits in the
/// existing padding on 64-bit hosts. A missing handler invalidates all three.
pub(super) type Slot<M> = (Option<Handler<M>>, u32, u16);

/// Fixed sizes, so masked indices need no bounds checks
pub(super) type Page<M> = [Slot<M>; SLOTS];

type Chunk<M> = [Option<Box<Page<M>>>; L2_COUNT];

pub(super) struct DecodeCache<M: Memory> {
    /// Two-level page directory (1024 × 1024 pages): 8 KiB initial footprint per worker
    /// instead of a flat 8 MiB table across all 4 GiB of guest address space.
    chunks: Box<[Option<Box<Chunk<M>>>; L1_COUNT]>,
    /// Pages with decoded slots, for a cheap flush
    filled: Vec<u32>,
    /// The memory's code epoch the contents belong to
    epoch: u64,
    pub flushes: u64,
}

impl<M: Memory> DecodeCache<M> {
    pub fn new() -> Self {
        Self {
            chunks: Box::new(std::array::from_fn(|_| None)),
            filled: Vec::new(),
            epoch: 0,
            flushes: 0,
        }
    }

    #[inline(always)]
    pub fn sync(&mut self, epoch: u64) {
        if epoch != self.epoch {
            self.flush(epoch);
        }
    }

    #[cold]
    fn flush(&mut self, epoch: u64) {
        for page in self.filled.drain(..) {
            let page = page as usize;
            if let Some(chunk) = self.chunks[page >> L2_BITS].as_deref_mut() {
                chunk[page & (L2_COUNT - 1)] = None;
            }
        }
        self.epoch = epoch;
        self.flushes += 1;
    }

    #[inline(always)]
    pub fn get(&self, pc: u32) -> Option<(Handler<M>, u32, u16)> {
        let page = self.page(pc)?;
        let (handler, word, row) = page[(pc >> 2) as usize & (SLOTS - 1)];
        Some((handler?, word, row))
    }

    /// The decoded slots of the page holding `pc`, if any were decoded
    #[inline(always)]
    pub fn page(&self, pc: u32) -> Option<&Page<M>> {
        let index = (pc >> PAGE_SHIFT) as usize;
        let chunk = self.chunks[index >> L2_BITS].as_deref()?;
        chunk[index & (L2_COUNT - 1)].as_deref()
    }

    pub fn insert(&mut self, pc: u32, handler: Handler<M>, word: u32, row: u16) {
        let index = (pc >> PAGE_SHIFT) as usize;
        let chunk = self.chunks[index >> L2_BITS]
            .get_or_insert_with(|| Box::new(std::array::from_fn(|_| None)));
        let page = chunk[index & (L2_COUNT - 1)].get_or_insert_with(|| {
            self.filled.push(index as u32);
            Box::new([(None, 0, 0); SLOTS])
        });
        page[(pc >> 2) as usize & (SLOTS - 1)] = (Some(handler), word, row);
    }
}
