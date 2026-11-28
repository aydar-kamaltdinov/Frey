// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Predecoded instructions (decision F8): the handler and word of every executed instruction,
//! by guest page, so a step skips the fetch through the page table and the decode.
//!
//! The memory reports writes to pages holding decoded code by changing its
//! [`Memory::code_epoch`]; the whole cache is then dropped. Code writes are rare (loader,
//! import patching), so a global flush is simpler than tracking pages back to addresses.

use super::Handler;
use crate::memory::Memory;

pub(super) const PAGE_SHIFT: u32 = 12;
const PAGE_COUNT: usize = 1 << (32 - PAGE_SHIFT);
pub(super) const SLOTS: usize = 1 << (PAGE_SHIFT - 2);

/// A decoded slot: the handler (`None` = not decoded yet) and the instruction word.
pub(super) type Slot<M> = (Option<Handler<M>>, u32);

/// Fixed sizes, so masked indices need no bounds checks
pub(super) type Page<M> = [Slot<M>; SLOTS];

pub(super) struct DecodeCache<M: Memory> {
    pages: Box<[Option<Box<Page<M>>>; PAGE_COUNT]>,
    /// Pages with decoded slots, for a cheap flush
    filled: Vec<u32>,
    /// The memory's code epoch the contents belong to
    epoch: u64,
    pub flushes: u64,
}

impl<M: Memory> DecodeCache<M> {
    pub fn new() -> Self {
        Self {
            pages: (0..PAGE_COUNT)
                .map(|_| None)
                .collect::<Vec<_>>()
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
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
            self.pages[page as usize] = None;
        }
        self.epoch = epoch;
        self.flushes += 1;
    }

    #[inline(always)]
    pub fn get(&self, pc: u32) -> Option<(Handler<M>, u32)> {
        let page = self.pages[(pc >> PAGE_SHIFT) as usize].as_deref()?;
        let (handler, word) = page[(pc >> 2) as usize & (SLOTS - 1)];
        Some((handler?, word))
    }

    /// The decoded slots of the page holding `pc`, if any were decoded
    #[inline(always)]
    pub fn page(&self, pc: u32) -> Option<&Page<M>> {
        self.pages[(pc >> PAGE_SHIFT) as usize].as_deref()
    }

    pub fn insert(&mut self, pc: u32, handler: Handler<M>, word: u32) {
        let index = (pc >> PAGE_SHIFT) as usize;
        let page = self.pages[index].get_or_insert_with(|| {
            self.filled.push(index as u32);
            Box::new([(None, 0); SLOTS])
        });
        page[(pc >> 2) as usize & (SLOTS - 1)] = (Some(handler), word);
    }
}
