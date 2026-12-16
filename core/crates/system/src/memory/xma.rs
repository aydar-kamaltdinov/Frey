// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The audio decoder's (XMA) register window and context array, as titles' own XMA drivers
//! use them (Obsidian "Frey/16 Звук XMA"). Registers are little-endian words (the drivers
//! read them with `lwbrx`, write masks with `stwbrx`):
//!
//! - +1800 (read): physical address of the context array. A context's number is
//!   (its physical address - this) / 64 (Beyond Good & Evil HD 826365FC).
//! - +1804 (write): 2 before a driver reads every context back, 3 after (BGE 82736DA0,
//!   82736EBC; Forza Horizon 2 82402E1C).
//! - +1818 (read): the context the decoder is working on, with bit 9 set; bit 9 clear when
//!   it is idle.
//! - +1940.. (write, one bit per context, 32 a word): enables contexts. The decoder takes
//!   them up at once.
//! - +1A40.. (write, same layout): disables contexts: the decoder leaves them alone.
//! - +1A80.. (write, same layout): a new context (after XMACreateContext).
//!
//! The drivers' order, read from Forza Horizon 2's (8318BE68, 8318BF00, 8318C050): disable
//! the voice's contexts (+1A40); read +1818 and try again later if it names one of them;
//! copy the contexts out, change the copies (take samples, give input), copy them back;
//! enable the contexts (+1940). So a context changes only while it is disabled and the
//! decoder is not on it, and everything the decoder has to react to is followed by an enable:
//! the decoder runs there (`GuestMemory::xma_register_access`), and nowhere else. Run once an
//! audio frame instead, as it was, it answered a driver's request a frame late (Forza Horizon
//! 2 got its music at 0.82 of its speed and its effects hardly at all) and worked on contexts
//! the driver had disabled and was rewriting from a stale copy.
//!
//! Other registers stay plain storage, each noted once.

use std::collections::BTreeSet;

/// Contexts in the array (and so in the mask registers)
pub const CONTEXT_COUNT: u32 = 320;
/// Bytes of one context
pub const CONTEXT_BYTES: u32 = 64;

/// Register offsets (bytes from the window's base)
const CONTEXT_ARRAY: u32 = 0x1800;
const LOCK: u32 = 0x1804;
const BUSY: u32 = 0x1818;
const ENABLE: u32 = 0x1940;
const DISABLE: u32 = 0x1A40;
const RESET: u32 = 0x1A80;
/// The lock register's value while a driver reads every context back
pub const LOCKED: u32 = 2;
/// +1818 bit 9: the decoder is working on the context in the low bits
const BUSY_FLAG: u32 = 0x200;
/// Bytes of one mask block (CONTEXT_COUNT bits)
const MASK_BYTES: u32 = CONTEXT_COUNT / 8;

/// A mask register's block and context range, if `offset` is one
fn mask_block(offset: u32) -> Option<(u32, u32)> {
    [ENABLE, DISABLE, RESET].into_iter().find_map(|block| {
        (offset >= block && offset < block + MASK_BYTES).then(|| (block, (offset - block) / 4 * 32))
    })
}

#[derive(Default)]
pub struct XmaHardware {
    /// Physical address of the context array (0 until first needed)
    pub array: u32,
    /// Contexts handed out by XMACreateContext
    pub used: BTreeSet<u32>,
    /// Contexts enabled (+1940) and not disabled since (+1A40): the decoder may work on them
    pub enabled: BTreeSet<u32>,
    /// Contexts the title works on through the kernel's calls (XMAInitializeContext)
    pub kernel_driven: BTreeSet<u32>,
    /// The context the decoder is working on (`begin`, `end`)
    busy: Option<u32>,
    /// Contexts enabled since a debugging dump last looked (`FREY_XMA_DUMP`)
    pub kicked: BTreeSet<u32>,
    /// Contexts reset (new) since the decoder last looked
    pub reset: BTreeSet<u32>,
    /// The lock register's last value (2: the driver reads contexts back)
    pub lock: u32,
    /// Plain registers (others than the above), by offset
    plain: frey_gpu::fast_hash::FastMap<u32, u32>,
}

impl XmaHardware {
    /// A register read; `array` gives the context array's address (allocating it)
    pub fn read(&mut self, offset: u32, array: impl FnOnce() -> u32) -> u32 {
        match offset {
            CONTEXT_ARRAY => {
                if self.array == 0 {
                    self.array = array();
                }
                self.array
            }
            LOCK => self.lock,
            BUSY => self.busy.map_or(0, |number| number | BUSY_FLAG),
            _ => self.plain_access(offset, None),
        }
    }

    /// A register write. Returns the contexts the decoder is to take up now: those just
    /// enabled, or every enabled one when the lock register is released.
    pub fn write(&mut self, offset: u32, value: u32) -> Vec<u32> {
        if offset == LOCK {
            let released = self.lock == LOCKED && value != LOCKED;
            self.lock = value;
            return match released {
                true => self.enabled.iter().copied().collect(),
                false => Vec::new(),
            };
        }
        let Some((block, first)) = mask_block(offset) else {
            self.plain_access(offset, Some(value));
            return Vec::new();
        };
        let contexts: Vec<u32> = (0..32)
            .filter(|bit| value & (1 << bit) != 0)
            .map(|bit| first + bit)
            .collect();
        match block {
            ENABLE => {
                self.enabled.extend(&contexts);
                self.kicked.extend(&contexts);
                return contexts;
            }
            DISABLE => self.enabled.retain(|number| !contexts.contains(number)),
            _ => self.reset.extend(&contexts),
        }
        Vec::new()
    }

    /// The decoder starts on context `number`: false when the context is not enabled or a
    /// driver holds the lock register (the decoder then leaves it alone). Until `end`, +1818
    /// names the context, and a driver that reads it waits.
    pub fn begin(&mut self, number: u32) -> bool {
        if self.lock == LOCKED || !self.enabled.contains(&number) {
            return false;
        }
        self.busy = Some(number);
        true
    }

    /// The decoder is done with the context `begin` gave it
    pub fn end(&mut self) {
        self.busy = None;
    }

    fn plain_access(&mut self, offset: u32, value: Option<u32>) -> u32 {
        if !self.plain.contains_key(&offset) {
            eprintln!(
                "warning: XMA register +{offset:04X} first {} (plain storage)",
                value.map_or("read".to_string(), |v| format!("written {v:08X}"))
            );
        }
        match value {
            Some(value) => {
                self.plain.insert(offset, value);
                value
            }
            None => *self.plain.entry(offset).or_insert(0),
        }
    }

    /// A free context's number, now taken
    pub fn take_free(&mut self) -> Option<u32> {
        let number = (0..CONTEXT_COUNT).find(|n| !self.used.contains(n))?;
        self.used.insert(number);
        Some(number)
    }

    pub fn release(&mut self, number: u32) {
        self.used.remove(&number);
        self.enabled.remove(&number);
        self.kicked.remove(&number);
        self.kernel_driven.remove(&number);
    }

    /// The number of the context at physical address `physical`, if it is one of the array
    pub fn number_of(&self, physical: u32) -> Option<u32> {
        let offset = physical
            .checked_sub(self.array)
            .filter(|_| self.array != 0)?;
        let number = offset / CONTEXT_BYTES;
        (offset % CONTEXT_BYTES == 0 && number < CONTEXT_COUNT).then_some(number)
    }

    /// XMAEnableContext, as a driver's own write to +1940 does it
    pub fn enable(&mut self, number: u32) {
        self.enabled.insert(number);
        self.kicked.insert(number);
    }
}
