//! The audio decoder's (XMA) register window and context array, as Beyond Good & Evil HD's own
//! XMA driver uses them (Obsidian "Frey/16 Звук XMA"). Registers are little-endian words
//! (the driver reads them with `lwbrx`, writes masks with `stwbrx`):
//!
//! - +1800 (read): physical address of the context array. A context's number is
//!   (its physical address - this) / 64 (826365FC).
//! - +1804 (write): 2 before the driver reads contexts back, 3 after (82736DA0, 82736EBC).
//! - +1940.. (write, one bit per context, 32 a word): the driver wrote the context; the
//!   decoder takes it up (82736FDC, after copying its changed 16-byte parts in).
//! - +1A40.. (write, same layout): after the driver copied the context's first 16 bytes back
//!   while locked (82736E8C).
//! - +1A80.. (write, same layout): a new context (82736634, after XMACreateContext).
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
const KICK: u32 = 0x1940;
const READ_BACK: u32 = 0x1A40;
const RESET: u32 = 0x1A80;
/// Bytes of one mask block (CONTEXT_COUNT bits)
const MASK_BYTES: u32 = CONTEXT_COUNT / 8;

/// A mask register's block and context range, if `offset` is one
fn mask_block(offset: u32) -> Option<(u32, u32)> {
    [KICK, READ_BACK, RESET].into_iter().find_map(|block| {
        (offset >= block && offset < block + MASK_BYTES).then(|| (block, (offset - block) / 4 * 32))
    })
}

#[derive(Default)]
pub struct XmaHardware {
    /// Physical address of the context array (0 until first needed)
    pub array: u32,
    /// Contexts handed out by XMACreateContext
    pub used: BTreeSet<u32>,
    /// Contexts the driver kicked since the decoder last looked (`take_kicked`)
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
            _ => self.plain_access(offset, None),
        }
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        if offset == LOCK {
            self.lock = value;
            return;
        }
        if let Some((block, first)) = mask_block(offset) {
            let set = match block {
                KICK => &mut self.kicked,
                RESET => &mut self.reset,
                _ => return,
            };
            for bit in 0..32 {
                if value & (1 << bit) != 0 {
                    set.insert(first + bit);
                }
            }
            return;
        }
        self.plain_access(offset, Some(value));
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
        self.kicked.remove(&number);
    }
}
