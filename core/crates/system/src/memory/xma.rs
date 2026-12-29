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
//! - +1940.. (write, one bit per context, 32 a word): enables contexts. Queue these contexts for decode.
//! - +1A40.. (write, same layout): disables contexts: the decoder leaves them alone.
//! - +1A80.. (write, same layout): a new context (after XMACreateContext).
//!
//! The drivers' order, read from Forza Horizon 2's (8318BE68, 8318BF00, 8318C050): disable
//! the voice's contexts (+1A40); read +1818 and try again later if it names one of them;
//! copy the contexts out, change the copies (take samples, give input), copy them back;
//! enable the contexts (+1940). So a context changes only while it is disabled and the
//! decoder is not on it, and everything the decoder has to react to is followed by an enable:
//! the decoder services queued enables between CPU quanta, independently of audio frames.
//! A context still queued when its driver disables it or takes the lock register is decoded
//! there (`GuestMemory::finish_xma`): a kick is never lost to the scheduler's timing.
//!
//! Other registers stay plain storage, each noted once.

use std::sync::{atomic::AtomicBool, Mutex, OnceLock};

/// One device shared by all CPU views of a guest. HLE and MMIO allocate the
/// same array once. Only its base is immutable, never the context words.
#[derive(Default)]
pub(super) struct Device {
    pub(super) array: OnceLock<u32>,
    pub(super) registers: Mutex<XmaHardware>,
    pub(super) ready: AtomicBool,
    pub(super) decoder: Mutex<super::xma_decoder::XmaDecoder>,
}

/// Contexts in the array (and so in the mask registers)
pub const CONTEXT_COUNT: u32 = 320;
/// Bytes of one context
pub const CONTEXT_BYTES: u32 = 64;

/// Register offsets (bytes from the window's base)
pub(super) const CONTEXT_ARRAY: u32 = 0x1800;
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
const MASK_WORDS: usize = (CONTEXT_COUNT / u32::BITS) as usize;
const _: () = assert!(CONTEXT_COUNT % u32::BITS == 0);

/// Keep the hardware's ten-word layout. A batch is an ordered snapshot,
/// independent of writes that arrive while another worker is decoding.
#[derive(Clone, Copy, Default)]
pub struct ContextMask([u32; MASK_WORDS]);

impl ContextMask {
    pub(super) const ALL: Self = Self([u32::MAX; MASK_WORDS]);

    pub(crate) fn of(number: u32) -> Self {
        let mut mask = Self::default();
        mask.insert(number);
        mask
    }

    fn and(&self, other: &Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & other.0[i]))
    }

    /// Remove exactly the open streams that were reset or lost their owner.
    /// The common case compares ten register words without walking the map.
    pub(super) fn retire(&mut self, used: &Self, reset: &Self) -> Self {
        let mut retired = Self::default();
        for i in 0..MASK_WORDS {
            retired.0[i] = self.0[i] & (!used.0[i] | reset.0[i]);
            self.0[i] &= !retired.0[i];
        }
        retired
    }

    pub fn contains(&self, number: u32) -> bool {
        number < CONTEXT_COUNT
            && self.0[(number / u32::BITS) as usize] & (1 << (number % u32::BITS)) != 0
    }

    pub fn insert(&mut self, number: u32) {
        self.0[(number / u32::BITS) as usize] |= 1 << (number % u32::BITS);
    }

    pub fn remove(&mut self, number: u32) {
        self.0[(number / u32::BITS) as usize] &= !(1 << (number % u32::BITS));
    }

    pub fn is_empty(&self) -> bool {
        self.0 == [0; MASK_WORDS]
    }

    pub fn len(&self) -> u32 {
        self.0.iter().map(|word| word.count_ones()).sum()
    }

    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.0.iter().enumerate().flat_map(|(index, &word)| {
            let mut bits = word;
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                Some(index as u32 * u32::BITS + bit)
            })
        })
    }
}

/// A mask register's block and word index, if `offset` is one
fn mask_block(offset: u32) -> Option<(u32, usize)> {
    [ENABLE, DISABLE, RESET].into_iter().find_map(|block| {
        (offset >= block && offset < block + MASK_BYTES)
            .then(|| (block, ((offset - block) / 4) as usize))
    })
}

/// The contexts whose results a driver is about to read back, for a register write:
/// those it disables, or all when it locks the decoder.
pub(super) fn readback(offset: u32, value: u32) -> ContextMask {
    if offset == LOCK && value == LOCKED {
        return ContextMask::ALL;
    }
    let mut contexts = ContextMask::default();
    if let Some((DISABLE, word)) = mask_block(offset) {
        contexts.0[word] = value;
    }
    contexts
}

#[derive(Default)]
pub struct XmaHardware {
    /// Contexts handed out by XMACreateContext
    pub used: ContextMask,
    /// Contexts enabled (+1940) and not disabled since (+1A40): the decoder may work on them
    pub enabled: ContextMask,
    /// Contexts the title works on through the kernel's calls (XMAInitializeContext)
    pub kernel_driven: ContextMask,
    /// The context the decoder is working on (`begin`, `end`)
    busy: Option<u32>,
    pub(super) pending: ContextMask,
    /// One bit covers all guest waiters on a context. The scheduler checks
    /// every waiter at delivery and rearms the bit if a new kick intervened.
    waiting: ContextMask,
    /// What `GuestMemory::finish_xma` did inside guest code, for the next worker to publish
    pub(super) unreported: Service,
    /// Contexts enabled since a debugging dump last looked (`FREY_XMA_DUMP`)
    pub kicked: ContextMask,
    /// Contexts reset (new) since the decoder last looked
    pub reset: ContextMask,
    /// The lock register's last value (2: the driver reads contexts back)
    pub lock: u32,
    /// Plain registers (others than the above), by offset
    plain: frey_gpu::fast_hash::FastMap<u32, u32>,
}

/// Copied under the register lock, decoded outside it. Pending bits remain
/// visible to XMABlockWhileInUse until the decoder starts each context.
pub(super) struct Batch {
    pub(super) contexts: ContextMask,
    pub(super) reset: ContextMask,
    pub(super) used: ContextMask,
    pub(super) enabled: u32,
}

/// RAM observers and explicit kernel waiters have different wake paths.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Service {
    pub(crate) wrote_memory: bool,
    pub(crate) wake: bool,
}

impl Service {
    pub(super) fn merge(&mut self, other: Self) {
        self.wrote_memory |= other.wrote_memory;
        self.wake |= other.wake;
    }
}

impl XmaHardware {
    fn ready(&self) -> bool {
        self.lock != LOCKED && !self.pending.is_empty()
    }

    pub(super) fn needs_service(&self) -> bool {
        self.ready()
            || self.unreported != Service::default()
            || (!self.waiting.is_empty() && self.waiting.iter().any(|n| !self.in_use(n)))
    }

    /// The condition and its subscription share the register lock with
    /// begin, end, reset and disable. Read-only validity queries never arm it.
    pub(crate) fn wait_while_in_use(&mut self, number: u32) -> bool {
        if self.in_use(number) {
            self.waiting.insert(number);
            return true;
        }
        // An immediate return must not cancel another thread's notification
        // between a disable and delivery of the pending completion.
        false
    }

    /// Cancellations can satisfy a wait without running the decoder.
    pub(super) fn take_completed_waits(&mut self) -> bool {
        if self.waiting.is_empty() {
            return false;
        }
        let waiting = self.waiting;
        let mut wake = false;
        for number in waiting.iter() {
            if !self.in_use(number) {
                self.waiting.remove(number);
                wake = true;
            }
        }
        wake
    }

    /// Whether the decoder may take one of `contexts` up now
    pub(super) fn queued(&self, contexts: &ContextMask) -> bool {
        self.lock != LOCKED && !self.pending.and(contexts).is_empty()
    }

    /// A snapshot of the queued contexts among `contexts`
    pub(super) fn batch(&mut self, contexts: &ContextMask) -> Option<Batch> {
        self.queued(contexts).then(|| Batch {
            contexts: self.pending.and(contexts),
            reset: std::mem::take(&mut self.reset),
            used: self.used,
            enabled: self.enabled.len(),
        })
    }

    /// Mutable registers only. The array register lives on the shared device.
    pub(super) fn read(&mut self, offset: u32) -> u32 {
        match offset {
            LOCK => self.lock,
            BUSY => self.busy.map_or(0, |number| number | BUSY_FLAG),
            _ => self.plain_access(offset, None),
        }
    }

    /// Apply the driver's mask under the register lock. Releasing the lock
    /// register requeues all enabled contexts, including any blocked kicks.
    pub(super) fn write(&mut self, offset: u32, value: u32) {
        if offset == LOCK {
            if self.lock == LOCKED && value != LOCKED {
                self.pending = self.enabled;
            }
            self.lock = value;
            return;
        }
        let Some((block, word)) = mask_block(offset) else {
            self.plain_access(offset, Some(value));
            return;
        };
        match block {
            ENABLE => {
                self.enabled.0[word] |= value;
                self.kicked.0[word] |= value;
                self.pending.0[word] |= value;
            }
            DISABLE => {
                self.enabled.0[word] &= !value;
                self.pending.0[word] &= !value;
            }
            _ => {
                self.pending.0[word] &= !value;
                self.reset.0[word] |= value;
            }
        }
    }

    /// A disable or reset can cancel work after the batch snapshot. A reset
    /// followed by a new enable belongs to the next batch, which takes the
    /// reset before decoding again. Until `end`, +1818 names the busy context.
    pub fn begin(&mut self, number: u32) -> bool {
        if self.lock == LOCKED || !self.pending.contains(number) || self.reset.contains(number) {
            return false;
        }
        self.pending.remove(number);
        self.busy = Some(number);
        true
    }

    /// Return true once on a transition to idle with an explicit subscriber.
    /// A kick received during decode keeps that context in use.
    pub fn end(&mut self) -> bool {
        let Some(number) = self.busy.take() else {
            return false;
        };
        if self.waiting.contains(number) && !self.pending.contains(number) {
            self.waiting.remove(number);
            return true;
        }
        false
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
        let index = self.used.0.iter().position(|&word| word != u32::MAX)?;
        let number = index as u32 * u32::BITS + self.used.0[index].trailing_ones();
        self.used.insert(number);
        Some(number)
    }

    pub fn in_use(&self, number: u32) -> bool {
        self.busy == Some(number) || self.pending.contains(number)
    }

    /// The caller has already decoded a pending enable (`GuestMemory::finish_xma`).
    /// Only a decoder already working on this number can block the caller. Leave the state untouched
    /// when a kernel handoff is needed, including a peer's cancellation.
    pub(crate) fn try_disable(&mut self, number: u32, wait: bool) -> bool {
        if self.waiting.contains(number) || (wait && self.busy == Some(number)) {
            return false;
        }
        self.disable(number);
        true
    }

    pub fn disable(&mut self, number: u32) {
        self.enabled.remove(number);
        self.pending.remove(number);
    }

    pub fn release(&mut self, number: u32) {
        self.used.remove(number);
        self.disable(number);
        self.kicked.remove(number);
        self.kernel_driven.remove(number);
    }

    /// XMAEnableContext, as a driver's own write to +1940 does it
    pub fn enable(&mut self, number: u32) {
        self.enabled.insert(number);
        self.kicked.insert(number);
        self.pending.insert(number);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_context_numbers_follow_register_order_and_reuse_holes() {
        let mut hw = XmaHardware::default();
        for number in 0..CONTEXT_COUNT {
            assert_eq!(hw.take_free(), Some(number));
        }
        assert_eq!(hw.take_free(), None);
        assert_eq!(hw.used.len(), CONTEXT_COUNT);
        assert!(hw.used.iter().eq(0..CONTEXT_COUNT));
        for number in [319, 32, 31, 0] {
            hw.release(number);
        }
        for number in [0, 31, 32, 319] {
            assert_eq!(hw.take_free(), Some(number));
        }
        assert!(!hw.used.contains(CONTEXT_COUNT));
        assert_eq!(hw.take_free(), None);
    }

    #[test]
    fn xma_masks_match_mmio_across_words_and_driver_lock() {
        let mut hw = XmaHardware::default();
        let last = MASK_BYTES - 4;
        hw.write(LOCK, LOCKED);
        hw.write(ENABLE + last, 1 << 31);
        hw.write(ENABLE, 1 | (1 << 31));
        hw.write(ENABLE + 4, 1);
        hw.write(ENABLE + 4, 1);
        assert!(hw.pending.iter().eq([0, 31, 32, 319]));
        assert!(hw.batch(&ContextMask::ALL).is_none());
        hw.write(DISABLE, 1 << 31);
        assert!(!hw.in_use(31));
        hw.write(LOCK, 3);
        let batch = hw.batch(&ContextMask::ALL).unwrap();
        assert_eq!(batch.enabled, 3);
        assert!(batch.contexts.iter().eq([0, 32, 319]));
        hw.write(DISABLE + 4, 1);
        assert!(!hw.begin(32));
        hw.write(RESET + last, 1 << 31);
        assert!(!hw.in_use(319));
        hw.write(ENABLE + last, 1 << 31);
        assert!(!hw.begin(319));
        assert!(hw.begin(0));
        assert_eq!(hw.read(BUSY), BUSY_FLAG);
        hw.disable(0);
        assert!(hw.in_use(0));
        hw.end();
        assert!(!hw.in_use(0));
        let next = hw.batch(&ContextMask::ALL).unwrap();
        assert!(next.reset.iter().eq([319]));
        assert!(next.contexts.iter().eq([319]));
        assert!(hw.begin(319));
        assert_eq!(hw.read(BUSY), BUSY_FLAG | 319);
        hw.end();
        assert!(hw.batch(&ContextMask::ALL).is_none());
        assert!(hw.kicked.iter().eq([0, 31, 32, 319]));
    }

    #[test]
    fn xma_reenable_during_decode_keeps_waiters_until_the_final_completion() {
        let mut hw = XmaHardware::default();
        hw.enable(7);
        assert!(hw.begin(7));
        assert!(hw.wait_while_in_use(7));
        hw.write(ENABLE, 1 << 7);
        assert!(!hw.end());
        assert!(hw.in_use(7));
        assert!(hw.begin(7));
        hw.disable(7);
        assert!(!hw.take_completed_waits());
        assert!(hw.end());
        assert!(!hw.in_use(7));
        assert!(!hw.take_completed_waits());
        // A kick before the kernel delivers that completion must rearm
        // the dependency on its next condition check.
        hw.enable(7);
        assert!(hw.wait_while_in_use(7));
        hw.write(RESET, 1 << 7);
        assert!(!hw.wait_while_in_use(7));
        assert!(hw.take_completed_waits());
        assert!(!hw.take_completed_waits());
    }

    #[test]
    fn xma_stream_retirement_combines_reset_and_release_once() {
        let mut active = ContextMask::default();
        for number in [0, 4, 31, 32, 319] {
            active.insert(number);
        }
        let mut used = active;
        used.remove(4);
        used.remove(31);
        let mut reset = ContextMask::default();
        reset.insert(31);
        reset.insert(32);
        reset.insert(99);
        assert!(active.retire(&used, &reset).iter().eq([4, 31, 32]));
        assert!(active.iter().eq([0, 319]));
        assert!(active.retire(&used, &reset).is_empty());
    }
}
