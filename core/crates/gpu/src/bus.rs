// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! What the GPU sees of the console: physical memory (big-endian words) and its own registers.
//! The system implements this over guest memory; tests use a flat fake.

use crate::registers::Registers;

/// GPU addresses are physical: the low 29 bits of any CPU physical-window address.
pub const PHYSICAL_MASK: u32 = 0x1FFF_FFFF;

/// The 4K physical window of the CPU (0xE0000000 and up) is offset by one page; titles store
/// addresses from it in GPU structures and the GPU follows the same mapping (NFS MW's VdSwap
/// front buffer constant holds 0xF7797000 for the buffer its resolve writes at 0x17798000).
const WINDOW_4K_BASE: u32 = 0xE000_0000;
const WINDOW_4K_OFFSET: u32 = 0x1000;

/// A GPU address as a physical address.
pub fn physical_address(address: u32) -> u32 {
    if address >= WINDOW_4K_BASE {
        (address & PHYSICAL_MASK).wrapping_add(WINDOW_4K_OFFSET) & PHYSICAL_MASK
    } else {
        address & PHYSICAL_MASK
    }
}

pub trait GpuBus {
    fn read_physical(&mut self, physical: u32) -> u32;
    fn write_physical(&mut self, physical: u32, value: u32);
    fn registers(&mut self) -> &mut Registers;

    /// Bytes of physical memory as they are stored (big-endian words); implementations copy
    /// whole ranges (vertex buffers, textures).
    fn read_bytes(&mut self, physical: u32, out: &mut [u8]) {
        for (index, chunk) in out.chunks_mut(4).enumerate() {
            let word = self
                .read_physical(physical + 4 * index as u32)
                .to_be_bytes();
            chunk.copy_from_slice(&word[..chunk.len()]);
        }
    }

    /// `length` bytes of physical memory in place, when the bus can lend them (whole guest
    /// memory behind it): a reader converts them on the way out instead of copying them twice.
    /// None near the end of memory or when the bus has no such view.
    fn physical_bytes(&self, _physical: u32, _length: usize) -> Option<&[u8]> {
        None
    }

    /// Asks (`on`) that a CPU write to the page holding `physical` wake the thread running the
    /// command processor (a wait packet waits on it), or stops asking.
    fn wake_on_write(&mut self, _physical: u32, _on: bool) {}

    /// Starts reporting CPU writes to `[physical, physical + length)` (`take_dirty`).
    fn watch(&mut self, _physical: u32, _length: u32) {}

    /// `watch` for a texture's memory: writes there also change `texture_epoch`
    fn watch_for_textures(&mut self, physical: u32, length: u32) {
        self.watch(physical, length);
    }

    /// Like `gpu_epoch`, changed only by writes to memory watched for textures: a texture
    /// found unchanged at one count is unchanged while it stays, whatever else (vertex
    /// buffers the title rewrites every frame) is written. None: not kept
    fn texture_epoch(&self) -> Option<u64> {
        self.gpu_epoch()
    }

    /// The range's write count (summed per page versions, wrapping) without locks, when the
    /// bus keeps them: a reader compares it with the count when it copied the range instead of
    /// asking `take_dirty` (a mutex and a map lookup per texture of every draw). None: ask
    /// `take_dirty`.
    fn range_version(&self, _physical: u32, _length: u32) -> Option<u32> {
        None
    }

    /// A count that changes whenever any watched memory is written (or, for buses without
    /// watches, any memory): what was found unchanged at one count is still unchanged while
    /// it stays. None: not kept, every check goes to `range_version` / `take_dirty`.
    fn gpu_epoch(&self) -> Option<u64> {
        None
    }

    /// Whether the range was written since it was watched or last asked; clears the mark.
    fn take_dirty(&mut self, _physical: u32, _length: u32) -> bool {
        true
    }

    fn write_bytes(&mut self, physical: u32, data: &[u8]) {
        for (index, chunk) in data.chunks(4).enumerate() {
            let mut word = [0u8; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_physical(physical + 4 * index as u32, u32::from_be_bytes(word));
        }
    }
}

/// Guest-visible synchronization points of the command processors in this process: what can
/// tell the guest the GPU went past earlier draws (fences, the ring read pointer, scratch
/// mirrors, memory writes, interrupts, query results written at once) or waits for its writes.
/// Between two equal readings the guest had no sign that the GPU passed a draw of the current
/// submission, so memory such a draw read was not (legitimately) rewritten since: a copy of
/// guest memory made for an earlier draw of the span may serve a later one. Results the
/// renderer writes when a submission's fence signals (occlusion counts, exports, resolves)
/// concern earlier submissions only and are not counted. Process-wide: several processors
/// (tests) only bump it more often, which lets fewer copies serve again.
pub static GUEST_SYNC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One more synchronization point (see `GUEST_SYNC`)
pub fn guest_sync_point() {
    GUEST_SYNC.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The current count of synchronization points
pub fn guest_sync() -> u64 {
    GUEST_SYNC.load(std::sync::atomic::Ordering::Relaxed)
}
