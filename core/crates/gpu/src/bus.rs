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

/// What a watched range holds (`GpuBus::watch_as`); textures have their own watch
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Watched {
    Vertices,
    Indices,
}

/// Identity of one allocation imported by both Fastmem and the renderer.
pub type RamId = std::sync::Arc<()>;

/// Keeps the host allocation alive until Vulkan releases the import.
pub type HostBacking = std::sync::Arc<dyn Send + Sync>;

/// The host can supply the same backing to guest RAM and Vulkan at startup.
///
/// # Safety
/// A returned host pointer must cover BYTES of stable, writable memory
/// for as long as any copy of its backing is held.
pub unsafe trait GuestRam: Default {
    const BYTES: u64;

    /// # Safety
    /// The descriptor must own BYTES of fresh, zeroed, coherent memory. The
    /// renderer must use this allocation's identity to guard subsequent reads.
    unsafe fn from_dma_buf(fd: std::fs::File, id: RamId) -> Option<Self>;

    /// The start of its BYTES of host memory, for a renderer that imports them in place
    fn host_memory(&mut self) -> Option<(*mut u8, HostBacking)> {
        None
    }
}

/// Waits only for the submission that consumes this range.
pub type WaitForRead = std::sync::Arc<dyn Fn() + Send + Sync>;

pub trait PendingRead: Send {
    /// Resolve immediately before submitting. Retain the direct guard until completion.
    fn commit(self: Box<Self>, wait: WaitForRead) -> DmaSource;
}

pub enum DmaSource {
    Snapshot(Vec<u8>),
    Direct(Box<dyn Send>),
}

pub trait GpuBus {
    /// Borrow only from the same imported allocation. Recording buses need a snapshot.
    fn try_dma_read(
        &self,
        _ram: &RamId,
        _address: u32,
        _length: u32,
    ) -> Option<Box<dyn PendingRead>> {
        None
    }

    fn read_physical(&mut self, physical: u32) -> u32;
    fn write_physical(&mut self, physical: u32, value: u32);
    /// Publish an EVENT_WRITE_SHD fence. Threaded buses can wake CPU pollers before
    /// the command processor moves on to the next packet.
    fn write_fence(&mut self, physical: u32, value: u32) {
        self.write_physical(physical, value);
    }
    fn registers(&mut self) -> &mut Registers;

    /// The registers through a shared borrow, next to `physical_bytes`, when the bus does not
    /// stand between the command processor and the register file: register runs are then
    /// written from the packet's bytes in place (`Registers::set_run_be_bytes`). None: every
    /// write goes through `registers`.
    fn shared_registers(&self) -> Option<&Registers> {
        None
    }

    /// The ring read pointer is written back even when it has not advanced. A threaded
    /// bus wakes pollers on ring progress separately from other GPU memory writes.
    fn write_ring_read_pointer(&mut self, physical: u32, pointer: u32) {
        self.write_physical(physical, pointer);
    }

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

    /// Move physical bytes with memmove semantics and publish the destination as a write.
    /// False leaves memory untouched. Recording and paged buses need the read/write path.
    fn try_copy_bytes(&mut self, _source: u32, _destination: u32, _bytes: u32) -> bool {
        false
    }

    /// `length` bytes of physical memory in place, when the bus can lend them (whole guest
    /// memory behind it): a reader converts them on the way out instead of copying them twice.
    /// None near the end of memory or when the bus has no such view.
    fn physical_bytes(&self, _physical: u32, _length: usize) -> Option<&[u8]> {
        None
    }

    /// Borrows a renderer input. A recording bus can snapshot the bytes the renderer will
    /// consume, while the live bus lends the same in-place view as `physical_bytes`.
    fn read_physical_bytes(&mut self, physical: u32, length: usize) -> Option<&[u8]> {
        self.physical_bytes(physical, length)
    }

    /// Asks (`on`) that a CPU write to the page holding `physical` wake the thread running the
    /// command processor (a wait packet waits on it), or stops asking.
    fn wake_on_write(&mut self, _physical: u32, _on: bool) {}

    /// Starts reporting CPU writes to `[physical, physical + length)` (`take_dirty`).
    fn watch(&mut self, _physical: u32, _length: u32) {}

    /// `watch`, naming what the range holds: counted apart in the report of what watching
    /// costs
    fn watch_as(&mut self, _holds: Watched, physical: u32, length: u32) {
        self.watch(physical, length);
    }

    /// `watch` for a texture's memory: writes there also change `texture_epoch`
    fn watch_for_textures(&mut self, physical: u32, length: u32) {
        self.watch(physical, length);
    }

    /// Marks guest pages `[physical, physical + length)` as holding GPU-resident resolve data
    /// (`PROT_NONE` in fastmem / `PAGE_GPU_READ`): any guest CPU access traps and triggers
    /// on-demand readback before proceeding.
    fn protect_gpu_read(&mut self, _physical: u32, _length: u32) {}

    /// Clears GPU-read protection on `[physical, physical + length)` once the GPU materialized
    /// those bytes into guest RAM (or dropped the resolve).
    fn unprotect_gpu_read(&mut self, _physical: u32, _length: u32) {}

    /// Publish bytes written directly into protected RAM before releasing the pages.
    fn gpu_store_done(&mut self, _physical: u32, _length: u32, _textures: bool) {}

    /// Whether a page in the range still holds unmaterialized GPU resolve data.
    fn has_gpu_read(&self, _physical: u32, _length: u32) -> bool {
        false
    }

    /// Whether a guest CPU thread is blocked waiting on `PAGE_GPU_READ` materialization.
    fn has_gpu_read_requests(&self) -> bool {
        false
    }

    /// Drains physical page addresses queued by trapped guest CPU reads into `out`.
    fn take_gpu_read_requests(&mut self, _out: &mut Vec<u32>) {}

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

    /// A version only if every byte is already tracked. Querying never arms a write watch.
    fn tracked_range_version(&self, _physical: u32, _length: u32) -> Option<u32> {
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

    /// Writes GPU-materialized resolve bytes back to physical memory without bumping
    /// `texture_epoch` when the caller knows no cached memory texture overlaps the range.
    fn materialize_gpu_bytes(&mut self, physical: u32, data: &[u8]) {
        self.write_bytes(physical, data);
    }
}
