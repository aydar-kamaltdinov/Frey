// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest memory as the CPU sees it: 32-bit effective addresses, big-endian data.
//!
//! The system layer implements this over the console's address space (and later a fastmem
//! mapping for the JIT); tests use a flat buffer.

use crate::state::{Reservation, ReservationClock};
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::Arc;

/// Bit in [`FastTables::code_pages`] marking physical pages whose latest contents live on
/// the GPU (resolve outputs not yet materialized in guest RAM). Loads on the non-fastmem
/// page-table path take the slow path when this bit is set; fastmem uses `PROT_NONE`.
pub const PAGE_GPU_READ_BIT: u32 = 4;
pub const PAGE_GPU_READ: u8 = 1 << PAGE_GPU_READ_BIT;

/// Only this flag, in isolation, permits a finer store check via [`PagedView::masks`].
pub const PAGE_STORE_TRAP: u8 = 1 << 3;
/// Model one cache line. Book II specifies a power of two of at least 16
/// bytes. The exact Xenon granule remains to be verified.
pub const RESERVATION_GRANULE: u32 = 128;

/// An access the memory refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryFault {
    pub address: u32,
    pub write: bool,
}

/// A single CPU load can fault or wait for a physical page without retiring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadError {
    Fault(MemoryFault),
    Pending(u32),
}

impl From<MemoryFault> for LoadError {
    fn from(fault: MemoryFault) -> Self {
        Self::Fault(fault)
    }
}

/// Host pointers that generated code accesses guest memory through directly (decision F8):
/// a 4 KiB page table over the 32-bit address space, the physical memory, and flags marking
/// physical pages that hold decoded code. Anything the tables do not cover (an entry of 0, a
/// set code flag) goes through [`Memory`] instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastTables {
    /// Per guest page: physical page number + 1, or 0
    pub pages: *const u32,
    pub physical: *mut u8,
    /// Per physical page: nonzero when stores must take the slow path (decoded code there)
    pub code_pages: *const u8,
    /// Where guest address 0 is in the host's fastmem reservation (`crate::fastmem`); null:
    /// none, accesses walk `pages`
    pub fastmem: *mut u8,
}

/// Store tracking for one paged JIT executor, shared with its nested runs.
#[derive(Default)]
pub struct PagedView {
    /// Odd while a direct store may have passed its page check.
    pub sequence: AtomicU64,
    /// One word per physical page. Each set bit traps stores to a 128-byte
    /// granule. An empty table traps the whole flagged page.
    pub masks: Box<[AtomicU32]>,
}

pub trait Memory {
    /// Restartable instruction loads only. Fetches and multi-register transfers use
    /// synchronous `read` because they cannot suspend after partially updating state.
    #[inline]
    fn load(&mut self, address: u32, bytes: &mut [u8]) -> Result<(), LoadError> {
        self.read(address, bytes).map_err(Into::into)
    }

    #[inline(always)]
    fn load_array<const N: usize>(&mut self, address: u32) -> Result<[u8; N], LoadError>
    where
        Self: Sized,
    {
        let mut bytes = [0; N];
        self.load(address, &mut bytes)?;
        Ok(bytes)
    }

    fn read(&mut self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault>;
    fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault>;

    /// A store of generated code faulted at guest address `address` and was then done by
    /// its slow path; `entered` is when the fault handler was entered
    /// (`fastmem::monotonic_nanos`). Fastmem memory opens the view the store came through and
    /// returns `true` when that address is now writable directly in fastmem (a transient watch
    /// fault, not a persistent MMIO/wait/code fault).
    fn store_faulted(&mut self, _address: u32, _entered: u64) -> bool {
        false
    }

    /// A load of generated code faulted at guest address `address` and was then done by its slow
    /// path. Returns `true` when `address` is now readable directly in fastmem (e.g. a
    /// `PAGE_GPU_READ` page materialized on demand) and `false` for persistent faults (MMIO).
    fn load_faulted(&mut self, _address: u32) -> bool {
        false
    }

    /// Diagnostic snapshot after a persistent fastmem fault. The fault address
    /// can differ from the start of a scalar store crossing a page boundary.
    fn fastmem_fault_reason(
        &self,
        _address: u32,
        _store: Option<(u32, usize)>,
    ) -> (&'static str, u8) {
        ("unknown", 0)
    }

    /// Mapping and device ownership version for direct RAM reads. Equal versions
    /// before and after a batch certify that all reads used stable mappings.
    /// None disables batch reads while a mapping or ownership change is in flight.
    fn direct_ram_epoch(&self) -> Option<u64> {
        None
    }

    /// Access plain RAM within one page. Atomic words are in host byte order.
    /// Keep the operation local: it may hold a page guard until it returns.
    fn with_direct_ram_words<T>(
        &self,
        _address: u32,
        _count: usize,
        _access: impl FnOnce(&[std::sync::atomic::AtomicU32]) -> T,
    ) -> Option<T>
    where
        Self: Sized,
    {
        None
    }

    fn read_u8(&mut self, address: u32) -> Result<u8, MemoryFault> {
        let mut bytes = [0; 1];
        self.read(address, &mut bytes)?;
        Ok(bytes[0])
    }

    fn read_u16(&mut self, address: u32) -> Result<u16, MemoryFault> {
        let mut bytes = [0; 2];
        self.read(address, &mut bytes)?;
        Ok(u16::from_be_bytes(bytes))
    }

    fn read_u32(&mut self, address: u32) -> Result<u32, MemoryFault> {
        let mut bytes = [0; 4];
        self.read(address, &mut bytes)?;
        Ok(u32::from_be_bytes(bytes))
    }

    fn read_u64(&mut self, address: u32) -> Result<u64, MemoryFault> {
        let mut bytes = [0; 8];
        self.read(address, &mut bytes)?;
        Ok(u64::from_be_bytes(bytes))
    }

    fn read_u128(&mut self, address: u32) -> Result<u128, MemoryFault> {
        let mut bytes = [0; 16];
        self.read(address, &mut bytes)?;
        Ok(u128::from_be_bytes(bytes))
    }

    fn write_u8(&mut self, address: u32, value: u8) -> Result<(), MemoryFault> {
        self.write(address, &[value])
    }

    fn write_u16(&mut self, address: u32, value: u16) -> Result<(), MemoryFault> {
        self.write(address, &value.to_be_bytes())
    }

    fn write_u32(&mut self, address: u32, value: u32) -> Result<(), MemoryFault> {
        self.write(address, &value.to_be_bytes())
    }

    fn write_u64(&mut self, address: u32, value: u64) -> Result<(), MemoryFault> {
        self.write(address, &value.to_be_bytes())
    }

    fn write_u128(&mut self, address: u32, value: u128) -> Result<(), MemoryFault> {
        self.write(address, &value.to_be_bytes())
    }

    /// Marks the page holding `address` before fetching instructions for a cache. A later
    /// change of its bytes or mapping must change [`Memory::code_epoch`]. Callers use the
    /// epoch around the fetch to detect a concurrent write. Paged memory must report a
    /// missing mapping here, so a mapping installed during the fetch cannot evade the watch.
    fn watch_code(&mut self, _address: u32) -> Result<(), MemoryFault> {
        Ok(())
    }

    /// Fetch one instruction for a decode or translation cache. A write to the
    /// watched word or a change to its mapping must invalidate the cache via
    /// [`Memory::code_epoch`]. The default watches the containing page first.
    fn fetch_instruction(&mut self, address: u32) -> Result<u32, MemoryFault> {
        self.watch_code(address)?;
        self.read_u32(address)
    }

    /// An interpreter may execute a cold block before the compiler ever
    /// reads it. Backends can track that cache separately from native code.
    fn fetch_for_decode(&mut self, address: u32) -> Result<u32, MemoryFault> {
        self.fetch_instruction(address)
    }

    /// Covers all instructions fetched with [`Memory::fetch_for_decode`].
    fn decode_epoch(&self) -> u64 {
        self.code_epoch()
    }

    /// The interpreter's next instruction and link register, for debugging aids that name
    /// the code behind an access (`FREY_WATCH`).
    #[inline(always)]
    fn note_instruction(&mut self, _pc: u32, _lr: u32) {}

    /// Changes when a word covered by `watch_code` or `fetch_instruction` may
    /// have changed. The interpreter checks `decode_epoch` separately.
    fn code_epoch(&self) -> u64;

    /// Backing byte address for a successfully fetched instruction. Backends
    /// providing incremental invalidation preserve offsets within 4 KiB pages.
    /// The compiler checks the epoch again after asking for this mapping.
    fn code_physical_address(&self, _pc: u32) -> Option<u32> {
        None
    }

    /// All changed physical byte ranges since `epoch`, together with the
    /// matching new epoch. Include old backing ranges on remap. A backend
    /// without complete history returns None to force a full cache flush.
    fn code_changes_since(&self, _epoch: u64) -> Option<(u64, Vec<std::ops::Range<u32>>)> {
        None
    }

    /// The same epoch as a stable counter for inline JIT instruction synchronization.
    /// The owned reference keeps the counter alive across calls into memory helpers.
    /// If absent, a generated `isync` returns to the dispatcher to read the epoch.
    fn code_epoch_counter(&self) -> Option<Arc<AtomicU64>> {
        None
    }

    /// Direct access for generated code, when this memory offers it.
    fn fast_tables(&mut self) -> Option<FastTables> {
        None
    }

    /// If false, the JIT may inline the generation-based fast path. The
    /// reservation handlers must then use [`load_with_generation`] and
    /// [`store_with_generation`] too. Keep this setting fixed throughout a
    /// run and consistent across shared memory views.
    fn tracks_reservations(&self) -> bool {
        true
    }

    /// Keep the same clock for all views of one RAM. Native blocks retain
    /// it for the run, including calls into guest memory handlers.
    fn reservation_clock(&self) -> &Arc<ReservationClock> {
        &crate::state::DEFAULT_RESERVATIONS
    }

    /// Physical byte offset used to select the same version through all aliases.
    /// Memories with native LR/SC must agree with their fast page table.
    /// Use `u32::MAX` for devices outside RAM.
    fn reservation_address(&self, address: u32) -> u32 {
        address
    }

    /// Keep the view stable across calls and give parallel executors distinct views.
    fn paged_execution(&mut self) -> Option<Arc<PagedView>> {
        None
    }

    /// Load and reserve a big-endian word or doubleword.
    fn load_reserved(&mut self, address: u32, size: usize) -> Result<Reservation, LoadError>
    where
        Self: Sized,
    {
        load_with_generation(self, address, size)
    }

    /// The caller consumes the reservation and checks its width. Memories
    /// with aliases compare physical addresses in place of this default.
    fn store_conditional(
        &mut self,
        address: u32,
        size: usize,
        reservation: Reservation,
        new: u64,
    ) -> Result<bool, MemoryFault> {
        store_with_generation(self, address, size, reservation, new)
    }

    /// Stores the low `size` bytes (4 or 8) of `new` if memory still holds `expected` there;
    /// true when it did. Implementations shared between threads make this atomic; this default
    /// serves memories only one thread uses.
    fn compare_exchange(
        &mut self,
        address: u32,
        size: usize,
        expected: u64,
        new: u64,
    ) -> Result<bool, MemoryFault> {
        let current = match size {
            4 => self.read_u32(address)? as u64,
            _ => self.read_u64(address)?,
        };
        if current != expected {
            return Ok(false);
        }
        match size {
            4 => self.write_u32(address, new as u32)?,
            _ => self.write_u64(address, new)?,
        }
        Ok(true)
    }
}

/// The generation-based path shared by simple memories and the JIT's LSE
/// fallback. Sample before the load to detect an intervening conditional store.
/// An ordinary concurrent write followed by a write restoring the old value
/// can go undetected here.
pub fn load_with_generation(
    memory: &mut impl Memory,
    address: u32,
    size: usize,
) -> Result<Reservation, LoadError> {
    let clock = memory.reservation_clock();
    let (domain, generation) = (clock.domain, clock.current());
    let physical = if matches!(size, 4 | 8) && (address as usize).is_multiple_of(size) {
        memory.reservation_address(address)
    } else {
        u32::MAX
    };
    let version = clock.version(physical);
    let value = match size {
        4 => u32::from_be_bytes(memory.load_array(address)?) as u64,
        8 => u64::from_be_bytes(memory.load_array(address)?),
        _ => {
            return Err(MemoryFault {
                address,
                write: false,
            }
            .into())
        }
    };
    Ok(Reservation {
        address,
        size: size as u32,
        value,
        domain,
        generation,
        physical,
        version,
    })
}

/// Store after [`load_with_generation`]. The caller consumes the reservation.
pub fn store_with_generation(
    memory: &mut (impl Memory + ?Sized),
    address: u32,
    size: usize,
    reservation: Reservation,
    new: u64,
) -> Result<bool, MemoryFault> {
    if !matches!(size, 4 | 8) || reservation.size as usize != size || reservation.address != address
    {
        return Ok(false);
    }
    let clock = memory.reservation_clock().clone();
    let Some(claim) = clock.claim(&reservation) else {
        return Ok(false);
    };
    let stored = memory.compare_exchange(address, size, reservation.value, new)?;
    Ok(claim.finish(stored))
}

/// A flat buffer mapped at `base`: tests and tools.
pub struct FlatMemory {
    pub base: u32,
    pub bytes: Vec<u8>,
    /// Counts writes: tests write code freely, so every write counts as a code change
    writes: u64,
}

impl FlatMemory {
    pub fn new(base: u32, size: usize) -> Self {
        Self {
            base,
            bytes: vec![0; size],
            writes: 0,
        }
    }

    fn range(
        &self,
        address: u32,
        length: usize,
        write: bool,
    ) -> Result<std::ops::Range<usize>, MemoryFault> {
        let fault = MemoryFault { address, write };
        let start = address.checked_sub(self.base).ok_or(fault)? as usize;
        let end = start.checked_add(length).ok_or(fault)?;
        if end > self.bytes.len() {
            return Err(fault);
        }
        Ok(start..end)
    }
}

impl Memory for FlatMemory {
    fn read(&mut self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault> {
        let range = self.range(address, buffer.len(), false)?;
        buffer.copy_from_slice(&self.bytes[range]);
        Ok(())
    }

    fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
        let range = self.range(address, data.len(), true)?;
        self.bytes[range].copy_from_slice(data);
        self.writes += 1;
        Ok(())
    }

    fn code_epoch(&self) -> u64 {
        self.writes
    }
}
