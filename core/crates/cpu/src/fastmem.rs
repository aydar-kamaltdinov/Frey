// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Fastmem: the guest's 4 GiB effective address space as one host reservation, its mapped
//! pages showing the guest's physical memory (a shared memory object), so generated code
//! loads and stores with one host instruction at `base + address` instead of a page-table
//! walk (13.7 host instructions an access, 44 % of the generated main-path code before).
//!
//! What may not be touched directly faults: unmapped pages and hardware windows are never
//! mapped, pages the CPU must not write silently (decoded code, GPU resources, GPU waits) are
//! read-only. A fault inside generated code at a recorded access goes to that access's slow
//! path (`FaultSites`, the signal handler), which does what the software path always did and
//! lifts the write protection once the write is noted.
//!
//! Only where host pages are 4 KiB (Android, Linux): the guest maps 4 KiB pages to arbitrary
//! physical pages and the 4 KiB physical window is shifted by one page, which larger host
//! pages (Apple silicon's 16 KiB) cannot show. Elsewhere `Fastmem::new` gives None and the
//! page-table path stays. Env FREY_FASTMEM=0 turns it off.

#[cfg(any(test, target_os = "linux", target_os = "android"))]
mod dma_views;

#[cfg_attr(
    not(any(target_os = "linux", target_os = "android")),
    path = "fastmem/unavailable.rs"
)]
mod mapping;
pub(crate) mod patches;
pub use mapping::monotonic_nanos;
use std::sync::atomic::{AtomicPtr, Ordering};

/// Host page size fastmem works with
pub const HOST_PAGE: usize = 4096;

/// Reservation plus a guard page for accesses that straddle the end of guest RAM.
#[cfg(any(test, target_os = "linux", target_os = "android"))]
const SPAN: usize = (1 << 32) + HOST_PAGE;

/// Host page protection applied to fastmem guest views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protection {
    /// Neither loads nor stores succeed directly (GPU-resident resolve pages awaiting readback).
    None,
    /// Loads succeed directly; stores fault into the slow path (code, watched GPU inputs/waits).
    Read,
    /// Both loads and stores succeed directly.
    ReadWrite,
}

pub struct Fastmem {
    /// The reservation's start: guest address `a` is at `base + a`
    base: *mut u8,
    /// The physical memory object and its own mapping (the system's view)
    physical: *mut u8,
    physical_size: usize,
    backing: mapping::Backing,
}

// SAFETY: the mappings are process-wide; mmap/mprotect are thread-safe and the pointers are
// only used to compute addresses for them
unsafe impl Send for Fastmem {}
unsafe impl Sync for Fastmem {}

impl Fastmem {
    /// The physical memory object of `physical_size` bytes and the reservation, when the host
    /// supports fastmem (and it is not turned off).
    pub fn new(physical_size: usize) -> Option<Self> {
        Self::create(physical_size, None)
    }

    /// The caller retains the Vulkan import, while Fastmem owns the CPU descriptor.
    ///
    /// # Safety
    /// The file must contain at least physical_size bytes of coherent shared RAM
    /// for the entire lifetime of this Fastmem and must never be truncated.
    pub unsafe fn from_dma_buf(fd: std::fs::File, physical_size: usize) -> Option<Self> {
        Self::create(physical_size, Some(fd))
    }

    /// The reservation survives a mapping or protection failure, but no access through
    /// it can succeed again. Fault sites must then use the software path.
    pub fn views_active(&self) -> bool {
        self.backing.active()
    }

    /// Where guest address 0 is
    pub fn base(&self) -> *mut u8 {
        self.base
    }

    /// The physical memory (the shared object as the system sees it)
    pub fn physical(&self) -> *mut u8 {
        self.physical
    }

    /// Shows physical bytes `offset..offset + bytes` at guest address `address` (both host
    /// page aligned), writable or read-only.
    pub fn map(&self, address: u32, offset: usize, bytes: usize, writable: bool) {
        debug_assert!(offset + bytes <= self.physical_size);
        self.replace(address, bytes, Some((offset, writable)));
    }

    /// Makes `bytes` at `address` inaccessible again (unmapped guest pages).
    pub fn unmap(&self, address: u32, bytes: usize) {
        self.replace(address, bytes, None);
    }

    /// Write protection of a mapped range.
    pub fn protect(&self, address: u32, bytes: usize, writable: bool) {
        self.protect_mode(
            address,
            bytes,
            if writable {
                Protection::ReadWrite
            } else {
                Protection::Read
            },
        );
    }
}

/// Faults at one access after which it branches to its slow path for good (`FaultSites::hot`):
/// an access that keeps faulting (GPU registers, a page a GPU wait watches) pays a helper call
/// instead of a signal each time
const HOT_FAULTS: u32 = 8;
/// Accesses waiting to be patched, at most (more wait for the next faults)
const PENDING: usize = 64;
const PENDING_EMPTY: usize = usize::MAX;

/// Segmented storage for lock-free concurrent reads from SIGSEGV handlers while the compiler
/// appends new sites: 512 × 4096 = 2,097,152 sites per list, zero reallocations.
const CHUNK_SHIFT: usize = 12;
const CHUNK_SIZE: usize = 1 << CHUNK_SHIFT;
const CHUNK_MASK: usize = CHUNK_SIZE - 1;
const MAX_CHUNKS: usize = 512;
/// A pending hot access: its list in the bits from here up, its index below
const PENDING_LIST_SHIFT: u32 = 32;

struct FaultChunk {
    sites: std::cell::UnsafeCell<[(usize, usize); CHUNK_SIZE]>,
    faults: [std::sync::atomic::AtomicU32; CHUNK_SIZE],
}

impl FaultChunk {
    fn new_boxed() -> *mut Self {
        let chunk = Box::new(Self {
            sites: std::cell::UnsafeCell::new([(0, 0); CHUNK_SIZE]),
            faults: std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(0)),
        });
        Box::into_raw(chunk)
    }
}

/// The sites of one part of the code memory, ascending by access address
struct SiteList {
    chunks: Box<[std::sync::atomic::AtomicPtr<FaultChunk>]>,
    len: std::sync::atomic::AtomicUsize,
}

impl SiteList {
    fn new() -> Self {
        Self {
            chunks: (0..MAX_CHUNKS)
                .map(|_| std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()))
                .collect(),
            len: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[inline]
    fn site_at(&self, index: usize) -> (usize, usize) {
        let ptr = self.chunks[index >> CHUNK_SHIFT].load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: `index < len` was observed with `Acquire`, so this chunk and slot are
        // initialized and stay unchanged until the list is cleared (`clear_part`: only when no
        // thread runs the code of its part) or dropped.
        unsafe { (*(*ptr).sites.get())[index & CHUNK_MASK] }
    }

    #[inline]
    fn fault_counter_at(&self, index: usize) -> &std::sync::atomic::AtomicU32 {
        let ptr = self.chunks[index >> CHUNK_SHIFT].load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: as in `site_at`.
        unsafe { &(*ptr).faults[index & CHUNK_MASK] }
    }
}

impl Drop for SiteList {
    fn drop(&mut self) {
        for slot in self.chunks.iter() {
            let ptr = slot.load(std::sync::atomic::Ordering::Relaxed);
            if !ptr.is_null() {
                // SAFETY: allocated with `Box::into_raw` in `FaultChunk::new_boxed`
                unsafe { drop(Box::from_raw(ptr)) };
            }
        }
    }
}

/// Where generated code may fault on purpose and where it goes on: host addresses of fastmem
/// accesses and of their slow paths. One list per part of the code memory (`parts`; one part
/// for a memory filled from its start and cleared whole), each in the order blocks were
/// appended to its part (ascending), cleared with its part.
///
/// Lock-free and async-signal-safe for concurrent readers (SIGSEGV handlers on worker threads)
/// while a single writer (the compiler thread) appends new entries with `Release` ordering.
pub struct FaultSites {
    lists: Box<[SiteList]>,
    /// The code memory's start and the bytes of one part: an access's part
    base: usize,
    part_bytes: usize,
    pending: [std::sync::atomic::AtomicUsize; PENDING],
    pending_head: std::sync::atomic::AtomicUsize,
    pending_any: std::sync::atomic::AtomicBool,
    history: Option<Box<patches::History>>,
}

// SAFETY: chunks are append-only and never reallocated; readers only inspect indices `< len`
// after an `Acquire` load of `len`, and `faults` / `pending` use atomics.
unsafe impl Send for FaultSites {}
unsafe impl Sync for FaultSites {}

impl Default for FaultSites {
    /// One list for all code
    fn default() -> Self {
        Self::parts(0, usize::MAX, 1)
    }
}

impl FaultSites {
    /// One list per part of `part_bytes` from `base` on
    pub fn parts(base: usize, part_bytes: usize, parts: usize) -> Self {
        Self {
            lists: (0..parts.max(1)).map(|_| SiteList::new()).collect(),
            base,
            part_bytes: part_bytes.max(1),
            pending: std::array::from_fn(|_| std::sync::atomic::AtomicUsize::new(PENDING_EMPTY)),
            pending_head: std::sync::atomic::AtomicUsize::new(0),
            pending_any: std::sync::atomic::AtomicBool::new(false),
            history: patches::enabled().then(Default::default),
        }
    }

    /// The list of the part holding host address `address`
    #[inline]
    fn list_of(&self, address: usize) -> Option<(usize, &SiteList)> {
        let part = address.checked_sub(self.base)? / self.part_bytes;
        self.lists.get(part).map(|list| (part, list))
    }

    /// Appends one site. Must be called by a single writer (exclusive or single compiler thread).
    pub fn add(&self, access: usize, resume: usize) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        let Some((_, list)) = self.list_of(access) else {
            return;
        };
        let index = list.len.load(Relaxed);
        let chunk_idx = index >> CHUNK_SHIFT;
        if chunk_idx >= MAX_CHUNKS {
            return;
        }
        debug_assert!(index == 0 || list.site_at(index - 1).0 < access);
        let mut ptr = list.chunks[chunk_idx].load(Acquire);
        if ptr.is_null() {
            ptr = FaultChunk::new_boxed();
            list.chunks[chunk_idx].store(ptr, Release);
        }
        // SAFETY: single writer owns every index `>= len`; readers only access `< len`.
        unsafe {
            (*(*ptr).sites.get())[index & CHUNK_MASK] = (access, resume);
            (*ptr).faults[index & CHUNK_MASK].store(0, Relaxed);
        }
        list.len.store(index + 1, Release);
    }

    /// Resets all sites (single-threaded flush only, when no thread is executing this arena).
    pub fn clear(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        for list in self.lists.iter() {
            list.len.store(0, Relaxed);
        }
        for slot in &self.pending {
            slot.store(PENDING_EMPTY, Relaxed);
        }
        if let Some(history) = &mut self.history {
            history.pending.get_mut().unwrap().clear();
        }
        self.pending_head.store(0, Relaxed);
        self.pending_any.store(false, Relaxed);
    }

    /// Forgets the sites of part `part` and its accesses waiting to be patched: the part is
    /// about to be filled again. The single writer only, once no thread runs that part's code
    /// (no fault there can read the list or list an access)
    pub fn clear_part(&self, part: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        let Some(list) = self.lists.get(part) else {
            return;
        };
        list.len.store(0, Release);
        if let Some(history) = &self.history {
            history
                .pending
                .lock()
                .unwrap()
                .retain(|entry, _| *entry >> PENDING_LIST_SHIFT != part);
        }
        for slot in &self.pending {
            let index = slot.load(Acquire);
            if index != PENDING_EMPTY && index >> PENDING_LIST_SHIFT == part {
                let _ = slot.compare_exchange(index, PENDING_EMPTY, AcqRel, Acquire);
            }
        }
    }

    /// Looks up the slow-path resume address and opaque site entry for a fault at host `pc`.
    /// Does NOT increment the hot-fault counter: transient faults (watched RAM pages opened back
    /// to RW or GPU-read pages materialized) must not permanently degrade the access into a slow
    /// path. Callers invoke `record_persistent_fault` only when the access remains faulting.
    pub fn resume(&self, pc: usize) -> Option<(usize, usize)> {
        use std::sync::atomic::Ordering::Acquire;
        let (part, list) = self.list_of(pc)?;
        let len = list.len.load(Acquire);
        if len == 0 {
            return None;
        }
        let mut low = 0usize;
        let mut high = len;
        while low < high {
            let mid = low + (high - low) / 2;
            let (access, resume) = list.site_at(mid);
            if access < pc {
                low = mid + 1;
            } else if access > pc {
                high = mid;
            } else {
                return Some((resume, (part << PENDING_LIST_SHIFT) | mid));
            }
        }
        None
    }

    /// Counts a persistent fault (e.g. MMIO, GPU wait, unmapped or code page that stays protected
    /// after the slow path finishes) against `entry`, queueing it for direct slow-path patching
    /// once it reaches `HOT_FAULTS`.
    pub fn record_persistent_fault(&self, entry: usize) {
        self.record_with(entry, None);
    }

    fn record_with(&self, entry: usize, sample: Option<patches::Sample>) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        let part = entry >> PENDING_LIST_SHIFT;
        let mid = entry & ((1 << PENDING_LIST_SHIFT) - 1);
        let Some(list) = self.lists.get(part) else {
            return;
        };
        if mid >= list.len.load(Acquire) {
            return;
        }
        let counter = list.fault_counter_at(mid);
        // A diagnostic history must follow the counter order on all workers.
        // Release it before publishing the queue slot to the compiler.
        let count = {
            let mut history = self.history.as_ref().map(|h| h.pending.lock().unwrap());
            let count = counter.fetch_add(1, Relaxed) + 1;
            if count <= HOT_FAULTS {
                if let (Some(history), Some(sample)) = (&mut history, sample) {
                    let row = history.entry(entry).or_default();
                    if count == 1 {
                        row.clear();
                    }
                    row.push(sample);
                }
            }
            count
        };
        if count == HOT_FAULTS {
            let slot = self.pending_head.fetch_add(1, Relaxed) % PENDING;
            if self.pending[slot]
                .compare_exchange(PENDING_EMPTY, entry, Release, Relaxed)
                .is_ok()
            {
                self.pending_any.store(true, Release);
            } else {
                // Full: counted again from the start, listed by a later fault
                counter.store(0, Relaxed);
            }
        }
    }

    /// The accesses that became hot since the last call: (access, slow path) host addresses.
    /// Safe to call concurrently with worker SIGSEGV handlers.
    pub fn take_hot(&self) -> Vec<(usize, usize)> {
        use std::sync::atomic::Ordering::AcqRel;
        if !self.pending_any.swap(false, AcqRel) {
            return Vec::new();
        }
        let mut out = Vec::new();
        for slot in &self.pending {
            let entry = slot.swap(PENDING_EMPTY, AcqRel);
            if entry != PENDING_EMPTY {
                if let Some(history) = &self.history {
                    history.take(entry);
                }
                let list = &self.lists[entry >> PENDING_LIST_SHIFT];
                out.push(list.site_at(entry & ((1 << PENDING_LIST_SHIFT) - 1)));
            }
        }
        out
    }

    pub fn has_hot(&self) -> bool {
        self.pending_any.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// Faults of generated code sent to slow paths (statistics)
static FAULTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The same by the guest address's top 4 bits (statistics: windows, MMIO, image)
static FAULTS_BY_REGION: [std::sync::atomic::AtomicU64; 16] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// Faults of generated code sent to slow paths so far
pub fn faults() -> u64 {
    FAULTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Faults by the guest address's top 4 bits
pub fn faults_by_region() -> [u64; 16] {
    std::array::from_fn(|index| FAULTS_BY_REGION[index].load(std::sync::atomic::Ordering::Relaxed))
}

/// Details of a fastmem fault routed to its slow path on this thread.
#[derive(Clone, Copy)]
pub struct FaultInfo {
    /// Timestamp (`monotonic_nanos`) when the signal handler was entered.
    pub entered: u64,
    /// Faulting guest address.
    pub guest: u32,
    /// Opaque site entry returned by `FaultSites::resume` for `record_persistent_fault`.
    pub site: usize,
}

/// A signal and its slow path must use the same code arena and memory window.
/// The stack owns both the borrows and the pending fault across nested JIT calls.
struct FaultFrame<'a> {
    sites: &'a FaultSites,
    base: usize,
    last: std::cell::Cell<Option<FaultInfo>>,
}

thread_local! {
    // Publish a single pointer so the handler never sees half of a frame.
    static ACTIVE: AtomicPtr<()> = const { AtomicPtr::new(std::ptr::null_mut()) };
}

#[inline]
pub(crate) fn with_fault_frame<T>(sites: &FaultSites, base: *mut u8, run: impl FnOnce() -> T) -> T {
    struct Restore<'a>(&'a AtomicPtr<()>, *mut ());
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            self.0.store(self.1, Ordering::Release);
        }
    }

    let frame = FaultFrame {
        sites,
        base: base as usize,
        last: std::cell::Cell::new(None),
    };
    ACTIVE.with(|active| {
        // Only this thread writes ACTIVE. Restore the outer frame before this one expires.
        let previous = active.load(Ordering::Relaxed);
        let next = if frame.base == 0 {
            if previous.is_null() {
                return run();
            }
            std::ptr::null_mut()
        } else {
            std::ptr::from_ref(&frame).cast_mut().cast()
        };
        let _restore = Restore(active, previous);
        active.store(next, Ordering::Release);
        run()
    })
}

#[inline]
fn with_active<T>(read: impl FnOnce(&FaultFrame<'_>) -> T) -> Option<T> {
    ACTIVE.with(|active| {
        let ptr = active.load(Ordering::Acquire).cast::<FaultFrame<'_>>();
        // SAFETY: only with_fault_frame publishes a pointer, on this thread, for
        // the duration of its call. The borrow cannot escape the callback.
        unsafe { ptr.as_ref() }.map(read)
    })
}

/// Match only an access in this frame's code and reserved window (including the
/// guard page for an access crossing the end of the guest address space).
#[cfg(any(
    test,
    all(
        target_arch = "aarch64",
        any(target_os = "android", target_os = "linux")
    )
))]
fn route_fault(pc: usize, address: usize, entered: u64) -> Option<(usize, u32)> {
    with_active(|frame| {
        let offset = address.wrapping_sub(frame.base);
        if offset >= SPAN {
            return None;
        }
        let (resume, site) = frame.sites.resume(pc)?;
        let guest = offset as u32;
        frame.last.set(Some(FaultInfo {
            entered,
            guest,
            site,
        }));
        Some((resume, guest))
    })?
}

/// This frame's last fault sent to a slow path, once.
pub fn take_last_fault() -> Option<FaultInfo> {
    with_active(|frame| frame.last.take())?
}

#[cfg(test)]
pub(crate) fn active_sites() -> *const FaultSites {
    with_active(|frame| std::ptr::from_ref(frame.sites)).unwrap_or(std::ptr::null())
}

#[test]
fn fault_frames_isolate_pending_faults_and_reject_foreign_addresses() {
    const PC: usize = 0x100;
    const RESUME: usize = 0x120;
    const BASE: usize = 0x10_0000;
    let sites = FaultSites::default();
    sites.add(PC, RESUME);
    assert_eq!(route_fault(PC, BASE, 0), None);
    with_fault_frame(&sites, BASE as *mut u8, || {
        assert_eq!(route_fault(PC, BASE - 1, 0), None);
        assert_eq!(route_fault(PC, BASE + SPAN, 0), None);
        assert_eq!(route_fault(PC + 4, BASE, 0), None);
        assert!(take_last_fault().is_none());
        assert_eq!(route_fault(PC, BASE + 8, 1), Some((RESUME, 8)));
        with_fault_frame(&sites, std::ptr::null_mut(), || {
            assert_eq!(route_fault(PC, BASE, 0), None);
            assert!(take_last_fault().is_none());
        });
        with_fault_frame(&sites, (BASE + SPAN) as *mut u8, || {
            assert!(take_last_fault().is_none());
            assert_eq!(route_fault(PC, BASE + SPAN, 2), Some((RESUME, 0)));
        });
        let outer = take_last_fault().unwrap();
        assert_eq!((outer.guest, outer.entered), (8, 1));
        assert!(take_last_fault().is_none());
    });
    assert_eq!(route_fault(PC, BASE, 0), None);
}
