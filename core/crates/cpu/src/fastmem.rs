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

#![cfg_attr(
    not(any(target_os = "linux", target_os = "android")),
    allow(dead_code, unused_imports)
)]

use std::ffi::c_void;

/// Host page size fastmem works with
pub const HOST_PAGE: usize = 4096;
/// The reservation: every 32-bit effective address plus one PROT_NONE guard page so a
/// multi-byte access near 0xFFFF_FFFF faults cleanly into the slow path instead of crossing
/// past the 4 GiB reservation into unrelated host memory.
const SPAN: usize = (1 << 32) + HOST_PAGE;

pub struct Fastmem {
    /// The reservation's start: guest address `a` is at `base + a`
    base: *mut u8,
    /// The physical memory object and its own mapping (the system's view)
    fd: i32,
    physical: *mut u8,
    physical_size: usize,
}

// SAFETY: the mappings are process-wide; mmap/mprotect are thread-safe and the pointers are
// only used to compute addresses for them
unsafe impl Send for Fastmem {}
unsafe impl Sync for Fastmem {}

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

impl Fastmem {
    /// The physical memory object of `physical_size` bytes and the reservation, when the host
    /// supports fastmem (and it is not turned off).
    pub fn new(physical_size: usize) -> Option<Self> {
        if std::env::var("FREY_FASTMEM").as_deref() == Ok("0") {
            return None;
        }
        Self::create(physical_size)
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn create(physical_size: usize) -> Option<Self> {
        // SAFETY: plain system calls; every result is checked and cleaned up on failure
        unsafe {
            if libc::sysconf(libc::_SC_PAGESIZE) as usize != HOST_PAGE {
                return None;
            }
            let name = c"frey-physical";
            let fd = libc::syscall(libc::SYS_memfd_create, name.as_ptr(), libc::MFD_CLOEXEC) as i32;
            if fd < 0 {
                return None;
            }
            if libc::ftruncate(fd, physical_size as libc::off_t) != 0 {
                libc::close(fd);
                return None;
            }
            let physical = libc::mmap(
                std::ptr::null_mut(),
                physical_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            if physical == libc::MAP_FAILED {
                libc::close(fd);
                return None;
            }
            let base = libc::mmap(
                std::ptr::null_mut(),
                SPAN,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            );
            if base == libc::MAP_FAILED {
                libc::munmap(physical, physical_size);
                libc::close(fd);
                return None;
            }
            install_handler();
            BASE.store(base as usize, std::sync::atomic::Ordering::Relaxed);
            Some(Self {
                base: base.cast(),
                fd,
                physical: physical.cast(),
                physical_size,
            })
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn create(_physical_size: usize) -> Option<Self> {
        None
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
        #[cfg(any(target_os = "linux", target_os = "android"))]
        // SAFETY: inside our reservation (MAP_FIXED replaces what was there)
        unsafe {
            debug_assert!(offset + bytes <= self.physical_size);
            let protection = if writable {
                libc::PROT_READ | libc::PROT_WRITE
            } else {
                libc::PROT_READ
            };
            libc::mmap(
                self.base.add(address as usize).cast::<c_void>(),
                bytes,
                protection,
                libc::MAP_SHARED | libc::MAP_FIXED,
                self.fd,
                offset as libc::off_t,
            );
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let _ = (address, offset, bytes, writable);
    }

    /// Makes `bytes` at `address` inaccessible again (unmapped guest pages).
    pub fn unmap(&self, address: u32, bytes: usize) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        // SAFETY: inside our reservation
        unsafe {
            libc::mmap(
                self.base.add(address as usize).cast::<c_void>(),
                bytes,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED,
                -1,
                0,
            );
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let _ = (address, bytes);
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

    /// Sets host memory protection (`PROT_NONE`, `PROT_READ`, or `PROT_READ | PROT_WRITE`) on
    /// a mapped fastmem range.
    pub fn protect_mode(&self, address: u32, bytes: usize, mode: Protection) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        // SAFETY: inside our reservation
        unsafe {
            let protection = match mode {
                Protection::None => libc::PROT_NONE,
                Protection::Read => libc::PROT_READ,
                Protection::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
            };
            libc::mprotect(
                self.base.add(address as usize).cast::<c_void>(),
                bytes,
                protection,
            );
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let _ = (address, bytes, mode);
    }
}

impl Drop for Fastmem {
    fn drop(&mut self) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        // SAFETY: our mappings and descriptor
        unsafe {
            libc::munmap(self.base.cast(), SPAN);
            libc::munmap(self.physical.cast(), self.physical_size);
            libc::close(self.fd);
        }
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
        if counter.fetch_add(1, Relaxed) + 1 == HOT_FAULTS {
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
/// The base, for the fault address's guest address (statistics)
static BASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Faults of generated code sent to slow paths so far
pub fn faults() -> u64 {
    FAULTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Faults by the guest address's top 4 bits
pub fn faults_by_region() -> [u64; 16] {
    std::array::from_fn(|index| FAULTS_BY_REGION[index].load(std::sync::atomic::Ordering::Relaxed))
}

thread_local! {
    /// The fault sites of the generated code this thread runs (`set_active_sites`)
    static ACTIVE_SITES: std::cell::Cell<*const FaultSites> = const { std::cell::Cell::new(std::ptr::null()) };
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

thread_local! {
    /// This thread's last fault sent to a slow path, until taken (`take_last_fault`).
    static LAST_FAULT: std::cell::Cell<Option<FaultInfo>> = const { std::cell::Cell::new(None) };
}

/// The monotonic clock the handler stamps faults with, in nanoseconds
pub fn monotonic_nanos() -> u64 {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    // SAFETY: a plain clock read into a local (async-signal-safe)
    unsafe {
        let mut time: libc::timespec = std::mem::zeroed();
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut time);
        time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    0
}

/// This thread's last fault sent to a slow path, once.
pub fn take_last_fault() -> Option<FaultInfo> {
    LAST_FAULT.with(|last| last.take())
}

/// Records a persistent fault against the currently active `FaultSites` on this thread.
pub fn record_persistent_fault(site: usize) {
    let sites = ACTIVE_SITES.with(|active| active.get());
    if !sites.is_null() {
        // SAFETY: `ACTIVE_SITES` points to the live `FaultSites` for this thread's active JIT run.
        unsafe { (*sites).record_persistent_fault(site) };
    }
}

/// The fault sites the signal handler consults on this thread (the JIT sets them as it runs).
pub fn set_active_sites(sites: *const FaultSites) {
    ACTIVE_SITES.with(|active| active.set(sites));
}

#[cfg(any(target_os = "linux", target_os = "android"))]
static PREVIOUS: std::sync::OnceLock<[libc::sigaction; 2]> = std::sync::OnceLock::new();

/// Installs the SIGSEGV/SIGBUS handler once, keeping the previous ones to chain to.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn install_handler() {
    PREVIOUS.get_or_init(|| {
        // SAFETY: a handler installed the documented way; the previous ones kept to chain
        unsafe {
            let mut previous: [libc::sigaction; 2] = std::mem::zeroed();
            for (index, signal) in [libc::SIGSEGV, libc::SIGBUS].into_iter().enumerate() {
                let mut action: libc::sigaction = std::mem::zeroed();
                action.sa_sigaction = handler as *const () as usize;
                action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                libc::sigemptyset(&mut action.sa_mask);
                libc::sigaction(signal, &action, &mut previous[index]);
            }
            previous
        }
    });
}

/// A fault at a recorded access of generated code resumes at its slow path; anything else goes
/// to the handler that was there before (or the default action).
#[cfg(any(target_os = "linux", target_os = "android"))]
extern "C" fn handler(signal: i32, info: *mut libc::siginfo_t, context: *mut c_void) {
    // SAFETY: the kernel's signal frame; only reads of our own table and the pc are done
    unsafe {
        #[cfg(target_arch = "aarch64")]
        {
            let entered = monotonic_nanos();
            let context = &mut *context.cast::<libc::ucontext_t>();
            let pc = context.uc_mcontext.pc as usize;
            let sites = ACTIVE_SITES.with(|active| active.get());
            if !sites.is_null() {
                if let Some((resume, site)) = (*sites).resume(pc) {
                    context.uc_mcontext.pc = resume as u64;
                    FAULTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let guest = (context.uc_mcontext.fault_address as usize)
                        .wrapping_sub(BASE.load(std::sync::atomic::Ordering::Relaxed));
                    FAULTS_BY_REGION[(guest >> 28) & 15]
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    LAST_FAULT.with(|last| {
                        last.set(Some(FaultInfo {
                            entered,
                            guest: guest as u32,
                            site,
                        }))
                    });
                    return;
                }
            }
        }
        let index = if signal == libc::SIGBUS { 1 } else { 0 };
        let Some(previous) = PREVIOUS.get() else {
            return;
        };
        let previous = &previous[index];
        if previous.sa_flags & libc::SA_SIGINFO != 0 && previous.sa_sigaction > 1 {
            let chained: extern "C" fn(i32, *mut libc::siginfo_t, *mut c_void) =
                std::mem::transmute(previous.sa_sigaction);
            chained(signal, info, context);
        } else if previous.sa_sigaction > 1 {
            let chained: extern "C" fn(i32) = std::mem::transmute(previous.sa_sigaction);
            chained(signal);
        } else {
            // Default action: restore it and return, so the fault repeats and terminates
            libc::signal(signal, libc::SIG_DFL);
        }
    }
}
