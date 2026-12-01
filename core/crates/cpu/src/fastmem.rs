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
        #[cfg(any(target_os = "linux", target_os = "android"))]
        // SAFETY: inside our reservation
        unsafe {
            let protection = if writable {
                libc::PROT_READ | libc::PROT_WRITE
            } else {
                libc::PROT_READ
            };
            libc::mprotect(
                self.base.add(address as usize).cast::<c_void>(),
                bytes,
                protection,
            );
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let _ = (address, bytes, writable);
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

/// Where generated code may fault on purpose and where it goes on: host addresses of fastmem
/// accesses and of their slow paths, in the order blocks were appended (ascending, as the code
/// memory fills from its start; cleared with it). The signal handler counts faults per access
/// and lists the hot ones; the JIT patches them outside generated code (`take_hot`).
pub struct FaultSites {
    sites: Vec<(usize, usize)>,
    faults: Vec<std::sync::atomic::AtomicU32>,
    pending: [std::sync::atomic::AtomicUsize; PENDING],
    pending_count: std::sync::atomic::AtomicUsize,
}

impl Default for FaultSites {
    fn default() -> Self {
        Self {
            sites: Vec::new(),
            faults: Vec::new(),
            pending: std::array::from_fn(|_| Default::default()),
            pending_count: Default::default(),
        }
    }
}

impl FaultSites {
    pub fn add(&mut self, access: usize, resume: usize) {
        debug_assert!(self.sites.last().is_none_or(|last| last.0 < access));
        self.sites.push((access, resume));
        self.faults.push(Default::default());
    }

    pub fn clear(&mut self) {
        self.sites.clear();
        self.faults.clear();
        self.pending_count
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// The slow path of the access at host address `pc` (the signal handler: counts the fault)
    pub fn resume(&self, pc: usize) -> Option<usize> {
        use std::sync::atomic::Ordering::Relaxed;
        let index = self.sites.binary_search_by_key(&pc, |site| site.0).ok()?;
        if self.faults[index].fetch_add(1, Relaxed) + 1 == HOT_FAULTS {
            let count = self.pending_count.load(Relaxed);
            if count < PENDING {
                self.pending[count].store(index, Relaxed);
                self.pending_count.store(count + 1, Relaxed);
            } else {
                // Full: counted again from the start, listed by a later fault
                self.faults[index].store(0, Relaxed);
            }
        }
        Some(self.sites[index].1)
    }

    /// The accesses that became hot since the last call: (access, slow path) host addresses.
    /// Called on the thread that runs the code, outside it (no fault can interleave).
    pub fn take_hot(&self) -> Vec<(usize, usize)> {
        use std::sync::atomic::Ordering::Relaxed;
        let count = self.pending_count.swap(0, Relaxed);
        (0..count)
            .map(|slot| self.sites[self.pending[slot].load(Relaxed)])
            .collect()
    }

    pub fn has_hot(&self) -> bool {
        self.pending_count
            .load(std::sync::atomic::Ordering::Relaxed)
            != 0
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
            let context = &mut *context.cast::<libc::ucontext_t>();
            let pc = context.uc_mcontext.pc as usize;
            let sites = ACTIVE_SITES.with(|active| active.get());
            if !sites.is_null() {
                if let Some(resume) = (*sites).resume(pc) {
                    context.uc_mcontext.pc = resume as u64;
                    FAULTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let guest = (context.uc_mcontext.fault_address as usize)
                        .wrapping_sub(BASE.load(std::sync::atomic::Ordering::Relaxed));
                    FAULTS_BY_REGION[(guest >> 28) & 15]
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
