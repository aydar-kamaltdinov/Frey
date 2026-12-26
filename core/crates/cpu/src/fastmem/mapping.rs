// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Linux and Android share the same mmap, memfd and signal ABI for Fastmem.
use super::dma_views::{Layout, View};
use super::{Fastmem, Protection, HOST_PAGE};
#[cfg(target_arch = "aarch64")]
use super::{FaultInfo, ACTIVE_SITES, FAULTS, FAULTS_BY_REGION, LAST_FAULT};
use std::ffi::c_void;
use std::os::fd::{AsRawFd, FromRawFd};
use std::sync::Mutex;

/// The reservation: every 32-bit effective address plus one PROT_NONE guard page so a
/// multi-byte access near 0xFFFF_FFFF faults cleanly into the slow path instead of crossing
/// past the 4 GiB reservation into unrelated host memory.
const SPAN: usize = (1 << 32) + HOST_PAGE;

pub(super) struct Backing {
    file: std::fs::File,
    dma: Option<DmaViews>,
}

impl Backing {
    pub(super) fn active(&self) -> bool {
        self.dma.as_ref().is_none_or(DmaViews::active)
    }

    fn anonymous(size: usize) -> Option<Self> {
        // SAFETY: Linux returns a new file descriptor owned by this process.
        let fd = unsafe {
            libc::syscall(
                libc::SYS_memfd_create,
                c"frey-physical".as_ptr(),
                libc::MFD_CLOEXEC,
            )
        };
        if fd < 0 {
            return None;
        }
        // SAFETY: the successful call above transferred sole ownership.
        let file = unsafe { std::fs::File::from_raw_fd(fd as i32) };
        file.set_len(size as u64).ok()?;
        Some(Self { file, dma: None })
    }
}

impl Fastmem {
    pub(super) fn create(physical_size: usize, shared: Option<std::fs::File>) -> Option<Self> {
        if std::env::var("FREY_FASTMEM").as_deref() == Ok("0") {
            return None;
        }
        // SAFETY: sysconf only queries the host page size.
        if unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize != HOST_PAGE {
            return None;
        }
        let backing = match shared {
            Some(file) => Backing {
                file,
                dma: Some(DmaViews::new()?),
            },
            None => Backing::anonymous(physical_size)?,
        };
        // SAFETY: the backing file covers physical_size bytes and outlives both mappings.
        unsafe {
            let physical = libc::mmap(
                std::ptr::null_mut(),
                physical_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                backing.file.as_raw_fd(),
                0,
            );
            if physical == libc::MAP_FAILED {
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
                return None;
            }
            install_handler();
            BASE.store(base as usize, std::sync::atomic::Ordering::Relaxed);
            Some(Self {
                base: base.cast(),
                backing,
                physical: physical.cast(),
                physical_size,
            })
        }
    }

    pub(super) fn replace(&self, address: u32, bytes: usize, view: Option<(usize, bool)>) {
        let (offset, protection, flags, fd) = match view {
            Some((offset, writable)) => (
                offset,
                if writable {
                    libc::PROT_READ | libc::PROT_WRITE
                } else {
                    libc::PROT_READ
                },
                libc::MAP_SHARED,
                self.backing.file.as_raw_fd(),
            ),
            None => (
                0,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
            ),
        };
        let start = address as usize;
        // SAFETY: only replaces aliases inside our reservation.
        let apply = || unsafe {
            libc::mmap(
                self.base.add(start).cast(),
                bytes,
                protection,
                flags | libc::MAP_FIXED,
                fd,
                offset as libc::off_t,
            ) != libc::MAP_FAILED
        };
        if let Some(dma) = &self.backing.dma {
            return dma.change(self, |layout| {
                if !apply() {
                    return false;
                }
                layout.map(
                    start..start + bytes,
                    view.map(|_| View {
                        delta: offset as i64 - start as i64,
                        protection,
                    }),
                );
                true
            });
        }
        apply();
    }

    /// Sets host memory protection (`PROT_NONE`, `PROT_READ`, or `PROT_READ | PROT_WRITE`) on
    /// a mapped fastmem range.
    pub fn protect_mode(&self, address: u32, bytes: usize, mode: Protection) {
        // SAFETY: inside our reservation
        unsafe {
            let protection = match mode {
                Protection::None => libc::PROT_NONE,
                Protection::Read => libc::PROT_READ,
                Protection::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
            };
            let start = address as usize;
            let apply =
                || libc::mprotect(self.base.add(start).cast::<c_void>(), bytes, protection) == 0;
            if let Some(dma) = &self.backing.dma {
                return dma.change(self, |layout| {
                    if !apply() {
                        return false;
                    }
                    layout.protect(start..start + bytes, protection);
                    true
                });
            }
            apply();
        }
    }
}

impl Drop for Fastmem {
    fn drop(&mut self) {
        // SAFETY: our mappings and descriptor
        unsafe {
            libc::munmap(self.base.cast(), SPAN);
            libc::munmap(self.physical.cast(), self.physical_size);
        }
    }
}

/// The monotonic clock the handler stamps faults with, in nanoseconds
pub fn monotonic_nanos() -> u64 {
    // SAFETY: a plain clock read into a local (async-signal-safe)
    unsafe {
        let mut time: libc::timespec = std::mem::zeroed();
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut time);
        time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
    }
}

/// The base, for the fault address's guest address (statistics)
static BASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PREVIOUS: std::sync::OnceLock<[libc::sigaction; 2]> = std::sync::OnceLock::new();

/// Installs the SIGSEGV/SIGBUS handler once, keeping the previous ones to chain to.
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

// Limit both the search and the cost of faulting pages back in after a merge.
const SCAN: usize = 32;
const MAX_REMAP: usize = 1 << 20;
const WINDOW: usize = 1 << 32;

struct DmaViews {
    layout: Mutex<Option<Layout>>,
    budget: usize,
}

impl DmaViews {
    fn new() -> Option<Self> {
        let limit: usize = std::fs::read_to_string("/proc/sys/vm/max_map_count")
            .ok()?
            .trim()
            .parse()
            .ok()?;
        let used = std::fs::read_to_string("/proc/self/maps")
            .ok()?
            .lines()
            .count();
        // Start joining at one eighth of the available slots. Keep at least
        // half available for the application, driver and concurrent allocations.
        let budget = limit.checked_sub(used)? / 8;
        (budget > SCAN).then(|| Self {
            layout: Mutex::new(Some(Layout::new(WINDOW))),
            budget,
        })
    }

    fn active(&self) -> bool {
        self.layout.lock().unwrap().is_some()
    }

    fn change(&self, memory: &Fastmem, operation: impl FnOnce(&mut Layout) -> bool) {
        let mut active = self.layout.lock().unwrap();
        let Some(layout) = active.as_mut() else {
            return;
        };
        if operation(layout) && self.maintain(memory, layout) {
            return;
        }
        // A failed protection change must never let a compiled store skip a
        // watch. Keep the reservation but send accesses to the JIT slow path.
        // SAFETY: this replaces only our own aliases. The physical mapping stays live.
        let blocked = unsafe {
            libc::mmap(
                memory.base.cast(),
                WINDOW,
                libc::PROT_NONE,
                libc::MAP_FIXED | libc::MAP_ANONYMOUS | libc::MAP_PRIVATE | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        assert_ne!(
            blocked,
            libc::MAP_FAILED,
            "cannot protect the fastmem reservation"
        );
        eprintln!(
            "DMA-BUF views unavailable after {} pieces, using slow accesses",
            layout.count()
        );
        *active = None;
    }

    fn maintain(&self, memory: &Fastmem, layout: &mut Layout) -> bool {
        if layout.count() <= self.budget {
            return true;
        }
        if let Some((range, view)) = layout.next_join(SCAN, MAX_REMAP) {
            let offset = range.start as i64 + view.delta;
            // SAFETY: the layout lock covers all mapping changes. Every byte in
            // this run already maps the same physical byte with these rights.
            let mapped = unsafe {
                libc::mmap(
                    memory.base.add(range.start).cast(),
                    range.len(),
                    view.protection,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    memory.backing.file.as_raw_fd(),
                    offset,
                )
            };
            if mapped == libc::MAP_FAILED {
                return false;
            }
            layout.map(range, Some(view));
        }
        layout.count() < self.budget * 4
    }
}
