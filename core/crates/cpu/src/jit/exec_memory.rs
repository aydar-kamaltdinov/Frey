//! Memory for generated code: written by the JIT, then executed, never writable and
//! executable at the same address at once.
//! - macOS on Apple silicon: one `MAP_JIT` mapping; the calling thread switches it between
//!   writable and executable with `pthread_jit_write_protect_np`.
//! - Linux / Android: one shared memory file mapped twice, a writable view the JIT fills and
//!   an executable view at another address that runs (no system call per block). Where that
//!   is not allowed, one private mapping whose pages are made writable for an update and
//!   executable again after (`mprotect`).
//!
//! After writing, the instruction cache is synchronized for the written range.

use std::ptr::NonNull;

/// Bytes reserved for generated code; blocks are appended until it is full, then all are
/// dropped and translation starts over.
pub const CODE_CAPACITY: usize = 64 << 20;

#[cfg(target_os = "macos")]
extern "C" {
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *mut libc::c_void, length: libc::size_t);
}

/// Makes freshly written code visible to instruction fetch (ARM ARM D7.5.9 "Data and
/// instruction cache maintenance"): clean the data cache lines to the point of
/// unification, invalidate the instruction cache lines, then synchronize. Line sizes come
/// from CTR_EL0. Done on the executable view's addresses.
#[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
fn clear_instruction_cache(start: *const u8, bytes: usize) {
    use std::arch::asm;
    let ctr: u64;
    // SAFETY: reading CTR_EL0 is allowed at EL0 on Linux/Android
    unsafe { asm!("mrs {}, ctr_el0", out(reg) ctr) };
    let data_line = 4usize << ((ctr >> 16) & 0xf);
    let instruction_line = 4usize << (ctr & 0xf);
    let (begin, end) = (start as usize, start as usize + bytes);
    // SAFETY: cache maintenance by address on our own mapped code
    unsafe {
        let mut line = begin & !(data_line - 1);
        while line < end {
            asm!("dc cvau, {}", in(reg) line);
            line += data_line;
        }
        asm!("dsb ish");
        let mut line = begin & !(instruction_line - 1);
        while line < end {
            asm!("ic ivau, {}", in(reg) line);
            line += instruction_line;
        }
        asm!("dsb ish", "isb");
    }
}

/// Other hosts have no JIT; nothing to synchronize.
#[cfg(all(not(target_os = "macos"), not(target_arch = "aarch64")))]
fn clear_instruction_cache(_start: *const u8, _bytes: usize) {}

/// How the code is made writable (each host builds only its own variants).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum Mode {
    /// macOS MAP_JIT, switched per thread.
    MapJit,
    /// Two views of shared memory: `write` is writable, `base` executable.
    DualView,
    /// One mapping, mprotect around each update (mprotect granularity `page`).
    Protect { page: usize },
}

pub struct ExecMemory {
    /// Where code runs.
    base: NonNull<u8>,
    /// Where code is written (the same as `base` except with two views).
    write: NonNull<u8>,
    capacity: usize,
    used: usize,
    mode: Mode,
}

/// A fresh anonymous mapping, or None.
fn map(
    protection: libc::c_int,
    flags: libc::c_int,
    fd: libc::c_int,
    size: usize,
) -> Option<NonNull<u8>> {
    // SAFETY: a new mapping owned by the caller
    let address = unsafe { libc::mmap(std::ptr::null_mut(), size, protection, flags, fd, 0) };
    (address != libc::MAP_FAILED)
        .then(|| NonNull::new(address.cast()))
        .flatten()
}

impl ExecMemory {
    pub fn new() -> Option<Self> {
        let capacity = CODE_CAPACITY;
        #[cfg(target_os = "macos")]
        {
            let base = map(
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                -1,
                capacity,
            )?;
            Some(Self {
                base,
                write: base,
                capacity,
                used: 0,
                mode: Mode::MapJit,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self::dual_view(capacity).or_else(|| {
                let base = map(
                    libc::PROT_READ | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    capacity,
                )?;
                // SAFETY: a plain query
                let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
                Some(Self {
                    base,
                    write: base,
                    capacity,
                    used: 0,
                    mode: Mode::Protect { page },
                })
            })
        }
    }

    /// Two views of one memory file; None when the system refuses the executable view.
    #[cfg(not(target_os = "macos"))]
    fn dual_view(capacity: usize) -> Option<Self> {
        // SAFETY: plain system calls; the descriptor is closed once both views exist (the
        // mappings keep the memory)
        unsafe {
            let fd = libc::syscall(libc::SYS_memfd_create, c"frey-jit".as_ptr(), 0) as libc::c_int;
            if fd < 0 {
                return None;
            }
            let ready = libc::ftruncate(fd, capacity as libc::off_t) == 0;
            let write = ready
                .then(|| {
                    map(
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        fd,
                        capacity,
                    )
                })
                .flatten();
            let base = write.and_then(|_| {
                map(
                    libc::PROT_READ | libc::PROT_EXEC,
                    libc::MAP_SHARED,
                    fd,
                    capacity,
                )
            });
            libc::close(fd);
            match (base, write) {
                (Some(base), Some(write)) => Some(Self {
                    base,
                    write,
                    capacity,
                    used: 0,
                    mode: Mode::DualView,
                }),
                (None, Some(write)) => {
                    libc::munmap(write.as_ptr().cast(), capacity);
                    None
                }
                _ => None,
            }
        }
    }

    pub fn remaining(&self) -> usize {
        self.capacity - self.used
    }

    /// Drops all code (the caller forgets every block pointing into it).
    pub fn clear(&mut self) {
        self.used = 0;
    }

    /// Copies `code` (whole instructions) in and returns where it runs; None when full.
    pub fn append(&mut self, code: &[u32]) -> Option<*const u8> {
        let bytes = code.len() * 4;
        if bytes > self.remaining() {
            return None;
        }
        let offset = self.used;
        // SAFETY: inside both views, past everything handed out before
        let (run, write) = unsafe {
            (
                self.base.as_ptr().add(offset),
                self.write.as_ptr().add(offset),
            )
        };
        self.begin_write(write, bytes);
        // SAFETY: the range is in the mapping and writable now
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr().cast::<u8>(), write, bytes) };
        self.end_write(run, write, bytes);
        self.used = (self.used + bytes).next_multiple_of(16);
        Some(run.cast_const())
    }

    /// Replaces a published instruction while this backend is outside generated code (block
    /// linking, J2).
    #[allow(dead_code)]
    pub fn patch_instruction(&mut self, address: *const u8, instruction: u32) {
        let offset = address as usize - self.base.as_ptr() as usize;
        let bytes = super::arm64::INSTRUCTION_BYTES;
        assert_eq!(offset % bytes, 0);
        assert!(offset
            .checked_add(bytes)
            .is_some_and(|end| end <= self.used));
        // SAFETY: the checked offset is inside both mappings, and no JIT code runs
        // while the backend compiles, invalidates or links blocks.
        let write = unsafe { self.write.as_ptr().add(offset) };
        self.begin_write(write, bytes);
        unsafe { write.cast::<u32>().write(instruction) };
        self.end_write(address.cast_mut(), write, bytes);
    }

    /// The pages of `[start, start + bytes)` in `mprotect` units.
    fn page_range(&self, start: *mut u8, bytes: usize, page: usize) -> (*mut libc::c_void, usize) {
        let offset = start as usize - self.write.as_ptr() as usize;
        let first = offset / page * page;
        let end = (offset + bytes).next_multiple_of(page).min(self.capacity);
        // SAFETY: inside the mapping
        (
            unsafe { self.write.as_ptr().add(first) }.cast(),
            end - first,
        )
    }

    fn begin_write(&self, write: *mut u8, bytes: usize) {
        match self.mode {
            #[cfg(target_os = "macos")]
            // SAFETY: switches this thread's view of MAP_JIT pages; no generated code runs now
            Mode::MapJit => unsafe { pthread_jit_write_protect_np(0) },
            Mode::Protect { page } => {
                let (start, length) = self.page_range(write, bytes, page);
                // SAFETY: pages of our own mapping; no generated code runs while writable
                unsafe { libc::mprotect(start, length, libc::PROT_READ | libc::PROT_WRITE) };
            }
            _ => {}
        }
    }

    fn end_write(&self, run: *mut u8, write: *mut u8, bytes: usize) {
        match self.mode {
            #[cfg(target_os = "macos")]
            // SAFETY: as in begin_write; the range was just written
            Mode::MapJit => unsafe {
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(run.cast(), bytes);
            },
            Mode::Protect { page } => {
                let (start, length) = self.page_range(write, bytes, page);
                // SAFETY: as in begin_write
                unsafe { libc::mprotect(start, length, libc::PROT_READ | libc::PROT_EXEC) };
                #[cfg(not(target_os = "macos"))]
                clear_instruction_cache(run, bytes);
            }
            #[cfg(not(target_os = "macos"))]
            Mode::DualView => clear_instruction_cache(run, bytes),
            _ => {
                let _ = (run, write, bytes);
            }
        }
    }
}

impl Drop for ExecMemory {
    fn drop(&mut self) {
        // SAFETY: the mappings made in `new`
        unsafe {
            libc::munmap(self.base.as_ptr().cast(), self.capacity);
            if self.write != self.base {
                libc::munmap(self.write.as_ptr().cast(), self.capacity);
            }
        }
    }
}

#[cfg(test)]
impl ExecMemory {
    pub(super) fn audit_exhaust(&mut self) {
        self.used = self.capacity;
    }
}
