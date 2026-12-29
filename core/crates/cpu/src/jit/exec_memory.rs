// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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

/// Bytes reserved for single-part generated code (`ExecMemory::new`). Blocks are appended
/// until it is full, then translation starts over. Main paths grow from the start and
/// slow paths from the end; 128 MiB is the most a direct `B` (`±128 MiB`) spans from the
/// first main-path word to the last slow-path word. Pages are only backed once written.
pub const CODE_CAPACITY: usize = 128 << 20;
const _: () = assert!(
    CODE_CAPACITY <= 1 << 27,
    "B between the halves would be out of range"
);

/// Total executable mapping reserved for the shared code ring (`ExecMemory::ring`).
/// Fable II's steady-state working set (`~145–160 MiB` of main + slow paths) exceeded 128 MiB
/// and caused repeated 4 MiB part evictions during gameplay. With a 256 MiB mapping:
/// - `[0 .. RING_VENEER_BYTES)` holds the lower 16-byte far-branch veneer pool (`L`),
/// - `[RING_VENEER_BYTES .. RING_CAPACITY - RING_VENEER_BYTES)` holds `RING_PARTS` contiguous
///   code parts (`252 MiB`), and
/// - `[RING_CAPACITY - RING_VENEER_BYTES .. RING_CAPACITY)` holds the upper veneer pool (`U`).
/// Every link site in the lower half `[2 MiB .. 128 MiB)` reaches every veneer in `L` via a
/// single atomic `B imm26`, and every link site in the upper half `[128 MiB .. 254 MiB)`
/// reaches every veneer in `U` via a single atomic `B imm26`.
pub const RING_CAPACITY: usize = 256 << 20;
pub const RING_VENEER_BYTES: usize = 2 << 20;
pub const VENEER_BYTES: usize = 16;
pub const RING_VENEERS_PER_HALF: usize = RING_VENEER_BYTES / VENEER_BYTES;

/// Independently reclaimable parts in the shared 256 MiB arena (`~3.94 MiB` per part).
pub const RING_PARTS: usize = 64;
pub const RING_PART_BYTES: usize = (RING_CAPACITY - 2 * RING_VENEER_BYTES) / RING_PARTS;

const _: () = {
    const B_MIN_BYTES: isize = -(1isize << 27);
    const B_MAX_BYTES: isize = (1isize << 27) - 4;
    assert!(RING_CAPACITY.is_power_of_two());
    assert!(RING_PARTS.is_power_of_two());
    assert!(RING_VENEER_BYTES.is_multiple_of(2 << 20));
    assert!((RING_CAPACITY - 2 * RING_VENEER_BYTES).is_multiple_of(RING_PARTS));
    assert!(RING_PART_BYTES.is_multiple_of(64 << 10));
    assert!(RING_PART_BYTES <= 1 << 27, "intra-part B out of range");
    // Lower half `[RING_VENEER_BYTES .. RING_CAPACITY / 2 - 4]` -> lower pool `[0 .. RING_VENEER_BYTES - VENEER_BYTES]`
    let lower_min = 0isize - (RING_CAPACITY / 2 - 4) as isize;
    let lower_max = (RING_VENEER_BYTES - VENEER_BYTES) as isize - RING_VENEER_BYTES as isize;
    assert!(lower_min >= B_MIN_BYTES && lower_max <= B_MAX_BYTES);
    // Upper half `[RING_CAPACITY / 2 .. RING_CAPACITY - RING_VENEER_BYTES - 4]` -> upper pool
    let upper_min = (RING_CAPACITY - RING_VENEER_BYTES) as isize
        - (RING_CAPACITY - RING_VENEER_BYTES - 4) as isize;
    let upper_max = (RING_CAPACITY - VENEER_BYTES) as isize - (RING_CAPACITY / 2) as isize;
    assert!(upper_min >= B_MIN_BYTES && upper_max <= B_MAX_BYTES);
};

/// Code is placed in chunks, main paths from the start and slow paths from the end of each.
/// Anywhere in a chunk is within reach of B.cond / CBZ (1 MiB), so branches between the
/// two paths of a block need no veneer on the main path.
pub(super) const CHUNK_BYTES: usize = RING_PART_BYTES / 4;
const _: () = assert!(CHUNK_BYTES < 1 << 20 && CHUNK_BYTES.is_multiple_of(PATH_ALIGNMENT));

/// Each main or slow path starts on this byte boundary.
pub(super) const PATH_ALIGNMENT: usize = 16;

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
    static LINE_SIZES: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    let &(data_line, instruction_line) = LINE_SIZES.get_or_init(|| {
        let ctr: u64;
        // SAFETY: reading CTR_EL0 is allowed at EL0 on Linux/Android
        unsafe { asm!("mrs {}, ctr_el0", out(reg) ctr) };
        (4usize << ((ctr >> 16) & 0xf), 4usize << (ctr & 0xf))
    });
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
    /// One anonymous read-write-execute mapping on 2 MiB boundaries with transparent huge
    /// pages asked for (`FREY_JIT_HUGE=1`): the generated code's instruction fetches then miss
    /// the TLB less than across 4 KiB pages of a shared memory file (no huge pages for those)
    #[cfg(not(target_os = "macos"))]
    Huge,
}

pub struct ExecMemory {
    /// Where code runs.
    base: NonNull<u8>,
    /// Where code is written (the same as `base` except with two views).
    write: NonNull<u8>,
    capacity: usize,
    /// Byte offset from `base` to part 0 (`0` for single-part, `RING_VENEER_BYTES` for ring).
    code_offset: usize,
    /// Bytes per code part.
    part_bytes: usize,
    /// Contiguous code parts starting at `base + code_offset`; code goes into `part`.
    parts: usize,
    part: usize,
    /// Aligned bytes occupied by main and slow paths at opposite ends of the current part.
    used: usize,
    cold_used: usize,
    /// The chunk being filled (`CHUNK_BYTES`), as an offset in the part
    chunk: usize,
    mode: Mode,
}

// SAFETY: `ExecMemory` owns its OS mappings exclusively; in shared mode only the compiler
// thread writes to `write` while workers execute from `base` after cache maintenance + Release.
unsafe impl Send for ExecMemory {}

/// Context-synchronizing instruction barrier on a worker core before executing newly published
/// instructions compiled on another core (ARM ARM B2.2.5).
#[inline]
pub fn instruction_barrier() {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: ISB has no memory or register side effects beyond pipeline synchronization.
    unsafe {
        std::arch::asm!("isb", options(nostack, nomem, preserves_flags));
    }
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
        Self::with_capacity(CODE_CAPACITY)
    }

    pub(super) fn stub_page() -> Option<Self> {
        // SAFETY: _SC_PAGESIZE only queries the host's page alignment.
        let bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        Self::with_capacity(usize::try_from(bytes).ok()?)
    }

    fn with_capacity(capacity: usize) -> Option<Self> {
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
                code_offset: 0,
                part_bytes: capacity,
                parts: 1,
                part: 0,
                used: 0,
                cold_used: 0,
                chunk: 0,
                mode: Mode::MapJit,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let huge = std::env::var("FREY_JIT_HUGE").is_ok_and(|value| value == "1");
            let huge = huge.then(|| Self::huge(capacity)).flatten();
            if huge.is_none() && std::env::var("FREY_JIT_HUGE").is_ok() {
                eprintln!("jit: FREY_JIT_HUGE: no read-write-execute mapping, two views instead");
            }
            huge.or_else(|| Self::dual_view(capacity)).or_else(|| {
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
                    code_offset: 0,
                    part_bytes: capacity,
                    parts: 1,
                    part: 0,
                    used: 0,
                    cold_used: 0,
                    chunk: 0,
                    mode: Mode::Protect { page },
                })
            })
        }
    }

    /// `Mode::Huge`; None when the system refuses a writable executable mapping
    #[cfg(not(target_os = "macos"))]
    fn huge(capacity: usize) -> Option<Self> {
        const HUGE_PAGE: usize = 2 << 20;
        let span = capacity + HUGE_PAGE;
        let start = map(
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            span,
        )?;
        let address = start.as_ptr() as usize;
        let aligned = address.next_multiple_of(HUGE_PAGE);
        // SAFETY: parts of the mapping just made, outside the aligned range kept
        unsafe {
            if aligned > address {
                libc::munmap(start.as_ptr().cast(), aligned - address);
            }
            let tail = aligned + capacity;
            if address + span > tail {
                libc::munmap(tail as *mut libc::c_void, address + span - tail);
            }
            libc::madvise(aligned as *mut libc::c_void, capacity, libc::MADV_HUGEPAGE);
        }
        let base = NonNull::new(aligned as *mut u8)?;
        eprintln!("jit: code memory on huge pages ({} MiB)", capacity >> 20);
        Some(Self {
            base,
            write: base,
            capacity,
            code_offset: 0,
            part_bytes: capacity,
            parts: 1,
            part: 0,
            used: 0,
            cold_used: 0,
            chunk: 0,
            mode: Mode::Huge,
        })
    }

    /// Two views of one memory file; None when the system refuses the executable view.
    #[cfg(not(target_os = "macos"))]
    fn dual_view(capacity: usize) -> Option<Self> {
        // SAFETY: plain system calls; the descriptor is closed once both views exist (the
        // mappings keep the memory)
        unsafe {
            let fd = libc::syscall(
                libc::SYS_memfd_create,
                c"frey-jit".as_ptr(),
                libc::MFD_CLOEXEC,
            ) as libc::c_int;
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
                    code_offset: 0,
                    part_bytes: capacity,
                    parts: 1,
                    part: 0,
                    used: 0,
                    cold_used: 0,
                    chunk: 0,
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

    /// Whether another thread may safely execute from `base` while this thread patches a single
    /// 32-bit branch instruction (`B`) through `write` (true for DualView, Huge, and macOS
    /// MAP_JIT; false for Protect where `mprotect` toggles page permissions process-wide).
    pub fn supports_concurrent_patch(&self) -> bool {
        !matches!(self.mode, Mode::Protect { .. })
    }

    /// The 256 MiB shared ring of `RING_PARTS` parts with lower and upper veneer pools.
    pub fn ring() -> Option<Self> {
        Self::with_capacity(RING_CAPACITY)?.into_shared_ring()
    }

    fn into_shared_ring(mut self) -> Option<Self> {
        // Appending a block can share a page with code already running on another worker.
        // A single mapping with process-wide write protection changes is only safe for
        // synchronous JIT compilation.
        if !self.supports_concurrent_patch() {
            return None;
        }
        debug_assert_eq!(self.capacity, RING_CAPACITY);
        self.code_offset = RING_VENEER_BYTES;
        self.part_bytes = RING_PART_BYTES;
        self.parts = RING_PARTS;
        Some(self)
    }

    /// Bytes available to main and slow paths together in one part.
    pub fn part_bytes(&self) -> usize {
        self.part_bytes
    }

    /// Start of the executable address range for one part.
    pub fn part_start(&self, part: usize) -> usize {
        self.base.as_ptr() as usize + self.code_offset + part * self.part_bytes
    }

    /// Whether an executable address lies in the upper half of the mapping (uses upper veneers).
    pub fn is_upper_half(&self, address: usize) -> bool {
        let offset = address - self.base.as_ptr() as usize;
        offset >= self.capacity / 2
    }

    /// Number of 16-byte veneers available in each half's pool (`0` outside ring mode).
    pub fn veneer_capacity(&self) -> usize {
        if self.code_offset == RING_VENEER_BYTES {
            RING_VENEERS_PER_HALF
        } else {
            0
        }
    }

    /// Executable address of 16-byte veneer `slot` in the lower (`false`) or upper (`true`) pool.
    pub fn veneer_address(&self, upper: bool, slot: usize) -> usize {
        assert!(slot < self.veneer_capacity());
        let pool_offset = if upper {
            self.capacity - RING_VENEER_BYTES
        } else {
            0
        };
        self.base.as_ptr() as usize + pool_offset + slot * VENEER_BYTES
    }

    /// Writes a 16-byte far-branch veneer and synchronizes instruction caches before any
    /// link site branches to it.
    pub fn write_veneer(&mut self, address: usize, words: &[u32; 4]) {
        let offset = address - self.base.as_ptr() as usize;
        let in_lower = offset + VENEER_BYTES <= self.code_offset;
        let upper_start = self.capacity - self.code_offset;
        let in_upper = offset >= upper_start && offset + VENEER_BYTES <= self.capacity;
        assert!(
            self.code_offset == RING_VENEER_BYTES
                && (in_lower || in_upper)
                && offset.is_multiple_of(VENEER_BYTES)
        );
        self.write_code(address, words);
    }

    /// The part code now goes into
    pub fn part(&self) -> usize {
        self.part
    }

    /// Code goes into `part` from its start on: whatever it held is overwritten (the caller
    /// made sure nothing runs or points there any more)
    pub fn begin_part(&mut self, part: usize) {
        assert!(part < self.parts);
        self.part = part;
        self.used = 0;
        self.cold_used = 0;
        self.chunk = 0;
    }

    /// Exact execution addresses, including space for alignment between blocks.
    pub fn block_addresses(&self, hot_bytes: usize, cold_bytes: usize) -> Option<(u64, u64)> {
        self.place(hot_bytes, cold_bytes)
            .map(|(_, hot, cold)| (hot as u64, cold as u64))
    }

    /// The chunk (this one or the next) with room for both paths and their addresses in it.
    fn place(&self, hot_bytes: usize, cold_bytes: usize) -> Option<(usize, usize, usize)> {
        let hot_bytes = hot_bytes.checked_next_multiple_of(PATH_ALIGNMENT)?;
        let cold_bytes = cold_bytes.checked_next_multiple_of(PATH_ALIGNMENT)?;
        let part = self.part_start(self.part);
        let next = self.chunk + CHUNK_BYTES;
        [(self.chunk, self.used, self.cold_used), (next, 0, 0)]
            .into_iter()
            .filter(|&(chunk, ..)| chunk < self.part_bytes)
            .find_map(|(chunk, used, cold_used)| {
                let end = self.part_bytes.min(chunk + CHUNK_BYTES) - cold_used;
                let hot = chunk + used;
                let cold = end.checked_sub(cold_bytes)?;
                (hot.checked_add(hot_bytes)? <= cold).then_some((chunk, part + hot, part + cold))
            })
    }

    /// Drops all code (the caller forgets every block pointing into it).
    pub fn clear(&mut self) {
        self.part = 0;
        self.used = 0;
        self.cold_used = 0;
        self.chunk = 0;
    }

    /// Install both relocated paths only after checking the complete span. The
    /// compiler owns this part exclusively until it publishes the block entry.
    pub fn install(&mut self, bases: (u64, u64), hot: &[u32], cold: &[u32]) {
        let hot_bytes = std::mem::size_of_val(hot);
        let cold_bytes = std::mem::size_of_val(cold);
        let (chunk, hot_at, cold_at) = self
            .place(hot_bytes, cold_bytes)
            .expect("room for the block");
        assert_eq!((hot_at as u64, cold_at as u64), bases);
        if chunk != self.chunk {
            self.chunk = chunk;
            self.used = 0;
            self.cold_used = 0;
        }
        self.write_code(bases.0 as usize, hot);
        self.write_code(bases.1 as usize, cold);
        self.used += hot_bytes.next_multiple_of(PATH_ALIGNMENT);
        self.cold_used += cold_bytes.next_multiple_of(PATH_ALIGNMENT);
    }

    fn write_code(&self, address: usize, code: &[u32]) {
        if code.is_empty() {
            return;
        }
        let bytes = std::mem::size_of_val(code);
        let offset = address - self.base.as_ptr() as usize;
        // SAFETY: block_addresses / write_veneer checked the aligned span inside both mappings.
        unsafe {
            let run = self.base.as_ptr().add(offset);
            let write = self.write.as_ptr().add(offset);
            self.begin_write(write, bytes);
            std::ptr::copy_nonoverlapping(code.as_ptr().cast::<u8>(), write, bytes);
            self.end_write(run, write, bytes);
        }
    }

    /// Replaces a published instruction while this backend is outside generated code (block
    /// linking, J2).
    #[allow(dead_code)]
    pub fn patch_instruction(&mut self, address: *const u8, instruction: u32) {
        let offset = address as usize - self.base.as_ptr() as usize;
        let bytes = super::arm64::INSTRUCTION_BYTES;
        assert_eq!(offset % bytes, 0);
        // Into code written before: the current part up to what it holds, other parts whole
        // (their code stays until the part is begun again)
        let code_end = self.code_offset + self.parts * self.part_bytes;
        let last = offset
            .checked_add(bytes)
            .expect("instruction address overflow");
        assert!(offset >= self.code_offset && last <= code_end);
        let start = self.code_offset + self.part * self.part_bytes;
        if (start..start + self.part_bytes).contains(&offset) {
            // Chunks before the current one are full, the later ones empty
            let chunk = start + self.chunk;
            let end = start + self.part_bytes.min(self.chunk + CHUNK_BYTES);
            assert!(last <= chunk + self.used || (offset >= end - self.cold_used && last <= end));
        }
        // SAFETY: the checked offset is inside both mappings, and single-word B patches are
        // concurrently safe on DualView/Huge/MapJit.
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
            Mode::DualView | Mode::Huge => clear_instruction_cache(run, bytes),
            _ => {
                let _ = (run, write, bytes);
            }
        }
    }
}

impl Drop for ExecMemory {
    fn drop(&mut self) {
        // SAFETY: the mappings made in `new` / `with_capacity`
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
    /// Its size.
    fn enter_last_chunk(&mut self) -> usize {
        self.chunk = (self.part_bytes - 1) / CHUNK_BYTES * CHUNK_BYTES;
        self.used = 0;
        self.cold_used = 0;
        self.part_bytes - self.chunk
    }

    pub(super) fn audit_exhaust(&mut self) {
        let bytes = self.enter_last_chunk();
        self.used = bytes / 2;
        self.cold_used = bytes / 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_paths_of_a_block_stay_within_one_chunk() {
        let Some(mut code) = ExecMemory::ring() else {
            return;
        };
        code.begin_part(1);
        let start = code.part_start(1) as u64;
        code.used = CHUNK_BYTES - 32;
        assert_eq!(
            code.block_addresses(16, 16),
            Some((start + code.used as u64, start + CHUNK_BYTES as u64 - 16))
        );
        // Too big for the rest of the chunk: both paths go into the next one
        let bases = code.block_addresses(32, 16).unwrap();
        let next = start + CHUNK_BYTES as u64;
        assert_eq!(bases, (next, next + CHUNK_BYTES as u64 - 16));
        code.install(bases, &[1; 8], &[2; 4]);
        assert_eq!((code.used, code.cold_used), (32, 16));
        assert_eq!(code.block_addresses(4, 0).unwrap().0, next + 32);
        assert!(code.block_addresses(CHUNK_BYTES, 16).is_none());
    }

    #[test]
    fn main_and_slow_paths_share_the_entire_part_without_overlap() {
        let Some(mut code) = ExecMemory::ring() else {
            return;
        };
        code.begin_part(2);
        let bytes = code.enter_last_chunk();
        let base = (code.part_start(2) + code.chunk) as u64;
        // The main path already occupies all but 64 bytes.
        code.used = bytes - 64;
        let start = base + code.used as u64;
        let bases = code.block_addresses(4, 20).unwrap();
        assert_eq!(bases, (start, start + 32));
        code.install(bases, &[1], &[2; 5]);
        assert!(
            code.block_addresses(4, 4).is_none(),
            "each side needs its own alignment"
        );
        let tail = code.block_addresses(0, 16).unwrap();
        assert_eq!(tail, (start + 16, start + 16));
        code.install(tail, &[], &[3; 4]);
        assert!(code.block_addresses(1, 0).is_none());
        // SAFETY: the mapped words were installed above; no workers execute them.
        unsafe {
            assert_eq!(*(bases.0 as *const u32), 1);
            assert_eq!(*(bases.1 as *const u32), 2);
            assert_eq!(*(tail.1 as *const u32), 3);
        }
        code.enter_last_chunk();
        assert_eq!(
            code.block_addresses(bytes, 0),
            Some((base, base + bytes as u64))
        );
        assert_eq!(code.block_addresses(0, bytes), Some((base, base)));
        assert!(code.block_addresses(usize::MAX, 0).is_none());
    }

    #[test]
    fn shared_ring_requires_writes_that_do_not_remove_execute_permission() {
        let Some(mut memory) = ExecMemory::new() else {
            return; // This host cannot allocate executable memory.
        };
        // Model the fallback selected when the host denies separate writable and executable
        // views. The policy is tested without actually changing a running page's protection.
        memory.mode = Mode::Protect { page: 4096 };
        assert!(
            memory.into_shared_ring().is_none(),
            "process-wide page protection cannot be used by the shared compiler"
        );
    }
}
