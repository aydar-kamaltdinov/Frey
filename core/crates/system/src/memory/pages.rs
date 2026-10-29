//! What the CPU and the GPU share about physical pages: which hold decoded code or GPU
//! resources, which GPU resources were written, and the code epoch. Atomics, so a command
//! processor on its own thread (`GpuView`) and the CPU can both mark and read them.
//!
//! Generated code reads the flag bytes directly (`Memory::fast_tables`): a store to a flagged
//! page takes the slow path, which lands in `PageState::written`.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use frey_gpu::bus::GpuBus;
use frey_gpu::registers::Registers;

use super::map::{PAGE_SHIFT, PHYSICAL_PAGE_COUNT, PHYSICAL_SIZE};

/// Page flags: decoded by the CPU / a GPU resource is made from it
pub const PAGE_CODE: u8 = 1 << 0;
pub const PAGE_GPU: u8 = 1 << 1;
/// A wait packet of the GPU thread waits for this page to be written: a write wakes it
pub const PAGE_WAKE: u8 = 1 << 2;

pub struct PageState {
    /// Per physical page: PAGE_CODE, PAGE_GPU
    flags: Box<[AtomicU8]>,
    /// Per GPU resource page: how many times it was written (wrapping)
    gpu_versions: Box<[AtomicU32]>,
    /// Per watched range (start, end): the pages' version the renderer's copy was made at.
    /// Each range keeps its own: one texture's check no longer took a shared dirty flag
    /// from another made from the same page
    seen: std::sync::Mutex<std::collections::HashMap<(usize, usize), u32>>,
    /// Changes when a code page is written or remapped (`Memory::code_epoch`)
    code_epoch: AtomicU64,
    /// The pages marked PAGE_CODE: a code write clears these, not every page's flags
    code_pages: std::sync::Mutex<Vec<u32>>,
    /// The GPU thread, woken by writes to PAGE_WAKE pages
    gpu_thread: std::sync::OnceLock<std::thread::Thread>,
}

impl Default for PageState {
    fn default() -> Self {
        Self {
            flags: (0..PHYSICAL_PAGE_COUNT).map(|_| AtomicU8::new(0)).collect(),
            gpu_versions: (0..PHYSICAL_PAGE_COUNT).map(|_| AtomicU32::new(0)).collect(),
            seen: Default::default(),
            code_epoch: AtomicU64::new(0),
            code_pages: Default::default(),
            gpu_thread: std::sync::OnceLock::new(),
        }
    }
}

impl PageState {
    /// The flag bytes as generated code reads them
    pub fn flags_pointer(&self) -> *const u8 {
        // AtomicU8 has the layout of u8
        self.flags.as_ptr().cast()
    }

    #[inline(always)]
    pub fn flags(&self, page: usize) -> u8 {
        self.flags[page].load(Ordering::Relaxed)
    }

    pub fn code_epoch(&self) -> u64 {
        self.code_epoch.load(Ordering::Acquire)
    }

    /// The thread PAGE_WAKE writes wake (the GPU thread, once it runs)
    pub fn set_gpu_thread(&self, thread: std::thread::Thread) {
        let _ = self.gpu_thread.set(thread);
    }

    /// Marks (`on`) or unmarks the page a GPU wait packet watches
    pub fn set_wake(&self, page: usize, on: bool) {
        if on {
            self.flags[page].fetch_or(PAGE_WAKE, Ordering::AcqRel);
        } else {
            self.flags[page].fetch_and(!PAGE_WAKE, Ordering::AcqRel);
        }
    }

    pub fn mark_code(&self, page: usize) {
        if self.flags[page].fetch_or(PAGE_CODE, Ordering::Relaxed) & PAGE_CODE == 0 {
            self.code_pages.lock().unwrap_or_else(|p| p.into_inner()).push(page as u32);
        }
    }

    /// Notes a write to physical bytes `start..start + length`: decoded code there is stale,
    /// GPU resources made from them dirty.
    #[inline(always)]
    pub fn touch(&self, start: usize, length: usize) {
        let first = start >> PAGE_SHIFT;
        let last = (start + length.max(1) - 1) >> PAGE_SHIFT;
        if self.flags(first) | self.flags(last) != 0 {
            self.written(first..last + 1);
        }
    }

    /// Notes a change to physical pages `range` (zeroing, freeing).
    pub fn touch_pages(&self, range: std::ops::Range<usize>) {
        if range.clone().any(|page| self.flags(page) != 0) {
            self.written(range);
        }
    }

    /// A write to flagged pages.
    #[cold]
    pub fn written(&self, pages: std::ops::Range<usize>) {
        let mut code = false;
        for page in pages {
            let flags = self.flags(page);
            code |= flags & PAGE_CODE != 0;
            if flags & PAGE_WAKE != 0 {
                if let Some(thread) = self.gpu_thread.get() {
                    thread.unpark();
                }
            }
            if flags & PAGE_GPU != 0 {
                self.gpu_versions[page].fetch_add(1, Ordering::AcqRel);
            }
        }
        if code {
            self.code_changed();
        }
    }

    /// Drops all code marks; the decode cache re-marks pages as it decodes them again.
    #[cold]
    fn code_changed(&self) {
        // Only the marked pages (a write to code walked all 131072 flags, 130 µs a write)
        let pages = std::mem::take(&mut *self.code_pages.lock().unwrap_or_else(|p| p.into_inner()));
        for page in pages {
            self.flags[page as usize].fetch_and(!PAGE_CODE, Ordering::Relaxed);
        }
        self.code_epoch.fetch_add(1, Ordering::Release);
    }

    /// The summed versions of the pages of `start..end`: changes with any write to them
    fn range_version(&self, start: usize, end: usize) -> u32 {
        (start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT)
            .map(|page| self.gpu_versions[page].load(Ordering::Acquire))
            .fold(0u32, u32::wrapping_add)
    }

    /// `GpuBus::watch` on physical bytes `start..end`: from now on writes there count, and
    /// the range's copy is taken as current. Called before the copy is read, so a write
    /// during or after the read shows up at the next `take_dirty`
    pub fn watch(&self, start: usize, end: usize) {
        for page in start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT {
            self.flags[page].fetch_or(PAGE_GPU, Ordering::AcqRel);
        }
        let version = self.range_version(start, end);
        self.seen.lock().unwrap_or_else(|p| p.into_inner()).insert((start, end), version);
    }

    /// `GpuBus::take_dirty` on physical bytes `start..end`: whether they were written since
    /// this range's copy (another range of the same pages keeps its own answer)
    pub fn take_dirty(&self, start: usize, end: usize) -> bool {
        let version = self.range_version(start, end);
        let mut seen = self.seen.lock().unwrap_or_else(|p| p.into_inner());
        match seen.get_mut(&(start, end)) {
            Some(seen) if *seen != version => {
                *seen = version;
                true
            }
            _ => false,
        }
    }
}

/// Guest memory as a command processor on its own thread sees it: the physical bytes, the
/// shared page state and register file. The CPU runs meanwhile; as on the console, the title
/// keeps the GPU's memory still until a fence says the GPU is done with it.
pub struct GpuView {
    physical: *mut u8,
    pages: Arc<PageState>,
    registers: Registers,
}

// SAFETY: the physical bytes live as long as the GuestMemory they came from, which outlives
// the GPU thread (`System` joins it on drop)
unsafe impl Send for GpuView {}

impl GpuView {
    pub(super) fn new(physical: *mut u8, pages: Arc<PageState>, registers: Registers) -> Self {
        Self {
            physical,
            pages,
            registers,
        }
    }

    /// `length` physical bytes from `start`, clamped to physical memory
    fn span(&self, start: usize, length: usize) -> (usize, usize) {
        let start = start.min(PHYSICAL_SIZE);
        (start, (start + length).min(PHYSICAL_SIZE))
    }
}

impl GpuView {
    /// Makes the calling thread the one PAGE_WAKE writes wake (the GPU thread at its start)
    pub fn wake_this_thread(&self) {
        self.pages.set_gpu_thread(std::thread::current());
    }
}

impl GpuBus for GpuView {
    #[inline]
    fn read_physical(&mut self, physical: u32) -> u32 {
        // One load per word (packets and their data are read a word at a time); the general
        // copy below costs a library call for 4 bytes
        let start = super::gpu_address(physical);
        if start + 4 <= PHYSICAL_SIZE {
            // SAFETY: inside physical memory; an unaligned read of bytes the CPU may write
            // meanwhile, as the console's CPU may
            return u32::from_be(unsafe { (self.physical.add(start) as *const u32).read_unaligned() });
        }
        let mut word = [0u8; 4];
        self.read_bytes(physical, &mut word);
        u32::from_be_bytes(word)
    }

    fn write_physical(&mut self, physical: u32, value: u32) {
        self.write_bytes(physical, &value.to_be_bytes());
    }

    fn registers(&mut self) -> &mut Registers {
        &mut self.registers
    }

    fn read_bytes(&mut self, physical: u32, out: &mut [u8]) {
        let (start, end) = self.span(super::gpu_address(physical), out.len());
        // SAFETY: inside physical memory (span); the CPU may write it meanwhile, as the
        // console's CPU may
        unsafe {
            std::ptr::copy_nonoverlapping(self.physical.add(start), out.as_mut_ptr(), end - start);
        }
        out[end - start..].fill(0);
    }

    fn write_bytes(&mut self, physical: u32, data: &[u8]) {
        let (start, end) = self.span(super::gpu_address(physical), data.len());
        if end > start {
            self.pages.touch_pages(start >> PAGE_SHIFT..((end - 1) >> PAGE_SHIFT) + 1);
        }
        // SAFETY: as in read_bytes
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.physical.add(start), end - start);
        }
    }

    fn physical_bytes(&self, physical: u32, length: usize) -> Option<&[u8]> {
        let start = super::gpu_address(physical);
        if start.checked_add(length)? > PHYSICAL_SIZE {
            return None;
        }
        // SAFETY: inside physical memory, which lives as long as the view; the CPU may write
        // it meanwhile, as the console's CPU may
        Some(unsafe { std::slice::from_raw_parts(self.physical.add(start), length) })
    }

    fn wake_on_write(&mut self, physical: u32, on: bool) {
        let start = super::gpu_address(physical);
        if start < PHYSICAL_SIZE {
            self.pages.set_wake(start >> PAGE_SHIFT, on);
        }
    }

    fn watch(&mut self, physical: u32, length: u32) {
        let (start, end) = self.span(super::gpu_address(physical), length.max(1) as usize);
        if end > start {
            self.pages.watch(start, end);
        }
    }

    fn take_dirty(&mut self, physical: u32, length: u32) -> bool {
        let (start, end) = self.span(super::gpu_address(physical), length.max(1) as usize);
        end > start && self.pages.take_dirty(start, end)
    }
}

#[cfg(test)]
mod audit_frey_benchmarks {
    use super::*;
    #[test]
    #[ignore = "local microbenchmark, no guest game"]
    fn audit_frey_bench_code_invalidation() {
        const ROUNDS: usize = 200;
        for code in [false, true] {
            let pages = PageState::default();
            let mut timings = Vec::new();
            for _ in 0..5 {
                let began = std::time::Instant::now();
                for _ in 0..ROUNDS {
                    if code {
                        pages.mark_code(1);
                    }
                    pages.touch_pages(1..2);
                    std::hint::black_box(pages.code_epoch());
                }
                timings.push(began.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64);
            }
            timings.sort_by(f64::total_cmp);
            eprintln!("AUDIT_CODE_WRITE marked={code} median_us_per_write={:.3} pages={PHYSICAL_PAGE_COUNT}", timings[2]);
        }
    }
}
