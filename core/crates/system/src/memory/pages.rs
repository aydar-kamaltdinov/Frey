//! What the CPU and the GPU share about physical pages: which hold decoded code or GPU
//! resources, which GPU resources were written, and the code epoch. Atomics, so a command
//! processor on its own thread (`GpuView`) and the CPU can both mark and read them.
//!
//! Generated code reads the flag bytes directly (`Memory::fast_tables`): a store to a flagged
//! page takes the slow path, which lands in `PageState::written`.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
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
    /// GPU resource pages written since the renderer last looked (`GpuBus::take_dirty`)
    gpu_dirty: Box<[AtomicBool]>,
    /// Changes when a code page is written or remapped (`Memory::code_epoch`)
    code_epoch: AtomicU64,
    /// The GPU thread, woken by writes to PAGE_WAKE pages
    gpu_thread: std::sync::OnceLock<std::thread::Thread>,
}

impl Default for PageState {
    fn default() -> Self {
        Self {
            flags: (0..PHYSICAL_PAGE_COUNT).map(|_| AtomicU8::new(0)).collect(),
            gpu_dirty: (0..PHYSICAL_PAGE_COUNT)
                .map(|_| AtomicBool::new(false))
                .collect(),
            code_epoch: AtomicU64::new(0),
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
        self.flags[page].fetch_or(PAGE_CODE, Ordering::Relaxed);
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
                self.gpu_dirty[page].store(true, Ordering::Relaxed);
            }
        }
        if code {
            self.code_changed();
        }
    }

    /// Drops all code marks; the decode cache re-marks pages as it decodes them again.
    #[cold]
    fn code_changed(&self) {
        for flags in self.flags.iter() {
            flags.fetch_and(!PAGE_CODE, Ordering::Relaxed);
        }
        self.code_epoch.fetch_add(1, Ordering::Release);
    }

    /// `GpuBus::watch` on physical bytes `start..end`
    pub fn watch(&self, start: usize, end: usize) {
        for page in start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT {
            self.flags[page].fetch_or(PAGE_GPU, Ordering::Relaxed);
            self.gpu_dirty[page].store(false, Ordering::Relaxed);
        }
    }

    /// `GpuBus::take_dirty` on physical bytes `start..end`
    pub fn take_dirty(&self, start: usize, end: usize) -> bool {
        let mut dirty = false;
        // A plain load first: most pages are clean, and a swap on each (textures are checked at
        // every bind) writes their cache lines for nothing
        for page in start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT {
            if self.gpu_dirty[page].load(Ordering::Relaxed) {
                dirty |= self.gpu_dirty[page].swap(false, Ordering::Relaxed);
            }
        }
        dirty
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
