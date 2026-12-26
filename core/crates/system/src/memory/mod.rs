// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest memory: 512 MiB of physical RAM and a page table that maps the 4 GiB effective address
//! space onto it (see `map`).
//!
//! The physical array is one zeroed host allocation (the OS commits pages lazily). Virtual
//! pages are mapped explicitly by allocations; the three physical windows translate directly.
//! Accesses to unmapped pages fault, so wild pointers surface immediately instead of reading 0.

mod fence;
pub(crate) use fence::FenceWatch;
pub mod map;
mod pages;
pub use pages::watch_costs_report;
mod pool;
mod single_store;
pub mod xma;
pub mod xma_decoder;
mod xma_frames;

pub use pages::GpuView;
use pages::PageState;
pub(crate) use pages::PollGuard;
use pool::PhysicalPool;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use frey_cpu::memory::{FastTables, LoadError, Memory, MemoryFault};
use frey_gpu::bus::GpuBus;
use frey_gpu::registers::Registers;

use self::map::*;

/// Page table entry: physical page number + 1 (0 = unmapped)
type PageEntry = u32;

/// The physical bytes: a host allocation, or with fastmem the shared memory object every
/// guest view maps (`frey_cpu::fastmem`), which `PageState` keeps alive. Shared by every view
/// of the memory (`GuestMemory::view`): guest threads on several host threads access it as
/// the console's cores access RAM.
#[derive(Clone)]
enum Physical {
    Owned(Arc<OwnedPhysical>),
    Shared(*mut u8),
}

/// Physical bytes of hosts without fastmem
struct OwnedPhysical(std::cell::UnsafeCell<Box<[u8]>>);

// SAFETY: plain bytes; concurrent access is the guest's (as on the console)
unsafe impl Sync for OwnedPhysical {}

impl std::ops::Deref for Physical {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            // SAFETY: see OwnedPhysical
            Self::Owned(bytes) => unsafe { &*bytes.0.get() },
            // SAFETY: the shared object's own mapping, PHYSICAL_SIZE bytes, lives as long as
            // the PageState holding it, which the GuestMemory holding this keeps
            Self::Shared(bytes) => unsafe { std::slice::from_raw_parts(*bytes, PHYSICAL_SIZE) },
        }
    }
}

impl std::ops::DerefMut for Physical {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            // SAFETY: see OwnedPhysical
            Self::Owned(bytes) => unsafe { &mut *bytes.0.get() },
            // SAFETY: as in deref
            Self::Shared(bytes) => unsafe { std::slice::from_raw_parts_mut(*bytes, PHYSICAL_SIZE) },
        }
    }
}

impl Physical {
    fn as_mut_ptr_shared(&self) -> *mut u8 {
        match self {
            // SAFETY: see OwnedPhysical
            Self::Owned(bytes) => unsafe { (*bytes.0.get()).as_mut_ptr() },
            Self::Shared(bytes) => *bytes,
        }
    }
}

// SAFETY: the shared mapping is process-wide memory, used as the Vec would be
unsafe impl Send for Physical {}

/// `GuestMemory::watch` when only values are watched: no word has this address
const WATCH_NO_WORD: u32 = u32::MAX;
/// Code sites `FREY_WATCH_VALUE` lists
const WATCH_VALUE_SITES: usize = 400;

/// A code site that wrote a value of `FREY_WATCH_VALUE`, with its first write
#[derive(Clone, Copy, Debug)]
pub struct WatchedValueSite {
    pub pc: u32,
    pub lr: u32,
    pub address: u32,
    pub value: u32,
    pub count: u64,
}

/// `FREY_WATCH_VALUE=<lo>-<hi>` (hex words)
fn watch_value_range() -> Option<(u32, u32)> {
    let text = std::env::var("FREY_WATCH_VALUE").ok()?;
    let (low, high) = text.split_once('-')?;
    Some((
        u32::from_str_radix(low, 16).ok()?,
        u32::from_str_radix(high, 16).ok()?,
    ))
}

/// The bytes of physical memory that the frames (page numbers) `frames` hold
const fn frame_bytes(frames: std::ops::Range<usize>) -> std::ops::Range<usize> {
    frames.start << PAGE_SHIFT..frames.end << PAGE_SHIFT
}

/// The physical address of frame `frame`
const fn frame_address(frame: usize) -> u32 {
    (frame << PAGE_SHIFT) as u32
}

/// `frames` cut into runs of consecutive frame numbers, in order
fn contiguous_runs(frames: &[usize]) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    frames
        .chunk_by(|previous, next| previous + 1 == *next)
        .map(|run| run[0]..run[0] + run.len())
}

#[derive(Clone)]
enum GpuReadback {
    /// Single-threaded mode: materialize directly on the calling thread.
    Sync(Arc<Mutex<frey_gpu::command_processor::CommandProcessor>>),
    /// Dedicated GPU thread: enqueue the faulted page and wait for `unprotect_gpu_read`.
    Async(crate::gpu_thread::ReadbackQueue),
}

pub struct GuestMemory {
    physical: Physical,
    /// Debugging: a physical word whose writes are recorded (env `FREY_WATCH`, hex)
    pub watch: Option<u32>,
    /// Debugging: CPU words with a value in this range are recorded wherever they are written,
    /// by code site, in the order the sites first appear (env `FREY_WATCH_VALUE=<lo>-<hi>`, hex;
    /// sites are known in interpreter runs only)
    pub watch_value: Option<(u32, u32)>,
    pub watch_value_sites: Vec<WatchedValueSite>,
    /// Recorded writes to the watched word: (by GPU, value)
    pub watch_log: Vec<(bool, u32)>,
    /// The code behind recorded CPU writes, under the interpreter (`FREY_INTERPRETER=1`):
    /// (pc, lr, value)
    pub watch_sites: Vec<(u32, u32, u32)>,
    /// The instruction the interpreter runs, while a word is watched
    watch_instruction: (u32, u32),
    /// The GPU register file behind the MMIO window (`map::GPU_REGISTERS_BASE`)
    pub gpu_registers: Registers,
    /// The GPU thread, woken when the CPU writes CP_RB_WPTR (`gpu_thread`)
    pub gpu_kick: Option<std::thread::Thread>,
    /// The page table, shared by views (entries change under the kernel's lock; generated
    /// code reads them directly)
    pages: Arc<[AtomicU32]>,
    /// Physical pages handed out, shared by views
    pool: Arc<Mutex<PhysicalPool>>,
    /// Code and GPU resource marks of physical pages, shared with the GPU thread (`pages`).
    /// Stores to flagged pages take the slow path (`Memory::fast_tables`).
    pages_state: Arc<PageState>,
    /// Readback path invoked on-demand when guest CPU code accesses a `PAGE_GPU_READ` page
    /// whose latest contents live in a GPU resolve output.
    gpu_readback: Option<GpuReadback>,
    /// Only scheduler-owned CPU views may yield a restartable load.
    defer_loads: bool,
    /// The XMA register window and context array (`map::XMA_REGISTERS_BASE`), shared by views
    xma: Arc<Mutex<xma::XmaHardware>>,
    /// The XMA decoder those registers start (`xma_decoder`), shared by views
    xma_decoder: Arc<Mutex<xma_decoder::XmaDecoder>>,
}

impl Default for GuestMemory {
    fn default() -> Self {
        Self::new()
    }
}

// SAFETY: the owner returned with the pointer retains either the physical
// allocation or the page state that owns the fastmem mapping.
unsafe impl frey_gpu::bus::GuestRam for GuestMemory {
    const BYTES: u64 = PHYSICAL_SIZE as u64;

    unsafe fn from_dma_buf(fd: std::fs::File, ram: frey_gpu::bus::RamId) -> Option<Self> {
        // SAFETY: the renderer supplies a new system-heap allocation of this size.
        let fastmem = unsafe { frey_cpu::fastmem::Fastmem::from_dma_buf(fd, PHYSICAL_SIZE)? };
        let mut pages = PageState::new(Some(fastmem));
        if !pages.views_active() {
            return None;
        }
        pages.enable_dma_reads(ram);
        Some(Self::with_pages(pages))
    }

    fn host_memory(&mut self) -> Option<(*mut u8, frey_gpu::bus::HostBacking)> {
        let owner: frey_gpu::bus::HostBacking = match &self.physical {
            Physical::Owned(bytes) => bytes.clone(),
            Physical::Shared(_) => self.pages_state.clone(),
        };
        Some((self.physical.as_mut_ptr_shared(), owner))
    }
}

impl GuestMemory {
    pub fn new() -> Self {
        Self::with_pages(PageState::new(frey_cpu::fastmem::Fastmem::new(
            PHYSICAL_SIZE,
        )))
    }

    fn with_pages(pages: PageState) -> Self {
        let pages_state = Arc::new(pages);
        let physical = match pages_state.fastmem_physical() {
            Some(shared) => Physical::Shared(shared),
            None => Physical::Owned(Arc::new(OwnedPhysical(std::cell::UnsafeCell::new(
                vec![0; PHYSICAL_SIZE].into_boxed_slice(),
            )))),
        };
        let memory = Self {
            physical,
            watch: std::env::var("FREY_WATCH")
                .ok()
                .and_then(|text| u32::from_str_radix(text.trim_start_matches("0x"), 16).ok())
                .or(watch_value_range().map(|_| WATCH_NO_WORD)),
            watch_value: watch_value_range(),
            watch_value_sites: Vec::new(),
            watch_log: Vec::new(),
            watch_sites: Vec::new(),
            watch_instruction: (0, 0),
            gpu_registers: Registers::default(),
            gpu_kick: None,
            pages: (0..PAGE_COUNT).map(|_| AtomicU32::new(0)).collect(),
            pool: Arc::new(Mutex::new(PhysicalPool::new())),
            pages_state,
            gpu_readback: None,
            defer_loads: false,
            xma: Default::default(),
            xma_decoder: Default::default(),
        };
        // The physical windows translate arithmetically; their page table entries serve only
        // generated code, which looks up every address the same way (`fast_tables`)
        for page in (PHYSICAL_64K_BASE >> PAGE_SHIFT) as usize..PAGE_COUNT {
            let physical = window_to_physical((page << PAGE_SHIFT) as u32);
            memory.pages[page].store((physical >> PAGE_SHIFT) + 1, Ordering::Relaxed);
        }
        memory
    }

    /// Another view of the same memory, for a host thread running guest code
    /// (`System::run_parallel`): RAM, page table, page flags, GPU registers and XMA hardware
    /// are shared; the debugging watch is the view's own.
    pub fn view(&self) -> Self {
        Self {
            physical: self.physical.clone(),
            watch: self.watch,
            watch_value: self.watch_value,
            watch_value_sites: Vec::new(),
            watch_log: Vec::new(),
            watch_sites: Vec::new(),
            watch_instruction: (0, 0),
            gpu_registers: self.gpu_registers.clone(),
            gpu_kick: self.gpu_kick.clone(),
            pages: self.pages.clone(),
            pool: self.pool.clone(),
            pages_state: self.pages_state.clone(),
            gpu_readback: self.gpu_readback.clone(),
            defer_loads: false,
            xma: self.xma.clone(),
            xma_decoder: self.xma_decoder.clone(),
        }
    }

    /// Flags the mapped pages of the watched range (`watched`) so stores to them reach
    /// `Memory`; again after new mappings
    pub fn mark_watched_range(&mut self) {
        let Some((start, end)) = watched::range() else {
            return;
        };
        let mut address = start & !(PAGE_SIZE - 1);
        while address < end {
            if let Ok(physical) = self.translate(address, false) {
                self.pages_state.mark_debug(physical >> PAGE_SHIFT);
            }
            address = address.wrapping_add(PAGE_SIZE);
            if address == 0 {
                break;
            }
        }
    }

    /// The XMA hardware state (shared by views)
    pub fn xma(&self) -> MutexGuard<'_, xma::XmaHardware> {
        self.xma.lock().unwrap_or_else(|poison| poison.into_inner())
    }

    #[inline(always)]
    fn page_entry(&self, page: usize) -> PageEntry {
        self.pages[page].load(Ordering::Relaxed)
    }

    #[inline(always)]
    fn is_physical_window(address: u32) -> bool {
        address >= PHYSICAL_64K_BASE
    }

    /// Physical byte offset of `address`, or a fault.
    #[inline(always)]
    fn translate(&self, address: u32, write: bool) -> Result<usize, MemoryFault> {
        if Self::is_physical_window(address) {
            return Ok(window_to_physical(address) as usize);
        }
        match self.page_entry((address >> PAGE_SHIFT) as usize) {
            0 => Err(MemoryFault { address, write }),
            entry => {
                Ok((((entry - 1) as usize) << PAGE_SHIFT) | (address & (PAGE_SIZE - 1)) as usize)
            }
        }
    }

    /// The big-endian word at guest `address` without touching page state or watches (the live
    /// view reads with it from its own thread), or None when unmapped
    pub fn peek_u32(&self, address: u32) -> Option<u32> {
        let start = self.translate(address, false).ok()?;
        let bytes = self.physical.get(start..start + 4)?;
        Some(u32::from_be_bytes(bytes.try_into().ok()?))
    }

    /// The physical bytes, read-only (the live view's value search)
    pub fn physical_bytes(&self) -> &[u8] {
        &self.physical
    }

    /// Per physical page, the lowest guest virtual address below the physical windows that maps
    /// it (0: none) — names search results as the title sees them
    pub fn reverse_pages(&self) -> Vec<u32> {
        let mut reverse = vec![0u32; PHYSICAL_SIZE >> PAGE_SHIFT];
        for page in (0..(PHYSICAL_64K_BASE >> PAGE_SHIFT) as usize).rev() {
            if let Some(slot) = self
                .page_entry(page)
                .checked_sub(1)
                .and_then(|physical| reverse.get_mut(physical as usize))
            {
                *slot = (page as u32) << PAGE_SHIFT;
            }
        }
        reverse
    }

    /// Debugging aid (`FREY_SHOTS_MEMORY`): physical memory to `<path>.mem` and the page
    /// table (one big-endian word per 4 KB virtual page: physical page + 1, 0 unmapped) to
    /// `<path>.pages` and the GPU register file to `<path>.regs` (big-endian words), for offline
    /// searches of guest data.
    pub fn dump(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(format!("{path}.mem"), &*self.physical)?;
        let table: Vec<u8> = self
            .pages
            .iter()
            .flat_map(|entry| entry.load(Ordering::Relaxed).to_be_bytes())
            .collect();
        std::fs::write(format!("{path}.pages"), table)?;
        let registers = self
            .gpu_registers
            .range(0, frey_gpu::registers::REGISTER_COUNT as u32);
        let registers: Vec<u8> = registers
            .iter()
            .flat_map(|value| value.to_be_bytes())
            .collect();
        std::fs::write(format!("{path}.regs"), registers)
    }

    /// Connects the command processor for synchronous on-demand readback (single-threaded mode).
    pub fn attach_gpu_readback(
        &mut self,
        processor: Arc<Mutex<frey_gpu::command_processor::CommandProcessor>>,
    ) {
        self.gpu_readback = Some(GpuReadback::Sync(processor));
    }

    /// Connects the dedicated GPU thread's readback queue so guest CPU threads never lock the
    /// command processor directly.
    pub(crate) fn attach_gpu_readback_queue(&mut self, queue: crate::gpu_thread::ReadbackQueue) {
        self.gpu_readback = Some(GpuReadback::Async(queue));
    }

    pub(crate) fn worker_view(&self) -> Self {
        let mut view = self.view();
        view.defer_loads = matches!(view.gpu_readback, Some(GpuReadback::Async(_)));
        view
    }

    /// Only called for a page returned by this worker view. At raised IRQL
    /// keep the processor until its load can finish.
    pub(crate) fn await_load(&self, page: u32, wake: Option<impl FnOnce() + Send + 'static>) {
        let index = page as usize;
        if let Some(wake) = wake {
            let Some(GpuReadback::Async(queue)) = &self.gpu_readback else {
                unreachable!()
            };
            if self.pages_state.on_readable(index, Box::new(wake)) {
                queue.request(page << PAGE_SHIFT);
            }
        } else {
            self.materialize_gpu_pages(index, index);
        }
    }

    /// Ensures physical bytes `start..start + length` are materialized in guest RAM before a
    /// guest CPU read or write touches them. Hot path is a single atomic byte load per page.
    #[inline(always)]
    fn ensure_cpu_accessible(&self, start: usize, length: usize) {
        if length == 0 {
            return;
        }
        let first = start >> PAGE_SHIFT;
        let last = (start + length - 1) >> PAGE_SHIFT;
        if self.pages_state.has_gpu_read_page(first)
            || (last != first && self.pages_state.has_gpu_read_page(last))
        {
            self.materialize_gpu_pages(first, last);
        }
    }

    #[cold]
    #[inline(never)]
    fn materialize_gpu_pages(&self, first: usize, last: usize) {
        for page in first..=last {
            if !self.pages_state.has_gpu_read_page(page) {
                continue;
            }
            match &self.gpu_readback {
                Some(GpuReadback::Async(queue)) => {
                    queue.request((page << PAGE_SHIFT) as u32);
                    self.pages_state.wait_gpu_read_cleared(page);
                }
                Some(GpuReadback::Sync(processor)) => {
                    let mut guard = processor.lock().unwrap_or_else(|e| e.into_inner());
                    if self.pages_state.has_gpu_read_page(page) {
                        let mut view = GpuView::new(
                            self.physical.as_mut_ptr_shared(),
                            self.pages_state.clone(),
                            self.gpu_registers.clone(),
                        );
                        guard.materialize_gpu_read(&mut view, (page << PAGE_SHIFT) as u32);
                    }
                }
                None => {
                    // No command processor attached (standalone unit tests): lift the trap directly.
                    self.pages_state
                        .unprotect_gpu_read(page << PAGE_SHIFT, (page + 1) << PAGE_SHIFT);
                }
            }
        }
        // Order the materialized bytes from the GPU thread before the guest CPU load/store.
        std::sync::atomic::fence(Ordering::Acquire);
    }

    /// Notes a write to physical bytes `start..start + length` (`PageState::touch`).
    #[inline(always)]
    fn touch(&mut self, start: usize, length: usize) {
        self.pages_state.touch(start, length);
    }

    /// `touch` for an access inside one page (the fast paths).
    #[inline(always)]
    fn touch_page(&mut self, start: usize) {
        let page = start >> PAGE_SHIFT;
        if self.pages_state.flags(page) != 0 {
            self.pages_state.written(page..page + 1);
        }
    }

    /// A clean poll guard permits scheduler reads, but never direct guest stores.
    pub(crate) fn checked_word(&self, address: u32) -> Option<u32> {
        let (_, words) = self.ram_words_allowing(address, 1, pages::PAGE_POLL)?;
        Some(u32::from_be(words[0].load(Ordering::Acquire)))
    }

    pub(crate) fn set_poll_waker(&self, wake: Option<Arc<dyn Fn() + Send + Sync>>) {
        self.pages_state.set_poll_waker(wake);
    }

    pub(crate) fn observe_word(&self, address: u32) -> Option<PollGuard> {
        let epoch = self.pages_state.direct_ram_epoch()?;
        let (page, _) = self.ram_words_allowing(address, 1, 0)?;
        let guard = self.pages_state.observe(page, address)?;
        // An unmap before the guard took effect could have missed its invalidation.
        (self.pages_state.direct_ram_epoch() == Some(epoch)).then_some(guard)
    }

    /// The scheduler may observe RAM even when a debug watch requires guest stores
    /// to take the slow path. Keep the same page and alignment checks for both.
    #[inline]
    fn unflagged_ram_words(&self, address: u32, count: usize) -> Option<&[AtomicU32]> {
        self.ram_words_allowing(address, count, 0)
            .map(|(_, words)| words)
    }

    #[inline]
    fn ram_words_allowing(
        &self,
        address: u32,
        count: usize,
        allow: u8,
    ) -> Option<(usize, &[AtomicU32])> {
        let remaining = PAGE_SIZE - (address & (PAGE_SIZE - 1));
        if address & 3 != 0
            || count == 0
            || count > remaining as usize / 4
            || is_gpu_register(address)
        {
            return None;
        }
        let start = self.translate(address, true).ok()?;
        let page = start >> PAGE_SHIFT;
        if self.pages_state.flags(page) & !allow != 0 {
            return None;
        }
        // SAFETY: the words are 4-byte aligned and stay inside one mapped physical
        // RAM page with no GPU/code flags, and `physical` outlives `&self`.
        unsafe {
            let ptr = self
                .physical
                .as_mut_ptr_shared()
                .add(start)
                .cast::<AtomicU32>();
            Some((page, std::slice::from_raw_parts(ptr, count)))
        }
    }

    /// Notes a change to physical pages `range` (zeroing, freeing).
    fn touch_pages(&mut self, range: std::ops::Range<usize>) {
        self.pages_state.touch_pages(range);
    }

    /// Guest memory for a command processor on another thread (`GpuView`). The view must not
    /// outlive this memory.
    pub fn gpu_view(&mut self) -> GpuView {
        GpuView::new(
            self.physical.as_mut_ptr(),
            self.pages_state.clone(),
            self.gpu_registers.clone(),
        )
    }

    /// Physical pages handed out so far
    pub fn physical_pages_used(&self) -> usize {
        self.pool
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .used()
    }

    pub fn is_mapped(&self, address: u32) -> bool {
        self.translate(address, false).is_ok()
    }

    /// Takes a contiguous, aligned physical range inside `[low, high)` (byte addresses);
    /// returns its physical address. Recycled pages are zeroed; virgin OS-zeroed pages skip
    /// redundant faulting under the kernel lock.
    pub fn allocate_physical_range(
        &mut self,
        size: u32,
        alignment: u32,
        low: u32,
        high: u32,
    ) -> Option<u32> {
        let pages = size.div_ceil(PAGE_SIZE) as usize;
        let step = (alignment.max(PAGE_SIZE) / PAGE_SIZE) as usize;
        let first = low.div_ceil(PAGE_SIZE) as usize;
        let last = ((high as u64).min(PHYSICAL_SIZE as u64) / PAGE_SIZE as u64) as usize;
        let (start, needs_zero) = self
            .pool
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take_range(first, last, pages, step)?;
        self.prepare_frames(start..start + pages, needs_zero);
        Some(frame_address(start))
    }

    /// Returns a physical range to the pool and marks the freed pages touched so any
    /// GPU resource watching them is invalidated immediately.
    pub fn free_physical_range(&mut self, physical: u32, size: u32) {
        let pages_state = self.pages_state.clone();
        let _ram_change = pages_state.change_ram_view();
        let first = (physical >> PAGE_SHIFT) as usize;
        let pages = size.div_ceil(PAGE_SIZE) as usize;
        let end = (first + pages).min(PHYSICAL_PAGE_COUNT);
        if first >= end {
            return;
        }
        self.pages_state
            .unprotect_gpu_read(first << PAGE_SHIFT, end << PAGE_SHIFT);
        self.pages_state.clear_wake_pages(first..end);
        self.touch_pages(first..end);
        let mut pool = self
            .pool
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        pool.release(first..end);
    }

    /// Readies frames just taken from the pool, before page table entries publish them
    /// (Release): recycled ones are zeroed so no host thread sees stale bytes (virgin
    /// OS-zeroed ones skip the faulting), and GPU resources watching them are invalidated
    fn prepare_frames(&mut self, frames: std::ops::Range<usize>, needs_zero: bool) {
        let pages_state = self.pages_state.clone();
        let _ram_change = pages_state.change_ram_view();
        self.pages_state
            .unprotect_gpu_read(frames.start << PAGE_SHIFT, frames.end << PAGE_SHIFT);
        self.pages_state.clear_wake_pages(frames.clone());
        if needs_zero {
            let bytes = frame_bytes(frames.clone());
            pages_state.writing(
                self.physical.as_mut_ptr_shared(),
                bytes.start,
                bytes.len(),
                || self.physical[bytes].fill(0),
            );
        }
        self.touch_pages(frames);
    }

    /// Maps `size` bytes at `address` (page aligned) to fresh zeroed physical pages.
    /// Already mapped pages in the range stay as they are.
    pub fn map(&mut self, address: u32, size: u32) -> Result<(), MemoryFault> {
        let fault = MemoryFault {
            address,
            write: true,
        };
        if address % PAGE_SIZE != 0 || Self::is_physical_window(address) {
            return Err(fault);
        }
        let pages = size.div_ceil(PAGE_SIZE) as usize;
        let first = (address >> PAGE_SHIFT) as usize;
        if first + pages > PAGE_COUNT {
            return Err(fault);
        }
        let unmapped: Vec<usize> = (first..first + pages)
            .filter(|&p| self.page_entry(p) == 0)
            .collect();
        if unmapped.is_empty() {
            return Ok(());
        }
        let (frames, zero_prefix) = self
            .pool
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take_virtual(unmapped.len())
            .ok_or(fault)?;
        let (prefix, fresh) = frames.split_at(zero_prefix);
        for (part, needs_zero) in [(prefix, true), (fresh, false)] {
            for run in contiguous_runs(part) {
                self.prepare_frames(run, needs_zero);
            }
        }
        let pages_state = self.pages_state.clone();
        let _ram_change = pages_state.change_ram_view();
        let mut run: Option<(usize, usize, usize)> = None;
        for (page, frame) in unmapped.into_iter().zip(frames) {
            self.pages[page].store(frame as PageEntry + 1, Ordering::Release);
            run = match run {
                Some((first, first_frame, count))
                    if first + count == page && first_frame + count == frame =>
                {
                    Some((first, first_frame, count + 1))
                }
                Some((first, first_frame, count)) => {
                    self.pages_state.map_virtual(first, first_frame, count);
                    Some((page, frame, 1))
                }
                None => Some((page, frame, 1)),
            };
        }
        if let Some((first, first_frame, count)) = run {
            self.pages_state.map_virtual(first, first_frame, count);
        }
        // New pages of the watched range (a heap growing) are watched from their first store
        if let Some((start, end)) = watched::range() {
            if address < end && address.wrapping_add(size) > start {
                self.mark_watched_range();
            }
        }
        Ok(())
    }

    /// Releases the mapping of a range (the physical pages return to the pool).
    /// Coalesces contiguous virtual runs into a single fastmem `unmap` syscall per run and
    /// clears page table entries before returning frames to the pool under a single lock.
    pub fn unmap(&mut self, address: u32, size: u32) {
        let pages_state = self.pages_state.clone();
        let _ram_change = pages_state.change_ram_view();
        let first = (address >> PAGE_SHIFT) as usize;
        let pages = size.div_ceil(PAGE_SIZE) as usize;
        let windows = (PHYSICAL_64K_BASE >> PAGE_SHIFT) as usize;
        let mut freed = Vec::new();
        let mut run_start = 0usize;
        let mut run_frames: Vec<usize> = Vec::new();
        for page in first..(first + pages).min(windows) {
            let previous = self.pages[page].swap(0, Ordering::AcqRel);
            if let Some(frame) = previous.checked_sub(1) {
                let frame = frame as usize;
                if !run_frames.is_empty() && run_start + run_frames.len() != page {
                    self.pages_state
                        .unmap_virtual_run(run_start, run_frames.len(), &run_frames);
                    run_frames.clear();
                }
                if run_frames.is_empty() {
                    run_start = page;
                }
                run_frames.push(frame);
                self.pages_state
                    .unprotect_gpu_read(frame << PAGE_SHIFT, (frame + 1) << PAGE_SHIFT);
                self.pages_state.clear_wake_pages(frame..frame + 1);
                self.touch_pages(frame..frame + 1);
                freed.push(frame);
            } else if !run_frames.is_empty() {
                self.pages_state
                    .unmap_virtual_run(run_start, run_frames.len(), &run_frames);
                run_frames.clear();
            }
        }
        if !run_frames.is_empty() {
            self.pages_state
                .unmap_virtual_run(run_start, run_frames.len(), &run_frames);
        }
        if !freed.is_empty() {
            let mut pool = self
                .pool
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            for range in contiguous_runs(&freed) {
                pool.release(range);
            }
        }
    }

    /// Copies bytes into guest memory regardless of page permissions (loader, HLE).
    pub fn write_bytes(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
        Memory::write(self, address, data)
    }

    /// Reads a NUL-terminated byte string (at most `limit` bytes).
    pub fn read_c_string(&mut self, address: u32, limit: usize) -> Result<Vec<u8>, MemoryFault> {
        let mut out = Vec::new();
        for offset in 0..limit as u32 {
            match self.read_u8(address.wrapping_add(offset))? {
                0 => break,
                byte => out.push(byte),
            }
        }
        Ok(out)
    }
}

/// Debugging (env `FREY_WATCH_RANGE=<hex address>,<hex length>`): stores into this range of
/// guest addresses are recorded with their time, value and size (`take_watched_writes`); its
/// pages are flagged so generated code's stores reach `Memory` (`mark_watched_range`)
pub mod watched {
    #[derive(Clone, Copy, Debug)]
    pub struct Write {
        pub nanos: u64,
        pub address: u32,
        pub value: u64,
        pub bytes: u8,
    }

    thread_local! {
        static WRITES: std::cell::RefCell<Vec<Write>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// A range set while running (`FREY_WATCH_OBJECT`): packed `(start << 32) | end` (end == 0: none),
    /// stored in one atomic word so readers never observe a torn (start, end) pair.
    static DYNAMIC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// The last write of a code site in the range
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Site {
        pub count: u64,
        pub lr: u32,
        pub address: u32,
        pub value: u64,
        pub bytes: u8,
    }

    static SITES: std::sync::Mutex<Option<frey_gpu::fast_hash::FastMap<u32, Site>>> =
        std::sync::Mutex::new(None);

    /// The code sites that wrote into the range since it was set, by pc
    pub fn sites() -> Vec<(u32, Site)> {
        let sites = SITES.lock().unwrap_or_else(|poison| poison.into_inner());
        let mut list: Vec<_> = sites
            .iter()
            .flatten()
            .map(|(pc, site)| (*pc, *site))
            .collect();
        list.sort_by_key(|(pc, _)| *pc);
        list
    }

    /// Replaces the watched range (the caller flags its pages: `mark_watched_range`)
    pub fn set_range(start: u32, end: u32) {
        *SITES.lock().unwrap_or_else(|poison| poison.into_inner()) = None;
        let packed = (u64::from(start) << 32) | u64::from(end);
        DYNAMIC.store(packed, std::sync::atomic::Ordering::Release);
    }

    /// The watched range (start, end): set while running, else the env's, read once
    pub fn range() -> Option<(u32, u32)> {
        let packed = DYNAMIC.load(std::sync::atomic::Ordering::Acquire);
        let end = packed as u32;
        if end != 0 {
            return Some(((packed >> 32) as u32, end));
        }
        static RANGE: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
        *RANGE.get_or_init(|| {
            let text = std::env::var("FREY_WATCH_RANGE").ok()?;
            let (start, length) = text.split_once(',')?;
            let parse =
                |part: &str| u32::from_str_radix(part.trim().trim_start_matches("0x"), 16).ok();
            let start = parse(start)?;
            Some((start, start.wrapping_add(parse(length)?)))
        })
    }

    /// Ranges longer than this (a heap) keep only the last writers: the per-site table and the
    /// journal's write events take a lock or flood on every store
    const SITES_LIMIT: u32 = 0x1_0000;
    /// Bytes per last-writer entry
    const GRANULE: u32 = 8;

    /// The last store into each 8-byte granule of the watched range: pc << 32 | KTHREAD, and
    /// the time (nanoseconds). Atomic words, no lock: a lock on every store would make guest
    /// threads take turns and hide the races this is for
    static LAST: std::sync::OnceLock<(u32, Box<[std::sync::atomic::AtomicU64]>)> =
        std::sync::OnceLock::new();

    /// The table for the current range (made for the first range: none after a change)
    fn last_table() -> Option<&'static (u32, Box<[std::sync::atomic::AtomicU64]>)> {
        let (start, end) = range()?;
        let table = LAST.get_or_init(|| {
            let granules = (end.wrapping_sub(start) / GRANULE) as usize;
            (
                start,
                (0..granules * 2).map(|_| Default::default()).collect(),
            )
        });
        (table.0 == start).then_some(table)
    }

    fn note_last(address: u32, pc: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some((start, table)) = last_table() else {
            return;
        };
        let index = (address.wrapping_sub(*start) / GRANULE) as usize * 2;
        if index + 1 < table.len() {
            let kthread = crate::system::parallel::current_kthread();
            table[index].store((pc as u64) << 32 | kthread as u64, Relaxed);
            table[index + 1].store(frey_cpu::jit::trace::now_nanos(), Relaxed);
        }
    }

    /// The last store into the granule holding `address`: pc, KTHREAD (0: not on a worker),
    /// nanoseconds; None outside the range or never written since it was set
    pub fn last_write(address: u32) -> Option<(u32, u32, u64)> {
        use std::sync::atomic::Ordering::Relaxed;
        let (start, table) = last_table()?;
        let (range_start, range_end) = range()?;
        if address < range_start || address >= range_end {
            return None;
        }
        let index = (address.wrapping_sub(*start) / GRANULE) as usize * 2;
        let who = table.get(index)?.load(Relaxed);
        let nanos = table.get(index + 1)?.load(Relaxed);
        (who != 0).then_some(((who >> 32) as u32, who as u32, nanos))
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn the_last_store_into_a_granule_names_its_instruction() {
            let previous = super::DYNAMIC.load(std::sync::atomic::Ordering::Acquire);
            super::set_range(0x4010_0000, 0x4010_1000);
            super::note(0x4010_0008, &[1, 2, 3, 4], (0x8200_0010, 0));
            super::note(0x4010_000C, &[5, 6, 7, 8], (0x8200_0020, 0));
            let (pc, kthread, _) = super::last_write(0x4010_000A).expect("written");
            assert_eq!((pc, kthread), (0x8200_0020, 0));
            assert!(super::last_write(0x4010_0010).is_none());
            assert!(super::last_write(0x4010_2000).is_none());
            super::DYNAMIC.store(previous, std::sync::atomic::Ordering::Release);
        }
    }

    /// FREY_WATCH_RANGE_PHYSICAL=1: the range is physical (its low 29 bits are compared), so a
    /// store through any of the physical mirrors (0xA.., 0xC.., 0xE..) counts.
    /// FREY_WATCH_RANGE_VALUE=<hex word>: only stores that carry that 32-bit word.
    fn filters() -> (bool, Option<u32>) {
        static FILTERS: std::sync::OnceLock<(bool, Option<u32>)> = std::sync::OnceLock::new();
        *FILTERS.get_or_init(|| {
            (
                std::env::var_os("FREY_WATCH_RANGE_PHYSICAL").is_some(),
                std::env::var("FREY_WATCH_RANGE_VALUE")
                    .ok()
                    .and_then(|text| u32::from_str_radix(text.trim(), 16).ok()),
            )
        })
    }

    #[inline(always)]
    pub(super) fn note(address: u32, data: &[u8], (pc, lr): (u32, u32)) {
        let Some((start, end)) = range() else { return };
        let (physical, wanted) = filters();
        const PHYSICAL_BITS: u32 = 0x1FFF_FFFF;
        let (compared, start, end) = if physical {
            (
                address & PHYSICAL_BITS,
                start & PHYSICAL_BITS,
                end & PHYSICAL_BITS,
            )
        } else {
            (address, start, end)
        };
        if compared < start || compared >= end {
            return;
        }
        if let Some(wanted) = wanted {
            if !data
                .chunks_exact(4)
                .any(|word| word == wanted.to_be_bytes())
            {
                return;
            }
        }
        note_last(address, pc);
        if end.wrapping_sub(start) > SITES_LIMIT {
            return;
        }
        let mut value = 0u64;
        for byte in data.iter().take(8) {
            value = value << 8 | *byte as u64;
        }
        // Per code site, for the live view (`/writes`) and the log
        let mut sites = SITES.lock().unwrap_or_else(|poison| poison.into_inner());
        let site = sites
            .get_or_insert_with(Default::default)
            .entry(pc)
            .or_default();
        site.count += 1;
        site.lr = lr;
        site.address = address;
        site.value = value;
        site.bytes = data.len() as u8;
        drop(sites);
        let write = Write {
            nanos: frey_cpu::jit::trace::now_nanos(),
            address,
            value,
            bytes: data.len() as u8,
        };
        WRITES.with(|writes| writes.borrow_mut().push(write));
    }

    /// The writes this host thread recorded since the last call
    pub fn take_watched_writes() -> Vec<Write> {
        WRITES.with(|writes| std::mem::take(&mut *writes.borrow_mut()))
    }
}

/// Before a guest store through Memory (interpreter, slow paths, kernel): earlier stores seen
/// first when this host thread orders stores (`frey_cpu::jit::set_ordered_stores`)
#[inline(always)]
fn order_store() {
    if frey_cpu::jit::ordered_stores() {
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    }
}

/// Whether `address` falls in the XMA register window (checked only after a translation fails)
fn is_xma_register(address: u32) -> bool {
    address.wrapping_sub(XMA_REGISTERS_BASE) < XMA_REGISTERS_SIZE
}

/// Whether `address` falls in the GPU register window: a cheap range test so ordinary accesses
/// stay on the direct path (decision F8).
#[inline(always)]
fn is_gpu_register(address: u32) -> bool {
    address.wrapping_sub(GPU_REGISTERS_BASE) < GPU_REGISTERS_SIZE
}

impl GuestMemory {
    /// An XMA register access (`xma`): little-endian words
    fn xma_register_access(
        &mut self,
        address: u32,
        buffer: &mut [u8],
        write: bool,
    ) -> Result<(), MemoryFault> {
        if buffer.len() != 4 || address % 4 != 0 {
            return Err(MemoryFault { address, write });
        }
        let offset = address - XMA_REGISTERS_BASE;
        let shared = self.xma.clone();
        let mut xma = shared.lock().unwrap_or_else(|poison| poison.into_inner());
        if !write {
            let value = xma.read(offset, || self.allocate_xma_array());
            buffer.copy_from_slice(&value.to_le_bytes());
            return Ok(());
        }
        let value = u32::from_le_bytes((&*buffer).try_into().unwrap());
        let enabled = xma.write(offset, value);
        drop(xma);
        if enabled.is_empty() {
            return Ok(());
        }
        // The decoder answers an enable at once, on the thread that wrote it: by the time
        // the write returns the contexts hold what the console's decoder would have put in
        // them within its next fraction of a millisecond
        let decoder = self.xma_decoder.clone();
        let mut decoder = decoder.lock().unwrap_or_else(|poison| poison.into_inner());
        decoder.run(self, &enabled)
    }

    /// The XMA decoder (its counters, for reports)
    pub fn xma_decoder(&self) -> MutexGuard<'_, xma_decoder::XmaDecoder> {
        self.xma_decoder
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Changes XMA context `number` while the decoder is off every context, then lets it go on
    /// as `then` says: the kernel's XMA calls (`hle::xboxkrnl::xma`)
    pub(crate) fn with_xma_context<T>(
        &mut self,
        number: u32,
        change: impl FnOnce(&mut Self) -> Result<T, MemoryFault>,
        then: xma_decoder::Then,
    ) -> Result<T, MemoryFault> {
        let decoder = self.xma_decoder.clone();
        let mut decoder = decoder.lock().unwrap_or_else(|poison| poison.into_inner());
        let result = change(self)?;
        if then == xma_decoder::Then::Decode && self.xma().enabled.contains(&number) {
            decoder.run(self, &[number])?;
        }
        Ok(result)
    }

    /// The XMA context array's physical address, allocated when first needed
    pub fn xma_context_array(&mut self) -> u32 {
        let array = self.xma().array;
        if array != 0 {
            return array;
        }
        let array = self.allocate_xma_array();
        self.xma().array = array;
        array
    }

    /// Physical memory for the XMA context array
    fn allocate_xma_array(&mut self) -> u32 {
        let size = xma::CONTEXT_COUNT * xma::CONTEXT_BYTES;
        self.allocate_physical_range(size, PAGE_SIZE, 0, u32::MAX)
            .expect("physical memory for the XMA context array")
    }

    /// MMIO access: whole aligned registers only
    fn gpu_register_access(
        &mut self,
        address: u32,
        length: usize,
        write: bool,
    ) -> Result<u32, MemoryFault> {
        if length != 4 || address % 4 != 0 {
            return Err(MemoryFault { address, write });
        }
        Ok((address - GPU_REGISTERS_BASE) / 4)
    }
}

/// A GPU address as a physical offset (`frey_gpu::bus::physical_address`).
fn gpu_address(address: u32) -> usize {
    frey_gpu::bus::physical_address(address) as usize
}

impl GpuBus for GuestMemory {
    fn read_physical(&mut self, physical: u32) -> u32 {
        let start = gpu_address(physical);
        u32::from_be_bytes(self.physical[start..start + 4].try_into().unwrap())
    }

    fn write_physical(&mut self, physical: u32, value: u32) {
        if self.watch == Some(physical & PHYSICAL_MASK & !3) {
            self.watch_log.push((true, value));
        }
        let start = gpu_address(physical);
        self.store_ram(start, &value.to_be_bytes());
        self.touch(start, 4);
    }

    fn registers(&mut self) -> &mut Registers {
        &mut self.gpu_registers
    }

    fn shared_registers(&self) -> Option<&Registers> {
        Some(&self.gpu_registers)
    }

    fn read_bytes(&mut self, physical: u32, out: &mut [u8]) {
        let start = gpu_address(physical);
        let end = (start + out.len()).min(PHYSICAL_SIZE);
        out[..end - start].copy_from_slice(&self.physical[start..end]);
        out[end - start..].fill(0);
    }

    fn physical_bytes(&self, physical: u32, length: usize) -> Option<&[u8]> {
        let start = gpu_address(physical);
        self.physical.get(start..start.checked_add(length)?)
    }

    fn watch(&mut self, physical: u32, length: u32) {
        let start = gpu_address(physical);
        let end = (start + length.max(1) as usize).min(PHYSICAL_SIZE);
        self.pages_state.watch(start, end);
    }

    fn watch_as(&mut self, holds: frey_gpu::bus::Watched, physical: u32, length: u32) {
        let start = gpu_address(physical);
        let end = (start + length.max(1) as usize).min(PHYSICAL_SIZE);
        self.pages_state.watch_as(start, end, holds);
    }

    fn take_dirty(&mut self, physical: u32, length: u32) -> bool {
        let start = gpu_address(physical);
        let end = (start + length.max(1) as usize).min(PHYSICAL_SIZE);
        self.pages_state.take_dirty(start, end)
    }

    fn gpu_epoch(&self) -> Option<u64> {
        Some(self.pages_state.gpu_epoch())
    }

    fn watch_for_textures(&mut self, physical: u32, length: u32) {
        let start = gpu_address(physical);
        let end = (start + length.max(1) as usize).min(PHYSICAL_SIZE);
        if end > start {
            self.pages_state.watch_for_textures(start, end);
        }
    }

    fn protect_gpu_read(&mut self, physical: u32, length: u32) {
        let start = gpu_address(physical);
        let end = (start + length.max(1) as usize).min(PHYSICAL_SIZE);
        if end > start {
            self.pages_state.protect_gpu_read(start, end);
        }
    }

    fn unprotect_gpu_read(&mut self, physical: u32, length: u32) {
        let start = gpu_address(physical);
        let end = (start + length.max(1) as usize).min(PHYSICAL_SIZE);
        if end > start {
            self.pages_state.unprotect_gpu_read(start, end);
        }
    }

    fn gpu_store_done(&mut self, physical: u32, length: u32, textures: bool) {
        self.pages_state
            .gpu_store_done(gpu_address(physical), length as usize, textures);
    }

    fn has_gpu_read(&self, physical: u32, length: u32) -> bool {
        let start = gpu_address(physical);
        let end = (start + length.max(1) as usize).min(PHYSICAL_SIZE);
        end > start && self.pages_state.has_gpu_read(start, end)
    }

    fn texture_epoch(&self) -> Option<u64> {
        Some(self.pages_state.texture_epoch())
    }

    fn tracked_range_version(&self, physical: u32, length: u32) -> Option<u32> {
        self.pages_state
            .tracked_range_version(gpu_address(physical), length)
    }

    fn range_version(&self, physical: u32, length: u32) -> Option<u32> {
        let start = gpu_address(physical).min(PHYSICAL_SIZE);
        let end = (start + length.max(1) as usize).min(PHYSICAL_SIZE);
        Some(if end > start {
            self.pages_state.range_version(start, end)
        } else {
            0
        })
    }

    fn write_bytes(&mut self, physical: u32, data: &[u8]) {
        let start = gpu_address(physical);
        let end = (start + data.len()).min(PHYSICAL_SIZE);
        let first = start >> PAGE_SHIFT;
        let last = (end.max(start + 1) - 1) >> PAGE_SHIFT;
        self.store_ram(start, &data[..end - start]);
        self.touch_pages(first..last + 1);
    }
}

impl GuestMemory {
    #[inline]
    fn store_ram(&mut self, start: usize, data: &[u8]) {
        self.pages_state
            .writing(self.physical.as_mut_ptr_shared(), start, data.len(), || {
                let target = &mut self.physical[start..start + data.len()];
                // SAFETY: the slice is as long as the data
                unsafe { single_store::store(target.as_mut_ptr(), data) };
            });
    }

    /// Copies guest bytes at `address` into `buffer`, page by page, without allocating.
    fn read_slow(&self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault> {
        let mut done = 0usize;
        while done < buffer.len() {
            let current = address.wrapping_add(done as u32);
            let in_page = (PAGE_SIZE - (current & (PAGE_SIZE - 1))) as usize;
            let chunk = in_page.min(buffer.len() - done);
            let start = self.translate(current, false)?;
            self.ensure_cpu_accessible(start, chunk);
            buffer[done..done + chunk].copy_from_slice(&self.physical[start..start + chunk]);
            done += chunk;
        }
        Ok(())
    }

    fn write_slow(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
        // Translate every page first so a fault leaves memory unchanged
        let mut done = 0usize;
        while done < data.len() {
            let current = address.wrapping_add(done as u32);
            let in_page = (PAGE_SIZE - (current & (PAGE_SIZE - 1))) as usize;
            self.translate(current, true)?;
            done += in_page.min(data.len() - done);
        }
        let mut done = 0usize;
        while done < data.len() {
            let current = address.wrapping_add(done as u32);
            let in_page = (PAGE_SIZE - (current & (PAGE_SIZE - 1))) as usize;
            let chunk = in_page.min(data.len() - done);
            let start = self.translate(current, true)?;
            self.ensure_cpu_accessible(start, chunk);
            self.store_ram(start, &data[done..done + chunk]);
            self.touch(start, chunk);
            done += chunk;
        }
        Ok(())
    }

    /// Debugging aid (`FREY_WATCH_VALUE`): one more write of a watched value at its code site.
    #[cold]
    fn note_watched_value(&mut self, address: u32, value: u32) {
        let (pc, lr) = self.watch_instruction;
        if let Some(site) = self
            .watch_value_sites
            .iter_mut()
            .find(|site| site.pc == pc && site.lr == lr)
        {
            site.count += 1;
        } else if self.watch_value_sites.len() < WATCH_VALUE_SITES {
            eprintln!(
                "watched value {value:08X} at {address:08X}: new site pc {pc:08X} lr {lr:08X}"
            );
            self.watch_value_sites.push(WatchedValueSite {
                pc,
                lr,
                address,
                value,
                count: 1,
            });
        }
    }

    /// Debugging aid (`FREY_WATCH`): records CPU writes covering the watched word.
    #[cold]
    fn record_watch(&mut self, address: u32, data: &[u8]) {
        let Some(watch) = self.watch else { return };
        for (offset, word) in data.chunks_exact(4).enumerate() {
            let target = address.wrapping_add(4 * offset as u32);
            if let Some((low, high)) = self.watch_value {
                let value = u32::from_be_bytes(word.try_into().unwrap());
                if (low..=high).contains(&value) {
                    self.note_watched_value(target, value);
                }
            }
            // The watched word as a physical address, or as the virtual address itself
            if Self::is_physical_window(target) && window_to_physical(target) & !3 == watch
                || self.translate(target, false).ok() == Some(watch as usize)
                || target & !3 == watch
            {
                let value = u32::from_be_bytes(word.try_into().unwrap());
                self.watch_log.push((false, value));
                let (pc, lr) = self.watch_instruction;
                self.watch_sites.push((pc, lr, value));
            }
        }
    }

    /// Share the address translation and GPU ownership check between ordinary reads
    /// and restartable loads. Only the first page can suspend the instruction.
    #[inline(always)]
    fn read_access<E: From<MemoryFault>>(
        &mut self,
        address: u32,
        buffer: &mut [u8],
        pending: Option<fn(u32) -> E>,
    ) -> Result<(), E> {
        if is_gpu_register(address) {
            let register = self.gpu_register_access(address, buffer.len(), false)?;
            buffer.copy_from_slice(&self.gpu_registers.get(register).to_be_bytes());
            return Ok(());
        }
        let start = match self.translate(address, false) {
            Ok(start) => start,
            Err(_) if is_xma_register(address) => {
                return self
                    .xma_register_access(address, buffer, false)
                    .map_err(Into::into);
            }
            Err(fault) => return Err(fault.into()),
        };
        let page = start >> PAGE_SHIFT;
        if !buffer.is_empty() && self.pages_state.has_gpu_read_page(page) {
            if let Some(wait) = pending {
                return Err(wait(page as u32));
            }
            self.materialize_gpu_pages(page, page);
        }
        let left = (PAGE_SIZE - (address & (PAGE_SIZE - 1))) as usize;
        if buffer.len() <= left {
            buffer.copy_from_slice(&self.physical[start..start + buffer.len()]);
        } else {
            buffer[..left].copy_from_slice(&self.physical[start..start + left]);
            self.read_slow(address.wrapping_add(left as u32), &mut buffer[left..])?;
        }
        Ok(())
    }

    #[inline(always)]
    fn write_array<const N: usize>(
        &mut self,
        address: u32,
        bytes: [u8; N],
    ) -> Result<(), MemoryFault> {
        if is_gpu_register(address) || self.watch.is_some() {
            return Memory::write(self, address, &bytes);
        }
        order_store();
        watched::note(address, &bytes, self.watch_instruction);
        if (address & (PAGE_SIZE - 1)) as usize + N <= PAGE_SIZE as usize {
            let Ok(start) = self.translate(address, true) else {
                return Memory::write(self, address, &bytes);
            };
            self.ensure_cpu_accessible(start, N);
            self.store_ram(start, &bytes);
            self.touch_page(start);
            Ok(())
        } else {
            self.write_slow(address, &bytes)
        }
    }
}

impl Memory for GuestMemory {
    #[inline(always)]
    fn load(&mut self, address: u32, buffer: &mut [u8]) -> Result<(), LoadError> {
        self.read_access(
            address,
            buffer,
            self.defer_loads.then_some(LoadError::Pending),
        )
    }

    #[inline(always)]
    fn read(&mut self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault> {
        self.read_access(address, buffer, None)
    }

    fn store_faulted(&mut self, address: u32, entered: u64) -> bool {
        if let Ok(start) = self.translate(address, true) {
            self.pages_state
                .store_faulted(start >> PAGE_SHIFT, address, entered)
        } else {
            false
        }
    }

    fn load_faulted(&mut self, address: u32) -> bool {
        if let Ok(start) = self.translate(address, false) {
            self.pages_state.load_faulted(start >> PAGE_SHIFT, address)
        } else {
            false
        }
    }

    #[inline(always)]
    fn note_instruction(&mut self, pc: u32, lr: u32) {
        if self.watch.is_some() || watched::range().is_some() {
            self.watch_instruction = (pc, lr);
        }
    }

    fn direct_ram_epoch(&self) -> Option<u64> {
        self.pages_state.direct_ram_epoch()
    }

    #[inline]
    fn with_direct_ram_words<T>(
        &self,
        address: u32,
        count: usize,
        access: impl FnOnce(&[AtomicU32]) -> T,
    ) -> Option<T> {
        if self.watch.is_some() || watched::range().is_some() || is_xma_register(address) {
            return None;
        }
        let (page, words) = self.ram_words_allowing(address, count, 0)?;
        self.pages_state.with_unpinned_page(page, || access(words))
    }

    fn watch_code(&mut self, address: u32) -> Result<(), MemoryFault> {
        let start = self.translate(address, false)?;
        self.pages_state.mark_code(start >> PAGE_SHIFT);
        Ok(())
    }

    #[inline(always)]
    fn code_epoch(&self) -> u64 {
        self.pages_state.code_epoch()
    }

    fn code_epoch_counter(&self) -> Option<Arc<std::sync::atomic::AtomicU64>> {
        Some(self.pages_state.code_epoch_counter())
    }

    fn fast_tables(&mut self) -> Option<FastTables> {
        // The write watch sees every CPU store only through `write`
        if self.watch.is_some() {
            return None;
        }
        Some(FastTables {
            pages: self.pages.as_ptr().cast::<u32>(),
            physical: self.physical.as_mut_ptr(),
            code_pages: self.pages_state.flags_pointer(),
            fastmem: self.pages_state.fastmem_base(),
        })
    }

    /// Atomic on the host (guest threads run on several host threads, `System::run_parallel`):
    /// aligned words and doublewords of RAM; anything else as read, compare and write
    fn compare_exchange(
        &mut self,
        address: u32,
        size: usize,
        expected: u64,
        new: u64,
    ) -> Result<bool, MemoryFault> {
        use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
        let aligned = matches!(size, 4 | 8) && address as usize % size == 0;
        let start = match self.translate(address, true) {
            Ok(start) if aligned && !is_gpu_register(address) => start,
            _ => {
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
                return Ok(true);
            }
        };
        // SAFETY: an aligned word inside physical memory (translate); other host threads
        // access it only atomically or as plain guest stores, as the console's cores would
        self.ensure_cpu_accessible(start, size);
        let swapped =
            self.pages_state
                .writing(self.physical.as_mut_ptr_shared(), start, size, || unsafe {
                    let pointer = self.physical.as_mut_ptr().add(start);
                    match size {
                        4 => AtomicU32::from_ptr(pointer.cast())
                            .compare_exchange(
                                (expected as u32).to_be(),
                                (new as u32).to_be(),
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok(),
                        _ => AtomicU64::from_ptr(pointer.cast())
                            .compare_exchange(
                                expected.to_be(),
                                new.to_be(),
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok(),
                    }
                });
        if swapped {
            let bytes = new.to_be_bytes();
            watched::note(address, &bytes[8 - size..], self.watch_instruction);
            if self.watch.is_some() {
                let bytes = new.to_be_bytes();
                self.record_watch(address, &bytes[8 - size..]);
            }
            self.touch_page(start);
        }
        Ok(swapped)
    }

    fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
        if is_gpu_register(address) {
            let register = self.gpu_register_access(address, data.len(), true)?;
            let value = u32::from_be_bytes(data.try_into().unwrap());
            if register == frey_gpu::registers::CP_RB_WPTR {
                self.gpu_registers.publish_ring_pointer(value);
            } else {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                self.gpu_registers.set(register, value);
            }
            // Debugging (env FREY_TRACE_GPU_WRITE=<hex register>): CPU writes of that register
            if trace_gpu_write() == Some(register) {
                eprintln!("gpu register {register:04X} written {value:08X} by the CPU");
            }
            if let Some(address) = self.gpu_registers.scratch_mirror(register) {
                GpuBus::write_physical(self, address, value);
            }
            // New ring packets (CP_RB_WPTR) or a register a wait packet may wait for
            if let Some(thread) = &self.gpu_kick {
                thread.unpark();
            }
            return Ok(());
        }
        if self.watch.is_some() {
            self.record_watch(address, data);
        }
        order_store();
        watched::note(address, data, self.watch_instruction);
        if (address & (PAGE_SIZE - 1)) as usize + data.len() <= PAGE_SIZE as usize {
            let start = match self.translate(address, true) {
                Ok(start) => start,
                Err(_) if is_xma_register(address) => {
                    let mut word = [0u8; 4];
                    word[..data.len().min(4)].copy_from_slice(&data[..data.len().min(4)]);
                    let length = data.len();
                    return self
                        .xma_register_access(address, &mut word[..length.min(4)], true)
                        .and(if length == 4 {
                            Ok(())
                        } else {
                            Err(MemoryFault {
                                address,
                                write: true,
                            })
                        });
                }
                Err(fault) => return Err(fault),
            };
            self.ensure_cpu_accessible(start, data.len());
            self.store_ram(start, data);
            // After the bytes: a woken GPU thread reads the new value (PAGE_WAKE)
            self.touch_page(start);
            return Ok(());
        }
        self.write_slow(address, data)
    }

    #[inline(always)]
    fn write_u8(&mut self, address: u32, value: u8) -> Result<(), MemoryFault> {
        self.write_array(address, [value])
    }

    #[inline(always)]
    fn write_u16(&mut self, address: u32, value: u16) -> Result<(), MemoryFault> {
        self.write_array(address, value.to_be_bytes())
    }

    #[inline(always)]
    fn write_u32(&mut self, address: u32, value: u32) -> Result<(), MemoryFault> {
        self.write_array(address, value.to_be_bytes())
    }

    #[inline(always)]
    fn write_u64(&mut self, address: u32, value: u64) -> Result<(), MemoryFault> {
        self.write_array(address, value.to_be_bytes())
    }

    #[inline(always)]
    fn write_u128(&mut self, address: u32, value: u128) -> Result<(), MemoryFault> {
        self.write_array(address, value.to_be_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_to_decoded_code_change_the_code_epoch() {
        let mut memory = GuestMemory::new();
        memory.map(0x8200_0000, SIZE_64K).unwrap();
        memory.write_u32(0x8200_0000, 0x6000_0000).unwrap();
        memory.watch_code(0x8200_0000).unwrap();
        let epoch = memory.code_epoch();
        // Another page: no change
        memory.write_u32(0x8200_2000, 1).unwrap();
        assert_eq!(memory.code_epoch(), epoch);
        // Same physical page through the 4K physical window alias, as the GPU would
        let physical = memory.translate(0x8200_0000, false).unwrap() as u32;
        memory.write_physical(physical + 8, 2);
        assert_ne!(memory.code_epoch(), epoch);
    }

    #[test]
    fn unmapped_virtual_pages_fault() {
        let mut memory = GuestMemory::new();
        assert!(memory.read_u32(0x4000_0000).is_err());
        memory.map(0x4000_0000, SIZE_64K).unwrap();
        memory.write_u32(0x4000_FFFC, 0x1234_5678).unwrap();
        assert_eq!(memory.read_u32(0x4000_FFFC).unwrap(), 0x1234_5678);
    }

    #[test]
    fn accesses_cross_pages() {
        let mut memory = GuestMemory::new();
        memory.map(0x8200_0000, 2 * PAGE_SIZE).unwrap();
        memory
            .write_u64(0x8200_0FFC, 0x0102_0304_0506_0708)
            .unwrap();
        assert_eq!(memory.read_u64(0x8200_0FFC).unwrap(), 0x0102_0304_0506_0708);
    }

    #[test]
    fn restartable_load_only_defers_on_the_first_page() {
        let mut memory = GuestMemory::new();
        let address = 0xc000_0ffc;
        let value = 0x0102_0304_0506_0708u64;
        memory.write_u64(address, value).unwrap();
        // Without a queue the synchronous path lifts a read trap immediately.
        memory.defer_loads = true;
        memory.protect_gpu_read(0xffc, 8);
        let mut bytes = [0; 8];
        assert_eq!(memory.load(address, &mut bytes), Err(LoadError::Pending(0)));
        assert_eq!(bytes, [0; 8]);
        memory.unprotect_gpu_read(0xffc, 4);
        assert_eq!(memory.load_array(address), Ok(value.to_be_bytes()));
        assert!(!memory.pages_state.has_gpu_read_page(1));

        let mmio = GPU_REGISTERS_BASE + 0x714;
        memory.write_u32(mmio, 42).unwrap();
        assert_eq!(memory.load_array(mmio), Ok(42u32.to_be_bytes()));
        for address in [mmio, XMA_REGISTERS_BASE, 0x4000_0000] {
            let fault = MemoryFault {
                address,
                write: false,
            };
            assert_eq!(
                memory.load_array::<1>(address),
                Err(LoadError::Fault(fault))
            );
        }
    }

    #[test]
    fn physical_windows_alias_the_same_ram() {
        let mut memory = GuestMemory::new();
        memory.write_u32(0xA000_1000, 7).unwrap();
        assert_eq!(memory.read_u32(0xC000_1000).unwrap(), 7);
    }

    #[test]
    fn cpu_scan_observes_alias_writes_and_respects_code_watches() {
        let mut memory = GuestMemory::new();
        let mut alias = memory.view();
        let a = 0xA000_1000;
        let b = 0xC000_1000;
        memory.write_u32(a, 7).unwrap();
        let read = || {
            memory.with_direct_ram_words(a, 1, |words| {
                u32::from_be(words[0].load(std::sync::atomic::Ordering::Acquire))
            })
        };
        assert_eq!(read(), Some(7));
        alias.write_u32(b, 11).unwrap();
        assert_eq!(read(), Some(11));
        assert!(memory.with_direct_ram_words(a + 2, 1, |_| ()).is_none());
        assert!(memory
            .with_direct_ram_words(a + 4, usize::MAX / 4, |_| ())
            .is_none());
        assert!(memory
            .with_direct_ram_words(a + PAGE_SIZE - 4, 2, |_| ())
            .is_none());
        assert!(memory
            .with_direct_ram_words(GPU_REGISTERS_BASE, 1, |_| ())
            .is_none());
        alias.watch_code(b).unwrap();
        assert_eq!(read(), None);
    }

    #[test]
    fn physical_ranges_are_aligned_and_disjoint() {
        let mut memory = GuestMemory::new();
        let a = memory
            .allocate_physical_range(0x1_0000, 0x1_0000, 0, u32::MAX)
            .unwrap();
        let b = memory
            .allocate_physical_range(0x1000, 0x1_0000, 0, u32::MAX)
            .unwrap();
        assert_eq!(a % 0x1_0000, 0);
        assert_eq!(b, a - 0x1_0000);
        assert!(memory
            .allocate_physical_range(PHYSICAL_SIZE as u32, 0, 0, u32::MAX)
            .is_none());
    }

    #[test]
    fn gpu_registers_are_reached_through_the_mmio_window() {
        let mut memory = GuestMemory::new();
        memory.write_u32(GPU_REGISTERS_BASE + 0x714, 5).unwrap();
        assert_eq!(memory.gpu_registers.get(0x1C5), 5);
        assert_eq!(memory.read_u32(GPU_REGISTERS_BASE + 0x714).unwrap(), 5);
        assert!(memory.read_u8(GPU_REGISTERS_BASE).is_err());
    }

    #[test]
    fn a_running_command_processor_sees_packets_published_without_a_wakeup() {
        use frey_gpu::command_processor::CommandProcessor;
        use frey_gpu::pm4::opcodes::MEM_WRITE;
        use frey_gpu::registers::CP_RB_WPTR;

        const PACKETS: u32 = 128;
        let mut memory = GuestMemory::new();
        let mut bus = memory.gpu_view();
        let (ready, started) = std::sync::mpsc::channel();
        let gpu = std::thread::spawn(move || {
            let mut cp = CommandProcessor::default();
            cp.set_ring(0x1000, 512);
            cp.process(&mut bus);
            ready.send(()).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while cp.read_pointer != 3 * PACKETS {
                assert!(std::time::Instant::now() < deadline);
                cp.process(&mut bus);
                std::thread::yield_now();
            }
            for i in 0..PACKETS {
                assert_eq!(bus.read_physical(0x2000 + i * 4), i + 1);
            }
        });
        started.recv().unwrap();
        // Each packet has its own storage. Only the MMIO tail publishes its payload.
        for i in 0..PACKETS {
            let words = [
                0xc001_0000 | (u32::from(MEM_WRITE) << 8),
                0x2002 + i * 4,
                i + 1,
            ];
            for (j, word) in words.into_iter().enumerate() {
                memory
                    .write_u32(0xA000_1000 + 12 * i + 4 * j as u32, word)
                    .unwrap();
            }
            memory
                .write_u32(GPU_REGISTERS_BASE + 4 * CP_RB_WPTR, 3 * (i + 1))
                .unwrap();
        }
        gpu.join().unwrap();
    }

    #[test]
    fn the_4k_window_is_one_page_higher() {
        let mut memory = GuestMemory::new();
        memory.write_u32(0xA000_2000, 9).unwrap();
        assert_eq!(memory.read_u32(0xE000_1000).unwrap(), 9);
        assert_eq!(physical_to_window(0x2000, PHYSICAL_4K_BASE), 0xE000_1000);
        assert_eq!(window_to_physical(0xE000_1000), 0x2000);
    }

    /// UFC Undisputed 3's start: one block up to 4 MiB below the top of RAM with its image and
    /// heaps mapped, then the first small block of that range through the 4 KiB window
    #[test]
    fn virtual_pages_leave_the_top_to_physical_ranges() {
        const LOW: u32 = 0x12F0_0000;
        const HIGH: u32 = 0x1FC0_0000;
        let mut memory = GuestMemory::new();
        memory.map(0x8200_0000, 0x180_0000).unwrap();
        let block = memory
            .allocate_physical_range(HIGH - LOW, 0x1_0000, LOW, HIGH)
            .unwrap();
        assert_eq!(block, LOW);
        memory.free_physical_range(block, HIGH - LOW);
        let small = memory
            .allocate_physical_range(0x12C0, PAGE_SIZE, LOW, HIGH)
            .unwrap();
        let address = physical_to_window(small, PHYSICAL_4K_BASE);
        assert!(address & 0x1FFF_FFFF >= LOW);
    }

    #[test]
    fn virtual_pages_take_scattered_frames_without_a_contiguous_run() {
        let mut memory = GuestMemory::new();
        // Every other 64 KiB of RAM taken: no free run of two 64 KiB blocks is left
        let blocks = PHYSICAL_SIZE as u32 / 0x1_0000;
        for block in 0..blocks {
            assert!(memory
                .allocate_physical_range(
                    0x1_0000,
                    0x1_0000,
                    block * 0x1_0000,
                    block * 0x1_0000 + 0x1_0000
                )
                .is_some());
        }
        for block in (0..blocks).step_by(2) {
            memory.free_physical_range(block * 0x1_0000, 0x1_0000);
        }
        memory.map(0x4000_0000, 0x2_0000).unwrap();
        assert!(memory.is_mapped(0x4000_0000));
        assert!(memory.is_mapped(0x4001_F000));
    }

    #[test]
    fn virtual_pages_spare_a_freed_physical_block() {
        const BLOCK: u32 = 0x1C00_0000;
        const BLOCK_SIZE: u32 = 0x10_0000;
        let mut memory = GuestMemory::new();
        // The title takes a block at the top of RAM by its exact address and frees it
        let high = PHYSICAL_SIZE as u32;
        let block = memory
            .allocate_physical_range(high - BLOCK, 0, BLOCK, high)
            .unwrap();
        memory.free_physical_range(block, high - BLOCK);
        // Virtual memory mapped meanwhile goes elsewhere: the exact pieces are taken again
        memory.map(0x4000_0000, BLOCK_SIZE).unwrap();
        assert!(memory.translate(0x4000_0000, false).unwrap() < BLOCK as usize);
        assert_eq!(
            memory.allocate_physical_range(BLOCK_SIZE, 0, BLOCK, BLOCK + BLOCK_SIZE),
            Some(BLOCK)
        );
    }

    #[test]
    fn unmapping_frees_pages() {
        let mut memory = GuestMemory::new();
        memory.map(0x1000_0000, PAGE_SIZE).unwrap();
        memory.unmap(0x1000_0000, PAGE_SIZE);
        assert!(!memory.is_mapped(0x1000_0000));
    }

    #[test]
    fn growing_into_fresh_ram_clears_all_bytes_of_recycled_pages() {
        let mut memory = GuestMemory::new();
        let base = 0x1000_0000;
        let old = 65 * PAGE_SIZE;
        memory.map(base, old).unwrap();
        memory.write(base, &vec![0xa5; old as usize]).unwrap();
        memory.unmap(base, old);
        let larger = old + 4 * PAGE_SIZE;
        memory.map(base, larger).unwrap();
        let mut contents = vec![0xff; larger as usize];
        memory.read(base, &mut contents).unwrap();
        assert!(contents.iter().all(|&b| b == 0));
    }

    #[test]
    fn freeing_physical_range_returns_and_zeroes_pages_on_reuse() {
        let mut memory = GuestMemory::new();
        let a = memory
            .allocate_physical_range(0x1_0000, 0x1_0000, 0, u32::MAX)
            .unwrap();
        let used_after_alloc = memory.physical_pages_used();
        memory
            .write_u32(PHYSICAL_64K_BASE | a, 0xDEAD_BEEF)
            .unwrap();
        memory.free_physical_range(a, 0x1_0000);
        assert_eq!(memory.physical_pages_used(), used_after_alloc - 16);
        let b = memory
            .allocate_physical_range(0x1_0000, 0x1_0000, 0, u32::MAX)
            .unwrap();
        assert_eq!(b, a);
        assert_eq!(memory.read_u32(PHYSICAL_64K_BASE | b).unwrap(), 0);
    }

    #[test]
    fn gpu_read_trap_materializes_on_first_cpu_access_and_preserves_partial_write() {
        use std::sync::atomic::AtomicUsize;

        struct FakeRenderer {
            calls: Arc<AtomicUsize>,
            value: u32,
        }
        impl frey_gpu::renderer::Renderer for FakeRenderer {
            fn draw(
                &mut self,
                _: &mut dyn GpuBus,
                _: &frey_gpu::renderer::Draw,
            ) -> Result<(), String> {
                Ok(())
            }
            fn materialize_gpu_read(&mut self, bus: &mut dyn GpuBus, physical: u32) {
                self.calls.fetch_add(1, Ordering::Relaxed);
                let page = physical & !0xFFF;
                bus.write_physical(page, self.value);
                bus.unprotect_gpu_read(page, 4096);
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let mut processor = frey_gpu::command_processor::CommandProcessor::default();
        processor.renderer = Some(Box::new(FakeRenderer {
            calls: calls.clone(),
            value: 0xCAFE_BABE,
        }));
        let processor = Arc::new(Mutex::new(processor));

        let mut memory = GuestMemory::new();
        memory.attach_gpu_readback(processor);
        let addr = memory
            .allocate_physical_range(0x2000, 0x1000, 0, u32::MAX)
            .unwrap();

        // 1. CPU read traps once, materializes 0xCAFE_BABE, and lifts PAGE_GPU_READ.
        GpuBus::protect_gpu_read(&mut memory, addr, 0x1000);
        assert!(GpuBus::has_gpu_read(&memory, addr, 0x1000));
        assert_eq!(
            memory.read_u32(PHYSICAL_64K_BASE | addr).unwrap(),
            0xCAFE_BABE
        );
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(!GpuBus::has_gpu_read(&memory, addr, 0x1000));
        // Second read hits fast path without invoking the renderer again.
        assert_eq!(
            memory.read_u32(PHYSICAL_64K_BASE | addr).unwrap(),
            0xCAFE_BABE
        );
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // 2. Partial CPU write traps first so unwritten bytes in the page keep GPU data.
        let page2 = addr + 0x1000;
        GpuBus::protect_gpu_read(&mut memory, page2, 0x1000);
        memory
            .write_u8(PHYSICAL_64K_BASE | (page2 + 3), 0x42)
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(!GpuBus::has_gpu_read(&memory, page2, 0x1000));
        assert_eq!(
            memory.read_u32(PHYSICAL_64K_BASE | page2).unwrap(),
            0xCAFE_BA42
        );
    }

    #[test]
    fn freeing_physical_range_clears_gpu_read_protection_without_materializing() {
        use std::sync::atomic::AtomicUsize;

        struct PanicRenderer(Arc<AtomicUsize>);
        impl frey_gpu::renderer::Renderer for PanicRenderer {
            fn draw(
                &mut self,
                _: &mut dyn GpuBus,
                _: &frey_gpu::renderer::Draw,
            ) -> Result<(), String> {
                Ok(())
            }
            fn materialize_gpu_read(&mut self, _: &mut dyn GpuBus, _: u32) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let mut processor = frey_gpu::command_processor::CommandProcessor::default();
        processor.renderer = Some(Box::new(PanicRenderer(calls.clone())));
        let mut memory = GuestMemory::new();
        memory.attach_gpu_readback(Arc::new(Mutex::new(processor)));

        let addr = memory
            .allocate_physical_range(0x1_0000, 0x1_0000, 0, u32::MAX)
            .unwrap();
        GpuBus::protect_gpu_read(&mut memory, addr, 0x1_0000);
        assert!(GpuBus::has_gpu_read(&memory, addr, 0x1_0000));
        memory.free_physical_range(addr, 0x1_0000);
        assert!(!GpuBus::has_gpu_read(&memory, addr, 0x1_0000));
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }
}

/// FREY_TRACE_GPU_WRITE (hex register), read once
fn trace_gpu_write() -> Option<u32> {
    static REGISTER: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *REGISTER.get_or_init(|| {
        std::env::var("FREY_TRACE_GPU_WRITE")
            .ok()
            .and_then(|text| u32::from_str_radix(&text, 16).ok())
    })
}

#[cfg(test)]
mod audit_frey_memory {
    use super::*;

    /// Views share RAM, and a store-conditional's compare-exchange is atomic across host
    /// threads: two threads incrementing one word through their own views lose no update.
    #[test]
    fn views_share_memory_and_compare_exchange_is_atomic() {
        const ADDRESS: u32 = 0x4000_0000;
        const ROUNDS: u64 = 100_000;
        let mut memory = GuestMemory::new();
        memory.map(ADDRESS, PAGE_SIZE).unwrap();
        let views = [memory.view(), memory.view()];
        std::thread::scope(|scope| {
            for view in views {
                scope.spawn(move || increment_many(view, ADDRESS, ROUNDS));
            }
        });
        assert_eq!(memory.read_u32(ADDRESS).unwrap() as u64, 2 * ROUNDS);
    }

    /// `rounds` atomic increments of the word at `address` through `view`
    fn increment_many(mut view: GuestMemory, address: u32, rounds: u64) {
        for _ in 0..rounds {
            atomic_increment(&mut view, address);
        }
    }

    /// One increment as guest code does it with lwarx/stwcx.: read, then compare-exchange,
    /// again while another thread changed the word in between
    fn atomic_increment(view: &mut GuestMemory, address: u32) {
        loop {
            let current = view.read_u32(address).unwrap() as u64;
            if view
                .compare_exchange(address, 4, current, current + 1)
                .unwrap()
            {
                return;
            }
        }
    }

    #[test]
    fn audit_frey_texture_consumers_do_not_steal_dirty_state() {
        let mut memory = GuestMemory::new();
        GpuBus::watch(&mut memory, 0x1000, 64);
        GpuBus::watch(&mut memory, 0x1100, 64);
        Memory::write_u32(&mut memory, 0xA000_1100, 99).unwrap();
        assert!(GpuBus::take_dirty(&mut memory, 0x1000, 64));
        assert!(
            GpuBus::take_dirty(&mut memory, 0x1100, 64),
            "checking texture A must not make stale texture B look current"
        );
    }

    #[test]
    fn audit_frey_read_then_watch_does_not_hide_intervening_write() {
        // The renderer's protocol: watch, then copy. A CPU write right after the copy (or
        // during it) must make the copy stale
        let mut memory = GuestMemory::new();
        Memory::write_u32(&mut memory, 0xA000_1000, 1).unwrap();
        GpuBus::watch(&mut memory, 0x1000, 4);
        let mut snapshot = [0; 4];
        GpuBus::read_bytes(&mut memory, 0x1000, &mut snapshot);
        // CPU turn between the GPU's copy and its next check
        Memory::write_u32(&mut memory, 0xA000_1000, 99).unwrap();
        assert_eq!(u32::from_be_bytes(snapshot), 1);
        assert!(
            GpuBus::take_dirty(&mut memory, 0x1000, 4),
            "the cached snapshot predates the CPU write"
        );
        assert!(!GpuBus::take_dirty(&mut memory, 0x1000, 4), "reported once");
    }

    #[test]
    fn word_restored_by_another_view_still_invalidates_a_sleep() {
        let memory = GuestMemory::new();
        let mut cpu = memory.view();
        let addr = 0xe000_2000;
        cpu.write_u32(addr, 7).unwrap();
        let wakes = Arc::new(AtomicU32::new(0));
        let count = wakes.clone();
        memory.set_poll_waker(Some(Arc::new(move || {
            count.fetch_add(1, Ordering::Relaxed);
        })));
        let guard = memory.observe_word(addr).unwrap();
        assert_eq!(memory.checked_word(addr), Some(7));
        assert!(memory.with_direct_ram_words(addr, 1, |_| ()).is_none());
        assert!(cpu.observe_word(0xc000_3000).is_none());
        cpu.write_u32(0xc000_3000, 8).unwrap();
        cpu.write_u32(0xc000_3000, 7).unwrap();
        assert_eq!(wakes.load(Ordering::Relaxed), 1);
        assert_eq!(memory.peek_u32(addr), Some(7));
        assert!(!guard.unchanged());
        assert_eq!(memory.checked_word(addr), None);
        drop(guard);
        assert!(cpu.observe_word(addr).unwrap().unchanged());
    }

    #[test]
    fn gpu_writes_cancel_only_the_guard_on_their_page() {
        let mut memory = GuestMemory::new();
        let mut gpu = memory.gpu_view();
        let guard = memory.observe_word(0xc000_3000).unwrap();
        let other = memory.observe_word(0xc000_5000).unwrap();
        gpu.write_fence(0x3000, 0);
        assert!(!guard.unchanged());
        assert!(other.unchanged());
        drop(guard);
        assert!(other.unchanged());
    }

    #[test]
    fn remapping_a_word_invalidates_its_poll_guard() {
        let mut memory = GuestMemory::new();
        let address = 0x4000_0000;
        memory.map(address, PAGE_SIZE).unwrap();
        let guard = memory.observe_word(address).unwrap();
        memory.unmap(address, PAGE_SIZE);
        memory.map(address, PAGE_SIZE).unwrap();
        assert!(!guard.unchanged());
        drop(guard);
        assert!(memory.observe_word(address).unwrap().unchanged());
    }
}
