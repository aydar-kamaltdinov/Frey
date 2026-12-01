// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! What the CPU and the GPU share about physical pages: which hold decoded code or GPU
//! resources, which GPU resources were written, and the code epoch. Atomics, so a command
//! processor on its own thread (`GpuView`) and the CPU can both mark and read them.
//!
//! Generated code reads the flag bytes directly (`Memory::fast_tables`): a store to a flagged
//! page takes the slow path, which lands in `PageState::written`. With fastmem
//! (`frey_cpu::fastmem`) generated code does not read them: a flagged page is read-only in
//! every view of it instead, and a store there faults into the same slow path.
//!
//! A write to a GPU resource page clears its PAGE_GPU after counting (the ranges made from it
//! are dirty until each is copied again, which watches it again): later writes need no slow path.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use frey_gpu::bus::GpuBus;
use frey_gpu::registers::Registers;

use frey_cpu::fastmem::Fastmem;

use super::map::*;

/// Page flags: decoded by the CPU / a GPU resource is made from it
pub const PAGE_CODE: u8 = 1 << 0;
pub const PAGE_GPU: u8 = 1 << 1;
/// A wait packet of the GPU thread waits for this page to be written: a write wakes it
pub const PAGE_WAKE: u8 = 1 << 2;
/// Debugging (`GuestMemory::mark_watched_range`): stores take the slow path, which records
/// those in the watched range
pub const PAGE_DEBUG: u8 = 1 << 3;
/// Stores to decoded code named in the log (each drops all compiled code; more are only counted)
const CODE_CHANGES_LOGGED: u64 = 100;

pub struct PageState {
    /// Per physical page: PAGE_CODE, PAGE_GPU
    flags: Box<[AtomicU8]>,
    /// Per GPU resource page: how many times it was written (wrapping)
    gpu_versions: Box<[AtomicU32]>,
    /// Changes whenever any page's GPU version does: a range checked at this count before
    /// has the version it had then (`GpuView::range_version`)
    gpu_epoch: AtomicU64,
    /// Per physical page: watched for a texture (`watch_for_textures`); and the count writes
    /// to such pages change (`texture_epoch`)
    texture_pages: Box<[AtomicBool]>,
    texture_epoch: AtomicU64,
    /// Per watched range (start, end): the pages' version the renderer's copy was made at.
    /// Each range keeps its own: one texture's check no longer took a shared dirty flag
    /// from another made from the same page
    seen: std::sync::Mutex<frey_gpu::fast_hash::FastMap<(usize, usize), u32>>,
    /// Changes when a code page is written or remapped (`Memory::code_epoch`)
    code_epoch: AtomicU64,
    /// The pages marked PAGE_CODE: a code write clears these, not every page's flags
    code_pages: std::sync::Mutex<Vec<u32>>,
    /// The GPU thread, woken by writes to PAGE_WAKE pages
    gpu_thread: std::sync::OnceLock<std::thread::Thread>,
    /// The fastmem reservation, when the host has one: views of flagged pages are read-only
    fastmem: Option<Fastmem>,
    /// Per physical page: the virtual page showing it + 1 (0: none; the physical windows
    /// show every page). Changed and read under `views`
    virtual_page: Box<[AtomicU32]>,
    /// Flag changes that change protection and the mappings, one at a time (fastmem): a
    /// page's protection always follows its flags
    views: std::sync::Mutex<()>,
}

impl Default for PageState {
    fn default() -> Self {
        Self::new(None)
    }
}

impl PageState {
    pub fn new(fastmem: Option<Fastmem>) -> Self {
        let virtual_count = if fastmem.is_some() {
            PHYSICAL_PAGE_COUNT
        } else {
            0
        };
        let state = Self {
            fastmem,
            virtual_page: (0..virtual_count).map(|_| AtomicU32::new(0)).collect(),
            views: Default::default(),
            flags: (0..PHYSICAL_PAGE_COUNT).map(|_| AtomicU8::new(0)).collect(),
            gpu_versions: (0..PHYSICAL_PAGE_COUNT)
                .map(|_| AtomicU32::new(0))
                .collect(),
            gpu_epoch: AtomicU64::new(0),
            texture_pages: (0..PHYSICAL_PAGE_COUNT)
                .map(|_| AtomicBool::new(false))
                .collect(),
            texture_epoch: AtomicU64::new(0),
            seen: Default::default(),
            code_epoch: AtomicU64::new(0),
            code_pages: Default::default(),
            gpu_thread: std::sync::OnceLock::new(),
        };
        if let Some(fastmem) = &state.fastmem {
            // The physical windows: the 64 KiB and 16 MiB ones show physical memory as is, the
            // 4 KiB one a page higher (its last page shows page 0)
            fastmem.map(PHYSICAL_64K_BASE, 0, PHYSICAL_SIZE, true);
            fastmem.map(PHYSICAL_16M_BASE, 0, PHYSICAL_SIZE, true);
            let shifted = PHYSICAL_SIZE - PHYSICAL_4K_OFFSET as usize;
            fastmem.map(PHYSICAL_4K_BASE, PHYSICAL_4K_OFFSET as usize, shifted, true);
            fastmem.map(
                PHYSICAL_4K_BASE + shifted as u32,
                0,
                PHYSICAL_4K_OFFSET as usize,
                true,
            );
        }
        state
    }

    /// The fastmem reservation's base for generated code, or null
    pub fn fastmem_base(&self) -> *mut u8 {
        self.fastmem
            .as_ref()
            .map_or(std::ptr::null_mut(), Fastmem::base)
    }

    /// The physical memory when fastmem holds it
    pub fn fastmem_physical(&self) -> Option<*mut u8> {
        self.fastmem.as_ref().map(Fastmem::physical)
    }

    fn lock_views(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        self.fastmem
            .as_ref()
            .map(|_| self.views.lock().unwrap_or_else(|p| p.into_inner()))
    }

    /// Sets flag bits of a page; a page flagged now becomes read-only (fastmem).
    fn set_flags(&self, page: usize, bits: u8) -> u8 {
        let _views = self.lock_views();
        let old = self.flags[page].fetch_or(bits, Ordering::AcqRel);
        if old == 0 {
            self.protect(page, false);
        }
        old
    }

    /// Clears flag bits of a page; a page with no flags left becomes writable (fastmem).
    fn clear_flags(&self, page: usize, bits: u8) -> u8 {
        let _views = self.lock_views();
        let old = self.flags[page].fetch_and(!bits, Ordering::AcqRel);
        if old != 0 && old & !bits == 0 {
            self.protect(page, true);
        }
        old
    }

    /// Read-only, in every view, the pages of `pages` (in ascending order) that had no flags
    /// and have `bits` now: consecutive pages with one mprotect per view. A watched vertex
    /// buffer or texture spans many pages and four views each: page by page, these calls
    /// were ~3 % of the GPU thread in Fable II
    fn set_flags_pages(&self, pages: &[usize], bits: u8) {
        let Some(fastmem) = &self.fastmem else {
            for &page in pages {
                self.flags[page].fetch_or(bits, Ordering::AcqRel);
            }
            return;
        };
        let _views = self.views.lock().unwrap_or_else(|p| p.into_inner());
        let mut stack = [0usize; 64];
        let mut stack_len = 0usize;
        let mut overflow: Option<Vec<usize>> = None;
        for &page in pages {
            if self.flags[page].fetch_or(bits, Ordering::AcqRel) == 0 {
                if let Some(vec) = &mut overflow {
                    vec.push(page);
                } else if stack_len < stack.len() {
                    stack[stack_len] = page;
                    stack_len += 1;
                } else {
                    let mut vec = Vec::with_capacity(pages.len());
                    vec.extend_from_slice(&stack);
                    vec.push(page);
                    overflow = Some(vec);
                }
            }
        }
        let newly: &[usize] = match &overflow {
            Some(vec) => vec.as_slice(),
            None => &stack[..stack_len],
        };
        if newly.is_empty() {
            return;
        }
        let size = PAGE_SIZE as usize;
        let views: [&dyn Fn(usize) -> Option<u32>; 4] = [
            &|page| Some(PHYSICAL_64K_BASE | ((page << PAGE_SHIFT) as u32)),
            &|page| Some(PHYSICAL_16M_BASE | ((page << PAGE_SHIFT) as u32)),
            &|page| {
                Some(physical_to_window(
                    (page << PAGE_SHIFT) as u32,
                    PHYSICAL_4K_BASE,
                ))
            },
            &|page| {
                self.virtual_page[page]
                    .load(Ordering::Relaxed)
                    .checked_sub(1)
                    .map(|virtual_page| (virtual_page << PAGE_SHIFT) as u32)
            },
        ];
        for view in views {
            // (start, bytes) of the current run of consecutive addresses
            let mut run: Option<(u32, usize)> = None;
            for &page in newly {
                let Some(address) = view(page) else { continue };
                run = match run {
                    Some((start, bytes)) if start as usize + bytes == address as usize => {
                        Some((start, bytes + size))
                    }
                    Some((start, bytes)) => {
                        fastmem.protect(start, bytes, false);
                        Some((address, size))
                    }
                    None => Some((address, size)),
                };
            }
            if let Some((start, bytes)) = run {
                fastmem.protect(start, bytes, false);
            }
        }
    }

    /// Protection of every view of physical page `page` (with `views` held)
    fn protect(&self, page: usize, writable: bool) {
        let Some(fastmem) = &self.fastmem else { return };
        let physical = (page << PAGE_SHIFT) as u32;
        let size = PAGE_SIZE as usize;
        fastmem.protect(PHYSICAL_64K_BASE | physical, size, writable);
        fastmem.protect(PHYSICAL_16M_BASE | physical, size, writable);
        fastmem.protect(
            physical_to_window(physical, PHYSICAL_4K_BASE),
            size,
            writable,
        );
        if let Some(virtual_page) = self.virtual_page[page]
            .load(Ordering::Relaxed)
            .checked_sub(1)
        {
            fastmem.protect(virtual_page << PAGE_SHIFT, size, writable);
        }
    }

    /// Fastmem: shows physical pages `frame..frame + count` at virtual page `page` on (as many
    /// as the page table maps there), writable unless flagged.
    pub fn map_virtual(&self, page: usize, frame: usize, count: usize) {
        let Some(fastmem) = &self.fastmem else { return };
        let _views = self.views.lock().unwrap_or_else(|p| p.into_inner());
        fastmem.map(
            (page << PAGE_SHIFT) as u32,
            frame << PAGE_SHIFT,
            count << PAGE_SHIFT,
            true,
        );
        for index in 0..count {
            self.virtual_page[frame + index].store((page + index) as u32 + 1, Ordering::Relaxed);
            if self.flags(frame + index) != 0 {
                let address = ((page + index) << PAGE_SHIFT) as u32;
                fastmem.protect(address, PAGE_SIZE as usize, false);
            }
        }
    }

    /// Fastmem: virtual pages `page..page + count` show nothing any more, and each physical
    /// frame in `frames` drops its virtual-alias link, in one `mmap` syscall and one lock.
    pub fn unmap_virtual_run(&self, page: usize, count: usize, frames: &[usize]) {
        let Some(fastmem) = &self.fastmem else { return };
        let _views = self.views.lock().unwrap_or_else(|p| p.into_inner());
        fastmem.unmap((page << PAGE_SHIFT) as u32, count << PAGE_SHIFT);
        for &frame in frames {
            self.virtual_page[frame].store(0, Ordering::Relaxed);
        }
    }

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
            self.set_flags(page, PAGE_WAKE);
        } else {
            self.clear_flags(page, PAGE_WAKE);
        }
    }

    /// Flags a page for the write watch (`PAGE_DEBUG`)
    pub fn mark_debug(&self, page: usize) {
        if self.flags(page) & PAGE_DEBUG == 0 {
            self.set_flags(page, PAGE_DEBUG);
        }
    }

    pub fn mark_code(&self, page: usize) {
        if self.flags(page) & PAGE_CODE != 0 {
            return;
        }
        if self.set_flags(page, PAGE_CODE) & PAGE_CODE == 0 {
            self.code_pages
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(page as u32);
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

    /// The GPU thread's own write to physical pages `range` (resolve write-backs, exported
    /// memory): copies made from them are stale, as after a CPU write, but the pages stay
    /// watched. The CPU's way (`written`) stops watching, which changes the protection of the
    /// pages' views, and the next resolve there watched them again: two `mprotect` calls a
    /// write-back, 52 write-backs a frame in Forza Horizon 2 (6 % of the GPU thread).
    /// Pages with other marks (code, a wait packet's page, debugging) go the CPU's way.
    pub fn written_by_gpu(&self, range: std::ops::Range<usize>) {
        if range.clone().any(|page| self.flags(page) & !PAGE_GPU != 0) {
            return self.written(range);
        }
        let mut changed = false;
        let mut texture = false;
        for page in range {
            if self.flags(page) & PAGE_GPU != 0 {
                self.gpu_versions[page].fetch_add(1, Ordering::AcqRel);
                changed = true;
                texture |= self.texture_pages[page].load(Ordering::Acquire);
            }
        }
        if changed {
            if texture {
                self.texture_epoch.fetch_add(1, Ordering::AcqRel);
            }
            self.gpu_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// A write to flagged pages.
    #[cold]
    pub fn written(&self, pages: std::ops::Range<usize>) {
        let mut code = false;
        for page in pages.clone() {
            let flags = self.flags(page);
            code |= flags & PAGE_CODE != 0;
            if flags & PAGE_WAKE != 0 {
                if let Some(thread) = self.gpu_thread.get() {
                    thread.unpark();
                }
            }
            // The flag cleared before the count: a watch in between sees the new count
            // after its mark, or marks again after the clear (the range then looks dirty once
            // more than needed, never clean when it is not)
            if flags & PAGE_GPU != 0 && self.clear_flags(page, PAGE_GPU) & PAGE_GPU != 0 {
                self.gpu_versions[page].fetch_add(1, Ordering::AcqRel);
                // Before the general count: a texture memo stamped between them is stale
                if self.texture_pages[page].swap(false, Ordering::AcqRel) {
                    self.texture_epoch.fetch_add(1, Ordering::AcqRel);
                }
                self.gpu_epoch.fetch_add(1, Ordering::AcqRel);
            }
        }
        if code {
            let epoch = self.code_epoch.load(Ordering::Relaxed) + 1;
            if epoch <= CODE_CHANGES_LOGGED {
                eprintln!(
                    "warning: a store to decoded code (physical {:08X}..{:08X}): every worker's compiled code is dropped (code change {epoch})",
                    (pages.start << PAGE_SHIFT) as u32,
                    (pages.end << PAGE_SHIFT) as u32
                );
            }
            self.code_changed();
        }
    }

    /// Drops all code marks; the decode cache re-marks pages as it decodes them again.
    #[cold]
    fn code_changed(&self) {
        // Only the marked pages (a write to code walked all 131072 flags, 130 µs a write)
        let pages = std::mem::take(&mut *self.code_pages.lock().unwrap_or_else(|p| p.into_inner()));
        for page in pages {
            self.clear_flags(page as usize, PAGE_CODE);
        }
        self.code_epoch.fetch_add(1, Ordering::Release);
    }

    /// Changes whenever a watched page was written (any page's GPU version changed)
    pub fn gpu_epoch(&self) -> u64 {
        self.gpu_epoch.load(Ordering::Acquire)
    }

    pub fn texture_epoch(&self) -> u64 {
        self.texture_epoch.load(Ordering::Acquire)
    }

    /// `watch`, the pages marked as a texture's (`texture_epoch`); marked before the watch:
    /// a write after the mark changes the count
    pub fn watch_for_textures(&self, start: usize, end: usize) {
        for page in start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT {
            self.texture_pages[page].store(true, Ordering::Release);
        }
        self.watch(start, end);
    }

    /// The summed versions of the pages of `start..end`: changes with any write to them
    pub fn range_version(&self, start: usize, end: usize) -> u32 {
        (start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT)
            .map(|page| self.gpu_versions[page].load(Ordering::Acquire))
            .fold(0u32, u32::wrapping_add)
    }

    /// `GpuBus::watch` on physical bytes `start..end`: from now on writes there count, and
    /// the range's copy is taken as current. Called before the copy is read, so a write
    /// during or after the read shows up at the next `take_dirty`
    pub fn watch(&self, start: usize, end: usize) {
        let first_page = start >> PAGE_SHIFT;
        let last_page = (end - 1) >> PAGE_SHIFT;
        // Fast path: avoid heap allocation when every page is already watched (common case)
        // or when <= 64 pages need PAGE_GPU set.
        let mut stack = [0usize; 64];
        let mut stack_len = 0usize;
        let mut overflow: Option<Vec<usize>> = None;
        for page in first_page..=last_page {
            if self.flags(page) & PAGE_GPU == 0 {
                if let Some(vec) = &mut overflow {
                    vec.push(page);
                } else if stack_len < stack.len() {
                    stack[stack_len] = page;
                    stack_len += 1;
                } else {
                    let mut vec = Vec::with_capacity(last_page - page + stack_len + 1);
                    vec.extend_from_slice(&stack);
                    vec.push(page);
                    overflow = Some(vec);
                }
            }
        }
        if let Some(pages) = &overflow {
            self.set_flags_pages(pages, PAGE_GPU);
        } else if stack_len > 0 {
            self.set_flags_pages(&stack[..stack_len], PAGE_GPU);
        }
        let version = self.range_version(start, end);
        self.seen
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert((start, end), version);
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
    /// Versions of long ranges by (start, end), with the page state's epoch they were summed
    /// at: the renderer asks for each texture of each draw, and a 1280×720 output is 900
    /// pages (4 % of the GPU thread in Forza Horizon 2's level before this)
    range_versions: std::cell::RefCell<frey_gpu::fast_hash::FastMap<(usize, usize), (u64, u32)>>,
}

/// Ranges of at most this many pages are summed each time (cheaper than the lookup)
const MEMO_MIN_PAGES: usize = 8;
/// Remembered ranges at most (all forgotten beyond: textures come and go with levels)
const MEMO_RANGES: usize = 8192;

// SAFETY: the physical bytes live as long as the GuestMemory they came from, which outlives
// the GPU thread (`System` joins it on drop)
unsafe impl Send for GpuView {}

impl GpuView {
    pub(super) fn new(physical: *mut u8, pages: Arc<PageState>, registers: Registers) -> Self {
        Self {
            physical,
            pages,
            registers,
            range_versions: Default::default(),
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
            return u32::from_be(unsafe {
                (self.physical.add(start) as *const u32).read_unaligned()
            });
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
            self.pages
                .written_by_gpu(start >> PAGE_SHIFT..((end - 1) >> PAGE_SHIFT) + 1);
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

    fn gpu_epoch(&self) -> Option<u64> {
        Some(self.pages.gpu_epoch())
    }

    fn watch_for_textures(&mut self, physical: u32, length: u32) {
        let (start, end) = self.span(super::gpu_address(physical), length.max(1) as usize);
        if end > start {
            self.pages.watch_for_textures(start, end);
        }
    }

    fn texture_epoch(&self) -> Option<u64> {
        Some(self.pages.texture_epoch())
    }

    fn range_version(&self, physical: u32, length: u32) -> Option<u32> {
        let (start, end) = self.span(super::gpu_address(physical), length.max(1) as usize);
        if end <= start {
            return Some(0);
        }
        if (end - start) >> PAGE_SHIFT < MEMO_MIN_PAGES {
            return Some(self.pages.range_version(start, end));
        }
        // The epoch read before the sum: a write during it leaves an older epoch stored, and
        // the next call sums again
        let epoch = self.pages.gpu_epoch();
        let mut memo = self.range_versions.borrow_mut();
        if let Some(&(at, version)) = memo.get(&(start, end)) {
            if at == epoch {
                return Some(version);
            }
        }
        let version = self.pages.range_version(start, end);
        if memo.len() >= MEMO_RANGES {
            memo.clear();
        }
        memo.insert((start, end), (epoch, version));
        Some(version)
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

#[cfg(test)]
mod texture_epoch_tests {
    use super::*;

    #[test]
    fn only_writes_to_texture_pages_change_the_texture_epoch() {
        let pages = PageState::new(None);
        let page = PAGE_SIZE as usize;
        // A vertex buffer at page 1, a texture at pages 4-5
        pages.watch(page, 2 * page);
        pages.watch_for_textures(4 * page, 6 * page);
        let (texture, general) = (pages.texture_epoch(), pages.gpu_epoch());
        pages.written(1..2);
        assert_eq!(pages.texture_epoch(), texture, "vertex buffer write");
        assert!(pages.gpu_epoch() > general);
        pages.written(5..6);
        assert!(pages.texture_epoch() > texture, "texture write");
        // The GPU's own write to a texture page (a resolve write-back) counts too
        pages.watch_for_textures(4 * page, 6 * page);
        let texture = pages.texture_epoch();
        pages.written_by_gpu(4..5);
        assert!(pages.texture_epoch() > texture);
    }
}
