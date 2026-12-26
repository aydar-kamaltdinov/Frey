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
//! A page has four views (three physical windows and its virtual address) and a title
//! writes it through one. Only views stores came through are made writable
//! (`store_faulted`), and only those are made read-only again when the page is flagged
//! (`open_views`): a page with no flags may have read-only views, a flagged one has no
//! writable view. Changing all four each way was 7 calls a caught store, 4.84 us each
//! (Fable II's level on the phone: 627 708 calls, 3.0 s of a 225 s run).
//!
//! A write to a GPU resource page clears its PAGE_GPU after counting (the ranges made from it
//! are dirty until each is copied again, which watches it again): later writes need no slow path.

mod dma;

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use frey_gpu::bus::GpuBus;
use frey_gpu::registers::Registers;

use frey_cpu::fastmem::{Fastmem, Protection};
pub use frey_cpu::memory::PAGE_GPU_READ;

use super::map::*;

/// Page flags: decoded by the CPU / a GPU resource is made from it
pub const PAGE_CODE: u8 = 1 << 0;
pub const PAGE_GPU: u8 = 1 << 1;
/// A wait packet of the GPU thread waits for this page to be written: a write wakes it
pub const PAGE_WAKE: u8 = 1 << 2;
/// Debugging (`GuestMemory::mark_watched_range`): stores take the slow path, which records
/// those in the watched range
pub const PAGE_DEBUG: u8 = 1 << 3;
/// The scheduler is polling this page. The first write marks it dirty and wakes it.
pub(super) const PAGE_POLL: u8 = 1 << 5;
const POLL_DIRTY: u8 = 1 << 6;
/// Stores to decoded code named in the log (each drops all compiled code; more are only counted)
const CODE_CHANGES_LOGGED: u64 = 100;

/// What a watched page holds, by the last watch that protected it: the report counts
/// watches and caught stores apart for each
const HOLDS: [&str; 4] = ["vertices", "indices", "textures", "other"];
const HOLDS_VERTICES: usize = 0;
const HOLDS_INDICES: usize = 1;
const HOLDS_TEXTURES: usize = 2;
const HOLDS_OTHER: usize = 3;

/// Per kind of `HOLDS`
#[derive(Default)]
struct KindCosts {
    /// Watches that changed protection, the pages they protected, their time
    protecting_watches: AtomicU64,
    pages_protected: AtomicU64,
    protect_nanos: AtomicU64,
    /// Stores caught on watched pages and their time
    stores: AtomicU64,
    store_nanos: AtomicU64,
}

const NO_KIND_COSTS: KindCosts = KindCosts {
    protecting_watches: AtomicU64::new(0),
    pages_protected: AtomicU64::new(0),
    protect_nanos: AtomicU64::new(0),
    stores: AtomicU64::new(0),
    store_nanos: AtomicU64::new(0),
};

/// What watching pages cost (report). A watch makes a page read-only in every view and the
/// title's next store there faults and makes it writable again: memory a title rewrites
/// every frame pays both, each under the views lock and the host's address-space lock
#[derive(Default)]
struct WatchCosts {
    /// `watch` calls, those that changed protection, the pages they protected, their time
    watches: AtomicU64,
    protecting_watches: AtomicU64,
    pages_protected: AtomicU64,
    protect_nanos: AtomicU64,
    /// The longest protecting watch
    longest_protect_nanos: AtomicU64,
    /// Stores to watched pages (each made its page writable again), and their time
    stores: AtomicU64,
    store_nanos: AtomicU64,
    /// Of the pages protected and of the stores: those of textures' pages
    texture_pages_protected: AtomicU64,
    /// Textures released whole at a store to one of their pages, and the pages released
    textures_released: AtomicU64,
    texture_pages_released: AtomicU64,
    /// Per physical page: times it was protected
    by_page: std::sync::OnceLock<Box<[AtomicU32]>>,
    /// The same counts by what the pages hold (`HOLDS`)
    by_kind: [KindCosts; HOLDS.len()],
    /// Calls that changed the protection of one view of a run of pages, and their time
    protect_calls: AtomicU64,
    protect_call_nanos: AtomicU64,
    /// Times the views lock was taken to change protection, and the time waited for it
    view_locks: AtomicU64,
    view_lock_wait_nanos: AtomicU64,
    /// Stores of generated code that faulted on a read-only view, and their time from the
    /// fault handler's entry to the end of the slow path's bookkeeping; the kernel's way to
    /// the handler before and back after is in neither
    faulted_stores: AtomicU64,
    faulted_store_nanos: AtomicU64,
    /// Of them: those whose view was made writable
    views_opened: AtomicU64,
}

static WATCH_COSTS: WatchCosts = WatchCosts {
    watches: AtomicU64::new(0),
    protecting_watches: AtomicU64::new(0),
    pages_protected: AtomicU64::new(0),
    protect_nanos: AtomicU64::new(0),
    longest_protect_nanos: AtomicU64::new(0),
    stores: AtomicU64::new(0),
    store_nanos: AtomicU64::new(0),
    texture_pages_protected: AtomicU64::new(0),
    textures_released: AtomicU64::new(0),
    texture_pages_released: AtomicU64::new(0),
    by_page: std::sync::OnceLock::new(),
    by_kind: [NO_KIND_COSTS; HOLDS.len()],
    protect_calls: AtomicU64::new(0),
    protect_call_nanos: AtomicU64::new(0),
    view_locks: AtomicU64::new(0),
    view_lock_wait_nanos: AtomicU64::new(0),
    faulted_stores: AtomicU64::new(0),
    faulted_store_nanos: AtomicU64::new(0),
    views_opened: AtomicU64::new(0),
};

/// Protections of one page from which it counts as protected again and again, in three steps
const OFTEN_PROTECTED: [u32; 3] = [10, 100, 1000];

/// For the report: what watching pages for writes cost
pub fn watch_costs_report() -> String {
    let c = &WATCH_COSTS;
    let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
    let each = |nanos: u64, count: u64| nanos as f64 / 1e3 / count.max(1) as f64;
    // Pages by how often each was protected, and the protections those pages took
    let mut often = [(0u64, 0u64); OFTEN_PROTECTED.len()];
    let mut pages_ever = 0u64;
    for count in c.by_page.get().map_or(&[][..], |pages| &pages[..]) {
        let count = count.load(Ordering::Relaxed);
        pages_ever += (count > 0) as u64;
        for (step, &least) in OFTEN_PROTECTED.iter().enumerate() {
            if count >= least {
                often[step].0 += 1;
                often[step].1 += count as u64;
            }
        }
    }
    let often: Vec<String> = OFTEN_PROTECTED
        .iter()
        .zip(often)
        .map(|(least, (pages, protections))| {
            format!("{pages} pages protected {least}+ times took {protections}")
        })
        .collect();
    format!(
        "page watches by page: {pages_ever} pages ever protected; {}; of textures: {} of the pages protected; textures released whole at a store: {} ({} pages)\n  ",
        often.join(", "),
        load(&c.texture_pages_protected),
        load(&c.textures_released),
        load(&c.texture_pages_released),
    ) + &format!(
        "page watches: {} asked, {} changed protection ({} pages) in {:.1} ms ({:.1} us each, longest {:.2} ms); stores to watched pages: {} in {:.1} ms on the title's threads ({:.1} us each)",
        load(&c.watches),
        load(&c.protecting_watches),
        load(&c.pages_protected),
        load(&c.protect_nanos) as f64 / 1e6,
        each(load(&c.protect_nanos), load(&c.protecting_watches)),
        load(&c.longest_protect_nanos) as f64 / 1e6,
        load(&c.stores),
        load(&c.store_nanos) as f64 / 1e6,
        each(load(&c.store_nanos), load(&c.stores)),
    ) + &format!(
        "\n  page watches by what the pages hold (watches that changed protection, pages, ms / stores caught, ms): {}",
        HOLDS
            .iter()
            .zip(&c.by_kind)
            .map(|(holds, kind)| format!(
                "{holds} {}, {}, {:.1} / {}, {:.1}",
                load(&kind.protecting_watches),
                load(&kind.pages_protected),
                load(&kind.protect_nanos) as f64 / 1e6,
                load(&kind.stores),
                load(&kind.store_nanos) as f64 / 1e6,
            ))
            .collect::<Vec<_>>()
            .join("; ")
    ) + &format!(
        "\n  page watch parts: {} protection calls in {:.1} ms ({:.2} us each); the views lock taken {} times, waited for {:.1} ms; stores that faulted on a read-only view: {} in {:.1} ms from the handler's entry to the end of the slow path ({:.1} us each; the kernel's way to the handler and back is not in it), {} of them opened the view",
        load(&c.protect_calls),
        load(&c.protect_call_nanos) as f64 / 1e6,
        each(load(&c.protect_call_nanos), load(&c.protect_calls)),
        load(&c.view_locks),
        load(&c.view_lock_wait_nanos) as f64 / 1e6,
        load(&c.faulted_stores),
        load(&c.faulted_store_nanos) as f64 / 1e6,
        each(load(&c.faulted_store_nanos), load(&c.faulted_stores)),
        load(&c.views_opened),
    )
}

/// One protection change of one view, counted and timed (`WatchCosts::protect_calls`)
fn change_protection(fastmem: &Fastmem, address: u32, bytes: usize, writable: bool) {
    change_protection_mode(
        fastmem,
        address,
        bytes,
        if writable {
            Protection::ReadWrite
        } else {
            Protection::Read
        },
    );
}

fn change_protection_mode(fastmem: &Fastmem, address: u32, bytes: usize, mode: Protection) {
    let began = std::time::Instant::now();
    fastmem.protect_mode(address, bytes, mode);
    WATCH_COSTS.protect_calls.fetch_add(1, Ordering::Relaxed);
    WATCH_COSTS
        .protect_call_nanos
        .fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// A texture's pages `first..=last` as one word of `PageState::texture_ranges` (never 0)
fn texture_range_word(first: usize, last: usize) -> u64 {
    (first as u64) << 32 | (last as u64 + 1)
}

/// The pages `first..=last` of a `texture_range_word`; None for 0
fn texture_range_pages(word: u64) -> Option<std::ops::RangeInclusive<usize>> {
    let last = (word as u32).checked_sub(1)?;
    Some((word >> 32) as usize..=last as usize)
}

type ReadWaiters = Vec<(usize, Box<dyn FnOnce() + Send>)>;

// Low bits count changes in flight. The remaining bits are a sequence that
// advances after each change, even when two changes overlapped.
const RAM_CHANGE_BITS: u32 = 16;
const RAM_CHANGE_STEP: u64 = 1 << RAM_CHANGE_BITS;

pub(super) struct RamChange<'a>(&'a AtomicU64);

impl Drop for RamChange<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(RAM_CHANGE_STEP - 1, Ordering::AcqRel);
    }
}

/// One owner per physical page. A write keeps the page reserved until drop,
/// so restoring the word or polling through an alias cannot hide the write.
pub(crate) struct PollGuard {
    pages: Arc<PageState>,
    page: usize,
    address: u32,
}

impl Drop for PollGuard {
    fn drop(&mut self) {
        let _views = self.pages.lock_views();
        let old = self.pages.clear_flags(self.page, PAGE_POLL | POLL_DIRTY);
        if old & !(PAGE_POLL | POLL_DIRTY) == 0 {
            if let Some(fastmem) = &self.pages.fastmem {
                self.pages.opened_runs(self.page, self.address, |a, n| {
                    change_protection(fastmem, a, n, true)
                });
            }
        }
    }
}

impl PollGuard {
    pub(crate) fn unchanged(&self) -> bool {
        self.pages.flags[self.page].load(Ordering::Acquire) == PAGE_POLL
    }
}

pub struct PageState {
    dma_reads: Option<dma::Reads>,
    poll_waker: std::sync::Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    pub(super) fences: super::fence::Fences,
    ram_epoch: AtomicU64,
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
    /// Per physical page: armed by a GPU `WAIT_REG_MEM` fence packet (`set_wake`); kept
    /// read-only in fastmem until freed so fence stores patch directly to `helpers.write`
    /// instead of ping-ponging `mprotect` and `SIGSEGV` on every GPU wait.
    wake_pages: Box<[AtomicBool]>,
    texture_epoch: AtomicU64,
    /// Per physical page: what the last watch that protected it holds there (`HOLDS`)
    holds: Box<[AtomicU8]>,
    /// Per physical page watched for a texture: the pages of that texture's range
    /// (`texture_range_word`; 0: none). A store to one releases them all (`release_texture`)
    texture_ranges: Box<[AtomicU64]>,
    /// Per watched range (start, end): the pages' version the renderer's copy was made at.
    /// Each range keeps its own: one texture's check no longer took a shared dirty flag
    /// from another made from the same page
    seen: std::sync::Mutex<frey_gpu::fast_hash::FastMap<(usize, usize), u32>>,
    /// Changes when a code page is written or remapped (`Memory::code_epoch`)
    code_epoch: Arc<AtomicU64>,
    /// The pages marked PAGE_CODE: a code write clears these, not every page's flags
    code_pages: std::sync::Mutex<Vec<u32>>,
    /// The GPU thread, woken by writes to PAGE_WAKE pages
    gpu_thread: std::sync::OnceLock<std::thread::Thread>,
    /// The fastmem reservation, when the host has one: views of flagged pages are read-only
    fastmem: Option<Fastmem>,
    /// Per physical page: the virtual page showing it + 1 (0: none; the physical windows
    /// show every page). Changed and read under `views`
    virtual_page: Box<[AtomicU32]>,
    /// Per physical page: its writable views, a bit of `VIEWS` each (fastmem). Changed
    /// under `views`
    open_views: Box<[AtomicU8]>,
    /// Per physical page: views currently protected with `PROT_NONE` for GPU-resident resolve
    /// readback (`PAGE_GPU_READ`), a bit of `VIEWS` each (fastmem). Changed under `views`.
    read_blocked_views: Box<[AtomicU8]>,
    /// Flag changes that change protection and the mappings, one at a time (fastmem): a
    /// flagged page never has a writable view
    views: std::sync::Mutex<()>,
    /// Number of physical pages currently marked `PAGE_GPU_READ`.
    gpu_read_pages: AtomicU32,
    /// Single-instruction loads wake the scheduler. Synchronous users wait on the condvar.
    gpu_read_cleared: (std::sync::Mutex<ReadWaiters>, std::sync::Condvar),
}

/// FREY_TRACE_PAGE=<physical page, hex>: every event of that page goes to the log (watches,
/// stores caught, views opened and closed, dirty checks), with the time and the thread
fn traced_page() -> Option<usize> {
    static PAGE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *PAGE.get_or_init(|| {
        let text = std::env::var("FREY_TRACE_PAGE").ok()?;
        usize::from_str_radix(text.trim_start_matches("0x"), 16).ok()
    })
}

/// Logs an event of the traced page (`traced_page`) when `pages` holds it
fn trace_page(pages: impl IntoIterator<Item = usize>, event: impl FnOnce() -> String) {
    let Some(traced) = traced_page() else { return };
    if pages.into_iter().any(|page| page == traced) {
        eprintln!(
            "page {traced:05X} at {:.3} ms on {}: {}",
            frey_cpu::fastmem::monotonic_nanos() as f64 / 1e6,
            std::thread::current().name().unwrap_or("?"),
            event()
        );
    }
}

/// View faults one audit names (`PageState::audit_views`)
const AUDIT_FAULTS_NAMED: usize = 12;

thread_local! {
    /// FREY_AUDIT_VIEWS=n: every n-th watch that changes protection audits the views
    /// (`PageState::audit_views`) and logs what it finds
    static AUDIT_VIEWS_EVERY: Option<u64> = std::env::var("FREY_AUDIT_VIEWS")
        .ok()
        .and_then(|text| text.parse().ok())
        .filter(|&every| every > 0);
}

/// A page's views as bits of `PageState::open_views`: the three physical windows, which
/// show every page from the start, and its virtual address
const VIEW_64K: u8 = 1 << 0;
const VIEW_16M: u8 = 1 << 1;
const VIEW_4K: u8 = 1 << 2;
const VIEW_VIRTUAL: u8 = 1 << 3;
const VIEWS: [u8; 4] = [VIEW_64K, VIEW_16M, VIEW_4K, VIEW_VIRTUAL];
const PHYSICAL_VIEWS: u8 = VIEW_64K | VIEW_16M | VIEW_4K;

impl Default for PageState {
    fn default() -> Self {
        Self::new(None)
    }
}

impl PageState {
    pub(super) fn change_ram_view(&self) -> RamChange<'_> {
        let before = self.ram_epoch.fetch_add(1, Ordering::AcqRel);
        debug_assert_ne!(before & (RAM_CHANGE_STEP - 1), RAM_CHANGE_STEP - 1);
        RamChange(&self.ram_epoch)
    }

    pub(super) fn direct_ram_epoch(&self) -> Option<u64> {
        let value = self.ram_epoch.load(Ordering::Acquire);
        (value & (RAM_CHANGE_STEP - 1) == 0).then_some(value)
    }

    pub fn new(fastmem: Option<Fastmem>) -> Self {
        let virtual_count = if fastmem.is_some() {
            PHYSICAL_PAGE_COUNT
        } else {
            0
        };
        let state = Self {
            dma_reads: None,
            fences: Default::default(),
            fastmem,
            virtual_page: (0..virtual_count).map(|_| AtomicU32::new(0)).collect(),
            open_views: (0..PHYSICAL_PAGE_COUNT)
                .map(|_| AtomicU8::new(PHYSICAL_VIEWS))
                .collect(),
            read_blocked_views: (0..PHYSICAL_PAGE_COUNT).map(|_| AtomicU8::new(0)).collect(),
            views: Default::default(),
            flags: (0..PHYSICAL_PAGE_COUNT).map(|_| AtomicU8::new(0)).collect(),
            gpu_versions: (0..PHYSICAL_PAGE_COUNT)
                .map(|_| AtomicU32::new(0))
                .collect(),
            gpu_epoch: AtomicU64::new(0),
            texture_pages: (0..PHYSICAL_PAGE_COUNT)
                .map(|_| AtomicBool::new(false))
                .collect(),
            wake_pages: (0..PHYSICAL_PAGE_COUNT)
                .map(|_| AtomicBool::new(false))
                .collect(),
            texture_epoch: AtomicU64::new(0),
            holds: (0..PHYSICAL_PAGE_COUNT)
                .map(|_| AtomicU8::new(HOLDS_OTHER as u8))
                .collect(),
            texture_ranges: (0..PHYSICAL_PAGE_COUNT)
                .map(|_| AtomicU64::new(0))
                .collect(),
            seen: Default::default(),
            code_epoch: Arc::new(AtomicU64::new(0)),
            code_pages: Default::default(),
            gpu_thread: std::sync::OnceLock::new(),
            gpu_read_pages: AtomicU32::new(0),
            poll_waker: Default::default(),
            ram_epoch: AtomicU64::new(0),
            gpu_read_cleared: Default::default(),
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

    pub(super) fn views_active(&self) -> bool {
        self.fastmem.as_ref().is_some_and(Fastmem::views_active)
    }

    /// The physical memory when fastmem holds it
    pub fn fastmem_physical(&self) -> Option<*mut u8> {
        self.fastmem.as_ref().map(Fastmem::physical)
    }

    fn lock_views(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        self.fastmem.as_ref().map(|_| self.lock_views_counted())
    }

    /// The views lock, the wait for it counted (`WatchCosts::view_locks`)
    fn lock_views_counted(&self) -> std::sync::MutexGuard<'_, ()> {
        let began = std::time::Instant::now();
        let views = self.views.lock().unwrap_or_else(|p| p.into_inner());
        WATCH_COSTS.view_locks.fetch_add(1, Ordering::Relaxed);
        WATCH_COSTS
            .view_lock_wait_nanos
            .fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        views
    }

    pub(super) fn set_poll_waker(&self, wake: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.poll_waker.lock().unwrap_or_else(|e| e.into_inner()) = wake;
    }

    // A concurrent drop can release both bits. Never set the dirty bit on its own.
    fn invalidate_poll(&self, page: usize) {
        let prior = self.flags[page].try_update(Ordering::AcqRel, Ordering::Acquire, |bits| {
            (bits & (PAGE_POLL | POLL_DIRTY) == PAGE_POLL).then_some(bits | POLL_DIRTY)
        });
        if prior.is_ok() {
            let wake = self
                .poll_waker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(notify) = wake {
                notify();
            }
        }
    }

    pub(super) fn observe(self: &Arc<Self>, page: usize, address: u32) -> Option<PollGuard> {
        let _views = self.lock_views();
        let bits = &self.flags[page];
        bits.compare_exchange(0, PAGE_POLL, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        self.close_views(&[page]);
        Some(PollGuard {
            pages: self.clone(),
            page,
            address,
        })
    }

    /// Sets flag bits of a page; a page flagged now becomes read-only (fastmem).
    fn set_flags(&self, page: usize, bits: u8) -> u8 {
        let _views = self.lock_views();
        let old = self.flags[page].fetch_or(bits, Ordering::AcqRel);
        if old == 0 {
            self.close_views(&[page]);
        }
        old
    }

    /// Clears flag bits of a page. Its views stay read-only: each is made writable by the
    /// first store that comes through it (`store_faulted`)
    fn clear_flags(&self, page: usize, bits: u8) -> u8 {
        self.flags[page].fetch_and(!bits, Ordering::AcqRel)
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
        let _views = self.lock_views_counted();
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
        let _ = fastmem;
        self.close_views(newly);
        if let Some(every) = AUDIT_VIEWS_EVERY.with(|every| *every) {
            let watches = WATCH_COSTS.protecting_watches.load(Ordering::Relaxed);
            if watches % every == 0 {
                if let Some(found) = self.audit_views() {
                    eprintln!("{found} (after {watches} watches)");
                }
            }
        }
    }

    /// Where view `view` (one of `VIEWS`) shows physical page `page`
    fn view_address(&self, page: usize, view: u8) -> Option<u32> {
        let physical = (page << PAGE_SHIFT) as u32;
        match view {
            VIEW_64K => Some(PHYSICAL_64K_BASE | physical),
            VIEW_16M => Some(PHYSICAL_16M_BASE | physical),
            VIEW_4K => Some(physical_to_window(physical, PHYSICAL_4K_BASE)),
            _ => self
                .virtual_page
                .get(page)?
                .load(Ordering::Relaxed)
                .checked_sub(1)
                .map(|virtual_page| virtual_page << PAGE_SHIFT),
        }
    }

    /// Makes read-only the writable views of `pages` (ascending; with `views` held):
    /// consecutive addresses of one view with one call
    fn close_views(&self, pages: &[usize]) {
        let Some(fastmem) = &self.fastmem else { return };
        self.closed_runs(pages, |address, bytes| {
            change_protection(fastmem, address, bytes, false)
        });
    }

    /// Coalesces consecutive addresses of each view in `VIEWS` across `pages` (ascending)
    /// for which `take(page, view, address)` returns true.
    fn view_runs(
        &self,
        pages: &[usize],
        mut take: impl FnMut(usize, u8, u32) -> bool,
        mut apply: impl FnMut(u32, usize),
    ) {
        let size = PAGE_SIZE as usize;
        for view in VIEWS {
            let mut run: Option<(u32, usize)> = None;
            for &page in pages {
                let Some(address) = self.view_address(page, view) else {
                    continue;
                };
                if !take(page, view, address) {
                    continue;
                }
                run = match run {
                    Some((start, bytes)) if start as usize + bytes == address as usize => {
                        Some((start, bytes + size))
                    }
                    Some((start, bytes)) => {
                        apply(start, bytes);
                        Some((address, size))
                    }
                    None => Some((address, size)),
                };
            }
            if let Some((start, bytes)) = run {
                apply(start, bytes);
            }
        }
    }

    /// The runs (address, bytes) of writable views of `pages` (ascending), each view's bit
    /// cleared: what `close_views` makes read-only
    fn closed_runs(&self, pages: &[usize], close: impl FnMut(u32, usize)) {
        self.view_runs(
            pages,
            |page, view, address| {
                let open = self.open_views[page].fetch_and(!view, Ordering::Relaxed) & view != 0;
                if open {
                    trace_page([page], || {
                        format!("view {view:#06b} at {address:08X} closed")
                    });
                }
                open
            },
            close,
        );
    }

    /// The view of physical page `page` that shows guest address `address`
    fn view_of(&self, page: usize, address: u32) -> Option<u8> {
        VIEWS.into_iter().find(|&view| {
            self.view_address(page, view)
                .is_some_and(|shown| shown >> PAGE_SHIFT == address >> PAGE_SHIFT)
        })
    }

    /// The runs (address, bytes) to make writable after a store through guest address
    /// `address` to physical page `page` faulted (with `views` held): the view showing that
    /// address, of the page and, when the page is a texture's, of that texture's other
    /// pages (released together, `release_texture`: the title goes on to write them all);
    /// only pages with no flags whose view is read-only. Their bits are set
    fn opened_runs(&self, page: usize, address: u32, mut open: impl FnMut(u32, usize)) {
        let Some(view) = self.view_of(page, address) else {
            return;
        };
        let pages = texture_range_pages(self.texture_ranges[page].load(Ordering::Acquire))
            .filter(|pages| pages.contains(&page))
            .unwrap_or(page..=page);
        let size = PAGE_SIZE as usize;
        let mut run: Option<(u32, usize)> = None;
        for page in pages {
            if self.flags[page].load(Ordering::Acquire) != 0
                || self.wake_pages[page].load(Ordering::Acquire)
            {
                continue;
            }
            let Some(shown) = self.view_address(page, view) else {
                continue;
            };
            if self.open_views[page].fetch_or(view, Ordering::Relaxed) & view != 0 {
                continue;
            }
            trace_page([page], || format!("view {view:#06b} at {shown:08X} opened"));
            run = match run {
                Some((start, bytes)) if start as usize + bytes == shown as usize => {
                    Some((start, bytes + size))
                }
                Some((start, bytes)) => {
                    open(start, bytes);
                    Some((shown, size))
                }
                None => Some((shown, size)),
            };
        }
        if let Some((start, bytes)) = run {
            open(start, bytes);
        }
    }

    /// A page's state for the trace: flags, open views, version, whether a texture's
    fn page_state_text(&self, page: usize) -> String {
        format!(
            "flags {:#04b}, open views {:#06b}, version {}, a texture's: {}, texture epoch {}",
            self.flags(page),
            self.open_views[page].load(Ordering::Relaxed),
            self.gpu_versions[page].load(Ordering::Relaxed),
            self.texture_pages[page].load(Ordering::Relaxed),
            self.texture_epoch.load(Ordering::Relaxed)
        )
    }

    /// Checks every page's views against the host's own list of mappings (FREY_AUDIT_VIEWS):
    /// a flagged page must have no writable view (a store there would go unseen), and
    /// `open_views` must say what the host says. Returns the faults found, at most
    /// `AUDIT_FAULTS_NAMED` of them named. With `views` held
    fn audit_views(&self) -> Option<String> {
        let fastmem = self.fastmem.as_ref()?;
        let base = fastmem.base() as usize;
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        // Readable and writable mappings inside the reservation, as guest address ranges (ascending)
        let mut readable: Vec<(u64, u64)> = Vec::new();
        let mut writable: Vec<(u64, u64)> = Vec::new();
        for line in maps.lines() {
            let mut parts = line.split_whitespace();
            let (Some(range), Some(permissions)) = (parts.next(), parts.next()) else {
                continue;
            };
            let Some((start, end)) = range.split_once('-') else {
                continue;
            };
            let (Ok(start), Ok(end)) = (
                usize::from_str_radix(start, 16),
                usize::from_str_radix(end, 16),
            ) else {
                continue;
            };
            if end > base && start < base + (1 << 32) {
                let guest_range = (
                    start.saturating_sub(base) as u64,
                    (end - base).min(1 << 32) as u64,
                );
                if permissions.as_bytes().first() == Some(&b'r') {
                    readable.push(guest_range);
                }
                if permissions.as_bytes().get(1) == Some(&b'w') {
                    writable.push(guest_range);
                }
            }
        }
        let in_ranges = |ranges: &[(u64, u64)], address: u32| {
            let index = ranges.partition_point(|&(_, end)| end <= u64::from(address));
            ranges
                .get(index)
                .is_some_and(|&(start, _)| start <= u64::from(address))
        };
        let is_readable = |address: u32| in_ranges(&readable, address);
        let is_writable = |address: u32| in_ranges(&writable, address);
        let (mut unseen, mut wrong_open, mut wrong_closed, mut flagged) = (0u64, 0u64, 0u64, 0u64);
        let mut named = Vec::new();
        for page in 0..self.flags.len() {
            let flags = self.flags[page].load(Ordering::Acquire);
            let open = self.open_views[page].load(Ordering::Relaxed);
            flagged += (flags != 0) as u64;
            for view in VIEWS {
                let Some(shown) = self.view_address(page, view) else {
                    continue;
                };
                let really = is_writable(shown);
                let said = open & view != 0;
                let fault = if flags != 0 && really {
                    unseen += 1;
                    "a flagged page with a writable view"
                } else if flags & PAGE_GPU_READ != 0 && is_readable(shown) {
                    unseen += 1;
                    "a GPU-read-protected page with a readable view"
                } else if said && !really {
                    wrong_open += 1;
                    "said open, read-only"
                } else if !said && really {
                    wrong_closed += 1;
                    "said closed, writable"
                } else {
                    continue;
                };
                if named.len() < AUDIT_FAULTS_NAMED {
                    named.push(format!(
                        "page {page:05X} view {view:#06b} at {shown:08X}: {fault} (flags {flags:#04b}, open views {open:#06b}, holds {}, a texture's: {})",
                        HOLDS[(self.holds[page].load(Ordering::Relaxed) as usize).min(HOLDS_OTHER)],
                        self.texture_pages[page].load(Ordering::Relaxed),
                    ));
                }
            }
        }
        Some(format!(
            "views audit: {flagged} flagged pages, {} writable mappings; flagged pages with a writable view {unseen}, views said open but read-only {wrong_open}, said closed but writable {wrong_closed}{}{}",
            writable.len(),
            if named.is_empty() { "" } else { "\n  " },
            named.join("\n  "),
        ))
    }

    /// A store of generated code through guest address `address` faulted and its slow path
    /// has stored to physical page `page` (`Memory::store_faulted`): that view becomes
    /// writable unless the page is flagged (again), so the next store through it runs free.
    /// Returns `true` when `address`'s fastmem view is now writable (transient watch fault).
    pub fn store_faulted(&self, page: usize, address: u32, entered: u64) -> bool {
        let Some(fastmem) = &self.fastmem else {
            return false;
        };
        trace_page([page], || {
            format!(
                "a store through {address:08X} faulted ({})",
                self.page_state_text(page)
            )
        });
        let mut opened = false;
        let writable = {
            let _views = self.lock_views_counted();
            self.opened_runs(page, address, |shown, bytes| {
                change_protection(fastmem, shown, bytes, true);
                opened = true;
            });
            opened
                || self
                    .view_of(page, address)
                    .is_some_and(|view| self.open_views[page].load(Ordering::Relaxed) & view != 0)
        };
        let costs = &WATCH_COSTS;
        costs.faulted_stores.fetch_add(1, Ordering::Relaxed);
        costs.faulted_store_nanos.fetch_add(
            frey_cpu::fastmem::monotonic_nanos().saturating_sub(entered),
            Ordering::Relaxed,
        );
        costs
            .views_opened
            .fetch_add(opened as u64, Ordering::Relaxed);
        writable && fastmem.views_active()
    }

    /// Returns `true` when physical page `page` at guest `address` is mapped readable in fastmem
    /// (e.g. a `PAGE_GPU_READ` page that was just materialized), so the faulting load should not
    /// be permanently patched to its slow path.
    pub fn load_faulted(&self, page: usize, address: u32) -> bool {
        self.views_active()
            && self.view_of(page, address).is_some()
            && self.flags[page].load(Ordering::Acquire) & PAGE_GPU_READ == 0
    }

    /// Fastmem: shows physical pages `frame..frame + count` at virtual page `page` on (as many
    /// as the page table maps there), writable unless flagged.
    pub fn map_virtual(&self, page: usize, frame: usize, count: usize) {
        let Some(fastmem) = &self.fastmem else { return };
        let _views = self.views.lock().unwrap_or_else(|p| p.into_inner());
        // Never install a temporarily writable alias over an outstanding DMA read.
        let writable = self.dma_reads.is_none()
            || !(frame..frame + count).any(|p| self.flags(p) & dma::PAGE_DMA != 0);
        fastmem.map(
            (page << PAGE_SHIFT) as u32,
            frame << PAGE_SHIFT,
            count << PAGE_SHIFT,
            writable,
        );
        for index in 0..count {
            let frame_idx = frame + index;
            self.virtual_page[frame_idx].store((page + index) as u32 + 1, Ordering::Relaxed);
            let flags = self.flags(frame_idx);
            if flags & PAGE_GPU_READ != 0 {
                let address = ((page + index) << PAGE_SHIFT) as u32;
                fastmem.protect_mode(address, PAGE_SIZE as usize, Protection::None);
                self.open_views[frame_idx].fetch_and(!VIEW_VIRTUAL, Ordering::Relaxed);
                self.read_blocked_views[frame_idx].fetch_or(VIEW_VIRTUAL, Ordering::Relaxed);
            } else if !writable {
                self.open_views[frame_idx].fetch_and(!VIEW_VIRTUAL, Ordering::Relaxed);
                self.read_blocked_views[frame_idx].fetch_and(!VIEW_VIRTUAL, Ordering::Relaxed);
            } else if flags != 0 || self.wake_pages[frame_idx].load(Ordering::Acquire) {
                let address = ((page + index) << PAGE_SHIFT) as u32;
                fastmem.protect_mode(address, PAGE_SIZE as usize, Protection::Read);
                self.open_views[frame_idx].fetch_and(!VIEW_VIRTUAL, Ordering::Relaxed);
                self.read_blocked_views[frame_idx].fetch_and(!VIEW_VIRTUAL, Ordering::Relaxed);
            } else {
                self.open_views[frame_idx].fetch_or(VIEW_VIRTUAL, Ordering::Relaxed);
                self.read_blocked_views[frame_idx].fetch_and(!VIEW_VIRTUAL, Ordering::Relaxed);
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
            self.open_views[frame].fetch_and(!VIEW_VIRTUAL, Ordering::Relaxed);
            self.read_blocked_views[frame].fetch_and(!VIEW_VIRTUAL, Ordering::Relaxed);
        }
    }

    fn page_bounds(start: usize, end: usize) -> Option<(usize, usize)> {
        (start < end && start < PHYSICAL_SIZE).then(|| {
            let first = start >> PAGE_SHIFT;
            let last = ((end.min(PHYSICAL_SIZE) - 1) >> PAGE_SHIFT).min(PHYSICAL_PAGE_COUNT - 1);
            (first, last)
        })
    }

    /// Marks physical bytes `start..end` as GPU-resident resolve data (`PAGE_GPU_READ`),
    /// trapping guest CPU reads and writes via `PROT_NONE` until materialized into RAM.
    pub fn protect_gpu_read(&self, start: usize, end: usize) {
        let Some((first, last)) = Self::page_bounds(start, end) else {
            return;
        };
        if (first..=last).all(|page| self.flags[page].load(Ordering::Acquire) & PAGE_GPU_READ != 0)
        {
            return;
        }
        let _views = if self.fastmem.is_some() {
            self.lock_views_counted()
        } else {
            self.views.lock().unwrap_or_else(|p| p.into_inner())
        };
        let _ram_change = self.change_ram_view();
        let newly: Vec<usize> = (first..=last)
            .filter(|&page| {
                self.flags[page].fetch_or(PAGE_GPU_READ, Ordering::AcqRel) & PAGE_GPU_READ == 0
            })
            .collect();
        if !newly.is_empty() {
            self.gpu_read_pages
                .fetch_add(newly.len() as u32, Ordering::Release);
        }
        let Some(fastmem) = self.fastmem.as_ref().filter(|_| !newly.is_empty()) else {
            return;
        };
        self.view_runs(
            &newly,
            |page, view, _| {
                self.open_views[page].fetch_and(!view, Ordering::Relaxed);
                self.read_blocked_views[page].fetch_or(view, Ordering::Relaxed);
                true
            },
            |address, bytes| change_protection_mode(fastmem, address, bytes, Protection::None),
        );
    }

    /// Lifts `PAGE_GPU_READ` on physical bytes `start..end`, restoring `PROT_READ` before
    /// clearing the flag so no CPU thread sees `PAGE_GPU_READ == 0` while a view is `PROT_NONE`.
    pub fn unprotect_gpu_read(&self, start: usize, end: usize) {
        if self.gpu_read_pages.load(Ordering::Acquire) == 0 {
            return;
        }
        let Some((first, last)) = Self::page_bounds(start, end) else {
            return;
        };
        if (first..=last).all(|page| self.flags[page].load(Ordering::Acquire) & PAGE_GPU_READ == 0)
        {
            return;
        }
        {
            let _views = if self.fastmem.is_some() {
                self.lock_views_counted()
            } else {
                self.views.lock().unwrap_or_else(|p| p.into_inner())
            };
            let cleared: Vec<usize> = (first..=last)
                .filter(|&page| self.flags[page].load(Ordering::Acquire) & PAGE_GPU_READ != 0)
                .collect();
            if cleared.is_empty() {
                return;
            }
            let _ram_change = self.change_ram_view();
            if let Some(fastmem) = &self.fastmem {
                self.view_runs(
                    &cleared,
                    |page, view, _| {
                        self.read_blocked_views[page].fetch_and(!view, Ordering::Relaxed) & view
                            != 0
                    },
                    |address, bytes| {
                        change_protection_mode(fastmem, address, bytes, Protection::Read)
                    },
                );
            }
            for &page in &cleared {
                self.flags[page].fetch_and(!PAGE_GPU_READ, Ordering::Release);
            }
            self.gpu_read_pages
                .fetch_sub(cleared.len() as u32, Ordering::Release);
        }
        let mut readers = self
            .gpu_read_cleared
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.gpu_read_cleared.1.notify_all();
        for index in (0..readers.len()).rev() {
            if (first..=last).contains(&readers[index].0) {
                let (_, wake) = readers.swap_remove(index);
                wake();
            }
        }
    }

    /// Recheck under the same lock used at completion. A page that cleared
    /// before registration must never leave a guest asleep.
    pub(super) fn on_readable(&self, page: usize, wake: Box<dyn FnOnce() + Send>) -> bool {
        let mut readers = self
            .gpu_read_cleared
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !self.has_gpu_read_page(page) {
            wake();
            return false;
        }
        let request = !readers.iter().any(|&(p, _)| p == page);
        readers.push((page, wake));
        request
    }

    /// Blocks until `PAGE_GPU_READ` is lifted from `page` by `unprotect_gpu_read`.
    pub fn wait_gpu_read_cleared(&self, page: usize) {
        let mut guard = self
            .gpu_read_cleared
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while self.has_gpu_read_page(page) {
            guard = self
                .gpu_read_cleared
                .1
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    #[inline(always)]
    pub fn has_gpu_read_page(&self, page: usize) -> bool {
        page < self.flags.len() && self.flags[page].load(Ordering::Acquire) & PAGE_GPU_READ != 0
    }

    pub fn has_gpu_read(&self, start: usize, end: usize) -> bool {
        if self.gpu_read_pages.load(Ordering::Acquire) == 0 {
            return false;
        }
        Self::page_bounds(start, end).is_some_and(|(first, last)| {
            let mut bits = 0u8;
            for flag in &self.flags[first..=last] {
                bits |= flag.load(Ordering::Relaxed);
            }
            std::sync::atomic::fence(Ordering::Acquire);
            bits & PAGE_GPU_READ != 0
        })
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

    pub(super) fn code_epoch_counter(&self) -> Arc<AtomicU64> {
        self.code_epoch.clone()
    }

    /// The thread PAGE_WAKE writes wake (the GPU thread, once it runs)
    pub fn set_gpu_thread(&self, thread: std::thread::Thread) {
        let _ = self.gpu_thread.set(thread);
    }

    /// Marks (`on`) or unmarks the page a GPU wait packet watches
    pub fn set_wake(&self, page: usize, on: bool) {
        if on {
            self.wake_pages[page].store(true, Ordering::Release);
            self.set_flags(page, PAGE_WAKE);
        } else {
            self.clear_flags(page, PAGE_WAKE);
        }
    }

    /// Clears the sticky fence-page mark when physical frames are freed or recycled.
    pub fn clear_wake_pages(&self, range: std::ops::Range<usize>) {
        let end = range.end.min(self.wake_pages.len());
        for page in range.start.min(end)..end {
            self.wake_pages[page].store(false, Ordering::Release);
        }
    }

    /// Flags a page for the write watch (`PAGE_DEBUG`)
    pub fn mark_debug(&self, page: usize) {
        if self.flags(page) & PAGE_DEBUG == 0 {
            self.set_flags(page, PAGE_DEBUG);
        }
    }

    /// Publishes the code flag only after fastmem protection is in place. A second watcher
    /// can use the flag without waiting on the view lock. Keep the flag and its list entry
    /// under the same lock as invalidation so neither can outlive the other.
    pub fn mark_code(&self, page: usize) {
        let flags = &self.flags[page];
        if flags.load(Ordering::Acquire) & PAGE_CODE != 0 {
            return;
        }
        // Lock order: code pages before views, also used by code_changed.
        let mut code_pages = self.code_pages.lock().unwrap_or_else(|p| p.into_inner());
        let _views = self.lock_views();
        let old = flags.load(Ordering::Relaxed);
        if old & PAGE_CODE == 0 {
            if old == 0 {
                self.close_views(&[page]);
            }
            flags.fetch_or(PAGE_CODE, Ordering::Release);
            code_pages.push(page as u32);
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
    /// Call after storing the bytes so a reader cannot observe a new epoch with old data.
    pub fn written_by_gpu(&self, range: std::ops::Range<usize>) {
        self.note_gpu_write(range, true);
    }

    /// Records a resolve materialization into guest RAM when no cached memory texture overlaps
    /// `range`: advances `gpu_versions` and `gpu_epoch` without invalidating `texture_epoch`.
    pub fn materialized_by_gpu(&self, range: std::ops::Range<usize>) {
        self.note_gpu_write(range, false);
    }

    pub(super) fn gpu_store_done(&self, start: usize, bytes: usize, textures: bool) {
        if let Some((first, last)) = Self::page_bounds(start, start + bytes) {
            self.note_gpu_write(first..last + 1, textures);
        }
    }

    fn note_gpu_write(&self, range: std::ops::Range<usize>, bump_texture_epoch: bool) {
        if range
            .clone()
            .any(|page| self.flags(page) & !(PAGE_GPU | PAGE_GPU_READ) != 0)
        {
            return self.written(range);
        }
        let mut changed = false;
        let mut texture = false;
        for page in range {
            if self.flags(page) & PAGE_GPU != 0 {
                self.gpu_versions[page].fetch_add(1, Ordering::AcqRel);
                changed = true;
                if bump_texture_epoch {
                    texture |= self.texture_pages[page].load(Ordering::Acquire);
                }
            }
        }
        if changed {
            if texture {
                self.texture_epoch.fetch_add(1, Ordering::AcqRel);
            }
            self.gpu_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// A store reached watched texture page `page`: every watched page of that texture stops
    /// being watched at once and counts as written. The texture is copied again whole
    /// whichever of its pages was written, so the pages after the first tell nothing more,
    /// yet each took a fault of its own on the title's thread: a video's three 1280×720
    /// planes, decoded into the same memory every frame, were 360 faults a frame in Fable II
    /// (1 050 000 in a 225 s run on the phone, 4.9 s of the title's threads in this path)
    fn release_texture(&self, page: usize) {
        let Some(pages) = texture_range_pages(self.texture_ranges[page].load(Ordering::Acquire))
        else {
            return;
        };
        let mut released = 0u64;
        for page in pages {
            if !self.texture_pages[page].load(Ordering::Acquire) {
                continue;
            }
            // The flag cleared before the count, as in `written`
            let old = self.flags[page].fetch_and(!PAGE_GPU, Ordering::AcqRel);
            if old & PAGE_GPU == 0 {
                continue;
            }
            self.gpu_versions[page].fetch_add(1, Ordering::AcqRel);
            self.texture_pages[page].store(false, Ordering::Release);
            released += 1;
            trace_page([page], || "released with its texture".to_string());
        }
        if released == 0 {
            return;
        }
        WATCH_COSTS
            .textures_released
            .fetch_add(1, Ordering::Relaxed);
        WATCH_COSTS
            .texture_pages_released
            .fetch_add(released, Ordering::Relaxed);
        // Before the general count: a texture memo stamped between them is stale
        self.texture_epoch.fetch_add(1, Ordering::AcqRel);
        self.gpu_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Who waits for a word of this page to change looks at it again
    fn wake_pollers(&self, page: usize, flags: u8) {
        if flags & (PAGE_POLL | POLL_DIRTY) == PAGE_POLL {
            self.invalidate_poll(page);
        }
        if flags & PAGE_WAKE != 0 {
            if let Some(thread) = self.gpu_thread.get() {
                thread.unpark();
            }
        }
    }

    /// A write to flagged pages.
    #[cold]
    pub fn written(&self, pages: std::ops::Range<usize>) {
        let mut code = false;
        for page in pages.clone() {
            let flags = self.flags(page);
            code |= flags & PAGE_CODE != 0;
            self.wake_pollers(page, flags);
            // The flag cleared before the count: a watch in between sees the new count
            // after its mark, or marks again after the clear (the range then looks dirty once
            // more than needed, never clean when it is not)
            let began = (flags & PAGE_GPU != 0).then(std::time::Instant::now);
            trace_page([page], || {
                format!("a store caught ({})", self.page_state_text(page))
            });
            if flags & PAGE_GPU != 0 && self.texture_pages[page].load(Ordering::Acquire) {
                self.release_texture(page);
            }
            let cleared = flags & PAGE_GPU != 0 && self.clear_flags(page, PAGE_GPU) & PAGE_GPU != 0;
            if let Some(began) = began {
                let nanos = began.elapsed().as_nanos() as u64;
                WATCH_COSTS.stores.fetch_add(1, Ordering::Relaxed);
                WATCH_COSTS.store_nanos.fetch_add(nanos, Ordering::Relaxed);
                let kind = self.holds[page].load(Ordering::Relaxed) as usize;
                if let Some(of_kind) = WATCH_COSTS.by_kind.get(kind) {
                    of_kind.stores.fetch_add(1, Ordering::Relaxed);
                    of_kind.store_nanos.fetch_add(nanos, Ordering::Relaxed);
                }
            }
            if cleared {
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
        let mut pages = self.code_pages.lock().unwrap_or_else(|p| p.into_inner());
        for page in pages.drain(..) {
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
        let (first, last) = (start >> PAGE_SHIFT, (end - 1) >> PAGE_SHIFT);
        let range = texture_range_word(first, last);
        for page in first..=last {
            self.texture_ranges[page].store(range, Ordering::Release);
            self.texture_pages[page].store(true, Ordering::Release);
        }
        self.watch_around(start, end, HOLDS_TEXTURES, || {});
    }

    /// The summed versions of the pages of `start..end`: changes with any write to them
    pub fn range_version(&self, start: usize, end: usize) -> u32 {
        let sum = self.gpu_versions[start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT]
            .iter()
            .fold(0u32, |sum, version| {
                sum.wrapping_add(version.load(Ordering::Relaxed))
            });
        std::sync::atomic::fence(Ordering::Acquire);
        sum
    }

    /// Borrow existing GPU watches for an optional reader. Read the version before the flag:
    /// a concurrent store clears the flag before advancing the version.
    pub(super) fn tracked_range_version(&self, start: usize, length: u32) -> Option<u32> {
        let end = start.checked_add(length as usize)?;
        if start >= end || end > PHYSICAL_SIZE {
            return None;
        }
        (start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT).try_fold(0u32, |sum, page| {
            let version = self.gpu_versions[page].load(Ordering::Acquire);
            (self.flags[page].load(Ordering::Acquire) & PAGE_GPU != 0)
                .then(|| sum.wrapping_add(version))
        })
    }

    /// `GpuBus::watch` on physical bytes `start..end`: from now on writes there count, and
    /// the range's copy is taken as current. Called before the copy is read, so a write
    /// during or after the read shows up at the next `take_dirty`
    pub fn watch(&self, start: usize, end: usize) {
        self.watch_around(start, end, HOLDS_OTHER, || {});
    }

    /// `watch`, the pages counted as holding `holds` in the report
    pub fn watch_as(&self, start: usize, end: usize, holds: frey_gpu::bus::Watched) {
        let kind = match holds {
            frey_gpu::bus::Watched::Vertices => HOLDS_VERTICES,
            frey_gpu::bus::Watched::Indices => HOLDS_INDICES,
        };
        self.watch_around(start, end, kind, || {});
    }

    /// `watch`, with `meanwhile` run between taking the range's version and watching its
    /// pages: where a store on another thread may land (tests replay one there).
    ///
    /// The version is taken first. A store clears a page's flag before it advances the
    /// page's version (`written`, `release_texture`), so a flag still set below is cleared
    /// later and the version moves past the one taken: the range shows up dirty. A flag
    /// already cleared is set again below. Taken after the flags, a store in between left
    /// its page unwatched while the version taken already counted it: every later store
    /// there went unseen (Fable II's video: one of its six planes never uploaded again, every
    /// second frame of the film came out white)
    fn watch_around(&self, start: usize, end: usize, kind: usize, meanwhile: impl FnOnce()) {
        let version = self.range_version(start, end);
        meanwhile();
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
        WATCH_COSTS.watches.fetch_add(1, Ordering::Relaxed);
        let newly: &[usize] = match &overflow {
            Some(pages) => pages,
            None => &stack[..stack_len],
        };
        trace_page(first_page..=last_page, || {
            format!(
                "watched as {} with bytes {start:08X}..{end:08X}, version taken {version}, {} pages newly",
                HOLDS[kind],
                newly.len()
            )
        });
        if !newly.is_empty() {
            let began = std::time::Instant::now();
            self.set_flags_pages(newly, PAGE_GPU);
            let nanos = began.elapsed().as_nanos() as u64;
            let costs = &WATCH_COSTS;
            let by_page = costs
                .by_page
                .get_or_init(|| (0..self.flags.len()).map(|_| AtomicU32::new(0)).collect());
            let of_kind = &costs.by_kind[kind];
            of_kind.protecting_watches.fetch_add(1, Ordering::Relaxed);
            of_kind
                .pages_protected
                .fetch_add(newly.len() as u64, Ordering::Relaxed);
            of_kind.protect_nanos.fetch_add(nanos, Ordering::Relaxed);
            for &page in newly {
                self.holds[page].store(kind as u8, Ordering::Relaxed);
                by_page[page].fetch_add(1, Ordering::Relaxed);
                if self.texture_pages[page].load(Ordering::Relaxed) {
                    costs
                        .texture_pages_protected
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            costs.protecting_watches.fetch_add(1, Ordering::Relaxed);
            costs
                .pages_protected
                .fetch_add(newly.len() as u64, Ordering::Relaxed);
            costs.protect_nanos.fetch_add(nanos, Ordering::Relaxed);
            costs
                .longest_protect_nanos
                .fetch_max(nanos, Ordering::Relaxed);
        }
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
        let dirty = match seen.get_mut(&(start, end)) {
            Some(seen) if *seen != version => {
                *seen = version;
                true
            }
            _ => false,
        };
        trace_page(start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT, || {
            format!(
                "bytes {start:08X}..{end:08X} asked whether written: {dirty} (version {version})"
            )
        });
        dirty
    }
}

/// Guest memory as a command processor on its own thread sees it: the physical bytes, the
/// shared page state and register file. The CPU runs meanwhile; as on the console, the title
/// keeps the GPU's memory still until a fence says the GPU is done with it.
pub struct GpuView {
    fence_waker: Option<Box<dyn FnMut() + Send>>,
    data_written: bool,
    physical: *mut u8,
    pages: Arc<PageState>,
    registers: Registers,
    /// Versions of long ranges by (start, end), with the page state's epoch they were summed
    /// at: the renderer asks for each texture of each draw, and a 1280×720 output is 900
    /// pages (4 % of the GPU thread in Forza Horizon 2's level before this)
    range_versions: std::cell::RefCell<frey_gpu::fast_hash::FastMap<(usize, usize), (u64, u32)>>,
    readbacks: Option<Arc<crate::gpu_thread::ReadbackRequests>>,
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
            fence_waker: None,
            data_written: false,
            readbacks: None,
        }
    }

    pub(crate) fn set_fence_waker(&mut self, wake: impl FnMut() + Send + 'static) {
        self.fence_waker = Some(Box::new(wake));
    }

    pub(crate) fn set_readback_requests(
        &mut self,
        readbacks: Arc<crate::gpu_thread::ReadbackRequests>,
    ) {
        self.readbacks = Some(readbacks);
    }

    /// `length` physical bytes from `start`, clamped to physical memory
    fn span(&self, start: usize, length: usize) -> (usize, usize) {
        let start = start.min(PHYSICAL_SIZE);
        (start, (start + length).min(PHYSICAL_SIZE))
    }
}

impl GpuView {
    /// Guest-visible data arrived since the last check, including asynchronous renderer
    /// results delivered while the ring was empty.
    pub(crate) fn take_data_written(&mut self) -> bool {
        std::mem::take(&mut self.data_written)
    }

    fn store(&mut self, physical: u32, data: &[u8], bump_texture_epoch: bool) -> bool {
        let (start, end) = self.span(super::gpu_address(physical), data.len());
        if end == start {
            return false;
        }
        self.pages.writing(self.physical, start, end - start, || {
            // SAFETY: span bounds the copy to physical memory owned by this view.
            unsafe {
                super::single_store::store(self.physical.add(start), &data[..end - start]);
            }
        });
        let pages = start >> PAGE_SHIFT..((end - 1) >> PAGE_SHIFT) + 1;
        if bump_texture_epoch {
            self.pages.written_by_gpu(pages);
        } else {
            self.pages.materialized_by_gpu(pages);
        }
        true
    }

    /// Makes the calling thread the one PAGE_WAKE writes wake (the GPU thread at its start)
    pub fn wake_this_thread(&self) {
        self.pages.set_gpu_thread(std::thread::current());
    }
}

impl GpuBus for GpuView {
    fn try_dma_read(
        &self,
        ram: &frey_gpu::bus::RamId,
        address: u32,
        length: u32,
    ) -> Option<Box<dyn frey_gpu::bus::PendingRead>> {
        self.pin(ram, address, length)
    }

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

    fn write_fence(&mut self, physical: u32, value: u32) {
        self.write_physical(physical, value);
        self.pages
            .fences
            .publish(super::gpu_address(physical) as u32, value);
        if let Some(wake) = &mut self.fence_waker {
            wake();
        }
    }

    fn registers(&mut self) -> &mut Registers {
        &mut self.registers
    }

    fn shared_registers(&self) -> Option<&Registers> {
        Some(&self.registers)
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
        self.data_written |= self.store(physical, data, true);
    }

    fn try_copy_bytes(&mut self, source: u32, destination: u32, bytes: u32) -> bool {
        let source = super::gpu_address(source);
        let destination = super::gpu_address(destination);
        let bytes = bytes as usize;
        if bytes == 0 || bytes > PHYSICAL_SIZE - source.max(destination) {
            return false;
        }
        self.pages.writing(self.physical, destination, bytes, || {
            // SAFETY: both spans fit in this view's physical mapping. They may overlap.
            unsafe {
                std::ptr::copy(
                    self.physical.add(source),
                    self.physical.add(destination),
                    bytes,
                );
            }
        });
        let last = (destination + bytes - 1) >> PAGE_SHIFT;
        self.pages
            .written_by_gpu(destination >> PAGE_SHIFT..last + 1);
        self.data_written = true;
        true
    }

    fn materialize_gpu_bytes(&mut self, physical: u32, data: &[u8]) {
        self.data_written |= self.store(physical, data, false);
    }

    fn write_ring_read_pointer(&mut self, physical: u32, pointer: u32) {
        self.store(physical, &pointer.to_be_bytes(), true);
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

    fn watch_as(&mut self, holds: frey_gpu::bus::Watched, physical: u32, length: u32) {
        let (start, end) = self.span(super::gpu_address(physical), length.max(1) as usize);
        if end > start {
            self.pages.watch_as(start, end, holds);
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

    fn protect_gpu_read(&mut self, physical: u32, length: u32) {
        let (start, end) = self.span(super::gpu_address(physical), length.max(1) as usize);
        if end > start {
            self.pages.protect_gpu_read(start, end);
        }
    }

    fn unprotect_gpu_read(&mut self, physical: u32, length: u32) {
        let (start, end) = self.span(super::gpu_address(physical), length.max(1) as usize);
        if end > start {
            self.pages.unprotect_gpu_read(start, end);
        }
    }

    fn gpu_store_done(&mut self, physical: u32, length: u32, textures: bool) {
        self.pages
            .gpu_store_done(super::gpu_address(physical), length as usize, textures);
        self.data_written = true;
    }

    fn has_gpu_read(&self, physical: u32, length: u32) -> bool {
        let (start, end) = self.span(super::gpu_address(physical), length.max(1) as usize);
        end > start && self.pages.has_gpu_read(start, end)
    }

    #[inline]
    fn has_gpu_read_requests(&self) -> bool {
        self.readbacks
            .as_ref()
            .is_some_and(|requests| requests.has_pending())
    }

    fn take_gpu_read_requests(&mut self, out: &mut Vec<u32>) {
        if let Some(requests) = &self.readbacks {
            requests.drain_into(out);
        }
    }

    fn texture_epoch(&self) -> Option<u64> {
        Some(self.pages.texture_epoch())
    }

    fn tracked_range_version(&self, physical: u32, length: u32) -> Option<u32> {
        self.pages
            .tracked_range_version(super::gpu_address(physical), length)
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
mod epoch_tests {
    use std::time::{Duration, Instant};

    use frey_cpu::memory::Memory;

    use super::*;
    use crate::memory::GuestMemory;

    const PHYSICAL: u32 = PAGE_SIZE;
    const ADDRESS: u32 = PHYSICAL_64K_BASE + PHYSICAL;
    const ORIGINAL: u32 = 0x3860_0001; // li r3,1
    const REPLACEMENT: u32 = 0x3860_0002; // li r3,2

    fn check_write_publication(
        mut observer: GuestMemory,
        expected: u32,
        write: impl FnOnce(&mut GuestMemory) + Send,
    ) {
        observer.watch_code(ADDRESS).unwrap();
        GpuBus::watch(&mut observer, PHYSICAL, 4);
        let pages = observer.pages_state.clone();
        let code_epoch = pages.code_epoch();
        let gpu_epoch = pages.gpu_epoch();
        let mut writer = observer.view();

        std::thread::scope(|scope| {
            // A write to a page watched by the GPU and the CPU advances the GPU epoch
            // before it takes this lock to publish the code epoch. Hold it to observe the
            // bytes while the writer is still inside invalidation.
            let _code_pages = pages.code_pages.lock().unwrap();
            scope.spawn(move || write(&mut writer));
            let deadline = Instant::now() + Duration::from_secs(5);
            while pages.gpu_epoch() == gpu_epoch {
                assert!(
                    Instant::now() < deadline,
                    "Write did not notify the GPU watcher"
                );
                std::thread::yield_now();
            }
            assert_eq!(pages.code_epoch(), code_epoch);
            assert_eq!(observer.read_u32(ADDRESS), Ok(expected));
        });
        assert!(pages.code_epoch() > code_epoch);
    }

    fn check_gpu_write_publication(write: impl FnOnce(&mut GuestMemory, u32, &[u8]) + Send) {
        let mut observer = GuestMemory::new();
        observer.write_u32(ADDRESS, ORIGINAL).unwrap();
        check_write_publication(observer, REPLACEMENT, |writer| {
            write(writer, PHYSICAL, &REPLACEMENT.to_be_bytes());
        });
    }

    /// What copies of guest memory rely on (the renderer's `version_then_watch`): the version
    /// is read before the watch. A store right after the watch stops the watch, so a version
    /// read after it never changes again whatever the title stores
    #[test]
    fn a_store_right_after_a_watch_shows_only_against_a_version_read_before_it() {
        let pages = PageState::default();
        let page = PAGE_SIZE as usize;
        let (start, end) = (page, 2 * page);
        let before = pages.range_version(start, end);
        pages.watch(start, end);
        pages.touch(start, 4);
        let after = pages.range_version(start, end);
        assert_ne!(
            before, after,
            "a copy kept at the version read first looks written"
        );
        pages.touch(start, 4);
        pages.touch(start + 8, 4);
        assert_eq!(
            pages.range_version(start, end),
            after,
            "the page is not watched any more: no later store shows"
        );
    }

    /// Views are made read-only only where a store made them writable, and a store opens
    /// only the view it came through
    #[test]
    fn a_page_opens_the_view_a_store_came_through_and_closes_only_open_views() {
        let pages = PageState::default();
        let page = 5usize;
        let physical = (page << PAGE_SHIFT) as u32;
        let closed = |pages: &PageState, list: &[usize]| {
            let mut runs = Vec::new();
            pages.closed_runs(list, |address, bytes| runs.push((address, bytes)));
            runs
        };
        let opened = |pages: &PageState, address: u32| {
            let mut runs = Vec::new();
            pages.opened_runs(page, address, |shown, bytes| runs.push((shown, bytes)));
            runs
        };
        let size = PAGE_SIZE as usize;
        // The physical windows show every page from the start: three views to close
        assert_eq!(
            closed(&pages, &[page]),
            [
                (PHYSICAL_64K_BASE | physical, size),
                (PHYSICAL_16M_BASE | physical, size),
                (physical_to_window(physical, PHYSICAL_4K_BASE), size),
            ]
        );
        // Closed already: watched again without a call
        assert_eq!(closed(&pages, &[page]), []);
        // A store through one window opens that view alone, once
        let through = PHYSICAL_16M_BASE | physical | 0x123;
        assert_eq!(
            opened(&pages, through),
            [(PHYSICAL_16M_BASE | physical, size)]
        );
        assert_eq!(opened(&pages, through), []);
        // and only that one is closed when the page is watched again
        assert_eq!(
            closed(&pages, &[page]),
            [(PHYSICAL_16M_BASE | physical, size)]
        );
        // A flagged page opens no view
        pages.flags[page].store(PAGE_GPU, Ordering::Release);
        assert_eq!(opened(&pages, through), []);
        // An address that shows another page opens nothing
        pages.flags[page].store(0, Ordering::Release);
        assert_eq!(
            opened(&pages, PHYSICAL_16M_BASE | (physical + PAGE_SIZE)),
            []
        );
    }

    /// Consecutive pages of one view close with one call; a store to a released texture
    /// opens its view of the whole texture with one call
    #[test]
    fn runs_of_pages_take_one_call_a_view() {
        let pages = PageState::default();
        let size = PAGE_SIZE as usize;
        let mut runs = Vec::new();
        pages.closed_runs(&[8, 9, 10, 12], |address, bytes| {
            runs.push((address, bytes))
        });
        assert_eq!(runs.len(), 6);
        assert_eq!(runs[0], (PHYSICAL_64K_BASE | (8 << PAGE_SHIFT), 3 * size));
        assert_eq!(runs[1], (PHYSICAL_64K_BASE | (12 << PAGE_SHIFT), size));
        // Pages 8..=10 are a texture's; page 9 is watched again meanwhile
        let range = texture_range_word(8, 10);
        for page in 8..=10 {
            pages.texture_ranges[page].store(range, Ordering::Release);
        }
        pages.flags[9].store(PAGE_GPU, Ordering::Release);
        let mut runs = Vec::new();
        pages.opened_runs(
            8,
            PHYSICAL_64K_BASE | (8 << PAGE_SHIFT),
            |address, bytes| runs.push((address, bytes)),
        );
        assert_eq!(
            runs,
            [
                (PHYSICAL_64K_BASE | (8 << PAGE_SHIFT), size),
                (PHYSICAL_64K_BASE | (10 << PAGE_SHIFT), size),
            ]
        );
    }

    #[test]
    fn physical_page_reuse_publishes_zeroes_before_invalidation() {
        let allocate = |memory: &mut GuestMemory| {
            assert_eq!(
                memory.allocate_physical_range(
                    PAGE_SIZE,
                    PAGE_SIZE,
                    PHYSICAL,
                    PHYSICAL + PAGE_SIZE
                ),
                Some(PHYSICAL)
            );
        };
        let mut observer = GuestMemory::new();
        let epoch = observer.code_epoch();
        allocate(&mut observer);
        assert_eq!(observer.code_epoch(), epoch);
        observer.write_u32(ADDRESS, ORIGINAL).unwrap();
        observer.free_physical_range(PHYSICAL, PAGE_SIZE);

        // The physical window can still be decoded after the frame returns to the pool.
        check_write_publication(observer, 0, allocate);
    }

    #[test]
    fn gpu_moves_publish_the_destination_after_copying_overlapping_bytes() {
        let mut memory = GuestMemory::new();
        let mut gpu = memory.gpu_view();
        let start = PAGE_SIZE - 4;
        for (from, to) in [(0, 2), (2, 0)] {
            gpu.write_bytes(start, b"abcdefgh");
            gpu.take_data_written();
            gpu.watch_for_textures(start, 8);
            let epoch = gpu.texture_epoch();
            let versions = [start, PAGE_SIZE].map(|p| gpu.range_version(p, 4));
            assert!(gpu.try_copy_bytes(start + from, start + to, 6));
            let expected = if from == 0 { b"ababcdef" } else { b"cdefghgh" };
            assert_eq!(gpu.physical_bytes(start, 8), Some(expected.as_slice()));
            assert!(gpu.take_data_written());
            assert_ne!(gpu.texture_epoch(), epoch);
            for (p, version) in [start, PAGE_SIZE].into_iter().zip(versions) {
                assert_ne!(gpu.range_version(p, 4), version);
            }
        }
        let last = PHYSICAL_SIZE as u32 - 1;
        assert!(!gpu.try_copy_bytes(last, start, 2));
        assert!(!gpu.try_copy_bytes(start, last, 2));
        assert!(!gpu.take_data_written());
    }

    #[test]
    fn gpu_writes_publish_bytes_before_invalidation_on_the_gpu_thread() {
        check_gpu_write_publication(|memory, address, data| {
            memory.gpu_view().write_bytes(address, data);
        });
    }

    #[test]
    fn gpu_writes_publish_bytes_before_invalidation_on_the_system_thread() {
        check_gpu_write_publication(GpuBus::write_bytes);
    }

    #[test]
    fn borrowing_a_version_never_arms_or_rearms_a_write_watch() {
        let pages = PageState::new(None);
        let page = PAGE_SIZE as usize;
        let version = || pages.tracked_range_version(page, (2 * page) as u32);
        assert_eq!(version(), None);
        pages.watch(page, 2 * page);
        assert_eq!(version(), None);
        assert_eq!(pages.flags(2) & PAGE_GPU, 0);
        pages.watch(2 * page, 3 * page);
        assert_eq!(version(), Some(0));
        pages.written(2..3);
        for _ in 0..3 {
            assert_eq!(version(), None);
            assert_eq!(pages.flags(2) & PAGE_GPU, 0);
        }
        pages.watch(2 * page, 3 * page);
        assert_eq!(version(), Some(1));
    }

    #[test]
    fn a_store_to_a_texture_releases_all_its_pages_and_no_others() {
        let pages = PageState::new(None);
        let page = PAGE_SIZE as usize;
        // A texture of pages 8..=10, another of page 11, a vertex buffer in page 12
        pages.watch_for_textures(8 * page, 11 * page);
        pages.watch_for_textures(11 * page, 12 * page);
        pages.watch(12 * page, 13 * page);
        let before = (
            pages.range_version(8 * page, 11 * page),
            pages.range_version(11 * page, 13 * page),
            pages.texture_epoch(),
        );
        pages.written(9..10);
        // All three pages count as written and are no longer watched; the others stay
        assert_eq!(
            pages.range_version(8 * page, 11 * page),
            before.0.wrapping_add(3)
        );
        assert_eq!(pages.range_version(11 * page, 13 * page), before.1);
        assert!(pages.texture_epoch() > before.2);
        assert!((8..11).all(|p| pages.flags(p) & PAGE_GPU == 0));
        assert!((11..13).all(|p| pages.flags(p) & PAGE_GPU != 0));
        // Watched again, the next store releases it again
        pages.watch_for_textures(8 * page, 11 * page);
        pages.written(10..11);
        assert_eq!(
            pages.range_version(8 * page, 11 * page),
            before.0.wrapping_add(6)
        );
    }

    #[test]
    fn a_store_while_a_watched_range_is_watched_again_is_not_lost() {
        let pages = PageState::new(None);
        let page = PAGE_SIZE as usize;
        for texture in [false, true] {
            let (start, end) = (8 * page, 11 * page);
            let watch = |meanwhile: &dyn Fn()| {
                if texture {
                    for p in 8..11 {
                        pages.texture_ranges[p].store(texture_range_word(8, 10), Ordering::Release);
                        pages.texture_pages[p].store(true, Ordering::Release);
                    }
                }
                pages.watch_around(start, end, HOLDS_OTHER, meanwhile);
            };
            watch(&|| {});
            assert!(!pages.take_dirty(start, end));
            // The title stores to the range while the GPU thread watches it again
            watch(&|| pages.written(9..10));
            assert!(
                pages.take_dirty(start, end),
                "texture {texture}: the store counts"
            );
            assert!(
                (8..11).all(|p| pages.flags(p) & PAGE_GPU != 0),
                "texture {texture}: the pages are watched again"
            );
            // And the next store is seen too
            pages.written(10..11);
            assert!(
                pages.take_dirty(start, end),
                "texture {texture}: a later store counts"
            );
            pages.watch(start, end);
        }
    }

    #[test]
    fn a_texture_range_word_names_its_pages() {
        assert_eq!(texture_range_pages(texture_range_word(8, 10)), Some(8..=10));
        assert_eq!(texture_range_pages(texture_range_word(0, 0)), Some(0..=0));
        assert_eq!(texture_range_pages(0), None);
    }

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
        // Materializing a non-overlapping resolve output advances `gpu_epoch` and page versions
        // without invalidating `texture_epoch`.
        let (texture, general, version) = (
            pages.texture_epoch(),
            pages.gpu_epoch(),
            pages.range_version(4 * page, 6 * page),
        );
        pages.materialized_by_gpu(4..5);
        assert_eq!(pages.texture_epoch(), texture);
        assert!(pages.gpu_epoch() > general);
        assert_ne!(pages.range_version(4 * page, 6 * page), version);
    }

    #[test]
    fn pending_load_joins_one_request_per_page_and_cannot_miss_completion() {
        let pages = PageState::new(None);
        let start = 12usize << PAGE_SHIFT;
        let next = 13usize << PAGE_SHIFT;
        pages.protect_gpu_read(start, next + 1);
        let count = Arc::new(AtomicU32::new(0));
        let register = |p| {
            let count = count.clone();
            pages.on_readable(
                p,
                Box::new(move || {
                    count.fetch_add(1, Ordering::Release);
                }),
            )
        };
        for i in 0..4 {
            assert_eq!(register(12), i == 0);
        }
        assert!(register(13));
        pages.unprotect_gpu_read(start, next);
        assert_eq!(count.load(Ordering::Acquire), 4);
        assert!(!register(12));
        assert_eq!(count.load(Ordering::Acquire), 5);
        pages.protect_gpu_read(start, next);
        assert!(register(12));
        pages.unprotect_gpu_read(next, next + 1);
        assert_eq!(count.load(Ordering::Acquire), 6);
        pages.unprotect_gpu_read(start, next);
        assert_eq!(count.load(Ordering::Acquire), 7);
    }

    #[test]
    fn wait_gpu_read_cleared_wakes_on_unprotect() {
        let pages = Arc::new(PageState::new(None));
        let page = 12usize;
        let start = page << PAGE_SHIFT;
        let end = (page + 1) << PAGE_SHIFT;
        pages.protect_gpu_read(start, end);
        assert_eq!(pages.gpu_read_pages.load(Ordering::Acquire), 1);

        let publisher = pages.clone();
        let thread = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            publisher.unprotect_gpu_read(start, end);
        });

        pages.wait_gpu_read_cleared(page);
        thread.join().unwrap();
        assert!(!pages.has_gpu_read_page(page));
        assert_eq!(pages.gpu_read_pages.load(Ordering::Acquire), 0);
        assert!(!pages.has_gpu_read(start, end));
    }

    #[test]
    fn overlapping_ram_changes_cannot_return_an_old_epoch() {
        let state = PageState::new(None);
        let old = state.direct_ram_epoch().unwrap();
        let first = state.change_ram_view();
        let second = state.change_ram_view();
        assert!(state.direct_ram_epoch().is_none());
        drop(first);
        assert!(state.direct_ram_epoch().is_none());
        drop(second);
        assert_ne!(state.direct_ram_epoch().unwrap(), old);
    }
}
