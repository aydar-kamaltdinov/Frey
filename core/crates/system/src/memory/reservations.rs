// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PowerPC Book II v2.02 §§1.7.3.1 and 3.3.2. A store, even of the same
//! value, breaks another core's reservation on the physical granule.
//!
//! `FREY_STRICT_RESERVATIONS=1` enables this reference path on all views of
//! guest RAM. Normal runs keep the native compare-exchange approximation.
//! Force `FREY_FASTMEM=1` only to test traps against the paged JIT.
//!
//! Serialize the version check with the actual write. DMA waits and GPU
//! readbacks precede these locks. Never keep a lock between guest instructions.

use super::*;
use frey_cpu::state::Reservation;
use std::sync::atomic::AtomicU64;
use std::sync::Weak;

const GRANULE: usize = frey_cpu::memory::RESERVATION_GRANULE as usize;
const PER_PAGE: usize = PAGE_SIZE as usize / GRANULE;
const _: () = assert!(PER_PAGE == u32::BITS as usize);

/// Worker views are rebuilt on every scheduling slice. Keep only the paged
/// JIT registration across slices, never a readback queue or a guest mapping.
#[derive(Default)]
pub(crate) struct WorkerReservations {
    pages: Weak<PageState>,
    view: Option<Arc<PagedView>>,
}

impl WorkerReservations {
    /// Called once for each persistent worker before dispatching its next job.
    pub(crate) fn bind(&mut self, memory: &mut GuestMemory) {
        let Some(reservations) = &memory.pages_state.reservations else {
            return;
        };
        if !memory.pages_state.fastmem_base().is_null() {
            return;
        }
        if !std::ptr::eq(self.pages.as_ptr(), Arc::as_ptr(&memory.pages_state)) {
            self.pages = Arc::downgrade(&memory.pages_state);
            self.view = Some(reservations.register());
        }
        memory.paged_run.clone_from(&self.view);
    }
}

#[derive(Default)]
struct Watched {
    // A recycled frame can have the same address, bytes and granule version.
    // Its new watch must not accept any reservation from its predecessor.
    generation: u64,
    // Only the first reserving executor can bypass the handler, and only
    // on granules that nobody else has ever reserved on this frame.
    owner: Weak<PagedView>,
    private: u32,
    open: u32,
    version: [u64; PER_PAGE],
    // Paged JIT code might have checked a page flag or granule bit just
    // before we set it. Don't grant reservations until those runs return.
    earlier: Vec<(Weak<PagedView>, u64)>,
}

/// Distinct across RAM instances. Page locks publish the generation with
/// the watch; existing watches need no global atomic on LR or SC.
fn new_watch_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .expect("reservation watch generations exhausted")
}

impl Watched {
    fn ready(&mut self) -> bool {
        self.earlier.retain(|(worker, run)| {
            worker
                .upgrade()
                .is_some_and(|worker| worker.sequence.load(Ordering::SeqCst) == *run)
        });
        self.earlier.is_empty()
    }

    fn remember_run(&mut self, worker: &Arc<PagedView>) {
        let run = worker.sequence.load(Ordering::SeqCst);
        if run & 1 != 0 {
            self.earlier.push((Arc::downgrade(worker), run));
        }
    }

    /// The store has invalidated every token on this granule. Further stores
    /// by its sole reserving executor may go direct until another LR. Other
    /// views keep trapping and an LR on any view must close the bit first.
    fn allow_direct(&mut self, page: usize, index: usize) {
        let bit = 1 << index;
        if self.private & !self.open & bit == 0 || !self.ready() || watched::range().is_some() {
            return;
        }
        if let Some(owner) = self.owner.upgrade() {
            self.open |= bit;
            owner.masks[page].fetch_and(!bit, Ordering::Release);
        }
    }

    /// A GPU consumer makes the page shared. Close private stores before
    /// sampling the owner, including stores already past their mask check.
    fn share_with_gpu(&mut self, page: usize) {
        self.private = 0;
        if self.open != 0 {
            if let Some(owner) = self.owner.upgrade() {
                owner.masks[page].fetch_or(self.open, Ordering::SeqCst);
                self.remember_run(&owner);
            }
            self.open = 0;
        }
    }

    fn invalidate(&mut self, first: usize, last: usize) {
        for version in &mut self.version[first..=last] {
            *version = version.wrapping_add(1);
            if *version == 0 {
                self.generation = new_watch_generation();
            }
        }
    }
}

fn index(physical: usize) -> usize {
    (physical % PAGE_SIZE as usize) / GRANULE
}

pub(super) struct Reservations {
    // Allocate on the first reserved load or debugger watch. The lock also
    // fences software writers already in flight at that point.
    pages: Box<[Mutex<Option<Box<Watched>>>]>,
    // Template for newly registered workers. Private exceptions only
    // affect the owner's copy. Writers hold the page lock and registry lock.
    masks: Box<[AtomicU32]>,
    paged: Mutex<Vec<Weak<PagedView>>>,
}

impl Reservations {
    pub(super) fn new() -> Self {
        Self {
            pages: (0..PHYSICAL_PAGE_COUNT).map(|_| Mutex::new(None)).collect(),
            masks: (0..PHYSICAL_PAGE_COUNT)
                .map(|_| AtomicU32::new(0))
                .collect(),
            paged: Mutex::default(),
        }
    }

    /// The readback flag excludes new reserved accesses. Drain any access
    /// that saw the old flags before the GPU starts modifying RAM directly.
    pub(super) fn gpu_takes_page(&self, page: usize) {
        let mut guard = self.pages[page].lock().unwrap();
        if let Some(watch) = guard.as_mut() {
            watch.share_with_gpu(page);
            watch.invalidate(0, PER_PAGE - 1);
        }
    }

    /// Never wait for a JIT run here. Its CPU may itself be waiting for
    /// this readback. The GPU has already closed private stores on this page.
    pub(super) fn ready_for_resolve(&self, page: usize) -> bool {
        let Ok(mut guard) = self.pages[page].try_lock() else {
            return false;
        };
        guard
            .as_mut()
            .is_none_or(|watch| watch.open == 0 && watch.ready())
    }

    /// The caller owns the DMA slots, so software stores cannot grant a
    /// new exception until the pin has been installed or abandoned.
    pub(super) fn can_pin(&self, page: usize) -> bool {
        let mut guard = self.pages[page].lock().unwrap();
        let Some(watch) = guard.as_mut() else {
            return true;
        };
        watch.share_with_gpu(page);
        watch.ready()
    }

    pub(super) fn release(&self, page: usize, clear_trap: impl FnOnce()) {
        let mut guard = self.pages[page].lock().unwrap();
        *guard = None;
        // The debugger can still require this page after recycling.
        let keep = watched::range().is_some();
        let mask = if keep { u32::MAX } else { 0 };
        {
            let workers = self.paged.lock().unwrap();
            self.masks[page].store(mask, Ordering::Relaxed);
            for worker in workers.iter().filter_map(Weak::upgrade) {
                worker.masks[page].store(mask, Ordering::SeqCst);
            }
        }
        if !keep {
            clear_trap();
        }
    }

    /// The debugger requests all granules after installing the page trap.
    pub(super) fn watch_whole_page(&self, page: usize) {
        let mut guard = self.pages[page].lock().unwrap();
        self.arm(page, u32::MAX, None, &mut guard);
    }

    fn arm<'a>(
        &self,
        page: usize,
        bits: u32,
        own: Option<&Arc<PagedView>>,
        guard: &'a mut Option<Box<Watched>>,
    ) -> &'a mut Watched {
        let old = self.masks[page].load(Ordering::Relaxed);
        let first = guard.is_none();
        let watch = guard.get_or_insert_with(|| {
            Box::new(Watched {
                generation: new_watch_generation(),
                owner: own.map(Arc::downgrade).unwrap_or_default(),
                ..Watched::default()
            })
        });
        let mine = own.is_some_and(|w| std::ptr::eq(watch.owner.as_ptr(), Arc::as_ptr(w)));
        if mine {
            watch.private |= bits & !old;
        } else {
            // A foreign LR permanently retires the exception for these bits.
            watch.private &= !bits;
        }

        // Publish before sampling each run. A writer could already have
        // passed the old test, or it must observe the newly published bit.
        // Registration takes the same lock to copy a consistent template.
        if first || old & bits != bits {
            let workers = self.paged.lock().unwrap();
            self.masks[page].store(old | bits, Ordering::Relaxed);
            for worker in workers.iter().filter_map(Weak::upgrade) {
                worker.masks[page].fetch_or(bits, Ordering::SeqCst);
                if !own.is_some_and(|w| Arc::ptr_eq(w, &worker)) {
                    watch.remember_run(&worker);
                }
            }
        } else if watch.open & bits != 0 {
            // Only the owner could have skipped a check. Its own earlier
            // stores have finished before it enters this memory helper.
            if let Some(owner) = watch.owner.upgrade() {
                owner.masks[page].fetch_or(bits, Ordering::SeqCst);
                if !mine {
                    watch.remember_run(&owner);
                }
            }
        }
        watch.open &= !bits;
        watch
    }

    pub(super) fn register(&self) -> Arc<PagedView> {
        let mut workers = self.paged.lock().unwrap();
        let worker = Arc::new(PagedView {
            sequence: AtomicU64::new(0),
            masks: self
                .masks
                .iter()
                .map(|m| AtomicU32::new(m.load(Ordering::Relaxed)))
                .collect(),
        });
        workers.retain(|w| w.strong_count() != 0);
        workers.push(Arc::downgrade(&worker));
        worker
    }

    pub(super) fn direct<T>(&self, page: usize, access: impl FnOnce() -> T) -> Option<T> {
        let guard = self.pages[page].lock().unwrap();
        guard.is_none().then(access)
    }

    #[inline]
    pub(super) fn writing<T>(&self, start: usize, len: usize, write: impl FnOnce() -> T) -> T {
        if len == 0 {
            return write();
        }
        let end = start + len - 1;
        let range = &self.pages[start >> PAGE_SHIFT..=end >> PAGE_SHIFT];
        if let [page] = range {
            let mut guard = page.lock().unwrap();
            let Some(watch) = guard.as_mut() else {
                return write();
            };
            let (first, last) = (index(start), index(end));
            watch.invalidate(first, last);
            let result = write();
            if first == last {
                watch.allow_direct(start >> PAGE_SHIFT, first);
            }
            return result;
        }
        // Bulk copies can span multiple pages. Always lock in physical order.
        let mut guards: Vec<_> = range.iter().map(|page| page.lock().unwrap()).collect();
        for (i, guard) in guards.iter_mut().enumerate() {
            if let Some(watch) = guard.as_mut() {
                let first = if i == 0 { index(start) } else { 0 };
                let last = if i + 1 == range.len() {
                    index(end)
                } else {
                    PER_PAGE - 1
                };
                watch.invalidate(first, last);
            }
        }
        write()
    }

    fn conditional(
        &self,
        start: usize,
        reservation: Option<Reservation>,
        swap: impl FnOnce() -> bool,
    ) -> bool {
        let mut guard = self.pages[start >> PAGE_SHIFT].lock().unwrap();
        let granule = index(start);
        if let Some(r) = reservation {
            let Some(watch) = guard.as_ref() else {
                return false;
            };
            if r.generation != watch.generation || r.version != watch.version[granule] {
                return false;
            }
        }
        if !swap() {
            return false;
        }
        if let Some(watch) = guard.as_mut() {
            watch.invalidate(granule, granule);
        }
        true
    }
}

impl GuestMemory {
    pub(super) fn reserve_word(
        &mut self,
        address: u32,
        size: usize,
    ) -> Result<Reservation, LoadError> {
        let Some(reservations) = &self.pages_state.reservations else {
            return frey_cpu::memory::load_with_generation(self, address, size);
        };
        if !matches!(size, 4 | 8) || address as usize % size != 0 || is_gpu_register(address) {
            return Err(MemoryFault {
                address,
                write: false,
            }
            .into());
        }
        let pages = &self.pages_state;
        loop {
            let start = self.translate(address, false)?;
            let page = start >> PAGE_SHIFT;
            if pages.has_gpu_read_page(page) {
                if self.defer_loads {
                    return Err(LoadError::Pending(page as u32));
                }
                if !self.materialize_gpu_page(page) {
                    return Err(MemoryFault {
                        address,
                        write: false,
                    }
                    .into());
                }
                // Readback can block while another view recycles the frame.
                continue;
            }
            // Lock order: view transitions before software page guards.
            pages.trap_stores(page);
            let mut guard = reservations.pages[page].lock().unwrap();
            if pages.flags(page) & pages::PAGE_STORE_TRAP == 0
                || pages.has_gpu_read_page(page)
                || self.translate(address, false)? != start
            {
                // The frame was recycled or handed to the GPU while entering.
                continue;
            }
            let watch =
                reservations.arm(page, 1 << index(start), self.paged_run.as_ref(), &mut guard);
            let ready = watch.ready();
            // SAFETY: naturally aligned, within the translated page. The lock
            // serializes RAM stores; an old paged JIT run precludes a valid token.
            let value = unsafe {
                let ptr = self.physical.as_mut_ptr_shared().add(start);
                if size == 4 {
                    u64::from(u32::from_be(
                        AtomicU32::from_ptr(ptr.cast()).load(Ordering::Acquire),
                    ))
                } else {
                    u64::from_be(AtomicU64::from_ptr(ptr.cast()).load(Ordering::Acquire))
                }
            };
            return Ok(Reservation {
                address,
                physical: start as u32,
                domain: pages.reservation_clock.domain,
                size: if ready { size as u32 } else { 0 },
                value,
                version: watch.version[index(start)],
                generation: watch.generation,
            });
        }
    }

    pub(super) fn swap_ram(
        &mut self,
        address: u32,
        start: usize,
        size: usize,
        expected: u64,
        new: u64,
        reservation: Option<Reservation>,
    ) -> Result<bool, MemoryFault> {
        let current = self.accessible_page(start, size, address, true)?;
        if reservation.is_some() && current != start {
            return Ok(false);
        }
        let start = current;
        let base = self.physical.as_mut_ptr_shared();
        let pages = &self.pages_state;
        let swapped = pages.dma_writing(base, start, size, || {
            let swap = || {
                if pages.has_gpu_read_page(start >> PAGE_SHIFT) {
                    return false;
                }
                // SAFETY: a naturally aligned word inside the translated RAM page.
                unsafe {
                    let pointer = base.add(start);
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
                }
            };
            match (&pages.reservations, reservation) {
                (Some(watches), token) => watches.conditional(start, token, swap),
                (None, None) => swap(),
                // Readback or DMA may have blocked after the initial check.
                // Even the same physical frame may now have a new owner.
                (None, Some(token)) => pages
                    .reservation_clock
                    .claim(&token)
                    .is_some_and(|claim| claim.finish(swap())),
            }
        });
        if swapped {
            let bytes = new.to_be_bytes();
            watched::note(address, &bytes[8 - size..], self.watch_instruction);
            if self.watch.is_some() {
                self.record_watch(address, &bytes[8 - size..]);
            }
            self.touch_page(start, size);
        }
        Ok(swapped)
    }
}
