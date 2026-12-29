// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A DMA source is immutable until its last use. Direct JIT stores fault on
//! PAGE_DMA. Software stores hold a shared page lock for the actual write,
//! so installing a new source cannot race a store that already passed its check.
//! Only the imported allocation needs the table.

use super::{GpuView, PageState, PAGE_GPU_READ};
use crate::memory::map::{PAGE_SHIFT, PHYSICAL_PAGE_COUNT, PHYSICAL_SIZE};
use frey_gpu::bus::{DmaSource, PendingRead, RamId, WaitForRead};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard};
use std::time::Instant;

pub(super) const PAGE_DMA: u8 = 1 << 7;
type Slot = RwLock<Option<Arc<Source>>>;

pub(super) struct Reads {
    id: RamId,
    pages: Box<[Slot]>,
    costs: Box<Costs>,
}

impl Reads {
    fn new(id: RamId) -> Self {
        Self {
            id,
            pages: (0..PHYSICAL_PAGE_COUNT).map(|_| Slot::default()).collect(),
            costs: Box::default(),
        }
    }

    fn slots(&self, bytes: Range<usize>) -> &[Slot] {
        &self.pages[bytes.start >> PAGE_SHIFT..=(bytes.end - 1) >> PAGE_SHIFT]
    }
}

// Per imported allocation. Only a pin, its commit/cancellation and a conflicting
// writer update these counters. Ordinary stores never sample the clock.
#[derive(Default)]
struct Costs {
    direct: Transfers,
    snapshots: Transfers,
    cancelled: Transfers,
    busy: Transfers,
    occupied: Transfers,
    readback: Transfers,
    wrong_ram: Transfers,
    invalid: Transfers,
    cpu_waits: Waits,
    gpu_waits: Waits,
}

#[derive(Default)]
struct Transfers {
    count: AtomicU64,
    bytes: AtomicU64,
}

impl Transfers {
    fn record(&self, bytes: usize) {
        self.count.fetch_add(1, Relaxed);
        self.bytes.fetch_add(bytes as u64, Relaxed);
    }
}

impl std::fmt::Display for Transfers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} / {}",
            self.count.load(Relaxed),
            self.bytes.load(Relaxed)
        )
    }
}

#[derive(Default)]
struct Waits {
    count: AtomicU64,
    nanos: AtomicU64,
    longest: AtomicU64,
}

impl Waits {
    fn record(&self, nanos: u64) {
        self.count.fetch_add(1, Relaxed);
        self.nanos.fetch_add(nanos, Relaxed);
        self.longest.fetch_max(nanos, Relaxed);
    }
}

impl std::fmt::Display for Waits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} ({:.3} ms total, {:.3} ms longest)",
            self.count.load(Relaxed),
            self.nanos.load(Relaxed) as f64 / 1e6,
            self.longest.load(Relaxed) as f64 / 1e6,
        )
    }
}

impl crate::memory::GuestMemory {
    /// Pin requests that reached the imported allocation. A refused request
    /// counts its full requested length, regardless of the caller's fallback.
    pub fn dma_report(&self) -> Option<String> {
        let c = &self.pages_state.dma_reads.as_ref()?.costs;
        Some(format!(
            "DMA reads (count / bytes): direct {}, snapshots {}, cancelled {}\n  \
             DMA pin refusals (count / requested bytes): busy lock {}, page already pinned {}, pending GPU readback {}, wrong RAM {}, invalid range {}\n  \
             DMA writer waits after commit: CPU {}, GPU thread {}",
            c.direct, c.snapshots, c.cancelled, c.busy, c.occupied, c.readback,
            c.wrong_ram, c.invalid, c.cpu_waits, c.gpu_waits,
        ))
    }
}

struct Source {
    bytes: Range<usize>,
    state: Mutex<State>,
}

enum State {
    Pending,
    Saved(Vec<u8>),
    Direct(WaitForRead),
    /// A direct read finished, possibly while another writer waited for the mutex.
    Done,
    /// No GPU wait was needed (a snapshot or cancellation).
    Skipped,
}

impl Source {
    // Called with the source locked. The slots remain occupied until retirement,
    // but no later JIT store needs to fault once the source has been consumed.
    fn release_flags(&self, pages: &PageState) {
        for page in self.bytes.start >> PAGE_SHIFT..=(self.bytes.end - 1) >> PAGE_SHIFT {
            pages.clear_flags(page, PAGE_DMA);
        }
    }

    #[cold]
    fn wait(&self, pages: &PageState, costs: &Costs) {
        let began = Instant::now();
        {
            // Retirement must not recycle the fence while a writer waits.
            let mut state = self.state.lock().unwrap();
            match &*state {
                State::Direct(wait) => {
                    wait();
                    self.release_flags(pages);
                    *state = State::Done;
                }
                State::Done => {} // Include a writer queued behind another waiter or retirement.
                State::Pending | State::Saved(_) | State::Skipped => return,
            }
        }
        let nanos = began.elapsed().as_nanos() as u64;
        if pages
            .gpu_wait()
            .thread
            .as_ref()
            .is_some_and(|t| t.id() == std::thread::current().id())
        {
            costs.gpu_waits.record(nanos);
        } else {
            costs.cpu_waits.record(nanos);
        }
    }
}

fn lock_writer<'a>(
    pages: &PageState,
    slot: &'a Slot,
    base: *const u8,
    write: &Range<usize>,
) -> Result<RwLockReadGuard<'a, Option<Arc<Source>>>, Arc<Source>> {
    let guard = slot.read().unwrap();
    // Fastmem traps at page granularity. A write to neighbouring bytes must
    // keep the page lock but need not copy or wait for the GPU input.
    if let Some(source) = guard.as_ref() {
        if write.end <= source.bytes.start || source.bytes.end <= write.start {
            return Ok(guard);
        }
        let Ok(mut state) = source.state.try_lock() else {
            return Err(source.clone());
        };
        match *state {
            State::Pending => {
                // SAFETY: pinning checked the span and protected every alias.
                // All writers to it use this lock before changing the same backing.
                let bytes = unsafe {
                    std::slice::from_raw_parts(base.add(source.bytes.start), source.bytes.len())
                };
                *state = State::Saved(bytes.to_vec());
                source.release_flags(pages);
            }
            State::Direct(_) => return Err(source.clone()),
            State::Saved(_) | State::Done | State::Skipped => {}
        }
    }
    Ok(guard)
}

impl PageState {
    pub(in crate::memory) fn enable_dma_reads(&mut self, id: RamId) {
        self.dma_reads = Some(Reads::new(id));
    }

    /// Best-effort classification of a trapped store. Never wait for a pin or
    /// retirement, which can hold the slot while acquiring the views lock.
    pub(super) fn dma_overlaps(&self, page: usize, write: Range<usize>) -> Option<bool> {
        let slot = self.dma_reads.as_ref()?.pages[page].try_read().ok()?;
        let source = slot.as_ref()?;
        Some(write.start < source.bytes.end && source.bytes.start < write.end)
    }

    /// A pin may have started since the caller checked the page flags.
    /// Exclude new pins until the last atomic access, or use the normal path.
    #[inline]
    pub(in crate::memory) fn with_unpinned_page<T>(
        &self,
        page: usize,
        access: impl FnOnce() -> T,
    ) -> Option<T> {
        let Some(reads) = &self.dma_reads else {
            return Some(access());
        };
        let slot = reads.pages[page].try_read().ok()?;
        slot.is_none().then(access)
    }

    /// Keep a write inside its page locks, never across wakeups or renderer calls.
    #[inline]
    pub(in crate::memory) fn writing<T>(
        &self,
        base: *const u8,
        start: usize,
        len: usize,
        write: impl FnOnce() -> T,
    ) -> T {
        self.dma_writing(base, start, len, || match &self.reservations {
            Some(reservations) => reservations.writing(start, len, write),
            None => write(),
        })
    }

    #[inline]
    pub(in crate::memory) fn dma_writing<T>(
        &self,
        base: *const u8,
        start: usize,
        len: usize,
        write: impl FnOnce() -> T,
    ) -> T {
        let Some(reads) = &self.dma_reads else {
            return write();
        };
        if len == 0 {
            return write();
        }
        let bytes = start..start + len;
        let slots = reads.slots(bytes.clone());
        let lock = |slot| lock_writer(self, slot, base, &bytes);
        loop {
            // Release every page before waiting. A bulk write may span two reads
            // that the renderer will retire in either order.
            let conflict = if let [slot] = slots {
                match lock(slot) {
                    Ok(_page) => return write(),
                    Err(read) => read,
                }
            } else {
                let locks = slots.iter().map(lock).collect::<Result<Vec<_>, _>>();
                match locks {
                    Ok(_pages) => return write(),
                    Err(read) => read,
                }
            };
            conflict.wait(self, &reads.costs);
        }
    }
}

/// Dropping an unsubmitted read cancels it. A direct read stays alive through
/// GPU completion. Its owner must be able to finish independently of guest writers.
struct DmaRead {
    pages: Arc<PageState>,
    source: Arc<Source>,
}

impl GpuView {
    /// Only physical, fully materialized memory can be borrowed. Fall back to an
    /// immediate copy if a writer or another read already owns any of these pages.
    pub(super) fn pin(
        &self,
        ram: &RamId,
        address: u32,
        length: u32,
    ) -> Option<Box<dyn PendingRead>> {
        let reads = self.pages.dma_reads.as_ref()?;
        let costs = &reads.costs;
        let length = length as usize;
        if !Arc::ptr_eq(&reads.id, ram) {
            costs.wrong_ram.record(length);
            return None;
        }
        let start = address as usize;
        let Some(end) = start
            .checked_add(length)
            .filter(|&end| end > start && end <= PHYSICAL_SIZE)
        else {
            costs.invalid.record(length);
            return None;
        };
        let bytes = start..end;
        let Some(mut slots) = reads
            .slots(bytes.clone())
            .iter()
            .map(|slot| slot.try_write().ok())
            .collect::<Option<Vec<_>>>()
        else {
            costs.busy.record(length);
            return None;
        };
        if slots.iter().any(|slot| slot.is_some()) {
            costs.occupied.record(length);
            return None;
        }
        let pages: Vec<_> = (start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT).collect();
        if pages
            .iter()
            .any(|&p| self.pages.flags(p) & PAGE_GPU_READ != 0)
        {
            costs.readback.record(length);
            return None;
        }
        // A paged JIT store might already have passed its private mask.
        // Use the caller's immediate copy instead of waiting with slots held.
        if let Some(reservations) = &self.pages.reservations {
            if pages.iter().any(|&page| {
                self.pages.flags(page) & super::PAGE_STORE_TRAP != 0 && !reservations.can_pin(page)
            }) {
                costs.busy.record(length);
                return None;
            }
        }
        let source = Arc::new(Source {
            bytes,
            state: Mutex::new(State::Pending),
        });
        self.pages.set_flags_pages(&pages, PAGE_DMA);
        for slot in &mut slots {
            **slot = Some(source.clone());
        }
        Some(Box::new(DmaRead {
            pages: self.pages.clone(),
            source,
        }))
    }
}

impl PendingRead for DmaRead {
    fn commit(self: Box<Self>, wait: WaitForRead) -> DmaSource {
        let costs = &self.pages.dma_reads.as_ref().unwrap().costs;
        let snapshot = {
            let mut state = self.source.state.lock().unwrap();
            if let State::Saved(data) = std::mem::replace(&mut *state, State::Skipped) {
                Some(data)
            } else {
                *state = State::Direct(wait);
                None
            }
        };
        if let Some(data) = snapshot {
            costs.snapshots.record(data.len());
            DmaSource::Snapshot(data)
        } else {
            costs.direct.record(self.source.bytes.len());
            DmaSource::Direct(self)
        }
    }
}

impl Drop for DmaRead {
    fn drop(&mut self) {
        let reads = self.pages.dma_reads.as_ref().unwrap();
        // Finish any concurrent fence wait before the owner can reuse the fence.
        {
            let mut state = self.source.state.lock().unwrap();
            match *state {
                State::Pending | State::Saved(_) => {
                    *state = State::Skipped;
                    reads.costs.cancelled.record(self.source.bytes.len());
                }
                State::Direct(_) => *state = State::Done,
                State::Done | State::Skipped => {}
            }
        }
        let first = self.source.bytes.start >> PAGE_SHIFT;
        for (i, slot) in reads.slots(self.source.bytes.clone()).iter().enumerate() {
            let mut slot = slot.write().unwrap();
            self.pages.clear_flags(first + i, PAGE_DMA);
            *slot = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::map::{PAGE_SIZE, PHYSICAL_16M_BASE, PHYSICAL_64K_BASE};
    use crate::memory::GuestMemory;
    use frey_cpu::memory::Memory;
    use frey_gpu::bus::GpuBus;

    fn no_wait() -> WaitForRead {
        Arc::new(|| panic!("unexpected wait"))
    }

    fn memory() -> (GuestMemory, RamId) {
        let id = RamId::default();
        let mut pages = PageState::default();
        pages.enable_dma_reads(id.clone());
        (GuestMemory::with_pages(pages), id)
    }

    #[test]
    fn report_counts_whole_reads_at_commit_and_separates_cancelled_reads() {
        let (mut memory, id) = memory();
        let gpu = memory.gpu_view();
        let start = PAGE_SIZE - 4;
        let read = gpu.try_dma_read(&id, start, 16).unwrap();
        assert_eq!(gpu.pages.dma_overlaps(0, 0..start as usize), Some(false));
        assert_eq!(
            gpu.pages
                .dma_overlaps(1, PAGE_SIZE as usize..PAGE_SIZE as usize + 1),
            Some(true)
        );
        memory.write_u32(PHYSICAL_64K_BASE + PAGE_SIZE, 1).unwrap();
        memory.write_u32(PHYSICAL_64K_BASE + start, 2).unwrap();
        assert!(matches!(read.commit(no_wait()), DmaSource::Snapshot(_)));
        let cancelled = gpu.try_dma_read(&id, start, 8).unwrap();
        memory.write_u32(PHYSICAL_64K_BASE + start, 3).unwrap();
        drop(cancelled);
        assert_eq!(gpu.pages.dma_overlaps(0, 0..1), None);
        let direct = gpu.try_dma_read(&id, start, 12).unwrap().commit(no_wait());
        drop(direct);
        let report = memory.dma_report().unwrap();
        assert!(report.contains("direct 1 / 12, snapshots 1 / 16, cancelled 1 / 8"));
        assert!(report.contains("DMA writer waits after commit: CPU 0"));
    }

    #[test]
    fn report_distinguishes_pin_refusals_and_counts_requested_bytes() {
        let (mut memory, id) = memory();
        let gpu = memory.gpu_view();
        assert!(gpu.try_dma_read(&RamId::default(), 0, 3).is_none());
        assert!(gpu.try_dma_read(&id, PHYSICAL_SIZE as u32 - 1, 5).is_none());
        let held = gpu.try_dma_read(&id, PAGE_SIZE, 4).unwrap();
        assert!(gpu.try_dma_read(&id, PAGE_SIZE - 1, 7).is_none());
        drop(held);
        memory
            .with_direct_ram_words(PHYSICAL_64K_BASE, 1, |_| {
                assert!(gpu.try_dma_read(&id, 0, 9).is_none());
            })
            .unwrap();
        gpu.pages.protect_gpu_read(0, 4);
        assert!(gpu.try_dma_read(&id, 0, 11).is_none());
        gpu.pages.unprotect_gpu_read(0, 4);
        let report = memory.dma_report().unwrap();
        assert!(report.contains("busy lock 1 / 9, page already pinned 1 / 7"));
        assert!(
            report.contains("pending GPU readback 1 / 11, wrong RAM 1 / 3, invalid range 1 / 5")
        );
    }

    #[test]
    fn report_attributes_waits_only_to_writers_of_committed_sources() {
        let (mut memory, id) = memory();
        let mut gpu = memory.gpu_view();
        let _worker = gpu.register_worker();
        let cpu_read = gpu.try_dma_read(&id, 0, 4).unwrap().commit(Arc::new(|| {}));
        let gpu_read = gpu
            .try_dma_read(&id, PAGE_SIZE, 4)
            .unwrap()
            .commit(Arc::new(|| {}));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                memory.write_u32(PHYSICAL_64K_BASE, 1).unwrap();
                memory.write_u32(PHYSICAL_64K_BASE, 2).unwrap();
            });
        });
        gpu.write_physical(PAGE_SIZE, 3);
        drop((cpu_read, gpu_read));
        let costs = &gpu.pages.dma_reads.as_ref().unwrap().costs;
        for waits in [&costs.cpu_waits, &costs.gpu_waits] {
            assert_eq!(waits.count.load(Relaxed), 1);
            assert_eq!(waits.nanos.load(Relaxed), waits.longest.load(Relaxed));
        }
    }

    #[test]
    fn direct_atomics_exclude_pins_only_on_their_page_and_only_until_return() {
        let (mut memory, id) = memory();
        let mut gpu = memory.gpu_view();
        let address = PHYSICAL_64K_BASE;
        let other = gpu.try_dma_read(&id, PAGE_SIZE, 4).unwrap();
        memory
            .with_direct_ram_words(address, 1, |words| {
                assert!(gpu.try_dma_read(&id, 0, 4).is_none());
                words[0].store(7u32.to_be(), std::sync::atomic::Ordering::Release);
            })
            .unwrap();
        assert_eq!(gpu.read_physical(0), 7);
        let read = gpu.try_dma_read(&id, 0, 4).unwrap();
        assert!(memory.with_direct_ram_words(address, 1, |_| ()).is_none());
        memory.write_u32(address, 8).unwrap();
        assert!(
            matches!(read.commit(no_wait()), DmaSource::Snapshot(v) if v == 7u32.to_be_bytes())
        );
        drop(other);
    }

    #[test]
    fn adjacent_writes_share_a_page_without_copying_or_waiting() {
        let (mut memory, id) = memory();
        let mut gpu = memory.gpu_view();
        let start = PAGE_SIZE - 4;
        let end = start + 8;
        let read = gpu.try_dma_read(&id, start, end - start).unwrap();
        memory.write_u32(PHYSICAL_16M_BASE + start - 4, 1).unwrap();
        gpu.write_bytes(end, b"abcd");
        let DmaSource::Direct(_guard) = read.commit(no_wait()) else {
            panic!("adjacent write copied the source");
        };
        gpu.write_bytes(start - 4, b"1234");
        memory.write_u32(PHYSICAL_64K_BASE + end, 2).unwrap();
        assert_eq!(gpu.pages.flags(0) & PAGE_DMA, PAGE_DMA);
        assert_eq!(gpu.pages.flags(1) & PAGE_DMA, PAGE_DMA);
    }

    #[test]
    fn one_overlapping_byte_waits_once_before_writing() {
        let (mut memory, id) = memory();
        let mut gpu = memory.gpu_view();
        let (notify, waits) = std::sync::mpsc::channel();
        let read = gpu.try_dma_read(&id, 4, 8).unwrap();
        let _guard = read.commit(Arc::new(move || notify.send(()).unwrap()));
        gpu.write_bytes(3, &[1, 2]);
        assert_eq!(waits.try_recv(), Ok(()));
        memory.write_u32(PHYSICAL_64K_BASE + 8, 3).unwrap();
        assert!(waits.try_recv().is_err());
    }

    #[test]
    fn first_conflicting_store_preserves_the_original_range() {
        let (mut memory, id) = memory();
        let mut gpu = memory.gpu_view();
        let start = PAGE_SIZE - 4;
        gpu.write_bytes(start, b"abcdefgh");
        let read = gpu.try_dma_read(&id, start, 8).unwrap();
        assert!(gpu.try_dma_read(&id, PAGE_SIZE, 1).is_none());
        memory.write_u32(PHYSICAL_16M_BASE + PAGE_SIZE, 5).unwrap();
        memory.write_u32(PHYSICAL_64K_BASE + start, 6).unwrap();
        let DmaSource::Snapshot(bytes) = read.commit(no_wait()) else {
            panic!()
        };
        assert_eq!(bytes, b"abcdefgh");
        let next = gpu.try_dma_read(&id, start, 8).unwrap();
        assert!(matches!(next.commit(no_wait()), DmaSource::Direct(_)));
    }

    #[test]
    fn cancelled_reads_release_pages_and_keep_other_watches() {
        let (mut memory, id) = memory();
        let mut gpu = memory.gpu_view();
        assert!(gpu.try_dma_read(&RamId::default(), 0, 4).is_none());
        assert!(gpu.try_dma_read(&id, 0, 0).is_none());
        assert!(gpu.try_dma_read(&id, PHYSICAL_SIZE as u32 - 1, 2).is_none());
        gpu.watch(0, 4);
        drop(gpu.try_dma_read(&id, 0, 4).unwrap());
        assert_eq!(gpu.pages.flags(0), super::super::PAGE_GPU);
        let read = gpu.try_dma_read(&id, 0, 4).unwrap();
        assert!(memory.compare_exchange(PHYSICAL_64K_BASE, 4, 0, 1).unwrap());
        assert!(matches!(read.commit(no_wait()), DmaSource::Snapshot(v) if v == [0; 4]));
    }

    #[test]
    fn overlapping_gpu_move_saves_input_before_memmove() {
        let (mut memory, id) = memory();
        let mut gpu = memory.gpu_view();
        gpu.write_bytes(0, b"abcdefgh");
        let read = gpu.try_dma_read(&id, 0, 8).unwrap();
        assert!(gpu.try_copy_bytes(0, 2, 6));
        assert!(matches!(read.commit(no_wait()), DmaSource::Snapshot(v) if v == b"abcdefgh"));
        assert_eq!(gpu.physical_bytes(0, 8).unwrap(), b"ababcdef");
    }

    #[test]
    fn bulk_writer_waits_without_holding_an_earlier_page() {
        let (mut memory, id) = memory();
        let mut gpu = memory.gpu_view();
        let first = gpu.try_dma_read(&id, 0, 4).unwrap();
        let (entered, waiting) = std::sync::mpsc::channel();
        let done = Arc::new(std::sync::Barrier::new(2));
        let fence = done.clone();
        let second = gpu
            .try_dma_read(&id, PAGE_SIZE, 4)
            .unwrap()
            .commit(Arc::new(move || {
                entered.send(()).unwrap();
                fence.wait();
            }));
        let mut writer = memory.gpu_view();
        std::thread::scope(|scope| {
            let task = scope.spawn(move || writer.write_bytes(0, &vec![7; PAGE_SIZE as usize + 4]));
            waiting
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            assert!(matches!(first.commit(no_wait()), DmaSource::Snapshot(v) if v == [0; 4]));
            gpu.write_physical(PAGE_SIZE * 2, 123);
            assert_eq!(gpu.read_physical(PAGE_SIZE), 0);
            done.wait();
            drop(second);
            task.join().unwrap();
        });
        assert_eq!(gpu.read_physical(PAGE_SIZE), 0x07070707);
        assert_eq!(gpu.read_physical(PAGE_SIZE * 2), 123);
    }
}
