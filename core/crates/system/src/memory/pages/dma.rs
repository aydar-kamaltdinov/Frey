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
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard};

pub(super) const PAGE_DMA: u8 = 1 << 7;
type Slot = RwLock<Option<Arc<Source>>>;

pub(super) struct Reads {
    id: RamId,
    pages: Box<[Slot]>,
}

impl Reads {
    fn new(id: RamId) -> Self {
        Self {
            id,
            pages: (0..PHYSICAL_PAGE_COUNT).map(|_| Slot::default()).collect(),
        }
    }

    fn slots(&self, bytes: Range<usize>) -> &[Slot] {
        &self.pages[bytes.start >> PAGE_SHIFT..=(bytes.end - 1) >> PAGE_SHIFT]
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
    Done,
}

impl Source {
    // Called with the source locked. The slots remain occupied until retirement,
    // but no later JIT store needs to fault once the source has been consumed.
    fn release_flags(&self, pages: &PageState) {
        for page in self.bytes.start >> PAGE_SHIFT..=(self.bytes.end - 1) >> PAGE_SHIFT {
            pages.clear_flags(page, PAGE_DMA);
        }
    }

    fn wait(&self, pages: &PageState) {
        // The same mutex prevents retirement from recycling the fence during a wait.
        let mut state = self.state.lock().unwrap();
        if let State::Direct(wait) = &*state {
            wait();
            self.release_flags(pages);
            *state = State::Done;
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
            State::Saved(_) | State::Done => {}
        }
    }
    Ok(guard)
}

impl PageState {
    pub(in crate::memory) fn enable_dma_reads(&mut self, id: RamId) {
        self.dma_reads = Some(Reads::new(id));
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
            conflict.wait(self);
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
        if !Arc::ptr_eq(&reads.id, ram) {
            return None;
        }
        let start = address as usize;
        let end = start.checked_add(length as usize)?;
        if end <= start || end > PHYSICAL_SIZE {
            return None;
        }
        let bytes = start..end;
        let mut slots: Vec<_> = reads
            .slots(bytes.clone())
            .iter()
            .map(|slot| slot.try_write().ok())
            .collect::<Option<_>>()?;
        if slots.iter().any(|slot| slot.is_some()) {
            return None;
        }
        let pages: Vec<_> = (start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT).collect();
        if pages
            .iter()
            .any(|&p| self.pages.flags(p) & PAGE_GPU_READ != 0)
        {
            return None;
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
        let mut state = self.source.state.lock().unwrap();
        if let State::Saved(data) = std::mem::replace(&mut *state, State::Done) {
            return DmaSource::Snapshot(data);
        }
        *state = State::Direct(wait);
        drop(state);
        DmaSource::Direct(self)
    }
}

impl Drop for DmaRead {
    fn drop(&mut self) {
        // Finish any concurrent fence wait before the owner can reuse the fence.
        *self.source.state.lock().unwrap() = State::Done;

        let reads = self.pages.dma_reads.as_ref().unwrap();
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
