// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Borrowed 64 KiB user mappings. A physical allocation remains the only
//! owner. Fastmem supports one virtual view per frame in addition to the
//! physical windows, so a second virtual address cannot borrow the same run.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::Ordering;

use super::{map::*, GuestMemory};

const COUNT: usize = (SIZE_64K / PAGE_SIZE) as usize;

pub(super) struct Aliases {
    /// Virtual page to first physical frame, both in 4 KiB units.
    borrowed: BTreeMap<usize, usize>,
    /// Only frames from physical allocations can be borrowed. Ordinary
    /// virtual allocations already have a virtual view even without fastmem.
    physical: Box<[bool]>,
}

impl Default for Aliases {
    fn default() -> Self {
        Self {
            borrowed: BTreeMap::new(),
            physical: vec![false; PHYSICAL_PAGE_COUNT].into_boxed_slice(),
        }
    }
}

impl Aliases {
    pub(super) fn allocated(&mut self, frames: Range<usize>) {
        self.physical[frames].fill(true);
    }

    pub(super) fn release_physical(&mut self, memory: &GuestMemory, frames: Range<usize>) {
        self.physical[frames.clone()].fill(false);
        self.borrowed.retain(|&page, &mut frame| {
            if frame < frames.end && frames.start < frame + COUNT {
                memory.detach_alias(page, frame);
                return false;
            }
            true
        });
    }

    pub(super) fn release_virtual(&mut self, memory: &GuestMemory, pages: Range<usize>) {
        if pages.is_empty() {
            return;
        }
        self.borrowed.retain(|&page, &mut frame| {
            if page < pages.end && pages.start < page + COUNT {
                memory.detach_alias(page, frame);
                return false;
            }
            true
        });
    }
}

impl GuestMemory {
    /// A concurrent fault for an already installed, identical alias succeeds.
    /// A conflicting view or a partially occupied destination is left intact.
    pub(crate) fn map_user_alias(&mut self, address: u32, physical: u32) -> bool {
        if (address | physical) & (SIZE_64K - 1) != 0
            || !(SIZE_64K..HARDWARE_WINDOWS_BASE).contains(&address)
            || physical as usize >= PHYSICAL_SIZE
        {
            return false;
        }
        let page = (address >> PAGE_SHIFT) as usize;
        let frame = (physical >> PAGE_SHIFT) as usize;
        let registry = self.aliases.clone();
        let mut aliases = registry.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(&mapped) = aliases.borrowed.get(&page) {
            return mapped == frame;
        }
        if !aliases.physical[frame..frame + COUNT].iter().all(|&p| p)
            || aliases.borrowed.values().any(|&p| p == frame)
            || (page..page + COUNT).any(|p| self.page_entry(p) != 0)
        {
            return false;
        }
        let state = self.pages_state.clone();
        let _change = state.change_ram_view();
        aliases.borrowed.insert(page, frame);
        state.map_virtual(page, frame, COUNT);
        for i in 0..COUNT {
            self.pages[page + i].store((frame + i + 1) as u32, Ordering::Release);
        }
        self.mark_watched_range();
        true
    }

    /// Drop only a borrowed mapping. It may have already been revoked by
    /// freeing the physical allocation and replaced by an ordinary mapping.
    pub(crate) fn unmap_user_alias(&mut self, address: u32) {
        if address & (SIZE_64K - 1) != 0 {
            return;
        }
        let page = (address >> PAGE_SHIFT) as usize;
        let mut aliases = self.aliases.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(frame) = aliases.borrowed.remove(&page) {
            let _change = self.pages_state.change_ram_view();
            self.detach_alias(page, frame);
        }
    }

    /// Called inside both the registry lock and the RAM view change.
    fn detach_alias(&self, page: usize, frame: usize) {
        for p in &self.pages[page..page + COUNT] {
            p.store(0, Ordering::Release);
        }
        let frames: [usize; COUNT] = std::array::from_fn(|i| frame + i);
        self.pages_state.unmap_virtual_run(page, COUNT, &frames);
        // A decoded block using this VA cannot survive a change of mapping.
        self.pages_state.invalidate_code(frame..frame + COUNT);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_cpu::memory::Memory;

    const VA: u32 = 0x4200_0000;

    fn allocate(memory: &mut GuestMemory, size: u32) -> u32 {
        memory
            .allocate_physical_range(size, SIZE_64K, 0, PHYSICAL_SIZE as u32)
            .unwrap()
    }

    #[test]
    fn writes_invalidate_only_consumers_and_remaps_revoke_both() {
        let mut memory = GuestMemory::new();
        let frame = allocate(&mut memory, SIZE_64K * 2);
        assert!(memory.map_user_alias(VA, frame));
        let mut writer = memory.view();
        let window = PHYSICAL_64K_BASE + frame;
        let epochs = |mem: &GuestMemory| (mem.code_epoch(), mem.decode_epoch());
        memory.fetch_instruction(VA).unwrap();
        memory.fetch_for_decode(VA + 4).unwrap();
        let (compiled, decoded) = epochs(&memory);
        writer.write_u8(window + 5, 1).unwrap();
        assert_eq!(epochs(&memory), (compiled, decoded + 1));
        memory.fetch_for_decode(VA + 4).unwrap();
        writer.write_u32(window, 2).unwrap();
        assert_eq!(epochs(&memory), (compiled + 1, decoded + 1));
        memory.fetch_instruction(VA + 4).unwrap();
        writer.write_u8(window + 7, 3).unwrap();
        assert_eq!(epochs(&memory), (compiled + 2, decoded + 2));
        memory.fetch_instruction(VA).unwrap();
        memory.fetch_for_decode(VA + 8).unwrap();
        assert_eq!(memory.code_physical_address(VA + 4), Some(frame + 4));
        writer.unmap_user_alias(VA);
        assert_eq!(epochs(&memory), (compiled + 3, decoded + 3));
        assert_eq!(memory.code_physical_address(VA), None);
        let (epoch, ranges) = memory.code_changes_since(compiled + 2).unwrap();
        assert_eq!(epoch, compiled + 3);
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0], frame..frame + SIZE_64K);
        assert!(writer.map_user_alias(VA, frame + SIZE_64K));
        assert_eq!(memory.code_physical_address(VA), Some(frame + SIZE_64K));
        assert_eq!(memory.fetch_instruction(VA), Ok(0));
        writer.write_u32(window, 3).unwrap();
        assert_eq!(epochs(&memory), (compiled + 3, decoded + 3));
        writer.write_u32(window + SIZE_64K, 4).unwrap();
        assert_eq!(memory.code_epoch(), compiled + 4);
    }

    #[test]
    fn simultaneous_faults_share_one_borrowed_view() {
        let mut memory = GuestMemory::new();
        let mut other = memory.view();
        let frame = allocate(&mut memory, SIZE_64K);
        let window = PHYSICAL_64K_BASE + frame;
        memory.write_u32(window, 123).unwrap();
        let before = memory.direct_ram_epoch().unwrap();
        std::thread::scope(|scope| {
            let fault = scope.spawn(|| other.map_user_alias(VA, frame));
            assert!(memory.map_user_alias(VA, frame));
            assert!(fault.join().unwrap());
        });
        let mapped = other.direct_ram_epoch().unwrap();
        assert_ne!(before, mapped);
        assert_eq!(other.read_u32(VA), Ok(123));
        other.write_u32(VA + SIZE_64K - 4, 456).unwrap();
        assert_eq!(memory.read_u32(window + SIZE_64K - 4), Ok(456));
        assert_eq!(memory.physical_pages_used(), COUNT);

        other.unmap_user_alias(VA);
        assert_ne!(memory.direct_ram_epoch().unwrap(), mapped);
        assert!(!memory.is_mapped(VA));
        assert!(!memory.is_mapped(VA + SIZE_64K - 4));
        assert_eq!(memory.read_u32(window), Ok(123));
        assert_eq!(memory.physical_pages_used(), COUNT);
        assert!(memory.map_user_alias(VA + SIZE_64K, frame));
    }

    #[test]
    fn conflicting_or_invalid_aliases_leave_the_original_mapping_untouched() {
        let mut memory = GuestMemory::new();
        let frame = allocate(&mut memory, SIZE_64K * 2);
        memory.map(VA + PAGE_SIZE, PAGE_SIZE).unwrap();
        memory.write_u32(VA + PAGE_SIZE, 777).unwrap();
        assert!(!memory.map_user_alias(VA, frame));
        memory.unmap_user_alias(VA);
        assert!(!memory.is_mapped(VA));
        assert_eq!(memory.read_u32(VA + PAGE_SIZE), Ok(777));
        memory.unmap(VA + PAGE_SIZE, PAGE_SIZE);

        assert!(!memory.map_user_alias(VA + PAGE_SIZE, frame));
        assert!(!memory.map_user_alias(VA, frame + PAGE_SIZE));
        assert!(!memory.map_user_alias(VA, PHYSICAL_SIZE as u32));
        assert!(!memory.map_user_alias(0, frame));
        assert!(!memory.map_user_alias(HARDWARE_WINDOWS_BASE, frame));
        assert!(!memory.map_user_alias(GPU_REGISTERS_BASE, frame));
        assert!(!memory.map_user_alias(XMA_REGISTERS_BASE, frame));
        assert!(!memory.map_user_alias(PHYSICAL_64K_BASE, frame));
        assert!(memory.map_user_alias(VA, frame));
        assert!(!memory.map_user_alias(VA + SIZE_64K, frame));
        assert!(!memory.map_user_alias(VA, frame + SIZE_64K));
        memory.unmap_user_alias(VA + PAGE_SIZE);
        assert_eq!(memory.physical_frame(VA), Some(frame));
        assert!(!memory.is_mapped(VA + SIZE_64K));
    }

    #[test]
    fn ordinary_unmap_releases_only_owned_pages() {
        let mut memory = GuestMemory::new();
        memory.map(VA - SIZE_64K, SIZE_64K).unwrap();
        let owned = memory.physical_frame(VA - SIZE_64K).unwrap();
        assert!(!memory.map_user_alias(VA, owned));
        let frame = allocate(&mut memory, SIZE_64K);
        assert!(memory.map_user_alias(VA, frame));
        memory.write_u32(VA, 42).unwrap();
        memory.view().unmap(VA - SIZE_64K, SIZE_64K + PAGE_SIZE);
        assert_eq!(memory.physical_pages_used(), COUNT);
        assert!(!memory.is_mapped(VA - PAGE_SIZE));
        assert!(!memory.is_mapped(VA));
        assert!(!memory.is_mapped(VA + SIZE_64K - 4));
        assert!(memory.map_user_alias(VA, frame));
        assert_eq!(memory.read_u32(VA), Ok(42));
    }

    #[test]
    fn freeing_part_of_a_physical_run_revokes_only_overlapping_aliases() {
        let mut memory = GuestMemory::new();
        let frame = allocate(&mut memory, 2 * SIZE_64K);
        assert!(memory.map_user_alias(VA, frame));
        assert!(memory.map_user_alias(VA + SIZE_64K, frame + SIZE_64K));
        memory.fetch_instruction(VA).unwrap();
        memory.fetch_instruction(VA + PAGE_SIZE).unwrap();
        memory.fetch_instruction(VA + SIZE_64K).unwrap();
        let start = memory.code_epoch();
        memory
            .view()
            .free_physical_range(frame + PAGE_SIZE, PAGE_SIZE);
        memory.write_u32(VA + SIZE_64K, 1).unwrap();
        let next = frame + SIZE_64K;
        assert_eq!(
            memory.code_changes_since(start),
            Some((start + 2, vec![frame..next, next..next + 4]))
        );
        assert!(!memory.is_mapped(VA));
        assert!(!memory.is_mapped(VA + SIZE_64K - 4));
        assert!(!memory.map_user_alias(VA, frame));
        assert_eq!(memory.physical_frame(VA + SIZE_64K), Some(frame + SIZE_64K));
        assert_eq!(memory.physical_pages_used(), 2 * COUNT - 1);
        memory.map(VA, PAGE_SIZE).unwrap();
        memory.view().unmap_user_alias(VA);
        assert!(memory.is_mapped(VA));
    }
}
