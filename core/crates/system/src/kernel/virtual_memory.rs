// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Reservations and commits of the 4 KiB and 64 KiB virtual ranges (NtAllocateVirtualMemory,
//! NtFreeVirtualMemory). Windows NT semantics (public NtAllocateVirtualMemory documentation):
//! a reservation claims an address range without memory; a commit maps memory (zeroed) inside
//! a reservation; release frees the whole reservation.
//!
//! Reservations are aligned to 64 KiB, like NT's allocation granularity. Committed pages are
//! mapped in `GuestMemory`; reserved-only pages stay unmapped so stray accesses fault.
//! Reservations are disjoint, aligned half-open intervals. Fixed reservations can span an
//! automatic-allocation range boundary, so gap searches also inspect the preceding region.
//! Source: https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/nf-ntifs-ntallocatevirtualmemory

use std::collections::BTreeMap;

use frey_cpu::memory::MemoryFault;

use crate::memory::map::{
    HARDWARE_WINDOWS_BASE, PAGE_SIZE, SIZE_64K, VIRTUAL_4K_BASE, VIRTUAL_64K_BASE,
};
use crate::memory::GuestMemory;

/// The lowest 64 KiB stay unmapped so null pointers fault
const LOWEST_ALLOCATION: u32 = 0x0001_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageSize {
    Small,
    Large,
}

impl PageSize {
    pub fn bytes(self) -> u32 {
        match self {
            Self::Small => PAGE_SIZE,
            Self::Large => SIZE_64K,
        }
    }

    fn range(self) -> (u32, u32) {
        match self {
            Self::Small => (VIRTUAL_4K_BASE.max(LOWEST_ALLOCATION), VIRTUAL_64K_BASE),
            Self::Large => (VIRTUAL_64K_BASE, HARDWARE_WINDOWS_BASE),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub size: u32,
    pub page_size: PageSize,
    /// Page protection given at allocation (PAGE_* flags)
    pub protect: u32,
    fiber_top: Option<u32>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum VirtualError {
    NoSpace,
    NotReserved,
    Conflict,
}

#[derive(Default)]
pub struct VirtualMemory {
    /// Reservations by base address
    regions: BTreeMap<u32, Region>,
}

impl VirtualMemory {
    /// Stacks grow down from the top of the virtual range. The system data
    /// window is small and cannot reclaim individual allocations.
    pub fn allocate_stack(
        &mut self,
        memory: &mut GuestMemory,
        size: u32,
    ) -> Result<u32, MemoryFault> {
        const PAGE_READWRITE: u32 = 0x04;
        let base = self
            .reserve(0, size, PageSize::Large, true)
            .map_err(|_| MemoryFault {
                address: 0,
                write: true,
            })?;
        if self.commit(memory, base, size).is_err() {
            self.regions.remove(&base);
            return Err(MemoryFault {
                address: base,
                write: true,
            });
        }
        self.set_protect(base, PAGE_READWRITE);
        Ok(base)
    }

    pub fn create_fiber_stack(&mut self, memory: &mut GuestMemory, size: u32) -> Option<u32> {
        let size = size.checked_next_multiple_of(PAGE_SIZE)?;
        if size == 0 {
            return None;
        }
        let limit = self.allocate_stack(memory, size).ok()?;
        let top = limit + size;
        self.regions.get_mut(&limit)?.fiber_top = Some(top);
        Some(top)
    }

    pub fn delete_fiber_stack(&mut self, memory: &mut GuestMemory, top: u32) {
        let Some((limit, region)) = self.region_of(top.saturating_sub(1)) else {
            return;
        };
        if region.fiber_top == Some(top) {
            let _ = self.release(memory, limit);
        }
    }

    /// Reserves `size` bytes; at `address` when non-zero, else the lowest (or highest) free range.
    pub fn reserve(
        &mut self,
        address: u32,
        size: u32,
        page_size: PageSize,
        top_down: bool,
    ) -> Result<u32, VirtualError> {
        // Checked: a size near 4 GiB rounded up overflowed (a panic in debug builds, a
        // wrapped small size in release)
        let size = size
            .max(1)
            .checked_next_multiple_of(SIZE_64K)
            .ok_or(VirtualError::NoSpace)?;
        if address != 0 {
            let base = address & !(SIZE_64K - 1);
            let end = base.checked_add(size).ok_or(VirtualError::NoSpace)?;
            // Fixed requests stay below the hardware windows, as automatic ones do: a
            // reservation over the GPU registers made JIT stores land in RAM there while the
            // interpreter wrote the registers
            if end > crate::memory::map::HARDWARE_WINDOWS_BASE {
                return Err(VirtualError::NoSpace);
            }
            if self.overlaps(base, end) {
                return Err(VirtualError::Conflict);
            }
            self.regions.insert(
                base,
                Region {
                    size,
                    page_size,
                    protect: 0,
                    fiber_top: None,
                },
            );
            return Ok(base);
        }
        let (low, high) = page_size.range();
        let base = if top_down {
            self.find_from_top(low, high, size)
        } else {
            self.find_from_bottom(low, high, size)
        }
        .ok_or(VirtualError::NoSpace)?;
        self.regions.insert(
            base,
            Region {
                size,
                page_size,
                protect: 0,
                fiber_top: None,
            },
        );
        Ok(base)
    }

    fn overlaps(&self, base: u32, end: u32) -> bool {
        // Regions are disjoint and sorted by start: only the last region starting before `end`
        // can reach past `base`.
        self.regions
            .range(..end)
            .next_back()
            .is_some_and(|(&start, region)| base < start + region.size)
    }

    /// Regions intersecting `[low, high)`, including one that starts below `low`.
    /// Disjoint reservations mean only the immediate predecessor can cross that boundary.
    fn regions_in_range(
        &self,
        low: u32,
        high: u32,
    ) -> impl DoubleEndedIterator<Item = (&u32, &Region)> {
        let preceding = self
            .regions
            .range(..low)
            .next_back()
            .filter(|(&start, region)| start + region.size > low);
        preceding.into_iter().chain(self.regions.range(low..high))
    }

    fn find_from_bottom(&self, low: u32, high: u32, size: u32) -> Option<u32> {
        if size > high.checked_sub(low)? {
            return None;
        }
        let mut candidate = low;
        for (&start, region) in self.regions_in_range(low, high) {
            if candidate.checked_add(size)? <= start {
                return Some(candidate);
            }
            // Bases and sizes are allocation-granularity aligned, including fixed regions.
            candidate = candidate.max(start + region.size);
        }
        (candidate.checked_add(size)? <= high).then_some(candidate)
    }

    fn find_from_top(&self, low: u32, high: u32, size: u32) -> Option<u32> {
        if size > high.checked_sub(low)? {
            return None;
        }
        // Walk the gaps from the top: above each reservation, then below the lowest one.
        let mut gap_end = high;
        for (&start, region) in self.regions_in_range(low, high).rev() {
            let gap_start = start + region.size;
            if let Some(base) = gap_end.checked_sub(size).map(|b| b & !(SIZE_64K - 1)) {
                if base >= gap_start {
                    return Some(base);
                }
            }
            gap_end = gap_end.min(start);
        }
        let base = gap_end.checked_sub(size)? & !(SIZE_64K - 1);
        (base >= low).then_some(base)
    }

    /// Records the protection of the reservation containing `address`.
    pub fn set_protect(&mut self, address: u32, protect: u32) {
        if let Some((start, _)) = self.region_of(address) {
            if let Some(region) = self.regions.get_mut(&start) {
                region.protect = protect;
            }
        }
    }

    /// Bytes reserved by all regions
    pub fn reserved_bytes(&self) -> u64 {
        self.regions.values().map(|region| region.size as u64).sum()
    }

    /// The reservation containing `address`.
    pub fn region_of(&self, address: u32) -> Option<(u32, Region)> {
        self.regions
            .range(..=address)
            .next_back()
            .filter(|(&start, region)| address < start + region.size)
            .map(|(&start, region)| (start, *region))
    }

    /// Commits (maps) `[address, address + size)`, which must lie in a reservation.
    pub fn commit(
        &mut self,
        memory: &mut GuestMemory,
        address: u32,
        size: u32,
    ) -> Result<(u32, u32), VirtualError> {
        let (start, region) = self.region_of(address).ok_or(VirtualError::NotReserved)?;
        let page = region.page_size.bytes();
        let base = address & !(page - 1);
        let end = address
            .checked_add(size.max(1))
            .and_then(|end| end.checked_next_multiple_of(page))
            .ok_or(VirtualError::NotReserved)?;
        if end > start + region.size {
            return Err(VirtualError::NotReserved);
        }
        memory
            .map(base, end - base)
            .map_err(|_: MemoryFault| VirtualError::NoSpace)?;
        Ok((base, end - base))
    }

    /// Releases the reservation at `address` and unmaps it; returns its size.
    pub fn release(&mut self, memory: &mut GuestMemory, address: u32) -> Result<u32, VirtualError> {
        let (start, region) = self.region_of(address).ok_or(VirtualError::NotReserved)?;
        memory.unmap(start, region.size);
        self.regions.remove(&start);
        Ok(region.size)
    }

    /// Decommits `[address, address + size)` (unmaps; the reservation stays).
    pub fn decommit(
        &mut self,
        memory: &mut GuestMemory,
        address: u32,
        size: u32,
    ) -> Result<(u32, u32), VirtualError> {
        let (start, region) = self.region_of(address).ok_or(VirtualError::NotReserved)?;
        let page = region.page_size.bytes();
        let base = address & !(page - 1);
        // Within the reservation: a size past it unmapped what follows
        let end = address
            .checked_add(size.max(1))
            .and_then(|end| end.checked_next_multiple_of(page))
            .ok_or(VirtualError::NotReserved)?
            .min(start + region.size);
        memory.unmap(base, end - base);
        Ok((base, end - base))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fiber_stacks_are_reclaimed_without_releasing_thread_stacks() {
        let mut vm = VirtualMemory::default();
        let mut memory = GuestMemory::new();
        let thread = vm.allocate_stack(&mut memory, SIZE_64K).unwrap();
        vm.delete_fiber_stack(&mut memory, thread + SIZE_64K);
        assert!(memory.is_mapped(thread));
        for size in [0, u32::MAX] {
            assert_eq!(vm.create_fiber_stack(&mut memory, size), None);
        }
        let baseline = vm.reserved_bytes();
        for size in [1, PAGE_SIZE + 1, SIZE_64K, SIZE_64K + 1] {
            let top = vm.create_fiber_stack(&mut memory, size).unwrap();
            let limit = top - size.next_multiple_of(PAGE_SIZE);
            vm.delete_fiber_stack(&mut memory, top - 1);
            assert!(memory.is_mapped(limit));
            assert!(memory.is_mapped(top - 1));
            vm.delete_fiber_stack(&mut memory, top);
            assert!(!memory.is_mapped(limit));
            assert_eq!(vm.reserved_bytes(), baseline);
        }
    }

    #[test]
    fn reservations_do_not_overlap() {
        let mut vm = VirtualMemory::default();
        let a = vm.reserve(0, 0x3_0000, PageSize::Large, false).unwrap();
        let b = vm.reserve(0, 0x1_0000, PageSize::Large, false).unwrap();
        assert_eq!(a, VIRTUAL_64K_BASE);
        assert_eq!(b, a + 0x3_0000);
        assert_eq!(
            vm.reserve(a + 0x1_0000, 0x1_0000, PageSize::Large, false),
            Err(VirtualError::Conflict)
        );
    }

    #[test]
    fn top_down_starts_at_the_end_of_the_range() {
        let mut vm = VirtualMemory::default();
        let a = vm.reserve(0, 0x1_0000, PageSize::Large, true).unwrap();
        let b = vm.reserve(0, 0x1_0000, PageSize::Large, true).unwrap();
        assert_eq!(a, HARDWARE_WINDOWS_BASE - 0x1_0000);
        assert_eq!(b, a - 0x1_0000);
    }

    #[test]
    fn bottom_up_skips_fixed_reservations_crossing_the_range_start() {
        for (low, page_size) in [
            (LOWEST_ALLOCATION, PageSize::Small),
            (VIRTUAL_64K_BASE, PageSize::Large),
        ] {
            let mut vm = VirtualMemory::default();
            // A nonzero request below the boundary rounds down to the preceding granule.
            vm.reserve(low - 1, 2 * SIZE_64K, PageSize::Small, false)
                .unwrap();
            let allocated = vm.reserve(0, SIZE_64K, page_size, false).unwrap();
            assert_eq!(allocated, low + SIZE_64K);
            assert_eq!(vm.reserved_bytes(), 3 * SIZE_64K as u64);
        }
    }

    #[test]
    fn a_fixed_reservation_spanning_the_whole_range_leaves_no_gap() {
        for page_size in [PageSize::Small, PageSize::Large] {
            let (low, high) = page_size.range();
            for top_down in [false, true] {
                let mut vm = VirtualMemory::default();
                let start = low - SIZE_64K;
                let occupied = high - start;
                vm.reserve(start + 1, occupied, PageSize::Small, false)
                    .unwrap();
                assert_eq!(
                    vm.reserve(0, SIZE_64K, page_size, top_down),
                    Err(VirtualError::NoSpace),
                );
                assert_eq!(vm.reserved_bytes(), occupied as u64);
            }
        }
    }

    #[test]
    fn an_adjacent_reservation_does_not_hide_a_gap() {
        let mut vm = VirtualMemory::default();
        vm.reserve(
            VIRTUAL_64K_BASE - SIZE_64K,
            SIZE_64K,
            PageSize::Small,
            false,
        )
        .unwrap();
        assert_eq!(
            vm.reserve(0, SIZE_64K, PageSize::Large, false),
            Ok(VIRTUAL_64K_BASE),
        );
    }

    #[test]
    fn oversized_aligned_requests_fail_without_arithmetic_overflow() {
        for page_size in [PageSize::Small, PageSize::Large] {
            for top_down in [false, true] {
                let mut vm = VirtualMemory::default();
                vm.reserve(LOWEST_ALLOCATION, SIZE_64K, PageSize::Small, false)
                    .unwrap();
                assert_eq!(
                    vm.reserve(0, u32::MAX - (SIZE_64K - 1), page_size, top_down),
                    Err(VirtualError::NoSpace),
                );
                assert_eq!(vm.reserved_bytes(), SIZE_64K as u64);
            }
        }
    }

    #[test]
    fn commit_maps_only_inside_a_reservation() {
        let mut memory = GuestMemory::new();
        let mut vm = VirtualMemory::default();
        let base = vm.reserve(0, 0x2_0000, PageSize::Small, false).unwrap();
        assert!(!memory.is_mapped(base));
        vm.commit(&mut memory, base + 0x10, 0x10).unwrap();
        assert!(memory.is_mapped(base));
        assert!(!memory.is_mapped(base + PAGE_SIZE));
        assert_eq!(
            vm.commit(&mut memory, 0x7000_0000, 1),
            Err(VirtualError::NotReserved)
        );
    }
}

#[cfg(test)]
mod audit_frey_virtual_memory {
    use super::*;
    use crate::memory::map::GPU_REGISTERS_BASE;

    #[test]
    fn audit_frey_fixed_reservation_cannot_cover_gpu_mmio() {
        let mut vm = VirtualMemory::default();
        assert!(
            vm.reserve(GPU_REGISTERS_BASE, SIZE_64K, PageSize::Large, false)
                .is_err(),
            "a fixed allocation must respect the same MMIO exclusion as top-down allocation"
        );
    }

    #[test]
    fn audit_frey_huge_reservation_returns_error_instead_of_overflowing() {
        let result = std::panic::catch_unwind(|| {
            VirtualMemory::default().reserve(0, u32::MAX, PageSize::Small, false)
        });
        assert!(
            matches!(result, Ok(Err(_))),
            "invalid guest size must produce an allocation error"
        );
    }
}
