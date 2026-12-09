// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Physical memory functions of xboxkrnl.exe (MmAllocatePhysicalMemoryEx, MmFreePhysicalMemory,
//! MmGetPhysicalAddress).
//!
//! Signature seen in NFS: `MmAllocatePhysicalMemoryEx(flags, size, protect, min, max,
//! alignment)` → base address, 0 on failure. The page size requested in `protect` picks the
//! physical window the address is returned in (`memory::map`): 64 KiB pages → 0xA0000000,
//! 16 MiB pages → 0xC0000000, else 4 KiB pages → 0xE0000000.

use super::super::{Call, Failure, Outcome};
use crate::memory::map::{
    physical_to_window, window_to_physical, PHYSICAL_16M_BASE, PHYSICAL_4K_BASE,
    PHYSICAL_4K_OFFSET, PHYSICAL_64K_BASE, SIZE_64K,
};

/// Page size flags in the protect argument (winnt.h; 16 MiB is the Xbox 360 addition)
const LARGE_PAGES: u32 = 0x2000_0000;
const PAGES_16M: u32 = 0x8000_0000;
const SIZE_16M: u32 = 0x100_0000;

fn window(protect: u32) -> (u32, u32) {
    if protect & PAGES_16M != 0 {
        (PHYSICAL_16M_BASE, SIZE_16M)
    } else if protect & LARGE_PAGES != 0 {
        (PHYSICAL_64K_BASE, SIZE_64K)
    } else {
        (PHYSICAL_4K_BASE, 0)
    }
}

pub fn mm_allocate_physical_memory_ex(call: &mut Call) -> Result<Outcome, Failure> {
    let size = call.argument_u32(1);
    let protect = call.argument_u32(2);
    let low = call.argument_u32(3);
    let high = call.argument_u32(4);
    let alignment = call.argument_u32(5);
    let (base, page) = window(protect);
    let alignment = alignment.max(page);
    let size = size.next_multiple_of(page.max(1));
    // The 4 KiB window cannot show the first physical page
    let low = if base == PHYSICAL_4K_BASE {
        low.max(PHYSICAL_4K_OFFSET)
    } else {
        low
    };
    // The kernel's highest acceptable address is inclusive, the pool's bound is not: Far Cry 3
    // (8240BA8C) takes a block, frees it and asks for its pieces back at exactly [address,
    // address + size - 1], and repeated that forever while the last page was refused
    let end = high.saturating_add(1);
    let address = call
        .memory
        .allocate_physical_range(size, alignment, low, end)
        .map(|physical| physical_to_window(physical, base))
        .unwrap_or(0);
    if address != 0 {
        call.kernel
            .physical_allocations
            .insert(address, (size, protect));
    } else {
        // A refusal the title may not check: every one is logged
        let held: u64 = call
            .kernel
            .physical_allocations
            .values()
            .map(|&(size, _)| u64::from(size))
            .sum();
        call.kernel.log.push(format!(
            "MmAllocatePhysicalMemoryEx: refused {size:#x} bytes (protect {protect:08X}, range {low:08X}..={high:08X}, alignment {alignment:#x}); the title holds {held:#x} bytes in {} allocations; pool pages in use {:#x} bytes (virtual memory and system data included)",
            call.kernel.physical_allocations.len(),
            call.memory.physical_pages_used() as u64 * 0x1000
        ));
    }
    Ok(Outcome::Return(address as u64))
}

pub fn mm_free_physical_memory(call: &mut Call) -> Result<Outcome, Failure> {
    // MmFreePhysicalMemory(type, address): remove from tracked physical allocations and
    // return the backing frames to PhysicalPool so long sessions do not exhaust 512 MiB RAM.
    let address = call.argument_u32(1);
    if let Some((size, _protect)) = call.kernel.physical_allocations.remove(&address) {
        let physical = window_to_physical(address);
        call.memory.free_physical_range(physical, size);
    }
    Ok(Outcome::Return(0))
}

pub fn mm_get_physical_address(call: &mut Call) -> Result<Outcome, Failure> {
    let address = call.argument_u32(0);
    Ok(Outcome::Return(window_to_physical(address) as u64))
}

/// MmMapIoSpace(?, physical address, size, protection) → a virtual address of that physical
/// memory: the 64 KiB-page window's (Beyond Good & Evil HD maps its XMA contexts with
/// protection 0x404, 827365F4). Approximation: the window maps all of physical memory already
/// and cache attributes are not modelled, so no new mapping is made.
pub fn mm_map_io_space(call: &mut Call) -> Result<Outcome, Failure> {
    let physical = call.argument_u32(1) & frey_gpu::bus::PHYSICAL_MASK;
    call.kernel
        .note_once("MmMapIoSpace: answered the 64 KiB window's address (no cache attributes)");
    Ok(Outcome::Return(
        (crate::memory::map::PHYSICAL_64K_BASE | physical) as u64,
    ))
}

/// MmQueryAllocationSize(address) → the size of the allocation holding `address`: a physical
/// one (MmAllocatePhysicalMemoryEx) or a virtual region; 0 when there is none
pub fn mm_query_allocation_size(call: &mut Call) -> Result<Outcome, Failure> {
    let address = call.argument_u32(0);
    let physical = call
        .kernel
        .physical_allocations
        .range(..=address)
        .next_back()
        .filter(|(&start, &(size, _))| address < start + size)
        .map(|(_, &(size, _))| size);
    let size = physical
        .or_else(|| {
            call.kernel
                .virtual_memory
                .region_of(address)
                .map(|(_, region)| region.size)
        })
        .unwrap_or(0);
    Ok(Outcome::Return(size as u64))
}
