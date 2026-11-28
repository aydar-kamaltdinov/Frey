// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The Xbox 360 address space as games see it (Free60 "Memory map"; 32-bit effective addresses).
//!
//! | Range | Kind |
//! |---|---|
//! | 0x00000000-0x3FFFFFFF | virtual, 4 KiB pages (NtAllocateVirtualMemory) |
//! | 0x40000000-0x7FFFFFFF | virtual, 64 KiB pages |
//! | 0x80000000-0x8FFFFFFF | executable images, 64 KiB pages (XEX at 0x82000000) |
//! | 0x90000000-0x9FFFFFFF | executable images, 4 KiB pages |
//! | 0xA0000000-0xBFFFFFFF | physical memory, 64 KiB pages |
//! | 0xC0000000-0xDFFFFFFF | physical memory, 16 MiB pages |
//! | 0xE0000000-0xFFFFFFFF | physical memory, 4 KiB pages |
//!
//! The three physical windows show the same 512 MiB of RAM (address & 0x1FFFFFFF), except that
//! the 4 KiB window is shifted by one page: physical = (address & 0x1FFFFFFF) + 0x1000. NFS
//! computes exactly that before VdEnableRingBufferRPtrWriteBack (82598450-82598464).

/// Console RAM shared by CPU and GPU
pub const PHYSICAL_SIZE: usize = 512 * 1024 * 1024;
pub const PHYSICAL_MASK: u32 = 0x1FFF_FFFF;

/// Translation granule of our page table
pub const PAGE_SHIFT: u32 = 12;
pub const PAGE_SIZE: u32 = 1 << PAGE_SHIFT;
pub const PAGE_COUNT: usize = 1 << (32 - PAGE_SHIFT);
pub const PHYSICAL_PAGE_COUNT: usize = PHYSICAL_SIZE >> PAGE_SHIFT;

pub const VIRTUAL_4K_BASE: u32 = 0x0000_0000;
pub const VIRTUAL_64K_BASE: u32 = 0x4000_0000;
pub const IMAGE_64K_BASE: u32 = 0x8000_0000;
pub const IMAGE_4K_BASE: u32 = 0x9000_0000;
pub const PHYSICAL_64K_BASE: u32 = 0xA000_0000;
pub const PHYSICAL_16M_BASE: u32 = 0xC000_0000;
pub const PHYSICAL_4K_BASE: u32 = 0xE000_0000;

pub const SIZE_64K: u32 = 0x1_0000;

/// Where the system places its own guest data (kernel variables, thread blocks, stacks):
/// the top of the 4 KiB image range, away from title images at 0x82000000.
pub const SYSTEM_DATA_BASE: u32 = 0x9F00_0000;
pub const SYSTEM_DATA_END: u32 = 0xA000_0000;

/// The top of the 64 KiB virtual range holds hardware windows (GPU and XMA registers below):
/// allocations end here. A page mapped over a window turns its stores into RAM writes in
/// generated code, which takes only the page table (Fable II's top-down allocations reached
/// 0x7FC80000 and its ring pointer writes stopped reaching the GPU). The 16 MiB extent is an
/// assumption: the windows known so far lie in it.
pub const HARDWARE_WINDOWS_BASE: u32 = 0x7F00_0000;

/// GPU registers as titles see them (byte offset = register number x 4); MMIO, not RAM
pub const GPU_REGISTERS_BASE: u32 = 0x7FC8_0000;
pub const GPU_REGISTERS_SIZE: u32 = 0x2_0000;

/// The audio decoder's (XMA) registers, which titles with their own XMA code write directly
/// (Beyond Good & Evil HD, 82736DAC: a word at +0x1804). Kept as plain storage for now, every
/// register logged once (an approximation: nothing decodes). The size is assumed.
pub const XMA_REGISTERS_BASE: u32 = 0x7FEA_0000;
pub const XMA_REGISTERS_SIZE: u32 = 0x2_0000;

/// The 4 KiB physical window sees physical memory one page higher
pub const PHYSICAL_4K_OFFSET: u32 = 0x1000;

/// Physical address of an address in one of the physical windows.
pub const fn window_to_physical(address: u32) -> u32 {
    let physical = address & PHYSICAL_MASK;
    if address >= PHYSICAL_4K_BASE {
        (physical + PHYSICAL_4K_OFFSET) & PHYSICAL_MASK
    } else {
        physical
    }
}

/// Address in the window `window_base` that shows `physical`.
pub const fn physical_to_window(physical: u32, window_base: u32) -> u32 {
    if window_base == PHYSICAL_4K_BASE {
        window_base | ((physical.wrapping_sub(PHYSICAL_4K_OFFSET)) & PHYSICAL_MASK)
    } else {
        window_base | (physical & PHYSICAL_MASK)
    }
}
