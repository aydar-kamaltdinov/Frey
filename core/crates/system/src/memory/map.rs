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
//! The three physical windows show the same 512 MiB of RAM (address & 0x1FFFFFFF).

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
