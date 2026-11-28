// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! MmQueryStatistics: memory usage as the title sees it.
//!
//! MM_STATISTICS from xkelib `kernel/kePrivateStructs.h`: 26 DWORDs (0x68 bytes), the caller
//! sets `Length`. We report the console's 512 MiB and what the title has taken so far; the
//! system's own usage is reported as zero.

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};
use crate::memory::map::{PAGE_SIZE, PHYSICAL_PAGE_COUNT};

const SIZE: u32 = 0x68;
const LENGTH: u32 = 0x00;
const TOTAL_PHYSICAL_PAGES: u32 = 0x04;
const KERNEL_PAGES: u32 = 0x08;
const TITLE_AVAILABLE_PAGES: u32 = 0x0C;
const TITLE_TOTAL_VIRTUAL_BYTES: u32 = 0x10;
const TITLE_RESERVED_VIRTUAL_BYTES: u32 = 0x14;
const TITLE_PHYSICAL_PAGES: u32 = 0x18;

/// Pages the console keeps for the system (assumption: 32 MiB; titles see ~480 MiB free)
const SYSTEM_RESERVED_PAGES: u32 = (32 * 1024 * 1024) / PAGE_SIZE;

pub fn mm_query_statistics(call: &mut Call) -> Result<Outcome, Failure> {
    let statistics = call.argument_u32(0);
    if call.memory.read_u32(statistics + LENGTH)? != SIZE {
        return Ok(Outcome::Return(status::INVALID_PARAMETER as u64));
    }
    let total = PHYSICAL_PAGE_COUNT as u32;
    let used = call.memory.physical_pages_used() as u32;
    let reserved = call
        .kernel
        .virtual_memory
        .reserved_bytes()
        .min(u32::MAX as u64) as u32;
    call.memory
        .write_bytes(statistics + 4, &[0; (SIZE - 4) as usize])?;
    call.memory
        .write_u32(statistics + TOTAL_PHYSICAL_PAGES, total)?;
    call.memory
        .write_u32(statistics + KERNEL_PAGES, SYSTEM_RESERVED_PAGES)?;
    call.memory.write_u32(
        statistics + TITLE_AVAILABLE_PAGES,
        total - SYSTEM_RESERVED_PAGES - used,
    )?;
    call.memory.write_u32(
        statistics + TITLE_TOTAL_VIRTUAL_BYTES,
        (total - SYSTEM_RESERVED_PAGES) * PAGE_SIZE,
    )?;
    call.memory
        .write_u32(statistics + TITLE_RESERVED_VIRTUAL_BYTES, reserved)?;
    call.memory
        .write_u32(statistics + TITLE_PHYSICAL_PAGES, used)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}
