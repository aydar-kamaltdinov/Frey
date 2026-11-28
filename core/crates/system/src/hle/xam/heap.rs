// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XAM's heap (XamAlloc/XamFree), on whole pages of virtual memory: each block is its own
//! reservation, released by XamFree. Wasteful for small blocks; no title has needed better.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use crate::kernel::virtual_memory::PageSize;

/// E_OUTOFMEMORY
const OUT_OF_MEMORY: u64 = 0x8007_000E;

/// XamAlloc(flags, size, PVOID*) → S_OK
pub fn xam_alloc(call: &mut Call) -> Result<Outcome, Failure> {
    let size = call.argument_u32(1).max(1);
    let out = call.argument_u32(2);
    let vm = &mut call.kernel.virtual_memory;
    let Ok(base) = vm.reserve(0, size, PageSize::Small, false) else {
        return Ok(Outcome::Return(OUT_OF_MEMORY));
    };
    if vm.commit(call.memory, base, size).is_err() {
        return Ok(Outcome::Return(OUT_OF_MEMORY));
    }
    call.memory.write_u32(out, base)?;
    Ok(Outcome::Return(0))
}

/// XamFree(PVOID) → S_OK
pub fn xam_free(call: &mut Call) -> Result<Outcome, Failure> {
    let address = call.argument_u32(0);
    if address != 0 {
        let _ = call.kernel.virtual_memory.release(call.memory, address);
    }
    Ok(Outcome::Return(0))
}
