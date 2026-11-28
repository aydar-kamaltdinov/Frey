// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Kernel pool (ExAllocatePool*, ExFreePool, ExQueryPoolBlockSize), from system data. Blocks
//! are rounded to 16 bytes; freed blocks are reused for later requests of the same rounded
//! size. Signatures: ExAllocatePool(size), ExAllocatePoolWithTag(size, tag),
//! ExAllocatePoolTypeWithTag(size, tag, pool type) — Fable II asks 4 bytes with tag "NWl "
//! and type 0 (82FF6F1C); the type is not modelled. Blocks come zeroed (NT does not promise
//! it).

use super::super::{Call, Failure, Outcome};

/// Pool block granularity
const BLOCK_ALIGN: u32 = 16;

fn allocate(call: &mut Call, size: u32) -> Result<Outcome, Failure> {
    let rounded = size.max(1).next_multiple_of(BLOCK_ALIGN);
    let reused = call.kernel.pool.free.get_mut(&rounded).and_then(Vec::pop);
    let block = match reused {
        Some(block) => block,
        None => match call.data.allocate(call.memory, rounded) {
            Ok(block) => block,
            // Out of system data: NULL, as a failed pool allocation returns
            Err(_) => return Ok(Outcome::Return(0)),
        },
    };
    call.memory.write_bytes(block, &vec![0; rounded as usize])?;
    call.kernel.pool.live.insert(block, rounded);
    Ok(Outcome::Return(block as u64))
}

pub fn ex_allocate_pool(call: &mut Call) -> Result<Outcome, Failure> {
    let size = call.argument_u32(0);
    allocate(call, size)
}

pub fn ex_allocate_pool_with_tag(call: &mut Call) -> Result<Outcome, Failure> {
    let size = call.argument_u32(0);
    allocate(call, size)
}

pub fn ex_allocate_pool_type_with_tag(call: &mut Call) -> Result<Outcome, Failure> {
    let size = call.argument_u32(0);
    allocate(call, size)
}

pub fn ex_free_pool(call: &mut Call) -> Result<Outcome, Failure> {
    let block = call.argument_u32(0);
    match call.kernel.pool.live.remove(&block) {
        Some(rounded) => call
            .kernel
            .pool
            .free
            .entry(rounded)
            .or_default()
            .push(block),
        None => call
            .kernel
            .note_once("ExFreePool: a block the pool did not hand out, ignored"),
    }
    Ok(Outcome::Return(0))
}

/// ExQueryPoolBlockSize(block) → its size (the rounded one)
pub fn ex_query_pool_block_size(call: &mut Call) -> Result<Outcome, Failure> {
    let block = call.argument_u32(0);
    let size = call.kernel.pool.live.get(&block).copied().unwrap_or(0);
    Ok(Outcome::Return(size as u64))
}
