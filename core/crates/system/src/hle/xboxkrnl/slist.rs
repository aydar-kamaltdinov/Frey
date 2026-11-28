// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Interlocked singly linked lists (SLIST): a header {next entry, depth (16 bits), sequence
//! (16 bits)} and entries whose first word links to the next. Kernel calls run one at a time,
//! so each operation is atomic for the guest.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

/// Header layout: next entry, then depth and sequence halfwords
const DEPTH: u32 = 4;
const SEQUENCE: u32 = 6;

/// InterlockedPushEntrySList(header*, entry*) -> the previous first entry
pub fn interlocked_push_entry_s_list(call: &mut Call) -> Result<Outcome, Failure> {
    let (header, entry) = (call.argument_u32(0), call.argument_u32(1));
    let first = call.memory.read_u32(header)?;
    call.memory.write_u32(entry, first)?;
    call.memory.write_u32(header, entry)?;
    adjust(call, header, 1)?;
    Ok(Outcome::Return(first as u64))
}

/// InterlockedPopEntrySList(header*) -> the first entry, taken off (0 when empty)
pub fn interlocked_pop_entry_s_list(call: &mut Call) -> Result<Outcome, Failure> {
    let header = call.argument_u32(0);
    let first = call.memory.read_u32(header)?;
    if first != 0 {
        let next = call.memory.read_u32(first)?;
        call.memory.write_u32(header, next)?;
        adjust(call, header, -1)?;
    }
    Ok(Outcome::Return(first as u64))
}

/// InterlockedFlushSList(header*) -> the whole list, the header left empty
pub fn interlocked_flush_s_list(call: &mut Call) -> Result<Outcome, Failure> {
    let header = call.argument_u32(0);
    let first = call.memory.read_u32(header)?;
    call.memory.write_u32(header, 0)?;
    call.memory.write_u16(header + DEPTH, 0)?;
    Ok(Outcome::Return(first as u64))
}

/// Depth by `change`, sequence by one
fn adjust(call: &mut Call, header: u32, change: i32) -> Result<(), Failure> {
    let depth = call.memory.read_u16(header + DEPTH)?;
    call.memory
        .write_u16(header + DEPTH, (depth as i32 + change) as u16)?;
    let sequence = call.memory.read_u16(header + SEQUENCE)?;
    call.memory
        .write_u16(header + SEQUENCE, sequence.wrapping_add(1))?;
    Ok(())
}
