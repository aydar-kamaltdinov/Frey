// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Deferred procedure calls of xboxkrnl.exe. The KDPC layout follows NT's (DDK `KDPC`):
//! type (u16), number, importance, list entry (two words), routine, context, two system
//! arguments. Approximation: the console's layout is taken as NT's, the fields used so far fit.
//! Queued DPCs are not delivered yet: queuing one stops with a reason.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

/// NT's `DpcObject` object type
const DPC_TYPE: u16 = 19;
const ROUTINE: u32 = 0x0C;
const CONTEXT: u32 = 0x10;
const SYSTEM_ARGUMENTS: u32 = 0x14;
const LIST_ENTRY: u32 = 0x04;

/// KeInitializeDpc(KDPC*, routine, context)
pub fn ke_initialize_dpc(call: &mut Call) -> Result<Outcome, Failure> {
    let dpc = call.argument_u32(0);
    call.memory.write_u16(dpc, DPC_TYPE)?;
    call.memory.write_u8(dpc + 2, 0)?;
    call.memory.write_u8(dpc + 3, 0)?;
    call.memory.write_u32(dpc + LIST_ENTRY, 0)?;
    call.memory.write_u32(dpc + LIST_ENTRY + 4, 0)?;
    call.memory.write_u32(dpc + ROUTINE, call.argument_u32(1))?;
    call.memory.write_u32(dpc + CONTEXT, call.argument_u32(2))?;
    call.memory.write_u32(dpc + SYSTEM_ARGUMENTS, 0)?;
    call.memory.write_u32(dpc + SYSTEM_ARGUMENTS + 4, 0)?;
    call.kernel
        .note_once("KeInitializeDpc: NT KDPC layout assumed");
    Ok(Outcome::Return(0))
}
