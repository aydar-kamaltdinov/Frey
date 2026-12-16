// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Deferred procedure calls of xboxkrnl.exe. The KDPC layout follows NT's (DDK `KDPC`):
//! type (u16), number, importance, list entry (two words), routine, context, two system
//! arguments. Approximation: the console's layout is taken as NT's, the fields used so far fit.
//!
//! A DPC queued below DISPATCH_LEVEL runs at once, as NT's DISPATCH software interrupt fires
//! as soon as the IRQL allows; one queued at DISPATCH_LEVEL or above would run when the IRQL
//! drops, which is not done yet (the IRQL is lowered in fast calls without the kernel): that
//! queuing stops with a reason.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use super::sync::guest_stub;
use crate::kernel::layout::pcr;

/// NT's `DpcObject` object type
const DPC_TYPE: u16 = 19;
const ROUTINE: u32 = 0x0C;
const CONTEXT: u32 = 0x10;
const SYSTEM_ARGUMENTS: u32 = 0x14;
const LIST_ENTRY: u32 = 0x04;
/// IRQL a DPC routine runs at (NT)
const DISPATCH_LEVEL: u8 = 2;

/// The DPC trampoline: r3-r6 = routine's arguments (KDPC, context, two system arguments),
/// r7 = routine. Saves LR, allocates a 96-byte (0x60) PowerPC ABI frame (the callee's
/// parameter home area is 0x14..0x54(r1); the previous IRQL is kept at 0x54(r1)), raises
/// KPCR.CurrentIrql (0x18(r13)) to DISPATCH_LEVEL for the routine, restores it, and returns
/// TRUE (queued) to KeInsertQueueDpc's caller.
const DPC_STUB: [u32; 16] = [
    0x7C08_02A6, // mflr r0
    0x9001_FFF8, // stw r0,-8(r1)
    0x9421_FFA0, // stwu r1,-96(r1)
    0x890D_0018, // lbz r8,0x18(r13)
    0x9101_0054, // stw r8,0x54(r1)
    0x3920_0002, // li r9,DISPATCH_LEVEL
    0x992D_0018, // stb r9,0x18(r13)
    0x7CE9_03A6, // mtctr r7
    0x4E80_0421, // bctrl
    0x8101_0054, // lwz r8,0x54(r1)
    0x990D_0018, // stb r8,0x18(r13)
    0x3821_0060, // addi r1,r1,96
    0x8001_FFF8, // lwz r0,-8(r1)
    0x7C08_03A6, // mtlr r0
    0x3860_0001, // li r3,TRUE
    0x4E80_0020, // blr
];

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

/// KeInsertQueueDpc(KDPC*, system argument 1, system argument 2) → TRUE: queued (Windows
/// documentation, KeInsertQueueDpc). The routine runs at once here (see the module notes);
/// it gets (KDPC*, context, system argument 1, system argument 2), as NT's DeferredRoutine
pub fn ke_insert_queue_dpc(call: &mut Call) -> Result<Outcome, Failure> {
    let dpc = call.argument_u32(0);
    let arguments = [call.argument_u32(1), call.argument_u32(2)];
    let irql = call
        .memory
        .read_u8(call.state.gpr[13] as u32 + pcr::CURRENT_IRQL)?;
    if irql >= DISPATCH_LEVEL {
        return Err(Failure::Unsupported(format!(
            "KeInsertQueueDpc at IRQL {irql}: delivery when the IRQL drops is not implemented"
        )));
    }
    for (index, argument) in arguments.iter().enumerate() {
        call.memory
            .write_u32(dpc + SYSTEM_ARGUMENTS + 4 * index as u32, *argument)?;
    }
    let routine = call.memory.read_u32(dpc + ROUTINE)?;
    let context = call.memory.read_u32(dpc + CONTEXT)?;
    if call.kernel.dpc_stub == 0 {
        call.kernel.dpc_stub = guest_stub(call, &DPC_STUB, "DPC")?;
    }
    Ok(Outcome::TailCall {
        target: call.kernel.dpc_stub,
        arguments: [dpc, context, arguments[0], arguments[1], routine]
            .map(u64::from)
            .to_vec(),
    })
}
