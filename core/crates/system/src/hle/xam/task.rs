// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XAM tasks (XamTaskSchedule): work the title hands to the system to run on its own thread.

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};
use crate::system::create_thread;

/// XAMTASKATTRIBUTES.dwProperties type bits (xkelib xam/xamTask.h): run when a waitable
/// signals, or every period
const TASK_WAIT: u32 = 1;
const TASK_PERIODIC: u32 = 8;

/// XamTaskSchedule(PXAMTASKPROC procedure, parameter, PXAMTASKATTRIBUTES, PHXAMTASK)
/// (xkelib xam/xamTask.h): the procedure runs once, now, on a thread of its own (dedicated
/// and pooled tasks alike); its handle goes to the HXAMTASK. Waitable and periodic tasks run
/// once at once too (an approximation, noted)
pub fn xam_task_schedule(call: &mut Call) -> Result<Outcome, Failure> {
    let (procedure, parameter, attributes, handle_out) = (
        call.argument_u32(0),
        call.argument(1),
        call.argument_u32(2),
        call.argument_u32(3),
    );
    let properties = if attributes != 0 {
        call.memory.read_u32(attributes)?
    } else {
        0
    };
    if properties & (TASK_WAIT | TASK_PERIODIC) != 0 {
        call.kernel.note_once(&format!(
            "XamTaskSchedule: a waitable or periodic task (properties {properties:08X}) ran once at once"
        ));
    }
    let index = create_thread(
        call.memory,
        call.data,
        call.kernel,
        0,
        procedure,
        &[parameter],
        false,
    )?;
    let thread = &call.kernel.scheduler.threads[index];
    let (handle, id) = (thread.handle, thread.block.id);
    call.kernel.log.push(format!(
        "XamTaskSchedule: procedure {procedure:08X} on thread {id}, properties {properties:08X}"
    ));
    if handle_out != 0 {
        call.memory.write_u32(handle_out, handle)?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}
