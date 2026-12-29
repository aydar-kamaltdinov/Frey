// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Timer functions of xboxkrnl.exe (see `kernel::timers`). NT signatures (DDK; NtSetTimerEx with
//! the APC mode argument as in the Xbox kernels), confirmed by the title's arguments.
//! Timer APC routines are not delivered yet: arming one with a routine stops with a reason.

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};
use crate::kernel::objects::{self, ObjectType, TIMER_SIZE};
use crate::kernel::scheduler;

/// NtCreateTimer(PHANDLE, attributes, TIMER_TYPE: 0 notification, 1 synchronization)
pub fn nt_create_timer(call: &mut Call) -> Result<Outcome, Failure> {
    let handle_out = call.argument_u32(0);
    let kind = if call.argument_u32(2) == 0 {
        ObjectType::NotificationTimer
    } else {
        ObjectType::SynchronizationTimer
    };
    let timer = call.data.allocate(call.memory, TIMER_SIZE)?;
    objects::initialize(call.memory, timer, kind, 0)?;
    let handle = call.kernel.handles.insert(timer);
    call.memory.write_u32(handle_out, handle)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// NtSetTimerEx(handle, PLARGE_INTEGER due, APC routine, APC mode, context, resume, period ms,
/// PBOOLEAN previous state)
pub fn nt_set_timer_ex(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let due_pointer = call.argument_u32(1);
    let routine = call.argument_u32(2);
    let period = call.argument_u32(6);
    let previous_out = call.argument_u32(7);
    if routine != 0 {
        return Err(Failure::Unsupported(format!(
            "timer APC routine {routine:08X}"
        )));
    }
    let Some(timer) = call.kernel.handles.object(handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    let now = call.kernel.clock.deadline_time();
    let due = scheduler::deadline(call.memory, due_pointer, now)?.unwrap_or(now);
    let previous = objects::signal_state(call.memory, timer)?;
    objects::set_signal_state(call.memory, timer, 0)?;
    call.kernel.timers.arm(timer, due, period);
    if previous_out != 0 {
        call.memory.write_u8(previous_out, (previous != 0) as u8)?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// NtCancelTimer(handle, PBOOLEAN current state)
pub fn nt_cancel_timer(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let state_out = call.argument_u32(1);
    let Some(timer) = call.kernel.handles.object(handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    call.kernel.timers.cancel(timer);
    if state_out != 0 {
        let state = objects::signal_state(call.memory, timer)?;
        call.memory.write_u8(state_out, (state != 0) as u8)?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}
