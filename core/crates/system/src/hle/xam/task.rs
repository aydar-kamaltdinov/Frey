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

/// XamTaskCancel(HXAMTASK) (xkelib xam/_xamext.h): asks the task to stop; the task itself
/// learns it from XamTaskShouldExit and returns
pub fn xam_task_cancel(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let Some(thread) = call.kernel.handles.object(handle) else {
        return Err(Failure::Unsupported(format!(
            "XamTaskCancel of handle {handle:08X}, not a task"
        )));
    };
    call.kernel.cancelled_tasks.insert(thread);
    Ok(Outcome::Return(0))
}

/// XamTaskShouldExit() → BOOL (xkelib xam/_xamext.h): whether the calling task was cancelled
pub fn xam_task_should_exit(call: &mut Call) -> Result<Outcome, Failure> {
    let thread = call.current_thread();
    Ok(Outcome::Return(
        call.kernel.cancelled_tasks.contains(&thread) as u64,
    ))
}

/// XamTaskCloseHandle(HXAMTASKOBJ) (xkelib xam/_xamext.h): closes a task's handle (the
/// thread handle XamTaskSchedule gave)
pub fn xam_task_close_handle(call: &mut Call) -> Result<Outcome, Failure> {
    super::super::xboxkrnl::sync::nt_close(call)?;
    Ok(Outcome::Return(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::layout::pcr;
    use crate::kernel::Kernel;
    use crate::memory::GuestMemory;
    use frey_cpu::state::ThreadState;

    const PCR: u32 = 0x4000_0000;
    const TASK_THREAD: u32 = 0x4000_1000;

    fn call(
        kernel: &mut Kernel,
        memory: &mut GuestMemory,
        function: fn(&mut Call) -> Result<Outcome, Failure>,
        argument: u32,
    ) -> u64 {
        let mut state = ThreadState::default();
        state.gpr[13] = PCR.into();
        state.gpr[3] = argument.into();
        let (mut data, image) = (Default::default(), Default::default());
        let outcome = function(&mut Call {
            state: &mut state,
            memory,
            data: &mut data,
            kernel,
            image: &image,
        });
        match outcome {
            Ok(Outcome::Return(value)) => value,
            other => panic!("not a return: {:?}", other.err()),
        }
    }

    #[test]
    fn a_cancelled_task_is_told_to_exit() {
        let mut memory = GuestMemory::new();
        memory.map(PCR, 0x10000).unwrap();
        memory
            .write_u32(PCR + pcr::CURRENT_THREAD, TASK_THREAD)
            .unwrap();
        let mut kernel = Kernel::default();
        let handle = kernel.handles.insert(TASK_THREAD);
        assert_eq!(call(&mut kernel, &mut memory, xam_task_should_exit, 0), 0);
        call(&mut kernel, &mut memory, xam_task_cancel, handle);
        assert_eq!(call(&mut kernel, &mut memory, xam_task_should_exit, 0), 1);
        call(&mut kernel, &mut memory, xam_task_close_handle, handle);
        assert_eq!(kernel.handles.object(handle), None);
    }
}
