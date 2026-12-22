// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Thread functions of xboxkrnl.exe. Signatures: ExCreateThread, KeResumeThread, KeSuspendThread,
//! ExTerminateThread from xkelib `kernel/_kernelext.h`; the rest are the NT ones (DDK),
//! confirmed by arguments at the title's call sites.

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};
use crate::kernel::handles;
use crate::system::create_thread;

/// ExCreateThread creation flags
const CREATE_SUSPENDED: u32 = 0x1;
/// ExCreateThread flag 0x80: the first out parameter receives the thread object (KTHREAD), not
/// a handle. Inferred from Forza Horizon 2's Kinect start-up, which creates its NUI thread with
/// flags 0x81 and hands that value straight to KeSetBasePriorityThread, KeSetAffinityThread and
/// KeResumeThread (82C5F10C..82C5F62C); with a handle there the thread was never resumed and the
/// title waited forever for NUI (CWaitForNuiInitialize)
const CREATE_RETURNS_OBJECT: u32 = 0x80;
/// ExCreateThread flags: the thread's processor mask from this bit on
const CREATE_AFFINITY_SHIFT: u32 = 24;

impl Call<'_> {
    /// The KTHREAD a thread handle (or the current-thread pseudo-handle) names.
    pub fn thread_of_handle(&mut self, handle: u32) -> Option<u32> {
        if handle == handles::CURRENT_THREAD {
            return Some(self.current_thread());
        }
        self.kernel.handles.object(handle)
    }
}

/// ExCreateThread(PHANDLE, stack size, LPDWORD thread id, XAPI startup, start routine,
/// parameter, flags). With an XAPI startup routine the thread runs `startup(start, parameter)`.
pub fn ex_create_thread(call: &mut Call) -> Result<Outcome, Failure> {
    let handle_out = call.argument_u32(0);
    let stack_size = call.argument_u32(1);
    let id_out = call.argument_u32(2);
    let startup = call.argument_u32(3);
    let start = call.argument_u32(4);
    let parameter = call.argument(5);
    let flags = call.argument_u32(6);
    let (pc, arguments) = if startup != 0 {
        (startup, vec![start as u64, parameter])
    } else {
        (start, vec![parameter])
    };
    let index = create_thread(
        call.memory,
        call.data,
        call.kernel,
        stack_size,
        pc,
        &arguments,
        flags & CREATE_SUSPENDED != 0,
    )?;
    // Flags bits 24-31: the processor mask (Fable II starts its audio mixer on processor 5 so,
    // and its mixing barrier waits for that processor's byte: with every thread on processor
    // 0 it never completed and the game stayed silent). Without one the thread stays on its
    // creator's processor (assumption: on several host threads, Fable II's loader thread 19
    // walked a list another thread changed at once, which on one processor never happens)
    let creator = call.current_thread();
    let inherited = call
        .kernel
        .scheduler
        .by_kthread(creator)
        .map_or(0, |thread| thread.affinity);
    let affinity = match flags >> CREATE_AFFINITY_SHIFT {
        0 => inherited,
        mask => mask,
    };
    let thread = &mut call.kernel.scheduler.threads[index];
    if affinity != 0 {
        thread.affinity = affinity;
        call.memory.write_u8(
            thread.block.pcr + crate::kernel::layout::pcr::PROCESSOR_NUMBER,
            affinity.trailing_zeros() as u8,
        )?;
    }
    let (handle, id) = (thread.handle, thread.block.id);
    let handle = if flags & CREATE_RETURNS_OBJECT != 0 {
        thread.block.kthread
    } else {
        handle
    };
    let creator_id = call
        .kernel
        .scheduler
        .by_kthread(creator)
        .map_or(0, |thread| thread.block.id);
    call.kernel.log.push(format!(
        "thread {id} created by thread {creator_id}: start {start:08X} flags {flags:08X} processor {}",
        if affinity == 0 { 0 } else { affinity.trailing_zeros() }
    ));
    if handle_out != 0 {
        call.memory.write_u32(handle_out, handle)?;
    }
    if id_out != 0 {
        call.memory.write_u32(id_out, id)?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// Changes a thread's suspend count by `delta`; returns the previous count.
fn adjust_suspend(call: &mut Call, kthread: u32, delta: i32) -> Option<u32> {
    let thread = call.kernel.scheduler.by_kthread(kthread)?;
    let previous = thread.suspend_count;
    thread.suspend_count = previous.saturating_add_signed(delta);
    if thread.suspend_count != 0 {
        thread.cancel_tick_wait();
    }
    Some(previous)
}

pub fn ke_resume_thread(call: &mut Call) -> Result<Outcome, Failure> {
    let kthread = call.argument_u32(0);
    Ok(Outcome::Return(
        adjust_suspend(call, kthread, -1).unwrap_or(0) as u64,
    ))
}

pub fn ke_suspend_thread(call: &mut Call) -> Result<Outcome, Failure> {
    let kthread = call.argument_u32(0);
    let previous = adjust_suspend(call, kthread, 1).unwrap_or(0) as u64;
    if kthread == call.current_thread() {
        return Ok(Outcome::Yield(previous));
    }
    Ok(Outcome::Return(previous))
}

fn nt_adjust_suspend(call: &mut Call, delta: i32) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let previous_out = call.argument_u32(1);
    let Some(kthread) = call.thread_of_handle(handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    let Some(previous) = adjust_suspend(call, kthread, delta) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    if previous_out != 0 {
        call.memory.write_u32(previous_out, previous)?;
    }
    if delta > 0 && kthread == call.current_thread() {
        return Ok(Outcome::Yield(status::SUCCESS as u64));
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

pub fn nt_resume_thread(call: &mut Call) -> Result<Outcome, Failure> {
    nt_adjust_suspend(call, -1)
}

pub fn nt_suspend_thread(call: &mut Call) -> Result<Outcome, Failure> {
    nt_adjust_suspend(call, 1)
}

/// KeSetBasePriorityThread(PKTHREAD, increment) → previous increment
pub fn ke_set_base_priority_thread(call: &mut Call) -> Result<Outcome, Failure> {
    let kthread = call.argument_u32(0);
    let priority = call.argument(1) as i32;
    let Some(thread) = call.kernel.scheduler.by_kthread(kthread) else {
        return Ok(Outcome::Return(0));
    };
    let previous = std::mem::replace(&mut thread.priority, priority);
    Ok(Outcome::Return(previous as i64 as u64))
}

/// KeSetDisableBoostThread(PKTHREAD, BOOLEAN disable) → the previous flag. The scheduler gives
/// no priority boosts, so the flag is only kept (`GuestThread::disable_boost`)
pub fn ke_set_disable_boost_thread(call: &mut Call) -> Result<Outcome, Failure> {
    let kthread = call.argument_u32(0);
    let disable = call.argument(1) as u8 != 0;
    let previous = call
        .kernel
        .scheduler
        .by_kthread(kthread)
        .is_some_and(|thread| std::mem::replace(&mut thread.disable_boost, disable));
    Ok(Outcome::Return(u64::from(previous)))
}

pub fn ke_query_base_priority_thread(call: &mut Call) -> Result<Outcome, Failure> {
    let kthread = call.argument_u32(0);
    let priority = call
        .kernel
        .scheduler
        .by_kthread(kthread)
        .map_or(0, |thread| thread.priority);
    Ok(Outcome::Return(priority as i64 as u64))
}

/// KeSetAffinityThread(PKTHREAD, affinity, PULONG previous) → NTSTATUS. The thread moves to
/// the lowest processor in the mask: its PRCB.Number changes (threads still share one host
/// thread; the number is what guest code sees).
pub fn ke_set_affinity_thread(call: &mut Call) -> Result<Outcome, Failure> {
    use crate::kernel::layout::pcr;
    let kthread = call.argument_u32(0);
    let affinity = call.argument_u32(1);
    let previous_out = call.argument_u32(2);
    let (previous, pcr_address) = match call.kernel.scheduler.by_kthread(kthread) {
        Some(thread) => (
            std::mem::replace(&mut thread.affinity, affinity),
            thread.block.pcr,
        ),
        None => return Ok(Outcome::Return(status::INVALID_HANDLE as u64)),
    };
    if affinity != 0 {
        call.memory.write_u8(
            pcr_address + pcr::PROCESSOR_NUMBER,
            affinity.trailing_zeros() as u8,
        )?;
    }
    if previous_out != 0 {
        call.memory.write_u32(previous_out, previous)?;
    }
    // The calling thread moving to another processor gives up its quantum: it would otherwise
    // keep running on the old worker while already reading the new processor number, at the
    // same time as that processor's own threads (per-processor data a title guards only by
    // running on one hardware thread)
    if kthread == call.current_thread() && affinity != 0 && affinity != previous {
        return Ok(Outcome::Yield(status::SUCCESS as u64));
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

pub fn ex_terminate_thread(call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::ExitThread(call.argument_u32(0)))
}

pub fn nt_yield_execution(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Yield(status::SUCCESS as u64))
}

/// KeEnterCriticalRegion / KeLeaveCriticalRegion: KTHREAD.KernelApcDisable counts down on
/// entry, up on leaving (NT). APCs are not delivered yet, so this only keeps the field right.
fn adjust_apc_disable(call: &mut Call, delta: i32) -> Result<Outcome, Failure> {
    use crate::kernel::layout::thread;
    let field = call.current_thread() + thread::KERNEL_APC_DISABLE;
    let value = call.memory.read_u32(field)? as i32;
    call.memory
        .write_u32(field, value.wrapping_add(delta) as u32)?;
    Ok(Outcome::Return(0))
}

pub fn ke_enter_critical_region(call: &mut Call) -> Result<Outcome, Failure> {
    adjust_apc_disable(call, -1)
}

pub fn ke_leave_critical_region(call: &mut Call) -> Result<Outcome, Failure> {
    adjust_apc_disable(call, 1)
}

/// KeEnableFpuExceptions(enable): floating-point exceptions are never raised here, so the
/// setting is accepted (no result).
pub fn ke_enable_fpu_exceptions(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("KeEnableFpuExceptions: accepted, FPU exceptions never raised");
    Ok(Outcome::Return(0))
}

/// MmCreateKernelStack(size, flags) → the stack's top (its highest address; the stack runs
/// down to top - size), from system data like thread stacks; 0 for size 0. Forza Horizon 2's
/// CreateFiber asks for one (831D5E88)
pub fn mm_create_kernel_stack(call: &mut Call) -> Result<Outcome, Failure> {
    const PAGE: u32 = 0x1000;
    let size = call.argument_u32(0).next_multiple_of(PAGE);
    if size == 0 {
        return Ok(Outcome::Return(0));
    }
    let limit = call.data.allocate(call.memory, size)?;
    Ok(Outcome::Return((limit + size) as u64))
}

/// MmDeleteKernelStack(top, limit): system data is never given back, so the stack stays
pub fn mm_delete_kernel_stack(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("MmDeleteKernelStack: stack kept (system data is not freed)");
    Ok(Outcome::Return(0))
}

/// KeSetCurrentStackPointers(stack pointer, KTHREAD, allocated base, base, limit): the calling
/// thread goes on on another stack (fibers: Forza Horizon 2's SwitchToFiber enters a new fiber
/// through it, returning to the fiber's start, 831D7590): r1 and the stack bounds of the
/// KTHREAD and PCR change; the allocated base is not kept
pub fn ke_set_current_stack_pointers(call: &mut Call) -> Result<Outcome, Failure> {
    use crate::kernel::layout::{pcr, thread};
    let (stack_pointer, kthread) = (call.argument_u32(0), call.argument_u32(1));
    let (base, limit) = (call.argument_u32(3), call.argument_u32(4));
    let pcr_address = call.state.gpr[13] as u32;
    call.memory.write_u32(kthread + thread::STACK_BASE, base)?;
    call.memory
        .write_u32(kthread + thread::STACK_LIMIT, limit)?;
    call.memory.write_u32(pcr_address + pcr::STACK_BASE, base)?;
    call.memory
        .write_u32(pcr_address + pcr::STACK_LIMIT, limit)?;
    call.state.gpr[1] = u64::from(stack_pointer);
    Ok(Outcome::Return(0))
}

/// The current thread's pseudo handle (NtCurrentThread)
const CURRENT_THREAD_HANDLE: u32 = 0xFFFF_FFFE;

/// NtQueueApcThread(thread, routine, context, IO_STATUS_BLOCK*, reserved) (xkelib): a user APC
/// for the thread, run at its next alertable wait as routine(context, status block, reserved)
pub fn nt_queue_apc_thread(call: &mut Call) -> Result<Outcome, Failure> {
    let (handle, routine, context, status_block) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
        call.argument_u32(3),
    );
    let kthread = if handle == CURRENT_THREAD_HANDLE {
        Some(call.current_thread())
    } else {
        call.kernel.handles.object(handle)
    };
    let Some(kthread) = kthread.filter(|&k| call.kernel.scheduler.by_kthread(k).is_some()) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    call.kernel
        .user_apcs
        .entry(kthread)
        .or_default()
        .push_back([routine, context, status_block]);
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// ObLookupThreadByThreadId(id, PKTHREAD*): the thread object of a running thread;
/// STATUS_INVALID_PARAMETER when none has that id. Far Cry 4's OpenThread (83F41F38) opens a
/// handle from it (ObOpenObjectByPointer) and dereferences it
pub fn ob_lookup_thread_by_thread_id(call: &mut Call) -> Result<Outcome, Failure> {
    let id = call.argument_u32(0);
    let out = call.argument_u32(1);
    let kthread = call
        .kernel
        .scheduler
        .threads
        .iter()
        .find(|thread| thread.block.id == id)
        .map(|thread| thread.block.kthread);
    let Some(kthread) = kthread else {
        return Ok(Outcome::Return(status::INVALID_PARAMETER as u64));
    };
    call.memory.write_u32(out, kthread)?;
    call.kernel.thread_objects.reference(kthread);
    Ok(Outcome::Return(status::SUCCESS as u64))
}
