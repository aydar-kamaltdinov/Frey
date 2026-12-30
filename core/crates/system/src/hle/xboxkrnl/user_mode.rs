// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest user-mode transitions for managed titles. RuntimeHost sets up
//! a page directory before calling KeCreateUserMode(0, directory).

use super::super::{status, Call, Failure, Outcome};
use crate::kernel::{layout::thread, user_context, Kernel};
use crate::memory::map::{
    physical_to_window, window_to_physical, HARDWARE_WINDOWS_BASE, PAGE_SIZE, PHYSICAL_64K_BASE,
    SIZE_64K,
};
use crate::memory::GuestMemory;
use frey_cpu::memory::{Memory, MemoryFault};

// RuntimeHost 822F8444 builds an array of 16-bit physical page numbers
// for 8 KiB tables. Each table contains 2048 entries for 64 KiB pages.
// 822F8038 and 822F8080 publish the pending invalidations after the array.
const DIRECTORY_64K: u32 = 0x800;
const TABLE_BYTES: u32 = 8192;
const ENTRIES: u32 = TABLE_BYTES / 4;
const INVALIDATION_COUNT: u32 = 0x880;
const INVALIDATION_LIMIT: u32 = (PAGE_SIZE - INVALIDATION_COUNT - 4) / 4;
const PERMISSIONS: u32 = 7;
const READ_WRITE: u32 = 6;
const EXECUTE_READ: u32 = 3;
const READ_ONLY: u32 = 7;

/// Fill a missing translation from the live user directory. The physical
/// window and guest images already have mappings. Never replace those or
/// borrow RAM outside a live guest allocation.
pub(crate) fn resolve_fault(
    kernel: &Kernel,
    memory: &mut GuestMemory,
    kthread: u32,
    fault: MemoryFault,
) -> bool {
    let Some(directory) = kernel.user_page_directory else {
        return false;
    };
    if !kernel
        .user_entries
        .get(&kthread)
        .and_then(|v| v.last())
        .is_some_and(|e| !e.dispatching)
    {
        return false;
    }
    let base = fault.address & !(SIZE_64K - 1);
    if !(SIZE_64K..HARDWARE_WINDOWS_BASE).contains(&base)
        || kernel.virtual_memory.region_of(base).is_some()
    {
        return false;
    }
    let index = base / SIZE_64K;
    let Ok(table) = memory.read_u16(directory + DIRECTORY_64K + 2 * (index / ENTRIES)) else {
        return false;
    };
    let table = u32::from(table) * TABLE_BYTES;
    let slot = physical_to_window(table, PHYSICAL_64K_BASE) + 4 * (index % ENTRIES);
    let Some(pte) = memory.peek_u32(slot) else {
        return false;
    };
    match pte & PERMISSIONS {
        READ_WRITE => {}
        EXECUTE_READ | READ_ONLY if !fault.write => {}
        _ => return false,
    }
    let physical = pte & !(PAGE_SIZE - 1);
    let in_allocation = kernel
        .physical_allocations
        .iter()
        .any(|(&window, &(size, _))| {
            physical
                .checked_sub(window_to_physical(window))
                .and_then(|offset| offset.checked_add(SIZE_64K))
                .is_some_and(|end| end <= size)
        });
    in_allocation && memory.map_user_alias(base, physical)
}

/// KeFlushUserModeCurrentTb consumes the address list prepared by the
/// guest. The caller clears the count after the invalidation completes.
pub fn ke_flush_user_mode_current_tb(call: &mut Call) -> Result<Outcome, Failure> {
    let Some(directory) = call.kernel.user_page_directory else {
        return Ok(Outcome::Return(status::INVALID_PARAMETER.into()));
    };
    let count = call.memory.read_u32(directory + INVALIDATION_COUNT)?;
    if count > INVALIDATION_LIMIT {
        return Ok(Outcome::Return(status::INVALID_PARAMETER.into()));
    }
    for index in 0..count {
        let address = call
            .memory
            .read_u32(directory + INVALIDATION_COUNT + 4 * (index + 1))?;
        call.memory.unmap_user_alias(address & !(SIZE_64K - 1));
    }
    Ok(Outcome::Return(0))
}

/// RuntimeHost groups pages by the three low protection bits of each
/// image PTE. A probe immediately past the last mapped page returns zero.
pub fn ke_get_image_page_table_entry(call: &mut Call) -> Result<Outcome, Failure> {
    let address = call.argument_u32(0);
    let entry = call
        .kernel
        .image_pages
        .flags(address)
        .zip(call.memory.physical_frame(address))
        .map_or(0, |(flags, frame)| frame | flags);
    Ok(Outcome::Return(entry.into()))
}

/// Register the guest's directory for this process. The guest updates
/// the same page as assemblies and managed stacks are mapped.
pub fn ke_create_user_mode(call: &mut Call) -> Result<Outcome, Failure> {
    let directory = call.argument_u32(1);
    if directory == 0 || directory % PAGE_SIZE != 0 || !call.memory.is_mapped(directory) {
        return Ok(Outcome::Return(status::INVALID_PARAMETER.into()));
    }
    if call.kernel.user_dispatch_return == 0 {
        let site = call
            .data
            .allocate_code(call.memory, crate::loader::THUNK_SIZE)?;
        crate::loader::write_thunk(call.memory, site)?;
        call.kernel
            .internal_calls
            .insert_local(site, return_to_user);
        call.kernel.user_dispatch_return = site;
    }
    call.kernel.user_page_directory = Some(directory);
    Ok(Outcome::Return(status::SUCCESS.into()))
}

/// A normal return from the dispatcher continues the current user entry.
/// Only KeLeaveUserMode unwinds the original kernel continuation.
fn return_to_user(call: &mut Call) -> Result<Outcome, Failure> {
    let thread = call.current_thread();
    let Some(entry) = call
        .kernel
        .user_entries
        .get_mut(&thread)
        .and_then(|entries| entries.last_mut())
        .filter(|entry| entry.dispatching)
    else {
        return Ok(Outcome::Return(status::INVALID_PARAMETER.into()));
    };
    user_context::return_from_dispatch(call.memory, entry.trap, call.state)?;
    entry.dispatching = false;
    Ok(Outcome::TailCall {
        target: call.state.pc,
        arguments: vec![],
    })
}

/// KeEnterUserMode(CONTEXT*, dispatcher, ...). Save the kernel continuation
/// at the import's blr and give the guest dispatcher space for KTRAP_FRAME.
pub fn ke_enter_user_mode(call: &mut Call) -> Result<Outcome, Failure> {
    let context = call.argument_u32(0);
    let dispatcher = call.argument_u32(1);
    let thread = call.current_thread();
    if call.kernel.user_page_directory.is_none() || context == 0 || dispatcher == 0 {
        return Ok(Outcome::Return(status::INVALID_PARAMETER.into()));
    }
    let Some(trap) = (call.state.gpr[1] as u32).checked_sub(user_context::TRAP_SIZE) else {
        return Ok(Outcome::Return(status::INVALID_PARAMETER.into()));
    };
    let user = user_context::load_context(call.memory, context)?;
    call.memory
        .write_u32(thread + thread::USER_MODE_DISPATCHER, dispatcher)?;
    call.memory
        .write_u32(thread + thread::USER_MODE_TRAP_FRAME, trap)?;
    let caller = user_context::Registers::capture(call.state);
    user.restore(call.state);
    call.kernel
        .user_entries
        .entry(thread)
        .or_default()
        .push(user_context::Entry {
            caller,
            dispatcher,
            trap,
            dispatching: false,
        });
    Ok(Outcome::TailCall {
        target: call.state.pc,
        arguments: vec![],
    })
}

/// The dispatcher returns its result to KeEnterUserMode, unwinding its
/// own kernel stack frames in the process.
pub fn ke_leave_user_mode(call: &mut Call) -> Result<Outcome, Failure> {
    let result = call.argument(0);
    let thread = call.current_thread();
    let Some(entries) = call.kernel.user_entries.get_mut(&thread) else {
        return Ok(Outcome::Return(status::INVALID_PARAMETER.into()));
    };
    let Some(entry) = entries.pop() else {
        return Ok(Outcome::Return(status::INVALID_PARAMETER.into()));
    };
    let (dispatcher, trap) = entries.last().map_or((0, 0), |e| (e.dispatcher, e.trap));
    if entries.is_empty() {
        call.kernel.user_entries.remove(&thread);
    }
    call.memory
        .write_u32(thread + thread::USER_MODE_DISPATCHER, dispatcher)?;
    call.memory
        .write_u32(thread + thread::USER_MODE_TRAP_FRAME, trap)?;
    entry.caller.restore(call.state);
    Ok(Outcome::Return(result))
}

/// xkelib _kernelext.h, KeContextFromKframes(KTRAP_FRAME*, CONTEXT*).
pub fn ke_context_from_kframes(call: &mut Call) -> Result<Outcome, Failure> {
    user_context::context_from_trap(call.memory, call.argument_u32(1), call.argument_u32(0))?;
    Ok(Outcome::Return(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{kernel::Kernel, memory::GuestMemory, system::create_thread};
    use frey_cpu::state::TimeBase;

    #[test]
    fn a_user_translation_tracks_the_runtime_table_and_its_invalidation() -> Result<(), Failure> {
        const DIRECTORY: u32 = 0x4000_0000;
        const PAGE: u32 = 0x3E64_0000;
        const THREAD: u32 = 0x9000_1000;
        let mut memory = GuestMemory::new();
        memory.map(DIRECTORY, PAGE_SIZE)?;
        let mut kernel = Kernel::default();
        kernel.user_page_directory = Some(DIRECTORY);
        let table = memory
            .allocate_physical_range(TABLE_BYTES, TABLE_BYTES, 0, u32::MAX)
            .unwrap();
        let physical = memory
            .allocate_physical_range(SIZE_64K, SIZE_64K, 0, u32::MAX)
            .unwrap();
        let window = physical_to_window(physical, PHYSICAL_64K_BASE);
        let index = PAGE / SIZE_64K;
        memory.write_u16(
            DIRECTORY + DIRECTORY_64K + 2 * (index / ENTRIES),
            (table / TABLE_BYTES) as u16,
        )?;
        let slot = physical_to_window(table, PHYSICAL_64K_BASE) + 4 * (index % ENTRIES);
        memory.write_u32(slot, physical | READ_WRITE)?;
        let fault = MemoryFault {
            address: PAGE + 4,
            write: true,
        };
        kernel.user_entries.insert(
            THREAD,
            vec![user_context::Entry {
                caller: Default::default(),
                dispatcher: 0,
                trap: 0,
                dispatching: false,
            }],
        );
        assert!(!resolve_fault(&kernel, &mut memory, THREAD, fault));
        kernel.physical_allocations.insert(window, (SIZE_64K, 4));
        assert!(!resolve_fault(&kernel, &mut memory, THREAD + 1, fault));
        memory.write_u32(slot, physical | READ_ONLY)?;
        assert!(!resolve_fault(&kernel, &mut memory, THREAD, fault));
        memory.write_u32(slot, physical | READ_WRITE)?;
        assert!(resolve_fault(&kernel, &mut memory, THREAD, fault));
        memory.write_u32(fault.address, 123)?;
        assert_eq!(memory.read_u32(window + 4)?, 123);
        memory.write_u32(slot, 0)?;
        memory.write_u32(DIRECTORY + INVALIDATION_COUNT, 1)?;
        memory.write_u32(DIRECTORY + INVALIDATION_COUNT + 4, PAGE)?;
        ke_flush_user_mode_current_tb(&mut Call {
            state: &mut Default::default(),
            memory: &mut memory,
            data: &mut Default::default(),
            kernel: &mut kernel,
            image: &Default::default(),
        })?;
        assert!(!memory.is_mapped(PAGE));
        assert!(!resolve_fault(&kernel, &mut memory, THREAD, fault));
        assert_eq!(memory.read_u32(window + 4)?, 123);
        Ok(())
    }

    #[test]
    fn user_dispatch_returns_to_the_kernel_caller_without_rewinding_cpu_time() -> Result<(), Failure>
    {
        const DIRECTORY: u32 = 0x4000_0000;
        const CONTEXT: u32 = DIRECTORY + PAGE_SIZE;
        const USER_PC: u32 = 0x8100_1000;
        const CONTINUATION: u32 = 0x8200_2004;
        const DISPATCHER: u32 = 0x8200_3000;
        const USER_TLS: u64 = 0x4000_1800;
        const USER_SP: u64 = 0x4000_1F00;

        let mut memory = GuestMemory::new();
        memory.map(DIRECTORY, 2 * PAGE_SIZE)?;
        let mut data = Default::default();
        let mut kernel = Kernel::default();
        let index = create_thread(
            &mut memory,
            &mut data,
            &mut kernel,
            0,
            CONTINUATION,
            &[],
            false,
        )?;
        let block = kernel.scheduler.threads[index].block;
        let mut state = kernel.scheduler.threads[index].state.clone();
        let mut call = Call {
            state: &mut state,
            memory: &mut memory,
            data: &mut data,
            kernel: &mut kernel,
            image: &Default::default(),
        };
        call.state.gpr[3] = 0;
        call.state.gpr[4] = DIRECTORY.into();
        assert!(matches!(
            ke_create_user_mode(&mut call)?,
            Outcome::Return(0)
        ));
        assert_eq!(call.kernel.user_page_directory, Some(DIRECTORY));

        call.memory.write_u32(CONTEXT + 8, USER_PC)?;
        call.memory.write_u64(CONTEXT + 32, USER_SP)?;
        call.memory.write_u64(CONTEXT + 48, 42)?;
        call.memory.write_u64(CONTEXT + 128, USER_TLS)?;
        call.state.gpr[3] = CONTEXT.into();
        call.state.gpr[4] = DISPATCHER.into();
        call.state.gpr[31] = 0x1234_5678_89AB_CDEF;
        call.state.lr = 0x8200_4000;
        call.state.msr = 0x8002;
        call.state.time_base = TimeBase::fixed(100);
        let caller = call.state.clone();
        let trap = caller.gpr[1] as u32 - user_context::TRAP_SIZE;
        let dispatcher_slot = block.kthread + thread::USER_MODE_DISPATCHER;
        let trap_slot = block.kthread + thread::USER_MODE_TRAP_FRAME;
        assert!(matches!(
            ke_enter_user_mode(&mut call)?,
            Outcome::TailCall { target: USER_PC, arguments } if arguments.is_empty()
        ));
        assert_eq!(call.state.pc, USER_PC);
        assert_eq!(call.state.gpr[1], USER_SP);
        assert_eq!(call.state.gpr[3], 42);
        assert_eq!(call.state.gpr[13], USER_TLS);
        assert_eq!(call.memory.read_u32(dispatcher_slot)?, DISPATCHER);
        assert_eq!(call.memory.read_u32(trap_slot)?, trap);

        // The runtime handles an access violation by rewriting the trap
        // frame and returning. KeEnterUserMode must remain active.
        let resume = call.kernel.user_dispatch_return;
        assert_ne!(resume, 0);
        assert!(call.kernel.internal_calls.resolve(resume).is_some());
        for (address, write) in [(0, false), (0x1234, true)] {
            call.state.lr = 0x8100_0100;
            let entry = call
                .kernel
                .user_entries
                .get_mut(&block.kthread)
                .unwrap()
                .last_mut()
                .unwrap();
            entry.dispatch(
                call.memory,
                call.state,
                resume,
                Some(MemoryFault { address, write }),
            )?;
            let record = trap + 0x150;
            assert_eq!(call.state.gpr[3], u64::from(record));
            assert_eq!(call.state.gpr[4], u64::from(trap));
            assert_eq!(call.state.lr, u64::from(resume));
            assert_eq!(call.memory.read_u32(record)?, 0xC000_0005);
            assert_eq!(call.memory.read_u32(record + 12)?, USER_PC);
            assert_eq!(call.memory.read_u32(record + 16)?, 2);
            assert_eq!(call.memory.read_u32(record + 20)?, u32::from(write));
            assert_eq!(call.memory.read_u32(record + 24)?, address);
            assert_eq!(call.memory.read_u32(trap + 0x1AC)?, USER_PC);
            call.memory.write_u32(trap + 0x1AC, USER_PC + 16)?;
            call.memory.write_u64(trap + 0x70, 0x2345)?;
            assert!(
                matches!(return_to_user(&mut call)?, Outcome::TailCall { target, .. } if target == USER_PC + 16)
            );
            assert_eq!(call.state.lr, 0x8100_0100);
            assert_eq!(call.state.gpr[1], USER_SP);
            assert_eq!(call.state.gpr[4], 0x2345);
            assert_eq!(call.state.gpr[13], USER_TLS);
            assert!(
                !call.kernel.user_entries[&block.kthread]
                    .last()
                    .unwrap()
                    .dispatching
            );
            call.state.pc = USER_PC;
        }

        // The CPU has advanced past sc while r13 still points to user TLS.
        call.state.pc += 4;
        call.state.gpr[31] = 99;
        // NetCF keeps the scene file version live in f14 while resolving
        // the first call to its string reader through the kernel.
        let version = f64::from(1.22f32);
        call.state.fpr[14] = version;
        call.state.fpscr = 0x4000;
        call.state.vr[37] = u128::MAX;
        call.state.vscr = 1;
        call.state.vrsave = 0x8000_0000;
        let entries = call.kernel.user_entries.get_mut(&block.kthread).unwrap();
        entries.last_mut().unwrap().dispatch(
            call.memory,
            call.state,
            call.kernel.user_dispatch_return,
            None,
        )?;
        assert_eq!(call.state.pc, DISPATCHER);
        assert_eq!(call.state.gpr[1], u64::from(trap));
        assert_eq!(call.state.gpr[3], 0);
        assert_eq!(call.state.gpr[4], u64::from(trap));
        assert_eq!(call.state.gpr[13], u64::from(block.pcr));
        assert_eq!(call.state.gpr[31], 99);
        assert_eq!(call.state.msr, caller.msr);
        assert_eq!(call.current_thread(), block.kthread);
        assert_eq!(call.memory.read_u64(trap + 0x58)?, USER_SP);
        assert_eq!(call.memory.read_u64(trap + 0x68)?, 42);
        assert_eq!(call.memory.read_u64(trap + 0xB8)?, USER_TLS);
        assert_eq!(call.memory.read_u32(trap + 0x1AC)?, USER_PC + 4);

        call.state.gpr[3] = 1;
        call.state.lr = u64::from(DISPATCHER + 4);
        call.state.retired_instructions = 27;
        call.state.yield_hints = 2;
        call.state.time_base = TimeBase::fixed(240);
        assert!(matches!(ke_leave_user_mode(&mut call)?, Outcome::Return(1)));
        assert_eq!(call.state.pc, CONTINUATION);
        assert_eq!(call.state.lr, caller.lr);
        assert_eq!(call.state.gpr, caller.gpr);
        assert_eq!(call.state.retired_instructions, 27);
        assert_eq!(call.state.yield_hints, 2);
        assert_eq!(call.state.time_base.current(), 240);
        assert_eq!(call.memory.read_u32(dispatcher_slot)?, 0);
        assert_eq!(call.memory.read_u32(trap_slot)?, 0);
        assert!(!call.kernel.user_entries.contains_key(&block.kthread));

        // RuntimeHost converts a copy of the trap into an integer/control
        // context and resumes the same thread at the instruction after sc.
        const COPY: u32 = CONTEXT + 0x400;
        let mut frame = [0; user_context::TRAP_SIZE as usize];
        call.memory.read(trap, &mut frame)?;
        call.memory.write(COPY, &frame)?;
        call.memory.write_u32(CONTEXT, 5)?;
        call.state.gpr[3] = COPY.into();
        call.state.gpr[4] = CONTEXT.into();
        ke_context_from_kframes(&mut call)?;
        call.state.gpr[3] = CONTEXT.into();
        call.state.gpr[4] = DISPATCHER.into();
        assert!(matches!(
            ke_enter_user_mode(&mut call)?,
            Outcome::TailCall { target, .. } if target == USER_PC + 4
        ));
        assert_eq!(call.state.gpr[31], 99);
        assert_eq!(call.state.fpr[14], version);
        assert_eq!(call.state.fpscr, 0x4000);
        assert_eq!(call.state.vr[37], u128::MAX);
        assert_eq!(call.state.vscr, 1);
        assert_eq!(call.state.vrsave, 0x8000_0000);
        Ok(())
    }
}
