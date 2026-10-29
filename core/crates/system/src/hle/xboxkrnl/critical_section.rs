//! Critical sections (RtlInitializeCriticalSection, RtlEnterCriticalSection, ...).
//!
//! The structure lives in guest memory and guest code may read it, so its layout must match the
//! console's. NT layout as on the Xbox 360 (assumption from the NT RTL_CRITICAL_SECTION with a
//! dispatcher header in front; to confirm by the title's own accesses):
//!
//! | Offset | Field |
//! |---|---|
//! | 0x00 | dispatcher header (16 bytes; byte 0x02 holds the spin count) |
//! | 0x10 | LockCount, -1 when free |
//! | 0x14 | RecursionCount |
//! | 0x18 | OwningThread |
//!
//! A thread that finds the section held by another thread waits on the section's own header,
//! a synchronization event the last leave signals while threads wait; a guest trampoline loops
//! "enter or wait" until it holds the section. Retrying every quantum instead (before) spent
//! Fable II's loading on 93 million failed enters a minute.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use crate::kernel::objects;
use crate::kernel::scheduler::{Wait, WaitKind};

const HEADER_SIZE: u32 = 0x10;
const SPIN_COUNT: u32 = 0x02;
const LOCK_COUNT: u32 = 0x10;
const RECURSION_COUNT: u32 = 0x14;
const OWNING_THREAD: u32 = 0x18;
const FREE: u32 = u32::MAX;
/// DISPATCHER_HEADER type of a synchronization event (NT KOBJECTS)
const SYNCHRONIZATION_EVENT: u8 = 1;

/// The contended-enter trampoline: keeps the section (r3) on its stack frame and calls the
/// internal "enter or wait" (the `sc` at index 5) until it returns 1, then returns 0
const ENTER_STUB: [u32; 13] = [
    0x7C08_02A6, // mflr r0
    0x9001_FFF8, // stw r0,-8(r1)
    0x9421_FFE0, // stwu r1,-32(r1)
    0x9061_0010, // stw r3,16(r1)
    0x8061_0010, // lwz r3,16(r1)
    0x4400_0002, // sc (enter_or_wait)
    0x2C03_0001, // cmpwi r3,1
    0x4082_FFF4, // bne -12 (the lwz)
    0x3821_0020, // addi r1,r1,32
    0x8001_FFF8, // lwz r0,-8(r1)
    0x7C08_03A6, // mtlr r0
    0x3860_0000, // li r3,0
    0x4E80_0020, // blr
];
const ENTER_STUB_SC: u32 = 5;

/// Writes a free critical section (also used for kernel variables, `kernel::variables`).
pub fn initialize_section(
    memory: &mut crate::memory::GuestMemory,
    section: u32,
    spin_count: u32,
) -> Result<(), frey_cpu::memory::MemoryFault> {
    memory.write_bytes(section, &[0; HEADER_SIZE as usize])?;
    // The header is the event waiters sleep on (`enter_or_wait`)
    memory.write_u8(section + objects::header::TYPE, SYNCHRONIZATION_EVENT)?;
    memory.write_u8(section + SPIN_COUNT, spin_count.min(u8::MAX as u32) as u8)?;
    memory.write_u32(section + LOCK_COUNT, FREE)?;
    memory.write_u32(section + RECURSION_COUNT, 0)?;
    memory.write_u32(section + OWNING_THREAD, 0)?;
    Ok(())
}

fn initialize(call: &mut Call, section: u32, spin_count: u32) -> Result<(), Failure> {
    Ok(initialize_section(call.memory, section, spin_count)?)
}

pub fn rtl_initialize_critical_section(call: &mut Call) -> Result<Outcome, Failure> {
    initialize(call, call.argument_u32(0), 0)?;
    Ok(Outcome::Return(0))
}

pub fn rtl_initialize_critical_section_and_spin_count(call: &mut Call) -> Result<Outcome, Failure> {
    initialize(call, call.argument_u32(0), call.argument_u32(1))?;
    Ok(Outcome::Return(0))
}

/// Takes the section for the current thread; false when another thread owns it.
fn try_enter(call: &mut Call, section: u32) -> Result<bool, Failure> {
    let thread = call.current_thread();
    let owner = call.memory.read_u32(section + OWNING_THREAD)?;
    let lock_count = call.memory.read_u32(section + LOCK_COUNT)?;
    if lock_count != FREE && owner != thread {
        return Ok(false);
    }
    let recursion = call.memory.read_u32(section + RECURSION_COUNT)?;
    call.memory
        .write_u32(section + LOCK_COUNT, lock_count.wrapping_add(1))?;
    call.memory
        .write_u32(section + RECURSION_COUNT, recursion + 1)?;
    call.memory.write_u32(section + OWNING_THREAD, thread)?;
    Ok(true)
}

pub fn rtl_enter_critical_section(call: &mut Call) -> Result<Outcome, Failure> {
    let section = call.argument_u32(0);
    if !try_enter(call, section)? {
        let owner = call.memory.read_u32(section + OWNING_THREAD)?;
        let lock_count = call.memory.read_u32(section + LOCK_COUNT)? as i32;
        let recursion = call.memory.read_u32(section + RECURSION_COUNT)?;
        // Once per section (a contended section is retried every turn)
        call.kernel
            .note_once_keyed(crate::kernel::NOTE_CRITICAL_SECTION | section as u64, || {
                format!(
                    "critical section {section:08X} contended, owner KTHREAD {owner:08X}, lock count {lock_count}, recursion {recursion}"
                )
            });
        if call.kernel.critical_section_stub == 0 {
            let stub = call
                .data
                .allocate_code(call.memory, 4 * ENTER_STUB.len() as u32)?;
            for (index, word) in ENTER_STUB.iter().enumerate() {
                call.memory.write_u32(stub + 4 * index as u32, *word)?;
            }
            call.kernel
                .internal_calls
                .insert(stub + 4 * ENTER_STUB_SC, enter_or_wait);
            call.kernel.critical_section_stub = stub;
            call.kernel.log.push(format!("critical section trampoline at {stub:08X}"));
        }
        return Ok(Outcome::TailCall {
            target: call.kernel.critical_section_stub,
            arguments: vec![section as u64],
        });
    }
    Ok(Outcome::Return(0))
}

/// Internal call of the trampoline: 1 once the section (r3) is taken, else a wait on its header
fn enter_or_wait(call: &mut Call) -> Result<Outcome, Failure> {
    let section = call.argument_u32(0);
    let thread = call.current_thread();
    if try_enter(call, section)? {
        if let Some(waiters) = call.kernel.section_waiters.get_mut(&section) {
            waiters.remove(&thread);
            if waiters.is_empty() {
                call.kernel.section_waiters.remove(&section);
            }
        }
        // A wake meant for this thread is used up (headers left as notification events too)
        objects::set_signal_state(call.memory, section, 0)?;
        return Ok(Outcome::Return(1));
    }
    call.kernel.section_waiters.entry(section).or_default().insert(thread);
    Ok(Outcome::Wait(Wait {
        objects: vec![section],
        kind: WaitKind::Any,
        deadline: None,
    }))
}

pub fn rtl_try_enter_critical_section(call: &mut Call) -> Result<Outcome, Failure> {
    let section = call.argument_u32(0);
    Ok(Outcome::Return(try_enter(call, section)? as u64))
}

pub fn rtl_leave_critical_section(call: &mut Call) -> Result<Outcome, Failure> {
    let section = call.argument_u32(0);
    let recursion = call.memory.read_u32(section + RECURSION_COUNT)?;
    let lock_count = call.memory.read_u32(section + LOCK_COUNT)?;
    let recursion = recursion.saturating_sub(1);
    call.memory
        .write_u32(section + RECURSION_COUNT, recursion)?;
    call.memory
        .write_u32(section + LOCK_COUNT, lock_count.wrapping_sub(1))?;
    if recursion == 0 {
        call.memory.write_u32(section + OWNING_THREAD, 0)?;
        call.memory.write_u32(section + LOCK_COUNT, FREE)?;
        // One waiter may take it now. The leaving thread ends its quantum: on the console the
        // waiter runs on another hardware thread at once, here the leaver would take the section
        // again first (Fable II's loader lost it to the render thread's every frame)
        if call.kernel.section_waiters.contains_key(&section) {
            objects::set_signal_state(call.memory, section, 1)?;
            return Ok(Outcome::Yield(0));
        }
    }
    Ok(Outcome::Return(0))
}
