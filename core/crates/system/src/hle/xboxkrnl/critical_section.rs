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
//! Only one guest thread runs for now, so a section is never contended; blocking comes with
//! the scheduler.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

const HEADER_SIZE: u32 = 0x10;
const SPIN_COUNT: u32 = 0x02;
const LOCK_COUNT: u32 = 0x10;
const RECURSION_COUNT: u32 = 0x14;
const OWNING_THREAD: u32 = 0x18;
const FREE: u32 = u32::MAX;

fn initialize(call: &mut Call, section: u32, spin_count: u32) -> Result<(), Failure> {
    call.memory
        .write_bytes(section, &[0; HEADER_SIZE as usize])?;
    call.memory
        .write_u8(section + SPIN_COUNT, spin_count.min(u8::MAX as u32) as u8)?;
    call.memory.write_u32(section + LOCK_COUNT, FREE)?;
    call.memory.write_u32(section + RECURSION_COUNT, 0)?;
    call.memory.write_u32(section + OWNING_THREAD, 0)?;
    Ok(())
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
        return Err(Failure::Unsupported(format!(
            "critical section {section:08X} is held by another thread (no scheduler yet)"
        )));
    }
    Ok(Outcome::Return(0))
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
    }
    Ok(Outcome::Return(0))
}
