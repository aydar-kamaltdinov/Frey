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
//! A thread that finds the section held by another thread retries the call on its next quantum
//! (the scheduler runs the owner meanwhile). Waiting on the section's own event header instead
//! of retrying is a later refinement.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

const HEADER_SIZE: u32 = 0x10;
const SPIN_COUNT: u32 = 0x02;
const LOCK_COUNT: u32 = 0x10;
const RECURSION_COUNT: u32 = 0x14;
const OWNING_THREAD: u32 = 0x18;
const FREE: u32 = u32::MAX;

/// Writes a free critical section (also used for kernel variables, `kernel::variables`).
pub fn initialize_section(
    memory: &mut crate::memory::GuestMemory,
    section: u32,
    spin_count: u32,
) -> Result<(), frey_cpu::memory::MemoryFault> {
    memory.write_bytes(section, &[0; HEADER_SIZE as usize])?;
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
        return Ok(Outcome::Retry);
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
