// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Dispatcher objects (events, semaphores, mutants, timers, threads) as the console keeps them:
//! in guest memory, behind a DISPATCHER_HEADER. Titles initialise many of them inline (a KEVENT
//! inside their own structures) and pass pointers to Ke* functions, so the header in guest memory
//! is the single source of truth; objects created through Nt* functions are allocated in system
//! data and reached through handles (`handles`).
//!
//! Layouts from xkelib `kernel/kePrivateStructs.h` (DISPATCHER_HEADER, KEVENT, KSEMAPHORE inside
//! KTHREAD, KTIMER); object type numbers and wait semantics from the Windows NT kernel (DDK).

use frey_cpu::memory::{Memory, MemoryFault};

use crate::memory::GuestMemory;

/// DISPATCHER_HEADER (16 bytes)
pub mod header {
    pub const TYPE: u32 = 0x0;
    pub const SIGNAL_STATE: u32 = 0x4;
    pub const WAIT_LIST: u32 = 0x8;
    pub const SIZE: u32 = 0x10;
}

/// KSEMAPHORE: header, then the limit
pub const SEMAPHORE_LIMIT: u32 = 0x10;
pub const SEMAPHORE_SIZE: u32 = 0x14;
/// KMUTANT: header, mutant list entry, owner thread, abandoned flag
pub const MUTANT_OWNER: u32 = 0x18;
pub const MUTANT_SIZE: u32 = 0x20;
pub const EVENT_SIZE: u32 = header::SIZE;
pub const TIMER_SIZE: u32 = 0x28;

/// Object types (NT KOBJECTS)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectType {
    NotificationEvent,
    SynchronizationEvent,
    Mutant,
    Process,
    Queue,
    Semaphore,
    Thread,
    Gate,
    NotificationTimer,
    SynchronizationTimer,
    Unknown(u8),
}

impl ObjectType {
    pub fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::NotificationEvent,
            1 => Self::SynchronizationEvent,
            2 => Self::Mutant,
            3 => Self::Process,
            4 => Self::Queue,
            5 => Self::Semaphore,
            6 => Self::Thread,
            7 => Self::Gate,
            8 => Self::NotificationTimer,
            9 => Self::SynchronizationTimer,
            other => Self::Unknown(other),
        }
    }

    pub fn raw(self) -> u8 {
        match self {
            Self::NotificationEvent => 0,
            Self::SynchronizationEvent => 1,
            Self::Mutant => 2,
            Self::Process => 3,
            Self::Queue => 4,
            Self::Semaphore => 5,
            Self::Thread => 6,
            Self::Gate => 7,
            Self::NotificationTimer => 8,
            Self::SynchronizationTimer => 9,
            Self::Unknown(raw) => raw,
        }
    }
}

/// Writes a fresh header: type and signal state, an empty wait list pointing at itself.
/// Counts every change of a dispatcher object's signal state (`initialize`,
/// `set_signal_state`): a kernel call that left it unchanged readied no waiter through an
/// object (`system::wake`)
static SIGNALS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The signal changes so far (`SIGNALS`)
pub fn signals() -> u64 {
    SIGNALS.load(std::sync::atomic::Ordering::Relaxed)
}

fn note_signal() {
    SIGNALS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn initialize(
    memory: &mut GuestMemory,
    object: u32,
    kind: ObjectType,
    signal: i32,
) -> Result<(), MemoryFault> {
    memory.write_bytes(object, &[0; header::SIZE as usize])?;
    memory.write_u8(object + header::TYPE, kind.raw())?;
    memory.write_u32(object + header::SIGNAL_STATE, signal as u32)?;
    note_signal();
    memory.write_u32(object + header::WAIT_LIST, object + header::WAIT_LIST)?;
    memory.write_u32(object + header::WAIT_LIST + 4, object + header::WAIT_LIST)?;
    Ok(())
}

pub fn object_type(memory: &mut GuestMemory, object: u32) -> Result<ObjectType, MemoryFault> {
    Ok(ObjectType::from_raw(memory.read_u8(object + header::TYPE)?))
}

pub fn signal_state(memory: &mut GuestMemory, object: u32) -> Result<i32, MemoryFault> {
    Ok(memory.read_u32(object + header::SIGNAL_STATE)? as i32)
}

pub fn set_signal_state(
    memory: &mut GuestMemory,
    object: u32,
    value: i32,
) -> Result<(), MemoryFault> {
    note_signal();
    memory.write_u32(object + header::SIGNAL_STATE, value as u32)
}

/// Whether a wait by `thread` (KTHREAD address) on `object` would be satisfied now.
pub fn is_signaled(
    memory: &mut GuestMemory,
    object: u32,
    thread: u32,
) -> Result<bool, MemoryFault> {
    let signal = signal_state(memory, object)?;
    Ok(match object_type(memory, object)? {
        // A mutant its owner already holds can be taken again (recursion)
        ObjectType::Mutant => signal > 0 || memory.read_u32(object + MUTANT_OWNER)? == thread,
        _ => signal > 0,
    })
}

/// Applies the side effect of a satisfied wait: synchronization objects reset, semaphores count
/// down, mutants become owned.
pub fn acquire(memory: &mut GuestMemory, object: u32, thread: u32) -> Result<(), MemoryFault> {
    let signal = signal_state(memory, object)?;
    match object_type(memory, object)? {
        ObjectType::SynchronizationEvent | ObjectType::SynchronizationTimer => {
            set_signal_state(memory, object, 0)
        }
        ObjectType::Semaphore => set_signal_state(memory, object, signal - 1),
        ObjectType::Mutant => {
            set_signal_state(memory, object, signal - 1)?;
            memory.write_u32(object + MUTANT_OWNER, thread)
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OBJECT: u32 = 0xA000_1000;
    const THREAD: u32 = 0xA000_2000;

    #[test]
    fn synchronization_events_reset_on_acquire() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, OBJECT, ObjectType::SynchronizationEvent, 1).unwrap();
        assert!(is_signaled(&mut memory, OBJECT, THREAD).unwrap());
        acquire(&mut memory, OBJECT, THREAD).unwrap();
        assert!(!is_signaled(&mut memory, OBJECT, THREAD).unwrap());
    }

    #[test]
    fn notification_events_stay_signaled() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, OBJECT, ObjectType::NotificationEvent, 1).unwrap();
        acquire(&mut memory, OBJECT, THREAD).unwrap();
        assert!(is_signaled(&mut memory, OBJECT, THREAD).unwrap());
    }

    #[test]
    fn mutants_are_recursive_for_their_owner() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, OBJECT, ObjectType::Mutant, 1).unwrap();
        acquire(&mut memory, OBJECT, THREAD).unwrap();
        assert!(is_signaled(&mut memory, OBJECT, THREAD).unwrap());
        assert!(!is_signaled(&mut memory, OBJECT, THREAD + 0x100).unwrap());
    }
}
