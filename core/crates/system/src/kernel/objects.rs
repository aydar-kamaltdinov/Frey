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

use crate::{
    address_map::AddressMap,
    hle::status,
    memory::{map, GuestMemory},
};
use frey_gpu::fast_hash::FastSet;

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
pub const MUTANT_ABANDONED: u32 = 0x1C;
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

thread_local! {
    // Only the synchronous HLE handler bracketed by System::call_import
    // matters. Other workers signal their own waiters. An uncontended fast
    // call cannot wake anyone and must not trigger an unrelated slow scan.
    static SIGNALS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub fn signals() -> u64 {
    SIGNALS.get()
}

fn note_signal() {
    SIGNALS.set(SIGNALS.get().wrapping_add(1));
}

/// Writes a fresh header with an empty wait list pointing at itself.
pub fn initialize(
    memory: &mut GuestMemory,
    object: u32,
    kind: ObjectType,
    signal: i32,
) -> Result<(), MemoryFault> {
    if kind == ObjectType::Mutant {
        memory.write_bytes(object, &[0; MUTANT_SIZE as usize])?;
    } else {
        memory.write_bytes(object, &[0; header::SIZE as usize])?;
    }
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
    memory.write_u32(object + header::SIGNAL_STATE, value as u32)?;
    if value > 0 {
        note_signal();
    }
    Ok(())
}

/// One read of a wait target while holding the dispatcher lock. Both
/// the worker and the scheduler consume exactly the state they checked.
#[derive(Clone, Copy)]
pub(crate) struct Signal {
    object: u32,
    pub kind: ObjectType,
    pub value: i32,
}

impl Signal {
    pub fn read(memory: &mut GuestMemory, object: u32) -> Result<Self, MemoryFault> {
        Ok(Self {
            object,
            kind: object_type(memory, object)?,
            value: signal_state(memory, object)?,
        })
    }

    pub fn available(self, memory: &mut GuestMemory, thread: u32) -> Result<bool, MemoryFault> {
        Ok(self.value > 0
            || (self.kind == ObjectType::Mutant
                && memory.read_u32(self.object + MUTANT_OWNER)? == thread))
    }
}

pub fn is_signaled(
    memory: &mut GuestMemory,
    object: u32,
    thread: u32,
) -> Result<bool, MemoryFault> {
    Signal::read(memory, object)?.available(memory, thread)
}

/// Under the dispatcher lock shared by HLE and fast calls. Index owned mutants
/// by KTHREAD so exit need not scan handles (which can already be closed).
/// Keep the allocation across lock/unlock pairs until the thread exits.
#[derive(Default)]
pub struct Dispatcher {
    pub(crate) waiters: FastSet<u32>,
    owned: AddressMap<Vec<u32>>,
}

/// Ke* calls can name the same mutant through different physical windows.
fn mutant_key(object: u32) -> u32 {
    if object >= map::PHYSICAL_64K_BASE {
        map::PHYSICAL_64K_BASE | map::window_to_physical(object)
    } else {
        object
    }
}

impl Dispatcher {
    pub(crate) fn mutant_has_waiters(&self, object: u32) -> bool {
        if self.waiters.is_empty() || object < map::PHYSICAL_64K_BASE {
            return self.waiters.contains(&object);
        }
        let physical = map::window_to_physical(object);
        [
            map::PHYSICAL_64K_BASE,
            map::PHYSICAL_16M_BASE,
            map::PHYSICAL_4K_BASE,
        ]
        .into_iter()
        .any(|window| {
            self.waiters
                .contains(&map::physical_to_window(physical, window))
        })
    }

    /// Apply a satisfied wait. The first owner after abandonment receives
    /// STATUS_ABANDONED_WAIT_0 instead of STATUS_WAIT_0.
    pub(crate) fn acquire(
        &mut self,
        memory: &mut GuestMemory,
        object: u32,
        thread: u32,
    ) -> Result<u32, MemoryFault> {
        let signal = Signal::read(memory, object)?;
        self.acquire_signal(memory, signal, thread)
    }

    pub(crate) fn acquire_signal(
        &mut self,
        memory: &mut GuestMemory,
        signal: Signal,
        thread: u32,
    ) -> Result<u32, MemoryFault> {
        let Signal {
            object,
            kind,
            value,
        } = signal;
        match kind {
            ObjectType::SynchronizationEvent | ObjectType::SynchronizationTimer => {
                set_signal_state(memory, object, 0)?;
            }
            ObjectType::Semaphore => set_signal_state(memory, object, value - 1)?,
            ObjectType::Mutant => {
                // Recursion changes only the count.
                memory.write_u32(object + header::SIGNAL_STATE, (value - 1) as u32)?;
                if value > 0 {
                    memory.write_u32(object + MUTANT_OWNER, thread)?;
                    self.owned
                        .entry(thread)
                        .or_default()
                        .push(mutant_key(object));
                    if memory.read_u8(object + MUTANT_ABANDONED)? != 0 {
                        memory.write_u8(object + MUTANT_ABANDONED, 0)?;
                        return Ok(status::ABANDONED_WAIT_0);
                    }
                }
            }
            _ => {}
        }
        Ok(status::WAIT_0)
    }

    pub(crate) fn release_mutant(
        &mut self,
        memory: &mut GuestMemory,
        object: u32,
        thread: u32,
        abandon: bool,
    ) -> Result<Option<i32>, MemoryFault> {
        if memory.read_u32(object + MUTANT_OWNER)? != thread {
            return Ok(None);
        }
        let previous = signal_state(memory, object)?;
        if abandon || previous == 0 {
            self.unlock(memory, object, abandon)?;
            if let Some(owned) = self.owned.get_mut(&thread) {
                let key = mutant_key(object);
                if let Some(i) = owned.iter().rposition(|&m| m == key) {
                    owned.swap_remove(i);
                }
            }
        } else {
            memory.write_u32(object + header::SIGNAL_STATE, (previous + 1) as u32)?;
        }
        Ok(Some(previous))
    }

    fn unlock(
        &self,
        memory: &mut GuestMemory,
        object: u32,
        abandon: bool,
    ) -> Result<(), MemoryFault> {
        memory.write_u32(object + MUTANT_OWNER, 0)?;
        if abandon {
            memory.write_u8(object + MUTANT_ABANDONED, 1)?;
        }
        if self.mutant_has_waiters(object) {
            note_signal();
        }
        memory.write_u32(object + header::SIGNAL_STATE, 1)
    }

    /// Drop every level of ownership before the KTHREAD can be recycled.
    pub(crate) fn abandon_thread(
        &mut self,
        memory: &mut GuestMemory,
        thread: u32,
    ) -> Result<(), MemoryFault> {
        if let Some(owned) = self.owned.remove(&thread) {
            for object in owned {
                // KeWait accepts inline objects. Their guest storage may
                // already have been unmapped or reused for another object.
                if matches!(object_type(memory, object), Ok(ObjectType::Mutant))
                    && memory.read_u32(object + MUTANT_OWNER).ok() == Some(thread)
                {
                    self.unlock(memory, object, true)?;
                }
            }
        }
        Ok(())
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
        Dispatcher::default()
            .acquire(&mut memory, OBJECT, THREAD)
            .unwrap();
        assert!(!is_signaled(&mut memory, OBJECT, THREAD).unwrap());
    }

    #[test]
    fn notification_events_stay_signaled() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, OBJECT, ObjectType::NotificationEvent, 1).unwrap();
        Dispatcher::default()
            .acquire(&mut memory, OBJECT, THREAD)
            .unwrap();
        assert!(is_signaled(&mut memory, OBJECT, THREAD).unwrap());
    }

    #[test]
    fn a_mutant_can_be_released_through_another_physical_window() {
        let mut memory = GuestMemory::new();
        let mut dispatcher = Dispatcher::default();
        initialize(&mut memory, OBJECT, ObjectType::Mutant, 1).unwrap();
        dispatcher.acquire(&mut memory, OBJECT, THREAD).unwrap();
        dispatcher.waiters.insert(OBJECT);
        let alias = 0xE000_0000; // The 4 KiB window starts one page higher.
        assert!(dispatcher.mutant_has_waiters(alias));
        dispatcher
            .release_mutant(&mut memory, alias, THREAD, false)
            .unwrap();
        assert!(dispatcher.owned[&THREAD].is_empty());
        assert_eq!(signal_state(&mut memory, OBJECT).unwrap(), 1);
    }

    #[test]
    fn abandoning_mutants_skips_freed_and_reused_inline_objects() {
        let mut memory = GuestMemory::new();
        let mut dispatcher = Dispatcher::default();
        let freed = 0x1000;
        let live = OBJECT + 0x100;
        memory.map(freed, map::PAGE_SIZE).unwrap();
        for address in [freed, OBJECT, live] {
            initialize(&mut memory, address, ObjectType::Mutant, 1).unwrap();
            dispatcher.acquire(&mut memory, address, THREAD).unwrap();
        }
        memory.unmap(freed, map::PAGE_SIZE);
        initialize(&mut memory, OBJECT, ObjectType::SynchronizationEvent, 0).unwrap();
        dispatcher.abandon_thread(&mut memory, THREAD).unwrap();
        assert_eq!(signal_state(&mut memory, OBJECT).unwrap(), 0);
        assert_eq!(memory.read_u32(OBJECT + MUTANT_OWNER).unwrap(), THREAD);
        assert_eq!(memory.read_u8(OBJECT + MUTANT_ABANDONED).unwrap(), 0);
        assert_eq!(signal_state(&mut memory, live).unwrap(), 1);
        assert_eq!(memory.read_u8(live + MUTANT_ABANDONED).unwrap(), 1);
    }

    #[test]
    fn mutants_are_recursive_for_their_owner() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, OBJECT, ObjectType::Mutant, 1).unwrap();
        Dispatcher::default()
            .acquire(&mut memory, OBJECT, THREAD)
            .unwrap();
        assert!(is_signaled(&mut memory, OBJECT, THREAD).unwrap());
        assert!(!is_signaled(&mut memory, OBJECT, THREAD + 0x100).unwrap());
    }
}
