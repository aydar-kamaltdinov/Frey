// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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
//! Workers enter and leave uncontended sections without the kernel's lock
//! (`system::fast_calls`): the lock count, changed atomically, decides who holds a section.
//! A thread that finds the section held by another thread counts itself in the lock count and
//! waits on the section's own header, a synchronization event the last leave signals while
//! threads wait; a guest trampoline loops "enter or wait" until it holds the section. Retrying every quantum instead (before) spent
//! Fable II's loading on 93 million failed enters a minute.

use std::sync::atomic::{AtomicU32, Ordering};

use frey_cpu::memory::{Memory, MemoryFault};

use super::super::{Call, Failure, Outcome};
use crate::kernel::objects;
use crate::kernel::scheduler::{Wait, WaitKind};
use crate::kernel::Kernel;
use crate::memory::GuestMemory;

const HEADER_SIZE: u32 = 0x10;
const SPIN_COUNT: u32 = 0x02;
pub(super) const LOCK_COUNT: u32 = 0x10;
pub(super) const RECURSION_COUNT: u32 = 0x14;
pub(super) const OWNING_THREAD: u32 = 0x18;
pub(super) const FREE: u32 = u32::MAX;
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

/// Adds `delta` to the lock count atomically: waiters change it while the owner runs.
fn add_lock_count(memory: &mut GuestMemory, section: u32, delta: u32) -> Result<(), MemoryFault> {
    let address = section + LOCK_COUNT;
    loop {
        let count = memory.read_u32(address)?;
        if memory.compare_exchange(address, 4, count as u64, count.wrapping_add(delta) as u64)? {
            return Ok(());
        }
    }
}

fn take_ownership(memory: &mut GuestMemory, section: u32, thread: u32) -> Result<(), MemoryFault> {
    memory.write_u32(section + RECURSION_COUNT, 1)?;
    memory.write_u32(section + OWNING_THREAD, thread)
}

/// Direct big-endian atomic view of `LockCount`, `RecursionCount`, and `OwningThread` when the
/// critical section lies inside one unflagged physical RAM page.
struct DirectSection<'a> {
    lock_count: &'a AtomicU32,
    recursion_count: &'a AtomicU32,
    owning_thread: &'a AtomicU32,
}

impl DirectSection<'_> {
    #[inline]
    fn with(
        memory: &GuestMemory,
        section: u32,
        access: impl FnOnce(DirectSection<'_>) -> bool,
    ) -> Option<bool> {
        memory.with_direct_ram_words(section + LOCK_COUNT, 3, |words| {
            access(DirectSection {
                lock_count: &words[0],
                recursion_count: &words[1],
                owning_thread: &words[2],
            })
        })
    }

    #[inline(always)]
    fn add_lock_count(&self, delta: u32) {
        loop {
            let count_be = self.lock_count.load(Ordering::Relaxed);
            let next_be = u32::from_be(count_be).wrapping_add(delta).to_be();
            if self
                .lock_count
                .compare_exchange_weak(count_be, next_be, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
        }
    }

    #[inline(always)]
    fn take_ownership(&self, thread_be: u32) {
        self.recursion_count.store(1u32.to_be(), Ordering::Relaxed);
        self.owning_thread.store(thread_be, Ordering::Release);
    }

    fn try_enter(self, thread: u32) -> bool {
        let thread_be = thread.to_be();
        if self.owning_thread.load(Ordering::Relaxed) == thread_be {
            self.add_lock_count(1);
            let recursion = u32::from_be(self.recursion_count.load(Ordering::Relaxed));
            self.recursion_count
                .store(recursion.wrapping_add(1).to_be(), Ordering::Relaxed);
            return true;
        }
        if self
            .lock_count
            .compare_exchange(FREE, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        self.take_ownership(thread_be);
        true
    }

    fn leave_uncontended(self) -> bool {
        let recursion = u32::from_be(self.recursion_count.load(Ordering::Relaxed));
        if recursion > 1 {
            self.recursion_count
                .store((recursion - 1).to_be(), Ordering::Relaxed);
            self.add_lock_count(FREE);
            return true;
        }
        let count_be = self.lock_count.load(Ordering::Acquire);
        if count_be == FREE {
            return true;
        }
        if count_be != 0 {
            return false;
        }
        let owner_be = self.owning_thread.load(Ordering::Relaxed);
        self.recursion_count.store(0, Ordering::Relaxed);
        self.owning_thread.store(0, Ordering::Relaxed);
        if self
            .lock_count
            .compare_exchange(0, FREE, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return true;
        }
        self.take_ownership(owner_be);
        false
    }
}

/// Takes the section for `thread`; false when it is held for another thread or handed to a
/// waiter. Safe beside other workers: the lock count decides, and only the owner sees its own
/// id in the owner field.
pub fn try_enter_section(
    memory: &mut GuestMemory,
    section: u32,
    thread: u32,
) -> Result<bool, MemoryFault> {
    if let Some(result) = DirectSection::with(memory, section, |direct| direct.try_enter(thread)) {
        return Ok(result);
    }
    if memory.read_u32(section + OWNING_THREAD)? == thread {
        add_lock_count(memory, section, 1)?;
        let recursion = memory.read_u32(section + RECURSION_COUNT)?;
        memory.write_u32(section + RECURSION_COUNT, recursion + 1)?;
        return Ok(true);
    }
    if !memory.compare_exchange(section + LOCK_COUNT, 4, FREE as u64, 0)? {
        return Ok(false);
    }
    take_ownership(memory, section, thread)?;
    Ok(true)
}

/// Leaves the section unless that needs the kernel: false (nothing done) when a waiter must be
/// woken. Only a new waiter can register during the last step, and those never take the
/// section by themselves (`enter_or_wait`), so ownership can be put back.
pub fn leave_section_uncontended(
    memory: &mut GuestMemory,
    section: u32,
) -> Result<bool, MemoryFault> {
    if let Some(result) = DirectSection::with(memory, section, |direct| direct.leave_uncontended())
    {
        return Ok(result);
    }
    let recursion = memory.read_u32(section + RECURSION_COUNT)?;
    if recursion > 1 {
        memory.write_u32(section + RECURSION_COUNT, recursion - 1)?;
        add_lock_count(memory, section, FREE)?;
        return Ok(true);
    }
    let count = memory.read_u32(section + LOCK_COUNT)?;
    if count == FREE {
        return Ok(true);
    }
    if count != 0 {
        return Ok(false);
    }
    let owner = memory.read_u32(section + OWNING_THREAD)?;
    memory.write_u32(section + RECURSION_COUNT, 0)?;
    memory.write_u32(section + OWNING_THREAD, 0)?;
    if memory.compare_exchange(section + LOCK_COUNT, 4, 0, FREE as u64)? {
        return Ok(true);
    }
    take_ownership(memory, section, owner)?;
    Ok(false)
}

/// Takes the section for the current thread; false when another thread owns it.
fn try_enter(call: &mut Call, section: u32) -> Result<bool, Failure> {
    let thread = call.current_thread();
    Ok(try_enter_section(call.memory, section, thread)?)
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
            let stub = super::sync::guest_stub(call, &ENTER_STUB, "critical section")?;
            call.kernel
                .internal_calls
                .insert(stub + 4 * ENTER_STUB_SC, enter_or_wait);
            call.kernel.critical_section_stub = stub;
        }
        return Ok(Outcome::TailCall {
            target: call.kernel.critical_section_stub,
            arguments: vec![section as u64],
        });
    }
    Ok(Outcome::Return(0))
}

/// Counts the thread as a waiter in the lock count (as NT); true when the section turned out
/// free and is the thread's instead.
fn register_waiter(
    memory: &mut GuestMemory,
    section: u32,
    thread: u32,
) -> Result<bool, MemoryFault> {
    let address = section + LOCK_COUNT;
    loop {
        let count = memory.read_u32(address)?;
        if memory.compare_exchange(address, 4, count as u64, count.wrapping_add(1) as u64)? {
            if count == FREE {
                take_ownership(memory, section, thread)?;
            }
            return Ok(count == FREE);
        }
    }
}

/// Internal call of the trampoline: 1 once the section (r3) is taken, else a wait on its header.
/// A section with waiters is handed over: the last leave keeps the lock count (nobody else can
/// take it) and signals the header; the woken waiter finds no owner and becomes it.
fn enter_or_wait(call: &mut Call) -> Result<Outcome, Failure> {
    let section = call.argument_u32(0);
    let thread = call.current_thread();
    let waiting = call
        .kernel
        .section_waiters
        .get(&section)
        .is_some_and(|waiters| waiters.contains(&thread));
    if waiting {
        if call.memory.read_u32(section + OWNING_THREAD)? == 0 {
            take_ownership(call.memory, section, thread)?;
            add_lock_count(call.memory, section, FREE)?;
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
    } else {
        if try_enter(call, section)? || register_waiter(call.memory, section, thread)? {
            return Ok(Outcome::Return(1));
        }
        call.kernel
            .section_waiters
            .entry(section)
            .or_default()
            .insert(thread);
    }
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
    if leave_section_uncontended(call.memory, section)? {
        return Ok(Outcome::Return(0));
    }
    // Handed to a waiter: the lock count stays. The leaving thread ends its quantum: on the
    // console the waiter runs on another hardware thread at once
    call.memory.write_u32(section + RECURSION_COUNT, 0)?;
    call.memory.write_u32(section + OWNING_THREAD, 0)?;
    objects::set_signal_state(call.memory, section, 1)?;
    Ok(Outcome::Yield(0))
}

/// The sections threads wait for, with their words (header, lock count, recursion, owner):
/// tells a deadlock (an owner that waits too) from a lost wake or a section written over
pub(crate) fn waits_report(memory: &mut GuestMemory, kernel: &Kernel) -> Vec<String> {
    const WORDS: u32 = (OWNING_THREAD + 4) / 4;
    let thread_name = |kthread: u32| {
        let threads = &kernel.scheduler.threads;
        match threads
            .iter()
            .find(|thread| thread.block.kthread == kthread)
        {
            Some(thread) => format!("thread {}", thread.block.id),
            None => format!("no thread ({kthread:08X})"),
        }
    };
    let mut sections: Vec<_> = kernel.section_waiters.iter().collect();
    sections.sort_by_key(|(&section, _)| section);
    let mut lines = Vec::new();
    for (&section, waiters) in sections {
        let waiters: Vec<String> = waiters.iter().map(|&waiter| thread_name(waiter)).collect();
        let words: Vec<String> = (0..WORDS)
            .map(|word| match memory.read_u32(section + 4 * word) {
                Ok(value) => format!("{value:08X}"),
                Err(_) => "unmapped".into(),
            })
            .collect();
        let owner = memory.read_u32(section + OWNING_THREAD).unwrap_or(0);
        lines.push(format!(
            "critical section {section:08X}: {} waiting, owner {}, words {}",
            waiters.join(", "),
            thread_name(owner),
            words.join(" ")
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECTION: u32 = 0x1000;
    const COUNTER: u32 = 0x1040;
    const THREADS: u32 = 4;
    const ROUNDS: u32 = 20_000;

    fn memory() -> GuestMemory {
        let mut memory = GuestMemory::new();
        memory.map(0, 0x10000).unwrap();
        initialize_section(&mut memory, SECTION, 0).unwrap();
        memory
    }

    #[test]
    fn enters_recursively_and_frees_on_the_last_leave() {
        let mut memory = memory();
        assert!(try_enter_section(&mut memory, SECTION, 1).unwrap());
        assert!(try_enter_section(&mut memory, SECTION, 1).unwrap());
        assert!(!try_enter_section(&mut memory, SECTION, 2).unwrap());
        assert_eq!(memory.read_u32(SECTION + LOCK_COUNT).unwrap(), 1);
        assert!(leave_section_uncontended(&mut memory, SECTION).unwrap());
        assert!(!try_enter_section(&mut memory, SECTION, 2).unwrap());
        assert!(leave_section_uncontended(&mut memory, SECTION).unwrap());
        assert_eq!(memory.read_u32(SECTION + LOCK_COUNT).unwrap(), FREE);
        assert!(try_enter_section(&mut memory, SECTION, 2).unwrap());
    }

    #[test]
    fn a_waiter_keeps_the_last_leave_from_freeing_the_section() {
        let mut memory = memory();
        assert!(try_enter_section(&mut memory, SECTION, 1).unwrap());
        assert!(!register_waiter(&mut memory, SECTION, 2).unwrap());
        assert!(!leave_section_uncontended(&mut memory, SECTION).unwrap());
        assert_eq!(memory.read_u32(SECTION + OWNING_THREAD).unwrap(), 1);
        assert_eq!(memory.read_u32(SECTION + LOCK_COUNT).unwrap(), 1);
    }

    #[test]
    fn a_free_section_goes_to_the_thread_registering_as_waiter() {
        let mut memory = memory();
        assert!(register_waiter(&mut memory, SECTION, 2).unwrap());
        assert_eq!(memory.read_u32(SECTION + OWNING_THREAD).unwrap(), 2);
        assert_eq!(memory.read_u32(SECTION + LOCK_COUNT).unwrap(), 0);
    }

    #[test]
    fn threads_exclude_each_other() {
        let mut memory = memory();
        std::thread::scope(|scope| {
            for thread in 1..=THREADS {
                let mut view = memory.view();
                scope.spawn(move || {
                    for _ in 0..ROUNDS {
                        while !try_enter_section(&mut view, SECTION, thread).unwrap() {
                            std::hint::spin_loop();
                        }
                        let count = view.read_u32(COUNTER).unwrap();
                        view.write_u32(COUNTER, count + 1).unwrap();
                        assert!(leave_section_uncontended(&mut view, SECTION).unwrap());
                    }
                });
            }
        });
        assert_eq!(memory.read_u32(COUNTER).unwrap(), THREADS * ROUNDS);
    }
}
