// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! RtlEnterCriticalSection, RtlTryEnterCriticalSection and RtlLeaveCriticalSection as guest
//! code, as the console's kernel has them: a free or own section is taken and given back with
//! a reserved load / conditional store on its lock count, without a kernel call. Only a
//! section another thread holds (enter) or one with waiters (leave) goes on to the `sc` of the
//! HLE implementation (`critical_section`), whose rules the routines follow step by step
//! (`try_enter_section`, `leave_section_uncontended`).
//!
//! Far Cry 3 made 29 of its 40 million kernel calls in two minutes to these three: each one
//! left the JIT's code, flushed the guest registers and went through the call dispatch.
//!
//! Each title thunk of the three is rewritten to jump to its routine (the thunk's 16 bytes
//! hold an absolute jump through CTR, as the console's thunks do); the routine's own `sc` is
//! bound to the same import. Registers used are volatile in the calling convention: r10-r12,
//! CR0, CTR (the thunk's jump).

use frey_cpu::memory::{Memory, MemoryFault};

use super::critical_section::{FREE, LOCK_COUNT, OWNING_THREAD, RECURSION_COUNT};
use crate::enhancements::powerpc::{Block, Condition, CR0};
use crate::kernel::layout::pcr;
use crate::memory::GuestMemory;
use crate::system_data::SystemData;

/// Argument and result register
const SECTION: u32 = 3;
/// The processor control region (`pcr`), whose word at `CURRENT_THREAD` is the KTHREAD
const PCR: u32 = 13;
/// Scratch registers (volatile): the lock count's address, the calling thread, a value
const COUNT_ADDRESS: u32 = 10;
const THREAD: u32 = 11;
const VALUE: u32 = 12;
/// The register the thunk jumps through, as the console's thunks
const THUNK_TARGET: u32 = 11;

/// The imports with a routine, in the order of `Routines`
const NAMES: [&str; 3] = [
    "RtlEnterCriticalSection",
    "RtlTryEnterCriticalSection",
    "RtlLeaveCriticalSection",
];

/// Where the routines start and where each one's kernel call (`sc`) sits
#[derive(Clone, Copy, Debug, Default)]
pub struct Routines {
    entries: [u32; 3],
    /// None for try-enter: it never calls the kernel
    calls: [Option<u32>; 3],
}

impl Routines {
    /// Writes the routines into a code page of their own
    pub fn install(memory: &mut GuestMemory, data: &mut SystemData) -> Result<Self, MemoryFault> {
        let blocks = [enter(false), enter(true), leave()];
        let size: u32 = blocks.iter().map(|(words, _)| 4 * words.len() as u32).sum();
        let base = data.allocate_code(memory, size)?;
        let mut address = base;
        let mut entries = [0; 3];
        let mut calls = [None; 3];
        for (index, (words, call)) in blocks.iter().enumerate() {
            entries[index] = address;
            calls[index] = call.map(|call| address + 4 * call as u32);
            for word in words {
                memory.write_u32(address, *word)?;
                address += 4;
            }
        }
        Ok(Self { entries, calls })
    }

    /// The routine of an xboxkrnl import, by name: its index
    fn index(library: &str, name: &str) -> Option<usize> {
        if !library.eq_ignore_ascii_case("xboxkrnl.exe") {
            return None;
        }
        NAMES.iter().position(|&known| known == name)
    }

    /// For a title thunk of one of the three: rewrites it into a jump to the routine. Gives
    /// whether it did, and the routine's `sc` address (none for try-enter), which must be
    /// bound to the same import.
    pub fn route_thunk(
        &self,
        memory: &mut GuestMemory,
        thunk: u32,
        library: &str,
        name: Option<&str>,
    ) -> Result<Option<Option<u32>>, MemoryFault> {
        let Some(index) = name.and_then(|name| Self::index(library, name)) else {
            return Ok(None);
        };
        let mut jump = Block::default();
        jump.load_immediate(THUNK_TARGET, self.entries[index]);
        jump.mtctr(THUNK_TARGET);
        jump.word(BCTR);
        for (offset, word) in jump.finish().into_iter().enumerate() {
            memory.write_u32(thunk + 4 * offset as u32, word)?;
        }
        Ok(Some(self.calls[index]))
    }
}

/// bctr: jump to CTR (the target's upper word, set by `lis`, is not part of the address)
const BCTR: u32 = 0x4E80_0420;

/// RtlEnterCriticalSection (`try_only`: RtlTryEnterCriticalSection), and the index of its
/// `sc`. Own section: one more lock count and recursion. Free (lock count -1): 0 stored by
/// the conditional store, then the owner and a recursion of 1. Held by another thread: enter
/// calls the kernel (which waits), try-enter returns 0.
fn enter(try_only: bool) -> (Vec<u32>, Option<usize>) {
    let entered = try_only as i16;
    let mut code = Block::default();
    code.lwz(THREAD, pcr::CURRENT_THREAD as i16, PCR);
    code.lwz(VALUE, OWNING_THREAD as i16, SECTION);
    code.addi(COUNT_ADDRESS, SECTION, LOCK_COUNT as i16);
    code.cmplw(CR0, VALUE, THREAD);
    code.branch_if(Condition::Equal, CR0, "own");
    code.label("take");
    code.lwarx(VALUE, COUNT_ADDRESS);
    code.cmpwi(CR0, VALUE, FREE as i32 as i16);
    code.branch_if(Condition::NotEqual, CR0, "held");
    code.addi(VALUE, 0, 0);
    code.stwcx(VALUE, COUNT_ADDRESS);
    code.branch_if(Condition::NotEqual, CR0, "take");
    code.addi(VALUE, 0, 1);
    code.stw(VALUE, RECURSION_COUNT as i16, SECTION);
    code.stw(THREAD, OWNING_THREAD as i16, SECTION);
    code.addi(SECTION, 0, entered);
    code.blr();
    code.label("own");
    code.lwarx(VALUE, COUNT_ADDRESS);
    code.addi(VALUE, VALUE, 1);
    code.stwcx(VALUE, COUNT_ADDRESS);
    code.branch_if(Condition::NotEqual, CR0, "own");
    code.lwz(VALUE, RECURSION_COUNT as i16, SECTION);
    code.addi(VALUE, VALUE, 1);
    code.stw(VALUE, RECURSION_COUNT as i16, SECTION);
    code.addi(SECTION, 0, entered);
    code.blr();
    code.label("held");
    if try_only {
        code.addi(SECTION, 0, 0);
        code.blr();
        return (code.finish(), None);
    }
    // r3 still holds the section: the kernel tries again and waits
    let call = code.len();
    code.sc();
    code.blr();
    (code.finish(), Some(call))
}

/// RtlLeaveCriticalSection and the index of its `sc`. Recursion above 1: one less recursion
/// and lock count. Last leave: a lock count of -1 already free is nothing to do; 0 (no
/// waiter) clears owner and recursion and stores -1 with the conditional store, putting them
/// back should a waiter have counted itself in meanwhile; waiters (or that) call the kernel,
/// which hands the section over.
fn leave() -> (Vec<u32>, Option<usize>) {
    let mut code = Block::default();
    code.lwz(VALUE, RECURSION_COUNT as i16, SECTION);
    code.addi(COUNT_ADDRESS, SECTION, LOCK_COUNT as i16);
    code.cmplwi(CR0, VALUE, 1);
    code.branch_if(Condition::NotGreater, CR0, "last");
    code.addi(VALUE, VALUE, -1);
    code.stw(VALUE, RECURSION_COUNT as i16, SECTION);
    code.label("less");
    code.lwarx(VALUE, COUNT_ADDRESS);
    code.addi(VALUE, VALUE, -1);
    code.stwcx(VALUE, COUNT_ADDRESS);
    code.branch_if(Condition::NotEqual, CR0, "less");
    code.addi(SECTION, 0, 0);
    code.blr();
    code.label("last");
    code.lwz(VALUE, LOCK_COUNT as i16, SECTION);
    code.cmpwi(CR0, VALUE, FREE as i32 as i16);
    code.branch_if(Condition::Equal, CR0, "done");
    code.cmpwi(CR0, VALUE, 0);
    code.branch_if(Condition::NotEqual, CR0, "kernel");
    code.lwz(THREAD, OWNING_THREAD as i16, SECTION);
    code.addi(VALUE, 0, 0);
    code.stw(VALUE, RECURSION_COUNT as i16, SECTION);
    code.stw(VALUE, OWNING_THREAD as i16, SECTION);
    code.label("free");
    code.lwarx(VALUE, COUNT_ADDRESS);
    code.cmpwi(CR0, VALUE, 0);
    code.branch_if(Condition::NotEqual, CR0, "restore");
    code.addi(VALUE, 0, FREE as i32 as i16);
    code.stwcx(VALUE, COUNT_ADDRESS);
    code.branch_if(Condition::NotEqual, CR0, "free");
    code.label("done");
    code.addi(SECTION, 0, 0);
    code.blr();
    code.label("restore");
    code.addi(VALUE, 0, 1);
    code.stw(VALUE, RECURSION_COUNT as i16, SECTION);
    code.stw(THREAD, OWNING_THREAD as i16, SECTION);
    code.label("kernel");
    let call = code.len();
    code.sc();
    code.blr();
    (code.finish(), Some(call))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::xboxkrnl::critical_section::{
        initialize_section, leave_section_uncontended, try_enter_section,
    };
    use frey_cpu::interpreter::{Exit, Interpreter};
    use frey_cpu::state::ThreadState;

    const SECTION: u32 = 0x1000;
    /// Processor control regions of the two threads, and their KTHREADs
    const PCRS: [u32; 2] = [0x2000, 0x3000];
    const THREADS: [u32; 2] = [0x0004_1110, 0x0004_2220];
    const RETURN: u32 = 0x4000;

    #[derive(Debug, PartialEq)]
    enum Ended {
        Returned(u64),
        KernelCall { site: u32 },
    }

    fn run(memory: &mut GuestMemory, entry: u32, thread: usize) -> Ended {
        let mut state = ThreadState::default();
        state.gpr[3] = SECTION as u64;
        state.gpr[13] = PCRS[thread] as u64;
        state.lr = RETURN as u64;
        state.pc = entry;
        let mut cpu = Interpreter::new();
        for _ in 0..200 {
            if state.pc == RETURN {
                return Ended::Returned(state.gpr[3]);
            }
            match cpu.step(&mut state, memory) {
                None => {}
                Some(Exit::SystemCall { .. }) => {
                    assert_eq!(state.gpr[3], SECTION as u64, "the kernel gets the section");
                    return Ended::KernelCall { site: state.pc - 4 };
                }
                Some(exit) => panic!("routine stopped: {exit:?} at {:08x}", state.pc),
            }
        }
        panic!("routine did not return");
    }

    fn fields(memory: &mut GuestMemory) -> [u32; 3] {
        [LOCK_COUNT, RECURSION_COUNT, OWNING_THREAD]
            .map(|field| memory.read_u32(SECTION + field).unwrap())
    }

    /// Random enters, try-enters and leaves of two threads, with waiters counting themselves
    /// in as the kernel does: the routines leave the section as the HLE implementation does,
    /// and call the kernel exactly where it would have more to do.
    #[test]
    fn routines_follow_the_kernel_implementation() {
        let mut memory = GuestMemory::new();
        memory.map(0, 0x10000).unwrap();
        let mut data = SystemData::default();
        let routines = Routines::install(&mut memory, &mut data).unwrap();
        let mut kernel = GuestMemory::new();
        kernel.map(0, 0x10000).unwrap();
        for memory in [&mut memory, &mut kernel] {
            initialize_section(memory, SECTION, 0).unwrap();
            for (pcr, thread) in PCRS.iter().zip(THREADS) {
                memory.write_u32(pcr + pcr::CURRENT_THREAD, thread).unwrap();
            }
        }
        let mut seed = 0x5EC7_10A5u64;
        let mut next = |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        let mut kernel_calls = [0; 3];
        for step in 0..100_000 {
            let thread = next(2) as usize;
            // Leaves weigh as much as both enters, so the recursion stays low
            let operation = [0, 1, 2, 2, 3][next(5) as usize];
            let case = format!("step {step}: thread {thread}, operation {operation}");
            if operation == 3 {
                // A waiter counts itself in (register_waiter), only while the section is held
                let count = kernel.read_u32(SECTION + LOCK_COUNT).unwrap();
                if count != FREE && count < 64 {
                    for memory in [&mut memory, &mut kernel] {
                        memory.write_u32(SECTION + LOCK_COUNT, count + 1).unwrap();
                    }
                } else if count != FREE && count >= 64 {
                    // Waiters gone again: reset to the owner alone
                    let recursion = kernel.read_u32(SECTION + RECURSION_COUNT).unwrap();
                    for memory in [&mut memory, &mut kernel] {
                        memory
                            .write_u32(SECTION + LOCK_COUNT, recursion - 1)
                            .unwrap();
                    }
                }
                continue;
            }
            let owner = kernel.read_u32(SECTION + OWNING_THREAD).unwrap();
            if operation == 2 && owner != THREADS[thread] {
                // Only the owner leaves
                continue;
            }
            let ended = run(&mut memory, routines.entries[operation], thread);
            let expected = match operation {
                0 | 1 => {
                    let entered = try_enter_section(&mut kernel, SECTION, THREADS[thread]).unwrap();
                    match (operation, entered) {
                        (_, true) => Ended::Returned((operation == 1) as u64),
                        (0, false) => Ended::KernelCall {
                            site: routines.calls[0].unwrap(),
                        },
                        _ => Ended::Returned(0),
                    }
                }
                _ => {
                    if leave_section_uncontended(&mut kernel, SECTION).unwrap() {
                        Ended::Returned(0)
                    } else {
                        Ended::KernelCall {
                            site: routines.calls[2].unwrap(),
                        }
                    }
                }
            };
            assert_eq!(ended, expected, "{case}");
            assert_eq!(fields(&mut memory), fields(&mut kernel), "{case}");
            if let Ended::KernelCall { .. } = ended {
                kernel_calls[operation] += 1;
                if operation == 2 {
                    // The kernel hands the section to a waiter: model it as that waiter gone
                    // and the section free (both sides the same)
                    for memory in [&mut memory, &mut kernel] {
                        initialize_section(memory, SECTION, 0).unwrap();
                    }
                }
            }
        }
        assert!(
            kernel_calls[0] > 1000 && kernel_calls[2] > 30,
            "{kernel_calls:?}"
        );
    }

    /// A title thunk becomes a jump to the routine (16 bytes, the thunk's size), other imports
    /// are left alone
    #[test]
    fn thunks_jump_to_their_routine() {
        let mut memory = GuestMemory::new();
        memory.map(0, 0x10000).unwrap();
        let mut data = SystemData::default();
        let routines = Routines::install(&mut memory, &mut data).unwrap();
        const THUNK: u32 = 0x5000;
        let routed = routines
            .route_thunk(
                &mut memory,
                THUNK,
                "xboxkrnl.exe",
                Some("RtlLeaveCriticalSection"),
            )
            .unwrap();
        assert_eq!(routed, Some(routines.calls[2]));
        let mut state = ThreadState {
            pc: THUNK,
            ..Default::default()
        };
        let mut cpu = Interpreter::new();
        for _ in 0..4 {
            assert!(cpu.step(&mut state, &mut memory).is_none());
        }
        assert_eq!(state.pc, routines.entries[2]);
        assert_eq!(
            routines
                .route_thunk(&mut memory, THUNK, "xboxkrnl.exe", Some("NtSetEvent"))
                .unwrap(),
            None
        );
        assert_eq!(
            routines
                .route_thunk(
                    &mut memory,
                    THUNK,
                    "xam.xex",
                    Some("RtlEnterCriticalSection")
                )
                .unwrap(),
            None
        );
    }
}
