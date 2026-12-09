// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Whether a loop where quanta keep ending does work or only polls.
//!
//! The scheduler backs off a thread whose full quanta end at one or two addresses
//! (`GuestThread::note_quantum_end`): polling memory that another thread or the GPU will change.
//! A long computing loop ends its quanta in the same places too: Far Cry 3's job workers spent
//! 32–42% of their time in that backoff inside a vector loop that stores its results. A loop
//! that stores to memory other than its stack makes progress; a poller only loads (a failing
//! `stwcx.` changes nothing, and calls in a polling loop store only to the stack).

use frey_cpu::isa::{Decoder, Group};
use frey_cpu::memory::Memory;

/// Instructions looked at from where a quantum ended: a loop body longer than this counts as
/// work (a poller is a few instructions)
const SCAN_INSTRUCTIONS: u32 = 128;
/// The stack pointer (`r1`), whose stores are frames, not results
const STACK_REGISTER: u32 = 1;
const INSTRUCTION_BYTES: u32 = 4;
/// Bits of the base register field (`rA`) and the link bit of a branch
const RA_SHIFT: u32 = 16;
const REGISTER_MASK: u32 = 0x1F;
const LINK_BIT: u32 = 1;
/// The signed word displacement of a conditional branch (`BD`, low two bits zero)
const BRANCH_DISPLACEMENT_MASK: u32 = 0xFFFC;

/// Whether the code from `pc` to the loop's end (a backward or unconditional branch, a return)
/// stores outside the stack; true too when the loop is longer than `SCAN_INSTRUCTIONS` or the
/// code cannot be read or decoded (not a poller the scheduler can recognize)
pub fn loop_stores(memory: &mut impl Memory, pc: u32) -> bool {
    let decoder = Decoder::new();
    for step in 0..SCAN_INSTRUCTIONS {
        let at = pc.wrapping_add(step * INSTRUCTION_BYTES);
        let Ok(word) = memory.read_u32(at) else {
            return true;
        };
        let Some(instruction) = decoder.decode(word) else {
            return true;
        };
        let mnemonic = instruction.opcode.mnemonic;
        match instruction.opcode.group {
            Group::Store
            | Group::FloatLoadStore
            | Group::VectorLoadStore
            | Group::Vector128LoadStore
                if mnemonic.starts_with("st") =>
            {
                if (word >> RA_SHIFT) & REGISTER_MASK != STACK_REGISTER {
                    return true;
                }
            }
            Group::Cache if mnemonic.starts_with("dcbz") => return true,
            Group::Branch if ends_loop(mnemonic, word) => return false,
            _ => {}
        }
    }
    true
}

/// Whether a branch ends a loop's straight run: unconditional, to the register, or backward (a
/// call returns, a forward conditional branch skips ahead inside the loop)
fn ends_loop(mnemonic: &str, word: u32) -> bool {
    if word & LINK_BIT != 0 {
        return false;
    }
    match mnemonic {
        "b" => true,
        "bc" => {
            let displacement = ((word & BRANCH_DISPLACEMENT_MASK) as u16 as i16) as i32;
            displacement <= 0
        }
        // bclr, bcctr: a return or a jump through a register
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u32 = 0x8200_0000;
    const SIZE_64K: u32 = 0x1_0000;

    fn memory_with(words: &[u32]) -> crate::memory::GuestMemory {
        let mut memory = crate::memory::GuestMemory::new();
        memory.map(BASE, SIZE_64K).unwrap();
        for (index, &word) in words.iter().enumerate() {
            memory.write_u32(BASE + 4 * index as u32, word).unwrap();
        }
        memory
    }

    /// Far Cry 3's job worker loop (83524564): vector math, then `stvx128` of the results and
    /// `bdnz` back: work
    #[test]
    fn a_loop_storing_results_does_work() {
        let mut memory = memory_with(&[
            0x151D_C071, // vsubfp128 v8,v61,v56
            0x10E0_58C7, // lvx128 v39,0,r11
            0x191C_3AC5, // vminfp128 v40,v28,v39
            0x1100_59C7, // stvx128 v40,0,r11
            0x4200_FFF0, // bdnz -16
        ]);
        assert!(loop_stores(&mut memory, BASE));
    }

    /// Waiting for a flag: load, compare, branch back; a call's frame stores to r1
    #[test]
    fn a_loop_only_loading_polls() {
        let mut memory = memory_with(&[
            0x9421_FF80, // stwu r1,-128(r1)
            0x8163_0000, // lwz r11,0(r3)
            0x2B0B_0000, // cmplwi cr6,r11,0
            0x419A_FFF4, // beq cr6,-12
            0x4E80_0020, // blr
        ]);
        assert!(!loop_stores(&mut memory, BASE));
    }

    /// A spin lock's failing `stwcx.` takes nothing: still polling
    #[test]
    fn a_failing_reservation_loop_polls() {
        let mut memory = memory_with(&[
            0x7D60_1828, // lwarx r11,0,r3
            0x2C0B_0000, // cmpwi r11,0
            0x4082_FFF8, // bne -8
            0x7C80_192D, // stwcx. r4,0,r3
            0x4082_FFF0, // bne -16
        ]);
        assert!(!loop_stores(&mut memory, BASE));
    }
}
