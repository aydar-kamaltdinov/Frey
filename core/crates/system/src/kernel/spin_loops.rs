// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Whether a loop where quanta keep ending does work or only polls.
//!
//! Repeated full quanta at a few PCs can mean either polling or a long calculation.
//! Look for writes and counted branches on the straight path around the end PC.
//! Calls, stack frame stores and failed reservations are common in polling helpers.
//! This is a scheduling hint; every candidate still gets another quantum.

use crate::memory::GuestMemory;
use frey_cpu::isa::{
    fields::{bd, bit30, bit31, bo, li, ra},
    Decoder, Group,
};

const SCAN_INSTRUCTIONS: u32 = 128;
const STACK_REGISTER: usize = 1;
const INSTRUCTION_BYTES: u32 = 4;
/// PowerPC Book I, BO[0] and BO[2] (IBM bit numbering).
const IGNORE_CONDITION: u32 = 16;
const IGNORE_COUNT: u32 = 4;

/// The worker holds the scheduler lock. Inspect RAM without requesting GPU readback.
pub fn loop_stores(memory: &GuestMemory, pc: u32) -> bool {
    let decoder = Decoder::new();
    let mut at = pc;
    let mut head = None;
    for _ in 0..SCAN_INSTRUCTIONS {
        let Some(word) = memory.peek_u32(at) else {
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
                if mnemonic.starts_with("st") && ra(word) != STACK_REGISTER =>
            {
                return true
            }
            Group::Cache if mnemonic.starts_with("dcbz") => return true,
            Group::Branch if matches!(mnemonic, "bc" | "bclr") && bo(word) & IGNORE_COUNT == 0 => {
                return true
            }
            Group::Branch if bit31(word) => {}
            // A helper may jump back across a different arm ending in b or blr.
            Group::Branch if head.is_some() => {
                if mnemonic == "b" || bo(word) & IGNORE_CONDITION != 0 {
                    return false;
                }
            }
            Group::Branch if mnemonic == "bc" && !bit30(word) && bd(word) > 0 => {}
            Group::Branch => {
                let delta = match mnemonic {
                    "b" => li(word),
                    "bc" => bd(word),
                    _ => return false,
                };
                if bit30(word) {
                    return true;
                }
                // Walk the missing prefix backwards, using the same instruction budget.
                let Some(target) = at.checked_add_signed(delta as i32) else {
                    return true;
                };
                head = Some(target);
                at = pc;
            }
            _ => {}
        }
        if let Some(target) = head {
            if at <= target {
                return false;
            }
            at -= INSTRUCTION_BYTES;
        } else {
            at = at.wrapping_add(INSTRUCTION_BYTES);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_cpu::memory::Memory;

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
        let memory = memory_with(&[
            0x151D_C071, // vsubfp128 v8,v61,v56
            0x10E0_58C7, // lvx128 v39,0,r11
            0x191C_3AC5, // vminfp128 v40,v28,v39
            0x1100_59C7, // stvx128 v40,0,r11
            0x4200_FFF0, // bdnz -16
        ]);
        assert!(loop_stores(&memory, BASE));
        assert!(loop_stores(&memory, BASE + 16));
    }

    #[test]
    fn every_cut_of_a_storing_or_counted_loop_is_work() {
        for body in [
            [0x9064_0000, 0x3863_0001, 0x4BFF_FFF8], // stw; addi; b -8
            [0x9064_0000, 0x3863_0001, 0x4082_FFF8], // stw; addi; bne -8
            [0x3863_0001, 0x3863_0001, 0x4200_FFF8], // addi; addi; bdnz -8
            [0x4200_000C, 0x3863_0001, 0x4BFF_FFF8], // bdnz +12; addi; b -8
        ] {
            let memory = memory_with(&body);
            for cut in 0..body.len() {
                assert!(
                    loop_stores(&memory, BASE + cut as u32 * 4),
                    "{body:08X?}, cut={cut}"
                );
            }
        }
    }

    #[test]
    fn a_helper_tail_after_an_exit_does_not_inherit_an_unrelated_store() {
        for exit in [0x4E80_0020, 0x4BFF_FFFC] {
            // blr or b -4
            let memory = memory_with(&[
                0x419A_000C, // beq +12
                0x9064_0000, // stw r3,0(r4)
                exit,
                0x8163_0000, // lwz r11,0(r3)
                0x4BFF_FFF0, // b -16
            ]);
            assert!(!loop_stores(&memory, BASE + 12));
        }
    }

    /// Waiting for a flag: load, compare, branch back; a call's frame stores to r1
    #[test]
    fn a_loop_only_loading_polls() {
        let memory = memory_with(&[
            0x9421_FF80, // stwu r1,-128(r1)
            0x8163_0000, // lwz r11,0(r3)
            0x2B0B_0000, // cmplwi cr6,r11,0
            0x419A_FFF4, // beq cr6,-12
            0x4E80_0020, // blr
        ]);
        for cut in 0..4 {
            assert!(!loop_stores(&memory, BASE + cut * 4));
        }
    }

    /// A spin lock's failing `stwcx.` takes nothing: still polling
    #[test]
    fn a_failing_reservation_loop_polls() {
        let memory = memory_with(&[
            0x7D60_1828, // lwarx r11,0,r3
            0x2C0B_0000, // cmpwi r11,0
            0x4082_FFF8, // bne -8
            0x7C80_192D, // stwcx. r4,0,r3
            0x4082_FFF0, // bne -16
        ]);
        assert!(!loop_stores(&memory, BASE));
    }
}
