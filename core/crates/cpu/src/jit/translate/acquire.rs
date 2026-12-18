// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Which loads of a block must be seen before the loads after them (`deciding_loads`).
//!
//! A title checks a flag or an index another thread publishes, branches on it and reads the
//! data, with no barrier on the reading side: the console's in-order cores read the data after
//! the flag. ARM may take the data first, past the predicted branch. Shadow of Mordor's render
//! thread compared its command ring's write index, then called the function pointer a command
//! of the previous lap had left in the slot (1.0). Measured with the same four instructions on
//! an Apple M1: about one stale command in a thousand with LDR, none with LDAPR.

use super::{access, float_access, Decoded, BO_IGNORE_CONDITION, STACK_REGISTER};
use crate::isa::fields::{ra, rb, rt};

/// Instructions between a load and the compare that still pass the loaded value on (a bit
/// test, a sign extension, a move)
const MAX_STEPS: usize = 2;

/// BO and BI of a conditional branch
fn branch_operands(word: u32) -> (u32, u32) {
    ((word >> 21) & 31, (word >> 16) & 31)
}

/// For each instruction, whether it is an integer load whose value decides a conditional
/// branch of the block. An empty mask means no such loads. Loads through r1 are local.
pub(super) fn deciding_loads(instructions: &[(u32, Decoded)]) -> Vec<bool> {
    let mut deciding = None;
    for (index, (word, decoded)) in instructions.iter().enumerate() {
        if !matches!(decoded.mnemonic, "bc" | "bclr" | "bcctr") {
            continue;
        }
        let (bo, bi) = branch_operands(*word);
        if bo & BO_IGNORE_CONDITION == 0 {
            let mask = deciding.get_or_insert_with(|| vec![false; instructions.len()]);
            mark_compared(&instructions[..index], bi / 4, mask);
        }
    }
    deciding.unwrap_or_default()
}

/// Marks the loads behind the last compare that set CR field `field`
fn mark_compared(before: &[(u32, Decoded)], field: u32, deciding: &mut [bool]) {
    for (index, (word, decoded)) in before.iter().enumerate().rev() {
        let compared = (word >> 23) & 7 == field;
        let earlier = &before[..index];
        match decoded.mnemonic {
            "cmpi" | "cmpli" if compared => {
                return mark_source(earlier, ra(*word), MAX_STEPS, deciding);
            }
            "cmp" | "cmpl" if compared => {
                mark_source(earlier, ra(*word), MAX_STEPS, deciding);
                return mark_source(earlier, rb(*word), MAX_STEPS, deciding);
            }
            _ if field == 0 && records(*word, decoded.mnemonic) => {
                return mark_source(earlier, rt(*word), MAX_STEPS, deciding);
            }
            _ => {}
        }
    }
}

/// Whether a logical instruction compares its result with zero (Rc)
fn records(word: u32, mnemonic: &str) -> bool {
    matches!(mnemonic, "andi." | "andis.") || (word & 1 != 0 && passes_on(word, mnemonic))
}

/// Whether rA is made of rS alone
fn passes_on(word: u32, mnemonic: &str) -> bool {
    match mnemonic {
        "rlwinm" | "rldicl" | "rldicr" | "extsb" | "extsh" | "extsw" | "cntlzw" | "andi."
        | "andis." => true,
        "or" => rt(word) == rb(word),
        _ => false,
    }
}

/// Marks the load that gave `register` its value, at most `steps` instructions away from it
fn mark_source(before: &[(u32, Decoded)], register: usize, steps: usize, deciding: &mut [bool]) {
    for (index, (word, decoded)) in before.iter().enumerate().rev() {
        let mnemonic = decoded.mnemonic;
        if let Some(access) = access(mnemonic) {
            if !access.store && rt(*word) == register {
                deciding[index] = ra(*word) != STACK_REGISTER;
                return;
            }
            if access.update && ra(*word) == register {
                return;
            }
            continue;
        }
        if passes_on(*word, mnemonic) && ra(*word) == register {
            if steps > 0 {
                mark_source(&before[..index], rt(*word), steps - 1, deciding);
            }
            return;
        }
        if mnemonic.starts_with("cmp") || mnemonic.starts_with('b') {
            continue;
        }
        // FPRs and VRs share the register fields; their updates of rA aside
        if let Some(access) = float_access(mnemonic) {
            if access.update && ra(*word) == register {
                return;
            }
            continue;
        }
        if ["f", "v", "lv", "stv"]
            .iter()
            .any(|prefix| mnemonic.starts_with(prefix))
        {
            continue;
        }
        // Any other instruction naming it may have written it
        if rt(*word) == register || ra(*word) == register {
            return;
        }
    }
}
