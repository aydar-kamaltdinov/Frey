// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Branches and condition register logic (PowerPC Book I v2.02, 2.4).
//!
//! BO bits (IBM 6-10, here as a 5-bit value): 0b10000 ignore the condition, 0b01000 the
//! condition value to branch on, 0b00100 do not decrement CTR, 0b00010 branch when CTR reaches
//! zero (else when not zero), 0b00001 prediction hint. In 32-bit mode the CTR test looks at the
//! low word.

use super::{Core, ExecResult, Flow};
use crate::isa::fields::{bd, bi, bit30, bit31, bo, crfd, crfs, field, li};
use crate::memory::Memory;

const BO_IGNORE_CONDITION: u32 = 0b10000;
const BO_CONDITION_VALUE: u32 = 0b01000;
const BO_KEEP_CTR: u32 = 0b00100;
const BO_CTR_ZERO: u32 = 0b00010;
/// Branch targets are word aligned
const TARGET_ALIGNMENT_MASK: u64 = !0x3;

impl<M: Memory> Core<'_, M> {
    /// Applies BO/BI: decrements CTR if asked and says whether the branch is taken.
    fn branch_condition(&mut self, word: u32, may_decrement: bool) -> bool {
        let bo = bo(word);
        let ctr_ok = if bo & BO_KEEP_CTR != 0 || !may_decrement {
            true
        } else {
            self.state.ctr = self.state.ctr.wrapping_sub(1);
            let counter = if self.state.sixty_four_bit() {
                self.state.ctr
            } else {
                self.state.ctr & 0xFFFF_FFFF
            };
            (counter == 0) == (bo & BO_CTR_ZERO != 0)
        };
        let condition_ok = bo & BO_IGNORE_CONDITION != 0
            || self.state.cr_bit(bi(word)) == (bo & BO_CONDITION_VALUE != 0);
        ctr_ok && condition_ok
    }

    fn link(&mut self, word: u32) {
        if bit31(word) {
            self.state.lr = self.next_pc() as u64;
        }
    }
}

pub fn b<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let displacement = li(word) as u32;
    let target = if bit30(word) {
        displacement
    } else {
        core.pc.wrapping_add(displacement)
    };
    core.link(word);
    Ok(Flow::Branch(target))
}

pub fn bc<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let taken = core.branch_condition(word, true);
    let displacement = bd(word) as u32;
    let target = if bit30(word) {
        displacement
    } else {
        core.pc.wrapping_add(displacement)
    };
    core.link(word);
    Ok(if taken {
        Flow::Branch(target)
    } else {
        Flow::Next
    })
}

pub fn bclr<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    // The target is the LR before this instruction links
    let target = (core.state.lr & TARGET_ALIGNMENT_MASK) as u32;
    let taken = core.branch_condition(word, true);
    core.link(word);
    Ok(if taken {
        Flow::Branch(target)
    } else {
        Flow::Next
    })
}

pub fn bcctr<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let target = (core.state.ctr & TARGET_ALIGNMENT_MASK) as u32;
    // bcctr with "decrement CTR" is an invalid form; CTR is never decremented
    let taken = core.branch_condition(word, false);
    core.link(word);
    Ok(if taken {
        Flow::Branch(target)
    } else {
        Flow::Next
    })
}

fn condition_register_logical<M: Memory>(
    core: &mut Core<M>,
    word: u32,
    operation: fn(bool, bool) -> bool,
) -> ExecResult {
    let a = core.state.cr_bit(field(word, 16, 5));
    let b = core.state.cr_bit(field(word, 11, 5));
    core.state.set_cr_bit(field(word, 21, 5), operation(a, b));
    Ok(Flow::Next)
}

pub fn crand<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    condition_register_logical(core, word, |a, b| a & b)
}

pub fn cror<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    condition_register_logical(core, word, |a, b| a | b)
}

pub fn crxor<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    condition_register_logical(core, word, |a, b| a ^ b)
}

pub fn crnand<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    condition_register_logical(core, word, |a, b| !(a & b))
}

pub fn crnor<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    condition_register_logical(core, word, |a, b| !(a | b))
}

pub fn creqv<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    condition_register_logical(core, word, |a, b| a == b)
}

pub fn crandc<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    condition_register_logical(core, word, |a, b| a & !b)
}

pub fn crorc<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    condition_register_logical(core, word, |a, b| a | !b)
}

pub fn mcrf<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let value = core.state.cr_field(crfs(word));
    core.state.set_cr_field(crfd(word), value);
    Ok(Flow::Next)
}
