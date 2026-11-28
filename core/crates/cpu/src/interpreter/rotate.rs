// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Rotate and shift instructions (PowerPC Book I v2.02, 3.3.12-3.3.13).
//!
//! The 32-bit rotates rotate the low word replicated in both halves, then mask with
//! MASK(mb + 32, me + 32): when mb > me the mask wraps and the replicated copy shows in the high
//! word, exactly as the book specifies.

use super::arithmetic::{mask64, replicate_word};
use super::{Core, ExecResult, Flow};
use crate::isa::fields::{bit31, mb5, mb6, me5, ra, rb, rt, sh5, sh6};
use crate::memory::Memory;

/// The 32-bit rotate masks start at IBM bit 32
const WORD_MASK_OFFSET: u32 = 32;
/// Shift amounts: 6 bits for word shifts (32-63 shift everything out), 7 for doubleword
const WORD_SHIFT_MASK: u64 = 0x3F;
const DOUBLEWORD_SHIFT_MASK: u64 = 0x7F;

impl<M: Memory> Core<'_, M> {
    fn write_ra(&mut self, word: u32, value: u64) -> ExecResult {
        self.set_gpr(ra(word), value);
        if bit31(word) {
            self.record(value);
        }
        Ok(Flow::Next)
    }
}

fn rotate_word(value: u64, amount: u32) -> u64 {
    replicate_word(value).rotate_left(amount)
}

fn word_mask(word: u32) -> u64 {
    mask64(mb5(word) + WORD_MASK_OFFSET, me5(word) + WORD_MASK_OFFSET)
}

pub fn rlwinm<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let rotated = rotate_word(core.gpr(rt(word)), sh5(word));
    core.write_ra(word, rotated & word_mask(word))
}

pub fn rlwnm<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let amount = (core.gpr(rb(word)) & 0x1F) as u32;
    let rotated = rotate_word(core.gpr(rt(word)), amount);
    core.write_ra(word, rotated & word_mask(word))
}

pub fn rlwimi<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let rotated = rotate_word(core.gpr(rt(word)), sh5(word));
    let mask = word_mask(word);
    let value = (rotated & mask) | (core.gpr(ra(word)) & !mask);
    core.write_ra(word, value)
}

pub fn rldicl<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let rotated = core.gpr(rt(word)).rotate_left(sh6(word));
    core.write_ra(word, rotated & mask64(mb6(word), 63))
}

/// rldicr: the 6-bit field holds ME
pub fn rldicr<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let rotated = core.gpr(rt(word)).rotate_left(sh6(word));
    core.write_ra(word, rotated & mask64(0, mb6(word)))
}

pub fn rldic<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let shift = sh6(word);
    let rotated = core.gpr(rt(word)).rotate_left(shift);
    core.write_ra(word, rotated & mask64(mb6(word), 63 - shift))
}

pub fn rldimi<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let shift = sh6(word);
    let rotated = core.gpr(rt(word)).rotate_left(shift);
    let mask = mask64(mb6(word), 63 - shift);
    let value = (rotated & mask) | (core.gpr(ra(word)) & !mask);
    core.write_ra(word, value)
}

pub fn rldcl<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let amount = (core.gpr(rb(word)) & 0x3F) as u32;
    let rotated = core.gpr(rt(word)).rotate_left(amount);
    core.write_ra(word, rotated & mask64(mb6(word), 63))
}

pub fn rldcr<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let amount = (core.gpr(rb(word)) & 0x3F) as u32;
    let rotated = core.gpr(rt(word)).rotate_left(amount);
    core.write_ra(word, rotated & mask64(0, mb6(word)))
}

pub fn slw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let amount = core.gpr(rb(word)) & WORD_SHIFT_MASK;
    let value = if amount >= 32 {
        0
    } else {
        ((core.gpr(rt(word)) as u32 as u64) << amount) & 0xFFFF_FFFF
    };
    core.write_ra(word, value)
}

pub fn srw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let amount = core.gpr(rb(word)) & WORD_SHIFT_MASK;
    let value = if amount >= 32 {
        0
    } else {
        (core.gpr(rt(word)) as u32 as u64) >> amount
    };
    core.write_ra(word, value)
}

/// Algebraic word shift: the result is sign-extended to 64 bits; CA is set when the source is
/// negative and any 1 bit was shifted out.
fn shift_right_algebraic_word<M: Memory>(core: &mut Core<M>, word: u32, amount: u64) -> ExecResult {
    let source = core.gpr(rt(word)) as i32;
    let (value, lost) = if amount >= 32 {
        (if source < 0 { -1i64 } else { 0 }, source != 0)
    } else {
        let lost_bits = (source as u32) & ((1u64 << amount) - 1) as u32;
        ((source >> amount) as i64, lost_bits != 0)
    };
    core.state.xer.ca = source < 0 && lost;
    core.write_ra(word, value as u64)
}

pub fn sraw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let amount = core.gpr(rb(word)) & WORD_SHIFT_MASK;
    shift_right_algebraic_word(core, word, amount)
}

pub fn srawi<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    shift_right_algebraic_word(core, word, sh5(word) as u64)
}

pub fn sld<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let amount = core.gpr(rb(word)) & DOUBLEWORD_SHIFT_MASK;
    let value = if amount >= 64 {
        0
    } else {
        core.gpr(rt(word)) << amount
    };
    core.write_ra(word, value)
}

pub fn srd<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let amount = core.gpr(rb(word)) & DOUBLEWORD_SHIFT_MASK;
    let value = if amount >= 64 {
        0
    } else {
        core.gpr(rt(word)) >> amount
    };
    core.write_ra(word, value)
}

fn shift_right_algebraic_doubleword<M: Memory>(
    core: &mut Core<M>,
    word: u32,
    amount: u64,
) -> ExecResult {
    let source = core.gpr(rt(word)) as i64;
    let (value, lost) = if amount >= 64 {
        (if source < 0 { -1 } else { 0 }, source != 0)
    } else {
        let lost_bits = (source as u64) & ((1u128 << amount) - 1) as u64;
        (source >> amount, lost_bits != 0)
    };
    core.state.xer.ca = source < 0 && lost;
    core.write_ra(word, value as u64)
}

pub fn srad<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let amount = core.gpr(rb(word)) & DOUBLEWORD_SHIFT_MASK;
    shift_right_algebraic_doubleword(core, word, amount)
}

pub fn sradi<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    shift_right_algebraic_doubleword(core, word, sh6(word) as u64)
}
