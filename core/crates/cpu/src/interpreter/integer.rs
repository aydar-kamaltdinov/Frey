// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Fixed-point arithmetic, compare, logical and trap instructions (PowerPC Book I v2.02,
//! 3.3.8-3.3.13). Mode-dependent results (CA, OV, CR0) go through `arithmetic`.
//!
//! Undefined results (division by zero, the high word of 32-bit multiplies and divides) are
//! chosen once here and documented: the word quotient is zero-extended, a division with an
//! undefined quotient yields 0.

use super::arithmetic::add;
use super::{Core, ExecResult, Exit, Flow};
use crate::isa::fields::{bit21, bit31, crfd, ra, rb, rt, simm16, uimm16};
use crate::memory::Memory;
use crate::state::cr;

/// Compare L field (IBM bit 10): doubleword compare
const COMPARE_DOUBLEWORD: u32 = 1 << 21;

/// Trap TO bits
const TO_LT: u32 = 0b10000;
const TO_GT: u32 = 0b01000;
const TO_EQ: u32 = 0b00100;
const TO_LTU: u32 = 0b00010;
const TO_GTU: u32 = 0b00001;

/// Which operands an XO-form add takes, after `subf` is rewritten as `!ra + rb + 1`.
enum Addend {
    Register,
    Zero,
    AllOnes,
}

impl<M: Memory> Core<'_, M> {
    fn finish(&mut self, word: u32, value: u64) -> ExecResult {
        self.set_gpr(rt(word), value);
        if bit31(word) {
            self.record(value);
        }
        Ok(Flow::Next)
    }

    /// XO-form adds: `first + second + carry_in`, CA always or never set, OV when OE.
    fn add_form(
        &mut self,
        word: u32,
        negate_a: bool,
        second: Addend,
        carry_in: CarryIn,
        sets_carry: bool,
    ) -> ExecResult {
        let a = self.gpr(ra(word));
        let first = if negate_a { !a } else { a };
        let second = match second {
            Addend::Register => self.gpr(rb(word)),
            Addend::Zero => 0,
            Addend::AllOnes => u64::MAX,
        };
        let carry = match carry_in {
            CarryIn::Zero => false,
            CarryIn::One => true,
            CarryIn::Xer => self.state.xer.ca,
        };
        let sum = add(first, second, carry, self.state.sixty_four_bit());
        self.apply_sum(&sum, sets_carry, bit21(word));
        self.finish(word, sum.value)
    }

    fn compare(&mut self, word: u32, a: u64, b: u64, signed: bool) -> ExecResult {
        let doubleword = word & COMPARE_DOUBLEWORD != 0;
        let order = match (signed, doubleword) {
            (true, true) => (a as i64).cmp(&(b as i64)),
            (true, false) => (a as i32).cmp(&(b as i32)),
            (false, true) => a.cmp(&b),
            (false, false) => (a as u32).cmp(&(b as u32)),
        };
        let mut field = match order {
            std::cmp::Ordering::Less => cr::LT,
            std::cmp::Ordering::Greater => cr::GT,
            std::cmp::Ordering::Equal => cr::EQ,
        };
        if self.state.xer.so {
            field |= cr::SO;
        }
        self.state.set_cr_field(crfd(word), field);
        Ok(Flow::Next)
    }

    fn trap(&mut self, word: u32, a: i64, b: i64) -> ExecResult {
        let to = crate::isa::fields::field(word, 21, 5);
        let hit = (to & TO_LT != 0 && a < b)
            || (to & TO_GT != 0 && a > b)
            || (to & TO_EQ != 0 && a == b)
            || (to & TO_LTU != 0 && (a as u64) < (b as u64))
            || (to & TO_GTU != 0 && (a as u64) > (b as u64));
        if hit {
            Err(Exit::Trap { word })
        } else {
            Ok(Flow::Next)
        }
    }

    /// Logical X forms write RA from RS.
    fn logical(&mut self, word: u32, value: u64) -> ExecResult {
        self.set_gpr(ra(word), value);
        if bit31(word) {
            self.record(value);
        }
        Ok(Flow::Next)
    }
}

enum CarryIn {
    Zero,
    One,
    Xer,
}

// Immediate arithmetic

pub fn addi<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let value = core.gpr_or_zero(ra(word)).wrapping_add(simm16(word) as u64);
    core.set_gpr(rt(word), value);
    Ok(Flow::Next)
}

pub fn addis<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let value = core
        .gpr_or_zero(ra(word))
        .wrapping_add((simm16(word) << 16) as u64);
    core.set_gpr(rt(word), value);
    Ok(Flow::Next)
}

fn add_immediate_carrying<M: Memory>(core: &mut Core<M>, word: u32, record: bool) -> ExecResult {
    let sum = add(
        core.gpr(ra(word)),
        simm16(word) as u64,
        false,
        core.state.sixty_four_bit(),
    );
    core.state.xer.ca = sum.carry;
    core.set_gpr(rt(word), sum.value);
    if record {
        core.record(sum.value);
    }
    Ok(Flow::Next)
}

pub fn addic<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    add_immediate_carrying(core, word, false)
}

pub fn addic_record<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    add_immediate_carrying(core, word, true)
}

pub fn subfic<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let sum = add(
        !core.gpr(ra(word)),
        simm16(word) as u64,
        true,
        core.state.sixty_four_bit(),
    );
    core.state.xer.ca = sum.carry;
    core.set_gpr(rt(word), sum.value);
    Ok(Flow::Next)
}

pub fn mulli<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let value = (core.gpr(ra(word)) as i64).wrapping_mul(simm16(word));
    core.set_gpr(rt(word), value as u64);
    Ok(Flow::Next)
}

// XO-form arithmetic

pub fn add_<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.add_form(word, false, Addend::Register, CarryIn::Zero, false)
}

pub fn addc<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.add_form(word, false, Addend::Register, CarryIn::Zero, true)
}

pub fn adde<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.add_form(word, false, Addend::Register, CarryIn::Xer, true)
}

pub fn addme<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.add_form(word, false, Addend::AllOnes, CarryIn::Xer, true)
}

pub fn addze<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.add_form(word, false, Addend::Zero, CarryIn::Xer, true)
}

pub fn subf<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.add_form(word, true, Addend::Register, CarryIn::One, false)
}

pub fn subfc<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.add_form(word, true, Addend::Register, CarryIn::One, true)
}

pub fn subfe<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.add_form(word, true, Addend::Register, CarryIn::Xer, true)
}

pub fn subfme<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.add_form(word, true, Addend::AllOnes, CarryIn::Xer, true)
}

pub fn subfze<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.add_form(word, true, Addend::Zero, CarryIn::Xer, true)
}

pub fn neg<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.add_form(word, true, Addend::Zero, CarryIn::One, false)
}

pub fn mullw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let a = core.gpr(ra(word)) as i32 as i64;
    let b = core.gpr(rb(word)) as i32 as i64;
    let product = a * b;
    if bit21(word) {
        core.set_overflow(product != product as i32 as i64);
    }
    core.finish(word, product as u64)
}

pub fn mulld<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let a = core.gpr(ra(word)) as i64;
    let b = core.gpr(rb(word)) as i64;
    let (product, overflow) = a.overflowing_mul(b);
    if bit21(word) {
        core.set_overflow(overflow);
    }
    core.finish(word, product as u64)
}

pub fn mulhw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let a = core.gpr(ra(word)) as i32 as i64;
    let b = core.gpr(rb(word)) as i32 as i64;
    core.finish(word, ((a * b) >> 32) as i32 as i64 as u64)
}

pub fn mulhwu<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let a = core.gpr(ra(word)) as u32 as u64;
    let b = core.gpr(rb(word)) as u32 as u64;
    core.finish(word, (a * b) >> 32)
}

pub fn mulhd<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let a = core.gpr(ra(word)) as i64 as i128;
    let b = core.gpr(rb(word)) as i64 as i128;
    core.finish(word, ((a * b) >> 64) as u64)
}

pub fn mulhdu<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let a = core.gpr(ra(word)) as u128;
    let b = core.gpr(rb(word)) as u128;
    core.finish(word, ((a * b) >> 64) as u64)
}

pub fn divw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let a = core.gpr(ra(word)) as i32;
    let b = core.gpr(rb(word)) as i32;
    let quotient = a.checked_div(b);
    if bit21(word) {
        core.set_overflow(quotient.is_none());
    }
    core.finish(word, quotient.unwrap_or(0) as u32 as u64)
}

pub fn divwu<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let a = core.gpr(ra(word)) as u32;
    let b = core.gpr(rb(word)) as u32;
    let quotient = a.checked_div(b);
    if bit21(word) {
        core.set_overflow(quotient.is_none());
    }
    core.finish(word, quotient.unwrap_or(0) as u64)
}

pub fn divd<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let a = core.gpr(ra(word)) as i64;
    let b = core.gpr(rb(word)) as i64;
    let quotient = a.checked_div(b);
    if bit21(word) {
        core.set_overflow(quotient.is_none());
    }
    core.finish(word, quotient.unwrap_or(0) as u64)
}

pub fn divdu<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let a = core.gpr(ra(word));
    let b = core.gpr(rb(word));
    let quotient = a.checked_div(b);
    if bit21(word) {
        core.set_overflow(quotient.is_none());
    }
    core.finish(word, quotient.unwrap_or(0))
}

// Compare

pub fn cmpi<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.compare(word, core.gpr(ra(word)), simm16(word) as u64, true)
}

pub fn cmpli<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.compare(word, core.gpr(ra(word)), uimm16(word), false)
}

pub fn cmp<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.compare(word, core.gpr(ra(word)), core.gpr(rb(word)), true)
}

pub fn cmpl<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.compare(word, core.gpr(ra(word)), core.gpr(rb(word)), false)
}

// Trap

pub fn twi<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.trap(
        word,
        core.gpr(ra(word)) as i32 as i64,
        simm16(word) as i32 as i64,
    )
}

pub fn tdi<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.trap(word, core.gpr(ra(word)) as i64, simm16(word))
}

pub fn tw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.trap(
        word,
        core.gpr(ra(word)) as i32 as i64,
        core.gpr(rb(word)) as i32 as i64,
    )
}

pub fn td<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.trap(word, core.gpr(ra(word)) as i64, core.gpr(rb(word)) as i64)
}

// Logical, immediate (RA from RS; andi./andis. always record)

pub fn andi_record<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let value = core.gpr(rt(word)) & uimm16(word);
    core.set_gpr(ra(word), value);
    core.record(value);
    Ok(Flow::Next)
}

pub fn andis_record<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let value = core.gpr(rt(word)) & (uimm16(word) << 16);
    core.set_gpr(ra(word), value);
    core.record(value);
    Ok(Flow::Next)
}

fn logical_immediate<M: Memory>(
    core: &mut Core<M>,
    word: u32,
    operation: fn(u64, u64) -> u64,
    shift: u32,
) -> ExecResult {
    let value = operation(core.gpr(rt(word)), uimm16(word) << shift);
    core.set_gpr(ra(word), value);
    Ok(Flow::Next)
}

pub fn ori<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    logical_immediate(core, word, |a, b| a | b, 0)
}

pub fn oris<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    logical_immediate(core, word, |a, b| a | b, 16)
}

pub fn xori<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    logical_immediate(core, word, |a, b| a ^ b, 0)
}

pub fn xoris<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    logical_immediate(core, word, |a, b| a ^ b, 16)
}

// Logical, register

fn logical_register<M: Memory>(
    core: &mut Core<M>,
    word: u32,
    operation: fn(u64, u64) -> u64,
) -> ExecResult {
    let value = operation(core.gpr(rt(word)), core.gpr(rb(word)));
    core.logical(word, value)
}

pub fn and<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    logical_register(core, word, |s, b| s & b)
}

pub fn andc<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    logical_register(core, word, |s, b| s & !b)
}

/// `or r31,r31,r31` (Rc = 0): the spin-wait priority hint, see [`Exit::Yield`]
const YIELD_HINT: u32 = 0x7FFF_FB78;

pub fn or<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    if word == YIELD_HINT {
        return Err(super::Exit::Yield);
    }
    logical_register(core, word, |s, b| s | b)
}

pub fn orc<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    logical_register(core, word, |s, b| s | !b)
}

pub fn xor<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    logical_register(core, word, |s, b| s ^ b)
}

pub fn nand<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    logical_register(core, word, |s, b| !(s & b))
}

pub fn nor<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    logical_register(core, word, |s, b| !(s | b))
}

pub fn eqv<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    logical_register(core, word, |s, b| !(s ^ b))
}

fn unary<M: Memory>(core: &mut Core<M>, word: u32, operation: fn(u64) -> u64) -> ExecResult {
    let value = operation(core.gpr(rt(word)));
    core.logical(word, value)
}

pub fn extsb<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    unary(core, word, |s| s as i8 as i64 as u64)
}

pub fn extsh<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    unary(core, word, |s| s as i16 as i64 as u64)
}

pub fn extsw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    unary(core, word, |s| s as i32 as i64 as u64)
}

pub fn cntlzw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    unary(core, word, |s| (s as u32).leading_zeros() as u64)
}

pub fn cntlzd<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    unary(core, word, |s| s.leading_zeros() as u64)
}

/// Population count of each byte, into that byte.
pub fn popcntb<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    unary(core, word, |s| {
        let bytes = s.to_be_bytes().map(|byte| byte.count_ones() as u8);
        u64::from_be_bytes(bytes)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interpreter::arithmetic::compare_zero;

    #[test]
    fn compare_zero_includes_summary_overflow() {
        assert_eq!(compare_zero(-1, true), cr::LT | cr::SO);
        assert_eq!(compare_zero(0, false), cr::EQ);
    }
}
