// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Scalar floating point → AArch64 FP (double registers).
//!
//! Semantics are the interpreter's (`interpreter::float`), checked by differential tests: host
//! doubles, single-precision results rounded from the double result, no FPSCR exception or
//! FPRF bits. A NaN operand gives the first NaN in frA, frB, frC order, quieted; ARM orders
//! NaNs otherwise (signaling first, an FMADD's addend first), so the result is overridden
//! from the lowest-priority operand up. Record forms stay with the interpreter.

use super::{arm64, fpr, host, Emitter};
use crate::isa::fields::{crfd, ra, rb, rc, rt};
use crate::state::ThreadState;
use arm64::{cond, fp, Reg};
use std::mem::offset_of;

/// Host double registers (caller-saved, free between guest instructions)
const RESULT: Reg = 0;
const FIRST: Reg = 1;
const SECOND: Reg = 2;
const THIRD: Reg = 3;

/// Quiet bit of a double NaN
const QUIET_NAN: u64 = 1 << 51;
/// FPSCR[FPCC] (IBM bits 16-19)
const FPCC_SHIFT: u32 = 12;
/// fctiw of a NaN: the most negative word
const WORD_NAN_RESULT: u64 = 0x8000_0000;
/// What fctid and fctidz give for a NaN (the interpreter's `to_doubleword`)
const DOUBLEWORD_NAN_RESULT: u64 = 0x8000_0000_0000_0000;

fn fpscr() -> u32 {
    offset_of!(ThreadState, fpscr) as u32
}

/// An arithmetic instruction: the operation and its operands as (register, FPR) pairs in NaN
/// priority order, with whether the result is rounded to single
enum Arithmetic {
    Binary(u32),
    MultiplyAdd,
    MultiplySubtract,
}

fn arithmetic(mnemonic: &str) -> Option<(Arithmetic, bool)> {
    Some(match mnemonic {
        "fadd" => (Arithmetic::Binary(fp::FADD), false),
        "fsub" => (Arithmetic::Binary(fp::FSUB), false),
        "fmul" => (Arithmetic::Binary(fp::FMUL), false),
        "fadds" => (Arithmetic::Binary(fp::FADD), true),
        "fsubs" => (Arithmetic::Binary(fp::FSUB), true),
        "fmuls" => (Arithmetic::Binary(fp::FMUL), true),
        "fmadd" => (Arithmetic::MultiplyAdd, false),
        "fmadds" => (Arithmetic::MultiplyAdd, true),
        "fdiv" => (Arithmetic::Binary(fp::FDIV), false),
        "fdivs" => (Arithmetic::Binary(fp::FDIV), true),
        "fmsub" => (Arithmetic::MultiplySubtract, false),
        "fmsubs" => (Arithmetic::MultiplySubtract, true),
        _ => return None,
    })
}

impl Emitter<'_> {
    fn load_fpr(&mut self, host: Reg, register: usize) {
        self.emit(arm64::ldr_d(host, host::STATE, fpr(register)));
    }

    fn store_fpr(&mut self, host: Reg, register: usize) {
        self.emit(arm64::str_d(host, host::STATE, fpr(register)));
    }

    /// RESULT = `operand` quieted when it is a NaN (clobbers A).
    fn float_nan_override(&mut self, operand: Reg) {
        use host::*;
        let skip = self.asm.label();
        self.emit(arm64::fcmp(operand, operand));
        self.asm.b_cond_to(cond::VC, skip);
        self.emit(arm64::fmov_double_to_general(A, operand));
        self.asm.load_constant(true, B, QUIET_NAN);
        self.emit(arm64::logic_reg(true, arm64::Logic::Orr, false, A, A, B));
        self.emit(arm64::fmov_general_to_double(RESULT, A));
        self.asm.bind(skip);
    }

    /// The NaN rules for RESULT of an operation on `operands` (lowest priority first): only
    /// when RESULT is a NaN (a NaN operand always gives one) is it worked out which operand's
    /// NaN it must be; a number result goes straight on, knowing what it knew.
    fn float_nan_priority(&mut self, operands: &[Reg]) {
        use host::*;
        let done = self.asm.label();
        self.emit(arm64::fcmp(RESULT, RESULT));
        self.asm.b_cond_to(cond::VC, done);
        let known = self.asm.snapshot();
        for &operand in operands {
            self.float_nan_override(operand);
        }
        self.asm.bind(done);
        // Both ways in: the NaN path changed only RESULT and the scratch A, B
        self.asm
            .restore(known, &[(true, RESULT), (false, A), (false, B)]);
    }

    /// Rounds RESULT to single precision and back
    fn round_single(&mut self) {
        self.emit(arm64::fcvt_double_to_single(RESULT, RESULT));
        self.emit(arm64::fcvt_single_to_double(RESULT, RESULT));
    }

    /// Translates a scalar floating-point instruction natively (not record forms); false when
    /// it is not one of those.
    pub(super) fn scalar_float(&mut self, mnemonic: &str, word: u32) -> bool {
        use host::*;
        if let Some((operation, single)) = arithmetic(mnemonic) {
            match operation {
                Arithmetic::Binary(op) => {
                    // Multiplies take frA and frC
                    let second = if op == fp::FMUL { rc(word) } else { rb(word) };
                    self.load_fpr(FIRST, ra(word));
                    self.load_fpr(SECOND, second);
                    self.emit(arm64::fp3(op, RESULT, FIRST, SECOND));
                    self.float_nan_priority(&[SECOND, FIRST]);
                }
                Arithmetic::MultiplyAdd => {
                    // frA × frC + frB; NaN priority frA, frB, frC
                    self.load_fpr(FIRST, ra(word));
                    self.load_fpr(SECOND, rb(word));
                    self.load_fpr(THIRD, rc(word));
                    self.emit(arm64::fmadd(RESULT, FIRST, THIRD, SECOND));
                    self.float_nan_priority(&[THIRD, SECOND, FIRST]);
                }
                Arithmetic::MultiplySubtract => {
                    // frA × frC - frB; NaN priority frA, frB, frC (frB itself, not negated)
                    self.load_fpr(FIRST, ra(word));
                    self.load_fpr(SECOND, rb(word));
                    self.load_fpr(THIRD, rc(word));
                    self.emit(arm64::fnmsub(RESULT, FIRST, THIRD, SECOND));
                    self.float_nan_priority(&[THIRD, SECOND, FIRST]);
                }
            }
            if single {
                self.round_single();
            }
            self.store_fpr(RESULT, rt(word));
            return true;
        }
        match mnemonic {
            "fsel" => {
                // frA >= 0 selects frC, otherwise frB (including unordered). GE is false
                // for FCMP's NaN flags; both signed zeroes compare equal. Select raw bits
                // so a chosen signaling NaN keeps its payload and is not quieted.
                self.load_fpr(FIRST, ra(word));
                self.emit(arm64::fmov_general_to_double(SECOND, arm64::ZR));
                self.emit(arm64::fcmp(FIRST, SECOND));
                self.emit(arm64::ldr_x(A, STATE, fpr(rc(word))));
                self.emit(arm64::ldr_x(B, STATE, fpr(rb(word))));
                self.emit(arm64::csel(true, A, A, B, cond::GE));
                self.emit(arm64::str_x(A, STATE, fpr(rt(word))));
            }
            "fnmadd" | "fnmadds" | "fnmsub" | "fnmsubs" => {
                // -(frA × frC ± frB) with NaN priority frA, frB, frC; a NaN result keeps its
                // sign (interpreter `negate_unless_nan`)
                self.load_fpr(FIRST, ra(word));
                self.load_fpr(SECOND, rb(word));
                self.load_fpr(THIRD, rc(word));
                if mnemonic.starts_with("fnmsub") {
                    self.emit(arm64::fnmsub(RESULT, FIRST, THIRD, SECOND));
                } else {
                    self.emit(arm64::fmadd(RESULT, FIRST, THIRD, SECOND));
                }
                self.float_nan_priority(&[THIRD, SECOND, FIRST]);
                let keep = self.asm.label();
                self.emit(arm64::fcmp(RESULT, RESULT));
                self.asm.b_cond_to(cond::VS, keep);
                self.emit(arm64::fneg_d(RESULT, RESULT));
                self.asm.bind(keep);
                if mnemonic.ends_with('s') {
                    self.round_single();
                }
                self.store_fpr(RESULT, rt(word));
            }
            "fsqrt" | "fsqrts" => {
                self.load_fpr(FIRST, rb(word));
                self.emit(arm64::fsqrt_d(RESULT, FIRST));
                if mnemonic == "fsqrts" {
                    self.round_single();
                }
                self.store_fpr(RESULT, rt(word));
            }
            "fmr" => {
                self.emit(arm64::ldr_x(A, STATE, fpr(rb(word))));
                self.emit(arm64::str_x(A, STATE, fpr(rt(word))));
            }
            "fneg" | "fabs" => {
                self.emit(arm64::ldr_x(A, STATE, fpr(rb(word))));
                self.asm.load_constant(true, B, 1 << 63);
                let op = if mnemonic == "fneg" {
                    arm64::Logic::Eor
                } else {
                    arm64::Logic::And
                };
                self.emit(arm64::logic_reg(true, op, mnemonic == "fabs", A, A, B));
                self.emit(arm64::str_x(A, STATE, fpr(rt(word))));
            }
            "frsp" => {
                self.load_fpr(RESULT, rb(word));
                self.round_single();
                self.store_fpr(RESULT, rt(word));
            }
            "fcfid" => {
                // The doubleword's bits as a signed integer
                self.emit(arm64::ldr_x(A, STATE, fpr(rb(word))));
                self.emit(arm64::scvtf_double(RESULT, A));
                self.store_fpr(RESULT, rt(word));
            }
            "fctiwz" => {
                // Truncated, saturated; NaN gives 0x80000000 (FCVTZS gives 0); the word
                // zero-extended into the register's bits
                self.load_fpr(FIRST, rb(word));
                self.emit(arm64::fcvtzs_word(A, FIRST));
                self.asm.load_constant(false, B, WORD_NAN_RESULT);
                self.emit(arm64::fcmp(FIRST, FIRST));
                self.emit(arm64::csel(false, A, B, A, cond::VS));
                self.emit(arm64::str_x(A, STATE, fpr(rt(word))));
            }
            "fctid" | "fctidz" => {
                // Saturated; NaN gives the most negative doubleword (the host's conversion
                // gives 0). fctid rounds by FPSCR[RN]: translated code only runs with RN
                // round to nearest (`interpreted_mode`), ties to even as FCVTNS. Forza Horizon
                // 2 converts 2.3 million values a second this way
                self.load_fpr(FIRST, rb(word));
                self.emit(if mnemonic == "fctid" {
                    arm64::fcvtns_doubleword(A, FIRST)
                } else {
                    arm64::fcvtzs_doubleword(A, FIRST)
                });
                self.asm.load_constant(true, B, DOUBLEWORD_NAN_RESULT);
                self.emit(arm64::fcmp(FIRST, FIRST));
                self.emit(arm64::csel(true, A, B, A, cond::VS));
                self.emit(arm64::str_x(A, STATE, fpr(rt(word))));
            }
            "fcmpu" | "fcmpo" => {
                // CR field and FPSCR[FPCC]: LT, GT, EQ, UN (8, 4, 2, 1)
                self.load_fpr(FIRST, ra(word));
                self.load_fpr(SECOND, rb(word));
                self.emit(arm64::fcmp(FIRST, SECOND));
                self.emit(arm64::cset(C, cond::MI));
                self.emit(arm64::cset(E, cond::GT));
                self.emit(arm64::lsl(false, C, C, 3));
                self.emit(arm64::add_reg(false, C, C, E, 2));
                self.emit(arm64::cset(E, cond::EQ));
                self.emit(arm64::add_reg(false, C, C, E, 1));
                self.emit(arm64::cset(E, cond::VS));
                self.emit(arm64::add_reg(false, C, C, E, 0));
                self.emit(arm64::ldr_w(A, STATE, fpscr()));
                self.emit(arm64::bfi(false, A, C, FPCC_SHIFT, 4));
                self.emit(arm64::str_w(A, STATE, fpscr()));
                self.set_cr_field(crfd(word), C);
            }
            _ => return false,
        }
        true
    }
}
