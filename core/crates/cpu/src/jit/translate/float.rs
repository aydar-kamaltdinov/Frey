// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Scalar floating point → AArch64 FP (double registers).
//!
//! Semantics are the interpreter's (`interpreter::float`), checked by differential tests: host
//! doubles, single-precision results rounded from the double result, no FPSCR exception or
//! FPRF bits. A NaN operand gives the first NaN in frA, frB, frC order, quieted; ARM orders
//! NaNs otherwise (signaling first, an FMADD's addend first), so the result is overridden
//! from the lowest-priority operand up. Record forms stay with the interpreter.
//!
//! In pure scalar float blocks (`FloatMode::Scalar`), AArch64 `FPCR.RMode` tracks
//! `FPSCR[RN]` directly so all scalar float ops execute natively in hardware for all 4 rounding
//! modes (Far Cry 3 runs whole threads rounding toward zero, including Bink video IDCT). Mixed
//! scalar+VMX blocks keep `FPCR.RMode = 0` for VMX and fall back to the interpreter when
//! `FPSCR[RN] != 0`.

use super::{arm64, host, nibble_field_mask, Emitter};
use crate::interpreter::float::fpscr::RN_MASK;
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

pub(super) fn fpscr() -> u32 {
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

/// Whether the instruction's result depends on the rounding mode FPSCR[RN]: arithmetic,
/// square roots, rounding to single, conversions from integers and fctid (the `z` forms
/// truncate whatever the mode)
fn rounds_by_mode(mnemonic: &str) -> bool {
    arithmetic(mnemonic).is_some()
        || matches!(
            mnemonic,
            "fnmadd"
                | "fnmadds"
                | "fnmsub"
                | "fnmsubs"
                | "fsqrt"
                | "fsqrts"
                | "frsp"
                | "fcfid"
                | "fctid"
        )
}

/// Whether a scalar floating-point mnemonic reads or updates `FPCR[24:22]` (`FZ` / `RMode`) or
/// `FPSCR` modes. Pure 64-bit bit moves (`lfd*`, `stfd*`, `stfiwx`, `fmr`, `fneg`, `fabs`, `mffs`)
/// never execute host FP conversions, comparisons, or arithmetic and can run under any `FPCR`.
pub(super) fn uses_scalar_fpcr(mnemonic: &str) -> bool {
    if matches!(
        mnemonic,
        "lfd"
            | "lfdu"
            | "lfdx"
            | "stfd"
            | "stfdu"
            | "stfdx"
            | "stfiwx"
            | "fmr"
            | "fneg"
            | "fabs"
            | "fnabs"
            | "mffs"
    ) {
        return false;
    }
    ["f", "lf", "stf", "mtfs", "mcrfs"]
        .iter()
        .any(|prefix| mnemonic.starts_with(prefix))
}

impl Emitter<'_> {
    /// Translates a scalar floating-point instruction (not record forms); false when it is not
    /// one translated natively. Under `FloatMode::Scalar`, `FPCR.RMode` already reflects
    /// `FPSCR[RN]` so every rounding instruction runs natively; in mixed blocks (`Default`),
    /// rounding instructions guard `RN == 0` and fall back to the interpreter otherwise.
    pub(super) fn scalar_float(
        &mut self,
        handler: u64,
        mnemonic: &str,
        word: u32,
        pc: u32,
        index: usize,
    ) -> bool {
        if self.float_mode == super::FloatMode::Scalar || !rounds_by_mode(mnemonic) || self.in_stub
        {
            return self.scalar_float_natively(mnemonic, word);
        }
        use host::*;
        let entry = self.slow_entry();
        let join = self.asm.label();
        self.emit(arm64::ldr_w(A, STATE, fpscr()));
        self.emit(arm64::ubfx(false, A, A, 0, RN_MASK.count_ones()));
        self.asm.compare_zero_to(A, false, true, entry);
        let native = self.scalar_float_natively(mnemonic, word);
        debug_assert!(native, "{mnemonic} rounds by mode but is not translated");
        self.bind_join(join);
        self.push_handler_slow(entry, join, handler, word, pc, index, Vec::new(), None);
        true
    }

    /// RESULT = `operand` quieted when it is a NaN (clobbers A, B; preserves `operand`).
    fn float_nan_override(&mut self, operand: Reg) {
        use host::*;
        let skip = self.begin_conditional();
        self.emit(arm64::fcmp(operand, operand));
        self.asm.b_cond_to(cond::VC, skip);
        self.emit(arm64::fmov_double_to_general(A, operand));
        self.asm.load_constant(true, B, QUIET_NAN);
        self.emit(arm64::logic_reg(true, arm64::Logic::Orr, false, A, A, B));
        self.emit(arm64::fmov_general_to_double(RESULT, A));
        self.end_conditional(skip);
    }

    /// The NaN rules for RESULT of an operation on `operands` (lowest priority first): only
    /// when RESULT is a NaN (a NaN operand always gives one) is it worked out which operand's
    /// NaN it must be; a number result goes straight on, knowing what it knew.
    fn float_nan_priority(&mut self, operands: &[Reg]) {
        use host::*;
        let done = self.begin_conditional();
        self.emit(arm64::fcmp(RESULT, RESULT));
        self.asm.b_cond_to(cond::VC, done);
        let known = self.asm.snapshot();
        for &operand in operands {
            self.float_nan_override(operand);
        }
        self.end_conditional(done);
        // Both ways in: the NaN path changed only RESULT and the scratch A, B
        self.asm
            .restore(known, &[(true, RESULT), (false, A), (false, B)]);
    }

    /// Rounds RESULT to single precision and back
    fn round_single(&mut self) {
        self.emit(arm64::fcvt_double_to_single(RESULT, RESULT));
        self.emit(arm64::fcvt_single_to_double(RESULT, RESULT));
    }

    /// Translates a scalar floating-point instruction natively, rounding to nearest (not record
    /// forms); false when it is not one of those.
    fn scalar_float_natively(&mut self, mnemonic: &str, word: u32) -> bool {
        use host::*;
        if let Some((operation, single)) = arithmetic(mnemonic) {
            match operation {
                Arithmetic::Binary(op) => {
                    // Multiplies take frA and frC
                    let second = if op == fp::FMUL { rc(word) } else { rb(word) };
                    let a = self.src_fpr(ra(word), FIRST);
                    let b = self.src_fpr(second, SECOND);
                    self.emit(arm64::fp3(op, RESULT, a, b));
                    self.float_nan_priority(&[b, a]);
                }
                Arithmetic::MultiplyAdd => {
                    // frA × frC + frB; NaN priority frA, frB, frC
                    let a = self.src_fpr(ra(word), FIRST);
                    let b = self.src_fpr(rb(word), SECOND);
                    let c = self.src_fpr(rc(word), THIRD);
                    self.emit(arm64::fmadd(RESULT, a, c, b));
                    self.float_nan_priority(&[c, b, a]);
                }
                Arithmetic::MultiplySubtract => {
                    // frA × frC - frB; NaN priority frA, frB, frC (frB itself, not negated)
                    let a = self.src_fpr(ra(word), FIRST);
                    let b = self.src_fpr(rb(word), SECOND);
                    let c = self.src_fpr(rc(word), THIRD);
                    self.emit(arm64::fnmsub(RESULT, a, c, b));
                    self.float_nan_priority(&[c, b, a]);
                }
            }
            if single {
                self.round_single();
            }
            let d = self.dst_fpr(rt(word), RESULT);
            self.move_fpr(d, RESULT);
            self.commit_fpr(d, rt(word));
            return true;
        }
        match mnemonic {
            "fsel" => {
                // frA >= 0 selects frC, otherwise frB (including unordered). GE is false
                // for FCMP's NaN flags; both signed zeroes compare equal. Select raw bits
                // so a chosen signaling NaN keeps its payload and is not quieted.
                let sel = self.src_fpr(ra(word), FIRST);
                let c_reg = self.src_fpr(rc(word), THIRD);
                let b_reg = self.src_fpr(rb(word), SECOND);
                self.emit(arm64::fmov_general_to_double(RESULT, arm64::ZR));
                self.emit(arm64::fcmp(sel, RESULT));
                self.emit(arm64::fmov_double_to_general(A, c_reg));
                self.emit(arm64::fmov_double_to_general(B, b_reg));
                self.emit(arm64::csel(true, A, A, B, cond::GE));
                let d = self.dst_fpr(rt(word), RESULT);
                self.emit(arm64::fmov_general_to_double(d, A));
                self.commit_fpr(d, rt(word));
            }
            "fnmadd" | "fnmadds" | "fnmsub" | "fnmsubs" => {
                // -(frA × frC ± frB) with NaN priority frA, frB, frC; a NaN result keeps its
                // sign (interpreter `negate_unless_nan`)
                let a = self.src_fpr(ra(word), FIRST);
                let b = self.src_fpr(rb(word), SECOND);
                let c = self.src_fpr(rc(word), THIRD);
                if mnemonic.starts_with("fnmsub") {
                    self.emit(arm64::fnmsub(RESULT, a, c, b));
                } else {
                    self.emit(arm64::fmadd(RESULT, a, c, b));
                }
                self.float_nan_priority(&[c, b, a]);
                let keep = self.begin_conditional();
                self.emit(arm64::fcmp(RESULT, RESULT));
                let known = self.asm.snapshot();
                self.asm.b_cond_to(cond::VS, keep);
                self.emit(arm64::fneg_d(RESULT, RESULT));
                self.end_conditional(keep);
                self.asm.restore(known, &[(true, RESULT)]);
                if mnemonic.ends_with('s') {
                    self.round_single();
                }
                let d = self.dst_fpr(rt(word), RESULT);
                self.move_fpr(d, RESULT);
                self.commit_fpr(d, rt(word));
            }
            "fsqrt" | "fsqrts" => {
                let b = self.src_fpr(rb(word), FIRST);
                if mnemonic == "fsqrts" {
                    self.emit(arm64::fsqrt_d(RESULT, b));
                    self.round_single();
                    let d = self.dst_fpr(rt(word), RESULT);
                    self.move_fpr(d, RESULT);
                    self.commit_fpr(d, rt(word));
                } else {
                    let d = self.dst_fpr(rt(word), RESULT);
                    self.emit(arm64::fsqrt_d(d, b));
                    self.commit_fpr(d, rt(word));
                }
            }
            "fmr" => {
                let b = self.src_fpr(rb(word), FIRST);
                let d = self.dst_fpr(rt(word), RESULT);
                self.move_fpr(d, b);
                self.commit_fpr(d, rt(word));
            }
            "fneg" | "fabs" | "fnabs" => {
                let b = self.src_fpr(rb(word), FIRST);
                self.emit(arm64::fmov_double_to_general(A, b));
                self.asm.load_constant(true, B, 1 << 63);
                let op = match mnemonic {
                    "fneg" => arm64::Logic::Eor,
                    "fabs" => arm64::Logic::And,
                    _ => arm64::Logic::Orr,
                };
                self.emit(arm64::logic_reg(true, op, mnemonic == "fabs", A, A, B));
                let d = self.dst_fpr(rt(word), RESULT);
                self.emit(arm64::fmov_general_to_double(d, A));
                self.commit_fpr(d, rt(word));
            }
            "frsp" => {
                let b = self.src_fpr(rb(word), RESULT);
                self.emit(arm64::fcvt_double_to_single(RESULT, b));
                let d = self.dst_fpr(rt(word), RESULT);
                self.emit(arm64::fcvt_single_to_double(d, RESULT));
                self.commit_fpr(d, rt(word));
            }
            "fcfid" => {
                // The doubleword's bits as a signed integer
                let b = self.src_fpr(rb(word), FIRST);
                self.emit(arm64::fmov_double_to_general(A, b));
                let d = self.dst_fpr(rt(word), RESULT);
                self.emit(arm64::scvtf_double(d, A));
                self.commit_fpr(d, rt(word));
            }
            "fctiwz" => {
                // Truncated, saturated; NaN gives 0x80000000 (FCVTZS gives 0); the word
                // sign-extended into the register's bits (the interpreter's `to_word`)
                let b = self.src_fpr(rb(word), FIRST);
                self.emit(arm64::fcvtzs_word(A, b));
                self.asm.load_constant(false, B, WORD_NAN_RESULT);
                self.emit(arm64::fcmp(b, b));
                self.emit(arm64::csel(false, A, B, A, cond::VS));
                self.emit(arm64::sign_extend(A, A, 32));
                let d = self.dst_fpr(rt(word), RESULT);
                self.emit(arm64::fmov_general_to_double(d, A));
                self.commit_fpr(d, rt(word));
            }
            "fctid" | "fctidz" => {
                // Saturated; NaN gives the most negative doubleword (the host's conversion
                // gives 0). Under `FloatMode::Scalar`, FPCR.RMode tracks FPSCR[RN], so FRINTI +
                // FCVTZS rounds natively in all 4 modes; otherwise RN == 0 is guarded above and
                // FCVTNS rounds ties to even directly.
                let b = self.src_fpr(rb(word), FIRST);
                if mnemonic == "fctid" && self.float_mode == super::FloatMode::Scalar {
                    self.emit(arm64::frinti_double(RESULT, b));
                    self.emit(arm64::fcvtzs_doubleword(A, RESULT));
                } else if mnemonic == "fctid" {
                    self.emit(arm64::fcvtns_doubleword(A, b));
                } else {
                    self.emit(arm64::fcvtzs_doubleword(A, b));
                }
                self.asm.load_constant(true, B, DOUBLEWORD_NAN_RESULT);
                self.emit(arm64::fcmp(b, b));
                self.emit(arm64::csel(true, A, B, A, cond::VS));
                let d = self.dst_fpr(rt(word), RESULT);
                self.emit(arm64::fmov_general_to_double(d, A));
                self.commit_fpr(d, rt(word));
            }
            "mffs" => {
                self.emit(arm64::ldr_w(A, STATE, fpscr()));
                let d = self.dst_fpr(rt(word), RESULT);
                self.emit(arm64::fmov_general_to_double(d, A));
                self.commit_fpr(d, rt(word));
            }
            "mtfsf" => {
                let mask = nibble_field_mask((word >> 17) & 0xFF);
                let b = self.src_fpr(rb(word), FIRST);
                self.emit(arm64::fmov_double_to_general(A, b));
                if mask == u32::MAX {
                    self.emit(arm64::str_w(A, STATE, fpscr()));
                } else if mask != 0 {
                    self.emit(arm64::ldr_w(B, STATE, fpscr()));
                    self.asm.load_constant(false, C, mask as u64);
                    self.emit(arm64::logic_reg(false, arm64::Logic::And, false, A, A, C));
                    self.emit(arm64::logic_reg(false, arm64::Logic::And, true, B, B, C));
                    self.emit(arm64::logic_reg(false, arm64::Logic::Orr, false, A, B, A));
                    self.emit(arm64::str_w(A, STATE, fpscr()));
                }
                if self.float_mode == super::FloatMode::Scalar && mask & RN_MASK != 0 {
                    self.emit_fpcr_scalar_rounding();
                }
            }
            "fcmpu" | "fcmpo" => {
                // CR field and FPSCR[FPCC]: LT, GT, EQ, UN (8, 4, 2, 1)
                let a = self.src_fpr(ra(word), FIRST);
                let b = self.src_fpr(rb(word), SECOND);
                self.emit(arm64::fcmp(a, b));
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
