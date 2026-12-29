// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PowerPC condition register (Book I). CR bit i is host bit 31 - i.
//! Use W operations so a transfer to a 64-bit GPR always zero-extends.

use super::*;
use host::*;

impl Emitter<'_> {
    pub(super) fn compare(&mut self, mnemonic: &str, word: u32) {
        let flags = self.compare_flags(mnemonic, word);
        if mnemonic == "cmpli" && uimm16(word) == 0 {
            // Unsigned: only EQ (2) or GT (4). Preserve NZCV for a following bc.
            self.emit(arm64::cset(C, cond::NE));
            self.finish_compare(flags.field, flags.less);
        } else {
            self.compare_field(flags.field, flags.less);
        }
    }

    pub(super) fn compare_flags(&mut self, mnemonic: &str, word: u32) -> LiveCrFlags {
        let wide = word & COMPARE_DOUBLEWORD != 0;
        let a = self.src(ra(word), A);
        match mnemonic {
            "cmpli" => self.compare_immediate(wide, a, uimm16(word) as i64),
            "cmpi" => self.compare_immediate(wide, a, simm16(word) as i64),
            _ => {
                let b = self.src(rb(word), B);
                self.emit(arm64::cmp_reg(wide, a, b));
            }
        }
        let signed = matches!(mnemonic, "cmp" | "cmpi");
        LiveCrFlags {
            field: crfd(word),
            less: if signed { cond::LT } else { cond::LO },
        }
    }

    pub(super) fn compare_immediate(&mut self, wide: bool, a: Reg, value: i64) {
        match value {
            0..=4095 => self.emit(arm64::cmp_imm(wide, a, value as u32)),
            -4095..=-1 => self.emit(arm64::cmn_imm(wide, a, -value as u32)),
            _ => {
                let bits = if wide {
                    value as u64
                } else {
                    value as u32 as u64
                };
                let operand = self.constant_operand(wide, bits);
                self.emit(arm64::cmp_reg(wide, a, operand));
            }
        }
    }

    /// Record forms set CR0 from the signed low word in 32-bit mode.
    pub(super) fn record(&mut self, value: Reg) {
        self.emit(arm64::cmp_imm(false, value, 0));
        self.compare_field(0, cond::LT);
    }

    /// The low-word operation already set C for XER and N/Z for CR0.
    /// Signed overflow can set V, so test the result's sign with MI, not LT.
    pub(super) fn commit_carry(&mut self, d: Reg, target: usize, record: bool) {
        self.commit(d, target);
        self.emit(arm64::cset(D, cond::HS));
        self.emit(arm64::strb(D, STATE, XER_CA));
        if record {
            self.compare_field(0, cond::MI);
        }
    }

    pub(super) fn compare_field(&mut self, field: u32, less: u32) {
        // EQ maps to 0, GT to 1 and LT to 2 in Context::comparison.
        self.emit(arm64::cset(C, less));
        self.emit(arm64::cinc(false, C, C, cond::NE));
        self.finish_compare(field, less);
    }

    fn finish_compare(&mut self, field: u32, less: u32) {
        // CSET/CINC zero-extend the index. The load includes the guest SO
        // bit and leaves NZCV live for a branch on this field.
        self.emit(arm64::load_store_register(1, true, C, CONTEXT, C, false));
        self.set_cr_field(field, C);
        self.last_cr_flags = Some(LiveCrFlags { field, less });
    }

    pub(super) fn set_cr_field(&mut self, field: u32, value: Reg) {
        let cr = self.special_destination(CR_GUEST, D, true);
        self.emit(arm64::bfi(false, cr, value, (7 - field) * 4, 4));
        self.commit_special(CR_GUEST, cr);
    }

    pub(super) fn read_cr_fields(&mut self, target: usize, mask: u32) {
        let cr = self.src(CR_GUEST, A);
        let d = self.dst(target, A);
        if mask == u32::MAX {
            if d != cr {
                self.emit(arm64::logic_reg(false, Logic::Orr, false, d, ZR, cr));
            }
        } else {
            self.logic_constant(false, Logic::And, d, cr, mask as u64);
        }
        self.commit(d, target);
    }

    pub(super) fn write_cr_fields(&mut self, source: usize, mask: u32) {
        if mask == 0 {
            return;
        }
        let value = self.src(source, B);
        let cr = self.special_destination(CR_GUEST, A, mask != u32::MAX);
        let low = mask.trailing_zeros();
        let width = mask.count_ones();
        if width + low + mask.leading_zeros() == 32 {
            // A contiguous range needs no mask register. BFI takes the low bits.
            let bits = if low == 0 {
                value
            } else {
                self.emit(arm64::lsr(false, B, value, low));
                B
            };
            self.emit(arm64::bfi(false, cr, bits, low, width));
        } else {
            self.asm.load_constant(false, C, mask as u64);
            self.emit(arm64::logic_reg(false, Logic::And, true, cr, cr, C));
            self.emit(arm64::logic_reg(false, Logic::And, false, B, value, C));
            self.emit(arm64::logic_reg(false, Logic::Orr, false, cr, cr, B));
        }
        self.commit_special(CR_GUEST, cr);
    }

    pub(super) fn cr_logic(&mut self, mnemonic: &str, word: u32) {
        let (target, a, b) = (field(word, 21, 5), field(word, 16, 5), field(word, 11, 5));
        let cr = self.special_destination(CR_GUEST, A, true);
        self.emit(arm64::ubfx(false, B, cr, 31 - a, 1));
        self.emit(arm64::ubfx(false, C, cr, 31 - b, 1));
        let (op, invert_b, invert_result) = match mnemonic {
            "crand" => (Logic::And, false, false),
            "cror" => (Logic::Orr, false, false),
            "crxor" => (Logic::Eor, false, false),
            "crnand" => (Logic::And, false, true),
            "crnor" => (Logic::Orr, false, true),
            "creqv" => (Logic::Eor, true, false),
            "crandc" => (Logic::And, true, false),
            _ => (Logic::Orr, true, false),
        };
        self.emit(arm64::logic_reg(false, op, invert_b, B, B, C));
        if invert_result {
            self.emit(arm64::eor_one(B, B));
        }
        // BFI reads only bit zero, including after an inverted operand.
        self.emit(arm64::bfi(false, cr, B, 31 - target, 1));
        self.commit_special(CR_GUEST, cr);
    }
}
