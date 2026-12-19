// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PowerPC condition register (Book I). CR bit i is host bit 31 - i.
//! Use W operations so a transfer to a 64-bit GPR always zero-extends.

use super::*;
use host::*;

impl Emitter<'_> {
    pub(super) fn src_cr(&mut self, scratch: Reg) -> Reg {
        self.cached(CR_GUEST, true, false).unwrap_or_else(|| {
            self.emit(arm64::ldr_w(scratch, STATE, cr()));
            scratch
        })
    }

    fn cr_destination(&mut self, scratch: Reg, keep: bool) -> Reg {
        if self.caching() {
            return self.cached_for_write(CR_GUEST, keep);
        }
        if keep {
            self.emit(arm64::ldr_w(scratch, STATE, cr()));
        }
        scratch
    }

    fn commit_cr(&mut self, register: Reg) {
        if !self.caching() {
            self.emit(arm64::str_w(register, STATE, cr()));
        }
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
        // EQ maps to 0, GT to 1 and LT to 2. Shift the EQ field bit into place.
        self.emit(arm64::cset(C, less));
        self.emit(arm64::cinc(C, C, cond::NE));
        self.emit(arm64::movz(false, E, 2, 0));
        self.emit(arm64::lslv(true, C, E, C));
        self.emit(arm64::ldrb(E, STATE, XER_SO));
        self.emit(arm64::add_reg(false, C, C, E, 0));
        self.set_cr_field(field, C);
        self.last_cr_flags = Some(LiveCrFlags { field, less });
    }

    pub(super) fn set_cr_field(&mut self, field: u32, value: Reg) {
        let cr = self.cr_destination(D, true);
        self.emit(arm64::bfi(false, cr, value, (7 - field) * 4, 4));
        self.commit_cr(cr);
    }

    pub(super) fn read_cr_fields(&mut self, target: usize, mask: u32) {
        let cr = self.src_cr(A);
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
        let cr = self.cr_destination(A, mask != u32::MAX);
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
        self.commit_cr(cr);
    }

    pub(super) fn cr_logic(&mut self, mnemonic: &str, word: u32) {
        let (target, a, b) = (field(word, 21, 5), field(word, 16, 5), field(word, 11, 5));
        let cr = self.cr_destination(A, true);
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
        self.commit_cr(cr);
    }
}
