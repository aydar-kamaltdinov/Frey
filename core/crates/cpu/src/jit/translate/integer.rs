// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Integer arithmetic, shifts, rotations and logical operations.

use super::*;
use host::{A, B, C, D, E, STATE};

impl Emitter<'_> {
    pub(super) fn multiply(&mut self, mnemonic: &str, word: u32, rc: bool) {
        let a = self.src(ra(word), A);
        let b = self.src(rb(word), B);
        let d = self.dst(rt(word), A);
        match mnemonic {
            "mulld" => self.emit(arm64::mul(true, d, a, b)),
            "mullw" => self.emit(arm64::smull(d, a, b)),
            "mulhd" => self.emit(arm64::smulh(d, a, b)),
            "mulhdu" => self.emit(arm64::umulh(d, a, b)),
            // Extract the high word with the extension required by each form.
            "mulhw" => {
                self.emit(arm64::smull(d, a, b));
                self.emit(arm64::asr_x(d, d, 32));
            }
            "mulhwu" => {
                self.emit(arm64::umull(d, a, b));
                self.emit(arm64::lsr(true, d, d, 32));
            }
            _ => unreachable!(),
        }
        self.commit_recorded(d, rt(word), rc);
    }

    pub(super) fn divide(&mut self, mnemonic: &str, word: u32, rc: bool) {
        let wide = matches!(mnemonic, "divd" | "divdu");
        let signed = matches!(mnemonic, "divw" | "divd");
        let a = self.src(ra(word), A);
        let b = self.src(rb(word), B);
        let d = self.dst(rt(word), if signed { C } else { A });
        // Both ARM divides return zero for a zero divisor. W forms zero-extend the quotient.
        if signed {
            // The interpreter also returns zero for MIN / -1. CCMN sets Z only for that
            // pair, and SDIV preserves the flags even when d aliases an operand.
            self.asm
                .load_constant(wide, D, if wide { 1 << 63 } else { 1 << 31 });
            self.emit(arm64::cmp_reg(wide, a, D));
            self.emit(arm64::ccmn_imm(wide, b, 1, cond::EQ));
            self.emit(arm64::sdiv(wide, d, a, b));
            self.emit(arm64::csel(wide, d, ZR, d, cond::EQ));
        } else {
            self.emit(arm64::udiv(wide, d, a, b));
        }
        self.commit_recorded(d, rt(word), rc);
    }

    pub(super) fn shift_right_algebraic(&mut self, wide: bool, word: u32, rc: bool) {
        let mut source = self.src(rt(word), A);
        let mut count = self.src(rb(word), B);
        let d = self.dst(ra(word), A);
        if wide {
            // ARM masks the count to six bits. For 64..127 the result is all sign
            // bits and every source bit contributes to carry. Keep Z until the mask.
            self.emit(arm64::tst_w(count, 6, 1));
            self.asm.load_constant(true, E, 63);
            self.emit(arm64::csel(true, E, E, count, cond::NE));
            count = E;
        } else {
            // Sign extension also makes counts 32..63 fill the word with its sign.
            self.emit(arm64::sign_extend(C, source, 32));
            source = C;
        }
        self.asm.load_constant(true, D, u64::MAX);
        self.emit(arm64::lslv(true, D, D, count));
        if wide {
            self.emit(arm64::csel(true, D, ZR, D, cond::NE));
        }
        self.emit(arm64::logic_reg(true, Logic::And, true, D, source, D));
        // Write the destination last since it can alias either input.
        self.emit(arm64::asrv(d, source, count));
        self.finish_sra(d, D, ra(word), rc);
    }

    /// Set XER[CA] if a negative operand lost any set bits, then record CR0 if requested.
    fn finish_sra(&mut self, value: Reg, shifted_out: Reg, dst: usize, rc: bool) {
        self.emit(arm64::cmp_imm(true, shifted_out, 0));
        self.emit(arm64::lsr(true, D, value, 63));
        self.emit(arm64::csel(false, D, D, ZR, cond::NE));
        self.emit(arm64::strb(D, STATE, XER_CA));
        self.commit_recorded(value, dst, rc);
    }

    /// Copies the low word of `source` into both halves of `destination` (rlwinm / rlwimi / rlwnm).
    fn replicate_low_word(&mut self, destination: Reg, source: Reg) {
        self.emit(arm64::logic_reg(
            false,
            Logic::Orr,
            false,
            destination,
            ZR,
            source,
        ));
        self.emit(arm64::bfi(true, destination, destination, 32, 32));
    }

    pub(super) fn shift_doubleword_arithmetic_immediate(&mut self, word: u32, rc: bool) {
        // CA: a negative source lost 1 bits (interpreter
        // `shift_right_algebraic_doubleword`); E = the bits shifted out, at the top
        let amount = sh6(word);
        let s = self.src(rt(word), A);
        if amount == 0 {
            self.emit(arm64::mov(E, ZR));
        } else {
            self.emit(arm64::lsl(true, E, s, 64 - amount));
        }
        let d = self.dst(ra(word), A);
        self.emit(arm64::asr_x(d, s, amount));
        self.finish_sra(d, E, ra(word), rc);
    }

    pub(super) fn shift_word_arithmetic_immediate(&mut self, word: u32, rc: bool) {
        // SBFM shifts the low word and sign-extends the result in one step.
        let amount = sh5(word);
        let s = self.src(rt(word), A);
        let d = self.dst(ra(word), A);
        if amount == 0 {
            self.emit(arm64::strb(ZR, STATE, XER_CA));
        } else {
            self.emit(arm64::tst_w(s, 0, amount));
            self.emit(arm64::lsr(false, C, s, 31));
            self.emit(arm64::csel(false, C, C, ZR, cond::NE));
            self.emit(arm64::strb(C, STATE, XER_CA));
        }
        self.emit(arm64::sbfm(true, d, s, amount, 31));
        self.commit_recorded(d, ra(word), rc);
    }

    pub(super) fn multiply_immediate(&mut self, word: u32) {
        let a = self.src(ra(word), A);
        let d = self.dst(rt(word), A);
        let factor = self.constant_operand(true, simm16(word) as u64);
        self.emit(arm64::mul(true, d, a, factor));
        self.commit(d, rt(word));
    }

    pub(super) fn rotate_word_register(&mut self, word: u32, rc: bool) {
        // As rlwinm with the amount in RB's low five bits: the low word replicated in
        // both halves, rotated left (right by 64 - amount), masked. The amount is
        // copied out before the destination register is chosen: it may be RB itself.
        let source = self.src(rt(word), A);
        let count = self.src(rb(word), D);
        self.emit(arm64::ubfx(false, E, count, 0, WORD_ROTATE_BITS));
        self.emit(arm64::sub_reg(true, E, ZR, E));
        let d = self.dst(ra(word), C);
        self.replicate_low_word(d, source);
        self.emit(arm64::rorv(d, d, E));
        let mask = mask64(mb5(word) + 32, me5(word) + 32);
        self.logic_constant(true, Logic::And, d, d, mask);
        self.commit_recorded(d, ra(word), rc);
    }

    pub(super) fn count_leading_zeros(&mut self, wide: bool, word: u32, rc: bool) {
        let s = self.src(rt(word), A);
        let d = self.dst(ra(word), A);
        self.emit(if wide {
            arm64::clz_x(d, s)
        } else {
            arm64::clz_w(d, s)
        });
        self.commit_recorded(d, ra(word), rc);
    }

    pub(super) fn extend_signed(&mut self, word: u32, bits: u32, rc: bool) {
        let s = self.src(rt(word), A);
        let d = self.dst(ra(word), A);
        self.emit(arm64::sign_extend(d, s, bits));
        self.commit_recorded(d, ra(word), rc);
    }

    pub(super) fn add_or_subtract(&mut self, mnemonic: &str, word: u32, rc: bool) {
        let a = self.src(ra(word), A);
        // NEG is SUBF with a zero minuend. Read both sources before allocating RT.
        let b = if mnemonic == "neg" {
            ZR
        } else {
            self.src(rb(word), B)
        };
        let d = self.dst(rt(word), A);
        self.emit(if mnemonic == "add" {
            arm64::add_reg(true, d, a, b, 0)
        } else {
            arm64::sub_reg(true, d, b, a)
        });
        self.commit_recorded(d, rt(word), rc);
    }

    pub(super) fn add_immediate(&mut self, mnemonic: &str, word: u32) {
        let imm = simm16(word) << if mnemonic == "addis" { 16 } else { 0 };
        let (target, base) = (rt(word), ra(word));
        // RA = 0 selects a zero base, even for an immediate of zero.
        if base == 0 {
            let d = self.dst(target, A);
            self.asm.load_constant(true, d, imm as u64);
            self.commit(d, target);
        } else if imm == 0 {
            self.copy_gpr(target, base, false);
        } else {
            let s = self.src(base, A);
            let d = self.dst(target, A);
            self.add_constant(true, d, s, imm);
            self.commit(d, target);
        }
    }

    /// CA comes from the low word. Set flags before writing the 64-bit
    /// result because the destination can alias the source.
    pub(super) fn carry_immediate(&mut self, mnemonic: &str, word: u32) {
        let imm = simm16(word);
        let a = self.src(ra(word), A);
        let d = self.dst(rt(word), host::C);
        if mnemonic == "subfic" {
            let value = self.constant_operand(true, imm as u64);
            self.emit(arm64::cmp_reg(false, value, a));
            self.emit(arm64::sub_reg(true, d, value, a));
        } else if (-4095..4096).contains(&imm) {
            // Adding -k carries exactly when the unsigned low word is at least k.
            if imm < 0 {
                self.emit(arm64::cmp_imm(false, a, (-imm) as u32));
            } else {
                self.emit(arm64::cmn_imm(false, a, imm as u32));
            }
            self.add_constant(true, d, a, imm);
        } else {
            let value = self.constant_operand(true, imm as u64);
            self.emit(arm64::adds_w(ZR, a, value));
            self.emit(arm64::add_reg(true, d, a, value, 0));
        }
        self.commit_carry(d, rt(word), mnemonic == "addic.");
    }

    /// Compute the full result in E before assigning RT, which may alias RA or RB.
    /// Only the low word determines CA and the record form's CR0.
    pub(super) fn carry_register(&mut self, mnemonic: &str, word: u32, record: bool) {
        if !matches!(mnemonic, "addc" | "subfc") {
            self.emit(arm64::ldrb(D, STATE, XER_CA));
            self.emit(arm64::cmp_imm(false, D, 1));
        }
        let a = self.src(ra(word), A);
        match mnemonic {
            "addc" => {
                let b = self.src(rb(word), C);
                self.emit(arm64::adds_w(D, a, b));
                self.emit(arm64::add_reg(true, E, a, b, 0));
            }
            "subfc" => {
                let b = self.src(rb(word), C);
                self.emit(arm64::subs_w(D, b, a));
                self.emit(arm64::sub_reg(true, E, b, a));
            }
            "subfe" => {
                let b = self.src(rb(word), C);
                self.emit(arm64::sbc(true, false, E, b, a));
                self.emit(arm64::sbc(false, true, D, b, a));
            }
            _ => self.add_with_carry(mnemonic, word, a),
        }
        let d = self.dst(rt(word), A);
        if d != E {
            self.emit(arm64::mov(d, E));
        }
        self.commit_carry(d, rt(word), record);
    }

    /// The unary subtract forms add the complement of RA. Both ADCs consume
    /// the same incoming carry, so only the second may update flags.
    fn add_with_carry(&mut self, mnemonic: &str, word: u32, mut a: Reg) {
        if matches!(mnemonic, "subfze" | "subfme") {
            self.emit(arm64::logic_reg(true, Logic::Orr, true, B, ZR, a));
            a = B;
        }
        let b = match mnemonic {
            "adde" => self.src(rb(word), host::C),
            "addze" | "subfze" => ZR,
            "addme" | "subfme" => self.constant_operand(true, u64::MAX),
            _ => unreachable!(),
        };
        self.emit(arm64::adc(true, false, host::E, a, b));
        self.emit(arm64::adc(false, true, host::D, a, b));
    }

    pub(super) fn logical_immediate(&mut self, mnemonic: &str, word: u32) {
        let (op, shift) = match mnemonic {
            "ori" => (Logic::Orr, 0),
            "oris" => (Logic::Orr, 16),
            "xori" => (Logic::Eor, 0),
            "xoris" => (Logic::Eor, 16),
            "andi." => (Logic::Ands, 0),
            _ => (Logic::Ands, 16),
        };
        let imm = uimm16(word) << shift;
        let record = matches!(op, Logic::Ands);
        if imm == 0 && !record {
            return self.copy_gpr(ra(word), rt(word), false);
        }
        let s = self.src(rt(word), A);
        let d = self.dst(ra(word), A);
        if record {
            self.and_record_word(ra(word), d, s, imm);
        } else {
            self.logic_constant(true, op, d, s, imm);
            self.commit(d, ra(word));
        }
    }

    /// ANDS on W registers clears the upper word and sets N/Z from the low
    /// word. With V cleared, signed and equality tests agree with CMP Wd, #0.
    fn and_record_word(&mut self, target: usize, d: Reg, s: Reg, mask: u64) {
        if mask == 0 {
            self.emit(arm64::logic_reg(false, Logic::Ands, false, d, s, ZR));
        } else {
            self.logic_constant(false, Logic::Ands, d, s, mask);
        }
        self.commit(d, target);
        self.compare_field(0, cond::LT);
    }

    pub(super) fn logical_shift(&mut self, mnemonic: &str, word: u32, record: bool) {
        let s = self.src(rt(word), A);
        let count = self.src(rb(word), B);
        let d = self.dst(ra(word), A);
        // X shifts use the same six count bits as PowerPC word shifts.
        // Narrow after a left shift or before a right shift so 32..63 yield zero.
        match mnemonic {
            "slw" => {
                self.emit(arm64::lslv(true, d, s, count));
                self.emit(arm64::logic_reg(false, Logic::Orr, false, d, ZR, d));
            }
            "srw" => {
                // The destination may still hold the shift count.
                self.emit(arm64::logic_reg(false, Logic::Orr, false, A, ZR, s));
                self.emit(arm64::lsrv(true, d, A, count));
            }
            _ => {
                // Doubleword shifts additionally test bit 6 of the count.
                self.emit(arm64::tst_w(count, 6, 1));
                self.emit(if mnemonic == "sld" {
                    arm64::lslv(true, d, s, count)
                } else {
                    arm64::lsrv(true, d, s, count)
                });
                self.emit(arm64::csel(true, d, d, ZR, cond::EQ));
            }
        }
        self.commit_recorded(d, ra(word), record);
    }

    /// PowerPC Book I 3.3.12. Convert IBM bit numbers to an inclusive range from
    /// the LSB. Even a word insert preserves the rest of the 64-bit destination.
    pub(super) fn rotate_insert(&mut self, wide: bool, word: u32, record: bool) {
        let target = ra(word);
        // Load the old destination first: taking a cache slot may evict the source.
        let d = if self.caching() && self.layout.pinned(target).is_none() {
            self.cached_for_write(target, true)
        } else {
            self.src(target, host::C)
        };
        let s = self.src(rt(word), A);
        let (low, high) = if wide {
            (sh6(word), 63 - mb6(word))
        } else {
            (31 - me5(word), 31 - mb5(word))
        };
        // BFI already shifts left by low. Only rlwimi can need a further rotation.
        let align = if wide {
            0
        } else {
            low.wrapping_sub(sh5(word)) & 31
        };
        if low <= high {
            let field = if align == 0 {
                s
            } else {
                self.emit(arm64::ror(false, B, s, align));
                B
            };
            self.emit(arm64::bfi(true, d, field, low, high - low + 1));
        } else {
            // Wrapping masks continue through bit 63 into bit 0. Snapshot both
            // halves before either write, including when RS and RA are identical.
            if wide {
                self.emit(arm64::mov(B, s));
            } else {
                self.emit(arm64::ror(false, B, s, align));
                self.emit(arm64::bfi(true, B, B, 32, 32));
            }
            let first = 64 - low;
            self.emit(arm64::bfi(true, d, B, low, first));
            self.emit(arm64::bfm(true, d, B, first, first + high));
        }
        self.commit_recorded(d, target, record);
    }

    pub(super) fn rotate_immediate(&mut self, mnemonic: &str, word: u32, record: bool) {
        let s = self.src(rt(word), A);
        let d = self.dst(ra(word), A);
        let (wide, amount, low, width) = match mnemonic {
            "rldicl" => (true, sh6(word), 0, 64 - mb6(word)),
            "rldicr" => (true, sh6(word), 63 - mb6(word), mb6(word) + 1),
            _ if mb5(word) > me5(word) => {
                // A wrapping rlwinm mask retains bits in both halves.
                self.replicate_low_word(d, s);
                let amount = sh5(word);
                if amount != 0 {
                    self.emit(arm64::ror(true, d, d, 64 - amount));
                }
                let mask = mask64(mb5(word) + 32, me5(word) + 32);
                self.logic_constant(true, Logic::And, d, d, mask);
                return self.commit_recorded(d, ra(word), record);
            }
            _ => (false, sh5(word), 31 - me5(word), me5(word) - mb5(word) + 1),
        };
        // With no rotation, ANDS can replace both extraction and comparison.
        // A full word has no logical immediate encoding.
        let flags_from_mask = !wide && record && width < 32;
        if amount != 0 || !flags_from_mask {
            if let Some(op) = arm64::rotate_mask(wide, d, s, amount, low, width) {
                self.emit(op);
                return self.commit_recorded(d, ra(word), record);
            }
        }
        let rotated = if amount == 0 {
            s
        } else {
            let size = if wide { 64 } else { 32 };
            self.emit(arm64::ror(wide, d, s, size - amount));
            d
        };
        let mask = ((1u64 << width) - 1) << low;
        if flags_from_mask {
            return self.and_record_word(ra(word), d, rotated, mask);
        }
        self.emit(arm64::logic_imm(wide, Logic::And, d, rotated, mask).unwrap());
        self.commit_recorded(d, ra(word), record);
    }

    pub(super) fn logical_register(&mut self, mnemonic: &str, word: u32, record: bool) {
        if rt(word) == rb(word) && matches!(mnemonic, "or" | "and") {
            return self.copy_gpr(ra(word), rt(word), record);
        }
        let (op, invert) = match mnemonic {
            "or" | "nor" => (Logic::Orr, false),
            "orc" => (Logic::Orr, true),
            "and" | "nand" => (Logic::And, false),
            "andc" => (Logic::And, true),
            _ => (Logic::Eor, false),
        };
        let a = self.src(rt(word), A);
        let b = self.src(rb(word), B);
        let d = self.dst(ra(word), A);
        self.emit(arm64::logic_reg(true, op, invert, d, a, b));
        if matches!(mnemonic, "nor" | "nand" | "eqv") {
            self.emit(arm64::logic_reg(true, Logic::Orr, true, d, ZR, d));
        }
        self.commit_recorded(d, ra(word), record);
    }
}
