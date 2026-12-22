// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Machine state, special-purpose registers and the time base.

use super::*;
use host::{A, B, C, STATE};

impl Emitter<'_> {
    pub(super) fn read_msr(&mut self, word: u32) {
        let d = self.dst(rt(word), A);
        self.emit(arm64::ldr_x(d, STATE, offset_of!(ThreadState, msr) as u32));
        self.commit(d, rt(word));
    }

    /// With L = 1, mtmsrd updates only EE and RI around atomic sections.
    pub(super) fn write_msr_limited(&mut self, word: u32) {
        let value = self.src(rt(word), B);
        self.emit(arm64::ldr_x(A, STATE, offset_of!(ThreadState, msr) as u32));
        self.asm.load_constant(true, C, crate::state::msr::L1_MASK);
        self.emit(arm64::logic_reg(true, Logic::And, true, A, A, C));
        self.emit(arm64::logic_reg(true, Logic::And, false, C, value, C));
        self.emit(arm64::logic_reg(true, Logic::Orr, false, A, A, C));
        self.emit(arm64::str_x(A, STATE, offset_of!(ThreadState, msr) as u32));
    }

    pub(super) fn special_register(&mut self, decoded: &Decoded, word: u32, pc: u32, index: usize) {
        let register = spr(word);
        let gpr = rt(word);
        match (decoded.mnemonic, register) {
            ("mfspr", SPR_LR | SPR_CTR) => {
                if register == SPR_LR {
                    self.emit(arm64::ldr_x(A, STATE, lr()));
                } else {
                    self.load_ctr(A);
                }
                self.store_gpr(A, gpr);
            }
            ("mtspr", SPR_LR) => {
                self.load_gpr(A, gpr);
                self.emit(arm64::str_x(A, STATE, lr()));
            }
            ("mtspr", SPR_CTR) => {
                let value = self.src(gpr, A);
                self.store_ctr(value);
            }
            ("mftb" | "mfspr", _) => match crate::state::TimeBaseSpr::from_spr(register) {
                Some(reg) => self.emit_read_time_base(gpr, reg),
                None => self.fallback(decoded, word, pc, index),
            },
            _ => self.fallback(decoded, word, pc, index),
        }
    }

    /// Emits a native `mftb` / `mfspr 268|269` read into guest GPR `target`.
    fn emit_read_time_base(&mut self, target: usize, reg: crate::state::TimeBaseSpr) {
        self.emit_time_base_ticks(host::C);
        let dst = self.dst(target, host::A);
        match reg {
            crate::state::TimeBaseSpr::Upper => self.emit(arm64::lsr(true, dst, host::C, 32)),
            crate::state::TimeBaseSpr::Full if dst != host::C => {
                self.emit(arm64::mov(dst, host::C));
            }
            crate::state::TimeBaseSpr::Full => {}
        }
        self.commit(dst, target);
    }

    /// Computes `state.time_base.base + scale(delta(CNTVCT_EL0, origin))` in `out`.
    fn emit_time_base_ticks(&mut self, out: Reg) {
        self.emit(arm64::ldr_x(
            host::B,
            host::STATE,
            offset_of!(ThreadState, time_base.origin) as u32,
        ));
        self.emit(arm64::ldr_x(
            out,
            host::STATE,
            offset_of!(ThreadState, time_base.base) as u32,
        ));
        self.emit_host_counter_delta(host::D, host::B);
        self.emit_scaled_time_base_add(out, host::D, crate::state::TimeBaseScale::host());
    }

    /// Loads `origin != 0 && CNTVCT_EL0 >= origin ? (CNTVCT_EL0 - origin) : 0` into `delta`.
    fn emit_host_counter_delta(&mut self, delta: Reg, origin: Reg) {
        self.emit(arm64::mrs_cntvct(delta));
        self.emit(arm64::cmp_reg(true, delta, origin));
        self.emit(arm64::sub_reg(true, delta, delta, origin));
        self.emit(arm64::csel(true, delta, delta, ZR, cond::HS));
        self.emit(arm64::cmp_imm(true, origin, 0));
        self.emit(arm64::csel(true, delta, ZR, delta, cond::EQ));
    }

    /// Adds `scale.scale(delta)` (`delta * whole + ((delta * frac) >> 64)`) into `acc`.
    fn emit_scaled_time_base_add(
        &mut self,
        acc: Reg,
        delta: Reg,
        scale: crate::state::TimeBaseScale,
    ) {
        if scale.frac != 0 {
            self.asm.load_constant(true, host::E, scale.frac);
            self.emit(arm64::umulh(host::E, delta, host::E));
            self.emit(arm64::add_reg(true, acc, acc, host::E, 0));
        }
        if scale.whole != 0 {
            self.asm.load_constant(true, host::E, scale.whole);
            self.emit(arm64::mul(true, host::E, delta, host::E));
            self.emit(arm64::add_reg(true, acc, acc, host::E, 0));
        }
    }
}
