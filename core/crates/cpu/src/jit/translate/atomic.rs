// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PowerPC reservation accesses (Book II). A fault must leave the reservation
//! intact until the interpreter can retry the operation.

use super::*;

impl Emitter<'_> {
    /// lwarx / stwcx. natively, as the interpreter (`interpreter::load_store`): lwarx keeps
    /// the address, the word and the reservation generation (read first); stwcx. stores with
    /// a host compare-and-swap of the reserved word when address and generation still match,
    /// advances the generation when it stored, and sets CR0 (EQ: stored, SO from XER). The
    /// reservation is consumed after the swap (an access the fast path cannot make goes to
    /// the interpreter's handler with the reservation intact). Unaligned addresses, unmapped
    /// and protected pages go to the handler.
    pub(super) fn reserved_access(
        &mut self,
        handler: u64,
        store: bool,
        bytes: u32,
        word: u32,
        pc: u32,
        index: usize,
    ) {
        let wide = bytes == DOUBLEWORD_BYTES;
        use crate::state::Reservation;
        use host::*;
        let (address, size, value, generation) = (
            reservation(offset_of!(Reservation, address)),
            reservation(offset_of!(Reservation, size)),
            reservation(offset_of!(Reservation, value)),
            reservation(offset_of!(Reservation, generation)),
        );
        self.effective_address(Form::Indexed, word);
        let entry = self.slow_entry();
        let changed = [A, B, C, D, E, T0, T1, T2, T3, VALUE].map(|reg| (false, reg));
        let reservation_bytes = std::mem::size_of::<Reservation>() as u32;
        // Both paths update the reservation and either the destination GPR or CR.
        let (output, width) = if store { (cr(), 4) } else { (gpr(rt(word)), 8) };
        let known = self
            .asm
            .save_except(&mut self.snapshots.known, &changed, |k| {
                !k.covers(reservation(0), reservation_bytes) && !k.covers(output, width)
            });
        self.check_alignment(bytes, entry.label);
        self.asm
            .load_constant(true, B, crate::state::reservation_generation_address());
        // T1: the host address of the word
        if self.fastmem {
            self.emit(arm64::add_reg(true, T1, SPARE, ADDRESS, 0));
        } else {
            self.translate_page_table([T0, T1, T2, T3], store, 1, entry.label);
            self.emit(arm64::add_reg(true, T1, PHYSICAL, T1, 0));
        }
        if !store {
            self.emit(arm64::ldar(true, D, B));
            if self.fastmem {
                self.fault_sites.push((self.asm.code.len(), entry.label));
            }
            if wide {
                self.emit(arm64::ldr_x(VALUE, T1, 0));
            } else {
                self.emit(arm64::ldr_w(VALUE, T1, 0));
            }
            self.emit(arm64::rev(bytes, VALUE, VALUE));
            self.emit(arm64::str_w(ADDRESS, STATE, address));
            self.emit(arm64::movz(false, A, bytes, 0));
            self.emit(arm64::str_w(A, STATE, size));
            self.emit(arm64::str_x(VALUE, STATE, value));
            self.emit(arm64::str_x(D, STATE, generation));
            self.store_gpr(VALUE, rt(word));
        } else {
            let failed = self.begin_conditional();
            // C: 1 when stored
            self.emit(arm64::movz(false, C, 0, 0));
            self.emit(arm64::ldr_w(A, STATE, size));
            self.emit(arm64::cmp_imm(false, A, bytes));
            self.asm.b_cond_to(cond::NE, failed);
            self.emit(arm64::ldr_w(A, STATE, address));
            self.emit(arm64::cmp_reg(false, A, ADDRESS));
            self.asm.b_cond_to(cond::NE, failed);
            self.emit(arm64::ldar(true, A, B));
            self.emit(arm64::ldr_x(D, STATE, generation));
            self.emit(arm64::cmp_reg(true, A, D));
            self.asm.b_cond_to(cond::NE, failed);
            // E: the reserved value (memory order), the old one after the swap; D: a copy
            if wide {
                self.emit(arm64::ldr_x(E, STATE, value));
            } else {
                self.emit(arm64::ldr_w(E, STATE, value));
            }
            self.emit(arm64::rev(bytes, E, E));
            self.emit(arm64::mov(D, E));
            self.load_gpr(VALUE, rt(word));
            self.emit(arm64::rev(bytes, VALUE, VALUE));
            if self.fastmem {
                self.fault_sites.push((self.asm.code.len(), entry.label));
            }
            self.emit(arm64::casal(wide, E, VALUE, T1));
            self.emit(arm64::cmp_reg(wide, E, D));
            self.asm.b_cond_to(cond::NE, failed);
            self.emit(arm64::movz(false, C, 1, 0));
            // Every other reservation is lost: the generation advances
            self.emit(arm64::movz(true, A, 1, 0));
            self.emit(arm64::ldaddal(true, A, ZR, B));
            self.end_conditional(failed);
            // Consumed either way
            self.emit(arm64::str_x(ZR, STATE, reservation(0)));
            self.emit(arm64::str_x(ZR, STATE, value));
            self.emit(arm64::str_x(ZR, STATE, generation));
            // CR0: LT GT EQ SO = 0 0 stored SO
            self.emit(arm64::lsl(false, C, C, 1));
            self.emit(arm64::ldrb(E, STATE, XER_SO));
            self.emit(arm64::add_reg(false, C, C, E, 0));
            self.set_cr_field(0, C);
        }
        let join = self.bind_join();
        self.asm.restore_saved(&self.snapshots.known[known.clone()]);
        self.push_handler_slow(entry, join, handler, word, pc, index, known, None);
    }
}
