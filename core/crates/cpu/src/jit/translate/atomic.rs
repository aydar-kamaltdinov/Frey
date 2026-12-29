// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PowerPC reservation accesses (Book II). A fault must leave the reservation
//! intact until the interpreter can retry the operation.

use super::*;
use crate::jit::{store_profile::SELECTED, StoreCounts, StoreProfile};

/// Only failure paths branch to these counters. Do not insert any
/// measurement into the interval between a successful claim and release.
struct StoreCounters {
    base: u32,
    busy: Label,
    changed: Label,
}

// T0 and T2 can hold dirty guest GPRs in fastmem blocks, including
// the source of a conditional store. No helper call or constant synthesis
// occurs between resolving the physical address and releasing the claim.
const SLOT: Reg = host::CALL;
const OFFSET: Reg = host::CONSTANT;
/// After resolving SLOT, reuse the offset register for the claimed version.
const CLAIM: Reg = OFFSET;

impl Emitter<'_> {
    fn count_store(&mut self, offset: u32, add_success: bool) {
        use host::{A, C, CONTEXT, T3};
        const PROFILE: u32 =
            offset_of!(crate::jit::Context<crate::memory::FlatMemory>, stores) as u32;
        self.emit(arm64::ldr_x(T3, CONTEXT, PROFILE));
        self.emit(arm64::ldr_x(A, T3, offset));
        self.emit(arm64::add_imm(true, A, A, 1));
        self.emit(arm64::str_x(A, T3, offset));
        if add_success {
            let at = offset + offset_of!(StoreCounts, success) as u32;
            self.emit(arm64::ldr_x(A, T3, at));
            self.emit(arm64::add_reg(true, A, A, C, 0));
            self.emit(arm64::str_x(A, T3, at));
        }
    }

    fn reservation_address(&mut self, store: bool, slow: Label) {
        use host::*;
        // T1: host address. Only LR needs a physical lookup in fastmem mode.
        if self.fastmem {
            if !store {
                self.emit(arm64::ldr_x(SLOT, CONTEXT, CONTEXT_RESERVATION_PAGES));
                self.asm.compare_zero_to(SLOT, true, false, slow);
                self.emit(arm64::lsr(false, OFFSET, ADDRESS, PAGE_SHIFT));
                self.emit(arm64::load_store_register(
                    4, true, OFFSET, SLOT, OFFSET, true,
                ));
                self.asm.compare_zero_to(OFFSET, false, false, slow);
                self.emit(arm64::sub_imm(false, OFFSET, OFFSET, 1));
                self.emit(arm64::ubfx(false, T3, ADDRESS, 0, PAGE_SHIFT));
                self.emit(arm64::add_reg(false, OFFSET, T3, OFFSET, PAGE_SHIFT));
            }
            self.emit(arm64::add_reg(true, T1, SPARE, ADDRESS, 0));
        } else {
            self.translate_page_table([SLOT, T1, OFFSET, T3], store, 1, slow);
            if !store {
                self.emit(arm64::mov(OFFSET, T1));
            }
            self.emit(arm64::add_reg(true, T1, PHYSICAL, T1, 0));
        }
    }

    /// OFFSET holds the physical offset. Return its version pointer in SLOT.
    fn reservation_slot(&mut self) {
        use crate::state::{ReservationClock, RESERVATION_SLOTS};
        use host::*;
        let versions = offset_of!(ReservationClock, versions) as u32;
        const SHIFT: u32 = crate::memory::RESERVATION_GRANULE.trailing_zeros();
        const _: () = assert!(RESERVATION_SLOTS.is_power_of_two());
        self.emit(arm64::ldr_x(SLOT, B, versions));
        self.emit(arm64::ubfx(
            false,
            T3,
            OFFSET,
            SHIFT,
            RESERVATION_SLOTS.ilog2(),
        ));
        let scale = std::mem::size_of::<u64>().ilog2();
        self.emit(arm64::add_reg(true, SLOT, SLOT, T3, scale));
    }

    /// LR snapshots the mapping and physical version before reading the word.
    /// SC mirrors ReservationClock::claim, including a rollback on faults.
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
        use crate::state::{Reservation, ReservationClock};
        use host::*;
        // LDAR addresses the mapping generation at the start of the clock.
        const _: () = assert!(offset_of!(ReservationClock, generation) == 0);
        let clock_domain = offset_of!(ReservationClock, domain) as u32;
        let domain = reservation(offset_of!(Reservation, domain));
        let (address, size, value, generation) = (
            reservation(offset_of!(Reservation, address)),
            reservation(offset_of!(Reservation, size)),
            reservation(offset_of!(Reservation, value)),
            reservation(offset_of!(Reservation, generation)),
        );
        self.effective_address(Form::Indexed, word);
        let entry = self.slow_entry();
        let reservation_bytes = std::mem::size_of::<Reservation>() as u32;
        // Both paths update the reservation and either the destination GPR or CR.
        let (output, width) = if store { (cr(), 4) } else { (gpr(rt(word)), 8) };
        let known = self.save_scratch(|k| {
            k.vector && !k.covers(reservation(0), reservation_bytes) && !k.covers(output, width)
        });
        self.check_alignment(bytes, entry.label);
        self.emit(arm64::ldr_x(B, CONTEXT, CONTEXT_RESERVATION_CLOCK));
        let physical = reservation(offset_of!(Reservation, physical));
        let version = reservation(offset_of!(Reservation, version));
        if !store {
            self.emit(arm64::ldar(true, D, B));
        }
        self.reservation_address(store, entry.label);
        if !store {
            self.reservation_slot();
            self.emit(arm64::ldar(true, T3, SLOT));
            let load = if wide {
                arm64::ldr_x(VALUE, T1, 0)
            } else {
                arm64::ldr_w(VALUE, T1, 0)
            };
            self.emit_guest_access(load, entry.label);
            self.emit(arm64::rev(bytes, VALUE, VALUE));
            self.emit(arm64::str_w(ADDRESS, STATE, address));
            self.emit(arm64::movz(false, A, bytes, 0));
            self.emit(arm64::str_w(A, STATE, size));
            self.emit(arm64::str_x(VALUE, STATE, value));
            self.emit(arm64::str_x(D, STATE, generation));
            self.emit(arm64::str_w(OFFSET, STATE, physical));
            self.emit(arm64::str_x(T3, STATE, version));
            self.emit(arm64::ldr_w(A, B, clock_domain));
            self.emit(arm64::str_w(A, STATE, domain));
            self.store_gpr(VALUE, rt(word));
        } else {
            let failed = self.begin_conditional();
            let counts = SELECTED.map(|selected| StoreCounters {
                base: if selected == pc {
                    offset_of!(StoreProfile, selected)
                } else {
                    offset_of!(StoreProfile, other)
                } as u32,
                busy: self.asm.label(),
                changed: self.asm.label(),
            });
            // C: 1 when stored
            self.emit(arm64::movz(false, C, 0, 0));
            self.emit(arm64::ldr_w(A, STATE, size));
            self.emit(arm64::cmp_imm(false, A, bytes));
            self.asm.b_cond_to(cond::NE, failed);
            self.emit(arm64::ldr_w(A, STATE, address));
            self.emit(arm64::cmp_reg(false, A, ADDRESS));
            // A different effective address can still map to the reserved bytes.
            self.asm.b_cond_to(cond::NE, entry.label);
            self.emit(arm64::ldr_w(A, B, clock_domain));
            self.emit(arm64::ldr_w(D, STATE, domain));
            self.emit(arm64::cmp_reg(false, A, D));
            self.asm.b_cond_to(cond::NE, failed);
            self.emit(arm64::ldr_w(OFFSET, STATE, physical));
            // A device load handled outside RAM has no physical version slot.
            self.emit(arm64::lsr(
                false,
                SLOT,
                OFFSET,
                crate::state::RESERVATION_BYTES.ilog2(),
            ));
            self.asm.compare_zero_to(SLOT, false, true, entry.label);
            self.reservation_slot();
            self.emit(arm64::ldr_x(T3, STATE, version));
            self.asm
                .branch_on_bit(T3, 0, true, counts.as_ref().map_or(failed, |c| c.busy));
            self.emit(arm64::add_imm(true, CLAIM, T3, 1));
            self.emit(arm64::mov(A, T3));
            self.emit(arm64::casal(true, A, CLAIM, SLOT));
            self.emit(arm64::cmp_reg(true, A, T3));
            self.asm
                .b_cond_to(cond::NE, counts.as_ref().map_or(failed, |c| c.changed));
            let release = self.asm.label();
            self.emit(arm64::ldar(true, A, B));
            self.emit(arm64::ldr_x(D, STATE, generation));
            self.emit(arm64::cmp_reg(true, A, D));
            self.asm.b_cond_to(cond::NE, release);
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
            let fault = if self.fastmem {
                self.asm.label()
            } else {
                entry.label
            };
            self.emit_guest_access(arm64::casal(wide, E, VALUE, T1), fault);
            self.emit(arm64::cmp_reg(wide, E, D));
            self.emit(arm64::cset(C, cond::EQ));
            self.emit(arm64::add_reg(true, T3, T3, C, 1));
            self.asm.bind(release);
            self.emit(arm64::stlr(true, T3, SLOT));
            if self.fastmem {
                // A fault or a patched access retries in the handler with
                // the original reservation. Give up the claim first.
                self.asm.b_to(failed);
                self.asm.bind(fault);
                self.emit(arm64::stlr(true, T3, SLOT));
                self.asm.b_to(entry.label);
            }
            if let Some(c) = &counts {
                if !self.fastmem {
                    self.asm.b_to(failed);
                }
                self.asm.bind(c.busy);
                // The failed test preserved the version and the slot pointer.
                // Keep both private to this worker. No re-read of guest memory.
                self.emit(arm64::mov(D, T3));
                self.count_store(c.base + offset_of!(StoreCounts, busy) as u32, false);
                let slot = c.base + offset_of!(StoreCounts, last_slot) as u32;
                let version = c.base + offset_of!(StoreCounts, last_version) as u32;
                let same = c.base + offset_of!(StoreCounts, same_busy) as u32;
                self.emit(arm64::ldr_x(A, T3, slot));
                self.emit(arm64::cmp_reg(true, A, SLOT));
                self.emit(arm64::ldr_x(A, T3, version));
                self.emit(arm64::ccmp_x(A, D, cond::EQ));
                self.emit(arm64::str_x(SLOT, T3, slot));
                self.emit(arm64::str_x(D, T3, version));
                self.emit(arm64::ldr_x(A, T3, same));
                self.emit(arm64::cinc(true, A, A, cond::EQ));
                self.emit(arm64::str_x(A, T3, same));
                self.asm.b_to(failed);
                self.asm.bind(c.changed);
                self.count_store(c.base + offset_of!(StoreCounts, changed) as u32, false);
            }
            self.end_conditional(failed);
            if let Some(c) = counts {
                self.count_store(c.base + offset_of!(StoreCounts, attempts) as u32, true);
            }
            // Consumed either way
            self.emit(arm64::str_x(ZR, STATE, reservation(0)));
            self.emit(arm64::str_x(ZR, STATE, value));
            self.emit(arm64::str_x(ZR, STATE, generation));
            self.emit(arm64::str_w(ZR, STATE, domain));
            self.emit(arm64::str_w(ZR, STATE, physical));
            self.emit(arm64::str_x(ZR, STATE, version));
            // CR0: LT GT EQ SO = 0 0 stored SO
            self.emit(arm64::lsl(false, C, C, 1));
            self.emit(arm64::ldrb(E, STATE, XER_SO));
            self.emit(arm64::add_reg(false, C, C, E, 0));
            self.set_cr_field(0, C);
        }
        let join = self.bind_join_with_scratch(known);
        self.push_handler_slow(entry, join, handler, word, pc, index, None);
    }
}
