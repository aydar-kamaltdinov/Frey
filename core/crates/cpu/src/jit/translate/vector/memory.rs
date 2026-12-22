// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! VMX memory operations. Guest registers and memory have opposite byte orders.
//! The fast path handles one aligned block, with interpreter fallback on faults.

use super::super::{vr, Form, SlowEntry, CONTEXT_SCRATCH};
use super::*;

// TBL returns zero for indices outside 0..16. Subtract the address offset
// from the lane numbers of the first (lvlx) or second (lvrx) half.
static LEFT: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
static RIGHT: [u8; 16] = [
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
];

/// Full-vector and element accesses: (store, element bytes or 16, VMX128 register field).
pub(super) fn access(mnemonic: &str) -> Option<(bool, u32, bool)> {
    Some(match mnemonic {
        // lvebx / lvehx / lvewx load the whole aligned vector as lvx (interpreter
        // `load_element`): the element at the address is in place, the others are undefined
        "lvx" | "lvxl" | "lvebx" | "lvehx" | "lvewx" => (false, VECTOR_BYTES, false),
        "lvx128" | "lvxl128" | "lvewx128" => (false, VECTOR_BYTES, true),
        "stvx" | "stvxl" => (true, VECTOR_BYTES, false),
        "stvx128" | "stvxl128" => (true, VECTOR_BYTES, true),
        "stvebx" => (true, 1, false),
        "stvehx" => (true, 2, false),
        "stvewx" => (true, 4, false),
        "stvewx128" => (true, 4, true),
        _ => return None,
    })
}

enum Access {
    Load,
    Store,
}

impl Emitter<'_> {
    /// Reverses the 16 bytes of `src` into `dst` (guest memory order ↔ register).
    fn reverse_vector_into(&mut self, dst: Reg, src: Reg) {
        self.emit(arm64::simd2(simd::REV64, 0, dst, src));
        self.emit(arm64::ext(dst, dst, dst, 8));
    }

    /// Keep the byte offset in VALUE while translating the aligned block.
    fn shifted_block(&mut self, access: Access) -> (SlowEntry, Reg, Reg) {
        use host::*;
        self.emit(arm64::ubfx(false, VALUE, ADDRESS, 0, 4));
        self.emit(arm64::clear_low_bits(ADDRESS, ADDRESS, 4));
        let entry = self.slow_entry();
        if self.fastmem {
            (entry, SPARE, ADDRESS)
        } else {
            self.translate_page_table(
                [A, B, C, D],
                matches!(access, Access::Store),
                1,
                entry.label,
            );
            (entry, PHYSICAL, B)
        }
    }

    pub(super) fn vector_shifted_load(
        &mut self,
        handler: u64,
        left: bool,
        register: usize,
        word: u32,
        pc: u32,
        index: usize,
    ) {
        use host::*;
        if !self.fast {
            self.emit_fallback(Some(handler), word, pc, index);
            return;
        }
        self.effective_address(Form::Indexed, word);
        let (entry, base, offset) = self.shifted_block(Access::Load);
        self.emit_guest_access(arm64::ldr_q_reg(TABLE, base, offset), entry.label);
        self.reverse_vector_into(TABLE, TABLE);
        self.emit(arm64::dup_general(0, SECOND, VALUE));
        self.load_constant_vector(THIRD, if left { &LEFT } else { &RIGHT });
        self.emit(arm64::simd3(simd::SUB, 0, THIRD, THIRD, SECOND));
        self.emit(arm64::tbl1(RESULT, TABLE, THIRD));
        let join = self.bind_join();
        let vd = self.dst_vr(register, RESULT);
        self.move_simd(vd, RESULT);
        self.commit_vr(vd, register);
        self.push_handler_slow(entry, join, handler, word, pc, index, Some(vr(register)));
    }

    /// Store the prefix (stvlx) or suffix (stvrx) of the register in guest order.
    /// Write only the covered bytes. A read-modify-write of the aligned block can
    /// overwrite another thread's stores to neighbouring bytes.
    pub(super) fn vector_shifted_store(
        &mut self,
        handler: u64,
        left: bool,
        register: usize,
        word: u32,
        pc: u32,
        index: usize,
    ) {
        use host::*;
        // 16-byte vector stores are bulk data writes, never lock releases; a later
        // 32/64-bit store still orders them.
        if !self.fast {
            self.emit_fallback(Some(handler), word, pc, index);
            return;
        }
        self.effective_address(Form::Indexed, word);
        let vsrc = self.src_vr(register, TABLE);
        let (entry, base, offset) = self.shifted_block(Access::Store);
        self.reverse_vector_into(RESULT, vsrc);
        self.emit(arm64::str_q(RESULT, CONTEXT, CONTEXT_SCRATCH));
        // C points into the scratch copy, D into the guest block. VALUE starts
        // as the offset within the block and ends as the number of bytes to copy.
        self.emit(arm64::add_reg(true, D, base, offset, 0));
        if left {
            self.emit(arm64::add_imm(true, C, CONTEXT, CONTEXT_SCRATCH));
            self.emit(arm64::add_reg(true, D, D, VALUE, 0));
            self.asm.load_constant(false, A, VECTOR_BYTES as u64);
            self.emit(arm64::sub_reg(false, VALUE, A, VALUE));
        } else {
            self.emit(arm64::add_imm(
                true,
                C,
                CONTEXT,
                CONTEXT_SCRATCH + VECTOR_BYTES,
            ));
            self.emit(arm64::sub_reg(true, C, C, VALUE));
        }
        // Only stvlx at offset zero needs bit 4. In that case RESULT already
        // holds the entire block and the remaining count bits are all zero.
        let top_bit = if left { 4 } else { 3 };
        for bit in (0..=top_bit).rev() {
            let bytes = 1 << bit;
            let skip = self.begin_conditional();
            self.asm.branch_on_bit(VALUE, bit, false, skip);
            if bytes == VECTOR_BYTES {
                self.emit_guest_access(arm64::str_q_reg(RESULT, D, ZERO), entry.label);
            } else {
                self.emit(arm64::load_store_register(bytes, true, E, C, ZERO, false));
                self.emit_guest_access(
                    arm64::load_store_register(bytes, false, E, D, ZERO, false),
                    entry.label,
                );
                if bit != 0 {
                    self.emit(arm64::add_imm(true, C, C, bytes));
                    self.emit(arm64::add_imm(true, D, D, bytes));
                }
            }
            self.end_conditional(skip);
        }
        let join = self.bind_join();
        self.push_handler_slow(entry, join, handler, word, pc, index, None);
    }

    /// lvx/stvx (aligned 16 bytes) and stvebx/stvehx/stvewx (the element at the address).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn vector_access(
        &mut self,
        handler: u64,
        store: bool,
        bytes: u32,
        register: usize,
        word: u32,
        pc: u32,
        index: usize,
    ) {
        use host::*;
        // Vector element/unaligned stores are bulk data writes, never lock releases.
        if !self.fast {
            self.emit_fallback(Some(handler), word, pc, index);
            return;
        }
        // Effective address (32 bits) aligned to the access: it never crosses a page. A byte
        // needs no alignment, and AND with no bits cleared has no encoding: a 32-bit move
        let align = |d: Reg, n: Reg| match bytes.trailing_zeros() {
            0 => arm64::logic_reg(false, arm64::Logic::Orr, false, d, arm64::ZR, n),
            bits => arm64::clear_low_bits(d, n, bits),
        };
        if ra(word) == 0 {
            let b = self.src(rb(word), B);
            self.emit(align(ADDRESS, b));
        } else {
            self.effective_address(Form::Indexed, word);
            self.emit(align(ADDRESS, ADDRESS));
        }
        let store_vr_src = store.then(|| self.src_vr(register, RESULT));
        let load_vr_dst = (!store).then(|| self.dst_vr(register, RESULT));
        let entry = self.slow_entry();
        let target_vr = load_vr_dst.unwrap_or(RESULT);
        let known = self.save_scratch(|k| {
            let clobbered = if k.vector { RESULT } else { E };
            k.register != clobbered && (store || !k.covers(vr(register), VECTOR_BYTES))
        });
        let (base, offset_reg) = if self.fastmem {
            (SPARE, ADDRESS)
        } else {
            self.translate_page_table([T0, T1, T2, T3], store, 1, entry.label);
            (PHYSICAL, T1)
        };
        if let Some(vsrc) = store_vr_src {
            self.reverse_vector_into(RESULT, vsrc);
            if bytes == VECTOR_BYTES {
                self.emit_guest_access(arm64::str_q_reg(RESULT, base, offset_reg), entry.label);
            } else {
                // The element's bytes in guest order, through the context's scratch. E, not
                // T2: with fastmem T0 and T2 hold cached guest GPRs (`FASTMEM_CACHE_REGISTERS`)
                self.emit(arm64::str_q(RESULT, CONTEXT, CONTEXT_SCRATCH));
                self.emit(arm64::ubfx(false, E, ADDRESS, 0, 4));
                self.emit(arm64::add_imm(true, T3, CONTEXT, CONTEXT_SCRATCH));
                self.emit(arm64::load_store_register(bytes, true, VALUE, T3, E, false));
                self.emit_guest_access(
                    arm64::load_store_register(bytes, false, VALUE, base, offset_reg, false),
                    entry.label,
                );
            }
        } else {
            self.emit_guest_access(arm64::ldr_q_reg(target_vr, base, offset_reg), entry.label);
            self.reverse_vector_into(target_vr, target_vr);
        }
        let join = self.bind_join_with_scratch(known);
        if let Some(vd) = load_vr_dst {
            self.commit_vr(vd, register);
        }
        self.push_handler_slow(
            entry,
            join,
            handler,
            word,
            pc,
            index,
            (load_vr_dst == Some(RESULT)).then(|| vr(register)),
        );
    }
}
