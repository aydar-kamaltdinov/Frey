// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Shared address translation and scalar PowerPC accesses (Book I). Both paths join with the
//! guest-endian value in the same register. Only successful accesses update RA.

use super::*;
use host::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Ordering {
    Plain,
    Acquire,
    Release,
}

impl Emitter<'_> {
    /// Record the exact instruction that can fault in the fastmem view.
    pub(super) fn emit_guest_access(&mut self, instruction: u32, slow: Label) {
        if self.fastmem {
            self.fault_sites.push((self.asm.code.len(), slow));
        }
        self.emit(instruction);
    }

    /// The effective address into ADDRESS (32 bits, zero-extended).
    pub(super) fn effective_address(&mut self, form: Form, word: u32) {
        match form {
            Form::Displacement | Form::DisplacementDs => {
                let displacement = match form {
                    Form::Displacement => simm16(word),
                    _ => ds14(word),
                };
                if ra(word) == 0 {
                    self.asm
                        .load_constant(false, ADDRESS, displacement as u32 as u64);
                } else {
                    // 32-bit operations on the register holding it: its low word
                    let a = self.src(ra(word), A);
                    self.add_constant(false, ADDRESS, a, displacement);
                }
            }
            Form::Indexed => {
                let b = self.src(rb(word), B);
                if ra(word) == 0 {
                    self.emit(arm64::logic_reg(false, Logic::Orr, false, ADDRESS, ZR, b));
                } else {
                    let a = self.src(ra(word), A);
                    self.emit(arm64::add_reg(false, ADDRESS, a, b, 0));
                }
            }
        }
    }

    /// Translates guest `ADDRESS` through the page table into a physical byte offset in `regs[1]`,
    /// branching to `entry` if unmapped, page-crossing (`cross_bytes > 1`), or protected.
    pub(super) fn translate_page_table(
        &mut self,
        [tmp_idx, dst, tmp_off, tmp_flag]: [Reg; 4],
        store: bool,
        cross_bytes: u32,
        entry: Label,
    ) {
        self.emit(arm64::lsr(false, tmp_idx, ADDRESS, PAGE_SHIFT));
        self.emit(arm64::load_store_register(
            4, true, dst, PAGES, tmp_idx, true,
        ));
        self.asm.compare_zero_to(dst, false, false, entry);
        self.emit(arm64::ubfx(false, tmp_off, ADDRESS, 0, PAGE_SHIFT));
        if cross_bytes > 1 {
            self.emit(arm64::cmp_imm(false, tmp_off, PAGE_BYTES - cross_bytes));
            self.asm.b_cond_to(cond::HI, entry);
        }
        self.emit(arm64::sub_imm(false, dst, dst, 1));
        self.emit(arm64::load_store_register(
            1, true, tmp_flag, CODE_PAGES, dst, false,
        ));
        if store && !self.native_reservations {
            self.check_tracked_store([tmp_idx, dst, tmp_off, tmp_flag], cross_bytes, entry);
        } else if store {
            self.asm.compare_zero_to(tmp_flag, false, true, entry);
        } else {
            // The slow path is beyond the reach of TBNZ
            self.emit(arm64::ubfx(
                false,
                tmp_flag,
                tmp_flag,
                crate::memory::PAGE_GPU_READ_BIT,
                1,
            ));
            self.asm.compare_zero_to(tmp_flag, false, true, entry);
        }
        self.emit(arm64::add_reg(true, dst, tmp_off, dst, PAGE_SHIFT));
    }

    /// The paged run guard drains stores that passed this test before a bit
    /// was set. Every other page protection still applies to the whole page.
    fn check_tracked_store(
        &mut self,
        [tmp, page, offset, flags]: [Reg; 4],
        cross_bytes: u32,
        slow: Label,
    ) {
        use crate::memory::{PAGE_STORE_TRAP, RESERVATION_GRANULE};
        const SHIFT: u32 = RESERVATION_GRANULE.trailing_zeros();
        const _: () = assert!(PAGE_BYTES / RESERVATION_GRANULE == u32::BITS);
        let clear = self.begin_conditional();
        self.asm.compare_zero_to(flags, false, false, clear);
        self.emit(arm64::cmp_imm(false, flags, u32::from(PAGE_STORE_TRAP)));
        self.asm.b_cond_to(cond::NE, slow);
        // Unaligned scalars may touch two granules. VMX stores, including
        // partial vectors, and dcbz stay inside one aligned 16/32/128-byte block.
        if cross_bytes > 1 {
            self.emit(arm64::ubfx(false, tmp, offset, 0, SHIFT));
            self.emit(arm64::cmp_imm(
                false,
                tmp,
                RESERVATION_GRANULE - cross_bytes,
            ));
            self.asm.b_cond_to(cond::HI, slow);
        }
        self.emit(arm64::ldr_x(tmp, CONTEXT, CONTEXT_RESERVATION_MASKS));
        self.asm.compare_zero_to(tmp, true, false, slow);
        self.emit(arm64::load_store_register(4, true, flags, tmp, page, true));
        self.emit(arm64::lsr(false, tmp, offset, SHIFT));
        self.emit(arm64::lsrv(false, flags, flags, tmp));
        self.asm.branch_on_bit(flags, 0, false, clear);
        self.asm.b_to(slow);
        self.end_conditional(clear);
    }

    /// Both ordered fastmem and reservation accesses need natural alignment.
    pub(super) fn check_alignment(&mut self, bytes: u32, unaligned: Label) {
        if bytes > 1 {
            self.emit(arm64::ubfx(false, T1, ADDRESS, 0, bytes.trailing_zeros()));
            self.asm.compare_zero_to(T1, false, true, unaligned);
        }
    }

    /// A single GPR's low word is already the entire effective address.
    /// Ordered accesses and update forms still need ADDRESS separately.
    fn fastmem_index(&self, access: Access, word: u32, ordering: Ordering) -> Option<usize> {
        if !self.fastmem || ordering != Ordering::Plain || access.update || access.float {
            return None;
        }
        match access.form {
            Form::Displacement if ra(word) != 0 && simm16(word) == 0 => Some(ra(word)),
            Form::DisplacementDs if ra(word) != 0 && ds14(word) == 0 => Some(ra(word)),
            Form::Indexed if ra(word) == 0 => Some(rb(word)),
            _ => None,
        }
    }

    pub(super) fn memory_access(
        &mut self,
        access: Access,
        word: u32,
        pc: u32,
        index: usize,
        poll_load: bool,
    ) {
        let started = self.asm.code.len();
        let ordering = self.access_ordering(access, ra(word), index);
        // note_poll reads ADDRESS after the load, even when RT overwrites RA.
        let direct_index = self
            .fastmem_index(access, word, ordering)
            .filter(|_| !poll_load);
        let offset = match direct_index {
            Some(base) => self.src(base, A),
            None => {
                self.effective_address(access.form, word);
                ADDRESS
            }
        };
        let data = self.access_register(access, rt(word));
        let entry = self.slow_entry();
        let known = self.save_scratch(|_| true);

        self.emit_access(access, ordering, data, offset, entry.label);
        let join = self.bind_join_with_scratch(known);
        if !access.store {
            self.finish_load(access, rt(word), data);
        }
        if access.update {
            self.store_gpr(ADDRESS, ra(word));
        }
        self.memory_words += self.asm.code.len() - started;
        self.memory_accesses += 1;
        self.slow.push(Slow::Access {
            entry,
            join,
            access,
            pc,
            index,
            ordering,
            direct_index,
            update_register: ra(word),
            data,
        });
    }

    fn access_ordering(&mut self, access: Access, base: usize, index: usize) -> Ordering {
        if access.float {
            return Ordering::Plain;
        }
        if !access.store {
            return match self.acquire_loads.get(index) {
                Some(true) => Ordering::Acquire,
                _ => Ordering::Plain,
            };
        }

        // A shared word or doubleword store also orders prior narrow writes and stack spills.
        if access.bytes < 4 || base == STACK_REGISTER || !super::super::ordered_stores() {
            Ordering::Plain
        } else if self.fastmem {
            Ordering::Release
        } else {
            self.emit(arm64::DMB_ISHST);
            Ordering::Plain
        }
    }

    fn access_register(&mut self, access: Access, register: usize) -> Reg {
        if !access.float {
            return if access.store {
                self.src(register, VALUE)
            } else {
                self.dst(register, VALUE)
            };
        }
        if access.store {
            let f = self.src_fpr(register, 0);
            if access.bytes == 4 && !access.fpr_bits {
                self.store_single_bits(f);
            } else {
                self.emit(arm64::fmov_double_to_general(VALUE, f));
            }
        }
        VALUE
    }

    fn emit_access(
        &mut self,
        access: Access,
        ordering: Ordering,
        data: Reg,
        offset: Reg,
        entry: Label,
    ) {
        let bytes = access.bytes;
        let (base, offset) = if self.fastmem {
            (SPARE, offset)
        } else if self.fast {
            self.translate_page_table([T0, T1, T2, T3], access.store, bytes, entry);
            (PHYSICAL, T1)
        } else {
            self.asm.b_to(entry);
            return;
        };

        // Page translation uses T3. Swap only afterwards and keep the original
        // store source intact for a fault or a misaligned release.
        let swap = bytes > 1 && !access.reversed;
        let operand = if access.store && swap {
            self.emit(arm64::rev(bytes, T3, data));
            T3
        } else {
            data
        };
        let instruction = if self.fastmem && ordering != Ordering::Plain {
            self.aligned_fastmem_address(bytes, entry);
            if ordering == Ordering::Release {
                arm64::stlr(bytes == 8, operand, T1)
            } else {
                arm64::load_acquire(bytes, rcpc(), operand, T1)
            }
        } else if self.fastmem && offset != ADDRESS {
            arm64::load_store_uxtw(bytes, !access.store, operand, base, offset)
        } else {
            arm64::load_store_register(bytes, !access.store, operand, base, offset, false)
        };
        self.emit_guest_access(instruction, entry);
        if !self.fastmem && ordering == Ordering::Acquire {
            self.emit(arm64::DMB_ISHLD);
        }
        if !access.store && swap {
            self.emit(arm64::rev(bytes, data, data));
        }
    }

    fn finish_load(&mut self, access: Access, register: usize, data: Reg) {
        if access.float {
            let d = self.dst_fpr(register, 0);
            if access.bytes == 4 {
                self.load_single_bits(d);
            } else {
                self.emit(arm64::fmov_general_to_double(d, data));
            }
            self.commit_fpr(d, register);
        } else {
            if access.signed {
                self.emit(arm64::sign_extend(data, data, access.bytes * 8));
            }
            self.commit(data, register);
        }
    }

    /// T1 = the host address of ADDRESS in the fastmem reservation, for the loads and stores
    /// with acquire and release, which need it aligned; `unaligned` otherwise
    fn aligned_fastmem_address(&mut self, bytes: u32, unaligned: Label) {
        self.check_alignment(bytes, unaligned);
        self.emit(arm64::add_reg(true, T1, SPARE, ADDRESS, 0));
    }

    /// stfs: FPR `f` narrowed to a single in VALUE's low word, as the interpreter's
    /// `double_to_single_bits`: FCVT rounds by FPCR, which follows FPSCR[RN], but makes a
    /// signaling NaN quiet, so a NaN goes to `Slow::SingleBits` for the selection by bits.
    /// The test reads `f`, not FCVT's result, so it does not wait for the conversion.
    fn store_single_bits(&mut self, f: Reg) {
        use host::*;
        self.emit(arm64::fcvt_double_to_single(NARROWED, f));
        self.emit(arm64::fcmp(f, f));
        self.emit(arm64::fmov_to_general(VALUE, NARROWED));
        self.single_nan_repair(f, false);
    }

    /// stfs out of line, for a NaN: VALUE's low word = FPR `f`'s sign, the exponent's top bit
    /// and the next 30 bits (Book I 4.6.3)
    pub(super) fn emit_double_to_single_bits(&mut self, f: Reg) {
        use host::*;
        self.emit(arm64::fmov_double_to_general(VALUE, f));
        self.emit(arm64::lsr(true, T1, VALUE, FRACTION_WIDTH_DIFFERENCE));
        self.emit(arm64::lsr(true, VALUE, VALUE, 32));
        self.emit(arm64::bfi(false, VALUE, T1, 0, 30));
    }

    /// lfs: the single in VALUE's low word widened into FPR `d`, as the interpreter's
    /// `single_bits_to_double`. FCVT is exact but makes a signaling NaN quiet: a NaN goes to
    /// `Slow::SingleBits`, which puts back the quiet bit from the loaded word.
    fn load_single_bits(&mut self, d: Reg) {
        use host::*;
        self.emit(arm64::fmov_from_general(NARROWED, VALUE));
        // The single compared, not the double: the test need not wait for the conversion
        self.emit(arm64::fcmp_single(NARROWED, NARROWED));
        self.emit(arm64::fcvt_single_to_double(d, NARROWED));
        self.single_nan_repair(d, true);
    }

    fn single_nan_repair(&mut self, fpr: Reg, load: bool) {
        let entry = self.asm.label();
        self.asm.b_cond_to(cond::VS, entry);
        // Only a load writes the FPR. A store must preserve its source.
        let changed = [(false, VALUE), (false, T1), (true, NARROWED), (true, fpr)];
        let join = self.asm.repair_join(&changed[..if load { 4 } else { 3 }]);
        self.slow.push(Slow::SingleBits {
            entry,
            join,
            load,
            fpr,
        });
    }

    /// lfs out of line, for a NaN: FPR `d`'s quiet bit from VALUE's word
    pub(super) fn emit_single_nan_bits(&mut self, d: Reg) {
        use host::*;
        self.emit(arm64::fmov_double_to_general(T1, d));
        self.emit(arm64::ubfx(false, VALUE, VALUE, SINGLE_QUIET_BIT, 1));
        self.emit(arm64::bfi(true, T1, VALUE, DOUBLE_QUIET_BIT, 1));
        self.emit(arm64::fmov_general_to_double(d, T1));
    }
}
