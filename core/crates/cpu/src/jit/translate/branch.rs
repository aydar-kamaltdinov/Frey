// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PowerPC conditional branches (Book I, branch instructions). Sample indirect
//! targets before updating LR or CTR. Only an immediate side exit can use NZCV:
//! the block budget check overwrites it before chaining.

use super::*;

/// A 32-bit test in C or the cached CTR. Neither is overwritten by the
/// retirement and budget checks before a block-ending branch.
#[derive(Clone, Copy)]
pub(super) struct BranchFlag {
    reg: Reg,
    nonzero: bool,
}

impl BranchFlag {
    pub(super) fn branch(self, asm: &mut Assembler, taken: bool, target: Label) {
        asm.compare_zero_to(self.reg, false, self.nonzero == taken, target);
    }
}

enum BranchTest {
    Condition(u32),
    Flag(BranchFlag),
}

fn target(word: u32, pc: u32) -> u32 {
    let displacement = bd(word) as u32;
    if bit30(word) {
        displacement
    } else {
        pc.wrapping_add(displacement)
    }
}

impl Emitter<'_> {
    /// LR = the next instruction, for LK = 1.
    pub(super) fn link(&mut self, word: u32, pc: u32) {
        if bit31(word) {
            self.asm
                .load_constant(true, host::A, pc.wrapping_add(4) as u64);
            self.emit(arm64::str_x(host::A, host::STATE, lr()));
        }
    }

    /// Single tests can branch directly on the low CTR word or extracted CR bit.
    fn branch_flag(&mut self, word: u32, decrement: bool) -> BranchFlag {
        use host::*;
        let bo = bo(word);
        let nonzero = match (decrement, bo & BO_IGNORE_CONDITION == 0) {
            (true, false) => {
                return BranchFlag {
                    reg: self.decrement_ctr(C),
                    nonzero: bo & BO_CTR_ZERO == 0,
                }
            }
            (false, true) => {
                let cr = self.src_cr(B);
                self.emit(arm64::ubfx(false, C, cr, 31 - bi(word), 1));
                bo & BO_CONDITION_VALUE != 0
            }
            (false, false) => {
                self.emit(arm64::movz(false, C, 1, 0));
                true
            }
            (true, true) => {
                let r = self.decrement_ctr(A);
                self.emit(arm64::cmp_imm(false, r, 0));
                let when = if bo & BO_CTR_ZERO != 0 {
                    cond::EQ
                } else {
                    cond::NE
                };
                self.emit(arm64::cset(C, when));
                let cr = self.src_cr(B);
                self.emit(arm64::ubfx(false, B, cr, 31 - bi(word), 1));
                if bo & BO_CONDITION_VALUE == 0 {
                    self.emit(arm64::eor_one(B, B));
                }
                self.emit(arm64::logic_reg(false, Logic::And, false, C, C, B));
                true
            }
        };
        BranchFlag { reg: C, nonzero }
    }

    /// When `bc` immediately follows a compare of the same CR field (`LT`, `GT`, or `EQ`) without
    /// decrementing `CTR`, host `NZCV` flags still hold that comparison directly.
    fn direct_branch_cond(word: u32, flags: Option<LiveCrFlags>) -> Option<u32> {
        let flags = flags?;
        let bo = bo(word);
        if bo & BO_KEEP_CTR == 0 || bo & BO_IGNORE_CONDITION != 0 {
            return None;
        }
        let bit = bi(word);
        if (bit >> 2) != flags.field {
            return None;
        }
        let base = match bit & 3 {
            0 => flags.less,
            // After arithmetic, positive means !N && !Z. Read the CR bit instead.
            1 if flags.less == cond::LT => cond::GT,
            1 if flags.less == cond::LO => cond::HI,
            2 => cond::EQ,
            _ => return None,
        };
        Some(if bo & BO_CONDITION_VALUE != 0 {
            base
        } else {
            cond::invert(base)
        })
    }

    fn emit_branch_test(&mut self, test: BranchTest, invert: bool, target: Label) {
        match test {
            BranchTest::Condition(condition) => {
                let chosen = if invert {
                    cond::invert(condition)
                } else {
                    condition
                };
                self.asm.b_cond_to(chosen, target);
            }
            BranchTest::Flag(flag) => flag.branch(self.asm, !invert, target),
        }
    }

    /// Record only assumptions invalidated by this back edge for the next pass.
    fn check_loop_entry(&mut self, at: usize, head: LoopEntry) {
        let lost_ready = head.flush_ready && !self.vscr_flush_ready;
        if !lost_ready
            && head.flushed.within(&self.flushed_vrs)
            && head.quiet.within(&self.quiet_vrs)
        {
            return;
        }
        self.lost_at_heads
            .resize(self.loop_heads.len(), (FlushedVectors::default(), false));
        let lost = &mut self.lost_at_heads[at];
        lost.0
            .add_all(&head.flushed.missing_from(&self.flushed_vrs));
        lost.0.add_all(&head.quiet.missing_from(&self.quiet_vrs));
        lost.1 |= lost_ready;
    }

    /// bc (LK = 0) leaving the block when taken (`Slow::SideExit`), falling through in it
    pub(super) fn side_exit_branch(
        &mut self,
        word: u32,
        pc: u32,
        index: usize,
        prev_cr_flags: Option<LiveCrFlags>,
    ) {
        use host::*;
        let bo = bo(word);
        let target = target(word, pc);
        let decrement = bo & BO_KEEP_CTR == 0;
        let test = match Self::direct_branch_cond(word, prev_cr_flags) {
            Some(condition) => BranchTest::Condition(condition),
            None => BranchTest::Flag(self.branch_flag(word, decrement)),
        };
        let entry = self.slow_entry();
        // A branch back to a loop head of this block: straight there while the quantum
        // lasts, its instructions counted as each iteration begins (the block's own count at
        // its end covers the first pass); past the limit, out through the side exit
        let back_edge = self
            .loop_heads
            .iter()
            .enumerate()
            .find(|(_, head)| head.head == target)
            .and_then(|(at, head)| head.entry.map(|entry| (at, entry)));
        if let Some((at, head)) = back_edge {
            self.check_loop_entry(at, head);
            let iteration = index + 1 - (target.wrapping_sub(self.start) / 4) as usize;
            let known = self.asm.snapshot();
            let not_taken = self.begin_conditional();
            self.emit_branch_test(test, true, not_taken);
            // The preheader is retired at block exit. It still counts towards the
            // current budget, but only the loop body repeats on the next pass.
            let count = if self.counter_in_register() {
                RETIRED
            } else {
                self.emit(arm64::ldr_x(A, STATE, retired()));
                A
            };
            self.add_constant(true, D, count, (index + 1) as i64);
            self.compare_limit(D);
            self.asm.b_cond_to(cond::HS, entry.label);
            self.emit_cache_for_head(at);
            self.add_constant(true, count, count, iteration as i64);
            if !self.counter_in_register() {
                self.emit(arm64::str_x(count, STATE, retired()));
            }
            self.asm.b_to(head.label);
            self.end_conditional(not_taken);
            // Only the not-taken way reaches here, before anything above changed
            self.asm.restore(known, &[]);
        } else {
            self.emit_branch_test(test, false, entry.label);
        }
        self.slow.push(Slow::SideExit {
            entry,
            target,
            executed: index + 1,
        });
    }

    pub(super) fn branch_conditional(&mut self, mnemonic: &str, word: u32, pc: u32) {
        use host::*;
        let bo = bo(word);
        let decrement = bo & BO_KEEP_CTR == 0 && mnemonic != "bcctr";
        let not_taken = pc.wrapping_add(4);
        let taken = (mnemonic == "bc").then(|| target(word, pc));
        if let Some(address) = taken {
            if STATIC_BRANCH_ENDS.with(|on| *on) {
                let flag = self.branch_flag(word, decrement);
                self.link(word, pc);
                self.end = Some(BlockEnd::StaticBranch {
                    taken: address,
                    not_taken,
                    flag,
                });
                return;
            }
            self.asm.load_constant(false, E, address as u64);
        } else {
            if mnemonic == "bclr" {
                self.emit(arm64::ldr_x(E, STATE, lr()));
            } else {
                self.load_ctr(E);
            }
            if !decrement && bo & BO_IGNORE_CONDITION != 0 {
                self.emit(arm64::clear_low_bits(C, E, 2));
                self.link(word, pc);
                self.end = Some(BlockEnd::Indirect);
                return;
            }
            self.emit(arm64::clear_low_bits(E, E, 2));
        }
        let flag = self.branch_flag(word, decrement);
        self.link(word, pc);
        self.asm.load_constant(false, D, not_taken as u64);
        self.emit(arm64::cmp_imm(false, flag.reg, 0));
        let when = if flag.nonzero { cond::NE } else { cond::EQ };
        self.emit(arm64::csel(false, E, E, D, when));
        self.emit(arm64::str_w(E, STATE, super::pc()));
        self.end = Some(BlockEnd::Branch {
            taken,
            not_taken,
            flag,
        });
    }
}
