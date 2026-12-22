// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PowerPC conditional branches (Book I, branch instructions). Sample indirect
//! targets before updating LR or CTR. Only an immediate side exit can use NZCV:
//! the block budget check overwrites it before chaining.

use super::*;

/// C and cached guest registers survive retirement and budget checks.
#[derive(Clone, Copy)]
pub(super) struct BranchFlag {
    reg: Reg,
    bit: Option<u32>,
    nonzero: bool,
}

impl BranchFlag {
    /// A CSEL or a distant side exit needs an isolated flag in a W register.
    fn into_word(self, asm: &mut Assembler) -> Self {
        let Some(bit) = self.bit else { return self };
        asm.emit(arm64::ubfx(false, host::C, self.reg, bit, 1));
        Self {
            reg: host::C,
            bit: None,
            ..self
        }
    }

    pub(super) fn branch(self, asm: &mut Assembler, taken: bool, target: Label) {
        let set = self.nonzero == taken;
        match self.bit {
            Some(bit) => asm.branch_on_bit(self.reg, bit, set, target),
            None => asm.compare_zero_to(self.reg, false, set, target),
        }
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

    /// Single tests can branch directly on the low CTR word or a CR bit.
    fn branch_flag(&mut self, word: u32, decrement: bool) -> BranchFlag {
        use host::*;
        let bo = bo(word);
        match (decrement, bo & BO_IGNORE_CONDITION == 0) {
            (true, false) => {
                return BranchFlag {
                    reg: self.decrement_ctr(C),
                    bit: None,
                    nonzero: bo & BO_CTR_ZERO == 0,
                }
            }
            (false, true) => {
                return BranchFlag {
                    reg: self.src(CR_GUEST, C),
                    bit: Some(31 - bi(word)),
                    nonzero: bo & BO_CONDITION_VALUE != 0,
                };
            }
            (false, false) => {
                self.emit(arm64::movz(false, C, 1, 0));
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
                let cr = self.src(CR_GUEST, B);
                self.emit(arm64::ubfx(false, B, cr, 31 - bi(word), 1));
                if bo & BO_CONDITION_VALUE == 0 {
                    self.emit(arm64::eor_one(B, B));
                }
                self.emit(arm64::logic_reg(false, Logic::And, false, C, C, B));
            }
        }
        BranchFlag {
            reg: C,
            bit: None,
            nonzero: true,
        }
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
            // The inverted branch skips just the loop back edge. A taken
            // side exit targets a separate cold path beyond TBZ range.
            BranchTest::Flag(flag) if invert => flag.branch(self.asm, false, target),
            BranchTest::Flag(flag) => flag.into_word(self.asm).branch(self.asm, true, target),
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

    /// A taken bc (LK = 0) either repeats a local loop or exits to another block.
    pub(super) fn side_exit_branch(
        &mut self,
        word: u32,
        pc: u32,
        index: usize,
        prev_cr_flags: Option<LiveCrFlags>,
    ) {
        let bo = bo(word);
        let target = target(word, pc);
        let decrement = bo & BO_KEEP_CTR == 0;
        let test = match Self::direct_branch_cond(word, prev_cr_flags) {
            Some(condition) => BranchTest::Condition(condition),
            None => BranchTest::Flag(self.branch_flag(word, decrement)),
        };
        let entry = self.slow_entry();
        let back_edge = self
            .loop_heads
            .iter()
            .enumerate()
            .find(|(_, head)| head.head == target)
            .and_then(|(at, head)| head.entry.map(|entry| (at, entry)));
        let Some((at, head)) = back_edge else {
            self.emit_branch_test(test, false, entry.label);
            self.slow.push(Slow::SideExit {
                entry,
                target,
                executed: index + 1,
            });
            return;
        };

        self.check_loop_entry(at, head);
        let known = self.asm.snapshot();
        let not_taken = self.begin_conditional();
        self.emit_branch_test(test, true, not_taken);
        // Retire one iteration. The prefix counts towards the limit but is
        // charged only once, on exit (including the normal fallthrough).
        let prefix = (target.wrapping_sub(self.start) / 4) as usize;
        let total = self.retire_block(index + 1, prefix);
        self.compare_limit(total);
        self.asm.b_cond_to(cond::HS, entry.label);
        self.emit_cache_for_head(at);
        self.asm.b_to(head.label);
        self.end_conditional(not_taken);
        self.asm.restore(known, &[]);
        // The limit was already reached. Return without another budget test
        // or a lookup of the block we just left.
        self.slow.push(Slow::Return {
            entry,
            next: target,
            pending: prefix,
        });
    }

    pub(super) fn branch_conditional(&mut self, mnemonic: &str, word: u32, pc: u32) {
        use host::*;
        let bo = bo(word);
        let decrement = bo & BO_KEEP_CTR == 0 && mnemonic != "bcctr";
        let not_taken = pc.wrapping_add(4);
        let taken = (mnemonic == "bc").then(|| target(word, pc));
        if taken.is_none() {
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
        if let Some(target) = taken.filter(|_| !STATIC_BRANCH_ENDS.with(|on| *on)) {
            let flag = flag.into_word(self.asm);
            self.asm.load_constant(false, E, u64::from(target));
            self.asm.load_constant(false, D, u64::from(not_taken));
            self.emit(arm64::cmp_imm(false, flag.reg, 0));
            let when = if flag.nonzero { cond::NE } else { cond::EQ };
            self.emit(arm64::csel(false, C, E, D, when));
            self.end = Some(BlockEnd::Indirect);
            return;
        }
        self.end = Some(BlockEnd::Branch {
            taken,
            not_taken,
            flag,
        });
    }
}
