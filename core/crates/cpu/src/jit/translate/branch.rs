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
    /// A CSEL needs an isolated flag in a W register.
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

/// Possible results of the compare on one edge of a conditional branch.
#[derive(Clone, Copy)]
pub(super) enum Comparison {
    Equal,
    Greater,
    Less,
    NotEqual { less: u32 },
    NotLess,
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
    /// With a pinned CR and an adjacent forward bc, branch on NZCV first.
    /// Each edge then knows either the result or a pair of adjacent entries
    /// in Context::comparison. No new branches or extra retirement points.
    /// Return the native start of the bc for the guest instruction map.
    pub(super) fn compare_branch(
        &mut self,
        tail: &[(u32, Decoded)],
        index: usize,
        in_poll: bool,
    ) -> Option<u32> {
        use Comparison::*;
        let [(word, cmp), (branch, b), ..] = tail else {
            return None;
        };
        let (word, branch) = (*word, *branch);
        let pc = self.pc.wrapping_add(4);
        if b.mnemonic != "bc"
            || !matches!(cmp.mnemonic, "cmp" | "cmpl" | "cmpi" | "cmpli")
            || in_poll
            || self.layout.pinned(CR_GUEST).is_none()
            || !SIDE_EXITS.with(|on| *on)
            || bit30(branch)
            || bit31(branch)
            || bd(branch) <= 0
            || bo(branch) & (BO_KEEP_CTR | BO_IGNORE_CONDITION) != BO_KEEP_CTR
            || bi(branch) >> 2 != crfd(word)
            || self.loop_heads.iter().any(|head| head.head == pc)
            || super::super::trace::traced(self.pc)
            || super::super::trace::traced(pc)
        {
            return None;
        }
        let bit = bi(branch) & 3;
        let zero = cmp.mnemonic == "cmpli" && uimm16(word) == 0;
        // Testing GT otherwise leaves EQ or LT, which are not adjacent in
        // the comparison table. Keep the ordinary path for that and SO.
        if !matches!((zero, bit), (true, 1 | 2) | (false, 0 | 2)) {
            return None;
        }
        self.last_cr_flags = None;
        let entry = self.slow_entry();
        let positive = bo(branch) & BO_CONDITION_VALUE != 0;
        let (taken, fallthrough) = if zero {
            // Unsigned comparison against zero can only give GT or EQ.
            let a = self.src(ra(word), host::A);
            let nonzero = (bit == 1) == positive;
            self.asm
                .compare_zero_to(a, word & COMPARE_DOUBLEWORD != 0, nonzero, entry.label);
            if nonzero {
                (Greater, Equal)
            } else {
                (Equal, Greater)
            }
        } else {
            let less = self.compare_flags(cmp.mnemonic, word).less;
            let (condition, yes, no) = if bit == 0 {
                (less, Less, NotLess)
            } else {
                (cond::EQ, Equal, NotEqual { less })
            };
            self.asm.b_cond_to(
                if positive {
                    condition
                } else {
                    cond::invert(condition)
                },
                entry.label,
            );
            if positive {
                (yes, no)
            } else {
                (no, yes)
            }
        };
        let branch_start = (self.asm.code.len() - 1) as u32;
        let field = crfd(word);
        self.slow.push(Slow::SideExit {
            entry,
            target: target(branch, pc),
            executed: index + 2,
            clear_poll: false,
            comparison: Some((field, taken)),
        });
        self.write_branch_comparison(field, fallthrough);
        Some(branch_start)
    }

    /// Cache spills at a side exit preserve NZCV. Consume it before SUBS
    /// charges the block. The comparison bytes already include XER.SO.
    pub(super) fn write_branch_comparison(&mut self, field: u32, result: Comparison) {
        use host::{C, CONTEXT};
        use Comparison::*;
        let (index, increment) = match result {
            Equal => (0, None),
            Greater => (1, None),
            Less => (2, None),
            NotLess => (0, Some(cond::NE)),       // EQ or GT
            NotEqual { less } => (1, Some(less)), // GT or LT
        };
        let base = if let Some(condition) = increment {
            self.emit(arm64::cinc(true, C, CONTEXT, condition));
            C
        } else {
            CONTEXT
        };
        self.emit(arm64::ldrb(C, base, index));
        self.set_cr_field(field, C);
    }

    /// LR = the next instruction, for LK = 1.
    pub(super) fn link(&mut self, word: u32, pc: u32) {
        if bit31(word) {
            self.asm.load_constant(false, LR, pc.wrapping_add(4) as u64);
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
            // Side exits follow the main path of at most `MAX_BLOCK_INSTRUCTIONS`, within
            // reach of TBZ.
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

    /// A taken bc (LK = 0) either repeats a local loop or exits to another block.
    pub(super) fn side_exit_branch(
        &mut self,
        word: u32,
        pc: u32,
        index: usize,
        prev_cr_flags: Option<LiveCrFlags>,
        in_poll: bool,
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
                clear_poll: in_poll && target > pc,
                comparison: None,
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
        self.retire_block(index + 1, prefix);
        self.asm.b_cond_to(self.budget_reached(), entry.label);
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
            return_to: self.return_zero,
        });
    }

    pub(super) fn branch_conditional(&mut self, mnemonic: &str, word: u32, pc: u32) {
        use host::*;
        let bo = bo(word);
        let decrement = bo & BO_KEEP_CTR == 0 && mnemonic != "bcctr";
        let not_taken = pc.wrapping_add(4);
        let taken = (mnemonic == "bc").then(|| target(word, pc));
        if taken.is_none() {
            let source = if mnemonic == "bclr" {
                LR
            } else {
                self.load_ctr(E);
                E
            };
            // bclrl takes its target from the old LR, even when LK is set.
            if !decrement && bo & BO_IGNORE_CONDITION != 0 {
                self.emit(arm64::clear_low_bits(C, source, 2));
                self.link(word, pc);
                self.end = Some(BlockEnd::Indirect);
                return;
            }
            self.emit(arm64::clear_low_bits(E, source, 2));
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
