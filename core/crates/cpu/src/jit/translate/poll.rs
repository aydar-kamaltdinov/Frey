// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Observe the load behind a backwards counter comparison. The scheduler
//! verifies the producer separately. Every guest instruction still runs.

use super::{arm64, host, Decoded, Emitter, ThreadState, COMPARE_DOUBLEWORD, SIDE_EXITS};
use crate::isa::fields::{bd, bi, bit21, bit30, bit31, bo, crfd, ra, rb, rt};
use std::mem::offset_of;

const DISTANCE_BRANCH: usize = 3;
const ADDRESS_OFFSET: u32 = offset_of!(ThreadState, poll_load) as u32;

/// Let the normal hint handler return to the worker before a load feeding
/// a conditional branch back across the hint. This is a dispatch boundary
/// only. The worker must execute the path, including any exit or store.
pub(super) fn load_branch_after_hint(tail: &[(u32, Decoded)]) -> bool {
    let [(load, l), (cmp, c), (branch, b), ..] = tail else {
        return false;
    };
    let (load, cmp, branch) = (*load, *cmp, *branch);
    matches!(l.mnemonic, "ld" | "lwz" | "lwzx")
        && match c.mnemonic {
            "cmpi" | "cmpli" => ra(cmp) == rt(load),
            "cmp" | "cmpl" => ra(cmp) == rt(load) || rb(cmp) == rt(load),
            _ => false,
        }
        && b.mnemonic == "bc"
        && matches!(bo(branch), 4 | 12)
        && bi(branch) / 4 == crfd(cmp)
        && !bit30(branch)
        && !bit31(branch)
        && bd(branch) <= -12
}

/// Return the index of the conditional branch whose fallthrough cancels
/// this observation. A candidate alone never permits a wait.
pub(super) fn counter_branch(tail: &[(u32, Decoded)], pc: u32) -> Option<usize> {
    if counter_loop(tail, pc) {
        return Some(DISTANCE_BRANCH);
    }
    if let Some(retry) = masked_counter(tail, pc) {
        return Some(retry);
    }

    // lwz value,...; cmplw value,previous; beq retry. Either operand
    // order is valid. The back edge must cross the load, and the worker
    // still requires an explicit hint and proof of a GPU publication.
    let [(load, l), (cmp, c), (branch, b), ..] = tail else {
        return None;
    };
    let (load, cmp, branch) = (*load, *cmp, *branch);
    const EQUALITY_BRANCH: usize = 2;
    ((l.mnemonic, c.mnemonic, b.mnemonic) == ("lwz", "cmpl", "bc")
        && (rt(load) == ra(cmp)) != (rt(load) == rb(cmp))
        && cmp & COMPARE_DOUBLEWORD == 0
        && bi(branch) == crfd(cmp) * 4 + 2
        && bo(branch) == 12
        && !bit30(branch)
        && !bit31(branch)
        && bd(branch) < -(EQUALITY_BRANCH as i64 * 4)
        && SIDE_EXITS.with(|on| *on)
        && !(0..=EQUALITY_BRANCH)
            .any(|i| super::super::trace::traced(pc.wrapping_add(i as u32 * 4))))
    .then_some(EQUALITY_BRANCH)
}

/// A circular buffer can pack its position and wrap count into one
/// word. Follow only comparisons derived from that word. A forward guard
/// must leave the entire test, and all retries must go to the same header.
/// Never follow another load, a call or a store in the predicate.
fn masked_counter(tail: &[(u32, Decoded)], pc: u32) -> Option<usize> {
    let [(load, l), (sub, s), (_, mask), ..] = tail else {
        return None;
    };
    if (l.mnemonic, s.mnemonic, mask.mnemonic) != ("lwz", "subf", "rlwinm")
        || bit21(*sub)
        || bit31(*sub)
        || rt(*load) != ra(*sub)
        || ra(*sub) == rb(*sub)
        || !SIDE_EXITS.with(|on| *on)
        || super::super::trace::traced(pc)
        || super::super::trace::traced(pc.wrapping_add(4))
    {
        return None;
    }
    let mut derived = (1u32 << rt(*load)) | (1u32 << rt(*sub));
    let mut cr = None;
    let mut exit = None;
    let mut header = None;
    let mut last_retry = None;
    for (i, &(word, ref decoded)) in tail.iter().enumerate().skip(2) {
        let offset = i as i64 * 4;
        if exit.is_some_and(|end| offset >= end)
            || super::super::trace::traced(pc.wrapping_add(offset as u32))
        {
            break;
        }
        let source = |r: usize| derived & (1 << r) != 0;
        match decoded.mnemonic {
            "rlwinm" if source(rt(word)) => {
                derived |= 1 << ra(word);
                cr = bit31(word).then_some(0);
            }
            "cmpl" if source(ra(word)) != source(rb(word)) && word & COMPARE_DOUBLEWORD == 0 => {
                cr = Some(crfd(word))
            }
            "cmpli" if source(ra(word)) && word & COMPARE_DOUBLEWORD == 0 => cr = Some(crfd(word)),
            "bc" if cr.take() == Some(bi(word) / 4)
                && bi(word) % 4 != 3
                && matches!(bo(word), 4 | 12)
                && !bit30(word)
                && !bit31(word) =>
            {
                let target = offset + bd(word);
                if target < 0 && *header.get_or_insert(target) == target {
                    last_retry = Some(i);
                } else if target > offset && *exit.get_or_insert(target) == target {
                    continue;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    last_retry
}

/// lwz value,...; subf distance,value,base; cmplw target,distance; blt retry.
/// Only direct non-linking side exits have a fallthrough we can instrument here.
pub(super) fn counter_loop(tail: &[(u32, Decoded)], pc: u32) -> bool {
    let [(load, l), (sub, s), (cmp, c), (branch, b), ..] = tail else {
        return false;
    };
    let (load, sub, cmp, branch) = (*load, *sub, *cmp, *branch);
    (l.mnemonic, s.mnemonic, c.mnemonic, b.mnemonic) == ("lwz", "subf", "cmpl", "bc")
        && !bit21(sub)
        && !bit31(sub)
        && rt(load) == ra(sub)
        && rt(load) != rb(sub)
        && rb(cmp) == rt(sub)
        && ra(cmp) != rt(sub)
        && ra(cmp) != rt(load)
        && cmp & COMPARE_DOUBLEWORD == 0
        && bi(branch) == crfd(cmp) * 4
        && bo(branch) == 12
        && !bit30(branch)
        && !bit31(branch)
        && bd(branch) <= -(DISTANCE_BRANCH as i64 * 4)
        // A direct retry must still address the same word. A longer loop
        // may reload the base before lwz; the scheduler checks the actual pair.
        && (bd(branch) != -(DISTANCE_BRANCH as i64 * 4)
            || ra(load) == 0
            || (ra(load) != rt(load) && ra(load) != rt(sub)))
        && SIDE_EXITS.with(|on| *on)
        && !(0..=DISTANCE_BRANCH).any(|i| super::super::trace::traced(pc.wrapping_add(i as u32 * 4)))
}

impl Emitter<'_> {
    /// A taken counter branch may have chained straight back to this hint.
    /// Give the worker a chance to check the producer before repeating it.
    /// The hint itself has not retired. The fallthrough clears the candidate
    /// in clear_poll, so a completed poll keeps running in generated code.
    pub(super) fn check_poll_at_hint(&mut self, pc: u32, index: usize) {
        let entry = self.slow_entry();
        self.emit(arm64::ldr_w(host::A, host::STATE, ADDRESS_OFFSET));
        self.asm.compare_zero_to(host::A, false, true, entry.label);
        self.slow.push(super::Slow::Return {
            entry,
            next: pc,
            pending: index,
            return_to: self.exit_one,
        });
    }

    pub(super) fn note_poll(&mut self, register: usize) {
        // ADDRESS survives the slow load helper, even if the load replaced its base GPR.
        let data = self.src(register, host::VALUE);
        self.emit(arm64::str_w(host::ADDRESS, host::STATE, ADDRESS_OFFSET));
        self.emit(arm64::str_w(data, host::STATE, ADDRESS_OFFSET + 4));
    }

    pub(super) fn clear_poll(&mut self) {
        self.emit(arm64::str_w(arm64::ZR, host::STATE, ADDRESS_OFFSET));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_only_a_branch_using_the_loaded_value_and_crossing_the_hint() {
        let mut code = [
            (0xe8a3_0000, "ld"),
            (0x2c25_0000, "cmpi"),
            (0x4082_fff4, "bc"),
        ]
        .map(|(word, mnemonic)| {
            (
                word,
                Decoded {
                    mnemonic,
                    handler: 0,
                },
            )
        });
        assert!(load_branch_after_hint(&code));
        assert!(!load_branch_after_hint(&code[..2]));
        for (index, mask) in [
            (1, 1 << 16), // another GPR
            (2, 4 << 16), // another CR field
            (2, 1),       // linking branch
            (2, 2),       // absolute branch
            (2, 0x000c),  // branch to load, bypassing hint
            (2, 4 << 21), // counted branch
        ] {
            code[index].0 ^= mask;
            assert!(!load_branch_after_hint(&code));
            code[index].0 ^= mask;
        }
    }

    #[test]
    fn equality_poll_requires_a_distinct_operand_and_a_relative_retry() {
        if !SIDE_EXITS.with(|on| *on) {
            return;
        }
        let code = [
            (0x80c5_0004, "lwz"),  // lwz r6,4(r5)
            (0x7d09_3040, "cmpl"), // cmplw cr2,r9,r6
            (0x418a_fff4, "bc"),   // beq cr2, retry before lwz
        ]
        .map(|(word, mnemonic)| {
            (
                word,
                Decoded {
                    mnemonic,
                    handler: 0,
                },
            )
        });
        assert_eq!(counter_branch(&code, 0), Some(2));
        for (index, mask) in [
            (1, 1 << 11),       // loaded register not used
            (1, (9 ^ 6) << 16), // same register compared with itself
            (1, 1 << 21),       // doubleword
            (2, 1 << 16),       // another condition
            (2, 4 << 16),       // another CR field
            (2, 8 << 21),       // branch if different
            (2, 1),             // linking
            (2, 2),             // absolute
            (2, 0xfff0),        // forwards
        ] {
            let mut other = code.each_ref().map(|(word, d)| {
                (
                    *word,
                    Decoded {
                        mnemonic: d.mnemonic,
                        handler: 0,
                    },
                )
            });
            other[index].0 ^= mask;
            assert_eq!(counter_branch(&other, 0), None);
        }
    }

    #[test]
    fn only_observe_an_unsigned_distance_with_a_matching_back_edge() {
        if !SIDE_EXITS.with(|on| *on) {
            return;
        }
        let make_code = || {
            [
                (0x80c5_0004, "lwz"),
                (0x7ce6_4050, "subf"),
                (0x7d09_3840, "cmpl"),
                (0x4188_fff4, "bc"),
            ]
            .map(|(word, mnemonic)| {
                (
                    word,
                    Decoded {
                        mnemonic,
                        handler: 0,
                    },
                )
            })
        };
        assert!(counter_loop(&make_code(), 0));
        for (index, mask) in [
            (0, 3 << 16), // lwz overwrites the next load's base
            (0, 2 << 16), // subf overwrites the next load's base
            (1, 1 << 16), // subtract a different register
            (1, 0x400),   // OE
            (1, 1),       // Rc
            (2, 1 << 11), // compare a different register
            (2, 1 << 21), // cmpld
            (3, 1 << 16), // test GT
            (3, 4 << 16), // different CR field
            (3, 1),       // link
            (3, 2),       // absolute
            (3, 0xfff0),  // forward
        ] {
            let mut changed = make_code();
            changed[index].0 ^= mask;
            assert!(!counter_loop(&changed, 0), "index {index} mask {mask:x}");
        }
    }
}
