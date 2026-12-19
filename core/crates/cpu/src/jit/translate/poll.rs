// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Observe the load behind a backwards unsigned distance comparison. The scheduler
//! verifies the producer separately. Every guest instruction still runs.

use super::{arm64, host, Decoded, Emitter, ThreadState, COMPARE_DOUBLEWORD, SIDE_EXITS};
use crate::isa::fields::{bd, bi, bit21, bit30, bit31, bo, crfd, ra, rb, rt};
use std::mem::offset_of;

pub(super) const BRANCH: usize = 3;
const ADDRESS_OFFSET: u32 = offset_of!(ThreadState, poll_load) as u32;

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
        && bd(branch) <= -(BRANCH as i64 * 4)
        // A direct retry must still address the same word. A longer loop
        // may reload the base before lwz; the scheduler checks the actual pair.
        && (bd(branch) != -(BRANCH as i64 * 4)
            || ra(load) == 0
            || (ra(load) != rt(load) && ra(load) != rt(sub)))
        && SIDE_EXITS.with(|on| *on)
        && !(0..=BRANCH).any(|i| super::super::trace::traced(pc.wrapping_add(i as u32 * 4)))
}

impl Emitter<'_> {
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
