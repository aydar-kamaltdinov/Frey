// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Which guest vector registers hold a value already flushed for VMX non-Java mode, while one
//! block is translated: the results of its float operations (`vector.rs`), so the float
//! operations reading them skip the flush of their operands.

/// One bit per VMX128 guest register, including vr127.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FlushedVectors(u128);

impl FlushedVectors {
    fn bit(register: usize) -> u128 {
        assert!(register < u128::BITS as usize);
        1 << register
    }

    pub fn mark(&mut self, register: usize) {
        self.0 |= Self::bit(register);
    }

    pub fn forget(&mut self, register: usize) {
        self.0 &= !Self::bit(register);
    }

    pub fn forget_all(&mut self) {
        self.0 = 0;
    }

    pub fn holds(&self, register: usize) -> bool {
        self.0 & Self::bit(register) != 0
    }

    pub fn add_all(&mut self, other: &Self) {
        self.0 |= other.0;
    }

    pub fn missing_from(&self, other: &Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub fn within(&self, other: &Self) -> bool {
        self.missing_from(other).0 == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn union_and_difference_preserve_both_halves() {
        let mut all = FlushedVectors::default();
        let mut odd = FlushedVectors::default();
        for r in 0..128 {
            all.mark(r);
            if r % 2 == 1 {
                odd.mark(r);
            }
        }
        let mut even = all.missing_from(&odd);
        for r in 0..128 {
            assert_eq!(even.holds(r), r % 2 == 0);
        }
        even.add_all(&odd);
        assert_eq!(even, all);
    }

    #[test]
    fn a_register_is_known_flushed_until_written_otherwise() {
        let mut set = FlushedVectors::default();
        assert!(!set.holds(40));
        set.mark(40);
        set.mark(127);
        assert!(set.holds(40) && set.holds(127) && !set.holds(41));
        set.forget(40);
        assert!(!set.holds(40) && set.holds(127));
        set.forget_all();
        assert!(!set.holds(127));
    }

    #[test]
    fn a_set_is_within_another_holding_at_least_its_registers() {
        let (mut small, mut large) = (FlushedVectors::default(), FlushedVectors::default());
        assert!(small.within(&large));
        small.mark(3);
        assert!(!small.within(&large));
        large.mark(3);
        large.mark(90);
        assert!(small.within(&large) && !large.within(&small));
    }
}
