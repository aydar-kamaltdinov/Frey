// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Which guest vector registers hold a value already flushed for VMX non-Java mode, while one
//! block is translated: the results of its float operations (`vector.rs`), so the float
//! operations reading them skip the flush of their operands.

/// Guest vector registers there are (VMX128: vr0-vr127)
const VECTOR_REGISTERS: usize = 128;

/// A set of guest vector registers, one flag each
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FlushedVectors {
    flushed: [bool; VECTOR_REGISTERS],
}

impl Default for FlushedVectors {
    fn default() -> Self {
        Self {
            flushed: [false; VECTOR_REGISTERS],
        }
    }
}

impl FlushedVectors {
    /// `register` now holds a flushed value
    pub fn mark(&mut self, register: usize) {
        self.flushed[register] = true;
    }

    /// `register` was written otherwise: nothing is known of its value
    pub fn forget(&mut self, register: usize) {
        self.flushed[register] = false;
    }

    /// Nothing is known of any register (a loop head, a call that may write them or the VSCR)
    pub fn forget_all(&mut self) {
        self.flushed = [false; VECTOR_REGISTERS];
    }

    /// Whether `register` holds a flushed value
    pub fn holds(&self, register: usize) -> bool {
        self.flushed[register]
    }

    /// Adds every register `other` holds
    pub fn add_all(&mut self, other: &Self) {
        for (mine, &theirs) in self.flushed.iter_mut().zip(&other.flushed) {
            *mine |= theirs;
        }
    }

    /// The registers this set holds that `other` does not
    pub fn missing_from(&self, other: &Self) -> Self {
        let mut missing = Self::default();
        for (index, (&mine, &theirs)) in self.flushed.iter().zip(&other.flushed).enumerate() {
            missing.flushed[index] = mine && !theirs;
        }
        missing
    }

    /// Whether every register this set holds flushed is flushed in `other` too
    pub fn within(&self, other: &Self) -> bool {
        self.flushed
            .iter()
            .zip(&other.flushed)
            .all(|(&mine, &theirs)| !mine || theirs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
