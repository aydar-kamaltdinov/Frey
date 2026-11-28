// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Arithmetic shared by the families: adds with carry and overflow, CR0 and the rotate masks.
//! Mode-dependent rules from PowerPC Book I v2.02, 3.3.8 and 2.3.1 (32-bit mode: CA, OV and
//! CR0 look at the low 32 bits).

use super::Core;
use crate::memory::Memory;
use crate::state::cr;

/// Result of an add with its XER effects.
pub(crate) struct Sum {
    pub value: u64,
    pub carry: bool,
    pub overflow: bool,
}

/// `a + b + carry_in` with CA and OV computed for the current mode.
pub(crate) fn add(a: u64, b: u64, carry_in: bool, sixty_four_bit: bool) -> Sum {
    let c = carry_in as u64;
    let value = a.wrapping_add(b).wrapping_add(c);
    if sixty_four_bit {
        let wide = a as u128 + b as u128 + c as u128;
        let overflow = ((a ^ value) & (b ^ value)) >> 63 != 0;
        Sum {
            value,
            carry: wide >> 64 != 0,
            overflow,
        }
    } else {
        let (a32, b32, v32) = (a as u32, b as u32, value as u32);
        let wide = a32 as u64 + b32 as u64 + c;
        let overflow = ((a32 ^ v32) & (b32 ^ v32)) >> 31 != 0;
        Sum {
            value,
            carry: wide >> 32 != 0,
            overflow,
        }
    }
}

/// CR field value for a signed comparison of `value` with zero, plus SO.
pub(crate) fn compare_zero(value: i64, so: bool) -> u32 {
    let order = match value.cmp(&0) {
        std::cmp::Ordering::Less => cr::LT,
        std::cmp::Ordering::Greater => cr::GT,
        std::cmp::Ordering::Equal => cr::EQ,
    };
    order | if so { cr::SO } else { 0 }
}

/// 64-bit mask with IBM bits `begin` through `end` set (wrapping when begin > end).
pub(crate) const fn mask64(begin: u32, end: u32) -> u64 {
    let from_begin = u64::MAX >> begin;
    let to_end = u64::MAX << (63 - end);
    if begin <= end {
        from_begin & to_end
    } else {
        from_begin | to_end
    }
}

/// The low word replicated in both halves, the operand of the 32-bit rotates.
pub(crate) const fn replicate_word(value: u64) -> u64 {
    let word = value & 0xFFFF_FFFF;
    word << 32 | word
}

impl<M: Memory> Core<'_, M> {
    /// Sets CR0 from a result of a record form (`.`), by the current mode.
    pub fn record(&mut self, value: u64) {
        let signed = if self.state.sixty_four_bit() {
            value as i64
        } else {
            value as u32 as i32 as i64
        };
        let field = compare_zero(signed, self.state.xer.so);
        self.state.set_cr_field(0, field);
    }

    /// Applies an add's XER effects: CA when `carry`, OV/SO when `overflow` (OE set).
    pub fn apply_sum(&mut self, sum: &Sum, set_carry: bool, set_overflow: bool) {
        if set_carry {
            self.state.xer.ca = sum.carry;
        }
        if set_overflow {
            self.set_overflow(sum.overflow);
        }
    }

    pub fn set_overflow(&mut self, overflow: bool) {
        self.state.xer.ov = overflow;
        if overflow {
            self.state.xer.so = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carry_and_overflow_depend_on_the_mode() {
        // 0xFFFFFFFF + 1: carries out of the low word, not out of 64 bits
        let low = add(0xFFFF_FFFF, 1, false, false);
        assert!(low.carry && !low.overflow);
        let wide = add(0xFFFF_FFFF, 1, false, true);
        assert!(!wide.carry && !wide.overflow);
        // 0x7FFFFFFF + 1 overflows a signed word
        assert!(add(0x7FFF_FFFF, 1, false, false).overflow);
        assert!(!add(0x7FFF_FFFF, 1, false, true).overflow);
    }

    #[test]
    fn masks_wrap_when_begin_follows_end() {
        assert_eq!(mask64(32, 63), 0xFFFF_FFFF);
        assert_eq!(mask64(0, 0), 1 << 63);
        assert_eq!(mask64(63, 0), (1 << 63) | 1);
    }
}
