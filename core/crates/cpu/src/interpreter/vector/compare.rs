// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Vector compares (AltiVec PEM Rev. 3, 6.x): each element becomes all ones or all zeros.
//! Record forms set CR6: 0b1000 when every element compared true, 0b0010 when none did.

use super::lanes::{bytes, floats, from_bytes, from_halves, from_words, halves, words};

/// CR6 bits of a record-form compare
pub const ALL_TRUE: u32 = 0b1000;
pub const ALL_FALSE: u32 = 0b0010;
/// vcmpbfp record form: 0b0010 when every element is within bounds
pub const ALL_IN_BOUNDS: u32 = 0b0010;

pub fn summary(result: u128) -> u32 {
    if result == u128::MAX {
        ALL_TRUE
    } else if result == 0 {
        ALL_FALSE
    } else {
        0
    }
}

macro_rules! compare {
    ($($name:ident: $lanes:ident, $from:ident, $mask:expr, $as:ty, |$x:ident, $y:ident| $test:expr;)*) => {
        $(
            pub fn $name(a: u128, b: u128) -> u128 {
                let (a, b) = ($lanes(a), $lanes(b));
                $from(std::array::from_fn(|i| {
                    let ($x, $y) = (a[i] as $as, b[i] as $as);
                    if $test { $mask } else { 0 }
                }))
            }
        )*
    };
}

compare! {
    equal_u8: bytes, from_bytes, u8::MAX, u8, |x, y| x == y;
    equal_u16: halves, from_halves, u16::MAX, u16, |x, y| x == y;
    equal_u32: words, from_words, u32::MAX, u32, |x, y| x == y;
    greater_u8: bytes, from_bytes, u8::MAX, u8, |x, y| x > y;
    greater_u16: halves, from_halves, u16::MAX, u16, |x, y| x > y;
    greater_u32: words, from_words, u32::MAX, u32, |x, y| x > y;
    greater_i8: bytes, from_bytes, u8::MAX, i8, |x, y| x > y;
    greater_i16: halves, from_halves, u16::MAX, i16, |x, y| x > y;
    greater_i32: words, from_words, u32::MAX, i32, |x, y| x > y;
}

fn compare_floats(a: u128, b: u128, test: impl Fn(f32, f32) -> bool) -> u128 {
    let (a, b) = (floats(a), floats(b));
    from_words(std::array::from_fn(|i| {
        if test(a[i], b[i]) {
            u32::MAX
        } else {
            0
        }
    }))
}

pub fn equal_float(a: u128, b: u128) -> u128 {
    compare_floats(a, b, |x, y| x == y)
}

pub fn greater_equal_float(a: u128, b: u128) -> u128 {
    compare_floats(a, b, |x, y| x >= y)
}

pub fn greater_float(a: u128, b: u128) -> u128 {
    compare_floats(a, b, |x, y| x > y)
}

/// vcmpbfp: bit 0 of each word set when a > b, bit 1 when a < -b (out of bounds)
pub fn bounds_float(a: u128, b: u128) -> u128 {
    let (a, b) = (floats(a), floats(b));
    from_words(std::array::from_fn(|i| {
        let above = !(a[i] <= b[i]) as u32;
        let below = !(a[i] >= -b[i]) as u32;
        above << 31 | below << 30
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_reports_all_or_none() {
        assert_eq!(summary(equal_u32(5, 5)), ALL_TRUE);
        assert_eq!(summary(equal_u32(from_words([1; 4]), 0)), ALL_FALSE);
        assert_eq!(summary(equal_u32(from_words([1, 0, 0, 0]), 0)), 0);
    }
}
