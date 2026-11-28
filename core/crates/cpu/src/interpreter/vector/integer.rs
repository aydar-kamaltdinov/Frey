// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Vector integer and logical operations as pure functions of register values
//! (AltiVec PEM Rev. 3, chapter 6). Shared by the classic VMX and the VMX128 encodings.

use super::lanes::{bytes, from_bytes, from_halves, from_words, halves, words};
use super::Context;

fn zip_bytes(a: u128, b: u128, mut f: impl FnMut(u8, u8) -> u8) -> u128 {
    let (a, b) = (bytes(a), bytes(b));
    from_bytes(std::array::from_fn(|i| f(a[i], b[i])))
}

fn zip_halves(a: u128, b: u128, mut f: impl FnMut(u16, u16) -> u16) -> u128 {
    let (a, b) = (halves(a), halves(b));
    from_halves(std::array::from_fn(|i| f(a[i], b[i])))
}

fn zip_words(a: u128, b: u128, mut f: impl FnMut(u32, u32) -> u32) -> u128 {
    let (a, b) = (words(a), words(b));
    from_words(std::array::from_fn(|i| f(a[i], b[i])))
}

/// Clamps `value` into `[low, high]`, flagging saturation.
fn clamp(value: i64, low: i64, high: i64, context: &mut Context) -> i64 {
    if value < low {
        context.saturated = true;
        low
    } else if value > high {
        context.saturated = true;
        high
    } else {
        value
    }
}

// Modulo add and subtract

pub fn add_u8(a: u128, b: u128, _: &mut Context) -> u128 {
    zip_bytes(a, b, u8::wrapping_add)
}

pub fn add_u16(a: u128, b: u128, _: &mut Context) -> u128 {
    zip_halves(a, b, u16::wrapping_add)
}

pub fn add_u32(a: u128, b: u128, _: &mut Context) -> u128 {
    zip_words(a, b, u32::wrapping_add)
}

pub fn sub_u8(a: u128, b: u128, _: &mut Context) -> u128 {
    zip_bytes(a, b, u8::wrapping_sub)
}

pub fn sub_u16(a: u128, b: u128, _: &mut Context) -> u128 {
    zip_halves(a, b, u16::wrapping_sub)
}

pub fn sub_u32(a: u128, b: u128, _: &mut Context) -> u128 {
    zip_words(a, b, u32::wrapping_sub)
}

/// Carry out of each unsigned word add (vaddcuw)
pub fn add_carry_u32(a: u128, b: u128, _: &mut Context) -> u128 {
    zip_words(a, b, |x, y| x.overflowing_add(y).1 as u32)
}

/// 1 where the unsigned word subtract does not borrow (vsubcuw)
pub fn sub_carry_u32(a: u128, b: u128, _: &mut Context) -> u128 {
    zip_words(a, b, |x, y| (x >= y) as u32)
}

// Saturating add and subtract

macro_rules! saturating {
    ($($name:ident: $zip:ident, $lane:ty, $signed:ty, $op:tt;)*) => {
        $(
            pub fn $name(a: u128, b: u128, context: &mut Context) -> u128 {
                $zip(a, b, |x, y| {
                    let wide = x as $signed as i64 $op y as $signed as i64;
                    clamp(wide, <$signed>::MIN as i64, <$signed>::MAX as i64, context) as $lane
                })
            }
        )*
    };
}

saturating! {
    add_saturate_u8: zip_bytes, u8, u8, +;
    add_saturate_i8: zip_bytes, u8, i8, +;
    add_saturate_u16: zip_halves, u16, u16, +;
    add_saturate_i16: zip_halves, u16, i16, +;
    add_saturate_u32: zip_words, u32, u32, +;
    add_saturate_i32: zip_words, u32, i32, +;
    sub_saturate_u8: zip_bytes, u8, u8, -;
    sub_saturate_i8: zip_bytes, u8, i8, -;
    sub_saturate_u16: zip_halves, u16, u16, -;
    sub_saturate_i16: zip_halves, u16, i16, -;
    sub_saturate_u32: zip_words, u32, u32, -;
    sub_saturate_i32: zip_words, u32, i32, -;
}

// Maximum, minimum, average

macro_rules! lanewise {
    ($($name:ident: $zip:ident, $lane:ty, $as:ty, |$x:ident, $y:ident| $body:expr;)*) => {
        $(
            pub fn $name(a: u128, b: u128, _: &mut Context) -> u128 {
                $zip(a, b, |x, y| {
                    let ($x, $y) = (x as $as, y as $as);
                    ($body) as $lane
                })
            }
        )*
    };
}

lanewise! {
    max_u8: zip_bytes, u8, u8, |x, y| x.max(y);
    max_i8: zip_bytes, u8, i8, |x, y| x.max(y);
    max_u16: zip_halves, u16, u16, |x, y| x.max(y);
    max_i16: zip_halves, u16, i16, |x, y| x.max(y);
    max_u32: zip_words, u32, u32, |x, y| x.max(y);
    max_i32: zip_words, u32, i32, |x, y| x.max(y);
    min_u8: zip_bytes, u8, u8, |x, y| x.min(y);
    min_i8: zip_bytes, u8, i8, |x, y| x.min(y);
    min_u16: zip_halves, u16, u16, |x, y| x.min(y);
    min_i16: zip_halves, u16, i16, |x, y| x.min(y);
    min_u32: zip_words, u32, u32, |x, y| x.min(y);
    min_i32: zip_words, u32, i32, |x, y| x.min(y);
    average_u8: zip_bytes, u8, u8, |x, y| (x as i64 + y as i64 + 1) >> 1;
    average_i8: zip_bytes, u8, i8, |x, y| (x as i64 + y as i64 + 1) >> 1;
    average_u16: zip_halves, u16, u16, |x, y| (x as i64 + y as i64 + 1) >> 1;
    average_i16: zip_halves, u16, i16, |x, y| (x as i64 + y as i64 + 1) >> 1;
    average_u32: zip_words, u32, u32, |x, y| (x as i64 + y as i64 + 1) >> 1;
    average_i32: zip_words, u32, i32, |x, y| (x as i64 + y as i64 + 1) >> 1;
    rotate_u8: zip_bytes, u8, u8, |x, y| x.rotate_left((y & 7) as u32);
    rotate_u16: zip_halves, u16, u16, |x, y| x.rotate_left((y & 15) as u32);
    rotate_u32: zip_words, u32, u32, |x, y| x.rotate_left(y & 31);
    shift_left_u8: zip_bytes, u8, u8, |x, y| x << (y & 7);
    shift_left_u16: zip_halves, u16, u16, |x, y| x << (y & 15);
    shift_left_u32: zip_words, u32, u32, |x, y| x << (y & 31);
    shift_right_u8: zip_bytes, u8, u8, |x, y| x >> (y & 7);
    shift_right_u16: zip_halves, u16, u16, |x, y| x >> (y & 15);
    shift_right_u32: zip_words, u32, u32, |x, y| x >> (y & 31);
    shift_right_i8: zip_bytes, u8, i8, |x, y| x >> (y & 7);
    shift_right_i16: zip_halves, u16, i16, |x, y| x >> (y & 15);
    shift_right_i32: zip_words, u32, i32, |x, y| x >> (y & 31);
}

// Logical

pub fn and(a: u128, b: u128, _: &mut Context) -> u128 {
    a & b
}

pub fn and_complement(a: u128, b: u128, _: &mut Context) -> u128 {
    a & !b
}

pub fn or(a: u128, b: u128, _: &mut Context) -> u128 {
    a | b
}

pub fn nor(a: u128, b: u128, _: &mut Context) -> u128 {
    !(a | b)
}

pub fn xor(a: u128, b: u128, _: &mut Context) -> u128 {
    a ^ b
}

// Whole-register shifts

/// vsl/vsr: shift by 0-7 bits given in the low 3 bits of the last byte of b
pub fn shift_left_bits(a: u128, b: u128, _: &mut Context) -> u128 {
    a << (b & 7)
}

pub fn shift_right_bits(a: u128, b: u128, _: &mut Context) -> u128 {
    a >> (b & 7)
}

/// vslo/vsro: shift by octets given in bits 121-124 (IBM) of b
pub fn shift_left_octets(a: u128, b: u128, _: &mut Context) -> u128 {
    let octets = (b >> 3) & 0xF;
    if octets == 0 {
        a
    } else {
        a << (8 * octets)
    }
}

pub fn shift_right_octets(a: u128, b: u128, _: &mut Context) -> u128 {
    let octets = (b >> 3) & 0xF;
    if octets == 0 {
        a
    } else {
        a >> (8 * octets)
    }
}

// Multiply even/odd: products of the even (or odd) elements, widened

macro_rules! multiply {
    ($($name:ident: $lanes:ident, $as:ty, $wide:ty, $from:ident, $offset:literal;)*) => {
        $(
            pub fn $name(a: u128, b: u128, _: &mut Context) -> u128 {
                let (a, b) = ($lanes(a), $lanes(b));
                $from(std::array::from_fn(|i| {
                    let index = 2 * i + $offset;
                    ((a[index] as $as as $wide) * (b[index] as $as as $wide)) as _
                }))
            }
        )*
    };
}

multiply! {
    multiply_even_u8: bytes, u8, u16, from_halves, 0;
    multiply_odd_u8: bytes, u8, u16, from_halves, 1;
    multiply_even_i8: bytes, i8, i16, from_halves, 0;
    multiply_odd_i8: bytes, i8, i16, from_halves, 1;
    multiply_even_u16: halves, u16, u32, from_words, 0;
    multiply_odd_u16: halves, u16, u32, from_words, 1;
    multiply_even_i16: halves, i16, i32, from_words, 0;
    multiply_odd_i16: halves, i16, i32, from_words, 1;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_halfword_add_saturates() {
        let mut context = Context::default();
        let a = from_halves([0x7FFF, 1, 0, 0, 0, 0, 0, 0x8000]);
        let b = from_halves([1, 1, 0, 0, 0, 0, 0, 0xFFFF]);
        let sum = halves(add_saturate_i16(a, b, &mut context));
        assert_eq!(sum[0], 0x7FFF);
        assert_eq!(sum[1], 2);
        assert_eq!(sum[7], 0x8000);
        assert!(context.saturated);
    }

    #[test]
    fn element_shifts_use_the_low_bits_of_each_lane() {
        let mut context = Context::default();
        let value = shift_left_u16(from_halves([1; 8]), from_halves([17; 8]), &mut context);
        assert_eq!(halves(value), [2; 8]);
    }

    #[test]
    fn odd_halfword_multiply_widens() {
        let mut context = Context::default();
        let a = from_halves([0, 0xFFFF, 0, 2, 0, 0, 0, 0]);
        let product = words(multiply_odd_i16(a, a, &mut context));
        assert_eq!(product[0], 1);
        assert_eq!(product[1], 4);
    }
}
