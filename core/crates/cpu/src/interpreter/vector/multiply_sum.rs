// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Vector multiply-add, multiply-sum and sum-across operations as pure functions of register
//! values. Source: AltiVec PEM Rev. 3, chapter 6, the pseudocode of vmhaddshs, vmhraddshs,
//! vmladduhm, vmsum*, vsum* (element 0 is the most significant, `lanes`).

use super::lanes::{bytes, from_halves, from_words, halves, words};
use super::Context;

/// vmhraddshs adds this to each product before taking its high 17 bits
const ROUND_HIGH_HALF: i32 = 0x4000;
/// The high 17 bits of a 32-bit product: bits 0-16 in IBM numbering
const HIGH_PRODUCT_SHIFT: u32 = 15;

/// Clamps `value` into `[low, high]`, flagging saturation (SItoSIsat / UItoUIsat).
fn clamp(value: i64, low: i64, high: i64, context: &mut Context) -> i64 {
    if value < low || value > high {
        context.saturated = true;
    }
    value.clamp(low, high)
}

fn saturate_i16(value: i64, context: &mut Context) -> u16 {
    clamp(value, i16::MIN.into(), i16::MAX.into(), context) as i16 as u16
}

fn saturate_i32(value: i64, context: &mut Context) -> u32 {
    clamp(value, i32::MIN.into(), i32::MAX.into(), context) as i32 as u32
}

fn saturate_u32(value: i64, context: &mut Context) -> u32 {
    clamp(value, 0, u32::MAX.into(), context) as u32
}

// Multiply high and add (signed halfwords, saturated)

fn multiply_high_add(a: u128, b: u128, c: u128, round: i32, context: &mut Context) -> u128 {
    let (a, b, c) = (halves(a), halves(b), halves(c));
    from_halves(std::array::from_fn(|i| {
        let product = i32::from(a[i] as i16) * i32::from(b[i] as i16) + round;
        let high = i64::from(product >> HIGH_PRODUCT_SHIFT);
        saturate_i16(high + i64::from(c[i] as i16), context)
    }))
}

/// vmhaddshs
pub fn multiply_high_add_i16(a: u128, b: u128, c: u128, context: &mut Context) -> u128 {
    multiply_high_add(a, b, c, 0, context)
}

/// vmhraddshs
pub fn multiply_high_round_add_i16(a: u128, b: u128, c: u128, context: &mut Context) -> u128 {
    multiply_high_add(a, b, c, ROUND_HIGH_HALF, context)
}

/// vmladduhm: the low 16 bits of each product plus c (modulo)
pub fn multiply_low_add_u16(a: u128, b: u128, c: u128, _: &mut Context) -> u128 {
    let (a, b, c) = (halves(a), halves(b), halves(c));
    from_halves(std::array::from_fn(|i| {
        a[i].wrapping_mul(b[i]).wrapping_add(c[i])
    }))
}

// Multiply sum: the products of each word's byte or halfword elements, added to c's word

/// The sum of c's word `i` and the products of `a` and `b`'s elements in it
fn word_sums(c: u128, mut products: impl FnMut(usize) -> i64) -> [i64; 4] {
    let c = words(c);
    std::array::from_fn(|i| products(i) + i64::from(c[i]))
}

fn byte_products(a: u128, b: u128, product: fn(u8, u8) -> i64) -> impl Fn(usize) -> i64 {
    let (a, b) = (bytes(a), bytes(b));
    move |word| {
        (0..4)
            .map(|j| product(a[4 * word + j], b[4 * word + j]))
            .sum()
    }
}

fn halfword_products(a: u128, b: u128, product: fn(u16, u16) -> i64) -> impl Fn(usize) -> i64 {
    let (a, b) = (halves(a), halves(b));
    move |word| {
        (0..2)
            .map(|j| product(a[2 * word + j], b[2 * word + j]))
            .sum()
    }
}

fn unsigned_bytes(x: u8, y: u8) -> i64 {
    i64::from(x) * i64::from(y)
}

/// vmsummbm: signed bytes of a times unsigned bytes of b
fn mixed_bytes(x: u8, y: u8) -> i64 {
    i64::from(x as i8) * i64::from(y)
}

fn unsigned_halves(x: u16, y: u16) -> i64 {
    i64::from(x) * i64::from(y)
}

fn signed_halves(x: u16, y: u16) -> i64 {
    i64::from(x as i16) * i64::from(y as i16)
}

/// vmsumubm
pub fn multiply_sum_u8(a: u128, b: u128, c: u128, _: &mut Context) -> u128 {
    from_words(word_sums(c, byte_products(a, b, unsigned_bytes)).map(|sum| sum as u32))
}

/// vmsummbm (c's words signed)
pub fn multiply_sum_mixed_u8(a: u128, b: u128, c: u128, _: &mut Context) -> u128 {
    let products = byte_products(a, b, mixed_bytes);
    let c = words(c);
    from_words(std::array::from_fn(|i| {
        (products(i) + i64::from(c[i] as i32)) as u32
    }))
}

/// vmsumuhm
pub fn multiply_sum_u16(a: u128, b: u128, c: u128, _: &mut Context) -> u128 {
    from_words(word_sums(c, halfword_products(a, b, unsigned_halves)).map(|sum| sum as u32))
}

/// vmsumuhs
pub fn multiply_sum_saturate_u16(a: u128, b: u128, c: u128, context: &mut Context) -> u128 {
    let sums = word_sums(c, halfword_products(a, b, unsigned_halves));
    from_words(sums.map(|sum| saturate_u32(sum, context)))
}

/// The signed halfword products of each word plus c's signed word
fn signed_halfword_sums(a: u128, b: u128, c: u128) -> [i64; 4] {
    let products = halfword_products(a, b, signed_halves);
    let c = words(c);
    std::array::from_fn(|i| products(i) + i64::from(c[i] as i32))
}

/// vmsumshm
pub fn multiply_sum_i16(a: u128, b: u128, c: u128, _: &mut Context) -> u128 {
    from_words(signed_halfword_sums(a, b, c).map(|sum| sum as u32))
}

/// vmsumshs
pub fn multiply_sum_saturate_i16(a: u128, b: u128, c: u128, context: &mut Context) -> u128 {
    from_words(signed_halfword_sums(a, b, c).map(|sum| saturate_i32(sum, context)))
}

// Sum across: elements of a added to words of b, saturated

/// vsum4ubs
pub fn sum4_u8(a: u128, b: u128, context: &mut Context) -> u128 {
    let (a, b) = (bytes(a), words(b));
    from_words(std::array::from_fn(|i| {
        let sum: i64 = (0..4).map(|j| i64::from(a[4 * i + j])).sum();
        saturate_u32(sum + i64::from(b[i]), context)
    }))
}

/// vsum4sbs
pub fn sum4_i8(a: u128, b: u128, context: &mut Context) -> u128 {
    let (a, b) = (bytes(a), words(b));
    from_words(std::array::from_fn(|i| {
        let sum: i64 = (0..4).map(|j| i64::from(a[4 * i + j] as i8)).sum();
        saturate_i32(sum + i64::from(b[i] as i32), context)
    }))
}

/// vsum4shs
pub fn sum4_i16(a: u128, b: u128, context: &mut Context) -> u128 {
    let (a, b) = (halves(a), words(b));
    from_words(std::array::from_fn(|i| {
        let sum: i64 = (0..2).map(|j| i64::from(a[2 * i + j] as i16)).sum();
        saturate_i32(sum + i64::from(b[i] as i32), context)
    }))
}

/// vsum2sws: words 1 and 3 get the sums of a's word pairs and b's words 1 and 3; words 0 and 2
/// are cleared
pub fn sum2_i32(a: u128, b: u128, context: &mut Context) -> u128 {
    let (a, b) = (words(a), words(b));
    let mut out = [0u32; 4];
    for pair in [0, 2] {
        let sum = i64::from(a[pair] as i32)
            + i64::from(a[pair + 1] as i32)
            + i64::from(b[pair + 1] as i32);
        out[pair + 1] = saturate_i32(sum, context);
    }
    from_words(out)
}

/// vsumsws: word 3 gets the sum of a's words and b's word 3; words 0-2 are cleared
pub fn sum_i32(a: u128, b: u128, context: &mut Context) -> u128 {
    let (a, b) = (words(a), words(b));
    let sum: i64 = a.iter().map(|&w| i64::from(w as i32)).sum::<i64>() + i64::from(b[3] as i32);
    from_words([0, 0, 0, saturate_i32(sum, context)])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> Context {
        Context::default()
    }

    #[test]
    fn multiply_high_add_takes_the_high_17_bits_and_saturates() {
        let mut c = context();
        // 0x4000 * 0x4000 = 0x1000_0000, >> 15 = 0x2000; + 1
        let a = from_halves([0x4000, 0x7FFF, 0xFFFF, 0, 0, 0, 0, 0]);
        let b = from_halves([0x4000, 0x7FFF, 0x0001, 0, 0, 0, 0, 0]);
        let add = from_halves([1, 0x7FFF, 0, 0, 0, 0, 0, 0]);
        let out = halves(multiply_high_add_i16(a, b, add, &mut c));
        assert_eq!(out[0], 0x2001);
        // 0x7FFF^2 >> 15 = 0x7FFE, + 0x7FFF saturates
        assert_eq!(out[1], 0x7FFF);
        // -1 * 1 = -1, >> 15 = -1 (arithmetic)
        assert_eq!(out[2], 0xFFFF);
        assert!(c.saturated);
    }

    #[test]
    fn multiply_high_round_add_rounds_before_the_shift() {
        let mut c = context();
        // 3 * 0x2AAB = 0x8001: >> 15 = 1 without rounding, with 0x4000: 0xC001 >> 15 = 1;
        // 0x6000 * 1 = 0x6000: 0 without rounding, 0xA000 >> 15 = 1 with it
        let a = from_halves([0x6000, 3, 0, 0, 0, 0, 0, 0]);
        let b = from_halves([1, 0x2AAB, 0, 0, 0, 0, 0, 0]);
        let zero = 0;
        assert_eq!(halves(multiply_high_add_i16(a, b, zero, &mut c))[0], 0);
        assert_eq!(
            halves(multiply_high_round_add_i16(a, b, zero, &mut c))[0],
            1
        );
        assert_eq!(
            halves(multiply_high_round_add_i16(a, b, zero, &mut c))[1],
            1
        );
        assert!(!c.saturated);
    }

    #[test]
    fn multiply_low_add_wraps() {
        let mut c = context();
        let a = from_halves([0x100, 3, 0, 0, 0, 0, 0, 0]);
        let b = from_halves([0x100, 5, 0, 0, 0, 0, 0, 0]);
        let add = from_halves([7, 0xFFFF, 0, 0, 0, 0, 0, 0]);
        let out = halves(multiply_low_add_u16(a, b, add, &mut c));
        assert_eq!(out[0], 7); // 0x10000 wraps to 0
        assert_eq!(out[1], 14); // 15 + 0xFFFF
    }

    #[test]
    fn byte_multiply_sums_add_four_products_to_each_word() {
        let mut c = context();
        let a = u128::from_be_bytes([1, 2, 3, 4, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let b = u128::from_be_bytes([5, 6, 7, 8, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let add = from_words([10, 0, 0, 0xFFFF_FFFF]);
        let unsigned = words(multiply_sum_u8(a, b, add, &mut c));
        assert_eq!(unsigned[0], 10 + 5 + 12 + 21 + 32);
        assert_eq!(unsigned[1], 0xFF * 2);
        assert_eq!(unsigned[3], 0xFFFF_FFFF);
        // a's bytes signed: 0xFF is -1
        let mixed = words(multiply_sum_mixed_u8(a, b, add, &mut c));
        assert_eq!(mixed[1], (-2i32) as u32);
        assert!(!c.saturated);
    }

    #[test]
    fn halfword_multiply_sums_modulo_and_saturated() {
        let mut c = context();
        let a = from_halves([0xFFFF, 0xFFFF, 0x8000, 0x8000, 2, 3, 0, 0]);
        let b = from_halves([0xFFFF, 0xFFFF, 0x8000, 0x8000, 4, 5, 0, 0]);
        let add = from_words([0, 0x7FFF_FFFF, 0, 0]);
        let unsigned = words(multiply_sum_u16(a, b, add, &mut c));
        // 2 * 0xFFFE0001 = 0x1_FFFC_0002, modulo
        assert_eq!(unsigned[0], 0xFFFC_0002);
        assert_eq!(
            words(multiply_sum_saturate_u16(a, b, add, &mut c))[0],
            u32::MAX
        );
        assert!(c.saturated);
        let mut c = context();
        let signed = words(multiply_sum_i16(a, b, add, &mut c));
        assert_eq!(signed[0], 2); // (-1)(-1) twice
        assert_eq!(signed[2], 8 + 15);
        // 0x7FFF_FFFF + 2 * 0x4000_0000 overflows a signed word
        assert_eq!(
            words(multiply_sum_saturate_i16(a, b, add, &mut c))[1],
            0x7FFF_FFFF
        );
        assert!(c.saturated);
    }

    #[test]
    fn sums_across_saturate_and_clear_the_other_words() {
        let mut c = context();
        let a = u128::from_be_bytes([0xFF; 16]);
        let b = from_words([u32::MAX - 1, 0, 0, 5]);
        let unsigned = words(sum4_u8(a, b, &mut c));
        assert_eq!(unsigned[0], u32::MAX);
        assert_eq!(unsigned[3], 4 * 0xFF + 5);
        assert!(c.saturated);
        let mut c = context();
        assert_eq!(words(sum4_i8(a, b, &mut c))[3], 1); // four -1 and 5
        assert_eq!(words(sum4_i16(a, b, &mut c))[3], 3); // two -1 and 5
        let a = from_words([1, 2, 0x7FFF_FFFF, 1]);
        let b = from_words([9, 10, 9, 0]);
        assert_eq!(words(sum2_i32(a, b, &mut c)), [0, 13, 0, 0x7FFF_FFFF]);
        assert!(c.saturated);
        let mut c = context();
        let a = from_words([1, 2, 3, 4]);
        assert_eq!(
            words(sum_i32(a, from_words([9, 9, 9, 10]), &mut c)),
            [0, 0, 0, 20]
        );
        assert!(!c.saturated);
    }
}
