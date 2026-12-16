// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Vector permute, merge, splat, pack and unpack (AltiVec PEM Rev. 3, chapter 6), and the
//! VMX128 word permutes.

use super::lanes::{bytes, from_bytes, from_halves, from_words, halves, words};
use super::Context;

/// vperm: byte i of the result is byte `c[i] & 31` of the 32-byte concatenation a:b
pub fn permute(a: u128, b: u128, c: u128) -> u128 {
    let (a, b, c) = (bytes(a), bytes(b), bytes(c));
    from_bytes(std::array::from_fn(|i| {
        let index = (c[i] & 0x1F) as usize;
        if index < 16 {
            a[index]
        } else {
            b[index - 16]
        }
    }))
}

/// vsel: bits of b where c is set, of a elsewhere
pub fn select(a: u128, b: u128, c: u128) -> u128 {
    (a & !c) | (b & c)
}

/// vsldoi: bytes `shift..shift+16` of a:b
pub fn shift_left_double(a: u128, b: u128, shift: u32) -> u128 {
    if shift == 0 {
        a
    } else {
        (a << (8 * shift)) | (b >> (128 - 8 * shift))
    }
}

macro_rules! merge {
    ($($name:ident: $lanes:ident, $from:ident, $count:literal, $offset:literal;)*) => {
        $(
            pub fn $name(a: u128, b: u128, _: &mut Context) -> u128 {
                let (a, b) = ($lanes(a), $lanes(b));
                $from(std::array::from_fn(|i| {
                    let source = if i % 2 == 0 { &a } else { &b };
                    source[i / 2 + $offset]
                }))
            }
        )*
    };
}

merge! {
    merge_high_u8: bytes, from_bytes, 16, 0;
    merge_low_u8: bytes, from_bytes, 16, 8;
    merge_high_u16: halves, from_halves, 8, 0;
    merge_low_u16: halves, from_halves, 8, 4;
    merge_high_u32: words, from_words, 4, 0;
    merge_low_u32: words, from_words, 4, 2;
}

pub fn splat_u8(b: u128, element: u32) -> u128 {
    from_bytes([bytes(b)[(element & 15) as usize]; 16])
}

pub fn splat_u16(b: u128, element: u32) -> u128 {
    from_halves([halves(b)[(element & 7) as usize]; 8])
}

pub fn splat_u32(b: u128, element: u32) -> u128 {
    from_words([words(b)[(element & 3) as usize]; 4])
}

pub fn splat_immediate_i8(value: i32) -> u128 {
    from_bytes([value as u8; 16])
}

pub fn splat_immediate_i16(value: i32) -> u128 {
    from_halves([value as u16; 8])
}

pub fn splat_immediate_i32(value: i32) -> u128 {
    from_words([value as u32; 4])
}

// Pack: the elements of a then of b, narrowed

fn clamp(value: i64, low: i64, high: i64, context: &mut Context) -> i64 {
    if value < low || value > high {
        context.saturated = true;
    }
    value.clamp(low, high)
}

macro_rules! pack {
    ($($name:ident: $lanes:ident, $from:ident, $count:literal, $narrow:ty, |$x:ident, $context:ident| $body:expr;)*) => {
        $(
            pub fn $name(a: u128, b: u128, $context: &mut Context) -> u128 {
                let (a, b) = ($lanes(a), $lanes(b));
                $from(std::array::from_fn(|i| {
                    let $x = if i < $count { a[i] } else { b[i - $count] };
                    ($body) as $narrow
                }))
            }
        )*
    };
}

pack! {
    pack_u16_modulo: halves, from_bytes, 8, u8, |x, _context| x;
    pack_u32_modulo: words, from_halves, 4, u16, |x, _context| x;
    pack_u16_unsigned_saturate: halves, from_bytes, 8, u8, |x, context| clamp(x as i64, 0, 255, context);
    pack_u32_unsigned_saturate: words, from_halves, 4, u16, |x, context| clamp(x as i64, 0, 65535, context);
    pack_i16_unsigned_saturate: halves, from_bytes, 8, u8, |x, context| clamp(x as i16 as i64, 0, 255, context);
    pack_i32_unsigned_saturate: words, from_halves, 4, u16, |x, context| clamp(x as i32 as i64, 0, 65535, context);
    pack_i16_signed_saturate: halves, from_bytes, 8, u8, |x, context| clamp(x as i16 as i64, -128, 127, context);
    pack_i32_signed_saturate: words, from_halves, 4, u16, |x, context| clamp(x as i32 as i64, -32768, 32767, context);
}

// Unpack: sign-extend the high (or low) half of b

pub fn unpack_high_i8(b: u128) -> u128 {
    let b = bytes(b);
    from_halves(std::array::from_fn(|i| b[i] as i8 as i16 as u16))
}

pub fn unpack_low_i8(b: u128) -> u128 {
    let b = bytes(b);
    from_halves(std::array::from_fn(|i| b[i + 8] as i8 as i16 as u16))
}

pub fn unpack_high_i16(b: u128) -> u128 {
    let b = halves(b);
    from_words(std::array::from_fn(|i| b[i] as i16 as i32 as u32))
}

pub fn unpack_low_i16(b: u128) -> u128 {
    let b = halves(b);
    from_words(std::array::from_fn(|i| b[i + 4] as i16 as i32 as u32))
}

// Pixels (AltiVec PEM vpkpx, vupkhpx, vupklpx): a 32-bit pixel is four bytes, a 16-bit pixel
// one bit and three 5-bit channels

/// Bit 7 of a word's first byte (IBM numbering) and the top five bits of the other three
const PIXEL_FIRST_BIT_SHIFT: u32 = 24;
const PIXEL_CHANNEL_SHIFTS: [u32; 3] = [19, 11, 3];
const PIXEL_CHANNEL_BITS: u32 = 5;
const PIXEL_CHANNEL_MASK: u32 = (1 << PIXEL_CHANNEL_BITS) - 1;
const PIXEL_HALF_FIRST_BIT: u16 = 0x8000;
const PIXEL_HALF_SHIFTS: [u32; 3] = [10, 5, 0];

fn pack_pixel(word: u32) -> u16 {
    let first = (word >> PIXEL_FIRST_BIT_SHIFT) & 1;
    PIXEL_CHANNEL_SHIFTS.iter().fold(first, |half, &shift| {
        half << PIXEL_CHANNEL_BITS | (word >> shift) & PIXEL_CHANNEL_MASK
    }) as u16
}

fn unpack_pixel(half: u16) -> u32 {
    let first: u32 = if half & PIXEL_HALF_FIRST_BIT != 0 {
        0xFF
    } else {
        0
    };
    PIXEL_HALF_SHIFTS.iter().fold(first, |word, &shift| {
        word << 8 | (u32::from(half) >> shift) & PIXEL_CHANNEL_MASK
    })
}

/// vpkpx: the words of a then of b, each packed to a 16-bit pixel
pub fn pack_pixel_words(a: u128, b: u128, _: &mut Context) -> u128 {
    let (a, b) = (words(a), words(b));
    from_halves(std::array::from_fn(|i| {
        pack_pixel(if i < 4 { a[i] } else { b[i - 4] })
    }))
}

/// vupkhpx / vupklpx: the 16-bit pixels of b's high (or low) half, each to a 32-bit pixel
pub fn unpack_high_pixels(b: u128) -> u128 {
    let b = halves(b);
    from_words(std::array::from_fn(|i| unpack_pixel(b[i])))
}

pub fn unpack_low_pixels(b: u128) -> u128 {
    let b = halves(b);
    from_words(std::array::from_fn(|i| unpack_pixel(b[i + 4])))
}

/// vpermwi128: element i takes element `(control >> (6 - 2i)) & 3` of b
pub fn permute_words_immediate(b: u128, control: u32) -> u128 {
    let b = words(b);
    from_words(std::array::from_fn(|i| {
        b[((control >> (6 - 2 * i)) & 3) as usize]
    }))
}

/// vrlimi128: rotate b left by `rotate` words, then insert the elements selected by `mask`
/// (bit 3 = element 0) into d. Semantics inferred from its use by games (see the module doc of
/// `vmx128`); to confirm against a document.
pub fn rotate_left_insert_words(d: u128, b: u128, mask: u32, rotate: u32) -> u128 {
    let (d, b) = (words(d), words(b));
    from_words(std::array::from_fn(|i| {
        if mask & (0b1000 >> i) != 0 {
            b[(i + rotate as usize) % 4]
        } else {
            d[i]
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixels_pack_one_bit_and_three_top_fives() {
        let mut context = Context::default();
        // first byte bit 0 set (IBM bit 7), then 0xF8 -> 31, 0x08 -> 1, 0x17 -> 2
        let a = from_words([0x01F8_0817, 0xFE07_F700, 0, 0]);
        let b = from_words([0, 0, 0, 0x0100_0000]);
        let packed = halves(pack_pixel_words(a, b, &mut context));
        assert_eq!(packed[0], 0x8000 | 31 << 10 | 1 << 5 | 2);
        assert_eq!(packed[1], 0 << 15 | 0 << 10 | 30 << 5);
        assert_eq!(packed[7], 0x8000);
    }

    #[test]
    fn pixels_unpack_a_sign_byte_and_three_fives() {
        let b = from_halves([
            0x8000 | 31 << 10 | 1 << 5 | 2,
            0x7FFF,
            0,
            0,
            0x0421,
            0,
            0,
            0x8000,
        ]);
        let high = words(unpack_high_pixels(b));
        assert_eq!(high[0], 0xFF1F_0102);
        assert_eq!(high[1], 0x001F_1F1F);
        let low = words(unpack_low_pixels(b));
        assert_eq!(low[0], 0x0001_0101);
        assert_eq!(low[3], 0xFF00_0000);
    }

    #[test]
    fn permute_picks_from_both_sources() {
        let a = from_bytes(std::array::from_fn(|i| i as u8));
        let b = from_bytes(std::array::from_fn(|i| 0x10 + i as u8));
        let control = from_bytes(std::array::from_fn(|i| (31 - i) as u8));
        assert_eq!(bytes(permute(a, b, control))[0], 0x1F);
        assert_eq!(bytes(permute(a, b, control))[15], 0x10);
    }

    #[test]
    fn merge_high_interleaves() {
        let mut context = Context::default();
        let value = merge_high_u32(
            from_words([1, 2, 3, 4]),
            from_words([5, 6, 7, 8]),
            &mut context,
        );
        assert_eq!(words(value), [1, 5, 2, 6]);
    }

    #[test]
    fn shift_left_double_concatenates() {
        let value = shift_left_double(from_words([1, 2, 3, 4]), from_words([5, 6, 7, 8]), 4);
        assert_eq!(words(value), [2, 3, 4, 5]);
    }

    #[test]
    fn word_permute_and_insert() {
        let b = from_words([10, 11, 12, 13]);
        // control 0b00_01_10_11 is the identity, 0b11_10_01_00 reverses
        assert_eq!(
            words(permute_words_immediate(b, 0b1110_0100)),
            [13, 12, 11, 10]
        );
        let inserted = rotate_left_insert_words(from_words([0; 4]), b, 0b1001, 1);
        assert_eq!(words(inserted), [11, 0, 0, 10]);
    }
}
