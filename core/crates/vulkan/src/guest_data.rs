// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest numeric data shared by vertex/index preparation, texture uploads and memory exports.
//!
//! Sources: SQ_TEX ENDIAN_SWAP as documented by `frey_gpu::texture::FetchConstant`, and
//! IEEE-754 binary16/binary32 formats. These are the existing Frey conversions, extracted
//! without changing their arithmetic or rounding. Invariants: host words are little-endian;
//! byte views cover initialized u32 storage, and borrowed input never overlaps the output.

use frey_gpu::bus::GpuBus;

/// Endian swap modes of fetch constants and copies
const ENDIAN_NONE: u32 = 0;
const ENDIAN_8_IN_16: u32 = 1;
pub(crate) const ENDIAN_8_IN_32: u32 = 2;

/// Read aligned guest words into reusable CPU storage, applying the fetch endian mode.
pub(crate) fn read_swapped_words_into(
    bus: &mut dyn GpuBus,
    address: u32,
    count: usize,
    endian: u32,
    words: &mut Vec<u32>,
) {
    words.resize(count, 0);
    match bus.read_physical_bytes(address, count * 4) {
        Some(bytes) => copy_swapped_words(bytes, words, endian),
        None => read_and_swap(bus, address, words, endian),
    }
}

fn read_and_swap(bus: &mut dyn GpuBus, address: u32, words: &mut [u32], endian: u32) {
    // SAFETY: u32 has no padding and every byte pattern is valid.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(
            words.as_mut_ptr().cast::<u8>(),
            std::mem::size_of_val(words),
        )
    };
    bus.read_bytes(address, bytes);
    swap_words(words, endian);
}

pub(crate) fn read_swapped_words(
    bus: &mut dyn GpuBus,
    address: u32,
    count: usize,
    endian: u32,
) -> Vec<u32> {
    let mut words = vec![0; count];
    read_and_swap(bus, address, &mut words, endian);
    words
}

/// Guest bytes to words as `read_swapped_words` makes them (little-endian loads, then the
/// endian swap `endian`), written into `out` in one pass
pub(crate) fn copy_swapped_words(bytes: &[u8], out: &mut [u32], endian: u32) {
    let count = out.len().min(bytes.len() / 4);
    let out = &mut out[..count];
    let bytes = &bytes[..count * 4];
    match endian {
        ENDIAN_NONE => {
            // SAFETY: `bytes` and `out` do not overlap and both cover `count * 4` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    out.as_mut_ptr().cast::<u8>(),
                    count * 4,
                );
            }
        }
        ENDIAN_8_IN_32 => {
            // Process 4 words (16 bytes) at a time so LLVM emits 128-bit NEON loads,
            // rev32, and wide write-combining stores into mapped GPU buffers.
            let mut in_chunks = bytes.chunks_exact(16);
            let mut out_chunks = out.chunks_exact_mut(4);
            for (dst, src) in out_chunks.by_ref().zip(in_chunks.by_ref()) {
                dst[0] = u32::from_be_bytes([src[0], src[1], src[2], src[3]]);
                dst[1] = u32::from_be_bytes([src[4], src[5], src[6], src[7]]);
                dst[2] = u32::from_be_bytes([src[8], src[9], src[10], src[11]]);
                dst[3] = u32::from_be_bytes([src[12], src[13], src[14], src[15]]);
            }
            for (dst, src) in out_chunks
                .into_remainder()
                .iter_mut()
                .zip(in_chunks.remainder().chunks_exact(4))
            {
                *dst = u32::from_be_bytes([src[0], src[1], src[2], src[3]]);
            }
        }
        ENDIAN_8_IN_16 => {
            let mut in_chunks = bytes.chunks_exact(16);
            let mut out_chunks = out.chunks_exact_mut(4);
            let swap16 = |b: &[u8]| {
                let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                ((v & 0x00FF_00FF) << 8) | ((v >> 8) & 0x00FF_00FF)
            };
            for (dst, src) in out_chunks.by_ref().zip(in_chunks.by_ref()) {
                dst[0] = swap16(&src[0..4]);
                dst[1] = swap16(&src[4..8]);
                dst[2] = swap16(&src[8..12]);
                dst[3] = swap16(&src[12..16]);
            }
            for (dst, src) in out_chunks
                .into_remainder()
                .iter_mut()
                .zip(in_chunks.remainder().chunks_exact(4))
            {
                *dst = swap16(src);
            }
        }
        _ => {
            for (dst, src) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *dst = u32::from_le_bytes([src[0], src[1], src[2], src[3]]).rotate_left(16);
            }
        }
    }
}

/// Whether `words` holds what `copy_swapped_words(bytes, words, endian)` would write: an
/// upload of these bytes is still current without a page watch on them. Compared four words
/// (16 bytes) at a time, like the copy.
pub(crate) fn swapped_words_equal(bytes: &[u8], words: &[u32], endian: u32) -> bool {
    let Some(bytes) = bytes.get(..words.len() * 4) else {
        return false;
    };
    let swapped = |b: &[u8]| {
        let value = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        match endian {
            ENDIAN_NONE => value,
            ENDIAN_8_IN_32 => value.swap_bytes(),
            ENDIAN_8_IN_16 => ((value & 0x00FF_00FF) << 8) | ((value >> 8) & 0x00FF_00FF),
            _ => value.rotate_left(16),
        }
    };
    words.chunks(4).zip(bytes.chunks(16)).all(|(words, bytes)| {
        let differing = words
            .iter()
            .zip(bytes.chunks_exact(4))
            .fold(0, |bits, (&word, bytes)| bits | (word ^ swapped(bytes)));
        differing == 0
    })
}

/// Words read as little-endian from guest bytes, after the endian swap `endian`
/// (sq_tex_endian: none, 8-in-16, 8-in-32, 16-in-32) for the whole buffer
fn swap_words(words: &mut [u32], endian: u32) {
    match endian {
        ENDIAN_NONE => {}
        ENDIAN_8_IN_16 => {
            for v in words {
                *v = ((*v & 0x00FF_00FF) << 8) | ((*v >> 8) & 0x00FF_00FF);
            }
        }
        ENDIAN_8_IN_32 => {
            for v in words {
                *v = v.swap_bytes();
            }
        }
        _ => {
            for v in words {
                *v = v.rotate_left(16);
            }
        }
    }
}

/// A 16-bit float's value
pub(crate) fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 10) & 0x1F) as i32;
    let mantissa = (bits & 0x3FF) as f32;
    sign * match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

/// IEEE single to IEEE half, rounding to nearest even (memory exports of half floats).
pub(crate) fn float_to_half(bits: u32) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x7F_FFFF;
    if exponent == 0xFF {
        return sign | 0x7C00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let round = |value: u32, shift: u32| {
        let (kept, rest, halfway) = (value >> shift, value & ((1 << shift) - 1), 1 << (shift - 1));
        kept + (rest > halfway || (rest == halfway && kept & 1 == 1)) as u32
    };
    let biased = exponent - 127 + 15;
    if biased >= 0x1F {
        return sign | 0x7C00;
    }
    if biased <= 0 {
        if biased < -10 {
            return sign;
        }
        return sign | round(mantissa | 0x80_0000, (14 - biased) as u32) as u16;
    }
    sign | round((biased as u32) << 23 | mantissa, 13) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swapped_words_equal_matches_the_copy_in_every_endian_mode() {
        let bytes: Vec<u8> = (0..44u8)
            .map(|i| i.wrapping_mul(37).wrapping_add(0x5A))
            .collect();
        for endian in 0..=3 {
            let mut words = [0u32; 11];
            copy_swapped_words(&bytes, &mut words, endian);
            assert!(
                swapped_words_equal(&bytes, &words, endian),
                "endian {endian}"
            );
            assert!(
                !swapped_words_equal(&bytes[..40], &words, endian),
                "short source"
            );
            for changed in [0, 15, 16, 43] {
                let mut written = bytes.clone();
                written[changed] ^= 1;
                assert!(
                    !swapped_words_equal(&written, &words, endian),
                    "byte {changed} written (endian {endian})"
                );
            }
        }
    }
}
