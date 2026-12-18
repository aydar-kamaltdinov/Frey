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
    read_vertex_words(bus, address, words, endian);
}

/// Decode directly into the caller's storage even on buses backed by separate pages.
pub(crate) fn read_vertex_words(bus: &mut dyn GpuBus, address: u32, words: &mut [u32], endian: u32) {
    match bus.read_physical_bytes(address, std::mem::size_of_val(words)) {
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

fn swap_word(word: u32, endian: u32) -> u32 {
    match endian {
        ENDIAN_NONE => word,
        ENDIAN_8_IN_16 => ((word & 0x00FF_00FF) << 8) | ((word >> 8) & 0x00FF_00FF),
        ENDIAN_8_IN_32 => word.swap_bytes(),
        _ => word.rotate_left(16),
    }
}

/// Guest bytes to words as `read_swapped_words` makes them. Decode only complete words.
pub(crate) fn copy_swapped_words(bytes: &[u8], out: &mut [u32], endian: u32) {
    let (source, _) = bytes.as_chunks::<4>();
    for (dst, &src) in out.iter_mut().zip(source) {
        *dst = swap_word(u32::from_le_bytes(src), endian);
    }
}

/// A volatile upload is reusable only if every guest word still decodes to its stored value.
pub(crate) fn swapped_words_equal(bytes: &[u8], words: &[u32], endian: u32) -> bool {
    let Some(bytes) = bytes.get(..std::mem::size_of_val(words)) else {
        return false;
    };
    if endian == ENDIAN_NONE {
        // SAFETY: `words` is initialized u32 storage with no padding.
        let stored =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), bytes.len()) };
        return bytes == stored;
    }
    let (source, _) = bytes.as_chunks::<4>();
    // Compare a block at a time so the common equal case can vectorize. Stop at the
    // first changed block without scanning the rest of a rewritten buffer.
    const BLOCK_WORDS: usize = 16;
    let (blocks, tail) = source.as_chunks::<BLOCK_WORDS>();
    let (stored, rest) = words.as_chunks::<BLOCK_WORDS>();
    for (block, expected) in blocks.iter().zip(stored) {
        let mut diff = 0;
        for i in 0..BLOCK_WORDS {
            diff |= swap_word(u32::from_le_bytes(block[i]), endian) ^ expected[i];
        }
        if diff != 0 {
            return false;
        }
    }
    tail.iter()
        .zip(rest)
        .all(|(&src, &word)| swap_word(u32::from_le_bytes(src), endian) == word)
}

/// Words read as little-endian from guest bytes, after the endian swap `endian`
/// (sq_tex_endian: none, 8-in-16, 8-in-32, 16-in-32) for the whole buffer
fn swap_words(words: &mut [u32], endian: u32) {
    for word in words {
        *word = swap_word(*word, endian);
    }
}

pub(crate) use frey_gpu::half_float::{float_to_half, half_to_f32};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fetch_endian_modes_agree_for_copies_and_in_place_swaps() {
        let bytes = [0x12, 0x34, 0x56, 0x78, 0xAA];
        let expected = [0x78563412, 0x56781234, 0x12345678, 0x34127856];
        for (endian, word) in expected.into_iter().enumerate() {
            let mut copied = [0, u32::MAX];
            copy_swapped_words(&bytes, &mut copied, endian as u32);
            assert_eq!(copied, [word, u32::MAX]);
            let mut in_place = [expected[0]];
            swap_words(&mut in_place, endian as u32);
            assert_eq!(in_place, [word]);
        }
    }

    #[test]
    fn volatile_upload_checks_every_byte_across_block_boundaries() {
        for count in [0, 1, 15, 16, 17, 31, 32, 37] {
            let mut storage: Vec<u8> = (0..count * 4 + 2)
                .map(|i| (i as u8).wrapping_mul(37).wrapping_add(0x5A))
                .collect();
            let bytes = &mut storage[1..];
            for endian in 0..=3 {
                let mut words = vec![0; count];
                copy_swapped_words(bytes, &mut words, endian);
                assert!(swapped_words_equal(bytes, &words, endian));
                if count != 0 {
                    assert!(!swapped_words_equal(
                        &bytes[..count * 4 - 1],
                        &words,
                        endian
                    ));
                }
                for i in 0..count * 4 {
                    bytes[i] ^= 1;
                    assert!(
                        !swapped_words_equal(bytes, &words, endian),
                        "byte {i} written (endian {endian} count {count})"
                    );
                    bytes[i] ^= 1;
                }
            }
        }
    }
}
