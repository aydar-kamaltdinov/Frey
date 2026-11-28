// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Lane views of a vector register.
//!
//! A register is a u128 holding its 16 bytes big-endian (see `ThreadState::vr`), so element 0
//! of every lane size is the most significant part — the AltiVec PEM's element order.

pub fn bytes(value: u128) -> [u8; 16] {
    value.to_be_bytes()
}

pub fn from_bytes(bytes: [u8; 16]) -> u128 {
    u128::from_be_bytes(bytes)
}

pub fn halves(value: u128) -> [u16; 8] {
    std::array::from_fn(|i| (value >> (112 - 16 * i)) as u16)
}

pub fn from_halves(halves: [u16; 8]) -> u128 {
    halves
        .iter()
        .enumerate()
        .fold(0, |acc, (i, &h)| acc | (h as u128) << (112 - 16 * i))
}

pub fn words(value: u128) -> [u32; 4] {
    std::array::from_fn(|i| (value >> (96 - 32 * i)) as u32)
}

pub fn from_words(words: [u32; 4]) -> u128 {
    words
        .iter()
        .enumerate()
        .fold(0, |acc, (i, &w)| acc | (w as u128) << (96 - 32 * i))
}

pub fn floats(value: u128) -> [f32; 4] {
    words(value).map(f32::from_bits)
}

pub fn from_floats(floats: [f32; 4]) -> u128 {
    from_words(floats.map(f32::to_bits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn element_zero_is_the_most_significant() {
        let value = 0x0011_2233_4455_6677_8899_AABB_CCDD_EEFFu128;
        assert_eq!(bytes(value)[0], 0x00);
        assert_eq!(halves(value)[1], 0x2233);
        assert_eq!(words(value)[3], 0xCCDD_EEFF);
        assert_eq!(from_words(words(value)), value);
        assert_eq!(from_halves(halves(value)), value);
    }
}
