// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Regression tests for allocation-only changes. The reference below is the original
//! b9069c7 packing algorithm; these tests preserve it, not prove Xenos format semantics.
use super::*;

const FORMATS: [u32; 5] = [
    FORMAT_32_32_32_32_FLOAT_EXPORT,
    FORMAT_32_32_FLOAT_EXPORT,
    FORMAT_32_FLOAT,
    FORMAT_16_16_16_16_FLOAT,
    FORMAT_8_8_8_8,
];

fn legacy(data: [u32; 4], format: u32, endian: u32) -> Vec<u8> {
    let half = |bits: u32| -> u32 { float_to_half(bits) as u32 };
    let unorm8 =
        |bits: u32| -> u32 { (f32::from_bits(bits).clamp(0.0, 1.0) * 255.0).round() as u32 };
    let words: Vec<u32> = match format {
        FORMAT_32_32_32_32_FLOAT_EXPORT => data.to_vec(),
        FORMAT_32_32_FLOAT_EXPORT => data[..2].to_vec(),
        FORMAT_32_FLOAT => data[..1].to_vec(),
        FORMAT_16_16_16_16_FLOAT => vec![
            half(data[1]) << 16 | half(data[0]),
            half(data[3]) << 16 | half(data[2]),
        ],
        FORMAT_8_8_8_8 => vec![
            unorm8(data[3]) << 24 | unorm8(data[2]) << 16 | unorm8(data[1]) << 8 | unorm8(data[0]),
        ],
        _ => unreachable!(),
    };
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    frey_gpu::compressed::swap_endian(&mut bytes, endian);
    bytes
}

fn compare(data: [u32; 4]) {
    for format in FORMATS {
        for endian in 0..4 {
            let expected = legacy(data, format, endian);
            let (words, count) = memory_export_words(data, format, 0).expect("known format");
            let mut storage = [0xA5u8; 16];
            let bytes = &mut storage[..count * 4];
            for (chunk, word) in bytes.chunks_exact_mut(4).zip(&words[..count]) {
                chunk.copy_from_slice(&word.to_le_bytes());
            }
            frey_gpu::compressed::swap_endian(bytes, endian);
            assert_eq!(
                bytes,
                expected.as_slice(),
                "format={format} endian={endian} data={data:x?}"
            );
            assert!(storage[count * 4..].iter().all(|&b| b == 0xA5));
        }
    }
}

#[test]
fn packing_matches_legacy_special_floats_and_bit_patterns() {
    for data in [
        [0, 0x8000_0000, 1, 0x8000_0001],
        [0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0x7FA0_0001],
        [0x3F80_0000, 0x3F00_0000, 0xBF80_0000, 0x4000_0000],
        [0x3380_0000, 0x3300_0000, 0x387F_FFFF, 0x3880_0000],
        [0x477F_E000, 0x477F_F000, 0x4780_0000, 0x7F7F_FFFF],
        [0x0123_4567, 0x89AB_CDEF, 0xFEDC_BA98, 0x7654_3210],
    ] {
        compare(data);
    }
}

#[test]
fn packing_matches_legacy_randomized_words() {
    let mut state = 0xF123_4567u32;
    for _ in 0..4096 {
        let data = std::array::from_fn(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        });
        compare(data);
    }
}

#[test]
fn formats_keep_their_original_record_sizes() {
    for (format, count) in FORMATS.into_iter().zip([4, 2, 1, 2, 1]) {
        assert_eq!(memory_export_words([0; 4], format, 0).unwrap().1, count);
    }
}

#[test]
fn unsupported_format_remains_rejected() {
    assert!(memory_export_words([0; 4], u32::MAX, 0).is_none());
}

#[test]
fn fixed_16_16_16_16_exports_integers_or_normalized_values() {
    let format = crate::xenos_formats::FORMAT_16_16_16_16;
    let data = [
        2113.0f32.to_bits(),
        43529.0f32.to_bits(),
        0.5f32.to_bits(),
        70000.0f32.to_bits(),
    ];
    // Gears of War 3's GPU memory copy: eA.z bit 17 (integer), unsigned; component 0 low
    let (words, count) = memory_export_words(data, format, 1 << 17).unwrap();
    assert_eq!(count, 2);
    assert_eq!(words[..2], [43529 << 16 | 2113, 65535 << 16 | 1]);
    // Normalized, unsigned: 0.5 of 65535, the rest clamped to 1
    let (words, _) = memory_export_words(data, format, 0).unwrap();
    assert_eq!(words[..2], [65535 << 16 | 65535, 65535 << 16 | 32768]);
}
