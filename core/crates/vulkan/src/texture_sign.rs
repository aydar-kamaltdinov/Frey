// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The fetch constant's sign field (SQ_TEX_0 SIGN_X..W, 2 bits a component; a2xx rnndb
//! `sq_tex_sign`): unsigned, signed (two's complement), unsigned biased (2c - 1) or gamma. It
//! applies to each fixed-point component before filtering, as a texel's value: a signed
//! component that is filtered as unsigned bytes passes through -1 between two small values of
//! opposite sign (Alone in the Dark's signed normal maps).
//!
//! - Float formats: the field means nothing (D3D sets it anyway).
//! - Signed DXN/DXT5A: signed BC images (`renderer::native_compressed_format`).
//! - Every other fixed-point fetch with a signed or biased component: its texels converted here,
//!   component by component from their stored bits, into a format that holds every reading
//!   (`converted_format`). D3D9's signed formats (V8U8 = 8:8, Q8W8V8U8 = 8:8:8:8, V16U16) and its
//!   mixed ones (X8L8V8U8, A2W10V10U10: one unsigned component) come out of the same rule.
//!
//! Signed n-bit values read as value / (2^(n-1) - 1), the most negative one as -1 too (the
//! D3D10 SNORM rule, which signed BC images follow as well).

use ash::vk;

use crate::xenos_formats::{
    FORMAT_10_10_10_2, FORMAT_16, FORMAT_16_16, FORMAT_16_16_16_16, FORMAT_1_5_5_5,
    FORMAT_2_10_10_10, FORMAT_32, FORMAT_32_32, FORMAT_32_32_32_32, FORMAT_4_4_4_4, FORMAT_5_5_5_1,
    FORMAT_5_6_5, FORMAT_6_5_5, FORMAT_8_8,
};
use frey_gpu::texture::{FORMAT_8, FORMAT_8_8_8_8};

/// One component's sign (a2xx rnndb `sq_tex_sign`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sign {
    Unsigned,
    Signed,
    Biased,
    Gamma,
}

/// Bits of a component's sign in the field
const SIGN_BITS: u32 = 2;
const SIGN_MASK: u32 = 3;

/// The four components' signs of a fetch constant's sign field (`(words[0] >> 2) & 0xFF`)
pub(crate) fn signs(field: u32) -> [Sign; 4] {
    std::array::from_fn(
        |component| match (field >> (component as u32 * SIGN_BITS)) & SIGN_MASK {
            0 => Sign::Unsigned,
            1 => Sign::Signed,
            2 => Sign::Biased,
            _ => Sign::Gamma,
        },
    )
}

/// A fixed-point texture format's element: its bytes and each component's bits from the
/// lowest (X first; the order the 8:8:8:8 decode and the packed vertex formats use). One
/// component formats (8, 16) read it in every component, as their decode does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Element {
    pub bytes: u32,
    pub bits: [u32; 4],
    pub replicated: bool,
}

pub(crate) fn element(format: u32) -> Option<Element> {
    let element = |bytes, bits, replicated| {
        Some(Element {
            bytes,
            bits,
            replicated,
        })
    };
    match format {
        FORMAT_8 => element(1, [8, 0, 0, 0], true),
        FORMAT_16 => element(2, [16, 0, 0, 0], true),
        FORMAT_8_8 => element(2, [8, 8, 0, 0], false),
        FORMAT_8_8_8_8 => element(4, [8, 8, 8, 8], false),
        FORMAT_1_5_5_5 => element(2, [5, 5, 5, 1], false),
        FORMAT_4_4_4_4 => element(2, [4, 4, 4, 4], false),
        FORMAT_5_6_5 => element(2, [5, 6, 5, 0], false),
        FORMAT_2_10_10_10 => element(4, [10, 10, 10, 2], false),
        FORMAT_16_16 => element(4, [16, 16, 0, 0], false),
        FORMAT_16_16_16_16 => element(8, [16, 16, 16, 16], false),
        // `xenos_formats::FORMAT_6_5_5` and the rest: X from the lowest bits
        FORMAT_6_5_5 => element(2, [5, 5, 6, 0], false),
        FORMAT_5_5_5_1 => element(2, [1, 5, 5, 5], false),
        FORMAT_10_10_10_2 => element(4, [2, 10, 10, 10], false),
        // One component in every component, as 8 and 16
        FORMAT_32 => element(4, [32, 0, 0, 0], true),
        FORMAT_32_32 => element(8, [32, 32, 0, 0], false),
        FORMAT_32_32_32_32 => element(16, [32, 32, 32, 32], false),
        _ => None,
    }
}

/// Whether a fetch of `format` with sign field `field` needs its texels converted here: a
/// fixed-point format (or a compressed one decoded to 8-bit components) with a signed or
/// biased component it has
pub(crate) fn needs_conversion(bits: [u32; 4], replicated: bool, field: u32) -> bool {
    signs(field).iter().zip(bits).any(|(&sign, bits)| {
        (bits > 0 || replicated) && matches!(sign, Sign::Signed | Sign::Biased)
    })
}

/// The image format converted texels take: 16-bit signed normalized while the stored
/// components are 10 bits at most (every reading exact to 2^-15), 32-bit floats for 16-bit ones
pub(crate) fn converted_format(bits: [u32; 4]) -> vk::Format {
    if bits.iter().any(|&bits| bits > 10) {
        vk::Format::R32G32B32A32_SFLOAT
    } else {
        vk::Format::R16G16B16A16_SNORM
    }
}

/// Bytes a converted texel takes in `format` (`converted_format`)
pub(crate) fn converted_bytes(format: vk::Format) -> u32 {
    if format == vk::Format::R32G32B32A32_SFLOAT {
        16
    } else {
        8
    }
}

/// A component's reading: `raw` its stored `bits`. A component the format lacks reads 0 (X,
/// Y, Z) or 1 (W), as the decode gives them.
pub(crate) fn component(raw: u32, bits: u32, sign: Sign, component: usize) -> f32 {
    if bits == 0 {
        return if component == 3 { 1.0 } else { 0.0 };
    }
    let max = ((1u64 << bits) - 1) as f32;
    let unsigned = raw as f32 / max;
    match sign {
        Sign::Unsigned => unsigned,
        Sign::Biased => 2.0 * unsigned - 1.0,
        Sign::Signed if bits == 1 => -(raw as f32),
        Sign::Signed => {
            let value = ((raw << (32 - bits)) as i32 >> (32 - bits)) as f32;
            (value / ((1u32 << (bits - 1)) - 1) as f32).max(-1.0)
        }
        // Gamma is an 8-bit reading (D3D's sRGB textures are 8-bit or compressed): wider
        // components read unsigned (Gears of War 3's 16:16:16:16 histogram counts, gamma in
        // their sign field, came out curved)
        Sign::Gamma if bits > 8 => unsigned,
        // The sRGB curve, as the gamma images elsewhere decode it
        Sign::Gamma => srgb_to_linear(unsigned),
    }
}

/// The four components of one element's little-endian value (after the endian swap)
pub(crate) fn raw_components(value: u128, element: &Element) -> [u32; 4] {
    let mut shift = 0;
    let mut raw = [0u32; 4];
    for (out, &bits) in raw.iter_mut().zip(&element.bits) {
        if bits > 0 {
            *out = ((value >> shift) & ((1u128 << bits) - 1)) as u32;
            shift += bits;
        }
    }
    if element.replicated {
        raw = [raw[0]; 4];
    }
    raw
}

fn snorm(value: f32) -> [u8; 2] {
    ((value.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16).to_le_bytes()
}

/// Decoded BC channels have exactly 256 possible values. Reuse the scalar
/// conversion (including its rounding) before filtering or mip generation.
pub(crate) fn convert_blocks(
    out: &mut Vec<u8>,
    rgba: &[[u8; 4]],
    bits: [u32; 4],
    signs: [Sign; 4],
) {
    type Table = [[u8; 2]; 256];
    static TABLES: std::sync::OnceLock<[Table; 4]> = std::sync::OnceLock::new();
    const ZERO: Table = [[0; 2]; 256];
    const ONE: Table = [i16::MAX.to_le_bytes(); 256];
    let tables = TABLES.get_or_init(|| {
        [Sign::Unsigned, Sign::Signed, Sign::Biased, Sign::Gamma]
            .map(|sign| std::array::from_fn(|raw| snorm(component(raw as u32, 8, sign, 0))))
    });
    let [r, g, b, a] = std::array::from_fn(|i| match bits[i] {
        8 => &tables[signs[i] as usize],
        0 if i == 3 => &ONE,
        0 => &ZERO,
        _ => unreachable!("decoded block channel width"),
    });
    for &[x, y, z, w] in rgba {
        let texel = [r[x as usize], g[y as usize], b[z as usize], a[w as usize]];
        out.extend_from_slice(texel.as_flattened());
    }
}

/// Appends one converted texel (`raw` components of `bits`, signs `signs`) in `format`
pub(crate) fn push_texel(
    out: &mut Vec<u8>,
    raw: [u32; 4],
    bits: [u32; 4],
    signs: &[Sign; 4],
    format: vk::Format,
) {
    for (index, (&raw, &bits)) in raw.iter().zip(&bits).enumerate() {
        let value = component(raw, bits, signs[index], index);
        if format == vk::Format::R32G32B32A32_SFLOAT {
            out.extend_from_slice(&value.to_le_bytes());
        } else {
            out.extend_from_slice(&snorm(value));
        }
    }
}

/// The linear value of an sRGB-encoded one
pub(crate) fn srgb_to_linear(encoded: f32) -> f32 {
    if encoded <= 0.04045 {
        encoded / 12.92
    } else {
        ((encoded + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoded_bc_matches_scalar_for_every_byte_and_sign_field() {
        let pixels: Vec<_> = (0..=255u8).map(|x| [x, !x, x ^ 85, x ^ 170]).collect();
        for bits in [[8; 4], [8, 8, 0, 0], [8, 0, 0, 0]] {
            for field in 0..=255 {
                let signs = signs(field);
                let format = converted_format(bits);
                let mut want = Vec::new();
                for p in &pixels {
                    push_texel(&mut want, p.map(u32::from), bits, &signs, format);
                }
                let mut got = Vec::new();
                convert_blocks(&mut got, &pixels, bits, signs);
                assert_eq!(got, want, "sign field {field}, layout {bits:?}");
            }
        }
    }

    #[test]
    fn the_sign_field_gives_each_component_its_reading() {
        // Alone in the Dark's normal maps: every component signed; Forza Horizon 2's: X, Y, Z
        // biased
        assert_eq!(signs(0x55), [Sign::Signed; 4]);
        assert_eq!(
            signs(0b0010_1010),
            [Sign::Biased, Sign::Biased, Sign::Biased, Sign::Unsigned]
        );
        assert_eq!(signs(0x3F)[..3], [Sign::Gamma; 3]);
    }

    #[test]
    fn signed_components_are_twos_complement_over_the_largest_positive_value() {
        assert_eq!(component(0x7F, 8, Sign::Signed, 0), 1.0);
        assert_eq!(component(0x81, 8, Sign::Signed, 0), -1.0);
        assert_eq!(component(0x80, 8, Sign::Signed, 0), -1.0);
        assert_eq!(component(0xFF, 8, Sign::Signed, 0), -1.0 / 127.0);
        assert_eq!(component(0x1FF, 10, Sign::Signed, 0), 1.0);
        assert_eq!(component(0x3FF, 10, Sign::Signed, 0), -1.0 / 511.0);
        assert_eq!(component(0, 8, Sign::Biased, 0), -1.0);
        assert_eq!(component(255, 8, Sign::Biased, 0), 1.0);
        assert_eq!(component(255, 8, Sign::Unsigned, 0), 1.0);
        // Components the format lacks
        assert_eq!(component(0, 0, Sign::Signed, 2), 0.0);
        assert_eq!(component(0, 0, Sign::Signed, 3), 1.0);
    }

    #[test]
    fn only_signed_or_biased_fixed_point_components_need_conversion() {
        let rgba = element(FORMAT_8_8_8_8).unwrap();
        assert!(needs_conversion(rgba.bits, false, 0x55));
        assert!(!needs_conversion(rgba.bits, false, 0));
        assert!(!needs_conversion(rgba.bits, false, 0x3F));
        // 8:8 signed on a missing Z only: nothing to convert
        let two = element(FORMAT_8_8).unwrap();
        assert!(!needs_conversion(two.bits, false, 0b01_0000));
        // D3D9's A2W10V10U10: W unsigned, the rest signed
        assert!(needs_conversion(
            element(FORMAT_2_10_10_10).unwrap().bits,
            false,
            0b00_010101
        ));
        assert!(element(crate::xenos_formats::FORMAT_16_16_FLOAT).is_none());
    }

    #[test]
    fn components_come_from_the_lowest_bits_up() {
        let packed = element(FORMAT_2_10_10_10).unwrap();
        let value = 0x3FF | (0x200 << 10) | (1 << 20) | (2 << 30);
        assert_eq!(raw_components(value, &packed), [0x3FF, 0x200, 1, 2]);
        assert_eq!(raw_components(0xAB, &element(FORMAT_8).unwrap()), [0xAB; 4]);
        // 16:16 (D3D9's V16U16, G16R16): X in the low half, as 8:8's X in the low byte
        let pair = element(FORMAT_16_16).unwrap();
        assert_eq!(pair.bytes, 4);
        assert_eq!(raw_components(0x8001_7FFF, &pair), [0x7FFF, 0x8001, 0, 0]);
        assert_eq!(converted_format(pair.bits), vk::Format::R32G32B32A32_SFLOAT);
        assert_eq!(
            converted_format(packed.bits),
            vk::Format::R16G16B16A16_SNORM
        );
        assert_eq!(
            converted_format(element(FORMAT_16).unwrap().bits),
            vk::Format::R32G32B32A32_SFLOAT
        );
    }

    #[test]
    fn a_mixed_texel_converts_each_component_by_its_own_sign() {
        // X8L8V8U8 as 8:8:8:8: U, V signed, L unsigned, X unused
        let mut out = Vec::new();
        let signs = signs(0b00_00_01_01);
        push_texel(
            &mut out,
            [0x81, 0x7F, 0xFF, 0],
            [8; 4],
            &signs,
            vk::Format::R16G16B16A16_SNORM,
        );
        let values: Vec<i16> = out
            .chunks(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(values, vec![-i16::MAX, i16::MAX, i16::MAX, 0]);
    }
}
