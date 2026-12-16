// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The bits of a sample in EDRAM for each render target format: what a colour image's values or
//! a depth image's depth and stencil are as EDRAM words, and back. The renderer draws into
//! Vulkan images; when another reading takes the same tiles, the image's samples are stored as
//! these words and the other reading's are loaded from them. This is the reference the GPU
//! shaders doing that follow, and their tests compare with.
//!
//! Channel order, from the data of titles (the a2xx rnndb and the homebrew gpu-005 say nothing
//! of it):
//! - Every format keeps its first channel (red) in the low bits of the word, then the others
//!   upwards: 8:8:8:8 has red, green, blue, alpha from bits 7-0 up to 31-24 (an unswapped D24S8
//!   depth resolve read ZYXW has its stencil in Z and depth[15:8] in X — Forza Horizon 2 and Far
//!   Cry 3 — and Far Cry 3 restores stencil/depth into an 8:8:8:8 target at the depth buffer's
//!   base by trading X and Z back or writing stencil alone with RB_COLOR_MASK = 1); 2:10:10:10
//!   and 16-bit formats order red low as well (RB_COLOR_CLEAR of 2:10:10:10; memory export packs
//!   16-bit pairs component 0 low, Gears of War 3).
//! - D24S8: depth in the high 24 bits, stencil in the low 8 (RB_DEPTH_CLEAR's layout; gpu-005
//!   clears to 0xFFFFFF00, depth all ones and stencil 0). Float depth (RB_DEPTH_INFO bit 16) is
//!   R6xx's unsigned E4M20, exponent bias 15.
//! - A 64-bit sample: its first word holds red and green (red low), its second blue and alpha;
//!   32:32 float red then green (inferred, as memory export packs 16:16:16:16).
//!
//! Inferred, not seen: 16-bit fixed formats step 1/1024 over -32..32 (the range the renderer
//! has kept them in; any consistent step reads a format back as itself exactly); 7e3 rounding
//! to nearest, ties to even. The gamma 8:8:8:8 format (1) is stored as 8:8:8:8: the renderer
//! keeps what the shader wrote, without the write side's gamma curve.

/// RB_COLOR_INFO COLOR_FORMAT (bits 16-19, Xenos numbering)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColorFormat {
    /// 0: 8:8:8:8
    Unorm8,
    /// 1: 8:8:8:8 gamma
    Unorm8Gamma,
    /// 2: 2:10:10:10
    Unorm10,
    /// 3: 2:10:10:10 with 7e3 float colour channels
    Float10,
    /// 4: 16:16 fixed
    Fixed16x2,
    /// 5: 16:16:16:16 fixed
    Fixed16x4,
    /// 6: 16:16 float
    Float16x2,
    /// 7: 16:16:16:16 float
    Float16x4,
    /// 10: 2:10:10:10 read as 16:16:16:16 (its bits are 2:10:10:10's)
    Unorm10As16,
    /// 12: 2:10:10:10 float read as 16:16:16:16
    Float10As16,
    /// 14: 32 float
    Float32,
    /// 15: 32:32 float
    Float32x2,
}

impl ColorFormat {
    pub fn from_field(field: u32) -> Option<Self> {
        Some(match field {
            0 => ColorFormat::Unorm8,
            1 => ColorFormat::Unorm8Gamma,
            2 => ColorFormat::Unorm10,
            3 => ColorFormat::Float10,
            4 => ColorFormat::Fixed16x2,
            5 => ColorFormat::Fixed16x4,
            6 => ColorFormat::Float16x2,
            7 => ColorFormat::Float16x4,
            10 => ColorFormat::Unorm10As16,
            12 => ColorFormat::Float10As16,
            14 => ColorFormat::Float32,
            15 => ColorFormat::Float32x2,
            _ => return None,
        })
    }

    /// The format field of the format with the same EDRAM bits: gamma 8:8:8:8 is stored as
    /// 8:8:8:8, the "as 16:16:16:16" formats as the 2:10:10:10 ones they read (they differ
    /// only in how blending works on them). Readings of one bits field are one reading
    pub fn bits_field(field: u32) -> u32 {
        match Self::from_field(field) {
            Some(ColorFormat::Unorm8Gamma) => 0,
            Some(ColorFormat::Unorm10As16) => 2,
            Some(ColorFormat::Float10As16) => 3,
            _ => field,
        }
    }

    pub fn sample_size(self) -> super::SampleSize {
        match self {
            ColorFormat::Fixed16x4 | ColorFormat::Float16x4 | ColorFormat::Float32x2 => {
                super::SampleSize::Bits64
            }
            _ => super::SampleSize::Bits32,
        }
    }

    /// The EDRAM words of a sample whose image holds `value` (red, green, blue, alpha; the
    /// second word 0 for a 32-bit format)
    pub fn encode(self, value: [f32; 4]) -> [u32; 2] {
        let [r, g, b, a] = value;
        match self {
            ColorFormat::Unorm8 | ColorFormat::Unorm8Gamma => [
                [a, b, g, r]
                    .iter()
                    .fold(0, |word, &c| word << 8 | unorm(c, 8)),
                0,
            ],
            ColorFormat::Unorm10 | ColorFormat::Unorm10As16 => [
                unorm(a, 2) << 30 | unorm(b, 10) << 20 | unorm(g, 10) << 10 | unorm(r, 10),
                0,
            ],
            ColorFormat::Float10 | ColorFormat::Float10As16 => [
                unorm(a, 2) << 30 | float7e3(b) << 20 | float7e3(g) << 10 | float7e3(r),
                0,
            ],
            ColorFormat::Fixed16x2 => [fixed16(g) << 16 | fixed16(r), 0],
            ColorFormat::Fixed16x4 => {
                [fixed16(g) << 16 | fixed16(r), fixed16(a) << 16 | fixed16(b)]
            }
            ColorFormat::Float16x2 => [half(g) << 16 | half(r), 0],
            ColorFormat::Float16x4 => [half(g) << 16 | half(r), half(a) << 16 | half(b)],
            ColorFormat::Float32 => [r.to_bits(), 0],
            ColorFormat::Float32x2 => [r.to_bits(), g.to_bits()],
        }
    }

    /// What an image of this format holds for a sample of EDRAM words `words` (the channels a
    /// format lacks: 0, alpha 1)
    pub fn decode(self, words: [u32; 2]) -> [f32; 4] {
        let [low, high] = words;
        let field = |word: u32, shift: u32, bits: u32| word >> shift & ((1 << bits) - 1);
        let unorm_of = |word: u32, shift: u32, bits: u32| {
            field(word, shift, bits) as f32 / ((1 << bits) - 1) as f32
        };
        match self {
            ColorFormat::Unorm8 | ColorFormat::Unorm8Gamma => {
                [0, 8, 16, 24].map(|shift| unorm_of(low, shift, 8))
            }
            ColorFormat::Unorm10 | ColorFormat::Unorm10As16 => [
                unorm_of(low, 0, 10),
                unorm_of(low, 10, 10),
                unorm_of(low, 20, 10),
                unorm_of(low, 30, 2),
            ],
            ColorFormat::Float10 | ColorFormat::Float10As16 => [
                from_float7e3(field(low, 0, 10)),
                from_float7e3(field(low, 10, 10)),
                from_float7e3(field(low, 20, 10)),
                unorm_of(low, 30, 2),
            ],
            ColorFormat::Fixed16x2 => [from_fixed16(low), from_fixed16(low >> 16), 0.0, 1.0],
            ColorFormat::Fixed16x4 => [
                from_fixed16(low),
                from_fixed16(low >> 16),
                from_fixed16(high),
                from_fixed16(high >> 16),
            ],
            ColorFormat::Float16x2 => [from_half(low), from_half(low >> 16), 0.0, 1.0],
            ColorFormat::Float16x4 => [
                from_half(low),
                from_half(low >> 16),
                from_half(high),
                from_half(high >> 16),
            ],
            ColorFormat::Float32 => [f32::from_bits(low), 0.0, 0.0, 1.0],
            ColorFormat::Float32x2 => [f32::from_bits(low), f32::from_bits(high), 0.0, 1.0],
        }
    }
}

/// RB_DEPTH_INFO DEPTH_FORMAT (bit 16)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DepthFormat {
    /// 24-bit unsigned normalized depth, 8-bit stencil
    Unorm24,
    /// 24-bit unsigned E4M20 float depth, 8-bit stencil
    Float24,
}

impl DepthFormat {
    pub fn from_field(field: u32) -> Self {
        if field & 1 == 0 {
            DepthFormat::Unorm24
        } else {
            DepthFormat::Float24
        }
    }

    /// The EDRAM word of depth `depth` (0..1) and stencil `stencil`
    pub fn encode(self, depth: f32, stencil: u8) -> u32 {
        let bits = match self {
            DepthFormat::Unorm24 => unorm(depth, 24),
            DepthFormat::Float24 => float24(depth),
        };
        bits << 8 | u32::from(stencil)
    }

    /// Depth and stencil of an EDRAM word
    pub fn decode(self, word: u32) -> (f32, u8) {
        let bits = word >> 8;
        let depth = match self {
            DepthFormat::Unorm24 => bits as f32 / UNORM24_MAX,
            DepthFormat::Float24 => from_float24(bits),
        };
        (depth, word as u8)
    }
}

/// The largest unsigned normalized 24-bit depth
const UNORM24_MAX: f32 = ((1 << 24) - 1) as f32;

/// Unsigned normalized `bits`-bit value of `value` (clamped to 0..1, rounded to nearest)
fn unorm(value: f32, bits: u32) -> u32 {
    let max = ((1u64 << bits) - 1) as f64;
    // NaN to 0, as clamp would keep it
    let value = if value.is_nan() { 0.0 } else { value };
    (f64::from(value).clamp(0.0, 1.0) * max).round() as u32
}

/// 16-bit fixed formats: steps of 1/1024, -32 to 32 less a step
const FIXED16_STEPS_PER_UNIT: f32 = 1024.0;

fn fixed16(value: f32) -> u32 {
    let value = if value.is_nan() { 0.0 } else { value };
    let stored = (value * FIXED16_STEPS_PER_UNIT)
        .round()
        .clamp(i16::MIN as f32, i16::MAX as f32);
    stored as i16 as u16 as u32
}

fn from_fixed16(bits: u32) -> f32 {
    f32::from(bits as u16 as i16) / FIXED16_STEPS_PER_UNIT
}

/// 7e3: 3-bit exponent biased by 3, 7-bit mantissa, no sign; 0 to 31.875
const FLOAT7E3_MAX: f32 = 31.875;

fn float7e3(value: f32) -> u32 {
    if !(value > 0.0) {
        return 0;
    }
    let value = value.min(FLOAT7E3_MAX);
    // Below 2^-2 a fixed step of 2^-9 (exponent 0); 2^-2 itself is exponent 1, mantissa 0
    if value < 0.25 {
        return round_even(value * 512.0);
    }
    let exponent = ((value.to_bits() >> 23) & 0xFF) as i32 - 127;
    let mantissa = round_even((value / 2f32.powi(exponent) - 1.0) * 128.0);
    // A mantissa rounding up to 128 carries into the exponent (the bits add up so); the
    // clamp to the largest value keeps the top from carrying past it
    (((exponent + 3) as u32) << 7) + mantissa
}

fn from_float7e3(bits: u32) -> f32 {
    let exponent = (bits >> 7) & 7;
    let mantissa = bits & 0x7F;
    if exponent == 0 {
        mantissa as f32 / 512.0
    } else {
        (128 + mantissa) as f32 * 2f32.powi(exponent as i32 - 10)
    }
}

fn round_even(value: f32) -> u32 {
    let floor = value.floor();
    let rest = value - floor;
    let up = rest > 0.5 || (rest == 0.5 && floor as u32 % 2 == 1);
    floor as u32 + u32::from(up)
}

/// R6xx unsigned E4M20 float depth, exponent bias 15: below 2^-14 a fixed step of 2^-34, the
/// rest binary32 with three mantissa bits dropped (rounded to nearest, ties to even)
fn float24(value: f32) -> u32 {
    if !(value > 0.0) {
        return 0;
    }
    let value = value.min(1.0);
    if value < 2f32.powi(-14) {
        return round_even(value * 2f32.powi(34));
    }
    let bits = value.to_bits();
    let rounded = bits + 3 + ((bits >> 3) & 1);
    (rounded - (112 << 23)) >> 3
}

fn from_float24(bits: u32) -> f32 {
    let exponent = bits >> 20;
    let mantissa = bits & 0xF_FFFF;
    if exponent == 0 {
        return mantissa as f32 * 2f32.powi(-34);
    }
    f32::from_bits((exponent + 112) << 23 | mantissa << 3).min(1.0)
}

fn half(value: f32) -> u32 {
    u32::from(crate::half_float::float_to_half(value.to_bits()))
}

fn from_half(bits: u32) -> f32 {
    crate::half_float::half_to_f32(bits as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every 32-bit format's word goes through its image values and back unchanged (10-bit and
    /// 8-bit channels each through all their values, the rest sampled)
    fn words_survive(format: ColorFormat, words: impl Iterator<Item = u32>) {
        for word in words {
            let value = format.decode([word, 0]);
            assert_eq!(
                format.encode(value),
                [word, 0],
                "{format:?} {word:08X}: {value:?}"
            );
        }
    }

    #[test]
    fn formats_with_the_same_bits_share_a_bits_field() {
        let colour = [0.25, 0.5, 0.75, 1.0];
        for field in [0, 1, 2, 3, 4, 5, 6, 7, 10, 12, 14, 15] {
            let format = ColorFormat::from_field(field).unwrap();
            let same = ColorFormat::from_field(ColorFormat::bits_field(field)).unwrap();
            assert_eq!(format.encode(colour), same.encode(colour), "format {field}");
        }
        assert_eq!(ColorFormat::bits_field(1), 0);
        assert_eq!(ColorFormat::bits_field(10), 2);
        assert_eq!(ColorFormat::bits_field(12), 3);
        assert_eq!(ColorFormat::bits_field(7), 7);
    }

    #[test]
    fn channels_lie_where_the_formats_keep_them() {
        let to = |c: u32| c as f32 / 255.0;
        // 8:8:8:8: red in the low byte, alpha in the top byte, like the other formats
        assert_eq!(
            ColorFormat::Unorm8.encode([to(1), to(2), to(3), to(4)]),
            [0x0403_0201, 0]
        );
        assert_eq!(
            ColorFormat::Unorm10.encode([1.0, 0.0, 0.0, 0.0]),
            [0x3FF, 0]
        );
        assert_eq!(
            ColorFormat::Unorm10.encode([0.0, 0.0, 0.0, 1.0]),
            [0xC000_0000, 0]
        );
        assert_eq!(
            ColorFormat::Float16x2.encode([1.0, 0.0, 0.0, 0.0]),
            [0x3C00, 0]
        );
        assert_eq!(
            ColorFormat::Float16x4.encode([1.0, 2.0, -2.0, 0.5]),
            [0x4000_3C00, 0x3800_C000]
        );
        assert_eq!(
            ColorFormat::Float32x2.encode([1.0, 2.0, 0.0, 0.0]),
            [1f32.to_bits(), 2f32.to_bits()]
        );
    }

    #[test]
    fn a_depth_word_read_as_colour_has_its_stencil_in_red() {
        let word = DepthFormat::Float24.encode(0.13615, 0x84);
        let colour = ColorFormat::Unorm8.decode([word, 0]);
        assert_eq!((colour[0] * 255.0).round(), 132.0);
        assert_eq!(ColorFormat::Unorm8.encode(colour), [word, 0]);
        let (depth, stencil) = DepthFormat::Float24.decode(word);
        assert_eq!(stencil, 0x84);
        assert!((depth - 0.13615).abs() < 1e-6, "{depth}");
    }

    #[test]
    fn eight_and_ten_bit_channels_survive_every_value() {
        let spread = |shift: u32| (0..1024u32).map(move |v| v << shift | 0x40_0000);
        for format in [ColorFormat::Unorm8, ColorFormat::Unorm8Gamma] {
            words_survive(format, (0..256u32).map(|v| v * 0x0101_0101 ^ 0x00FF_0000));
            words_survive(format, (0..256u32).map(|v| v << 24 | 0x7F80_01));
        }
        for format in [
            ColorFormat::Unorm10,
            ColorFormat::Unorm10As16,
            ColorFormat::Float10,
            ColorFormat::Float10As16,
        ] {
            for shift in [0, 10, 20] {
                words_survive(format, spread(shift).map(|w| w & 0x3FFF_FFFF));
            }
            words_survive(format, (0..4u32).map(|a| a << 30 | 0x155));
        }
    }

    #[test]
    fn float10_rounds_to_its_nearest_value() {
        let f = ColorFormat::Float10;
        let red = |value: f32| f.encode([value, 0.0, 0.0, 0.0])[0] & 0x3FF;
        assert_eq!(red(1.0), 3 << 7);
        assert_eq!(red(31.875), 0x3FF);
        assert_eq!(red(1000.0), 0x3FF);
        assert_eq!(red(-1.0), 0);
        assert_eq!(red(f32::NAN), 0);
        // 0.25 is the first normal value; the step below it 2^-9
        assert_eq!(red(0.25), 1 << 7);
        assert_eq!(red(0.25 - 1.0 / 512.0), 0x7F);
        // Half a step above 1.0 ties to even (mantissa 0), a little more rounds up
        assert_eq!(red(1.0 + 1.0 / 256.0), 3 << 7);
        assert_eq!(red(1.0 + 1.0 / 256.0 + 1e-4), 3 << 7 | 1);
        // A mantissa rounding up carries into the exponent
        assert_eq!(red(1.999), 4 << 7);
    }

    #[test]
    fn sixteen_bit_formats_survive_their_values() {
        for format in [ColorFormat::Fixed16x2, ColorFormat::Float16x2] {
            let finite = |v: u32| format != ColorFormat::Float16x2 || v & 0x7C00 != 0x7C00;
            words_survive(
                format,
                (0..0x1_0000u32)
                    .filter(|&v| finite(v))
                    .map(|v| v << 16 | (v * 7 & 0xFFFF))
                    .filter(|&w| finite(w & 0xFFFF)),
            );
        }
        let fixed = ColorFormat::Fixed16x4;
        assert_eq!(
            fixed.encode([1.0, -1.0, 32.0, -32.0]),
            [0xFC00_0400, 0x8000_7FFF]
        );
        assert_eq!(
            fixed.decode([0xFC00_0400, 0x8000_7FFF]),
            [1.0, -1.0, 32767.0 / 1024.0, -32.0]
        );
    }

    #[test]
    fn unorm24_depth_is_the_float_just_above_its_bits_over_2_to_the_24() {
        // The shaders decode so, without a division (edram_memory/edram.glsl from_unorm24)
        for bits in 1..1u32 << 24 {
            let above = f32::from_bits((bits as f32 * 2f32.powi(-24)).to_bits() + 1);
            assert_eq!(
                DepthFormat::Unorm24.decode(bits << 8).0,
                above,
                "{bits:06X}"
            );
        }
    }

    #[test]
    fn depth_words_survive_both_depth_formats() {
        for format in [DepthFormat::Unorm24, DepthFormat::Float24] {
            // Float depth up to 1.0 (0xF00000); every 7th value and the ends
            let top = if format == DepthFormat::Float24 {
                0xF0_0000
            } else {
                0xFF_FFFF
            };
            for bits in (0..=top).step_by(7).chain([0, 1, top]) {
                let word = bits << 8 | (bits & 0xFF);
                let (depth, stencil) = format.decode(word);
                assert_eq!(format.encode(depth, stencil), word, "{format:?} {bits:06X}");
            }
        }
        assert_eq!(DepthFormat::Unorm24.encode(1.0, 0), 0xFFFF_FF00);
        assert_eq!(DepthFormat::Float24.encode(1.0, 0xFF), 0xF000_00FF);
        assert_eq!(DepthFormat::Float24.encode(2f32.powi(-34), 0), 1 << 8);
        // Half a step (2^-22 between 0.5 and 1) ties to the even mantissa
        let half_up =
            |steps: u32| DepthFormat::Float24.encode(0.5 + steps as f32 * 2f32.powi(-22), 0) >> 8;
        assert_eq!(half_up(1), 14 << 20);
        assert_eq!(half_up(3), 14 << 20 | 2);
    }

    /// D24S8 `(depth << 8) | stencil` aliased as 8:8:8:8 colour in EDRAM keeps stencil in red
    /// (bits 7-0) and depth[7:0], depth[15:8], depth[23:16] in green, blue, alpha upwards.
    #[test]
    fn depth_stencil_word_aliases_unorm8_with_stencil_in_red_and_depth_in_gba() {
        const DEPTH_BITS: u32 = 0xD8_96_3C;
        const STENCIL: u8 = 0x41;
        const WORD: u32 = (DEPTH_BITS << 8) | STENCIL as u32;
        let (depth, stencil) = DepthFormat::Float24.decode(WORD);
        assert_eq!(stencil, STENCIL);
        assert_eq!(DepthFormat::Float24.encode(depth, stencil), WORD);
        let rgba = ColorFormat::Unorm8.decode([WORD, 0]);
        assert_eq!(
            rgba,
            [0x41, 0x3C, 0x96, 0xD8].map(|byte| byte as f32 / 255.0)
        );
        assert_eq!(ColorFormat::Unorm8.encode(rgba), [WORD, 0]);
    }
}
