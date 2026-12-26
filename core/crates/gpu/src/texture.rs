// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Texture fetch constants: six words describing a texture (freedreno rnndb `A2XX_SQ_TEX`):
//! word 0 pitch (bits 22-30, in 32-texel units) and tiled flag (bit 31), word 1 format
//! (bits 0-5) and base address (bits 12-31), word 2 width - 1 (bits 0-12) and height - 1
//! (bits 13-25).

pub const WORDS: usize = 6;
/// FMT_8: one 8-bit channel (a2xx_sq_surfaceformat)
pub const FORMAT_8: u32 = 2;
/// FMT_8_8_8_8 (a2xx_sq_surfaceformat)
pub const FORMAT_8_8_8_8: u32 = 6;

/// The `_AS_16_16_16_16` formats (50-56): the same memory as 8:8:8:8, DXT1, DXT2_3, DXT4_5,
/// 2:10:10:10, 10:11:11 and 11:11:10, sampled with 16-bit precision (a2xx_sq_surfaceformat);
/// read here as their base format. Forza Horizon 2's menus use DXT1/DXT4_5 ones (51, 53)
pub fn base_format(format: u32) -> u32 {
    const AS_16_16_16_16: [(u32, u32); 7] = [
        (50, 6),
        (51, 18),
        (52, 19),
        (53, 20),
        (54, 7),
        (55, 16),
        (56, 17),
    ];
    AS_16_16_16_16
        .iter()
        .find(|&&(expanded, _)| expanded == format)
        .map_or(format, |&(_, base)| base)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FetchConstant {
    pub base: u32,
    pub width: u32,
    pub height: u32,
    /// Row pitch in texels
    pub pitch: u32,
    pub format: u32,
    pub tiled: bool,
    /// Endian swap mode (word 1 bits 6-7): 0 none, 1 8-in-16, 2 8-in-32, 3 16-in-32
    pub endian: u32,
}

impl FetchConstant {
    pub fn decode(words: &[u32; WORDS]) -> Self {
        Self {
            pitch: ((words[0] >> 22) & 0x1FF) << 5,
            tiled: words[0] >> 31 != 0,
            format: base_format(words[1] & 0x3F),
            endian: (words[1] >> 6) & 3,
            base: words[1] & !0xFFF,
            width: (words[2] & 0x1FFF) + 1,
            height: ((words[2] >> 13) & 0x1FFF) + 1,
        }
    }
}

/// Memory a 2D texture of fetch `format` takes, tiled (base level; over-counting only makes
/// a reader wait more): 4×4 blocks of a compressed format, else its texel size
pub fn memory_bytes(format: u32, width: u32, height: u32) -> u32 {
    if let Some(block) = crate::compressed::block_bytes(format) {
        return crate::tiling::tiled_size(width.div_ceil(4), height.div_ceil(4), block);
    }
    // Xenos texture formats by size: 32:32:32:32 (float), 32:32:32 float, the 64-bit
    // 16:16:16:16 and 32:32 kinds, the 16-bit and 8-bit ones; others 32-bit
    let texel = match format {
        35 | 38 => 16,
        57 => 12,
        26 | 29 | 32 | 34 | 37 => 8,
        3 | 4 | 5 | 10 | 15 | 24 | 27 | 30 => 2,
        2 | 8 | 9 => 1,
        _ => 4,
    };
    crate::tiling::tiled_size(width, height, texel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_a_720p_constant() {
        let words = [
            (40 << 22) | (1 << 31),
            0x1E00_0000 | FORMAT_8_8_8_8,
            (719 << 13) | 1279,
            0,
            0,
            0,
        ];
        let constant = FetchConstant::decode(&words);
        assert_eq!(
            (constant.width, constant.height, constant.pitch),
            (1280, 720, 1280)
        );
        assert_eq!(constant.base, 0x1E00_0000);
        assert!(constant.tiled);
    }
}
