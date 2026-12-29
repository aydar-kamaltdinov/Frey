// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Texture fetch constants: six words describing a texture (freedreno rnndb `A2XX_SQ_TEX`):
//! word 0 pitch (bits 22-30, in 32-texel units) and tiled flag (bit 31), word 1 format
//! (bits 0-5) and base address (bits 12-31), word 2 width - 1 (bits 0-12) and height - 1
//! (bits 13-25).

pub mod bc;

pub const WORDS: usize = 6;
/// FMT_8: one 8-bit channel (a2xx_sq_surfaceformat)
pub const FORMAT_8: u32 = 2;
/// FMT_8_8_8_8 (a2xx_sq_surfaceformat)
pub const FORMAT_8_8_8_8: u32 = 6;

/// SQ_TEX_5 dimension and SQ_TEX_2's 11:11:10 volume dimensions, less one.
const DIMENSION_2D: u32 = 1;
const DIMENSION_3D: u32 = 2;
const DIMENSION_CUBE: u32 = 3;
const STACKED: u32 = 1 << 10;
/// SQ_TEX_5: levels with a side of 16 texels or less share a tile.
pub const PACKED_MIPS: u32 = 1 << 11;
const CUBE_FACES: u32 = 6;
const CUBE_FACE_ALIGNMENT: u32 = 4096;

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

/// Number of levels up to SQ_TEX_4's maximum LOD, limited by the longest side.
pub fn stored_levels(words: &[u32; WORDS], width: u32, height: u32) -> u32 {
    let last = (words[4] >> 6) & 0xF;
    (last + 1).min(32 - width.max(height).max(1).leading_zeros())
}

/// Test the base and the separate mip chain in physical RAM. A TEX instruction
/// can override the descriptor's base-only filter, so include all stored levels.
pub fn fetch_overlaps(words: &[u32; WORDS], touches: impl Fn(u32, u32) -> bool) -> bool {
    let fetch = FetchConstant::decode(words);
    let bytes = base_bytes(words, fetch);
    if touches(crate::bus::physical_address(fetch.base), bytes) {
        return true;
    }
    let mips = words[5] & !0xFFF;
    if mips == 0 {
        return false;
    }
    let mip_bytes = bc::mip_bytes(words, fetch, bytes);
    touches(crate::bus::physical_address(mips), mip_bytes)
}

/// Conservative byte bound for dependencies on a texture's base level. The command
/// processor and MEMEXPORT both need to account for row and slice padding.
/// An unused descriptor can exceed RAM, so never wrap its bound back to zero.
pub fn fetch_bytes(words: &[u32; WORDS]) -> u32 {
    base_bytes(words, FetchConstant::decode(words))
}

fn base_bytes(words: &[u32; WORDS], fetch: FetchConstant) -> u32 {
    let slice = |width, height| memory_bytes(fetch.format, fetch.pitch.max(width), height);
    match (words[5] >> 9) & 3 {
        DIMENSION_3D => {
            let width = (words[2] & 0x7FF) + 1;
            let height = ((words[2] >> 11) & 0x7FF) + 1;
            let depth = (words[2] >> 22) + 1;
            let slices = if fetch.tiled {
                depth.next_multiple_of(crate::tiling::VOLUME_BLOCK[2])
            } else {
                depth
            };
            slice(width, height).saturating_mul(slices)
        }
        // Each face starts on a page, even for a small linear texture.
        DIMENSION_CUBE => slice(fetch.width, fetch.height)
            .next_multiple_of(CUBE_FACE_ALIGNMENT)
            .saturating_mul(CUBE_FACES),
        _ => slice(fetch.width, fetch.height),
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
    // Small texels can swizzle past the final padded row of a tile.
    if texel <= 2 {
        crate::tiling::tiled_extent(width, height, texel)
    } else {
        crate::tiling::tiled_size(width, height, texel)
    }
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

    #[test]
    fn a_bc_chain_does_not_wait_for_the_next_allocation() {
        // 1024x1024 BC1. Mips 512, 256, 128, 64 and 32 occupy 16+4+1+1+1 tiles.
        const MIPS: u32 = 0x200000;
        const CHAIN_BYTES: u32 = 23 * 32 * 32 * 8;
        let mut words = [
            2 | (32 << 22) | (1 << 31),
            0x100000 | 51, // DXT1_AS_16_16_16_16
            1023 | (1023 << 13),
            1 << 23,
            10 << 6,
            MIPS | (DIMENSION_2D << 9) | PACKED_MIPS,
        ];
        let reaches = |words: &[u32; WORDS], byte| {
            fetch_overlaps(words, |address, bytes| {
                (address..address + bytes).contains(&byte)
            })
        };
        assert!(reaches(&words, MIPS + CHAIN_BYTES - 1));
        assert!(!reaches(&words, MIPS + CHAIN_BYTES));

        // A minimum LOD or stacked view may use another base. Keep the old bound too.
        words[4] |= 1 << 2;
        assert!(reaches(&words, MIPS + CHAIN_BYTES));
        words[4] = 10 << 6;
        words[1] |= STACKED;
        assert!(reaches(&words, MIPS + CHAIN_BYTES));
    }

    #[test]
    fn unpacked_bc_levels_each_occupy_a_tile_even_at_one_texel() {
        let mut words = [
            2,
            0x100000 | crate::compressed::FORMAT_DXT1,
            63 | (31 << 13),
            0,
            15 << 6,
            0xE000_1000 | (DIMENSION_2D << 9),
        ];
        // The 4K window adds one page. Even a requested 15 levels stop at 1x1.
        let mips = |address, bytes| address == 0x2000 && bytes == 6 * 32 * 32 * 8;
        assert!(fetch_overlaps(&words, mips));
        words[5] &= 0xFFF;
        assert!(!fetch_overlaps(&words, mips));
    }

    #[test]
    fn a_non_square_bc_cube_can_read_the_seventh_tile_as_a_2d_chain() {
        const MIPS: u32 = 0x200000;
        let words = [
            2 | (4 << 22) | (1 << 31),
            0x100000 | crate::compressed::FORMAT_DXT1,
            127 | (63 << 13),
            0,
            7 << 6,
            MIPS | (DIMENSION_CUBE << 9),
        ];
        // The 128x64 base takes one tile per face. The 2D fallback
        // reads seven one-tile mips from 64x32 down to 1x1.
        assert!(fetch_overlaps(&words, |address, bytes| {
            address == MIPS && bytes == 7 * 32 * 32 * 8
        }));
    }

    #[test]
    fn cube_faces_count_pitched_rows_and_start_on_page_boundaries() {
        let cube = |size: u32, pitch: u32, format| {
            [
                2 | ((pitch / 32) << 22),
                format,
                (size - 1) | ((size - 1) << 13),
                0,
                0,
                3 << 9,
            ]
        };
        assert_eq!(fetch_bytes(&cube(32, 32, FORMAT_8)), 6 * 4096);
        assert_eq!(fetch_bytes(&cube(16, 64, FORMAT_8_8_8_8)), 6 * 8192);
        assert_eq!(fetch_bytes(&cube(8192, 0, 35)), u32::MAX);
    }

    #[test]
    fn volume_fetches_cover_padded_slices_and_whole_tiled_blocks() {
        let mut words = [
            2 | (2 << 22),
            FORMAT_8_8_8_8,
            15 | (7 << 11) | (4 << 22),
            0,
            0,
            2 << 9,
        ];
        assert_eq!(fetch_bytes(&words), 64 * 32 * 5 * 4);
        words[0] = 2 | (1 << 31);
        assert_eq!(fetch_bytes(&words), 32 * 32 * 8 * 4);
    }

    #[test]
    fn a_short_tiled_r8_plane_can_extend_past_its_nominal_size() {
        let words = [2 | (1 << 31), FORMAT_8, 31 | (31 << 13), 0, 0, 1 << 9];
        assert_eq!(fetch_bytes(&words), 2560);
    }
}
