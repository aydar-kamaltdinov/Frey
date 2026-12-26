// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Block-compressed textures (DXT1 / DXT2-3 / DXT4-5, S3TC as specified by Direct3D and the
//! OpenGL EXT_texture_compression_s3tc extension) decoded to RGBA8 on the host: Adreno GPUs
//! of Android phones generally lack BC sampling, and the decoded texture is cached.
//!
//! Blocks are 4×4 texels: DXT1 8 bytes (two RGB565 colors, 2-bit indices), DXT3 16 bytes
//! (explicit 4-bit alpha then a DXT1 color block), DXT5 16 bytes (two alpha endpoints, 3-bit
//! alpha indices, then a color block). Little-endian fields; callers apply the texture's
//! endian swap first.

fn rgb565(value: u16) -> [u32; 3] {
    let r = (value >> 11) as u32 & 31;
    let g = (value >> 5) as u32 & 63;
    let b = value as u32 & 31;
    [
        (r << 3) | (r >> 2),
        (g << 2) | (g >> 4),
        (b << 3) | (b >> 2),
    ]
}

/// The 16 RGBA texels of a color block (8 bytes); `four_colors` forces the 4-color mode
/// (DXT3/5 color blocks always use it).
fn color_block(block: &[u8], four_colors: bool, out: &mut [[u8; 4]; 16]) {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let (a, b) = (rgb565(c0), rgb565(c1));
    let mix = |wa: u32, wb: u32, d: u32| -> [u8; 4] {
        let channel = |i: usize| ((a[i] * wa + b[i] * wb) / d) as u8;
        [channel(0), channel(1), channel(2), 255]
    };
    let palette: [[u8; 4]; 4] = if four_colors || c0 > c1 {
        [mix(1, 0, 1), mix(0, 1, 1), mix(2, 1, 3), mix(1, 2, 3)]
    } else {
        [mix(1, 0, 1), mix(0, 1, 1), mix(1, 1, 2), [0, 0, 0, 0]]
    };
    let indices = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    for (i, texel) in out.iter_mut().enumerate() {
        *texel = palette[((indices >> (2 * i)) & 3) as usize];
    }
}

/// Bytes per block of a compressed format, or None.
pub fn block_bytes(format: u32) -> Option<u32> {
    match format {
        FORMAT_DXT1 => Some(8),
        FORMAT_DXT2_3 | FORMAT_DXT4_5 => Some(16),
        FORMAT_DXT5A => Some(8),
        FORMAT_DXN => Some(16),
        FORMAT_DXT3A => Some(8),
        FORMAT_CTX1 => Some(8),
        _ => None,
    }
}

pub const FORMAT_DXT1: u32 = 18;
pub const FORMAT_DXT2_3: u32 = 19;
pub const FORMAT_DXT4_5: u32 = 20;
/// One channel: a DXT5 alpha block alone (8 bytes), its value in every component like the
/// 8-bit format. Fable II's title logo and particles.
pub const FORMAT_DXT5A: u32 = 59;

/// One channel: a DXT3 alpha block alone (8 bytes of 4-bit values), in every component as the
/// 8-bit format (Fable II's level textures)
pub const FORMAT_DXT3A: u32 = 58;

/// Two channels: two DXT5 alpha blocks, X then Y (16 bytes; Fable II's normal maps)
pub const FORMAT_DXN: u32 = 49;

/// Two channels in 8 bytes: a DXT1 block whose endpoints are 8:8 pairs instead of 5:6:5
/// colours, always with four levels (Halo: Reach's normal maps). X is the high byte: a normal
/// map's slopes come from one height field, so dX/dv = dY/du, and of 17 maps where that tells
/// the channels apart 16 have it so
pub const FORMAT_CTX1: u32 = 60;

/// The 16 (X, Y) pairs of a CTX1 block
fn pair_block(block: &[u8]) -> [[u8; 2]; 16] {
    let level = |channel: usize, weight: u32| {
        let (first, second) = (block[channel] as u32, block[channel + 2] as u32);
        (((3 - weight) * first + weight * second) / 3) as u8
    };
    // Index 0 and 1 are the endpoints, 2 and 3 a third and two thirds of the way
    let palette = [0, 3, 1, 2].map(|weight| [level(1, weight), level(0, weight)]);
    let indices = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    std::array::from_fn(|i| palette[((indices >> (2 * i)) & 3) as usize])
}

/// The 16 values of a DXT5 alpha block (8 bytes: two endpoints, 3-bit indices).
fn alpha_block(block: &[u8]) -> [u8; 16] {
    let (a0, a1) = (block[0] as u32, block[1] as u32);
    let palette: [u8; 8] = if a0 > a1 {
        std::array::from_fn(|i| match i {
            0 => a0 as u8,
            1 => a1 as u8,
            _ => (((8 - i as u32) * a0 + (i as u32 - 1) * a1) / 7) as u8,
        })
    } else {
        std::array::from_fn(|i| match i {
            0 => a0 as u8,
            1 => a1 as u8,
            6 => 0,
            7 => 255,
            _ => (((6 - i as u32) * a0 + (i as u32 - 1) * a1) / 5) as u8,
        })
    };
    let mut bits = [0u8; 8];
    bits[..6].copy_from_slice(&block[2..8]);
    let indices = u64::from_le_bytes(bits);
    std::array::from_fn(|i| palette[((indices >> (3 * i)) & 7) as usize])
}

/// The 16 RGBA texels (row-major in the block) of one block of `format`.
pub fn decode_block(format: u32, block: &[u8]) -> [[u8; 4]; 16] {
    let mut texels = [[0u8; 4]; 16];
    match format {
        FORMAT_DXT1 => color_block(block, false, &mut texels),
        FORMAT_DXT2_3 => {
            color_block(&block[8..16], true, &mut texels);
            let alpha = u64::from_le_bytes(block[0..8].try_into().unwrap());
            for (i, texel) in texels.iter_mut().enumerate() {
                let value = ((alpha >> (4 * i)) & 15) as u8;
                texel[3] = value * 17;
            }
        }
        FORMAT_DXT3A => {
            let alpha = u64::from_le_bytes(block[0..8].try_into().unwrap());
            for (i, texel) in texels.iter_mut().enumerate() {
                *texel = [((alpha >> (4 * i)) & 15) as u8 * 17; 4];
            }
        }
        FORMAT_DXN => {
            let (x, y) = (alpha_block(&block[..8]), alpha_block(&block[8..16]));
            for (i, texel) in texels.iter_mut().enumerate() {
                *texel = [x[i], y[i], 0, 255];
            }
        }
        FORMAT_CTX1 => {
            for (texel, [x, y]) in texels.iter_mut().zip(pair_block(block)) {
                *texel = [x, y, 0, 255];
            }
        }
        FORMAT_DXT5A => {
            for (texel, value) in texels.iter_mut().zip(alpha_block(&block[..8])) {
                *texel = [value; 4];
            }
        }
        _ => {
            color_block(&block[8..16], true, &mut texels);
            for (texel, value) in texels.iter_mut().zip(alpha_block(&block[..8])) {
                texel[3] = value;
            }
        }
    }
    texels
}

/// Applies an endian swap mode (0 none, 1 8-in-16, 2 8-in-32, 3 16-in-32) to `bytes` in place.
pub fn swap_endian(bytes: &mut [u8], mode: u32) {
    match mode {
        1 => bytes.chunks_exact_mut(2).for_each(|pair| pair.swap(0, 1)),
        2 => bytes.chunks_exact_mut(4).for_each(|word| word.reverse()),
        3 => bytes.chunks_exact_mut(4).for_each(|word| {
            word.swap(0, 2);
            word.swap(1, 3);
        }),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dxt1_decodes_endpoints_and_the_transparent_index() {
        // c0 = white (0xFFFF) > c1 = black: 4 colors; indices 0,1,2,3 in the first row
        let block = [0xFF, 0xFF, 0x00, 0x00, 0b11_10_01_00, 0, 0, 0];
        let texels = decode_block(FORMAT_DXT1, &block);
        assert_eq!(texels[0], [255, 255, 255, 255]);
        assert_eq!(texels[1], [0, 0, 0, 255]);
        assert_eq!(texels[2], [170, 170, 170, 255]);
        // c0 < c1: index 3 is transparent black
        let block = [0x00, 0x00, 0xFF, 0xFF, 0b11_00_00_00, 0, 0, 0];
        assert_eq!(decode_block(FORMAT_DXT1, &block)[3], [0, 0, 0, 0]);
    }

    #[test]
    fn ctx1_interpolates_pairs_in_four_levels_whatever_the_endpoints_order() {
        // (X, Y): (0, 240) to (90, 30); indices 0,1,2,3 in the first row
        let block = [240, 0, 30, 90, 0b11_10_01_00, 0, 0, 0];
        let texels = decode_block(FORMAT_CTX1, &block);
        assert_eq!(texels[0], [0, 240, 0, 255]);
        assert_eq!(texels[1], [90, 30, 0, 255]);
        assert_eq!(texels[2], [30, 170, 0, 255]);
        assert_eq!(texels[3], [60, 100, 0, 255]);
        assert_eq!(block_bytes(FORMAT_CTX1), Some(8));
    }

    #[test]
    fn dxt5_alpha_interpolates() {
        let mut block = [0u8; 16];
        block[0] = 255;
        block[1] = 0;
        // texel 0 index 0 (255), texel 1 index 1 (0), texel 2 index 2
        block[2] = 0b10_001_000;
        let texels = decode_block(FORMAT_DXT4_5, &block);
        assert_eq!(texels[0][3], 255);
        assert_eq!(texels[1][3], 0);
        assert_eq!(texels[2][3], 218);
    }
}
