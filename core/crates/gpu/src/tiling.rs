// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Xenos tiled memory layout (textures, resolve destinations, the front buffer).
//!
//! - 32-bit texels: gpu-005 `screenshot.c` (Free60 homebrew) reads the console's tiled front
//!   buffer this way — the reference.
//! - Any element size (1, 2, 4, 8, 16 bytes; compressed formats tile their 4×4 blocks as
//!   elements): [`tiled_offset`], the general form of the same layout (tiles of 32×32
//!   elements, macro tiles of 2 KiB interleaved across rows). A test requires it to equal the
//!   reference for 4-byte elements; other sizes are checked on real textures.

/// Rows and columns are padded to whole 32×32 tiles.
pub const TILE: u32 = 32;

/// Texel index (in 32-bit words from the base) of texel (`x`, `y`) in a tiled surface `width`
/// texels wide (padded to a multiple of 32).
pub const fn tiled_offset_32(x: u32, y: u32, width: u32) -> u32 {
    TiledRow32::new(y, width).offset(x)
}

/// Row-invariant terms of [`tiled_offset_32`], for scanning one row of 32-bit texels.
/// Within any 4-texel aligned run (`x & 3 == 0`), texels `x..x + 4` are contiguous in memory.
#[derive(Clone, Copy, Debug)]
pub struct TiledRow32 {
    base: u32,
    xor: u32,
}

impl TiledRow32 {
    #[inline(always)]
    pub const fn new(y: u32, width: u32) -> Self {
        let aligned = width.next_multiple_of(TILE);
        Self {
            base: (y & !31) * aligned + ((y & 1) << 2) + ((y & 30) << 5),
            xor: (y & 8) << 2,
        }
    }

    /// Texel index (in 32-bit words) of column `x` in this row.
    #[inline(always)]
    pub const fn offset(self, x: u32) -> u32 {
        self.base + (x & !31) * 32 + (((x & 28) << 1) ^ self.xor) + (x & 3)
    }

    /// Byte offset of column `x` in this row.
    #[inline(always)]
    pub const fn byte_offset(self, x: u32) -> usize {
        self.offset(x) as usize * 4
    }
}

/// Visit the unaligned ends one texel at a time. The aligned loop always copies
/// exactly 16 bytes, even on a row that starts inside a packed mip.
#[inline]
fn tiled_runs(start: u32, width: u32, mut copy: impl FnMut(u32, usize)) {
    let first = (start.wrapping_neg() & 3).min(width);
    let end = first + ((width - first) & !3);
    for x in 0..first {
        copy(x, 4);
    }
    for x in (first..end).step_by(4) {
        copy(x, 16);
    }
    for x in end..width {
        copy(x, 4);
    }
}

/// Unpacks 32-bit texels for `rows` from a tiled surface (`pitch` texels wide, optional
/// packed-mip offset `tail`) into linear `dst` (`dst_width` texels per row, starting at row
/// `rows.start`). Copies contiguous 4-texel runs (`x & 3 == 0`).
pub fn unpack_tiled_32_rows(
    src: &[u8],
    dst: &mut [u8],
    count_x: u32,
    dst_width: u32,
    pitch: u32,
    tail: (u32, u32),
    rows: std::ops::Range<u32>,
) {
    let (tail_x, tail_y) = tail;
    let dst_stride = dst_width as usize * 4;
    for y in rows.clone() {
        let row = TiledRow32::new(y + tail_y, pitch);
        let dst_row = &mut dst[(y - rows.start) as usize * dst_stride..];
        tiled_runs(tail_x, count_x, |x, bytes| {
            let from = row.byte_offset(x + tail_x);
            let to = x as usize * 4;
            dst_row[to..to + bytes].copy_from_slice(&src[from..from + bytes]);
        });
    }
}

/// Packs a linear `width × height` surface of 32-bit texels into tiled `dst`, returning the
/// exclusive byte end written. Copies contiguous 4-texel runs (`x & 3 == 0`).
pub fn pack_tiled_32(src: &[u8], dst: &mut [u8], width: u32, height: u32) -> usize {
    let mut end = 0usize;
    for y in 0..height {
        let row = TiledRow32::new(y, width);
        let src_row = &src[(y * width) as usize * 4..];
        tiled_runs(0, width, |x, bytes| {
            let from = x as usize * 4;
            let to = row.byte_offset(x);
            dst[to..to + bytes].copy_from_slice(&src_row[from..from + bytes]);
            end = end.max(to + bytes);
        });
    }
    end
}

/// Element index of element (`x`, `y`) in a tiled surface `width` elements wide whose elements
/// are `bytes` long (1, 2, 4, 8, 16).
pub const fn tiled_offset(x: u32, y: u32, width: u32, bytes: u32) -> u32 {
    let log_bytes = bytes.trailing_zeros();
    let aligned_width = width.next_multiple_of(TILE);
    let macro_tile = ((x >> 5) + (y >> 5) * (aligned_width >> 5)) << (log_bytes + 7);
    let micro = ((x & 7) + ((y & 6) << 2)) << log_bytes;
    let offset = macro_tile
        + ((micro & !15) << 1)
        + (micro & 15)
        + ((y & 8) << (3 + log_bytes))
        + ((y & 1) << 4);
    (((offset & !511) << 3)
        + ((offset & 448) << 2)
        + (offset & 63)
        + ((y & 16) << 7)
        + (((((y & 8) >> 2) + (x >> 3)) & 3) << 6))
        >> log_bytes
}

/// Bytes a tiled surface of `width × height` elements of `bytes` bytes occupies.
pub fn tiled_size(width: u32, height: u32, bytes: u32) -> u32 {
    width.next_multiple_of(TILE) * height.next_multiple_of(TILE) * bytes
}

/// Bytes from the base through the last element [`tiled_offset`] places for a tiled surface of
/// `width × height` elements of `bytes` bytes: at least [`tiled_size`], more for 1- and 2-byte
/// elements, whose 32-row bands reach past 32 padded rows (an 8-bit 32×32 surface ends at
/// element 2559). The last tile's swizzle phase determines the extra bytes.
pub fn tiled_extent(width: u32, height: u32, bytes: u32) -> u32 {
    if width == 0 || height == 0 {
        return bytes;
    }
    let size = tiled_size(width, height, bytes);
    let log_bytes = bytes.trailing_zeros();
    if !bytes.is_power_of_two() || log_bytes >= TILE_TAILS.len() as u32 {
        return size.max(last_tile_end(width, height, bytes));
    }

    // In tiled_offset, one macro tile advances the intermediate byte offset by
    // 128 * bytes. Bits below 512 can interact with the local swizzle. Every full
    // 512-byte group adds 4096 to the final address without changing local offsets.
    let columns = width.div_ceil(TILE);
    let rows = height.div_ceil(TILE);
    let last_tile = columns * rows - 1;
    let tiles_per_group = 1 << 2u32.saturating_sub(log_bytes);
    let tile_phase = last_tile % tiles_per_group;
    let group_base = ((last_tile - tile_phase) << (log_bytes + 7)) << 3;
    size.max(group_base + TILE_TAILS[log_bytes as usize][tile_phase as usize])
}

/// Exclusive ends of one tile in each of the first four phases, by element size.
/// Increasing x/y by a tile changes no swizzle selector other than the macro offset.
const TILE_TAILS: [[u32; 4]; 5] = {
    let mut tails = [[0; 4]; 5];
    let mut log_bytes = 0;
    while log_bytes < tails.len() {
        let bytes = 1 << log_bytes;
        let mut phase = 0;
        while phase < tails[log_bytes].len() {
            tails[log_bytes][phase] = last_tile_end((phase as u32 + 1) * TILE, TILE, bytes);
            phase += 1;
        }
        log_bytes += 1;
    }
    tails
};

const fn last_tile_end(width: u32, height: u32, bytes: u32) -> u32 {
    let padded_width = width.next_multiple_of(TILE);
    let padded_height = height.next_multiple_of(TILE);
    let mut last = 0;
    let mut y = padded_height.saturating_sub(TILE);
    while y < padded_height {
        let mut x = padded_width.saturating_sub(TILE);
        while x < padded_width {
            let index = tiled_offset(x, y, width, bytes);
            if index > last {
                last = index;
            }
            x += 1;
        }
        y += 1;
    }
    (last + 1) * bytes
}

/// Bit `index` of `value`
const fn bit(value: u32, index: u32) -> u32 {
    (value >> index) & 1
}

/// Bytes a tiled 32-bit surface occupies.
pub fn tiled_size_32(width: u32, height: u32) -> u32 {
    width.next_multiple_of(TILE) * height.next_multiple_of(TILE) * 4
}

/// A tiled volume of 32-bit texels is stored in blocks of 32×32×4 texels (16 KiB), one after
/// another along z. Measured in EA SPORTS Fight Night Round 3's tiled 32³ colour table (our
/// memory dump at its menu): with this layout every texel differs from its neighbours along
/// x, y and z by at most 13 of 255, where any other bit order breaks the table apart.
/// How blocks follow each other in a volume wider or taller than 32 is not measured.
pub const VOLUME_BLOCK: [u32; 3] = [32, 32, 4];

/// Texel index (in 32-bit words from the base) of texel (`x`, `y`, `z`) in a tiled volume at
/// most one block (`VOLUME_BLOCK`) wide and tall. Inside a block: x0 x1 y0 x2 x3, then x4
/// (mixed with y3 and z2), y1 y2 z0, y3 (mixed with z2), z1 y4; the block number (z / 4) above.
pub const fn tiled_volume_offset_32(x: u32, y: u32, z: u32) -> u32 {
    let z2 = bit(z, 2);
    bit(x, 0)
        | bit(x, 1) << 1
        | bit(y, 0) << 2
        | bit(x, 2) << 3
        | bit(x, 3) << 4
        | (bit(x, 4) ^ bit(y, 3) ^ z2) << 5
        | bit(y, 1) << 6
        | bit(y, 2) << 7
        | bit(z, 0) << 8
        | (bit(y, 3) ^ z2) << 9
        | bit(z, 1) << 10
        | bit(y, 4) << 11
        | (z / VOLUME_BLOCK[2]) << 12
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_texel_of_a_volume_block_has_its_own_slot() {
        let [width, height, depth] = VOLUME_BLOCK;
        let blocks = 8;
        let mut seen = vec![false; (width * height * depth * blocks) as usize];
        for z in 0..depth * blocks {
            for y in 0..height {
                for x in 0..width {
                    let index = tiled_volume_offset_32(x, y, z) as usize;
                    assert!(!seen[index], "({x}, {y}, {z}) shares slot {index}");
                    seen[index] = true;
                }
            }
        }
        assert!(seen.iter().all(|&taken| taken));
    }

    #[test]
    fn volume_blocks_follow_each_other_along_z() {
        let block = VOLUME_BLOCK.iter().product::<u32>();
        assert_eq!(tiled_volume_offset_32(0, 0, 3) / block, 0);
        assert_eq!(tiled_volume_offset_32(0, 0, 4) / block, 1);
        assert_eq!(tiled_volume_offset_32(5, 7, 13) / block, 3);
    }

    #[test]
    fn extent_covers_every_element() {
        for bytes in [1, 2, 4, 8, 16] {
            for (width, height) in [
                (32u32, 16u32),
                (32, 32),
                (64, 32),
                (96, 64),
                (256, 16),
                (40, 48),
            ] {
                let mut last = 0;
                for y in 0..height.next_multiple_of(TILE) {
                    for x in 0..width.next_multiple_of(TILE) {
                        last = last.max(tiled_offset(x, y, width, bytes));
                    }
                }
                let extent = tiled_extent(width, height, bytes);
                assert_eq!(
                    extent,
                    tiled_size(width, height, bytes).max((last + 1) * bytes)
                );
            }
        }
        // An 8-bit 64×32 surface reaches past its 64×32 bytes
        assert_eq!(tiled_extent(64, 32, 1), 3072);
        assert_eq!(tiled_extent(64, 32, 4), tiled_size(64, 32, 4));
    }

    #[test]
    fn macro_phases_match_a_full_scan_of_the_last_tile() {
        for bytes in [1, 2, 4, 8, 16] {
            for columns in 1..=13 {
                for rows in 1..=9 {
                    for (dx, dy) in [(0, 0), (1, 30), (31, 9)] {
                        let width = columns * TILE - dx;
                        let height = rows * TILE - dy;
                        assert_eq!(
                            tiled_extent(width, height, bytes),
                            tiled_size(width, height, bytes)
                                .max(last_tile_end(width, height, bytes)),
                            "{width}x{height}, {bytes} bytes",
                        );
                    }
                }
            }
            assert_eq!(tiled_extent(0, TILE, bytes), bytes);
            assert_eq!(tiled_extent(TILE, 0, bytes), bytes);
        }
    }

    #[test]
    fn every_texel_of_a_tile_has_its_own_slot() {
        let mut seen = vec![false; 1024];
        for y in 0..32 {
            for x in 0..32 {
                let index = tiled_offset_32(x, y, 32) as usize;
                assert!(!seen[index], "({x}, {y}) collides");
                seen[index] = true;
            }
        }
    }

    #[test]
    fn the_general_layout_equals_the_reference_for_32_bits() {
        for width in [32, 64, 320, 1280] {
            for y in 0..96 {
                for x in 0..width {
                    assert_eq!(
                        tiled_offset(x, y, width, 4),
                        tiled_offset_32(x, y, width),
                        "({x}, {y}) in {width}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_general_layout_is_a_permutation_for_every_size() {
        for bytes in [1, 2, 4, 8, 16] {
            let (width, height) = (64, 64);
            let mut seen = vec![false; (width * height) as usize];
            for y in 0..height {
                for x in 0..width {
                    let index = tiled_offset(x, y, width, bytes) as usize;
                    assert!(
                        index < seen.len() && !seen[index],
                        "{bytes} bytes: ({x}, {y})"
                    );
                    seen[index] = true;
                }
            }
        }
    }

    #[test]
    fn tiles_follow_each_other_along_a_row() {
        assert_eq!(tiled_offset_32(32, 0, 1280), 1024);
        assert_eq!(tiled_offset_32(0, 32, 1280), 1280 * 32);
    }

    #[test]
    fn pack_and_unpack_tiled_32_match_tiled_offset_32() {
        for (width, height) in [(37u32, 41u32), (64, 32), (128, 128)] {
            let linear: Vec<u8> = (0..(width * height * 4) as usize)
                .map(|i| (i.wrapping_mul(31) ^ (i >> 5)) as u8)
                .collect();
            let mut tiled = vec![0u8; tiled_extent(width, height, 4) as usize];
            let end = pack_tiled_32(&linear, &mut tiled, width, height);
            let mut expected = vec![0u8; tiled.len()];
            let mut expected_end = 0usize;
            for y in 0..height {
                for x in 0..width {
                    let dst = tiled_offset_32(x, y, width) as usize * 4;
                    let src = (y * width + x) as usize * 4;
                    expected[dst..dst + 4].copy_from_slice(&linear[src..src + 4]);
                    expected_end = expected_end.max(dst + 4);
                }
            }
            assert_eq!(end, expected_end);
            assert_eq!(tiled, expected);

            let mut unpacked = vec![0u8; linear.len()];
            unpack_tiled_32_rows(
                &tiled,
                &mut unpacked,
                width,
                width,
                width,
                (0, 0),
                0..height,
            );
            assert_eq!(unpacked, linear);
        }
    }
}
