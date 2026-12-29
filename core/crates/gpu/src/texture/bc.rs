// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Block-compressed levels in guest memory (a2xx layout and Frey's mip checks).
//! SQ_TEX_5 MIP_ADDRESS starts at level 1. Each subsequent level follows
//! the previous level's entire aligned allocation, including unused blocks.

use super::{
    stored_levels, FetchConstant, DIMENSION_2D, DIMENSION_3D, DIMENSION_CUBE, PACKED_MIPS, STACKED,
    WORDS,
};

/// Whole allocations bound every byte the sparse upload can read. Preserve
/// the existing base-size estimate for layouts other than ordinary 2D BC.
pub(super) fn mip_bytes(words: &[u32; WORDS], fetch: FetchConstant, base: u32) -> u32 {
    let dimension = (words[5] >> 9) & 3;
    // Non-square cube descriptors are uploaded as ordinary 2D textures.
    if dimension == DIMENSION_3D || (dimension == DIMENSION_CUBE && fetch.width == fetch.height) {
        return base;
    }
    let Some(element) = crate::compressed::block_bytes(fetch.format) else {
        return base;
    };
    let levels = stored_levels(words, fetch.width, fetch.height);
    let count = level_count(words, fetch.width, fetch.height, levels);
    let chain = sizes(fetch.width, fetch.height, count)
        .map(|(w, h)| level_bytes(w, h, element))
        .sum();
    // A positive minimum LOD can move the base into the mip allocation.
    // Keep at least the existing bound when the view is ambiguous.
    let first = (words[4] >> 2) & 0xF;
    if dimension == DIMENSION_2D && words[1] & STACKED == 0 && first == 0 && count > 1 {
        chain
    } else {
        base.max(chain)
    }
}

/// Levels read by native BC uploads, including the base and excluding the packed tail.
pub fn level_count(words: &[u32; WORDS], width: u32, height: u32, levels: u32) -> u32 {
    if words[5] & PACKED_MIPS != 0 {
        for level in 1..levels {
            if width.min(height) >> level <= 16 {
                return level;
            }
        }
    }
    levels
}

/// Logical sizes after the base, in storage order.
pub fn sizes(width: u32, height: u32, levels: u32) -> impl Iterator<Item = (u32, u32)> {
    (1..levels).map(move |level| ((width >> level).max(1), (height >> level).max(1)))
}

/// Width or height of a mip allocation, in blocks.
pub fn place_blocks(texels: u32) -> u32 {
    texels
        .div_ceil(4)
        .max(crate::tiling::TILE)
        .next_power_of_two()
}

/// Bytes occupied by the level, rounded up to a page.
pub fn level_bytes(width: u32, height: u32, element: u32) -> u32 {
    (place_blocks(width) * place_blocks(height) * element).next_multiple_of(4096)
}
