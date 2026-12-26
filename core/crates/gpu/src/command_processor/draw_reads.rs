// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The memory a draw may fetch: its index buffer and everything the fetch constants name.
//! Which constants the shaders use is not looked at, so the answer can only be too large.

use crate::bus::physical_address;
use crate::pm4::opcodes::{DRAW_INDX, DRAW_INDX_BIN};
use crate::registers::{Registers, VERTEX_FETCH_CONSTANTS};
use crate::texture::{memory_bytes, FetchConstant};

/// 32 groups of 6 words: a texture constant or three vertex constants
const GROUPS: u32 = 32;
const GROUP_WORDS: usize = 6;
/// Kind of a fetch constant, in the low two bits of its first word
const KIND_MASK: u32 = 0x3;
const KIND_TEXTURE: u32 = 2;
const KIND_VERTEX: u32 = 3;
/// Vertex constant, second word: the size in words
const VERTEX_WORDS_SHIFT: u32 = 2;
const VERTEX_WORDS_MASK: u32 = 0xFF_FFFF;
/// Texture constant, word 5: dimension and the address of the smaller levels
const DIMENSION_SHIFT: u32 = 9;
const DIMENSION_MASK: u32 = 0x3;
const DIMENSION_3D: u32 = 2;
const DIMENSION_CUBE: u32 = 3;
const CUBE_FACES: u32 = 6;
const LEVELS_ADDRESS_MASK: u32 = !0xFFF;
/// Size word of a 3D texture: width and height 11 bits each, depth 10 bits, less one
const SIZE_3D_MASK: u32 = 0x7FF;
const HEIGHT_3D_SHIFT: u32 = 11;
const DEPTH_3D_SHIFT: u32 = 22;
/// Draw initiator: the index source (0: a buffer in memory) and the index count
const SOURCE_SHIFT: u32 = 6;
const SOURCE_MASK: u32 = 0x3;
const COUNT_SHIFT: u32 = 16;
const WIDEST_INDEX_BYTES: u32 = 4;

/// Whether `held` holds for any range (physical start, bytes) the draw may fetch
pub(super) fn any(
    registers: &Registers,
    opcode: u8,
    payload: &[u32],
    held: impl Fn(u32, u32) -> bool,
) -> bool {
    if let Some((address, bytes)) = indices(opcode, payload) {
        if held(address, bytes) {
            return true;
        }
    }
    (0..GROUPS).any(|group| {
        let base = VERTEX_FETCH_CONSTANTS + group * GROUP_WORDS as u32;
        let words: [u32; GROUP_WORDS] = std::array::from_fn(|i| registers.get(base + i as u32));
        if words[0] & KIND_MASK == KIND_TEXTURE {
            return texture(&words, &held);
        }
        words.chunks_exact(2).any(|constant| {
            let bytes = 4 * (constant[1] >> VERTEX_WORDS_SHIFT & VERTEX_WORDS_MASK);
            constant[0] & KIND_MASK == KIND_VERTEX
                && held(physical_address(constant[0] & !KIND_MASK), bytes)
        })
    })
}

fn indices(opcode: u8, payload: &[u32]) -> Option<(u32, u32)> {
    let &[_, initiator, address, ..] = payload else {
        return None;
    };
    let from_memory = initiator >> SOURCE_SHIFT & SOURCE_MASK == 0;
    (matches!(opcode, DRAW_INDX | DRAW_INDX_BIN) && from_memory).then(|| {
        let bytes = (initiator >> COUNT_SHIFT) * WIDEST_INDEX_BYTES;
        (physical_address(address), bytes)
    })
}

fn texture(words: &[u32; GROUP_WORDS], held: &impl Fn(u32, u32) -> bool) -> bool {
    let fetch = FetchConstant::decode(words);
    let bytes = match words[5] >> DIMENSION_SHIFT & DIMENSION_MASK {
        DIMENSION_3D => {
            let width = (words[2] & SIZE_3D_MASK) + 1;
            let height = (words[2] >> HEIGHT_3D_SHIFT & SIZE_3D_MASK) + 1;
            let depth = (words[2] >> DEPTH_3D_SHIFT) + 1;
            memory_bytes(fetch.format, width, height).saturating_mul(depth)
        }
        DIMENSION_CUBE => memory_bytes(fetch.format, fetch.width, fetch.height) * CUBE_FACES,
        _ => memory_bytes(fetch.format, fetch.width, fetch.height),
    };
    let levels = words[5] & LEVELS_ADDRESS_MASK;
    held(physical_address(fetch.base), bytes)
        || (levels != 0 && held(physical_address(levels), bytes))
}
