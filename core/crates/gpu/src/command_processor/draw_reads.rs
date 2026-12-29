// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The memory a draw may fetch: its index buffer and everything the fetch constants name.
//! Which constants the shaders use is not looked at, so the answer can only be too large.

use crate::bus::physical_address;
use crate::pm4::opcodes::{DRAW_INDX, DRAW_INDX_BIN};
use crate::registers::{Registers, VERTEX_FETCH_CONSTANTS};
use crate::texture;

/// 32 groups of 6 words: a texture constant or three vertex constants
const GROUPS: u32 = 32;
/// Kind of a fetch constant, in the low two bits of its first word
const KIND_MASK: u32 = 0x3;
const KIND_TEXTURE: u32 = 2;
const KIND_VERTEX: u32 = 3;
/// Vertex constant, second word: the size in words
const VERTEX_WORDS_SHIFT: u32 = 2;
const VERTEX_WORDS_MASK: u32 = 0xFF_FFFF;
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
        let base = VERTEX_FETCH_CONSTANTS + group * texture::WORDS as u32;
        let words = registers.block(base);
        if words[0] & KIND_MASK == KIND_TEXTURE {
            return texture::fetch_overlaps(&words, &held);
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
