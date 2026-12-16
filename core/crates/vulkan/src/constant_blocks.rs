// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The constant block a draw takes from the draw before it.
//!
//! Each stage's float constants go to the GPU as a block in the upload buffer, holding the
//! vectors and texture gains the draw's shader reads. Most draws change few constants or
//! none, and a title switches between shaders that read the same vectors: a draw takes the
//! previous block of its stage when that block holds everything its shader reads with the
//! values the registers have now, whichever shader the block was written for.
//!
//! `StageBlock` keeps what the block holds: the vectors (`held`) with their values (`data`),
//! the texture gains, the submission whose upload buffer it lies in. A vector written with
//! another value since leaves `held`, alone; a new submission empties it (its upload buffer
//! is another one). The comparison takes the stage's whole register range, so a vector the
//! current shader does not read is still checked when it is written.

use crate::shader;

const VECTOR_WORDS: usize = 4;
const STAGE_WORDS: usize = shader::STAGE_CONSTANTS as usize * VECTOR_WORDS;
const TEXTURES: usize = shader::TEXTURE_CONSTANTS as usize;
/// Words of a mask of a stage's constant vectors (`Translated::constants_used`)
const MASK_WORDS: usize = 4;

/// What a draw asks of its stage's block
pub(crate) struct Asked<'a> {
    pub submission: u64,
    /// Vectors written since the previous draw (`Registers::take_constant_dirty`).
    pub written: &'a [u64],
    /// The stage's constants as the registers hold them, from vector 0: all of the stage's
    /// (`STAGE_CONSTANTS` vectors), not only those the shader reads, so that a held vector
    /// another shader reads is compared when written (`drop_changed`)
    pub constants: &'a [u32],
    /// The vectors and the texture gains the draw's shader reads
    pub vectors: &'a [u64; MASK_WORDS],
    pub textures: u32,
}

/// Whether the previous block serves a draw (`StageBlock::serves`)
pub(crate) struct Answer {
    pub serves: bool,
    /// Vectors were written since the draw before, all with the values the block holds
    pub by_equal_values: bool,
}

/// One stage's latest constant block
pub(crate) struct StageBlock {
    submission: u64,
    /// Byte offset of the block in the submission's upload buffer
    pub offset: u64,
    /// The vectors the block holds with the registers' current values
    held: [u64; MASK_WORDS],
    /// Their values as written into the block
    pub data: [u32; STAGE_WORDS],
    /// The texture gains the block holds, and their values (the current ones of the
    /// textures the last asking draw reads)
    textures_held: u32,
    pub texture_gains: [[u32; VECTOR_WORDS]; TEXTURES],
}

impl StageBlock {
    pub(crate) fn new() -> Self {
        Self {
            submission: u64::MAX,
            offset: 0,
            held: [0; MASK_WORDS],
            data: [0; STAGE_WORDS],
            textures_held: 0,
            texture_gains: [[0; VECTOR_WORDS]; TEXTURES],
        }
    }

    /// Whether the block holds all the draw reads; `gain` is the current gain of a texture.
    /// `texture_gains` has the draw's gains afterwards, for the block written when it does
    /// not serve (`wrote`)
    pub(crate) fn serves(
        &mut self,
        asked: &Asked,
        gain: impl Fn(usize) -> [u32; VECTOR_WORDS],
    ) -> Answer {
        let mut by_equal_values = false;
        if self.submission != asked.submission {
            self.held = [0; MASK_WORDS];
            self.textures_held = 0;
        } else if asked.written.iter().any(|&bits| bits != 0) {
            by_equal_values = !drop_changed(
                &mut self.held,
                &self.data[..],
                asked.written,
                asked.constants,
            );
        }
        let mut serves = self.submission == asked.submission && contains(&self.held, asked.vectors);
        let mut textures = asked.textures;
        while textures != 0 {
            let texture = textures.trailing_zeros() as usize;
            textures &= textures - 1;
            let current = gain(texture);
            if (self.textures_held >> texture) & 1 == 0 || self.texture_gains[texture] != current {
                self.texture_gains[texture] = current;
                serves = false;
            }
        }
        Answer {
            serves,
            by_equal_values,
        }
    }

    /// A new block was written for the draw at `offset`: its vectors (mirrored into `data`
    /// by the writer) and its textures' gains
    pub(crate) fn wrote(&mut self, asked: &Asked, offset: u64) {
        self.offset = offset;
        self.submission = asked.submission;
        self.held = *asked.vectors;
        self.textures_held = asked.textures;
    }

    /// Drops all held state in place without reallocating `data` when an out-of-band header
    /// field of the block (alpha test or colour bias) changes.
    pub(crate) fn invalidate(&mut self) {
        self.submission = u64::MAX;
        self.held = [0; MASK_WORDS];
        self.textures_held = 0;
    }
}

/// Whether `held` has every vector of `needed`
fn contains(held: &[u64; MASK_WORDS], needed: &[u64; MASK_WORDS]) -> bool {
    (0..MASK_WORDS).all(|word| needed[word] & !held[word] == 0)
}

/// Takes out of `held` every vector of `written` whose value in `current` is no longer the
/// block's (`data`), or cannot be compared (outside `current`); whether any was taken out
fn drop_changed(
    held: &mut [u64; MASK_WORDS],
    data: &[u32],
    written: &[u64],
    current: &[u32],
) -> bool {
    let mut changed = false;
    for word in 0..MASK_WORDS {
        let mut bits = written[word] & held[word];
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let at = (word * 64 + bit) * VECTOR_WORDS;
            let end = at + VECTOR_WORDS;
            let comparable = end <= current.len() && end <= data.len();
            if !comparable || data[at..end] != current[at..end] {
                held[word] &= !(1u64 << bit);
                changed = true;
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asked<'a>(
        submission: u64,
        written: &'a [u64],
        constants: &'a [u32],
        vectors: &'a [u64; MASK_WORDS],
    ) -> Asked<'a> {
        Asked {
            submission,
            written,
            constants,
            vectors,
            textures: 0,
        }
    }

    #[test]
    fn a_changed_vector_alone_leaves_the_block() {
        let mut held = [0xFu64, 0, 0, 0];
        let data = vec![0u32; 16];
        let mut current = vec![0u32; 16];
        let written = [1u64 << 2, 0, 0, 0];
        assert!(!drop_changed(&mut held, &data, &written, &current));
        assert!(contains(&held, &[0xF, 0, 0, 0]));
        current[8] = 42;
        assert!(drop_changed(&mut held, &data, &written, &current));
        assert!(contains(&held, &[0x3, 0, 0, 0]));
        assert!(!contains(&held, &[0xF, 0, 0, 0]));
    }

    #[test]
    fn a_written_vector_that_cannot_be_compared_leaves_the_block() {
        let mut held = [0b11u64, 0, 0, 0];
        let data = vec![0u32; 8];
        let current = vec![0u32; 4];
        let written = [0b10u64, 0, 0, 0];
        assert!(drop_changed(&mut held, &data, &written, &current));
        assert_eq!(held, [0b01, 0, 0, 0]);
    }

    #[test]
    fn a_block_serves_another_shader_reading_fewer_vectors_until_one_changes() {
        let mut block = StageBlock::new();
        let mut constants = vec![0u32; STAGE_WORDS];
        let none = [0u64; MASK_WORDS];
        let (wide, narrow) = ([0b111u64, 0, 0, 0], [0b011u64, 0, 0, 0]);
        let no_gain = |_: usize| [0u32; VECTOR_WORDS];
        let first = asked(1, &none, &constants, &wide);
        assert!(!block.serves(&first, no_gain).serves);
        block.wrote(&first, 256);
        assert!(
            block
                .serves(&asked(1, &none, &constants, &narrow), no_gain)
                .serves
        );
        constants[8] = 7;
        let written = [0b100u64, 0, 0, 0];
        let answer = block.serves(&asked(1, &written, &constants, &narrow), no_gain);
        assert!(answer.serves && !answer.by_equal_values);
        assert!(
            !block
                .serves(&asked(1, &none, &constants, &wide), no_gain)
                .serves
        );
        assert!(
            !block
                .serves(&asked(2, &none, &constants, &narrow), no_gain)
                .serves
        );
    }

    #[test]
    fn repeated_writes_recheck_the_same_vector_on_each_draw() {
        let mut block = StageBlock::new();
        let mut constants = [0; STAGE_WORDS];
        let vector = [1, 0, 0, 0];
        let no_gain = |_: usize| [0; VECTOR_WORDS];
        let draw = asked(1, &vector, &constants, &vector);
        block.wrote(&draw, 128);
        let same = block.serves(&draw, no_gain);
        assert!(same.serves && same.by_equal_values);

        constants[0] = 42;
        let next = asked(1, &vector, &constants, &vector);
        assert!(!block.serves(&next, no_gain).serves);
    }

    #[test]
    fn a_texture_gain_the_block_lacks_or_holds_with_another_value_asks_for_a_new_block() {
        let mut block = StageBlock::new();
        let constants = vec![0u32; STAGE_WORDS];
        let none = [0u64; MASK_WORDS];
        let with_texture = |textures| Asked {
            textures,
            ..asked(1, &none, &constants, &none)
        };
        let gain = |texture: usize| [texture as u32 + 1; VECTOR_WORDS];
        assert!(!block.serves(&with_texture(0b01), gain).serves);
        block.wrote(&with_texture(0b01), 0);
        assert!(block.serves(&with_texture(0b01), gain).serves);
        assert!(!block.serves(&with_texture(0b11), gain).serves);
        assert!(
            !block
                .serves(&with_texture(0b01), |_| [9; VECTOR_WORDS])
                .serves
        );
    }

    #[test]
    fn invalidate_forces_a_new_block_even_for_a_shader_reading_no_float_vectors() {
        let mut block = StageBlock::new();
        let data_ptr = block.data.as_ptr();
        let constants = vec![0u32; STAGE_WORDS];
        let none = [0u64; MASK_WORDS];
        let no_gain = |_: usize| [0u32; VECTOR_WORDS];
        let empty = asked(1, &none, &constants, &none);

        assert!(!block.serves(&empty, no_gain).serves);
        block.wrote(&empty, 128);
        assert!(block.serves(&empty, no_gain).serves);

        block.invalidate();
        assert_eq!(
            block.data.as_ptr(),
            data_ptr,
            "invalidate must keep the existing mirror"
        );
        assert!(
            !block.serves(&empty, no_gain).serves,
            "header invalidation must force a new block even when no float vectors are read"
        );
    }
}
