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
use frey_gpu::registers::RegisterRange;

pub(crate) const VECTOR_WORDS: usize = 4;
/// The bool constants' vector and the loop counts' one
const CONTROL_VECTORS: usize = 2;
const STAGE_WORDS: usize = shader::STAGE_CONSTANTS as usize * VECTOR_WORDS;
const TEXTURES: usize = shader::TEXTURE_CONSTANTS as usize;
/// Words of a mask of a stage's constant vectors (`Translated::constants_used`)
const MASK_WORDS: usize = 4;

/// A stage's bool constants, a bit each, then its loop counts, a byte each
pub(crate) type ControlWords = [[u32; VECTOR_WORDS]; CONTROL_VECTORS];

/// What a draw asks of its stage's block
pub(crate) struct Asked<'a> {
    pub submission: u64,
    /// Vectors written since the previous draw (`Registers::take_constant_dirty`).
    pub written: &'a [u64],
    /// The stage's constants as the registers hold them, from vector 0: all of the stage's
    /// (`STAGE_CONSTANTS` vectors), not only those the shader reads, so that a held vector
    /// another shader reads is compared when written (`check_vectors`)
    pub constants: RegisterRange<'a>,
    /// The vectors and the texture gains the draw's shader reads
    pub vectors: &'a [u64; MASK_WORDS],
    pub textures: u32,
    /// The stage's control constants, and the bits the draw's shader reads
    pub flags: ControlWords,
    pub flags_read: ControlWords,
}

impl Asked<'_> {
    pub(crate) fn reads_flags(&self) -> bool {
        self.flags_read != ControlWords::default()
    }

    /// Check and upload gains for exactly the same active texture constants.
    pub(crate) fn texture_slots(&self) -> impl Iterator<Item = usize> {
        let mut mask = self.textures;
        std::iter::from_fn(move || {
            if mask == 0 {
                return None;
            }
            let slot = mask.trailing_zeros();
            mask &= mask - 1;
            Some(slot as usize)
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum BlockUse {
    Upload,
    Reuse,
    /// All held vectors affected by register writes retained their values.
    EqualValues,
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
    /// The stage's control constants in the block, all of them or none
    flags_held: Option<ControlWords>,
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
            flags_held: None,
            texture_gains: [[0; VECTOR_WORDS]; TEXTURES],
        }
    }

    /// Check the requested vectors and prepare texture gains for a possible upload.
    pub(crate) fn check(
        &mut self,
        asked: &Asked,
        gain: impl Fn(usize) -> [u32; VECTOR_WORDS],
    ) -> BlockUse {
        let mut answer = self.check_vectors(asked);
        if !self.holds_flags(asked) {
            answer = BlockUse::Upload;
        }
        for texture in asked.texture_slots() {
            let current = gain(texture);
            if (self.textures_held >> texture) & 1 == 0 || self.texture_gains[texture] != current {
                self.texture_gains[texture] = current;
                answer = BlockUse::Upload;
            }
        }
        if answer == BlockUse::Upload {
            // A miss may leave unchecked writes or changed gains. Only wrote()
            // can make this block valid again, even if the upload is retried.
            self.invalidate();
        }
        answer
    }

    fn holds_flags(&self, asked: &Asked) -> bool {
        if !asked.reads_flags() {
            return true;
        }
        let read = asked.flags_read.as_flattened();
        self.flags_held.is_some_and(|held| {
            let pairs = held.as_flattened().iter().zip(asked.flags.as_flattened());
            pairs
                .zip(read)
                .all(|((held, now), read)| (held ^ now) & read == 0)
        })
    }

    /// Stop at the first required vector that forces an upload. Changes to
    /// unused vectors only evict those vectors for subsequent draws.
    fn check_vectors(&mut self, asked: &Asked) -> BlockUse {
        if self.submission != asked.submission || !contains(&self.held, asked.vectors) {
            return BlockUse::Upload;
        }
        if asked.written.iter().all(|&bits| bits == 0) {
            return BlockUse::Reuse;
        }
        let mut result = BlockUse::EqualValues;
        for (word, held) in self.held.iter_mut().enumerate() {
            let mut bits = asked.written[word] & *held;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let at = (word * 64 + bit) * VECTOR_WORDS;
                if asked
                    .constants
                    .read::<VECTOR_WORDS>(at)
                    .is_some_and(|words| words == self.data[at..at + VECTOR_WORDS])
                {
                    continue;
                }
                if asked.vectors[word] & (1 << bit) != 0 {
                    return BlockUse::Upload;
                }
                *held &= !(1 << bit);
                result = BlockUse::Reuse;
            }
        }
        result
    }

    /// A new block was written for the draw at `offset`: its vectors (mirrored into `data`
    /// by the writer) and its textures' gains
    pub(crate) fn wrote(&mut self, asked: &Asked, offset: u64) {
        self.offset = offset;
        self.submission = asked.submission;
        self.held = *asked.vectors;
        self.textures_held = asked.textures;
        self.flags_held = asked.reads_flags().then_some(asked.flags);
    }

    /// Drops all held state in place without reallocating `data` when an out-of-band header
    /// field of the block (alpha test or colour bias) changes.
    pub(crate) fn invalidate(&mut self) {
        self.submission = u64::MAX;
        self.held = [0; MASK_WORDS];
        self.textures_held = 0;
        self.flags_held = None;
    }
}

/// Whether `held` has every vector of `needed`
fn contains(held: &[u64; MASK_WORDS], needed: &[u64; MASK_WORDS]) -> bool {
    (0..MASK_WORDS).all(|word| needed[word] & !held[word] == 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_gpu::registers::Registers;

    fn asked<'a>(
        submission: u64,
        written: &'a [u64],
        constants: &'a Registers,
        vectors: &'a [u64; MASK_WORDS],
    ) -> Asked<'a> {
        Asked {
            submission,
            written,
            constants: constants.range(0, STAGE_WORDS as u32),
            vectors,
            textures: 0,
            flags: ControlWords::default(),
            flags_read: ControlWords::default(),
        }
    }

    #[test]
    fn a_missed_upload_cannot_leave_unchecked_vectors_available() {
        let mut block = StageBlock::new();
        let mut data = Registers::default();
        let both = [3, 0, 0, 0];
        let none = [0; MASK_WORDS];
        let gain = |_| [0; VECTOR_WORDS];
        block.wrote(&asked(1, &none, &data, &both), 0);
        data.set_run(0, &[1; 8], false);
        assert_eq!(
            block.check(&asked(1, &both, &data, &both), gain),
            BlockUse::Upload
        );
        // No wrote() between draws. The second vector also changed.
        let second = [2, 0, 0, 0];
        assert_eq!(
            block.check(&asked(1, &none, &data, &second), gain),
            BlockUse::Upload
        );
    }

    #[test]
    fn a_written_vector_that_cannot_be_compared_leaves_the_block() {
        let mut block = StageBlock::new();
        let both = [3, 0, 0, 0];
        let second = [2, 0, 0, 0];
        let first = [1, 0, 0, 0];
        let data = Registers::default();
        block.wrote(&asked(1, &first, &data, &both), 0);
        let short = Asked {
            constants: data.range(0, 4),
            ..asked(1, &second, &data, &first)
        };
        assert_eq!(block.check(&short, |_| [0; VECTOR_WORDS]), BlockUse::Reuse);
        assert_eq!(block.held, first);
    }

    #[test]
    fn a_block_serves_another_shader_reading_fewer_vectors_until_one_changes() {
        let mut block = StageBlock::new();
        let mut constants = Registers::default();
        let none = [0u64; MASK_WORDS];
        let (wide, narrow) = ([0b111u64, 0, 0, 0], [0b011u64, 0, 0, 0]);
        let no_gain = |_: usize| [0u32; VECTOR_WORDS];
        let first = asked(1, &none, &constants, &wide);
        assert_eq!(block.check(&first, no_gain), BlockUse::Upload);
        block.wrote(&first, 256);
        assert_eq!(
            block.check(&asked(1, &none, &constants, &narrow), no_gain),
            BlockUse::Reuse
        );
        constants.set(8, 7);
        let written = [0b100u64, 0, 0, 0];
        let answer = block.check(&asked(1, &written, &constants, &narrow), no_gain);
        assert_eq!(answer, BlockUse::Reuse);
        assert_eq!(
            block.check(&asked(1, &none, &constants, &wide), no_gain),
            BlockUse::Upload
        );
        assert_eq!(
            block.check(&asked(2, &none, &constants, &narrow), no_gain),
            BlockUse::Upload
        );
    }

    #[test]
    fn repeated_writes_recheck_the_same_vector_on_each_draw() {
        let mut block = StageBlock::new();
        let mut constants = Registers::default();
        let vector = [1, 0, 0, 0];
        let no_gain = |_: usize| [0; VECTOR_WORDS];
        let draw = asked(1, &vector, &constants, &vector);
        block.wrote(&draw, 128);
        let same = block.check(&draw, no_gain);
        assert_eq!(same, BlockUse::EqualValues);

        constants.set(0, 42);
        let next = asked(1, &vector, &constants, &vector);
        assert_eq!(block.check(&next, no_gain), BlockUse::Upload);
    }

    #[test]
    fn a_texture_gain_the_block_lacks_or_holds_with_another_value_asks_for_a_new_block() {
        let mut block = StageBlock::new();
        let constants = Registers::default();
        let none = [0u64; MASK_WORDS];
        let with_texture = |textures| Asked {
            textures,
            ..asked(1, &none, &constants, &none)
        };
        assert_eq!(
            with_texture(0x8000_0005)
                .texture_slots()
                .collect::<Vec<_>>(),
            [0, 2, 31]
        );
        let gain = |texture: usize| [texture as u32 + 1; VECTOR_WORDS];
        assert_eq!(block.check(&with_texture(0b01), gain), BlockUse::Upload);
        block.wrote(&with_texture(0b01), 0);
        assert_eq!(block.check(&with_texture(0b01), gain), BlockUse::Reuse);
        assert_eq!(block.check(&with_texture(0b11), gain), BlockUse::Upload);
        block.wrote(&with_texture(0b11), 256);
        assert_eq!(
            block.check(&with_texture(0b01), |_| [9; VECTOR_WORDS]),
            BlockUse::Upload
        );
    }

    #[test]
    fn invalidate_forces_a_new_block_even_for_a_shader_reading_no_float_vectors() {
        let mut block = StageBlock::new();
        let data_ptr = block.data.as_ptr();
        let constants = Registers::default();
        let none = [0u64; MASK_WORDS];
        let no_gain = |_: usize| [0u32; VECTOR_WORDS];
        let empty = asked(1, &none, &constants, &none);

        assert_eq!(block.check(&empty, no_gain), BlockUse::Upload);
        block.wrote(&empty, 128);
        assert_eq!(block.check(&empty, no_gain), BlockUse::Reuse);

        block.invalidate();
        assert_eq!(
            block.data.as_ptr(),
            data_ptr,
            "invalidate must keep the existing mirror"
        );
        assert!(
            block.check(&empty, no_gain) == BlockUse::Upload,
            "header invalidation must force a new block even when no float vectors are read"
        );
    }

    #[test]
    fn a_block_serves_only_draws_whose_flags_it_holds() {
        let none = [0; MASK_WORDS];
        let gain = |_| [0; VECTOR_WORDS];
        let data = Registers::default();
        let draw = |flags: u32, read: u32| Asked {
            flags: [[flags, 0, 0, 0], [0; 4]],
            flags_read: [[read, 0, 0, 0], [0; 4]],
            ..asked(1, &none, &data, &none)
        };
        let mut block = StageBlock::new();
        // Written for a shader without flags: the vector was never filled in
        block.wrote(&draw(0, 0), 0);
        assert_eq!(block.check(&draw(0, 1), gain), BlockUse::Upload);
        block.wrote(&draw(1, 1), 0);
        assert_eq!(block.check(&draw(3, 1), gain), BlockUse::Reuse);
        assert_eq!(block.check(&draw(3, 2), gain), BlockUse::Upload);

        // Loop counts lie in the second vector and are compared by the byte
        let looped = |count: u32| Asked {
            flags: [[0; 4], [0, 0, 0, count << 24 | 9]],
            flags_read: [[0; 4], [0, 0, 0, 0xFF00_0000]],
            ..asked(1, &none, &data, &none)
        };
        block.wrote(&looped(14), 0);
        assert_eq!(block.check(&looped(14), gain), BlockUse::Reuse);
        assert_eq!(block.check(&looped(8), gain), BlockUse::Upload);
    }
}
