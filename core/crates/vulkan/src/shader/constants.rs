// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Stage constant usage and uniform loads. Inspection and emission must agree
//! on which vectors the renderer uploads, even for an unrolled loop.

use super::*;
use std::num::NonZeroU32;

/// Relative constant addressing: bit 63 (`const_0_rel_abs`) makes the instruction's first
/// constant operand relative, bit 62 (`const_1_rel_abs`) its second. Bit 61 (`addressing_mode`)
/// chooses the index register: `1` = `a0` (`MOVA*`), `0` = loop counter `aL` (`LOOP_START`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ConstantAddress {
    Absolute,
    AddressReg,
    LoopCounter,
}

#[derive(Default)]
pub(super) struct ConstantReads {
    pub(super) count: u32,
    pub(super) used: [u64; 4],
}

impl ConstantReads {
    pub(super) fn record(&mut self, index: u32, relative: bool) {
        if relative {
            self.count = STAGE_CONSTANTS;
            self.used = [u64::MAX; 4];
            return;
        }
        self.count = self.count.max(index + 1);
        if index < STAGE_CONSTANTS {
            self.used[index as usize / 64] |= 1 << (index % 64);
        }
    }

    /// Contiguous (first, count) ranges for the uniform upload.
    pub(super) fn runs(&self) -> Vec<(u32, u32)> {
        if self.used == [u64::MAX; 4] {
            return vec![(0, STAGE_CONSTANTS)];
        }
        // A run starts at each set bit whose predecessor is clear. Count
        // word-local runs before merging neighbours across word boundaries.
        let starts = self.used.map(|bits| bits & !(bits << 1));
        let capacity = starts.iter().map(|word| word.count_ones() as usize).sum();
        let mut runs = Vec::with_capacity(capacity);
        for (i, word) in self.used.iter().enumerate() {
            append_word_runs(&mut runs, i as u32 * u64::BITS, *word, starts[i]);
        }
        runs
    }
}

fn append_word_runs(runs: &mut Vec<(u32, u32)>, base: u32, word: u64, mut starts: u64) {
    while starts != 0 {
        let bit = starts.trailing_zeros();
        starts &= starts - 1; // Remove the lowest run start.
        let first = base + bit;
        let length = (word >> bit).trailing_ones();
        match runs.last_mut() {
            Some((start, count)) if *start + *count == first => *count += length,
            _ => runs.push((first, length)),
        }
    }
}

/// SPIR-V IDs start at one, so an empty slot fits in the same word as an ID.
#[derive(Clone, Copy, Default)]
struct LoadedUniform {
    vector: Option<NonZeroU32>,
    channels: [Option<NonZeroU32>; 4],
}

/// The descriptor layout and the SSA values loaded from it in the entry block.
pub(super) struct UniformBlock {
    variable: Id,
    stage_first: u32,
    texture_first: u32,
    loaded: Vec<LoadedUniform>,
    gains: [Option<NonZeroU32>; TEXTURE_CONSTANTS as usize],
}

impl UniformBlock {
    pub(super) fn declare(m: &mut Module, stage: Stage, vec4: Id) -> Self {
        let (vectors, constants_binding, stage_first, texture_first) = match stage {
            Stage::Vertex => (UNIFORM_VECTORS, BINDING_CONSTANTS, 0, TEXTURE_GAIN_FIRST),
            Stage::Pixel => (
                PIXEL_UNIFORM_VECTORS,
                BINDING_PIXEL_CONSTANTS,
                PIXEL_STAGE_FIRST,
                PIXEL_TEXTURE_GAIN_FIRST,
            ),
        };
        let array = m.array(vec4, vectors);
        m.decorate(array, value::DECORATION_ARRAY_STRIDE, &[16]);
        let block = m.structure(&[array]);
        m.decorate(block, value::DECORATION_BLOCK, &[]);
        m.member_decorate(block, 0, value::DECORATION_OFFSET, &[0]);
        let pointer = m.pointer(value::STORAGE_UNIFORM, block);
        let constants = m.global(pointer, value::STORAGE_UNIFORM);
        m.decorate(constants, value::DECORATION_DESCRIPTOR_SET, &[0]);
        m.decorate(constants, value::DECORATION_BINDING, &[constants_binding]);
        Self {
            variable: constants,
            stage_first,
            texture_first,
            loaded: vec![LoadedUniform::default(); STAGE_CONSTANTS as usize],
            gains: [None; TEXTURE_CONSTANTS as usize],
        }
    }

    pub(super) fn loaded_stage_vectors(&self) -> impl Iterator<Item = (Id, u32)> + '_ {
        self.loaded
            .iter()
            .enumerate()
            .filter_map(|(slot, uniform)| Some((uniform.vector?.get(), slot as u32)))
    }
}

enum ConstantSource {
    Register(u32),
    LoadedVector(Id),
}

impl Builder {
    pub(super) fn load_constant(&mut self, index: u32) -> Id {
        self.load_constant_at(index, ConstantAddress::Absolute)
    }

    pub(super) fn load_texture_gain(&mut self, constant: u32) -> Id {
        let slot = constant as usize;
        if let Some(id) = self.uniforms.gains[slot] {
            return id.get();
        }
        let value = self.load_uniform(self.uniforms.texture_first + constant);
        self.uniforms.gains[slot] = NonZeroU32::new(value);
        value
    }

    /// The entry block dominates all uses of these read-only vectors.
    pub(super) fn load_uniform(&mut self, uniform_index: u32) -> Id {
        self.in_entry(|b| {
            let pointer = b.m.pointer(value::STORAGE_UNIFORM, b.vec4);
            let zero = b.m.int_constant(0);
            let index = b.m.int_constant(uniform_index as i32);
            let constants = b.uniforms.variable;
            let element = b.compute(op::ACCESS_CHAIN, pointer, &[constants, zero, index]);
            let vec4 = b.vec4;
            b.compute(op::LOAD, vec4, &[element])
        })
    }

    /// The iterations of loop constant `id` (int), from the stage's loop count vector
    pub(super) fn loop_count(&mut self, id: u32) -> Id {
        let vector = match self.stage {
            Stage::Vertex => VERTEX_LOOPS_VECTOR,
            Stage::Pixel => PIXEL_LOOPS_VECTOR,
        };
        let loaded = self.load_uniform(vector);
        let uvec4 = self.m.vector(self.uint, VECTOR_WORDS as u32);
        let own = id % STAGE_LOOPS;
        let first_bit = own % LOOP_COUNTS_PER_WORD * u8::BITS;
        let first_bit = self.m.int_constant(first_bit as i32);
        let bits = self.m.int_constant(u8::BITS as i32);
        self.in_entry(|b| {
            let packed = b.compute(op::BITCAST, uvec4, &[loaded]);
            let word = b.compute(
                op::COMPOSITE_EXTRACT,
                b.uint,
                &[packed, own / LOOP_COUNTS_PER_WORD],
            );
            let count = b.compute(op::BIT_FIELD_U_EXTRACT, b.uint, &[word, first_bit, bits]);
            b.compute(op::BITCAST, b.int, &[count])
        })
    }

    /// Whether bool constant `index` equals `wanted`, from the stage's flag vector
    pub(super) fn flag_condition(&mut self, index: u32, wanted: bool) -> Id {
        let known = self.flag_values.iter().find(|&&(flag, _)| flag == index);
        let value = match known {
            Some(&(_, value)) => value,
            None => {
                let vector = match self.stage {
                    Stage::Vertex => VERTEX_FLAGS_VECTOR,
                    Stage::Pixel => PIXEL_FLAGS_VECTOR,
                };
                let loaded = self.load_uniform(vector);
                let uvec4 = self.m.vector(self.uint, 4);
                let bit = self.m.uint_constant(1 << (index % u32::BITS));
                let zero = self.m.uint_constant(0);
                let value = self.in_entry(|b| {
                    let bits = b.compute(op::BITCAST, uvec4, &[loaded]);
                    let word = b.compute(
                        op::COMPOSITE_EXTRACT,
                        b.uint,
                        &[bits, index % STAGE_BOOLS / u32::BITS],
                    );
                    let masked = b.compute(op::BITWISE_AND, b.uint, &[word, bit]);
                    b.compute(op::I_NOT_EQUAL, b.boolean, &[masked, zero])
                });
                self.flag_values.push((index, value));
                value
            }
        };
        if wanted {
            value
        } else {
            self.compute(op::LOGICAL_NOT, self.boolean, &[value])
        }
    }

    /// Cache by guest register. Descriptor offsets only apply to the emitted load.
    fn stage_vector(&mut self, index: u32) -> Id {
        let slot = index as usize;
        if let Some(id) = self.uniforms.loaded[slot].vector {
            return id.get();
        }
        let value = self.load_uniform(self.uniforms.stage_first + index);
        self.uniforms.loaded[slot].vector = NonZeroU32::new(value);
        value
    }

    fn stage_channel(&mut self, index: u32, channel: u32) -> Id {
        let slot = index as usize;
        if let Some(id) = self.uniforms.loaded[slot].channels[channel as usize] {
            return id.get();
        }
        let vector = self.stage_vector(index);
        let value = self.in_entry(|b| {
            let float = b.float;
            b.compute(op::COMPOSITE_EXTRACT, float, &[vector, channel])
        });
        self.uniforms.loaded[slot].channels[channel as usize] = NonZeroU32::new(value);
        value
    }

    pub(super) fn load_constant_at(&mut self, index: u32, addressing: ConstantAddress) -> Id {
        match self.constant_source(index, addressing) {
            ConstantSource::Register(slot) => self.stage_vector(slot),
            ConstantSource::LoadedVector(vector) => vector,
        }
    }

    pub(super) fn load_constant_channel(
        &mut self,
        index: u32,
        addressing: ConstantAddress,
        channel: u32,
    ) -> Id {
        match self.constant_source(index, addressing) {
            ConstantSource::Register(slot) => self.stage_channel(slot, channel),
            ConstantSource::LoadedVector(vector) => self.component(vector, channel),
        }
    }

    /// Fixed slots can be loaded once in the entry block. Dynamic addresses
    /// depend on the current a0 or aL and can only be reused within a block.
    fn constant_source(&mut self, index: u32, addressing: ConstantAddress) -> ConstantSource {
        self.usage
            .constants
            .record(index, addressing != ConstantAddress::Absolute);
        let address = match addressing {
            ConstantAddress::Absolute => return ConstantSource::Register(index),
            ConstantAddress::AddressReg => self.load_state(StateRegister::Address),
            ConstantAddress::LoopCounter => match self.current_loop_al() {
                LoopAl::Static(al)
                | LoopAl::Dynamic {
                    start: al, step: 0, ..
                } => {
                    let slot = (index as i32 + al).clamp(0, STAGE_CONSTANTS as i32 - 1);
                    return ConstantSource::Register(slot as u32);
                }
                LoopAl::Dynamic {
                    counter,
                    start,
                    step,
                    ..
                } => self.load_dynamic_loop_al(counter, start, step),
            },
        };
        ConstantSource::LoadedVector(self.load_relative_constant(index, address))
    }

    fn load_relative_constant(&mut self, index: u32, address: Id) -> Id {
        if let Some(&cached) = self.block_values.relative_constants.get(&(address, index)) {
            return cached;
        }
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, self.vec4);
        let zero = self.m.int_constant(0);
        let int = self.int;
        let sum = if index == 0 {
            address
        } else {
            let offset = self.m.int_constant(index as i32);
            self.compute(op::I_ADD, int, &[address, offset])
        };
        let (low, high) = (
            self.m.int_constant(0),
            self.m.int_constant(STAGE_CONSTANTS as i32 - 1),
        );
        let clamped = self.glsl(int, glsl::S_CLAMP, &[sum, low, high]);
        let base = self.uniforms.stage_first;
        let uniform_index = if base == 0 {
            clamped
        } else {
            let base = self.m.int_constant(base as i32);
            self.compute(op::I_ADD, int, &[clamped, base])
        };
        let constants = self.uniforms.variable;
        let element = self.compute(op::ACCESS_CHAIN, pointer, &[constants, zero, uniform_index]);
        let vec4 = self.vec4;
        let value = self.compute(op::LOAD, vec4, &[element]);
        self.block_values
            .relative_constants
            .insert((address, index), value);
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_gains_never_enter_the_guest_constant_map() {
        for stage in [Stage::Vertex, Stage::Pixel] {
            let mut b = Builder::new(stage, 0, &ControlConstants::default());
            let gain = b.load_texture_gain(31);
            let first = b.load_constant(0);
            let last = b.load_constant(255);
            assert_ne!(gain, first);
            assert_ne!(gain, last);
            assert_eq!(b.load_texture_gain(31), gain);
            assert_eq!(b.load_constant(255), last);
            assert!(b
                .uniforms
                .loaded_stage_vectors()
                .eq([(first, 0), (last, 255)]));
        }
    }

    #[test]
    fn runs_merge_across_full_words_and_preserve_gaps() {
        let mut reads = ConstantReads::default();
        for vector in (62..194).chain([195, 197, 255]) {
            reads.record(vector, false);
        }
        assert_eq!(reads.runs(), [(62, 132), (195, 1), (197, 1), (255, 1)]);
    }

    #[test]
    fn runs_cover_exactly_the_used_vectors() {
        let mut reads = ConstantReads::default();
        assert!(reads.runs().is_empty());
        for vector in [0, 1, 2, 3, 63, 64, 220] {
            reads.record(vector, false);
        }
        assert_eq!(reads.count, 221);
        assert_eq!(reads.runs(), [(0, 4), (63, 2), (220, 1)]);
        reads.record(0, true);
        assert_eq!(reads.runs(), [(0, STAGE_CONSTANTS)]);
    }
}
