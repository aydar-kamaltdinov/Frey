// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Xenos vertex fetches. Inspection and emission assign the same buffer slots
//! in guest order. Only emission can bound a shader-computed index.

use super::*;
use crate::vertex_index_reach::{FetchedField, FetchedFields, IndexSources};

type IndexDefinitions<'a> = IndexSources<'a, &'a Function<'a>>;

/// Constant, stride and whether to reuse the index of a full VFETCH. A mini
/// without a preceding binding keeps the standalone fetch fallback.
pub(crate) fn vertex_binding(fetch: Fetch, last: &mut Option<(u32, u32)>) -> (u32, u32, bool) {
    if fetch.0.bit(VERTEX_FETCH_MINI_BIT) {
        if let Some((constant, stride)) = *last {
            return (constant, stride, true);
        }
    }
    let (constant, stride) = (fetch.vertex_constant(), fetch.vertex_stride());
    *last = Some((constant, stride));
    (constant, stride, false)
}

fn vertex_words(format: u32) -> Result<u32, String> {
    Ok(match format {
        format::K_32_FLOAT => 1,
        format::K_32_32_FLOAT => 2,
        format::K_32_32_32_FLOAT => 3,
        format::K_32_32_32_32_FLOAT => 4,
        other => {
            packed_layout(other)
                .and_then(|(fields, _)| fields.last())
                .ok_or_else(|| format!("vertex format {other}"))?
                .0
                + 1
        }
    })
}

#[derive(Default)]
pub(super) struct VertexInputs {
    pub(super) slots: Vec<u32>,
    pub(super) words: Vec<u32>,
    pub(super) strides: Vec<u32>,
    pub(super) range_strides: Vec<u32>,
    // Retain the actual element width even when words is WHOLE_BUFFER.
    pub(super) element_words: [u32; VERTEX_SLOTS],
    pub(super) position_fetch: Option<(usize, u32)>,
    pub(super) position_format: u32,
    pub(super) position_signed: bool,
    pub(super) position_index_computed: bool,
    last: Option<(u32, u32)>,
    last_computed: bool,
}

// A batch fits in one EXEC. Each fetch reads at most a vec4.
type BatchWords = [Id; Cf::MAX_EXEC_COUNT * 4];

enum VertexSource {
    Indexed { selector: Id },
    Cache,
    Upload,
}

#[derive(Clone, Copy, Default)]
pub(super) struct VertexAccess {
    slot: usize,
    stride: u32,
    words: usize,
    pub(super) computed: bool,
    reuse_index: bool,
}

impl VertexInputs {
    pub(super) fn record(
        &mut self,
        fetch: Fetch,
        index_written: bool,
    ) -> Result<VertexAccess, String> {
        if fetch.vertex_exponent_adjust() != 0 {
            return Err("vertex fetch exponent adjust".into());
        }
        let (constant, stride, reuse_index) = vertex_binding(fetch, &mut self.last);
        let slot = match self.slots.iter().position(|&c| c == constant) {
            Some(slot) => slot,
            None if self.slots.len() < VERTEX_SLOTS => {
                self.slots.push(constant);
                self.words.push(0);
                self.strides.push(stride);
                self.range_strides.push(stride);
                self.slots.len() - 1
            }
            None => return Err("too many vertex buffers".into()),
        };
        let format_words = vertex_words(fetch.vertex_format())?;
        let used = stride.max(fetch.vertex_offset() + format_words);
        // An index the shader computed (Fable II's roofs add C20.x to the vertex index to read
        // their vertex colours) reaches past the draw's highest index: the whole buffer
        if !reuse_index {
            self.last_computed =
                fetch.source_register() != 0 || fetch.vertex_source_swizzle() != 0 || index_written;
        }
        let computed = self.last_computed;
        if self.position_fetch.is_none() && fetch.vertex_format() != format::K_8_8_8_8 {
            self.position_fetch = Some((slot, fetch.vertex_offset()));
            self.position_format = fetch.vertex_format();
            self.position_signed = fetch.vertex_signed();
            self.position_index_computed = computed;
        }
        if computed || self.range_strides[slot] != stride {
            self.range_strides[slot] = 0;
        }
        self.element_words[slot] = self.element_words[slot].max(used);
        self.words[slot] = self.words[slot].max(if computed { WHOLE_BUFFER } else { used });
        Ok(VertexAccess {
            slot,
            stride,
            words: format_words as usize,
            computed,
            reuse_index,
        })
    }
}

impl Builder {
    /// Loads `push.slots[slot]` once in `entry`, returning `(in_cache, base_word_offset)`.
    fn vertex_slot_base(&mut self, slot: usize) -> (Id, Id) {
        if let Some(pair) = self.slot_bases[slot] {
            return pair;
        }
        let (uint, boolean) = (self.uint, self.boolean);
        let (in_cache, base) = self.in_entry(|b| {
            let base = b.push_slot(slot);
            let flags = b.stage_interface.vertex_flags;
            let cache_bit = b.m.uint_constant(1 << (SLOTS_IN_CACHE_SHIFT + slot as u32));
            let flag = b.compute(op::BITWISE_AND, uint, &[flags, cache_bit]);
            let zero_word = b.m.uint_constant(0);
            let in_cache = b.compute(op::I_NOT_EQUAL, boolean, &[flag, zero_word]);
            (in_cache, base)
        });
        self.slot_bases[slot] = Some((in_cache, base));
        (in_cache, base)
    }

    /// One buffer selection can serve consecutive fetches until a fetch reads
    /// a register written earlier in the batch. Mini fetches use the index
    /// already read by the full fetch, even if that register has since changed.
    pub(super) fn try_vertex_batch(
        &mut self,
        slots: &[Slot],
        sequence: ExecSequence,
    ) -> Result<u32, String> {
        let mut binding = self.usage.inputs.last;
        let mut written = 0u64;
        let mut count = 0;
        for (i, &slot) in slots.iter().enumerate() {
            if !sequence.is_fetch(i as u32) {
                break;
            }
            let fetch = Fetch(slot);
            if fetch.opcode() != FETCH_VERTEX || fetch.predicate_select() {
                break;
            }
            let previous = binding;
            let (constant, _, reuse_index) = vertex_binding(fetch, &mut binding);
            if !reuse_index && written & (1u64 << fetch.source_register()) != 0 {
                break;
            }
            if i != 0 && previous.map(|(c, _)| c) != Some(constant) {
                break;
            }
            written |= 1u64 << fetch.dest_register();
            count += 1;
        }
        if count < 2 {
            return Ok(0);
        }
        self.vertex_fetch_batch(&slots[..count])?;
        Ok(count as u32)
    }

    /// All fetches in a batch read the same slot. Plan the reads before writing
    /// any destination, so a register used as an index keeps its original value.
    pub(super) fn vertex_fetch_batch(&mut self, fetches: &[Slot]) -> Result<(), String> {
        if self.stage != Stage::Vertex {
            return Err("vertex fetch in a pixel shader".into());
        }
        let mut accesses = [VertexAccess::default(); Cf::MAX_EXEC_COUNT];
        let accesses = &mut accesses[..fetches.len()];
        for (&slot, access) in fetches.iter().zip(accesses.iter_mut()) {
            let fetch = Fetch(slot);
            questions::vertex_fetch(fetch, |question| note_once(&mut self.usage.notes, question));
            *access = self.usage.inputs.record(fetch, self.index_written)?;
        }

        let zero = self.m.uint_constant(0);
        let (in_cache, base) = self.vertex_slot_base(accesses[0].slot);
        let mut addresses = BatchWords::default();
        let mut end = 0;
        for (&slot, &access) in fetches.iter().zip(accesses.iter()) {
            let next = end + access.words;
            self.vertex_addresses(Fetch(slot), access, base, &mut addresses[end..next]);
            end = next;
        }
        let words = self.read_vertex_batch(&addresses[..end], in_cache, zero);
        let mut remaining = &words[..end];
        for (&slot, &access) in fetches.iter().zip(accesses.iter()) {
            let (attribute, rest) = remaining.split_at(access.words);
            self.decode_vertex_attribute(Fetch(slot), access, attribute)?;
            remaining = rest;
        }
        Ok(())
    }

    fn record_index(&mut self, access: VertexAccess, value: Id) {
        let slot = &mut self.fetch_indices[access.slot];
        if !access.computed
            || access.stride == 0
            || access.stride != self.usage.inputs.strides[access.slot]
        {
            *slot = None;
            return;
        }
        let Some(values) = slot else { return };
        if !values.contains(&value) {
            values.push(value);
        }
    }

    fn vertex_addresses(
        &mut self,
        fetch: Fetch,
        access: VertexAccess,
        base: Id,
        addresses: &mut [Id],
    ) {
        let index = if access.reuse_index {
            self.load_state(StateRegister::VertexFetchIndex)
        } else {
            let index =
                self.load_register_channel(fetch.source_register(), fetch.vertex_source_swizzle());
            self.store_state(StateRegister::VertexFetchIndex, index);
            index
        };
        self.record_index(access, index);
        // Truncate before multiplying by the stride. Rounding (vertex + 0.5) / 48
        // would fetch the next occlusion box for half of Fable II's vertices.
        let truncated = self.glsl(self.float, glsl::FLOOR, &[index]);
        let index = self.compute(op::CONVERT_F_TO_U, self.uint, &[truncated]);
        let stride = self.m.uint_constant(access.stride);
        let scaled = self.compute(op::I_MUL, self.uint, &[index, stride]);
        let element = self.compute(op::I_ADD, self.uint, &[base, scaled]);
        // Each word has a constant displacement from the same vertex.
        for (i, address) in addresses.iter_mut().enumerate() {
            let offset = fetch.vertex_offset() + i as u32;
            *address = if offset == 0 {
                element
            } else {
                let word = self.m.uint_constant(offset);
                self.compute(op::I_ADD, self.uint, &[element, word])
            };
        }
    }

    fn read_vertex_batch(&mut self, addresses: &[Id], in_cache: Id, zero_word: Id) -> BatchWords {
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, self.uint);
        let member = self.m.int_constant(0);
        if self.indexed_vertex_buffers {
            // The push constant selects one descriptor for the whole draw.
            let one = self.m.uint_constant(1);
            let selector = self.compute(op::SELECT, self.uint, &[in_cache, zero_word, one]);
            return self.load_vertex_words(
                addresses,
                VertexSource::Indexed { selector },
                pointer,
                member,
            );
        }

        // Separate bindings may have different sizes. Only the selected branch
        // can safely read these addresses.
        let (cached, upload, merge) = (self.m.id(), self.m.id(), self.m.id());
        self.code(op::SELECTION_MERGE, &[merge, value::SELECTION_CONTROL_NONE]);
        self.code(op::BRANCH_CONDITIONAL, &[in_cache, cached, upload]);
        self.label(cached);
        let mut words = self.load_vertex_words(addresses, VertexSource::Cache, pointer, member);
        self.code(op::BRANCH, &[merge]);
        self.label(upload);
        let uploaded = self.load_vertex_words(addresses, VertexSource::Upload, pointer, member);
        self.code(op::BRANCH, &[merge]);
        self.label(merge);
        for i in 0..addresses.len() {
            words[i] = self.compute(op::PHI, self.uint, &[words[i], cached, uploaded[i], upload]);
        }
        words
    }

    fn load_vertex_words(
        &mut self,
        addresses: &[Id],
        source: VertexSource,
        pointer: Id,
        member: Id,
    ) -> BatchWords {
        let mut words = BatchWords::default();
        for (word, &address) in words.iter_mut().zip(addresses) {
            let path: &[Id] = match source {
                VertexSource::Indexed { selector } => {
                    &[self.vertex_cache, selector, member, address]
                }
                VertexSource::Cache => &[self.vertex_cache, member, address],
                VertexSource::Upload => &[self.vertices, member, address],
            };
            let element = self.compute(op::ACCESS_CHAIN, pointer, path);
            *word = self.compute(op::LOAD, self.uint, &[element]);
        }
        words
    }

    fn decode_vertex_attribute(
        &mut self,
        fetch: Fetch,
        access: VertexAccess,
        words: &[Id],
    ) -> Result<(), String> {
        let mut components = [0; 4];
        // vertex_words has already rejected unsupported formats.
        let Some((fields, half)) = packed_layout(fetch.vertex_format()) else {
            for (component, &word) in components.iter_mut().zip(words) {
                *component = self.compute(op::BITCAST, self.float, &[word]);
            }
            return self.write_fetched(fetch, &components[..words.len()]);
        };

        let vec2 = self.m.vector(self.float, 2);
        let mut halves = [None; 2];
        for (component, &(index, bit, bits)) in components.iter_mut().zip(fields) {
            let raw = words[index as usize];
            if half {
                let pair = *halves[index as usize]
                    .get_or_insert_with(|| self.glsl(vec2, glsl::UNPACK_HALF_2X16, &[raw]));
                *component = self.component(pair, bit / 16);
                continue;
            }
            let field = FetchedField {
                slot: access.slot,
                stride: access.stride,
                word: fetch.vertex_offset() + index,
                bit,
                bits,
                signed: fetch.vertex_signed(),
                integer: fetch.vertex_integer(),
            };
            *component = self.decode_vertex_field(raw, field);
            if !access.computed {
                self.fetched_fields.insert(*component, field);
            }
        }
        self.write_fetched(fetch, &components[..fields.len()])
    }

    fn decode_vertex_field(&mut self, raw: Id, field: FetchedField) -> Id {
        let at = self.m.int_constant(field.bit as i32);
        let width = self.m.int_constant(field.bits as i32);
        let (raw, ty, extract, convert) = if field.signed {
            let signed = self.compute(op::BITCAST, self.int, &[raw]);
            (
                signed,
                self.int,
                op::BIT_FIELD_S_EXTRACT,
                op::CONVERT_S_TO_F,
            )
        } else {
            (raw, self.uint, op::BIT_FIELD_U_EXTRACT, op::CONVERT_U_TO_F)
        };
        let value = if field.bits == 32 {
            raw
        } else {
            self.compute(extract, ty, &[raw, at, width])
        };
        let value = self.compute(convert, self.float, &[value]);
        if field.integer {
            return value;
        }
        // Normalize by the largest positive value, excluding the sign bit.
        let magnitude = field.bits - u32::from(field.signed);
        let range = ((1u64 << magnitude) - 1) as f32;
        let scale = self.fconst(1.0 / range);
        let scaled = self.compute(op::F_MUL, self.float, &[value, scale]);
        let (low, high) = (self.fconst(-1.0), self.fconst(1.0));
        self.glsl(self.float, glsl::N_CLAMP, &[scaled, low, high])
    }
}

impl Builder {
    /// Patch and tessellation shaders start with other values in R0.
    pub(super) fn computed_indices(
        &mut self,
        function: &Function<'_>,
    ) -> Vec<Option<ComputedFetch>> {
        let count = self.usage.inputs.slots.len();
        let plain = self.stage == Stage::Vertex
            && !self.usage.tessellated
            && self.patch & (PATCH_QUAD | PATCH_ON) == 0;
        if !plain || self.fetch_indices[..count].iter().all(Option::is_none) {
            return vec![None; count];
        }
        let fetched = std::mem::take(&mut self.fetched_fields);
        let definitions = self.index_definitions(function, fetched);
        (0..count)
            .map(|slot| self.computed_fetch(slot, &definitions))
            .collect()
    }

    fn computed_fetch(
        &self,
        slot: usize,
        definitions: &IndexDefinitions<'_>,
    ) -> Option<ComputedFetch> {
        let values = self.fetch_indices[slot].as_ref()?;
        let indices = values
            .iter()
            .map(|&id| definitions.scalar(id))
            .collect::<Option<Vec<_>>>()?;
        let mut fields = Vec::new();
        for index in &indices {
            index.fields(&mut fields);
        }
        Some(ComputedFetch {
            indices,
            fields,
            stride: self.usage.inputs.strides[slot],
            words: self.usage.inputs.element_words[slot],
        })
    }

    fn index_definitions<'a>(
        &'a self,
        function: &'a Function<'a>,
        fetched: FetchedFields,
    ) -> IndexDefinitions<'a> {
        IndexSources {
            index_register: self.initial[0],
            index_scalar: self.initial_channels[0][0],
            glsl: self.m.glsl_import(),
            fetched,
            instructions: function,
            literals: self.m.float_constants().collect(),
            composites: self.m.composite_constants().collect(),
            constants: self.uniforms.loaded_stage_vectors().collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_uniformly_computed_slots_keep_their_distinct_indices() {
        let mut builder = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        builder.usage.inputs.strides = vec![4, 4, 4, 0];
        let indexed = |slot, stride| VertexAccess {
            slot,
            stride,
            computed: true,
            reuse_index: false,
            words: 1,
        };
        for slot in 0..3 {
            let access = indexed(slot, 4);
            builder.record_index(access, 5);
            builder.record_index(access, 6);
            builder.record_index(access, 5);
        }
        let direct = VertexAccess {
            computed: false,
            ..indexed(1, 4)
        };
        builder.record_index(direct, 7);
        builder.record_index(indexed(1, 4), 8);
        builder.record_index(indexed(2, 8), 9);
        builder.record_index(indexed(3, 0), 10);
        assert_eq!(
            builder.fetch_indices[..4],
            [Some(vec![5, 6]), None, None, None]
        );
    }

    #[test]
    fn mini_fetches_keep_the_full_index_when_a_row_overwrites_its_register() {
        // Halo 4 fetches three matrix rows at offsets 0, 4, 2. The second
        // writes R0, whose x component supplied the full fetch's row index.
        let row = |dest: u32, offset: u32, mini: bool| {
            Slot::from_words([
                dest << 12,
                (u32::from(mini) << 30) | (format::K_16_16_16_16 << 16) | 0x688,
                (offset << 8) | 6,
            ])
        };
        let rows = [row(3, 0, false), row(0, 4, true), row(4, 2, true)];
        for batched in [false, true] {
            let mut b = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
            let index = b.fconst(7.0);
            b.write_channel(0, 0, index);
            if batched {
                assert_eq!(b.try_vertex_batch(&rows, ExecSequence(0b01_01_01)), Ok(3));
            } else {
                for slot in rows {
                    b.fetch(Fetch(slot)).unwrap();
                }
            }
            assert_ne!(b.load_register_channel(0, 0), index);
            assert_eq!(b.fetch_indices[0], Some(vec![index]));
        }
    }

    #[test]
    fn mini_fetch_uses_the_index_from_the_taken_path() {
        let slots = frey_gpu::shader::disasm::slots(&super::super::tests::VERTEX);
        let mut b = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        let (first, second) = (b.fconst(3.0), b.fconst(7.0));
        b.write_channel(0, 0, first);
        b.fetch(Fetch(slots[3])).unwrap();
        let condition = b.m.bool_constant(true);
        b.branch_merging(condition, |b| {
            b.write_channel(0, 0, second);
            b.fetch(Fetch(slots[3]))
        })
        .unwrap();
        let merged = b.load_state(StateRegister::VertexFetchIndex);
        assert!(b
            .body
            .iter()
            .any(|(op, w)| op == op::PHI && w[1] == merged && w[2] == second && w[4] == first));
        b.write_channel(0, 0, first);
        b.fetch(Fetch(slots[4])).unwrap();
        assert_eq!(b.fetch_indices[0], Some(vec![first, second, merged]));
    }

    #[test]
    fn a_mini_after_writing_r0_keeps_the_incoming_vertex_range() {
        let slots = frey_gpu::shader::disasm::slots(&super::super::tests::VERTEX);
        let mut b = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        for slot in [slots[3], slots[4], slots[4]] {
            b.fetch(Fetch(slot)).unwrap();
        }
        assert_eq!(b.usage.inputs.words, [7]);
        assert_eq!(b.usage.inputs.range_strides, [7]);
    }

    #[test]
    fn vertex_batch_stops_before_reading_its_own_result() {
        let slots = frey_gpu::shader::disasm::slots(&super::super::tests::VERTEX);
        // The second fetch inherits the first binding and writes R0.
        // Repeating the first fetch must use that new index.
        let pair = [slots[3], slots[4], slots[3]];
        let mut builder = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        let fetches = ExecSequence(0b01_01_01);
        assert_eq!(builder.try_vertex_batch(&pair, fetches), Ok(2));
        assert_eq!(builder.usage.inputs.slots.len(), 1);
        assert_eq!(builder.usage.inputs.words, [7]);
        builder.fetch(Fetch(pair[2])).unwrap();
        assert_eq!(builder.usage.inputs.words, [WHOLE_BUFFER]);
        assert_eq!(builder.usage.inputs.range_strides, [0]);
        let sections = builder.prepare_function();
        let function = Function::new(&sections, builder.m.id_bound());
        assert_eq!(builder.computed_indices(&function), [None]);
    }
}
