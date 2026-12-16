// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Fetch planning shared by the interface inspector and SPIR-V emitter.
//! Both must assign the same slots in instruction order, including sampler overrides.
//! Field meanings and format sources are documented in the parent shader module.

use super::*;

pub(crate) fn vertex_binding(fetch: Fetch, last: &mut Option<(u32, u32)>) -> (u32, u32) {
    if fetch.0.bit(VERTEX_FETCH_MINI_BIT) {
        if let Some(binding) = *last {
            return binding;
        }
    }
    let binding = (fetch.vertex_constant(), fetch.vertex_stride());
    *last = Some(binding);
    binding
}

pub(super) fn vertex_words(format: u32) -> Result<u32, String> {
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

pub(super) fn texture_usage(bindings: &[TextureBinding]) -> (Vec<u32>, u32) {
    let mut mask = 0;
    let mut textures = Vec::with_capacity(bindings.len());
    for binding in bindings {
        let bit = 1 << binding.constant;
        if mask & bit == 0 {
            textures.push(binding.constant);
            mask |= bit;
        }
    }
    (textures, mask)
}

pub(super) struct TexturePlan {
    pub(super) texture: TextureBinding,
    pub(super) limit: u32,
    register_gradients: bool,
    exact_sampler: bool,
}

pub(super) fn texture_plan(
    fetch: Fetch,
    query: TextureQuery,
    vertex: bool,
    volumes: u32,
    cubes: u32,
    overrides: bool,
    notes: &mut Vec<&'static str>,
) -> Result<TexturePlan, String> {
    questions::texture_fetch(fetch, |question| note_once(notes, question));
    let constant = fetch.texture_constant();
    let weights = query != TextureQuery::Texels;
    if query == TextureQuery::ComputedLod && vertex {
        return Err("TEX_GET_COMP_TEX_LOD outside a pixel shader".into());
    }
    // USE_REG_GRADIENTS takes the place of the derivatives the computed LOD comes from
    let register_gradients = fetch.texture_register_gradients()
        && fetch.texture_computed_lod()
        && query == TextureQuery::Texels;
    if register_gradients && cubes & (1 << constant) != 0 {
        return Err("register gradients for a cube texture".into());
    }
    let [mag, min, mip] = fetch.texture_filters();
    // Vulkan does not filter volume slices separately from the other coordinates.
    let exact_sampler = overrides && volumes & (1 << constant) == 0;
    let sampler = if exact_sampler && !weights {
        SamplerOverride::from_fetch(fetch)
    } else {
        SamplerOverride::default()
    };
    if !weights {
        if mag == 2 || min == 2 {
            note_once(
                notes,
                "texture fetch with reserved magnification or minification filter",
            );
        }
        if !exact_sampler && mip != FILTER_FROM_CONSTANT {
            note_once(
                notes,
                "texture fetch MIP filter override ignored (the fetch constant's used)",
            );
        }
        let anisotropy = fetch.texture_anisotropy();
        if anisotropy == 6 || !exact_sampler && anisotropy != ANISOTROPY_FROM_CONSTANT {
            note_once(
                notes,
                "texture fetch anisotropy override ignored (the fetch constant's used)",
            );
        }
        if fetch.texture_volume_filters() != [FILTER_FROM_CONSTANT; 2] {
            note_once(
                notes,
                "texture fetch volume filter override ignored (the fetch constant's used)",
            );
        }
    }
    let texture = TextureBinding { constant, sampler };
    if vertex && (cubes | volumes) & (1 << constant) != 0 {
        return Err("cube or 3D texture fetch in a vertex shader".into());
    }
    let unnormalized = fetch.texture_unnormalized();
    if unnormalized && cubes & (1 << constant) != 0 {
        return Err("unnormalized cube texture coordinates".into());
    }

    let limit = if vertex {
        VERTEX_TEXTURES
    } else if overrides {
        VERTEX_TEXTURE_FIRST
    } else {
        TEXTURE_BINDINGS
    };
    Ok(TexturePlan {
        texture,
        register_gradients,
        exact_sampler,
        limit,
    })
}

impl Builder {
    // Fetch

    pub(super) fn fetch(&mut self, fetch: Fetch) -> Result<(), String> {
        if fetch.predicate_select() {
            let wanted = fetch.predicate_condition();
            let samples = self.stage == Stage::Pixel && fetch.opcode() != FETCH_VERTEX;
            return self.when_predicate(wanted, samples, |builder| builder.fetch_body(fetch));
        }
        self.fetch_body(fetch)
    }

    fn fetch_body(&mut self, fetch: Fetch) -> Result<(), String> {
        match fetch.opcode() {
            FETCH_SET_TEXTURE_LOD => self.set_texture_lod(fetch),
            // Under a lane mask, memory is read only by the active lanes (a branch around the
            // read; its register store keeps the old value elsewhere too)
            FETCH_VERTEX => match self.active {
                Some(active) => {
                    self.branch_merging(active, |builder| builder.vertex_fetch_batch(&[fetch]))
                }
                None => self.vertex_fetch_batch(&[fetch]),
            },
            FETCH_TEXTURE => self.texture_fetch(fetch, TextureQuery::Texels),
            FETCH_GET_WEIGHTS => self.texture_fetch(fetch, TextureQuery::Weights),
            FETCH_GET_COMPUTED_LOD => self.texture_fetch(fetch, TextureQuery::ComputedLod),
            FETCH_SET_GRADIENTS_HORIZONTAL => self.set_gradients(fetch, 0),
            FETCH_SET_GRADIENTS_VERTICAL => self.set_gradients(fetch, 1),
            FETCH_GET_GRADIENTS => self.gradients(fetch),
            other => Err(format!("fetch opcode {other}")),
        }
    }

    /// Writes fetched `components` (up to 4 floats, missing as 0, 0, 0, 1) through the
    /// destination swizzle.
    fn write_fetched(&mut self, fetch: Fetch, components: &[Id]) -> Result<(), String> {
        self.write_swizzled(fetch, |builder, select| {
            components
                .get(select as usize)
                .copied()
                .unwrap_or_else(|| builder.fconst(if select == 3 { 1.0 } else { 0.0 }))
        })
    }

    fn write_swizzled(
        &mut self,
        fetch: Fetch,
        mut component: impl FnMut(&mut Self, u32) -> Id,
    ) -> Result<(), String> {
        let mut values = [0 as Id; 4];
        let mut mask = 0u32;
        let mut swizzle = fetch.dest_swizzle();
        for (channel, output) in values.iter_mut().enumerate() {
            let select = swizzle & 7;
            swizzle >>= 3;
            let value = match select {
                0..=3 => component(self, select),
                SELECT_ZERO => self.fconst(0.0),
                SELECT_ONE => self.fconst(1.0),
                SELECT_KEEP => {
                    *output = self.fconst(0.0);
                    continue;
                }
                other => return Err(format!("fetch destination select {other}")),
            };
            mask |= 1 << channel;
            *output = value;
        }
        if self.ssa_registers() {
            let dest = fetch.dest_register();
            for channel in 0..4 {
                if mask & (1 << channel) != 0 {
                    self.write_channel(dest, channel, values[channel as usize]);
                }
            }
            return Ok(());
        }
        let vec4 = self.vec4;
        let vector = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &values);
        for (c, &v) in values.iter().enumerate() {
            self.block_values.components.insert((vector, c as u32), v);
        }
        self.write(fetch.dest_register(), mask, false, vector)
    }

    /// Loads `push.slots[slot]` once in `entry`, returning `(in_cache, base_word_offset)`.
    fn vertex_slot_base(&mut self, slot: usize) -> (Id, Id) {
        if let Some(pair) = self.slot_bases[slot] {
            return pair;
        }
        let (uint, boolean) = (self.uint, self.boolean);
        let body = std::mem::replace(&mut self.body, std::mem::take(&mut self.entry));
        let pointer = self.m.pointer(value::STORAGE_PUSH_CONSTANT, uint);
        let (member, row, column) = (
            self.m.int_constant(2),
            self.m.int_constant(slot as i32 / 4),
            self.m.int_constant(slot as i32 % 4),
        );
        let push = self.push;
        let base_pointer = self.compute(op::ACCESS_CHAIN, pointer, &[push, member, row, column]);
        let base = self.compute(op::LOAD, uint, &[base_pointer]);
        let (member, component) = (
            self.m.int_constant(VERTEX_FLAGS_MEMBER),
            self.m.int_constant(VERTEX_FLAGS_COMPONENT),
        );
        let flags_pointer = self.compute(op::ACCESS_CHAIN, pointer, &[push, member, component]);
        let flags = self.compute(op::LOAD, uint, &[flags_pointer]);
        let cache_bit = self
            .m
            .uint_constant(1 << (SLOTS_IN_CACHE_SHIFT + slot as u32));
        let flag = self.compute(op::BITWISE_AND, uint, &[flags, cache_bit]);
        let zero_word = self.m.uint_constant(0);
        let in_cache = self.compute(op::I_NOT_EQUAL, boolean, &[flag, zero_word]);
        self.entry = std::mem::replace(&mut self.body, body);
        self.slot_bases[slot] = Some((in_cache, base));
        (in_cache, base)
    }

    /// Emits one or more consecutive vertex fetches sharing the same vertex slot under a
    /// single per-draw buffer selection, deduplicating index calculation and cutting CFG blocks.
    pub(super) fn vertex_fetch_batch(&mut self, fetches: &[Fetch]) -> Result<(), String> {
        for &fetch in fetches {
            let notes = &mut self.notes;
            questions::vertex_fetch(fetch, |question| note_once(notes, question));
        }
        if self.stage != Stage::Vertex {
            return Err("vertex fetch in a pixel shader".into());
        }
        let (int, uint, float) = (self.int, self.uint, self.float);
        let zero_word = self.m.uint_constant(0);
        let mut slot_id = None;
        let mut slot_pair = (0, 0);
        // With each: its slot and stride when it takes the vertex's own index
        type Own = Option<(usize, u32)>;
        let mut planned: Vec<(Fetch, usize, [Id; 4], Own)> = Vec::with_capacity(fetches.len());
        for &fetch in fetches {
            if fetch.vertex_exponent_adjust() != 0 {
                return Err("vertex fetch exponent adjust".into());
            }
            let (constant, stride) = vertex_binding(fetch, &mut self.last_fetch);
            let slot = match self.vertex_slots.iter().position(|&c| c == constant) {
                Some(slot) => slot,
                None if self.vertex_slots.len() < VERTEX_SLOTS => {
                    self.vertex_slots.push(constant);
                    self.vertex_words.push(0);
                    self.vertex_strides.push(stride);
                    self.vertex_range_strides.push(stride);
                    self.vertex_element_words.push(0);
                    self.vertex_slots.len() - 1
                }
                None => return Err("too many vertex buffers".into()),
            };
            let (_, base) = if slot_id == Some(slot) {
                slot_pair
            } else {
                let pair = self.vertex_slot_base(slot);
                slot_id = Some(slot);
                slot_pair = pair;
                pair
            };
            // index = floor(R[src].swizzle): the fetch truncates. Fable II's occlusion boxes fetch
            // their bounds at (vertex + 0.5) / 48 before truncating it themselves; rounded, the
            // second half of every box took the next box's bounds and the box folded into its
            // house, which hid it (sectors drawn every other frame pair)
            let index =
                self.load_register_channel(fetch.source_register(), fetch.vertex_source_swizzle());
            let index_value = index;
            let truncated = self.glsl(float, glsl::FLOOR, &[index]);
            let index = self.compute(op::CONVERT_F_TO_U, uint, &[truncated]);
            let stride_const = self.m.uint_constant(stride);
            let scaled = self.compute(op::I_MUL, uint, &[index, stride_const]);
            let offset = self.m.uint_constant(fetch.vertex_offset());
            let first = self.compute(op::I_ADD, uint, &[base, scaled]);
            let first = self.compute(op::I_ADD, uint, &[first, offset]);
            let format_words = vertex_words(fetch.vertex_format())?;
            let used = stride.max(fetch.vertex_offset() + format_words);
            // An index the shader computed (Fable II's roofs add C20.x to the vertex index to read
            // their vertex colours) reaches past the draw's highest index: the whole buffer
            let computed = fetch.source_register() != 0
                || fetch.vertex_source_swizzle() != 0
                || self.index_written;
            if self.position_fetch.is_none() && fetch.vertex_format() != format::K_8_8_8_8 {
                self.position_fetch = Some((slot, fetch.vertex_offset()));
                self.position_format = fetch.vertex_format();
                self.position_signed = fetch.vertex_signed();
                self.position_index_computed = computed;
            }
            if computed || self.vertex_range_strides[slot] != stride {
                self.vertex_range_strides[slot] = 0;
            }
            self.vertex_element_words[slot] = self.vertex_element_words[slot].max(used);
            self.fetch_indices.push(FetchIndex {
                slot,
                value: index_value,
                stride,
                computed,
            });
            let used = if computed { WHOLE_BUFFER } else { used };
            self.vertex_words[slot] = self.vertex_words[slot].max(used);
            let word_count = (format_words as usize).min(4);
            let mut addresses = [zero_word; 4];
            for (k, address) in addresses.iter_mut().take(word_count).enumerate() {
                *address = if k == 0 {
                    first
                } else {
                    let k_const = self.m.uint_constant(k as u32);
                    self.compute(op::I_ADD, uint, &[first, k_const])
                };
            }
            planned.push((
                fetch,
                word_count,
                addresses,
                (!computed).then_some((slot, stride)),
            ));
        }
        // The selector comes solely from a push constant. All invocations of
        // the draw select the same descriptor, even when their indices differ.
        let in_cache = slot_pair.0;
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, uint);
        let zero = self.m.int_constant(0);
        let (vertices, cache) = (self.vertices, self.vertex_cache);
        let loads = |b: &mut Self, buffer: Id, selector: Option<Id>| {
            let mut all = Vec::with_capacity(planned.len());
            for &(_, count, addresses, _) in &planned {
                let mut words = [zero_word; 4];
                for k in 0..count {
                    let element = if let Some(index) = selector {
                        b.compute(
                            op::ACCESS_CHAIN,
                            pointer,
                            &[buffer, index, zero, addresses[k]],
                        )
                    } else {
                        b.compute(op::ACCESS_CHAIN, pointer, &[buffer, zero, addresses[k]])
                    };
                    words[k] = b.compute(op::LOAD, uint, &[element]);
                }
                all.push(words);
            }
            all
        };
        let fetched_all = if self.indexed_vertex_buffers {
            let one = self.m.uint_constant(1);
            let selector = self.compute(op::SELECT, uint, &[in_cache, zero_word, one]);
            loads(self, cache, Some(selector))
        } else {
            // Separate bindings: only read the selected buffer. The other
            // buffer need not be large enough to contain the same word index.
            let (cached, upload, merge) = (self.m.id(), self.m.id(), self.m.id());
            self.code(op::SELECTION_MERGE, &[merge, value::SELECTION_CONTROL_NONE]);
            self.code(op::BRANCH_CONDITIONAL, &[in_cache, cached, upload]);
            self.label(cached);
            let mut words = loads(self, cache, None);
            self.code(op::BRANCH, &[merge]);
            self.label(upload);
            let uploaded = loads(self, vertices, None);
            self.code(op::BRANCH, &[merge]);
            self.label(merge);
            for ((row, other), &(_, count, _, _)) in words.iter_mut().zip(uploaded).zip(&planned) {
                for k in 0..count {
                    row[k] = self.compute(op::PHI, uint, &[row[k], cached, other[k], upload]);
                }
            }
            words
        };
        for (&(fetch, count, _, own), fetched_words) in planned.iter().zip(fetched_all) {
            let components: Vec<Id> = match fetch.vertex_format() {
                format::K_32_FLOAT
                | format::K_32_32_FLOAT
                | format::K_32_32_32_FLOAT
                | format::K_32_32_32_32_FLOAT => (0..count)
                    .map(|k| {
                        let bits = fetched_words[k];
                        self.compute(op::BITCAST, float, &[bits])
                    })
                    .collect(),
                other => {
                    let Some((fields, half)) = packed_layout(other) else {
                        return Err(format!("vertex format {other}"));
                    };
                    let signed = fetch.vertex_signed();
                    let integer = fetch.vertex_integer();
                    let vec2 = self.m.vector(float, 2);
                    let mut unpacked_halves: [Option<Id>; 2] = [None; 2];
                    fields
                        .iter()
                        .map(|&(index, offset, bits)| {
                            let raw = fetched_words[index as usize];
                            if half {
                                // Two half floats per word, component 0 in the low half
                                let pair =
                                    *unpacked_halves[index as usize].get_or_insert_with(|| {
                                        self.glsl(vec2, glsl::UNPACK_HALF_2X16, &[raw])
                                    });
                                return self.component(pair, offset / 16);
                            }
                            let (at, count) = (
                                self.m.int_constant(offset as i32),
                                self.m.int_constant(bits as i32),
                            );
                            let value = if signed {
                                let raw = self.compute(op::BITCAST, int, &[raw]);
                                let field = if bits == 32 {
                                    raw
                                } else {
                                    self.compute(op::BIT_FIELD_S_EXTRACT, int, &[raw, at, count])
                                };
                                self.compute(op::CONVERT_S_TO_F, float, &[field])
                            } else {
                                let field = if bits == 32 {
                                    raw
                                } else {
                                    self.compute(op::BIT_FIELD_U_EXTRACT, uint, &[raw, at, count])
                                };
                                self.compute(op::CONVERT_U_TO_F, float, &[field])
                            };
                            let decoded = if integer {
                                value
                            } else {
                                // Normalized: signed to [-1, 1] by 2^(bits-1) - 1, unsigned to
                                // [0, 1] by 2^bits - 1
                                let range = if signed {
                                    ((1u64 << (bits - 1)) - 1) as f32
                                } else {
                                    ((1u64 << bits) - 1) as f32
                                };
                                let scale = self.fconst(1.0 / range);
                                let scaled = self.compute(op::F_MUL, float, &[value, scale]);
                                let (low, high) = (self.fconst(-1.0), self.fconst(1.0));
                                self.glsl(float, glsl::N_CLAMP, &[scaled, low, high])
                            };
                            if let Some((slot, stride)) = own {
                                self.fetched_fields.insert(
                                    decoded,
                                    crate::vertex_index_reach::FetchedField {
                                        slot,
                                        stride,
                                        word: fetch.vertex_offset() + index,
                                        bit: offset,
                                        bits,
                                        signed,
                                        integer,
                                    },
                                );
                            }
                            decoded
                        })
                        .collect()
                }
            };
            self.write_fetched(fetch, &components)?;
        }
        Ok(())
    }

    /// A texture sample, or with `weights` the bilinear weights of the sample (TEX_GET_WEIGHTS:
    /// fract(coordinate * size - 0.5) in x and y, 0 in z and w)
    /// TEX_GET_GRADIENTS: the screen-space derivatives of the source's first two components,
    /// (d/dx s, d/dy s, d/dx t, d/dy t). Forza Horizon 2's curve shader (ps 7d6239dc) takes
    /// the gradient of its implicit function f from x and y (`R0._xy_ = R0.www`) and divides
    /// f by its length, which fixes x and y; z and w by analogy (unconfirmed)
    fn gradients(&mut self, fetch: Fetch) -> Result<(), String> {
        if self.stage != Stage::Pixel {
            return Err("TEX_GET_GRADIENTS outside a pixel shader".into());
        }
        let reg = fetch.source_register();
        let swizzle = fetch.texture_source_swizzle();
        let (s, t) = (
            self.load_register_channel(reg, swizzle & 3),
            self.load_register_channel(reg, (swizzle >> 2) & 3),
        );
        let float = self.float;
        let components = [
            self.compute(op::DPDX, float, &[s]),
            self.compute(op::DPDY, float, &[s]),
            self.compute(op::DPDX, float, &[t]),
            self.compute(op::DPDY, float, &[t]),
        ];
        self.write_fetched(fetch, &components)
    }

    /// TEX_SET_TEX_LOD: the LOD later fetches with USE_REG_LOD sample at, from the first
    /// selected component of the source register (GoW's soft shadows set it before their
    /// samples inside a predicated clause, where no derivatives exist on the console either)
    fn set_texture_lod(&mut self, fetch: Fetch) -> Result<(), String> {
        let lod =
            self.load_register_channel(fetch.source_register(), fetch.texture_source_swizzle() & 3);
        self.store_texture_lod(lod);
        Ok(())
    }

    /// TEX_SET_GRADIENTS_H (`direction` 0) or _V (1): the selected x, y, z of the source
    /// register, the derivatives later fetches with USE_REG_GRADIENTS take for their LOD
    fn set_gradients(&mut self, fetch: Fetch, direction: usize) -> Result<(), String> {
        let (reg, swizzle) = (fetch.source_register(), fetch.texture_source_swizzle());
        let zero = self.fconst(0.0);
        let mut parts = [zero; 4];
        for (index, part) in parts.iter_mut().take(3).enumerate() {
            *part = self.load_register_channel(reg, (swizzle >> (2 * index)) & 3);
        }
        let vec4 = self.vec4;
        let gradients = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &parts);
        self.store_gradients(direction, gradients);
        Ok(())
    }

    /// The first `count` components of the gradients set for `direction`, as the sample's
    /// derivatives: in texels for unnormalized coordinates (`inv_size` scales them as it
    /// scales the coordinates), times `scale` when an added LOD moves the level (2^lod)
    fn register_gradient(
        &mut self,
        direction: usize,
        count: u32,
        inv_size: Option<Id>,
        scale: Option<Id>,
    ) -> Id {
        let gradients = self.load_gradients(direction);
        let fvec = self.m.vector(self.float, count);
        let mut operands = vec![gradients, gradients];
        operands.extend(0..count);
        let mut gradient = self.compute(op::VECTOR_SHUFFLE, fvec, &operands);
        if let Some(inv_size) = inv_size {
            gradient = self.compute(op::F_MUL, fvec, &[gradient, inv_size]);
        }
        if let Some(scale) = scale {
            gradient = self.compute(op::VECTOR_TIMES_SCALAR, fvec, &[gradient, scale]);
        }
        gradient
    }

    fn texture_fetch(&mut self, fetch: Fetch, query: TextureQuery) -> Result<(), String> {
        let vertex = self.stage == Stage::Vertex;
        let TexturePlan {
            texture,
            register_gradients,
            exact_sampler,
            limit,
        } = texture_plan(
            fetch,
            query,
            vertex,
            self.volumes,
            self.cubes,
            self.sampler_overrides,
            &mut self.notes,
        )?;
        let constant = texture.constant;
        let weights = query != TextureQuery::Texels;
        let [mag, min, _] = fetch.texture_filters();
        let unnormalized = fetch.texture_unnormalized();
        let (sampled_type, image) = match self.samplers.iter().find(|s| s.0 == texture) {
            Some(&(_, _, sampled, image)) => (sampled, image),
            None => {
                // Vertex shaders' textures after the pixel shader's (one set for both)
                let first = if vertex { VERTEX_TEXTURE_FIRST } else { 0 };
                if self.samplers.len() as u32 >= limit {
                    self.sampler_bindings_full = true;
                    return Err("too many shader texture bindings".into());
                }
                let binding = BINDING_FIRST_TEXTURE + first + self.samplers.len() as u32;
                let dimension = if self.volumes & (1 << constant) != 0 {
                    value::DIM_3D
                } else if self.cubes & (1 << constant) != 0 {
                    value::DIM_CUBE
                } else {
                    value::DIM_2D
                };
                let sampled = self.m.sampled_image(dimension, false);
                let pointer = self.m.pointer(value::STORAGE_UNIFORM_CONSTANT, sampled);
                let variable = self.m.global(pointer, value::STORAGE_UNIFORM_CONSTANT);
                self.m
                    .decorate(variable, value::DECORATION_DESCRIPTOR_SET, &[TEXTURE_SET]);
                self.m
                    .decorate(variable, value::DECORATION_BINDING, &[binding]);
                // Load the read-only UniformConstant sampler once in `entry`.
                let body = std::mem::replace(&mut self.body, std::mem::take(&mut self.entry));
                let image = self.compute(op::LOAD, sampled, &[variable]);
                self.entry = std::mem::replace(&mut self.body, body);
                self.samplers.push((texture, variable, sampled, image));
                (sampled, image)
            }
        };
        let reg = fetch.source_register();
        let swizzle = fetch.texture_source_swizzle();
        let (s, t) = (
            self.load_register_channel(reg, swizzle & 3),
            self.load_register_channel(reg, (swizzle >> 2) & 3),
        );
        let is_cube = self.cubes & (1 << constant) != 0;
        let cube_weights = is_cube && query == TextureQuery::Weights;
        let coordinates = if cube_weights {
            let one = self.fconst(1.0);
            let u = self.compute(op::F_SUB, self.float, &[s, one]);
            let v = self.compute(op::F_SUB, self.float, &[t, one]);
            let vec2 = self.m.vector(self.float, 2);
            self.compute(op::COMPOSITE_CONSTRUCT, vec2, &[u, v])
        } else if is_cube {
            let face = self.load_register_channel(reg, (swizzle >> 4) & 3);
            self.cube_direction(s, t, face)
        } else if self.volumes & (1 << constant) != 0 {
            let r = self.load_register_channel(reg, (swizzle >> 4) & 3);
            let vec3 = self.m.vector(self.float, 3);
            self.compute(op::COMPOSITE_CONSTRUCT, vec3, &[s, t, r])
        } else {
            let vec2 = self.m.vector(self.float, 2);
            self.compute(op::COMPOSITE_CONSTRUCT, vec2, &[s, t])
        };
        // Texel offsets (half texels) move the coordinates by offset / size: downsampling
        // and blur filters take their neighbours so (Gears of War's 16-sample downsample).
        // Unnormalized coordinates (in texels; Fable II's 32-bit float luminance reads) are
        // divided by the size, after the offset in texels
        let offsets = fetch.texture_offsets();
        let coordinates = if (offsets != [0; 3] || unnormalized) && (!is_cube || cube_weights) {
            let count = if self.volumes & (1 << constant) != 0 {
                3
            } else {
                2
            };
            let fvec = self.m.vector(self.float, count);
            let (_size, inv_size) = self.texture_size(sampled_type, image, count);
            let parts: Vec<Id> = offsets[..count as usize]
                .iter()
                .map(|&o| self.fconst(o as f32 / 2.0))
                .collect();
            let offset = self.m.constant_composite(fvec, &parts);
            if unnormalized {
                let moved = self.compute(op::F_ADD, fvec, &[coordinates, offset]);
                self.compute(op::F_MUL, fvec, &[moved, inv_size])
            } else {
                let delta = self.compute(op::F_MUL, fvec, &[offset, inv_size]);
                self.compute(op::F_ADD, fvec, &[coordinates, delta])
            }
        } else {
            coordinates
        };
        // Legacy point approximation when the descriptor slots cannot hold all samplers
        // or the fetch requires independent 3D slice filters.
        let coordinates =
            if !exact_sampler && mag == FILTER_POINT && min == FILTER_POINT && !is_cube && !weights
            {
                let count = if self.volumes & (1 << constant) != 0 {
                    3
                } else {
                    2
                };
                let fvec = self.m.vector(self.float, count);
                let (size, inv_size) = self.texture_size(sampled_type, image, count);
                let texels = self.compute(op::F_MUL, fvec, &[coordinates, size]);
                let floor = self.glsl(fvec, glsl::FLOOR, &[texels]);
                let halves: Vec<Id> = (0..count).map(|_| self.fconst(0.5)).collect();
                let half = self.m.constant_composite(fvec, &halves);
                let centre = self.compute(op::F_ADD, fvec, &[floor, half]);
                self.compute(op::F_MUL, fvec, &[centre, inv_size])
            } else {
                coordinates
            };
        let vec4 = self.vec4;
        if query == TextureQuery::ComputedLod {
            // OpImageQueryLod: (the level accessed, the LOD computed relative to the base);
            // the computed one
            self.m.enable_image_query();
            let vec2 = self.m.vector(self.float, 2);
            let lod = self.compute(op::IMAGE_QUERY_LOD, vec2, &[image, coordinates]);
            let computed = self.component(lod, 1);
            return self.write_fetched(fetch, &[computed]);
        }
        if weights {
            let count = if self.volumes & (1 << constant) != 0 {
                3
            } else {
                2
            };
            let fvec = self.m.vector(self.float, count);
            let (size, _) = self.texture_size(sampled_type, image, count);
            let texels = self.compute(op::F_MUL, fvec, &[coordinates, size]);
            let halves: Vec<Id> = (0..count).map(|_| self.fconst(0.5)).collect();
            let half = self.m.constant_composite(fvec, &halves);
            let centred = self.compute(op::F_SUB, fvec, &[texels, half]);
            let fraction = self.glsl(fvec, glsl::FRACT, &[centred]);
            let zero = self.fconst(0.0);
            let components: Vec<Id> = (0..4)
                .map(|i| {
                    if i < count {
                        self.component(fraction, i)
                    } else {
                        zero
                    }
                })
                .collect();
            return self.write_fetched(fetch, &components);
        }
        // The LOD is the sum of its enabled parts (`instr_fetch_tex_t`): the one computed from
        // the coordinates' derivatives (USE_COMP_LOD; pixel shaders only, vertex shaders have
        // no derivatives: Fable II's vertex textures read the top level), the register's
        // (USE_REG_LOD, set by TEX_SET_TEX_LOD) and the instruction's LOD_BIAS. The shader
        // compiler's output shows the sum: Forza Horizon 2 samples with both the computed and
        // the register LOD where the register holds a literal constant (ps 1920a01a: a
        // tex2Dbias), and with the register alone for explicit levels (ps 0b2292ca).
        let register = fetch.texture_register_lod() && !ignore_register_lod();
        let computed = fetch.texture_computed_lod() && !vertex;
        let float = self.float;
        let mut added = register.then(|| self.load_texture_lod());
        if fetch.texture_lod_bias() != 0 {
            // Units assumed: 4 fraction bits, as D3D9's sampler bias range of +-4 would fit
            // 7 signed bits; the references name the field without its radix
            self.note("texture fetch LOD_BIAS: 1/16 level units assumed");
            let bias = self.fconst(fetch.texture_lod_bias() as f32 / 16.0);
            added = Some(match added {
                Some(lod) => self.compute(op::F_ADD, float, &[lod, bias]),
                None => bias,
            });
        }
        let shader_gain = self.sampler_lod_bias_limit.map(|limit| {
            let (gain, bias) = self.texture_gain_and_lod_bias(constant, limit);
            // Vulkan adds sampler bias to implicit Bias before the combined clamp.
            // An explicit Lod has no Bias operand, so add the clamped sampler bias to Lod.
            added = Some(match added {
                Some(lod) => self.compute(op::F_ADD, float, &[lod, bias]),
                None => bias,
            });
            gain
        });
        let texel = if register_gradients {
            // Explicit derivatives have no bias operand: an added LOD scales them by 2^lod,
            // which moves the computed LOD by exactly that much
            let count = if self.volumes & (1 << constant) != 0 {
                3
            } else {
                2
            };
            let inv_size = unnormalized.then(|| self.texture_size(sampled_type, image, count).1);
            let scale = added.map(|lod| self.glsl(float, glsl::EXP2, &[lod]));
            let horizontal = self.register_gradient(0, count, inv_size, scale);
            let vertical = self.register_gradient(1, count, inv_size, scale);
            self.compute(
                op::IMAGE_SAMPLE_EXPLICIT_LOD,
                vec4,
                &[
                    image,
                    coordinates,
                    value::IMAGE_OPERANDS_GRAD,
                    horizontal,
                    vertical,
                ],
            )
        } else if computed {
            // Under a predicate or jump: all lanes still sample (`when_active`), so the
            // derivatives are defined (with FREY_PREDICATE_BRANCHES they are not)
            if self.active.is_some() {
                self.note("implicit-LOD sample under a predicate: taken by every lane (lane mask)");
            }
            match added {
                Some(bias) => self.compute(
                    op::IMAGE_SAMPLE_IMPLICIT_LOD,
                    vec4,
                    &[image, coordinates, value::IMAGE_OPERANDS_BIAS, bias],
                ),
                None => self.compute(op::IMAGE_SAMPLE_IMPLICIT_LOD, vec4, &[image, coordinates]),
            }
        } else {
            let lod = added.unwrap_or_else(|| self.fconst(0.0));
            self.compute(
                op::IMAGE_SAMPLE_EXPLICIT_LOD,
                vec4,
                &[image, coordinates, value::IMAGE_OPERANDS_LOD, lod],
            )
        };
        // SQ_TEX_3 EXP_ADJUST applies to sampled values, in both stages, before this
        // instruction's destination selects. Descriptor-injected 0 and 1 have identity
        // gains, preserving the swizzle applied by the texture binding paths.
        // TEX_GET_WEIGHTS returned above: coordinate weights are not sampled texels.
        let gain = shader_gain
            .unwrap_or_else(|| self.load_uniform_cached(self.texture_uniform_index(constant)));
        let texel = self.compute(op::F_MUL, vec4, &[texel, gain]);
        // Fast path: identity destination swizzle [0, 1, 2, 3] avoids 4x extract + construct.
        if fetch.dest_swizzle() == 0o3210 {
            return self.write(fetch.dest_register(), 0xF, false, texel);
        }
        // Extract only referenced channels. component() caches them for this block.
        self.write_swizzled(fetch, |builder, select| builder.component(texel, select))
    }

    /// The top level's size of the sampled image `image` (entry-loaded, of type `sampled_type`)
    /// in its first `count` components as floats: queried once in `entry`, which dominates
    /// every fetch (a shadow filter's 24 offset fetches of one map queried it 24 times)
    fn texture_size(&mut self, sampled_type: Id, image: Id, count: u32) -> (Id, Id) {
        if let Some(&pair) = self.texture_sizes.get(&(image, count)) {
            return pair;
        }
        self.m.enable_image_query();
        let body = std::mem::replace(&mut self.body, std::mem::take(&mut self.entry));
        let image_type = self.m.image_of(sampled_type);
        let plain = self.compute(op::IMAGE, image_type, &[image]);
        let (int, float) = (self.int, self.float);
        let ivec = self.m.vector(int, count);
        let fvec = self.m.vector(float, count);
        let lod = self.m.int_constant(0);
        let size = self.compute(op::IMAGE_QUERY_SIZE_LOD, ivec, &[plain, lod]);
        let size = self.compute(op::CONVERT_S_TO_F, fvec, &[size]);
        let ones: Vec<Id> = (0..count).map(|_| self.fconst(1.0)).collect();
        let one = self.m.constant_composite(fvec, &ones);
        let inv_size = self.compute(op::F_DIV, fvec, &[one, size]);
        self.entry = std::mem::replace(&mut self.body, body);
        self.texture_sizes.insert((image, count), (size, inv_size));
        (size, inv_size)
    }

    /// The direction a cube fetch's (s, t, face) stands for. After CUBEv, shaders scale the
    /// face coordinates by 1 / |2 * major axis| and add 1.5 (NFS MW ps 55b8a730), so s and t
    /// lie in [1, 2]; faces follow CUBEv's ids with the usual cube map orientation (+X: sc =
    /// -z, tc = -y, ...), which Vulkan's cube sampling shares.
    fn cube_direction(&mut self, s: Id, t: Id, face: Id) -> Id {
        let float = self.float;
        let (centre, two) = (self.fconst(1.5), self.fconst(2.0));
        let unit = |builder: &mut Self, v: Id| {
            let centred = builder.compute(op::F_SUB, float, &[v, centre]);
            builder.compute(op::F_MUL, float, &[centred, two])
        };
        let (sc, tc) = (unit(self, s), unit(self, t));
        let negate = |builder: &mut Self, v: Id| builder.compute(op::F_NEGATE, float, &[v]);
        let (nsc, ntc) = (negate(self, sc), negate(self, tc));
        let (one, minus_one) = (self.fconst(1.0), self.fconst(-1.0));
        // Per face id 0..5: (x, y, z)
        let directions = [
            [one, ntc, nsc],
            [minus_one, ntc, sc],
            [sc, one, tc],
            [sc, minus_one, ntc],
            [sc, ntc, one],
            [nsc, ntc, minus_one],
        ];
        let rounded = self.glsl(float, glsl::ROUND_EVEN, &[face]);
        let boolean = self.boolean;
        let mut axes = directions[0];
        for (id, direction) in directions.iter().enumerate().skip(1) {
            let id_value = self.fconst(id as f32);
            let is_face = self.compute(op::F_ORD_EQUAL, boolean, &[rounded, id_value]);
            for axis in 0..3 {
                axes[axis] =
                    self.compute(op::SELECT, float, &[is_face, direction[axis], axes[axis]]);
            }
        }
        let vec3 = self.m.vector(float, 3);
        self.compute(op::COMPOSITE_CONSTRUCT, vec3, &axes)
    }
}
