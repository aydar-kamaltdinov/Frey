// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Fetch planning shared by the interface inspector and SPIR-V emitter.
//! Both must assign the same slots in instruction order, including sampler overrides.
//! Field meanings and format sources are documented in the parent shader module.

use super::*;

/// Texture fetch instruction filter: point sampling (`Fetch::texture_filters`)
const FILTER_POINT: u32 = 0;
/// A fetch instruction's filter field that leaves the fetch constant's filter in force
/// (`instr_tex_filter_t` TEX_FILTER_USE_FETCH_CONST), and the same for its anisotropy
/// (`instr_aniso_filter_t` ANISO_FILTER_USE_FETCH_CONST)
const FILTER_FROM_CONSTANT: u32 = 3;
const ANISOTROPY_FROM_CONSTANT: u32 = 7;
const FILTER_RESERVED: u32 = 2;
const ANISOTROPY_RESERVED: u32 = 6;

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

#[derive(Clone, Copy)]
pub(super) struct SampledTexture {
    sampled_type: Id,
    image: Id,
    /// Size components. Cube maps use a 3D direction but have a 2D extent.
    count: u32,
    is_cube: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextureOp {
    Weights,
    ComputedLod,
    Sample(LodSource),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LodSource {
    Explicit,
    Implicit,
    RegisterGradients,
}

impl LodSource {
    fn decode(fetch: Fetch, stage: Stage) -> Self {
        // USE_REG_GRADIENTS replaces derivatives only when USE_COMP_LOD is set.
        if !fetch.texture_computed_lod() {
            return Self::Explicit;
        }
        if fetch.texture_register_gradients() {
            return Self::RegisterGradients;
        }
        match stage {
            Stage::Pixel => Self::Implicit,
            Stage::Vertex => Self::Explicit,
        }
    }
}

impl TextureOp {
    fn decode(fetch: Fetch, stage: Stage) -> Result<Self, String> {
        match fetch.opcode() {
            FETCH_GET_WEIGHTS => Ok(Self::Weights),
            FETCH_GET_COMPUTED_LOD if stage == Stage::Pixel => Ok(Self::ComputedLod),
            FETCH_GET_COMPUTED_LOD => Err("TEX_GET_COMP_TEX_LOD outside a pixel shader".into()),
            FETCH_TEXTURE => Ok(Self::Sample(LodSource::decode(fetch, stage))),
            other => Err(format!("fetch opcode {other}")),
        }
    }
}

pub(super) struct TexturePlan {
    slot: usize,
    volume: bool,
    cube: bool,
    operation: TextureOp,
    snap_to_center: bool,
}

impl ShaderUsage {
    pub(super) fn texture_plan(
        &mut self,
        fetch: Fetch,
        stage: Stage,
        masked: bool,
        volumes: u32,
        cubes: u32,
    ) -> Result<TexturePlan, String> {
        let notes = &mut self.notes;
        let operation = TextureOp::decode(fetch, stage)?;
        questions::texture_fetch(fetch, |question| note_once(notes, question));
        let constant = fetch.texture_constant();
        let cube = cubes & (1 << constant) != 0;
        let volume = volumes & (1 << constant) != 0;
        if cube && operation == TextureOp::Sample(LodSource::RegisterGradients) {
            return Err("register gradients for a cube texture".into());
        }
        if stage == Stage::Vertex && (cube || volume) {
            return Err("cube or 3D texture fetch in a vertex shader".into());
        }
        if cube && fetch.texture_unnormalized() {
            return Err("unnormalized cube texture coordinates".into());
        }

        // Vulkan does not filter volume slices separately from the other coordinates.
        let overrides = self.sampler_mode == SamplerMode::Instruction;
        let exact = overrides && !volume;
        let samples = matches!(operation, TextureOp::Sample(_));
        if samples {
            note_sampling_options(fetch, exact, notes);
        }
        if masked && operation == TextureOp::Sample(LodSource::Implicit) {
            note_once(
                notes,
                "implicit-LOD sample under a predicate: taken by every lane (lane mask)",
            );
        }
        let sampler = if samples && exact {
            SamplerOverride::from_fetch(fetch)
        } else {
            SamplerOverride::default()
        };
        // Approximate point sampling only when the sampler cannot represent the fetch.
        let point = matches!(fetch.texture_filters(), [FILTER_POINT, FILTER_POINT, _]);
        let snap_to_center = samples && !exact && !cube && point;
        let slot = self.bind_texture(stage, TextureBinding { constant, sampler })?;
        Ok(TexturePlan {
            slot,
            volume,
            cube,
            operation,
            snap_to_center,
        })
    }

    fn bind_texture(&mut self, stage: Stage, binding: TextureBinding) -> Result<usize, String> {
        if let Some(slot) = self.bindings.iter().position(|&b| b == binding) {
            return Ok(slot);
        }
        let limit = match stage {
            Stage::Vertex => VERTEX_TEXTURES,
            Stage::Pixel => PIXEL_TEXTURES,
        };
        let slot = self.bindings.len();
        if slot >= limit as usize {
            self.bindings_full = true;
            return Err("too many shader texture bindings".into());
        }
        self.bindings.push(binding);
        Ok(slot)
    }
}

fn note_sampling_options(fetch: Fetch, exact_sampler: bool, notes: &mut Vec<&'static str>) {
    let [mag, min, mip] = fetch.texture_filters();
    if mag == FILTER_RESERVED || min == FILTER_RESERVED {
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
    if anisotropy == ANISOTROPY_RESERVED
        || (!exact_sampler && anisotropy != ANISOTROPY_FROM_CONSTANT)
    {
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
    if fetch.texture_lod_bias() != 0 {
        note_once(notes, "texture fetch LOD_BIAS: 1/16 level units assumed");
    }
}

impl Builder {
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
                    self.branch_merging(active, |builder| builder.vertex_fetch_batch(&[fetch.0]))
                }
                None => self.vertex_fetch_batch(&[fetch.0]),
            },
            FETCH_SET_GRADIENTS_HORIZONTAL => self.set_gradients(fetch, StateRegister::GradientH),
            FETCH_SET_GRADIENTS_VERTICAL => self.set_gradients(fetch, StateRegister::GradientV),
            FETCH_GET_GRADIENTS => self.gradients(fetch),
            _ => self.texture_fetch(fetch),
        }
    }

    /// Writes fetched `components` (up to 4 floats, missing as 0, 0, 0, 1) through the
    /// destination swizzle.
    pub(super) fn write_fetched(&mut self, fetch: Fetch, components: &[Id]) -> Result<(), String> {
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
        for (channel, select) in fetch.dest_channels().into_iter().enumerate() {
            values[channel] = match select {
                0..=3 => component(self, select),
                SELECT_ZERO | SELECT_KEEP => self.fconst(0.0),
                SELECT_ONE => self.fconst(1.0),
                other => return Err(format!("fetch destination select {other}")),
            };
            if select != SELECT_KEEP {
                mask |= 1 << channel;
            }
        }
        let dest = fetch.dest_register();
        if self.ssa_registers() {
            for channel in 0..4 {
                if mask & (1 << channel) != 0 {
                    self.write_channel(dest, channel, values[channel as usize]);
                }
            }
            return Ok(());
        }
        if mask.is_power_of_two() {
            return self.write_scalar(dest, mask, false, values[mask.trailing_zeros() as usize]);
        }
        let vector = self.vector_from_channels(values);
        self.write(dest, mask, false, vector)
    }

    /// TEX_GET_GRADIENTS: the screen-space derivatives of the source's first two components,
    /// (d/dx s, d/dy s, d/dx t, d/dy t). Forza Horizon 2's curve shader (ps 7d6239dc) takes
    /// the gradient of its implicit function f from x and y (`R0._xy_ = R0.www`) and divides
    /// f by its length, which fixes x and y; z and w by analogy (unconfirmed)
    fn gradients(&mut self, fetch: Fetch) -> Result<(), String> {
        if self.stage != Stage::Pixel {
            return Err("TEX_GET_GRADIENTS outside a pixel shader".into());
        }
        let reg = fetch.source_register();
        let [x, y, _] = fetch.texture_source_channels();
        let s = self.load_register_channel(reg, x);
        let t = self.load_register_channel(reg, y);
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
            self.load_register_channel(fetch.source_register(), fetch.texture_source_channels()[0]);
        self.store_state(StateRegister::TextureLod, lod);
        Ok(())
    }

    /// TEX_SET_GRADIENTS_H or _V: the selected x, y, z of the source
    /// register, the derivatives later fetches with USE_REG_GRADIENTS take for their LOD
    fn set_gradients(&mut self, fetch: Fetch, direction: StateRegister) -> Result<(), String> {
        let reg = fetch.source_register();
        let zero = self.fconst(0.0);
        let [s, t, r] = fetch
            .texture_source_channels()
            .map(|lane| self.load_register_channel(reg, lane));
        let parts = [s, t, r, zero];
        let vec4 = self.vec4;
        let gradients = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &parts);
        self.store_state(direction, gradients);
        Ok(())
    }

    /// The first `count` components of the gradients set for `direction`, as the sample's
    /// derivatives: in texels for unnormalized coordinates (`inv_size` scales them as it
    /// scales the coordinates), times `scale` when an added LOD moves the level (2^lod)
    fn register_gradient(
        &mut self,
        direction: StateRegister,
        count: u32,
        inv_size: Option<Id>,
        scale: Option<Id>,
    ) -> Id {
        let gradients = self.load_state(direction);
        let fvec = self.m.vector(self.float, count);
        let operands = [gradients, gradients, 0, 1, 2, 3];
        let mut gradient = self.compute(op::VECTOR_SHUFFLE, fvec, &operands[..2 + count as usize]);
        if let Some(inv_size) = inv_size {
            gradient = self.compute(op::F_MUL, fvec, &[gradient, inv_size]);
        }
        if let Some(scale) = scale {
            gradient = self.compute(op::VECTOR_TIMES_SCALAR, fvec, &[gradient, scale]);
        }
        gradient
    }

    fn sampled_image(&mut self, plan: &TexturePlan) -> SampledTexture {
        if let Some(&image) = self.sampled_images.get(plan.slot) {
            return image;
        }
        debug_assert_eq!(plan.slot, self.sampled_images.len());
        // Vertex shaders' textures after the pixel shader's (one set for both)
        let first = if self.stage == Stage::Vertex {
            VERTEX_TEXTURE_FIRST
        } else {
            0
        };
        let binding = BINDING_FIRST_TEXTURE + first + plan.slot as u32;
        let (volume, is_cube) = (plan.volume, plan.cube);
        let dimension = if volume {
            value::DIM_3D
        } else if is_cube {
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
        let image = self.in_entry(|b| b.compute(op::LOAD, sampled, &[variable]));
        let source = SampledTexture {
            sampled_type: sampled,
            image,
            count: if volume { 3 } else { 2 },
            is_cube,
        };
        self.sampled_images.push(source);
        source
    }

    fn texture_coordinates(
        &mut self,
        fetch: Fetch,
        plan: &TexturePlan,
        source: SampledTexture,
    ) -> Id {
        let SampledTexture { count, is_cube, .. } = source;
        let reg = fetch.source_register();
        let [x, y, z] = fetch.texture_source_channels();
        let s = self.load_register_channel(reg, x);
        let t = self.load_register_channel(reg, y);

        // A cube sample uses a direction. Weights use the 2D coordinates on its face.
        if is_cube && plan.operation != TextureOp::Weights {
            let face = self.load_register_channel(reg, z);
            return self.cube_direction(s, t, face);
        }
        let coordinates = if is_cube {
            let one = self.fconst(1.0);
            let u = self.compute(op::F_SUB, self.float, &[s, one]);
            let v = self.compute(op::F_SUB, self.float, &[t, one]);
            let vec2 = self.m.vector(self.float, 2);
            self.compute(op::COMPOSITE_CONSTRUCT, vec2, &[u, v])
        } else if count == 3 {
            let r = self.load_register_channel(reg, z);
            let vec3 = self.m.vector(self.float, 3);
            self.compute(op::COMPOSITE_CONSTRUCT, vec3, &[s, t, r])
        } else {
            let vec2 = self.m.vector(self.float, 2);
            self.compute(op::COMPOSITE_CONSTRUCT, vec2, &[s, t])
        };
        let coordinates = self.offset_coordinates(fetch, source, coordinates);
        if !plan.snap_to_center {
            return coordinates;
        }
        let fvec = self.m.vector(self.float, count);
        let (size, inv_size) = self.texture_size(source);
        let texels = self.compute(op::F_MUL, fvec, &[coordinates, size]);
        let floor = self.glsl(fvec, glsl::FLOOR, &[texels]);
        let half = self.float_vector_constant(fvec, count, 0.5);
        let centre = self.compute(op::F_ADD, fvec, &[floor, half]);
        self.compute(op::F_MUL, fvec, &[centre, inv_size])
    }

    /// Offsets are in half texels. For unnormalized coordinates, apply the
    /// offset before dividing by the extent. Otherwise scale only the offset.
    fn offset_coordinates(&mut self, fetch: Fetch, source: SampledTexture, coordinates: Id) -> Id {
        let offsets = fetch.texture_offsets();
        let unnormalized = fetch.texture_unnormalized();
        if offsets == [0; 3] && !unnormalized {
            return coordinates;
        }
        let count = source.count;
        let fvec = self.m.vector(self.float, count);
        let (_, inv_size) = self.texture_size(source);
        let mut parts = [0; 3];
        let parts = &mut parts[..count as usize];
        for (part, offset) in parts.iter_mut().zip(offsets) {
            *part = self.fconst(offset as f32 / 2.0);
        }
        let offset = self.m.constant_composite(fvec, parts);
        if unnormalized {
            let moved = self.compute(op::F_ADD, fvec, &[coordinates, offset]);
            self.compute(op::F_MUL, fvec, &[moved, inv_size])
        } else {
            let delta = self.compute(op::F_MUL, fvec, &[offset, inv_size]);
            self.compute(op::F_ADD, fvec, &[coordinates, delta])
        }
    }

    /// TEX_GET_WEIGHTS returns fract(coordinate * size - 0.5) on each sampled axis.
    fn write_texture_weights(
        &mut self,
        fetch: Fetch,
        source: SampledTexture,
        coordinates: Id,
    ) -> Result<(), String> {
        let count = source.count;
        let fvec = self.m.vector(self.float, count);
        let (size, _) = self.texture_size(source);
        let texels = self.compute(op::F_MUL, fvec, &[coordinates, size]);
        let half = self.float_vector_constant(fvec, count, 0.5);
        let centred = self.compute(op::F_SUB, fvec, &[texels, half]);
        let fraction = self.glsl(fvec, glsl::FRACT, &[centred]);
        let zero = self.fconst(0.0);
        let mut components = [zero; 4];
        for i in 0..count {
            components[i as usize] = self.component(fraction, i);
        }
        self.write_fetched(fetch, &components)
    }

    fn float_vector_constant(&mut self, ty: Id, count: u32, value: f32) -> Id {
        let scalar = self.fconst(value);
        self.m
            .constant_composite(ty, &[scalar; 4][..count as usize])
    }

    fn texture_fetch(&mut self, fetch: Fetch) -> Result<(), String> {
        let plan = self.usage.texture_plan(
            fetch,
            self.stage,
            self.active.is_some(),
            self.volumes,
            self.cubes,
        )?;
        let source = self.sampled_image(&plan);
        let coordinates = self.texture_coordinates(fetch, &plan, source);
        match plan.operation {
            TextureOp::Weights => self.write_texture_weights(fetch, source, coordinates),
            TextureOp::ComputedLod => {
                // OpImageQueryLod returns the accessed level and the computed level.
                self.m.enable_image_query();
                let vec2 = self.m.vector(self.float, 2);
                let lod = self.compute(op::IMAGE_QUERY_LOD, vec2, &[source.image, coordinates]);
                let computed = self.component(lod, 1);
                self.write_fetched(fetch, &[computed])
            }
            TextureOp::Sample(lod) => {
                let (added, gain) = self.texture_adjustments(fetch);
                let texel = self.sample_texel(fetch, source, coordinates, lod, added);
                self.write_texel(fetch, texel, gain)
            }
        }
    }

    /// The register LOD and instruction bias add to the selected level. Forza Horizon 2
    /// uses both register and computed LOD for tex2Dbias, and the register alone for
    /// explicit levels. Some devices also supply gain and sampler bias in one uniform.
    fn texture_adjustments(&mut self, fetch: Fetch) -> (Option<Id>, Option<Id>) {
        let register = fetch.texture_register_lod() && !ignore_register_lod();
        let mut added = register.then(|| self.load_state(StateRegister::TextureLod));
        let bias = fetch.texture_lod_bias();
        if bias != 0 {
            let bias = self.fconst(bias as f32 / 16.0);
            added = Some(self.add_lod_bias(added, bias));
        }
        let Some(limit) = self.sampler_lod_bias_limit else {
            return (added, None);
        };
        let (gain, bias) = self.texture_gain_and_lod_bias(fetch.texture_constant(), limit);
        (Some(self.add_lod_bias(added, bias)), Some(gain))
    }

    fn add_lod_bias(&mut self, level: Option<Id>, bias: Id) -> Id {
        match level {
            Some(lod) => self.compute(op::F_ADD, self.float, &[lod, bias]),
            None => bias,
        }
    }

    fn sample_texel(
        &mut self,
        fetch: Fetch,
        source: SampledTexture,
        coordinates: Id,
        lod: LodSource,
        added: Option<Id>,
    ) -> Id {
        let SampledTexture { image, count, .. } = source;
        let vec4 = self.vec4;
        match lod {
            LodSource::RegisterGradients => {
                // Explicit derivatives have no bias operand: an added LOD scales them by 2^lod,
                // which moves the computed LOD by exactly that much
                let inv_size = fetch
                    .texture_unnormalized()
                    .then(|| self.texture_size(source).1);
                let scale = added.map(|lod| self.glsl(self.float, glsl::EXP2, &[lod]));
                let horizontal =
                    self.register_gradient(StateRegister::GradientH, count, inv_size, scale);
                let vertical =
                    self.register_gradient(StateRegister::GradientV, count, inv_size, scale);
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
            }
            LodSource::Implicit => match added {
                Some(bias) => self.compute(
                    op::IMAGE_SAMPLE_IMPLICIT_LOD,
                    vec4,
                    &[image, coordinates, value::IMAGE_OPERANDS_BIAS, bias],
                ),
                None => self.compute(op::IMAGE_SAMPLE_IMPLICIT_LOD, vec4, &[image, coordinates]),
            },
            LodSource::Explicit => {
                let lod = added.unwrap_or_else(|| self.fconst(0.0));
                self.compute(
                    op::IMAGE_SAMPLE_EXPLICIT_LOD,
                    vec4,
                    &[image, coordinates, value::IMAGE_OPERANDS_LOD, lod],
                )
            }
        }
    }

    /// SQ_TEX_3 EXP_ADJUST precedes the destination swizzle. The descriptor supplies
    /// identity gain for its injected zeros and ones.
    fn write_texel(
        &mut self,
        fetch: Fetch,
        texel: Id,
        shader_gain: Option<Id>,
    ) -> Result<(), String> {
        let gain = shader_gain.unwrap_or_else(|| self.load_texture_gain(fetch.texture_constant()));
        let texel = self.compute(op::F_MUL, self.vec4, &[texel, gain]);
        // Fast path: identity destination swizzle [0, 1, 2, 3] avoids 4x extract + construct.
        if fetch.dest_channels() == [0, 1, 2, 3] {
            return self.write(fetch.dest_register(), 0xF, false, texel);
        }
        // Extract only referenced channels. component() caches them for this block.
        self.write_swizzled(fetch, |builder, select| builder.component(texel, select))
    }

    /// The sampled image's top-level extent and reciprocal as floats, queried once in `entry`, which dominates
    /// every fetch (a shadow filter's 24 offset fetches of one map queried it 24 times)
    fn texture_size(&mut self, source: SampledTexture) -> (Id, Id) {
        let SampledTexture {
            sampled_type,
            image,
            count,
            ..
        } = source;
        if let Some(&pair) = self.texture_sizes.get(&(image, count)) {
            return pair;
        }
        self.m.enable_image_query();
        let (size, inv_size) = self.in_entry(|b| {
            let image_type = b.m.image_of(sampled_type);
            let plain = b.compute(op::IMAGE, image_type, &[image]);
            let (int, float) = (b.int, b.float);
            let ivec = b.m.vector(int, count);
            let fvec = b.m.vector(float, count);
            let lod = b.m.int_constant(0);
            let size = b.compute(op::IMAGE_QUERY_SIZE_LOD, ivec, &[plain, lod]);
            let size = b.compute(op::CONVERT_S_TO_F, fvec, &[size]);
            let one = b.float_vector_constant(fvec, count, 1.0);
            let inv_size = b.compute(op::F_DIV, fvec, &[one, size]);
            (size, inv_size)
        });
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
