// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! SPIR-V stage declarations, export targets, and the entry point interface.

use frey_gpu::shader::disasm::Stage;

use crate::spirv::{value, Id};

use super::{
    Builder, BINDING_VERTEX_CACHE, BINDING_VERTICES, COLOR_TARGETS, EXPORT_DEPTH,
    EXPORT_POINT_SIZE, EXPORT_POSITION, INTERPOLANTS, PARAM_GEN_POINT_COORD, PATCH_HARDWARE,
    PATCH_QUAD, POSITION_CAPTURE_BUFFER, POSITION_CAPTURE_STRIDE,
};

#[derive(Clone, Copy)]
pub(super) struct ParamGenInputs {
    pub(super) position: Id,
    pub(super) facing: Id,
    pub(super) point: Option<Id>,
}

#[derive(Default)]
pub(super) struct StageInterface {
    pub(super) position: Id,
    pub(super) point_size: Id,
    pub(super) vertex_index: Id,
    /// Hardware tessellation inputs: a vec3 coordinate and a per-patch uint.
    pub(super) tess_coord: Id,
    pub(super) patch_cell: Id,
    pub(super) clip_distance: Option<Id>,
    pub(super) frag_depth: Option<Id>,
    /// gl_FragCoord, declared when first needed (one variable a built-in).
    frag_coord: Option<Id>,
    /// Rasterizer inputs declared before the entry point if PARAM_GEN uses them.
    pub(super) param_gen_inputs: Option<ParamGenInputs>,
    /// Pixel inputs by location.
    pub(super) inputs: Vec<(u32, Id)>,
    /// Vertex interpolants or pixel colors, declared lazily on first write.
    pub(super) outputs: Vec<Option<Id>>,
    /// SPIR-V 1.0 lists only input and output variables in the entry point interface.
    variables: Vec<Id>,
}

impl StageInterface {
    pub(super) fn record_variable(&mut self, variable: Id) {
        self.variables.push(variable);
    }
}

impl Builder {
    /// The vertex stage's trace, vertex word buffers and push constants (also as compute)
    fn declare_vertex_buffers_and_push(&mut self) {
        let input = self.m.pointer(value::STORAGE_INPUT, self.vec4);
        self.declare_trace(input);

        let block = self.declare_vertex_words();
        self.declare_vertex_cache(block);
        self.declare_push();
    }

    /// The buffer and push constants a memory export writes through. A vertex shader always
    /// has them; a pixel shader gets them with its first export.
    pub(super) fn declare_export_buffers(&mut self) {
        if self.push != 0 {
            return;
        }
        self.declare_vertex_words();
        self.declare_push();
    }

    /// The upload buffer's words; returns the block type.
    fn declare_vertex_words(&mut self) -> Id {
        // Vertex words: buffer block { uint words[] } (SPIR-V 1.0 storage buffer)
        let runtime = self.m.runtime_array(self.uint);
        self.m
            .decorate(runtime, value::DECORATION_ARRAY_STRIDE, &[4]);
        let block = self.m.structure(&[runtime]);
        self.m.decorate(block, value::DECORATION_BUFFER_BLOCK, &[]);
        self.m
            .member_decorate(block, 0, value::DECORATION_OFFSET, &[0]);
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, block);
        self.vertices = self.m.global(pointer, value::STORAGE_UNIFORM);
        self.m
            .decorate(self.vertices, value::DECORATION_DESCRIPTOR_SET, &[0]);
        self.m.decorate(
            self.vertices,
            value::DECORATION_BINDING,
            &[BINDING_VERTICES],
        );
        block
    }

    fn declare_vertex_cache(&mut self, block: Id) {
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, block);
        let cache_pointer = if self.indexed_vertex_buffers {
            self.m.enable_storage_buffer_array_indexing();
            let buffers = self.m.array(block, 2);
            self.m.pointer(value::STORAGE_UNIFORM, buffers)
        } else {
            pointer
        };
        self.vertex_cache = self.m.global(cache_pointer, value::STORAGE_UNIFORM);
        self.m
            .decorate(self.vertex_cache, value::DECORATION_DESCRIPTOR_SET, &[0]);
        self.m.decorate(
            self.vertex_cache,
            value::DECORATION_BINDING,
            &[BINDING_VERTEX_CACHE],
        );
    }

    fn declare_push(&mut self) {
        let vec4 = self.vec4;
        // Push constants (128 bytes): xy, zt, slots[2], point, program/round_mode, vport, su_vtx
        let uvec4 = self.m.vector(self.uint, 4);
        let slots = self.m.array(uvec4, 2);
        self.m
            .decorate(slots, value::DECORATION_ARRAY_STRIDE, &[16]);
        let push = self
            .m
            .structure(&[vec4, vec4, slots, vec4, uvec4, vec4, vec4]);
        self.m.decorate(push, value::DECORATION_BLOCK, &[]);
        let members: &[(u32, u32)] = &[
            (0, 0),
            (1, 16),
            (2, 32),
            (3, 64),
            (4, 80),
            (5, 96),
            (6, 112),
        ];
        for &(member, offset) in members {
            self.m
                .member_decorate(push, member, value::DECORATION_OFFSET, &[offset]);
        }
        let pointer = self.m.pointer(value::STORAGE_PUSH_CONSTANT, push);
        self.push = self.m.global(pointer, value::STORAGE_PUSH_CONSTANT);
    }

    /// The vertex shader is a hardware tessellated patch's evaluation stage
    pub(super) fn tessellated(&self) -> bool {
        self.stage == Stage::Vertex
            && self.patch & PATCH_QUAD != 0
            && self.patch & PATCH_HARDWARE != 0
    }

    pub(super) fn declare_interface(&mut self, interpolants: u32, clip_unbiased_depth: bool) {
        let vec4 = self.vec4;
        let output = self.m.pointer(value::STORAGE_OUTPUT, vec4);
        match self.stage {
            Stage::Vertex => {
                self.stage_interface.position = self.m.global(output, value::STORAGE_OUTPUT);
                self.m.decorate(
                    self.stage_interface.position,
                    value::DECORATION_BUILT_IN,
                    &[value::BUILT_IN_POSITION],
                );
                // Multipass rendering (NFS MW's car: body, livery, reflections) tests depth
                // EQUAL against earlier passes drawn with other vertex shaders: the same
                // position math must give the same bits, as on the console
                self.m.decorate(
                    self.stage_interface.position,
                    value::DECORATION_INVARIANT,
                    &[],
                );
                if self.capture_position {
                    self.m.decorate(
                        self.stage_interface.position,
                        value::DECORATION_XFB_BUFFER,
                        &[POSITION_CAPTURE_BUFFER],
                    );
                    self.m.decorate(
                        self.stage_interface.position,
                        value::DECORATION_XFB_STRIDE,
                        &[POSITION_CAPTURE_STRIDE],
                    );
                    self.m.decorate(
                        self.stage_interface.position,
                        value::DECORATION_OFFSET,
                        &[0],
                    );
                }
                self.stage_interface
                    .variables
                    .push(self.stage_interface.position);
                if clip_unbiased_depth {
                    self.m.enable_clip_distance();
                    let array = self.m.array(self.float, 2);
                    let array_output = self.m.pointer(value::STORAGE_OUTPUT, array);
                    let distances = self.m.global(array_output, value::STORAGE_OUTPUT);
                    self.m.decorate(
                        distances,
                        value::DECORATION_BUILT_IN,
                        &[value::BUILT_IN_CLIP_DISTANCE],
                    );
                    self.stage_interface.variables.push(distances);
                    self.stage_interface.clip_distance = Some(distances);
                }
                let tessellated = self.tessellated();
                if tessellated {
                    // Triangles only: the point size goes to a private variable (an output
                    // would need shaderTessellationAndGeometryPointSize)
                    let float_private = self.m.pointer(value::STORAGE_PRIVATE, self.float);
                    self.stage_interface.point_size =
                        self.m.global(float_private, value::STORAGE_PRIVATE);
                } else {
                    // Points are as large as PA_SU_POINT_SIZE says (the push constant's last vec4)
                    let float_output = self.m.pointer(value::STORAGE_OUTPUT, self.float);
                    self.stage_interface.point_size =
                        self.m.global(float_output, value::STORAGE_OUTPUT);
                    self.m.decorate(
                        self.stage_interface.point_size,
                        value::DECORATION_BUILT_IN,
                        &[value::BUILT_IN_POINT_SIZE],
                    );
                    self.stage_interface
                        .variables
                        .push(self.stage_interface.point_size);
                }
                self.stage_interface.outputs = vec![None; INTERPOLANTS as usize];
                if tessellated {
                    // No vertex index in an evaluation shader: readers of it (debugging,
                    // memory exports) see 0
                    let private_int = self.m.pointer(value::STORAGE_PRIVATE, self.int);
                    let zero = self.m.int_constant(0);
                    self.stage_interface.vertex_index =
                        self.m
                            .global_with(private_int, value::STORAGE_PRIVATE, zero);
                    let vec3 = self.m.vector(self.float, 3);
                    let input_vec3 = self.m.pointer(value::STORAGE_INPUT, vec3);
                    self.stage_interface.tess_coord =
                        self.m.global(input_vec3, value::STORAGE_INPUT);
                    self.m.decorate(
                        self.stage_interface.tess_coord,
                        value::DECORATION_BUILT_IN,
                        &[value::BUILT_IN_TESS_COORD],
                    );
                    self.stage_interface
                        .variables
                        .push(self.stage_interface.tess_coord);
                    let uint = self.uint;
                    let input_uint = self.m.pointer(value::STORAGE_INPUT, uint);
                    self.stage_interface.patch_cell =
                        self.m.global(input_uint, value::STORAGE_INPUT);
                    self.m.decorate(
                        self.stage_interface.patch_cell,
                        value::DECORATION_LOCATION,
                        &[0],
                    );
                    self.m.decorate(
                        self.stage_interface.patch_cell,
                        value::DECORATION_PATCH,
                        &[],
                    );
                    self.stage_interface
                        .variables
                        .push(self.stage_interface.patch_cell);
                } else {
                    let input_int = self.m.pointer(value::STORAGE_INPUT, self.int);
                    self.stage_interface.vertex_index =
                        self.m.global(input_int, value::STORAGE_INPUT);
                    self.m.decorate(
                        self.stage_interface.vertex_index,
                        value::DECORATION_BUILT_IN,
                        &[value::BUILT_IN_VERTEX_INDEX],
                    );
                    self.stage_interface
                        .variables
                        .push(self.stage_interface.vertex_index);
                }
                self.declare_vertex_buffers_and_push();
            }
            Stage::Pixel => {
                let _ = output;
                self.stage_interface.outputs = vec![None; COLOR_TARGETS as usize];
                let input = self.m.pointer(value::STORAGE_INPUT, vec4);
                self.declare_trace(input);
                for location in 0..INTERPOLANTS {
                    if interpolants & (1 << location) == 0 {
                        continue;
                    }
                    let variable = self.m.global(input, value::STORAGE_INPUT);
                    self.m
                        .decorate(variable, value::DECORATION_LOCATION, &[location]);
                    self.stage_interface.inputs.push((location, variable));
                    self.stage_interface.variables.push(variable);
                }
            }
        }
    }

    fn output_variable(&mut self, location: u32) -> Id {
        if let Some(variable) = self.stage_interface.outputs[location as usize] {
            return variable;
        }
        let output = self.m.pointer(value::STORAGE_OUTPUT, self.vec4);
        let variable = self.m.global(output, value::STORAGE_OUTPUT);
        self.m
            .decorate(variable, value::DECORATION_LOCATION, &[location]);
        self.stage_interface.outputs[location as usize] = Some(variable);
        self.stage_interface.variables.push(variable);
        variable
    }

    pub(super) fn export_target(&mut self, index: u32) -> Result<Id, String> {
        match (self.stage, index) {
            (Stage::Vertex, EXPORT_POSITION) => Ok(self.raw_position),
            (Stage::Vertex, EXPORT_POINT_SIZE) => {
                self.writes_point_size = true;
                Ok(self.raw_point_size)
            }
            (Stage::Vertex, n) if n < INTERPOLANTS => {
                self.interpolants_written |= 1 << n;
                Ok(self.output_variable(n))
            }
            // Kept in the point size's register (unused by pixel shaders) until the epilogue
            // Without PS_EXPORT_MODE's depth bit the export goes nowhere (`depth_export`)
            (Stage::Pixel, EXPORT_DEPTH) if !self.depth_export => {
                self.depth_export_dropped = true;
                Ok(self.raw_point_size)
            }
            (Stage::Pixel, EXPORT_DEPTH) => {
                if self.stage_interface.frag_depth.is_none() {
                    let float_output = self.m.pointer(value::STORAGE_OUTPUT, self.float);
                    let depth = self.m.global(float_output, value::STORAGE_OUTPUT);
                    self.m.decorate(
                        depth,
                        value::DECORATION_BUILT_IN,
                        &[value::BUILT_IN_FRAG_DEPTH],
                    );
                    self.stage_interface.variables.push(depth);
                    self.stage_interface.frag_depth = Some(depth);
                }
                Ok(self.raw_point_size)
            }
            (Stage::Pixel, n) if n < COLOR_TARGETS => {
                self.colors_written |= 1 << n;
                Ok(self.output_variable(n))
            }
            (stage, n) => Err(format!("{stage:?} export {n}")),
        }
    }

    /// The pixel's gl_FragCoord: the trace's when it has one, else declared here once.
    pub(super) fn fragment_coordinates(&mut self) -> Id {
        let traced = self.trace.and_then(|trace| trace.coord);
        if let Some(coord) = traced.or(self.stage_interface.frag_coord) {
            return coord;
        }
        let input_vec4 = self.m.pointer(value::STORAGE_INPUT, self.vec4);
        let coord = self.m.global(input_vec4, value::STORAGE_INPUT);
        self.m.decorate(
            coord,
            value::DECORATION_BUILT_IN,
            &[value::BUILT_IN_FRAG_COORD],
        );
        self.stage_interface.variables.push(coord);
        self.stage_interface.frag_coord = Some(coord);
        coord
    }

    /// Declares the pixel built-ins that PARAM_GEN reads.
    fn declare_param_gen_inputs(&mut self) {
        let boolean = self.boolean;
        let coord = self.fragment_coordinates();
        let input_bool = self.m.pointer(value::STORAGE_INPUT, boolean);
        let facing = self.m.global(input_bool, value::STORAGE_INPUT);
        self.m.decorate(
            facing,
            value::DECORATION_BUILT_IN,
            &[value::BUILT_IN_FRONT_FACING],
        );
        self.stage_interface.variables.push(facing);
        let point = (self.param_gen & PARAM_GEN_POINT_COORD != 0).then(|| {
            let vec2 = self.m.vector(self.float, 2);
            let input = self.m.pointer(value::STORAGE_INPUT, vec2);
            let point = self.m.global(input, value::STORAGE_INPUT);
            self.m.decorate(
                point,
                value::DECORATION_BUILT_IN,
                &[value::BUILT_IN_POINT_COORD],
            );
            self.stage_interface.variables.push(point);
            point
        });
        self.stage_interface.param_gen_inputs = Some(ParamGenInputs {
            position: coord,
            facing,
            point,
        });
    }

    pub(super) fn declare_entry_point(&mut self) {
        let model = match self.stage {
            Stage::Vertex if self.tessellated() => value::EXECUTION_MODEL_TESSELLATION_EVALUATION,
            Stage::Vertex => value::EXECUTION_MODEL_VERTEX,
            Stage::Pixel => value::EXECUTION_MODEL_FRAGMENT,
        };
        let main = self.main;
        if self.stage == Stage::Pixel && self.param_gen != 0 {
            self.declare_param_gen_inputs();
        }
        self.m
            .entry_point(model, main, "main", &self.stage_interface.variables);
        if self.capture_position {
            self.m.enable_transform_feedback();
            self.m.execution_mode(main, value::EXECUTION_MODE_XFB);
        }
        if self.tessellated() {
            // Quads cut into equal segments. The corner order of `geometry::patch_grid`'s
            // (0,0) (1,0) (1,1) is counter-clockwise with v up, but Vulkan's tessellation
            // domain origin is the upper left by default (v down: VK_TESSELLATION_DOMAIN_
            // ORIGIN_UPPER_LEFT), which mirrors the winding: clockwise here gives the grid's
            // facing. Counter-clockwise culled Fable II's terrain as back faces (ground gone)
            self.m.enable_tessellation();
            for mode in [
                value::EXECUTION_MODE_QUADS,
                value::EXECUTION_MODE_SPACING_EQUAL,
                value::EXECUTION_MODE_VERTEX_ORDER_CW,
            ] {
                self.m.execution_mode(main, mode);
            }
        }
        if self.stage == Stage::Pixel {
            self.m
                .execution_mode(main, value::EXECUTION_MODE_ORIGIN_UPPER_LEFT);
            if self.stage_interface.frag_depth.is_some() {
                self.m
                    .execution_mode(main, value::EXECUTION_MODE_DEPTH_REPLACING);
            }
        }
    }
}
