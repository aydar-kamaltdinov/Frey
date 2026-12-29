// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! SPIR-V stage declarations, export targets, and the entry point interface.

use frey_gpu::shader::disasm::Stage;

use crate::spirv::{op, value, Id};

use super::{
    Builder, DepthOutput, ShaderUsage, BINDING_VERTEX_CACHE, BINDING_VERTICES, COLOR_TARGETS,
    EXPORT_ADDRESS, EXPORT_DATA_FIRST, EXPORT_DEPTH, EXPORT_POINT_SIZE, EXPORT_POSITION,
    INTERPOLANTS, MEMEXPORT_DATA, PARAM_GEN_POINT_COORD, POSITION_CAPTURE_BUFFER,
    POSITION_CAPTURE_STRIDE,
};

pub(super) enum Export {
    Memory,
    Position,
    PointSize,
    Depth,
    Output,
}

impl ShaderUsage {
    pub(super) fn record_export(&mut self, stage: Stage, index: u32) -> Result<Export, String> {
        match (stage, index) {
            (_, n) if (EXPORT_ADDRESS..EXPORT_DATA_FIRST + MEMEXPORT_DATA).contains(&n) => {
                Ok(Export::Memory)
            }
            (Stage::Vertex, EXPORT_POSITION) => Ok(Export::Position),
            (Stage::Vertex, EXPORT_POINT_SIZE) => Ok(Export::PointSize),
            (Stage::Vertex, n) if n < INTERPOLANTS => {
                self.interpolants |= 1 << n;
                Ok(Export::Output)
            }
            (Stage::Pixel, EXPORT_DEPTH) => Ok(Export::Depth),
            (Stage::Pixel, n) if n < COLOR_TARGETS => {
                self.colors |= 1 << n;
                Ok(Export::Output)
            }
            _ => Err(format!("{stage:?} export {index}")),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ParamGenInputs {
    pub(super) position: Id,
    pub(super) facing: Id,
    pub(super) point: Option<Id>,
}

#[derive(Clone, Copy)]
pub(super) struct PixelInput {
    pub(super) location: u32,
    pub(super) register: u32,
    pub(super) variable: Id,
}

/// Debug swaps affect guest registers, never the Vulkan interface or raw input probes.
fn debug_input_swap() -> Option<(u32, u32)> {
    if !super::SHOW_THIS.get() {
        return None;
    }
    static SWAP: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
    *SWAP.get_or_init(|| {
        let text = std::env::var("FREY_PS_SWAP").ok()?;
        let (a, b) = text.split_once(',')?;
        let pair = (a.parse().ok()?, b.parse().ok()?);
        (pair.0 < super::REGISTERS && pair.1 < super::REGISTERS).then_some(pair)
    })
}

#[derive(Default)]
pub(super) struct StageInterface {
    pub(super) position: Id,
    pub(super) point_size: Id,
    pub(super) vertex_index: Id,
    /// Input vertex index of a rectangle's entry point (`shader::rectangle`), which sets
    /// `vertex_index` for each corner
    pub(super) rectangle_index: Id,
    pub(super) vertex_flags: Id,
    pub(super) round_mode: Id,
    /// Hardware tessellation inputs: a vec3 coordinate and a per-patch uint.
    pub(super) tess_coord: Id,
    pub(super) patch_cell: Id,
    pub(super) clip_distance: Option<Id>,
    /// Type of `clip_distance`: array types are not made once
    pub(super) clip_distances: Id,
    pub(super) frag_depth: Option<Id>,
    /// gl_FragCoord, declared when first needed (one variable a built-in).
    frag_coord: Option<Id>,
    /// Rasterizer inputs declared before the entry point if PARAM_GEN uses them.
    pub(super) param_gen_inputs: Option<ParamGenInputs>,
    /// Guest registers supplied by the stage, including generated coordinates.
    pub(super) input_registers: u64,
    /// Pixel inputs by location.
    pub(super) inputs: Vec<PixelInput>,
    /// Vertex interpolants or pixel colors, declared lazily on first write.
    pub(super) outputs: [Option<Id>; INTERPOLANTS as usize],
    output_pointer: Id,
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
        // One push vector supplies every vertex slot and subpixel rounding.
        self.in_entry(|b| {
            let ty = b.m.vector(b.uint, 4);
            let controls = b.push_vector(super::VERTEX_FLAGS_MEMBER, ty);
            b.stage_interface.vertex_flags = b.compute(
                op::COMPOSITE_EXTRACT,
                b.uint,
                &[controls, super::VERTEX_FLAGS_COMPONENT],
            );
            b.stage_interface.round_mode = b.compute(
                op::COMPOSITE_EXTRACT,
                b.uint,
                &[controls, super::ROUND_MODE_COMPONENT],
            );
        });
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

    pub(super) fn declare_interface(&mut self, interpolants: u32, clip_unbiased_depth: bool) {
        self.stage_interface.output_pointer = self.m.pointer(value::STORAGE_OUTPUT, self.vec4);
        match self.stage {
            Stage::Vertex => self.declare_vertex_interface(clip_unbiased_depth),
            Stage::Pixel => self.declare_pixel_inputs(interpolants),
        }
    }

    fn built_in(&mut self, storage: u32, ty: Id, semantic: u32) -> Id {
        let pointer = self.m.pointer(storage, ty);
        let variable = self.m.global(pointer, storage);
        self.m
            .decorate(variable, value::DECORATION_BUILT_IN, &[semantic]);
        self.stage_interface.record_variable(variable);
        variable
    }

    fn declare_vertex_interface(&mut self, clip_unbiased_depth: bool) {
        let patch =
            self.usage.tessellated || self.patch & (super::PATCH_QUAD | super::PATCH_ON) != 0;
        self.stage_interface.input_registers = if patch { 0b11 } else { 0b01 };
        if !patch {
            // Ordinary R0 is (VertexIndex as float, 0, 0, 0). Reserve the scalar
            // for the prologue so scalar reads never need to materialize R0.
            let zero = self.fconst(0.0);
            self.initial_channels[0] = [Some(self.m.id()), Some(zero), Some(zero), Some(zero)];
        }
        self.declare_position();
        if clip_unbiased_depth {
            self.m.enable_clip_distance();
            let array = self.m.array(self.float, 2);
            let distances =
                self.built_in(value::STORAGE_OUTPUT, array, value::BUILT_IN_CLIP_DISTANCE);
            self.stage_interface.clip_distance = Some(distances);
            self.stage_interface.clip_distances = array;
        }
        if self.usage.tessellated {
            self.declare_patch_interface();
        } else {
            self.stage_interface.point_size = self.built_in(
                value::STORAGE_OUTPUT,
                self.float,
                value::BUILT_IN_POINT_SIZE,
            );
            let index = self.built_in(value::STORAGE_INPUT, self.int, value::BUILT_IN_VERTEX_INDEX);
            self.stage_interface.vertex_index = if self.completes_rectangles() {
                self.stage_interface.rectangle_index = index;
                let private = self.m.pointer(value::STORAGE_PRIVATE, self.int);
                self.m.global(private, value::STORAGE_PRIVATE)
            } else {
                index
            };
        }
        self.declare_vertex_buffers_and_push();
    }

    fn declare_position(&mut self) {
        let position = self
            .m
            .global(self.stage_interface.output_pointer, value::STORAGE_OUTPUT);
        self.m.decorate(
            position,
            value::DECORATION_BUILT_IN,
            &[value::BUILT_IN_POSITION],
        );
        // Multipass rendering tests depth EQUAL across different vertex shaders.
        // Identical position calculations must give bit-identical coordinates.
        self.m.decorate(position, value::DECORATION_INVARIANT, &[]);
        if self.capture_position {
            self.m.decorate(
                position,
                value::DECORATION_XFB_BUFFER,
                &[POSITION_CAPTURE_BUFFER],
            );
            self.m.decorate(
                position,
                value::DECORATION_XFB_STRIDE,
                &[POSITION_CAPTURE_STRIDE],
            );
            self.m.decorate(position, value::DECORATION_OFFSET, &[0]);
        }
        self.stage_interface.record_variable(position);
        self.stage_interface.position = position;
    }

    fn declare_patch_interface(&mut self) {
        // Triangle patches don't need shaderTessellationAndGeometryPointSize.
        let size = self.m.pointer(value::STORAGE_PRIVATE, self.float);
        self.stage_interface.point_size = self.m.global(size, value::STORAGE_PRIVATE);
        // Evaluation shaders have no vertex index. Traces and memory exports read zero.
        let index = self.m.pointer(value::STORAGE_PRIVATE, self.int);
        let zero = self.m.int_constant(0);
        self.stage_interface.vertex_index = self.m.global_with(index, value::STORAGE_PRIVATE, zero);
        let vec3 = self.m.vector(self.float, 3);
        self.stage_interface.tess_coord =
            self.built_in(value::STORAGE_INPUT, vec3, value::BUILT_IN_TESS_COORD);
        let input = self.m.pointer(value::STORAGE_INPUT, self.uint);
        let cell = self.m.global(input, value::STORAGE_INPUT);
        self.m.decorate(cell, value::DECORATION_LOCATION, &[0]);
        self.m.decorate(cell, value::DECORATION_PATCH, &[]);
        self.stage_interface.record_variable(cell);
        self.stage_interface.patch_cell = cell;
    }

    fn declare_pixel_inputs(&mut self, interpolants: u32) {
        let input = self.m.pointer(value::STORAGE_INPUT, self.vec4);
        self.declare_trace(input);
        let swap = debug_input_swap();
        if self.param_gen != 0 {
            self.stage_interface.input_registers |= 1 << ((self.param_gen & 0xFF) - 1);
        }
        let mask = interpolants & ((1 << INTERPOLANTS) - 1);
        self.stage_interface
            .inputs
            .reserve_exact(mask.count_ones() as usize);
        for location in 0..INTERPOLANTS {
            if mask & (1 << location) == 0 {
                continue;
            }
            let variable = self.m.global(input, value::STORAGE_INPUT);
            self.m
                .decorate(variable, value::DECORATION_LOCATION, &[location]);
            let register = match swap {
                Some((a, b)) if location == a => b,
                Some((a, b)) if location == b => a,
                _ => location,
            };
            self.stage_interface.input_registers |= 1 << register;
            self.stage_interface.inputs.push(PixelInput {
                location,
                register,
                variable,
            });
            self.stage_interface.record_variable(variable);
        }
    }

    pub(super) fn declare_output(&mut self, location: u32) -> Id {
        let variable = self
            .m
            .global(self.stage_interface.output_pointer, value::STORAGE_OUTPUT);
        self.m
            .decorate(variable, value::DECORATION_LOCATION, &[location]);
        self.stage_interface.outputs[location as usize] = Some(variable);
        self.stage_interface.variables.push(variable);
        variable
    }

    /// Pixel depth uses the point size register until the epilogue.
    pub(super) fn depth_target(&mut self) -> Id {
        if !self.depth_export {
            self.depth_export_dropped = true;
        } else {
            self.fragment_depth();
        }
        self.raw_point_size
    }

    pub(super) fn fragment_depth(&mut self) -> Id {
        if let Some(output) = self.stage_interface.frag_depth {
            return output;
        }
        let output = self.built_in(
            value::STORAGE_OUTPUT,
            self.float,
            value::BUILT_IN_FRAG_DEPTH,
        );
        self.stage_interface.frag_depth = Some(output);
        output
    }

    /// The pixel's gl_FragCoord: the trace's when it has one, else declared here once.
    pub(super) fn fragment_coordinates(&mut self) -> Id {
        let traced = self.trace.and_then(|trace| trace.coord);
        if let Some(coord) = traced.or(self.stage_interface.frag_coord) {
            return coord;
        }
        let coord = self.built_in(value::STORAGE_INPUT, self.vec4, value::BUILT_IN_FRAG_COORD);
        self.stage_interface.frag_coord = Some(coord);
        coord
    }

    /// Declares the pixel built-ins that PARAM_GEN reads.
    pub(super) fn declare_param_gen_inputs(&mut self) {
        let coord = self.fragment_coordinates();
        let facing = self.built_in(
            value::STORAGE_INPUT,
            self.boolean,
            value::BUILT_IN_FRONT_FACING,
        );
        let point = (self.param_gen & PARAM_GEN_POINT_COORD != 0).then(|| {
            let vec2 = self.m.vector(self.float, 2);
            self.built_in(value::STORAGE_INPUT, vec2, value::BUILT_IN_POINT_COORD)
        });
        self.stage_interface.param_gen_inputs = Some(ParamGenInputs {
            position: coord,
            facing,
            point,
        });
    }

    pub(super) fn declare_entry_point(&mut self) {
        let model = match self.stage {
            Stage::Vertex if self.usage.tessellated => {
                value::EXECUTION_MODEL_TESSELLATION_EVALUATION
            }
            Stage::Vertex => value::EXECUTION_MODEL_VERTEX,
            Stage::Pixel => value::EXECUTION_MODEL_FRAGMENT,
        };
        let main = self.main;
        self.m
            .entry_point(model, main, "main", &self.stage_interface.variables);
        if self.capture_position {
            self.m.enable_transform_feedback();
            self.m.execution_mode(main, value::EXECUTION_MODE_XFB);
        }
        if self.usage.tessellated {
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
                if self.depth_output == DepthOutput::Float24Less && !self.depth_export {
                    self.m
                        .execution_mode(main, value::EXECUTION_MODE_DEPTH_LESS);
                }
            }
        }
    }
}
