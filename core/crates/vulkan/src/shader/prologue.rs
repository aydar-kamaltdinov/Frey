// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Initialize guest registers and exports after the body and epilogue have
//! established which registers can be read. Emitted first in the function.

use super::*;

impl Builder {
    pub(super) fn has_loops(&self) -> bool {
        !self.loop_counters.is_empty() || !self.jump_loop_lanes.is_empty()
    }

    pub(super) fn prologue(&mut self, zero: Id, one: Id) {
        let zeros = self.m.constant_composite(self.vec4, &[zero; 4]);
        let show = SHOW_THIS.get();
        let needs_array = register_array() || self.has_loops() || show;
        if needs_array {
            self.clear_registers(zeros, show);
        }
        match self.stage {
            Stage::Vertex => self.vertex_inputs(zero, one, needs_array),
            Stage::Pixel => self.pixel_inputs(needs_array),
        }
    }

    // Straight-line SSA supplies zero for missing inputs. Loops and debug
    // reads can also reach registers that have no corresponding input.
    fn clear_registers(&mut self, zeros: Id, show: bool) {
        if show {
            self.registers_reached = REGISTERS;
        }
        let mut held = self.registers_reached.max(self.param_gen & 0xFF);
        for input in &self.stage_interface.inputs {
            held = held.max(input.register + 1);
        }
        for register in 0..held.min(REGISTERS) {
            self.initialize_register(register, zeros);
        }
    }

    fn initialize_register(&mut self, register: u32, value: Id) {
        let pointer = self.register_pointer(register);
        self.code(op::STORE, &[pointer, value]);
    }

    /// Define the value used by SSA reads directly. Only loops and debugging
    /// also need an addressable copy in the guest register array.
    fn define_input(&mut self, index: u32, opcode: u16, operands: &[Id], needs_array: bool) {
        let value = match self.initial[index as usize] {
            Some(id) => id,
            _ if needs_array => self.m.id(),
            _ => return,
        };
        self.body.result(opcode, self.vec4, value, operands);
        if needs_array {
            self.initialize_register(index, value);
        }
    }

    fn vertex_inputs(&mut self, zero: Id, one: Id, needs_array: bool) {
        let origin = self
            .m
            .constant_composite(self.vec4, &[zero, zero, zero, one]);
        self.code(op::STORE, &[self.raw_position, origin]);
        let index = self.compute(op::LOAD, self.int, &[self.stage_interface.vertex_index]);
        let (r0, r1x) = if self.usage.tessellated {
            (self.tessellation_coordinates(zero), Some(zero))
        } else if self.patch & PATCH_QUAD != 0 {
            (self.quad_coordinates(index, zero, one), Some(zero))
        } else if self.patch & PATCH_TRIANGLE != 0 {
            let [patch, u, v, _] = self.quad_coordinates(index, zero, one);
            let rest = self.compute(op::F_SUB, self.float, &[one, u]);
            let rest = self.compute(op::F_SUB, self.float, &[rest, v]);
            ([v, u, rest, zero], Some(patch))
        } else if self.patch & PATCH_ON != 0 {
            let (coords, corner) = self.triangle_coordinates(index, zero, one);
            (coords, Some(corner))
        } else {
            let vertex = self.initial_channels[0][0].expect("vertex input declared");
            self.body
                .result(op::CONVERT_S_TO_F, self.float, vertex, &[index]);
            ([vertex, zero, zero, zero], None)
        };
        self.define_input(0, op::COMPOSITE_CONSTRUCT, &r0, needs_array);
        if let Some(x) = r1x {
            self.define_input(
                1,
                op::COMPOSITE_CONSTRUCT,
                &[x, zero, zero, zero],
                needs_array,
            );
        }
    }

    // Hardware patches supply the cell and coordinates separately.
    fn tessellation_coordinates(&mut self, zero: Id) -> [Id; 4] {
        let float = self.float;
        let uint = self.uint;
        let cell = self.compute(op::LOAD, uint, &[self.stage_interface.patch_cell]);
        let shift = self.m.uint_constant(crate::tessellation::CELL_SEGMENT_BITS);
        let patch = self.compute(op::SHIFT_RIGHT_LOGICAL, uint, &[cell, shift]);
        let patch = self.compute(op::CONVERT_U_TO_F, float, &[patch]);
        let vec3 = self.m.vector(float, 3);
        let coord = self.compute(op::LOAD, vec3, &[self.stage_interface.tess_coord]);
        let u = self.component(coord, 0);
        let v = self.component(coord, 1);
        [patch, u, v, zero]
    }

    // Invert quad_patch_vertex and normalize the grid coordinates.
    fn quad_coordinates(&mut self, index: Id, zero: Id, one: Id) -> [Id; 4] {
        let (int, float) = (self.int, self.float);
        let mut field = |shift: u32, bits: u32| {
            let shift = self.m.int_constant(shift as i32);
            let mask = self.m.int_constant((1 << bits) - 1);
            let shifted = self.compute(op::SHIFT_RIGHT_LOGICAL, int, &[index, shift]);
            self.compute(op::BITWISE_AND, int, &[shifted, mask])
        };
        let i = field(0, PATCH_GRID_BITS);
        let j = field(PATCH_GRID_BITS, PATCH_GRID_BITS);
        let segments = field(2 * PATCH_GRID_BITS, PATCH_SEGMENT_BITS);
        let shift = self
            .m
            .int_constant((2 * PATCH_GRID_BITS + PATCH_SEGMENT_BITS) as i32);
        let patch = self.compute(op::SHIFT_RIGHT_LOGICAL, int, &[index, shift]);
        let patch = self.compute(op::CONVERT_S_TO_F, float, &[patch]);
        let segments = self.compute(op::CONVERT_S_TO_F, float, &[segments]);
        let segments = self.compute(op::F_ADD, float, &[segments, one]);
        let i = self.compute(op::CONVERT_S_TO_F, float, &[i]);
        let j = self.compute(op::CONVERT_S_TO_F, float, &[j]);
        let u = self.compute(op::F_DIV, float, &[i, segments]);
        let v = self.compute(op::F_DIV, float, &[j, segments]);
        [patch, u, v, zero]
    }

    // Vertex 3p + k selects corner k of patch p. The order maps corners to axes.
    fn triangle_coordinates(&mut self, index: Id, zero: Id, one: Id) -> ([Id; 4], Id) {
        let (int, float) = (self.int, self.float);
        let three = self.m.int_constant(3);
        let patch = self.compute(op::S_DIV, int, &[index, three]);
        let corner = self.compute(op::S_MOD, int, &[index, three]);
        let patch = self.compute(op::CONVERT_S_TO_F, float, &[patch]);
        let corner_f = self.compute(op::CONVERT_S_TO_F, float, &[corner]);
        let order =
            PATCH_ORDERS[((self.patch >> PATCH_ORDER_SHIFT) & 7) as usize % PATCH_ORDERS.len()];
        let mut corners = [0; 3];
        for (k, axis) in order.into_iter().enumerate() {
            corners[axis] = k as i32;
        }
        let [x, y, z] = corners.map(|k| {
            let k = self.m.int_constant(k);
            let selected = self.compute(op::I_EQUAL, self.boolean, &[corner, k]);
            self.compute(op::SELECT, float, &[selected, one, zero])
        });
        let r1x = if self.patch & PATCH_R1_ZERO != 0 {
            zero
        } else {
            corner_f
        };
        ([patch, x, y, z], r1x)
    }

    fn pixel_inputs(&mut self, needs_array: bool) {
        for i in 0..self.stage_interface.inputs.len() {
            let input = self.stage_interface.inputs[i];
            if input.register + 1 != (self.param_gen & 0xFF) {
                self.define_input(input.register, op::LOAD, &[input.variable], needs_array);
            }
        }
        if self.param_gen != 0 {
            let index = (self.param_gen & 0xFF) - 1;
            let channels = self.param_gen_channels();
            self.define_input(index, op::COMPOSITE_CONSTRUCT, &channels, needs_array);
        }
    }

    /// PARAM_GEN packs the window position and point sprite coordinates into a pixel
    /// register. X is negative for back faces. On point primitives Z/W are normalized
    /// S/T across the point, as in ATI R400 Sequencer Specification §19.2. Vulkan's
    /// PointCoord is defined only for points, so only the point variant declares it.
    fn param_gen_channels(&mut self) -> [Id; 4] {
        let (float, boolean, vec4) = (self.float, self.boolean, self.vec4);
        let inputs = self
            .stage_interface
            .param_gen_inputs
            .expect("declared before the entry point");
        let position = self.compute(op::LOAD, vec4, &[inputs.position]);
        let front = self.compute(op::LOAD, boolean, &[inputs.facing]);
        // Vulkan's fragment coordinates are pixel centres at +0.5; Direct3D's at whole numbers
        let shift = if self.param_gen & PARAM_GEN_OPENGL_CENTER != 0 {
            0.0
        } else {
            0.5
        };
        let shift = self.fconst(shift);
        let x = self.component(position, 0);
        let y = self.component(position, 1);
        let x = self.compute(op::F_SUB, float, &[x, shift]);
        let y = self.compute(op::F_SUB, float, &[y, shift]);
        let negative = self.compute(op::F_NEGATE, float, &[x]);
        let x = self.compute(op::SELECT, float, &[front, x, negative]);
        let [s, t] = if let Some(point) = inputs.point {
            let vec2 = self.m.vector(float, 2);
            let point = self.compute(op::LOAD, vec2, &[point]);
            [self.component(point, 0), self.component(point, 1)]
        } else {
            [self.fconst(0.0); 2]
        };
        [x, y, s, t]
    }
}
