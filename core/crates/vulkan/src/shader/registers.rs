// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Register and constant access, source swizzles and masked writes.
//! Instruction semantics and sources are documented in the parent shader module.

use super::*;

pub(super) fn relative_register(dest: u32, al: i32) -> Result<u32, String> {
    let index = dest as i32 + al;
    if !(0..REGISTERS as i32).contains(&index) {
        return Err(format!("relative destination r{dest} + aL {al}"));
    }
    Ok(index as u32)
}

/// Validate in execution order so errors identify the first invalid iteration.
pub(super) fn relative_registers(
    dest: u32,
    start: i32,
    step: i32,
    count: u32,
) -> Result<u64, String> {
    let mut registers = 0;
    for iteration in 0..count as i32 {
        let register = relative_register(dest, start + iteration * step)?;
        registers |= 1u64 << register;
    }
    Ok(registers)
}

/// State carried across clauses. Outside a loop these are SSA values. Inside
/// a loop each iteration reads and writes the corresponding function variable.
#[derive(Clone, Copy)]
pub(super) enum StateRegister {
    Predicate,
    Previous,
    Address,
    Skip,
    TextureLod,
    GradientH,
    GradientV,
    VertexFetchIndex,
}

impl StateRegister {
    pub(super) fn initial_values(m: &mut Module, vec4: Id) -> [Id; Self::ALL.len()] {
        let predicate = m.bool_constant(false);
        let zero = m.float_constant(0.0);
        let integer = m.int_constant(0);
        let gradient = m.constant_composite(vec4, &[zero; 4]);
        Self::ALL.map(|reg| match reg {
            Self::Predicate => predicate,
            Self::Previous | Self::TextureLod | Self::VertexFetchIndex => zero,
            Self::Address | Self::Skip => integer,
            Self::GradientH | Self::GradientV => gradient,
        })
    }

    // In discriminant order, shared by initial values, phi nodes and loop transfers.
    pub(super) const ALL: [Self; 8] = [
        Self::Predicate,
        Self::Previous,
        Self::Address,
        Self::Skip,
        Self::TextureLod,
        Self::GradientH,
        Self::GradientV,
        Self::VertexFetchIndex,
    ];
}

impl Builder {
    /// SPIR-V type and function variable for the same guest register.
    fn state_variable(&self, reg: StateRegister) -> (Id, Id) {
        use StateRegister::*;
        match reg {
            Predicate => (self.boolean, self.predicate),
            Previous => (self.float, self.previous),
            Address => (self.int, self.address),
            Skip => (self.int, self.skip),
            TextureLod => (self.float, self.texture_lod),
            GradientH => (self.vec4, self.gradients[0]),
            GradientV => (self.vec4, self.gradients[1]),
            VertexFetchIndex => (self.float, self.vertex_fetch_index),
        }
    }

    pub(super) fn load_state(&mut self, reg: StateRegister) -> Id {
        if self.loop_depth == 0 {
            return self.state[reg as usize];
        }
        let (ty, pointer) = self.state_variable(reg);
        self.compute(op::LOAD, ty, &[pointer])
    }

    pub(super) fn store_state(&mut self, reg: StateRegister, value: Id) {
        let (ty, pointer) = self.state_variable(reg);
        if self.loop_depth > 0 {
            self.store(pointer, ty, value);
        } else {
            let slot = reg as usize;
            self.state[slot] = match self.active {
                Some(active) => self.select(ty, active, value, self.state[slot]),
                None => value,
            };
        }
    }

    pub(super) fn merge_state(
        &mut self,
        before: [Id; StateRegister::ALL.len()],
        then_end: Id,
        header: Id,
    ) {
        for reg in StateRegister::ALL {
            let slot = reg as usize;
            let (old, new) = (before[slot], self.state[slot]);
            if old != new {
                let (ty, _) = self.state_variable(reg);
                self.state[slot] = self.compute(op::PHI, ty, &[new, then_end, old, header]);
            }
        }
    }

    pub(super) fn register_pointer(&mut self, index: u32) -> Id {
        self.registers_reached = self.registers_reached.max(index + 1);
        let pointer = self.m.pointer(value::STORAGE_FUNCTION, self.vec4);
        let index = self.m.int_constant(index as i32);
        let registers = self.registers;
        self.compute(op::ACCESS_CHAIN, pointer, &[registers, index])
    }

    fn register_channel_pointer(&mut self, index: u32, channel: u32) -> Id {
        self.registers_reached = self.registers_reached.max(index + 1);
        let pointer = self.m.pointer(value::STORAGE_FUNCTION, self.float);
        let index = self.m.int_constant(index as i32);
        let channel = self.m.int_constant(channel as i32);
        let registers = self.registers;
        self.compute(op::ACCESS_CHAIN, pointer, &[registers, index, channel])
    }

    pub(super) fn ssa_registers(&self) -> bool {
        !register_array() && self.loop_depth == 0
    }

    /// Reuse the mask validated at destination resolution for SSA reloads,
    /// vertex indexing and the register array length.
    fn relative_write_index(&mut self, dest: RelativeDest, mask: u32) -> Id {
        self.written_in_loop |= dest.registers;
        self.index_written |= dest.registers & 1 != 0 && mask & 1 != 0;
        self.registers_reached = self
            .registers_reached
            .max(u64::BITS - dest.registers.leading_zeros());

        let sum = if dest.step == 0 {
            self.m.int_constant(dest.offset)
        } else {
            self.load_dynamic_loop_al(dest.counter, dest.offset, dest.step)
        };
        let low = self.m.int_constant(0);
        self.glsl(self.int, glsl::S_CLAMP, &[sum, low, self.register_limit])
    }

    pub(super) fn load_register_channel(&mut self, index: u32, channel: u32) -> Id {
        if !self.ssa_registers() {
            let pointer = self.register_channel_pointer(index, channel);
            let float = self.float;
            return self.compute(op::LOAD, float, &[pointer]);
        }
        match self.regs[index as usize][channel as usize] {
            Some(value) => value,
            None => self.initial_channel(index, channel),
        }
    }

    pub(super) fn load_register(&mut self, index: u32) -> Id {
        if !self.ssa_registers() {
            let pointer = self.register_pointer(index);
            let vec4 = self.vec4;
            return self.compute(op::LOAD, vec4, &[pointer]);
        }
        if self.regs[index as usize].iter().all(Option::is_none) {
            return self.initial_register(index);
        }
        let channels = [0, 1, 2, 3].map(|c| self.load_register_channel(index, c));
        self.vector_from_channels(channels)
    }

    /// Flush before incrementing the depth so load_register still reads SSA.
    /// The outermost loop stores every state register before its header.
    /// Nested loops share the variables and write mask. No prologue stores are needed.
    pub(super) fn enter_loop(&mut self) {
        if self.loop_depth == 0 {
            self.flush_registers_to_array();
            self.written_in_loop = 0;
        }
        self.loop_depth += 1;
    }

    fn flush_registers_to_array(&mut self) {
        for index in 0..REGISTERS as usize {
            if self.regs[index].iter().any(Option::is_some) {
                let value = self.load_register(index as u32);
                let pointer = self.register_pointer(index as u32);
                self.code(op::STORE, &[pointer, value]);
            }
        }
        for reg in StateRegister::ALL {
            let (_, pointer) = self.state_variable(reg);
            self.code(op::STORE, &[pointer, self.state[reg as usize]]);
        }
    }

    /// Reloads registers written inside a SPIR-V loop back into SSA `self.regs` at the merge.
    pub(super) fn leave_loop(&mut self) {
        self.loop_depth -= 1;
        if self.loop_depth != 0 {
            return;
        }
        let written = std::mem::take(&mut self.written_in_loop);
        for index in 0..REGISTERS {
            if written & (1u64 << index) != 0 {
                let pointer = self.register_pointer(index);
                let vec4 = self.vec4;
                let value = self.compute(op::LOAD, vec4, &[pointer]);
                for channel in 0..4 {
                    self.regs[index as usize][channel as usize] =
                        Some(self.component(value, channel));
                }
            }
        }
        for reg in StateRegister::ALL {
            let (ty, pointer) = self.state_variable(reg);
            self.state[reg as usize] = self.compute(op::LOAD, ty, &[pointer]);
        }
    }

    /// Reserve one SSA result per input. The prologue defines it before all reads.
    fn initial_input(&mut self, index: u32) -> Option<Id> {
        if self.stage_interface.input_registers & (1 << index) == 0 {
            return None;
        }
        let slot = &mut self.initial[index as usize];
        Some(*slot.get_or_insert_with(|| self.m.id()))
    }

    pub(super) fn initial_register(&mut self, index: u32) -> Id {
        self.initial_input(index)
            .unwrap_or_else(|| self.vconst([0.0; 4]))
    }

    /// Extract a scalar once in the entry block, before any branches.
    pub(super) fn initial_channel(&mut self, index: u32, channel: u32) -> Id {
        if let Some(value) = self.initial_channels[index as usize][channel as usize] {
            return value;
        }
        let value = match self.initial_input(index) {
            Some(vector) => {
                self.in_entry(|b| b.compute(op::COMPOSITE_EXTRACT, b.float, &[vector, channel]))
            }
            None => self.fconst(0.0),
        };
        self.initial_channels[index as usize][channel as usize] = Some(value);
        value
    }

    pub(super) fn texture_gain_and_lod_bias(&mut self, constant: u32, limit: f32) -> (Id, Id) {
        use sampler_cache::{
            LOD_BIAS_BITS, LOD_BIAS_FRACTION_BITS, LOD_BIAS_GAIN_BITS, LOD_BIAS_GAIN_MASK,
        };

        if let Some(uniform) = self.texture_uniforms[constant as usize] {
            return uniform;
        }
        let packed_gain = self.load_texture_gain(constant);
        let (gain, bias) = self.in_entry(|b| {
            let (uint, int, float) = (b.uint, b.int, b.float);
            let uvec4 = b.m.vector(uint, 4);
            let packed = b.compute(op::BITCAST, uvec4, &[packed_gain]);

            let selected = b.m.uint_constant(LOD_BIAS_GAIN_MASK);
            let first = b.compute(op::COMPOSITE_EXTRACT, uint, &[packed, 0]);
            let second = b.compute(op::COMPOSITE_EXTRACT, uint, &[packed, 1]);
            let low = b.compute(op::BITWISE_AND, uint, &[first, selected]);
            let high = b.compute(op::BITWISE_AND, uint, &[second, selected]);
            let shift = b.m.uint_constant(LOD_BIAS_GAIN_BITS);
            let high = b.compute(op::SHIFT_LEFT_LOGICAL, uint, &[high, shift]);
            let bits = b.compute(op::BITWISE_OR, uint, &[low, high]);
            let bits = b.compute(op::BITCAST, int, &[bits]);
            let zero = b.m.int_constant(0);
            let width = b.m.int_constant(LOD_BIAS_BITS as i32);
            let signed = b.compute(op::BIT_FIELD_S_EXTRACT, int, &[bits, zero, width]);
            let levels = b.compute(op::CONVERT_S_TO_F, float, &[signed]);
            let step = b.fconst(1.0 / (1 << LOD_BIAS_FRACTION_BITS) as f32);
            let levels = b.compute(op::F_MUL, float, &[levels, step]);
            let bounds = [b.fconst(-limit), b.fconst(limit)];
            let bias = b.glsl(float, glsl::N_CLAMP, &[levels, bounds[0], bounds[1]]);

            let clear = b.m.uint_constant(!LOD_BIAS_GAIN_MASK);
            let keep = b.m.uint_constant(u32::MAX);
            let mask = b.m.constant_composite(uvec4, &[clear, clear, keep, keep]);
            let words = b.compute(op::BITWISE_AND, uvec4, &[packed, mask]);
            let gain = b.compute(op::BITCAST, b.vec4, &[words]);
            (gain, bias)
        });
        self.texture_uniforms[constant as usize] = Some((gain, bias));
        (gain, bias)
    }

    /// Loads the dynamic loop index `start + counter * step` as an `i32` SSA value.
    pub(super) fn load_dynamic_loop_al(&mut self, counter: Id, start: i32, step: i32) -> Id {
        let int = self.int;
        let iter = self.compute(op::LOAD, int, &[counter]);
        let scaled = if step == 1 {
            iter
        } else {
            let step_const = self.m.int_constant(step);
            self.compute(op::I_MUL, int, &[iter, step_const])
        };
        if start == 0 {
            scaled
        } else {
            let start_const = self.m.int_constant(start);
            self.compute(op::I_ADD, int, &[scaled, start_const])
        }
    }

    pub(super) fn shuffle(&mut self, vector: Id, channels: [u32; 4]) -> Id {
        if channels == [0, 1, 2, 3] {
            return vector;
        }
        let [x, y, z, w] = channels;
        self.compute(op::VECTOR_SHUFFLE, self.vec4, &[vector, vector, x, y, z, w])
    }

    fn source_addressing(&self, alu: Alu, number: u32) -> ConstantAddress {
        if !alu.constant_relative(number) {
            ConstantAddress::Absolute
        } else if alu.relative_address() {
            ConstantAddress::AddressReg
        } else {
            ConstantAddress::LoopCounter
        }
    }

    fn source_unmodified_channel(
        &mut self,
        alu: Alu,
        number: u32,
        channel: u32,
    ) -> (Id, AluSource) {
        let source = alu.source(number);
        let ch = source.channels()[channel as usize];
        let value = if source.temporary {
            self.load_register_channel(source.index, ch)
        } else {
            let addressing = self.source_addressing(alu, number);
            self.load_constant_channel(source.index, addressing, ch)
        };
        (value, source)
    }

    fn source_raw(&mut self, alu: Alu, number: u32) -> (Id, AluSource) {
        let source = alu.source(number);
        let raw = if source.temporary {
            self.load_register(source.index)
        } else {
            let addressing = self.source_addressing(alu, number);
            self.load_constant_at(source.index, addressing)
        };
        (raw, source)
    }

    pub(super) fn source(&mut self, alu: Alu, number: u32) -> Id {
        let source = alu.source(number);
        let vec4 = self.vec4;
        let mut value = if source.temporary && self.ssa_registers() {
            if self.regs[source.index as usize].iter().all(Option::is_none) {
                let raw = self.initial_register(source.index);
                self.shuffle(raw, source.channels())
            } else {
                let channels =
                    [0, 1, 2, 3].map(|c| self.source_unmodified_channel(alu, number, c).0);
                self.compute(op::COMPOSITE_CONSTRUCT, vec4, &channels)
            }
        } else {
            let (raw, _) = self.source_raw(alu, number);
            self.shuffle(raw, source.channels())
        };
        if source.absolute {
            value = self.glsl(vec4, glsl::F_ABS, &[value]);
        }
        if source.negate {
            value = self.compute(op::F_NEGATE, vec4, &[value]);
        }
        value
    }

    /// Reads a single swizzled channel of ALU operand `number`, avoiding 4-wide shuffles.
    pub(super) fn source_channel(&mut self, alu: Alu, number: u32, channel: u32) -> Id {
        let (mut value, source) = self.source_unmodified_channel(alu, number, channel);
        let float = self.float;
        if source.absolute {
            value = self.glsl(float, glsl::F_ABS, &[value]);
        }
        if source.negate {
            value = self.compute(op::F_NEGATE, float, &[value]);
        }
        value
    }

    /// Reads the first 3 swizzled channels of ALU operand `number` as a `vec3` (for DOT3).
    pub(super) fn source_vec3(&mut self, alu: Alu, number: u32) -> Id {
        let source = alu.source(number);
        let vec3 = self.m.vector(self.float, 3);
        let mut value = if source.temporary && self.ssa_registers() {
            let parts = [0, 1, 2].map(|c| self.source_unmodified_channel(alu, number, c).0);
            self.compute(op::COMPOSITE_CONSTRUCT, vec3, &parts)
        } else {
            let (raw, _) = self.source_raw(alu, number);
            let ch = source.channels();
            self.compute(op::VECTOR_SHUFFLE, vec3, &[raw, raw, ch[0], ch[1], ch[2]])
        };
        if source.absolute {
            value = self.glsl(vec3, glsl::F_ABS, &[value]);
        }
        if source.negate {
            value = self.compute(op::F_NEGATE, vec3, &[value]);
        }
        value
    }

    /// Writes a single scalar `value` (float) into `channel` of register `index` in SSA mode.
    pub(super) fn write_channel(&mut self, index: u32, channel: u32, value: Id) {
        if index == 0 && channel == 0 {
            self.index_written = true;
        }
        let float = self.float;
        let val = match self.active {
            Some(active) => {
                let old = self.load_register_channel(index, channel);
                self.select(float, active, value, old)
            }
            None => value,
        };
        self.regs[index as usize][channel as usize] = Some(val);
    }

    /// Writes scalar `value` (float) into the channels of `mask` of a register or export.
    pub(super) fn write_scalar(
        &mut self,
        index: u32,
        mask: u32,
        export: bool,
        value: Id,
    ) -> Result<(), String> {
        if mask == 0 {
            return Ok(());
        }
        if !export && self.ssa_registers() {
            for channel in 0..4 {
                if mask & (1 << channel) != 0 {
                    self.write_channel(index, channel, value);
                }
            }
            return Ok(());
        }
        if !export && mask.count_ones() == 1 {
            if index == 0 && mask & 1 != 0 {
                self.index_written = true;
            }
            if self.loop_depth > 0 && index < REGISTERS {
                self.written_in_loop |= 1u64 << index;
            }
            let target = self.register_channel_pointer(index, mask.trailing_zeros());
            let float = self.float;
            self.store(target, float, value);
            return Ok(());
        }
        let splat = self.splat(value);
        self.write(index, mask, export, splat)
    }

    pub(super) fn write_scalar_target(
        &mut self,
        dest: DestTarget,
        mask: u32,
        export: bool,
        value: Id,
    ) -> Result<(), String> {
        match dest {
            DestTarget::Fixed(index) => self.write_scalar(index, mask, export, value),
            DestTarget::Relative(_) if mask == 0 => Ok(()),
            DestTarget::Relative(relative) if mask.is_power_of_two() => {
                let channel = self.m.int_constant(mask.trailing_zeros() as i32);
                let index = self.relative_write_index(relative, mask);
                let pointer = self.m.pointer(value::STORAGE_FUNCTION, self.float);
                let target =
                    self.compute(op::ACCESS_CHAIN, pointer, &[self.registers, index, channel]);
                self.store(target, self.float, value);
                Ok(())
            }
            DestTarget::Relative(_) => {
                let splat = self.splat(value);
                self.write_target(dest, mask, false, splat)
            }
        }
    }

    /// Writes `value` (vec4) to the channels of `mask` of a register or export.
    pub(super) fn write(
        &mut self,
        index: u32,
        mask: u32,
        export: bool,
        value: Id,
    ) -> Result<(), String> {
        if mask == 0 {
            return Ok(());
        }
        if export {
            return self.write_export(index, mask, value);
        }
        if index == 0 && mask & 1 != 0 {
            self.index_written = true;
        }
        if self.ssa_registers() {
            for channel in 0..4 {
                if mask & (1 << channel) != 0 {
                    let ch_val = self.component(value, channel);
                    self.write_channel(index, channel, ch_val);
                }
            }
            return Ok(());
        }
        if self.loop_depth > 0 && index < REGISTERS {
            self.written_in_loop |= 1u64 << index;
        }
        let target = self.register_pointer(index);
        self.store_masked_vec4(target, mask, value);
        Ok(())
    }

    pub(super) fn write_target(
        &mut self,
        dest: DestTarget,
        mask: u32,
        export: bool,
        value: Id,
    ) -> Result<(), String> {
        match dest {
            DestTarget::Fixed(index) => self.write(index, mask, export, value),
            DestTarget::Relative(_) if mask == 0 => Ok(()),
            DestTarget::Relative(relative) => {
                let index = self.relative_write_index(relative, mask);
                let pointer = self.m.pointer(value::STORAGE_FUNCTION, self.vec4);
                let target = self.compute(op::ACCESS_CHAIN, pointer, &[self.registers, index]);
                self.store_masked_vec4(target, mask, value);
                Ok(())
            }
        }
    }

    fn write_export(&mut self, index: u32, mask: u32, value: Id) -> Result<(), String> {
        use super::interface::Export;
        let target = match self.usage.record_export(self.stage, index)? {
            Export::Memory => return self.memory_export(index, mask, value),
            Export::Position => self.raw_position,
            Export::PointSize => {
                self.writes_point_size = true;
                self.raw_point_size
            }
            Export::Depth => self.depth_target(),
            Export::Output => {
                self.write_output(index, mask, value);
                return Ok(());
            }
        };
        self.store_masked_vec4(target, mask, value);
        Ok(())
    }

    /// Missing channels must be zero (e.g. a depth pass writes XY but reads W).
    /// Only a conditional first write needs the output initialized before the body.
    fn write_output(&mut self, index: u32, mask: u32, value: Id) {
        if let Some(target) = self.stage_interface.outputs[index as usize] {
            self.store_masked_vec4(target, mask, value);
            return;
        }
        let target = self.declare_output(index);
        let zero = self.vconst([0.0; 4]);
        if self.branch_depth != 0 || self.loop_depth != 0 || self.active.is_some() {
            self.entry.push(op::STORE, &[target, zero]);
            self.store_masked_vec4(target, mask, value);
            return;
        }
        let initial = self.merge_channels(zero, value, mask);
        self.code(op::STORE, &[target, initial]);
    }

    fn store_masked_vec4(&mut self, target: Id, mask: u32, value: Id) {
        if mask == 0xF {
            return self.store(target, self.vec4, value);
        }
        // Unwritten channels and inactive lanes both keep the same previous value.
        let old = self.compute(op::LOAD, self.vec4, &[target]);
        let merged = self.merge_channels(old, value, mask);
        let result = match self.active {
            Some(active) => self.select(self.vec4, active, merged, old),
            None => merged,
        };
        self.code(op::STORE, &[target, result]);
    }

    fn merge_channels(&mut self, old: Id, value: Id, mask: u32) -> Id {
        if mask == 0xF {
            return value;
        }
        let [x, y, z, w] = [0, 1, 2, 3].map(|i| if mask & (1 << i) != 0 { 4 + i } else { i });
        self.compute(op::VECTOR_SHUFFLE, self.vec4, &[old, value, x, y, z, w])
    }

    pub(super) fn push_vector(&mut self, member: i32, ty: Id) -> Id {
        let pointer = self.m.pointer(value::STORAGE_PUSH_CONSTANT, ty);
        let member = self.m.int_constant(member);
        let address = self.compute(op::ACCESS_CHAIN, pointer, &[self.push, member]);
        self.compute(op::LOAD, ty, &[address])
    }

    /// The word the renderer puts in push-constant `slot`.
    pub(super) fn push_slot(&mut self, slot: usize) -> Id {
        let uint = self.uint;
        let pointer = self.m.pointer(value::STORAGE_PUSH_CONSTANT, uint);
        let member = self.m.int_constant(2);
        let row = self.m.int_constant(slot as i32 / 4);
        let column = self.m.int_constant(slot as i32 % 4);

        let word = self.compute(op::ACCESS_CHAIN, pointer, &[self.push, member, row, column]);
        self.compute(op::LOAD, uint, &[word])
    }

    /// Which run of the shader this is in its draw (`MEMEXPORT_SLOT`).
    fn export_invocation(&mut self) -> Id {
        match self.stage {
            Stage::Vertex => self.vertex_number(),
            Stage::Pixel => self.pixel_number(),
        }
    }

    fn vertex_number(&mut self) -> Id {
        let vertex = self.compute(op::LOAD, self.int, &[self.stage_interface.vertex_index]);
        self.compute(op::BITCAST, self.uint, &[vertex])
    }

    /// The pixel's number, counted along rows of `MEMEXPORT_ROW_SLOT` pixels.
    fn pixel_number(&mut self) -> Id {
        let uint = self.uint;
        let coordinates = self.fragment_coordinates();
        let position = self.compute(op::LOAD, self.vec4, &[coordinates]);

        let x = self.component(position, 0);
        let y = self.component(position, 1);
        let column = self.compute(op::CONVERT_F_TO_U, uint, &[x]);
        let row = self.compute(op::CONVERT_F_TO_U, uint, &[y]);

        let row_pixels = self.push_slot(MEMEXPORT_ROW_SLOT);
        let before = self.compute(op::I_MUL, uint, &[row, row_pixels]);
        self.compute(op::I_ADD, uint, &[before, column])
    }

    /// eA (kept) or eMn (a record written, see `MEMEXPORT_SLOT`)
    pub(super) fn memory_export(&mut self, index: u32, mask: u32, value: Id) -> Result<(), String> {
        if self.usage.inputs.slots.len() > MEMEXPORT_SLOT {
            return Err("memory export with every vertex slot used".into());
        }
        let vec4 = self.vec4;
        if self.memexport_address == 0 {
            let pointer = self.m.pointer(value::STORAGE_PRIVATE, vec4);
            // An eMn reached before the first eA must produce an empty record,
            // including when predication skips the address write.
            let empty = self.vconst([0.0; 4]);
            self.memexport_address = self.m.global_with(pointer, value::STORAGE_PRIVATE, empty);
        }
        let address = self.memexport_address;
        if index == EXPORT_ADDRESS {
            self.store_masked_vec4(address, mask, value);
            return Ok(());
        }
        let uint = self.uint;
        // Record (invocation × records per invocation + k, the k-th eM write) from the slot's
        // word offset
        self.declare_export_buffers();
        let base = self.push_slot(MEMEXPORT_SLOT);
        let invocation = self.export_invocation();
        if self.memexport_records >= MEMEXPORT_RECORDS_MAX {
            return Err(format!(
                "memory export of more than {MEMEXPORT_RECORDS_MAX} records a vertex or pixel"
            ));
        }
        if self.memexport_per_invocation == 0 {
            self.memexport_per_invocation = self.m.later_uint_constant();
        }
        let per_invocation = self.memexport_per_invocation;
        let record = self.compute(op::I_MUL, uint, &[invocation, per_invocation]);
        let n = self.m.uint_constant(self.memexport_records);
        self.memexport_records += 1;
        let record = self.compute(op::I_ADD, uint, &[record, n]);
        let words = self.m.uint_constant(MEMEXPORT_RECORD_WORDS);
        let record = self.compute(op::I_MUL, uint, &[record, words]);
        let first = self.compute(op::I_ADD, uint, &[base, record]);
        let ea = self.compute(op::LOAD, vec4, &[address]);
        let uvec4 = self.m.vector(uint, 4);
        let ea_bits = self.compute(op::BITCAST, uvec4, &[ea]);
        let data_bits = self.compute(op::BITCAST, uvec4, &[value]);
        let element_pointer = self.m.pointer(value::STORAGE_UNIFORM, uint);
        let zero = self.m.int_constant(0);
        let vertices = self.vertices;
        // eMn writes element n after eA's index: n goes in the record in place of eA.w (the
        // count, which the renderer does not use)
        let element_number = self.m.uint_constant(index - EXPORT_DATA_FIRST);
        for k in 0..8u32 {
            // As uint: extracted as float the module was invalid (MoltenVK took it, a stricter
            // driver need not)
            let (vector, element) = if k < 4 {
                (ea_bits, k)
            } else {
                (data_bits, k - 4)
            };
            let word = if k == 3 {
                element_number
            } else {
                self.compute(op::COMPOSITE_EXTRACT, uint, &[vector, element])
            };
            let offset = self.m.uint_constant(k);
            let at = self.compute(op::I_ADD, uint, &[first, offset]);
            let element = self.compute(op::ACCESS_CHAIN, element_pointer, &[vertices, zero, at]);
            // Memory has no old value to keep: inactive lanes branch around the store
            match self.active {
                Some(active) => {
                    let (then, merge) = (self.m.id(), self.m.id());
                    self.code(op::SELECTION_MERGE, &[merge, value::SELECTION_CONTROL_NONE]);
                    self.code(op::BRANCH_CONDITIONAL, &[active, then, merge]);
                    self.label(then);
                    self.code(op::STORE, &[element, word]);
                    self.code(op::BRANCH, &[merge]);
                    self.label(merge);
                }
                None => self.code(op::STORE, &[element, word]),
            }
        }
        Ok(())
    }
}
