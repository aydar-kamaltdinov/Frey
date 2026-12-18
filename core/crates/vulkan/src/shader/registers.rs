// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Register and constant access, source swizzles and masked writes.
//! Instruction semantics and sources are documented in the parent shader module.

use super::*;

impl Builder {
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

    fn clamped_relative_register_index(
        &mut self,
        base: u32,
        counter: Id,
        start: i32,
        step: i32,
        count: u32,
    ) -> Id {
        // The registers the loop's iterations reach (clamped as below)
        for iteration in 0..count.max(1) as i32 {
            let reached = (base as i32 + start + iteration * step).clamp(0, REGISTERS as i32 - 1);
            self.registers_reached = self.registers_reached.max(reached as u32 + 1);
        }
        let int = self.int;
        let offset = base as i32 + start;
        let sum = if step == 0 {
            self.m.int_constant(offset)
        } else {
            let iter = self.compute(op::LOAD, int, &[counter]);
            let scaled = if step == 1 {
                iter
            } else {
                let step_const = self.m.int_constant(step);
                self.compute(op::I_MUL, int, &[iter, step_const])
            };
            if offset == 0 {
                scaled
            } else {
                let offset_const = self.m.int_constant(offset);
                self.compute(op::I_ADD, int, &[scaled, offset_const])
            }
        };
        let (low, high) = (self.m.int_constant(0), self.register_limit);
        self.glsl(int, glsl::S_CLAMP, &[sum, low, high])
    }

    fn relative_register_pointer(
        &mut self,
        base: u32,
        counter: Id,
        start: i32,
        step: i32,
        count: u32,
    ) -> Id {
        let clamped = self.clamped_relative_register_index(base, counter, start, step, count);
        let pointer = self.m.pointer(value::STORAGE_FUNCTION, self.vec4);
        let registers = self.registers;
        self.compute(op::ACCESS_CHAIN, pointer, &[registers, clamped])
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
        let vec4 = self.vec4;
        let vector = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &channels);
        for (c, &val) in channels.iter().enumerate() {
            self.block_values.components.insert((vector, c as u32), val);
        }
        vector
    }

    /// Materializes SSA register values into `self.registers` before entering a SPIR-V loop.
    pub(super) fn flush_registers_to_array(&mut self) {
        for index in 0..REGISTERS as usize {
            if self.regs[index].iter().any(Option::is_some) {
                let value = self.load_register(index as u32);
                let pointer = self.register_pointer(index as u32);
                self.code(op::STORE, &[pointer, value]);
            }
        }
        self.code(op::STORE, &[self.predicate, self.predicate_val]);
        self.code(op::STORE, &[self.previous, self.previous_val]);
        self.code(op::STORE, &[self.address, self.address_val]);
        self.code(op::STORE, &[self.skip, self.skip_val]);
        self.code(op::STORE, &[self.texture_lod, self.texture_lod_val]);
        for direction in 0..2 {
            self.code(
                op::STORE,
                &[self.gradients[direction], self.gradient_vals[direction]],
            );
        }
    }

    /// Reloads registers written inside a SPIR-V loop back into SSA `self.regs` at the merge.
    pub(super) fn reload_written_registers(&mut self) {
        let written = self.written_in_loop;
        self.written_in_loop = 0;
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
        let (boolean, float, int) = (self.boolean, self.float, self.int);
        self.predicate_val = self.compute(op::LOAD, boolean, &[self.predicate]);
        self.previous_val = self.compute(op::LOAD, float, &[self.previous]);
        self.address_val = self.compute(op::LOAD, int, &[self.address]);
        self.skip_val = self.compute(op::LOAD, int, &[self.skip]);
        self.texture_lod_val = self.compute(op::LOAD, float, &[self.texture_lod]);
        let vec4 = self.vec4;
        for direction in 0..2 {
            self.gradient_vals[direction] =
                self.compute(op::LOAD, vec4, &[self.gradients[direction]]);
        }
    }

    /// Whether `prologue` writes a non-zero initial value into register `index`.
    fn prologue_initializes(&self, index: u32) -> bool {
        match self.stage {
            Stage::Vertex => {
                index == 0
                    || (index == 1
                        && (self.tessellated() || self.patch & (PATCH_QUAD | PATCH_ON) != 0))
            }
            Stage::Pixel => {
                SHOW_THIS.with(|show| show.get())
                    || self
                        .stage_interface
                        .inputs
                        .iter()
                        .any(|&(loc, _)| loc == index)
                    || (self.param_gen != 0 && index == (self.param_gen & 0xFF) - 1)
            }
        }
    }

    /// Per-channel prologue scalar value of register `index`, extracted once in `entry`.
    pub(super) fn initial_channel(&mut self, index: u32, channel: u32) -> Id {
        if let Some(value) = self.initial_channels[index as usize][channel as usize] {
            return value;
        }
        let value = if !self.prologue_initializes(index) {
            self.fconst(0.0)
        } else {
            let vector = self.initial_register(index);
            self.in_entry(|b| {
                let float = b.float;
                b.compute(op::COMPOSITE_EXTRACT, float, &[vector, channel])
            })
        };
        self.initial_channels[index as usize][channel as usize] = Some(value);
        value
    }

    /// The prologue's value of register `index`, loaded in `entry` (dominates the body)
    pub(super) fn initial_register(&mut self, index: u32) -> Id {
        if let Some(value) = self.initial[index as usize] {
            return value;
        }
        if !self.prologue_initializes(index) {
            let zeros = self.vconst([0.0; 4]);
            self.initial[index as usize] = Some(zeros);
            return zeros;
        }
        let value = self.in_entry(|b| {
            let pointer = b.register_pointer(index);
            let vec4 = b.vec4;
            b.compute(op::LOAD, vec4, &[pointer])
        });
        self.initial[index as usize] = Some(value);
        value
    }

    pub(super) fn load_constant(&mut self, index: u32) -> Id {
        self.load_constant_at(index, ConstantAddress::Absolute)
    }

    /// Loads read-only uniform vector `uniform_index` once in `entry` (which dominates the
    /// whole function body) and reuses its SSA id across all subsequent reads.
    pub(super) fn load_uniform_cached(&mut self, uniform_index: u32) -> Id {
        let slot = uniform_index as usize;
        if let Some(id) = self.loaded_constants.get(slot).and_then(|u| u.vector) {
            return id.get();
        }
        let value = self.in_entry(|b| {
            let pointer = b.m.pointer(value::STORAGE_UNIFORM, b.vec4);
            let zero = b.m.int_constant(0);
            let index = b.m.int_constant(uniform_index as i32);
            let constants = b.constants;
            let element = b.compute(op::ACCESS_CHAIN, pointer, &[constants, zero, index]);
            let vec4 = b.vec4;
            b.compute(op::LOAD, vec4, &[element])
        });
        if let Some(uniform) = self.loaded_constants.get_mut(slot) {
            uniform.vector = NonZeroU32::new(value);
        }
        value
    }

    /// Extracts component `channel` of read-only uniform vector `uniform_index` once in `entry`.
    fn load_uniform_channel(&mut self, uniform_index: u32, channel: u32) -> Id {
        let slot = uniform_index as usize;
        if let Some(id) = self
            .loaded_constants
            .get(slot)
            .and_then(|u| u.channels[channel as usize])
        {
            return id.get();
        }
        let vector = self.load_uniform_cached(uniform_index);
        let value = self.in_entry(|b| {
            let float = b.float;
            b.compute(op::COMPOSITE_EXTRACT, float, &[vector, channel])
        });
        if let Some(uniform) = self.loaded_constants.get_mut(slot) {
            uniform.channels[channel as usize] = NonZeroU32::new(value);
        }
        value
    }

    pub(super) fn texture_uniform_index(&self, constant: u32) -> u32 {
        constant
            + if self.stage == Stage::Pixel {
                PIXEL_TEXTURE_GAIN_FIRST
            } else {
                TEXTURE_GAIN_FIRST
            }
    }

    pub(super) fn texture_gain_and_lod_bias(&mut self, constant: u32, limit: f32) -> (Id, Id) {
        use sampler_cache::{
            LOD_BIAS_BITS, LOD_BIAS_FRACTION_BITS, LOD_BIAS_GAIN_BITS, LOD_BIAS_GAIN_MASK,
        };

        if let Some(uniform) = self.texture_uniforms[constant as usize] {
            return uniform;
        }
        let packed_gain = self.load_uniform_cached(self.texture_uniform_index(constant));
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
    fn load_dynamic_loop_al(&mut self, counter: Id, start: i32, step: i32) -> Id {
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

    /// Constant `index` of the stage, optionally offset by `a0` or `aL`.
    /// Any relative read marks all stage constants used (matching `inspect.rs`) and clamps
    /// the indexed slot to `0..STAGE_CONSTANTS`.
    pub(super) fn load_constant_at(&mut self, index: u32, addressing: ConstantAddress) -> Id {
        let base = if self.stage == Stage::Pixel {
            PIXEL_STAGE_FIRST
        } else {
            0
        };
        let address = match addressing {
            ConstantAddress::Absolute => {
                self.constants_read = self.constants_read.max(index + 1);
                if index < STAGE_CONSTANTS {
                    self.constants_used[index as usize / 64] |= 1 << (index % 64);
                }
                return self.load_uniform_cached(index + base);
            }
            ConstantAddress::AddressReg => {
                self.constants_read = STAGE_CONSTANTS;
                self.constants_used = [u64::MAX; 4];
                self.load_address()
            }
            ConstantAddress::LoopCounter => {
                self.constants_read = STAGE_CONSTANTS;
                self.constants_used = [u64::MAX; 4];
                match self.current_loop_al() {
                    LoopAl::Static(al) => {
                        let clamped =
                            (index as i32 + al).clamp(0, STAGE_CONSTANTS as i32 - 1) as u32;
                        return self.load_uniform_cached(clamped + base);
                    }
                    LoopAl::Dynamic { start, step: 0, .. } => {
                        let clamped =
                            (index as i32 + start).clamp(0, STAGE_CONSTANTS as i32 - 1) as u32;
                        return self.load_uniform_cached(clamped + base);
                    }
                    LoopAl::Dynamic {
                        counter,
                        start,
                        step,
                        ..
                    } => self.load_dynamic_loop_al(counter, start, step),
                }
            }
        };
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
        let uniform_index = if base == 0 {
            clamped
        } else {
            let base = self.m.int_constant(base as i32);
            self.compute(op::I_ADD, int, &[clamped, base])
        };
        let constants = self.constants;
        let element = self.compute(op::ACCESS_CHAIN, pointer, &[constants, zero, uniform_index]);
        let vec4 = self.vec4;
        let value = self.compute(op::LOAD, vec4, &[element]);
        self.block_values
            .relative_constants
            .insert((address, index), value);
        value
    }

    fn shuffle(&mut self, vector: Id, channels: [u32; 4]) -> Id {
        if channels == [0, 1, 2, 3] {
            return vector;
        }
        let [x, y, z, w] = channels;
        self.compute(op::VECTOR_SHUFFLE, self.vec4, &[vector, vector, x, y, z, w])
    }

    pub(super) fn load_constant_channel(
        &mut self,
        index: u32,
        addressing: ConstantAddress,
        channel: u32,
    ) -> Id {
        let base = if self.stage == Stage::Pixel {
            PIXEL_STAGE_FIRST
        } else {
            0
        };
        match addressing {
            ConstantAddress::Absolute => {
                self.constants_read = self.constants_read.max(index + 1);
                if index < STAGE_CONSTANTS {
                    self.constants_used[index as usize / 64] |= 1 << (index % 64);
                }
                return self.load_uniform_channel(index + base, channel);
            }
            ConstantAddress::LoopCounter => {
                if let LoopAl::Static(al)
                | LoopAl::Dynamic {
                    start: al, step: 0, ..
                } = self.current_loop_al()
                {
                    self.constants_read = STAGE_CONSTANTS;
                    self.constants_used = [u64::MAX; 4];
                    let clamped = (index as i32 + al).clamp(0, STAGE_CONSTANTS as i32 - 1) as u32;
                    return self.load_uniform_channel(clamped + base, channel);
                }
            }
            ConstantAddress::AddressReg => {}
        }
        let vector = self.load_constant_at(index, addressing);
        self.component(vector, channel)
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

    fn record_relative_write(&mut self, base: u32, start: i32, step: i32, count: u32, mask: u32) {
        for it in 0..count as i32 {
            let reg = base as i32 + start + it * step;
            if (0..REGISTERS as i32).contains(&reg) {
                self.written_in_loop |= 1u64 << (reg as u32);
                if reg == 0 && mask & 1 != 0 {
                    self.index_written = true;
                }
            }
        }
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
            DestTarget::Relative {
                base,
                counter,
                start,
                step,
                count,
            } => {
                if mask == 0 {
                    return Ok(());
                }
                self.record_relative_write(base, start, step, count, mask);
                if mask.count_ones() == 1 {
                    let channel = self.m.int_constant(mask.trailing_zeros() as i32);
                    let clamped =
                        self.clamped_relative_register_index(base, counter, start, step, count);
                    let pointer = self.m.pointer(value::STORAGE_FUNCTION, self.float);
                    let registers = self.registers;
                    let target =
                        self.compute(op::ACCESS_CHAIN, pointer, &[registers, clamped, channel]);
                    let float = self.float;
                    self.store(target, float, value);
                    return Ok(());
                }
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
        if !export && index == 0 && mask & 1 != 0 {
            self.index_written = true;
        }
        if export && (EXPORT_ADDRESS..EXPORT_DATA_FIRST + MEMEXPORT_DATA).contains(&index) {
            return self.memory_export(index, mask, value);
        }
        if !export && self.ssa_registers() {
            for channel in 0..4 {
                if mask & (1 << channel) != 0 {
                    let ch_val = self.component(value, channel);
                    self.write_channel(index, channel, ch_val);
                }
            }
            return Ok(());
        }
        if !export && self.loop_depth > 0 && index < REGISTERS {
            self.written_in_loop |= 1u64 << index;
        }
        let target = if export {
            self.export_target(index)?
        } else {
            self.register_pointer(index)
        };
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
            DestTarget::Relative {
                base,
                counter,
                start,
                step,
                count,
            } => {
                if mask == 0 {
                    return Ok(());
                }
                self.record_relative_write(base, start, step, count, mask);
                let target = self.relative_register_pointer(base, counter, start, step, count);
                self.store_masked_vec4(target, mask, value);
                Ok(())
            }
        }
    }

    fn store_masked_vec4(&mut self, target: Id, mask: u32, value: Id) {
        let vec4 = self.vec4;
        let merged = if mask == 0xF {
            value
        } else {
            let old = self.compute(op::LOAD, vec4, &[target]);
            // channel i from the new value (4 + i) where masked, else the old one
            let [x, y, z, w] = [0, 1, 2, 3].map(|i| if mask & (1 << i) != 0 { 4 + i } else { i });
            self.compute(op::VECTOR_SHUFFLE, vec4, &[old, value, x, y, z, w])
        };
        self.store(target, vec4, merged);
    }

    /// The word the renderer puts in push-constant `slot`.
    fn push_slot(&mut self, slot: usize) -> Id {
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
        if self.vertex_slots.len() > MEMEXPORT_SLOT {
            return Err("memory export with every vertex slot used".into());
        }
        let vec4 = self.vec4;
        if self.memexport_address == 0 {
            let pointer = self.m.pointer(value::STORAGE_PRIVATE, vec4);
            self.memexport_address = self.m.global(pointer, value::STORAGE_PRIVATE);
        }
        let address = self.memexport_address;
        if index == EXPORT_ADDRESS {
            self.store_masked_vec4(address, mask, value);
            return Ok(());
        }
        self.memexport = true;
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
