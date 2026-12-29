// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! ALU emission. Read both co-issued operations before writing either destination.
//! Instruction semantics and sources are documented in the parent shader module.

use super::*;

mod scalar;

// SET and KILL use the same ordering. Predicate operations encode NE second.
const COMPARISONS: [u16; 4] = [
    op::F_ORD_EQUAL,
    op::F_ORD_GREATER_THAN,
    op::F_ORD_GREATER_THAN_EQUAL,
    op::F_ORD_NOT_EQUAL,
];
const PREDICATE_COMPARISONS: [u16; 4] = [
    op::F_ORD_EQUAL,
    op::F_ORD_NOT_EQUAL,
    op::F_ORD_GREATER_THAN,
    op::F_ORD_GREATER_THAN_EQUAL,
];

/// RETAIN_PREV with no destination keeps PS and reads no operand.
pub(super) fn scalar_active(alu: Alu) -> bool {
    let opcode = alu.scalar_opcode();
    opcode != SCALAR_NONE && (opcode != RETAIN_PREVIOUS || alu.scalar_write_mask() != 0)
}

/// SETGTs -|x| is false for every IEEE value, including NaN. Both inspection
/// and translation must skip the source, even if it is a relative constant.
pub(super) fn scalar_folds_to_zero(alu: Alu) -> bool {
    if alu.scalar_opcode() != SCALAR_SET_GREATER {
        return false;
    }
    let source = alu.source(3);
    source.absolute && source.negate
}

/// An export's channels both units write get 1.0: D3D's full-screen passes write position
/// w this way (vector .x_w, scalar .y_w). Gears of War restores its scene depth with such
/// a rectangle; as either result, w was ±1 and the rectangle clipped away, so its lights
/// shone through characters onto the floor behind
pub(super) fn shared_export_mask(alu: Alu) -> u32 {
    if alu.export() && scalar_active(alu) {
        alu.vector_write_mask() & alu.scalar_write_mask()
    } else {
        0
    }
}

/// Kills and predicate pushes act even without a destination.
pub(super) fn needs_vector(opcode: u32, mask: u32) -> bool {
    mask != 0
        || is_vector_kill(opcode)
        || (PREDICATE_PUSH_FIRST..=PREDICATE_PUSH_LAST).contains(&opcode)
}

/// A vector instruction can produce one scalar (e.g. DOT3), a whole vector,
/// or individual SSA channels. Inactive instructions have no writes.
enum VectorResult {
    Inactive,
    Scalar(Id),
    Vector(Id),
    Channels([Id; 4]),
}

fn active_channels(mask: u32) -> impl Iterator<Item = u32> {
    (0..4).filter(move |channel| mask & (1 << channel) != 0)
}

fn vector_sources(alu: Alu, mut read: impl FnMut(u32) -> Id) -> [Id; 3] {
    let count = VECTOR_OPCODES[alu.vector_opcode() as usize].1;
    [1, 2, 3].map(|n| if n <= count { read(n) } else { 0 })
}

impl Builder {
    pub(super) fn note_alu(&mut self, alu: Alu) {
        let source_count = VECTOR_OPCODES[alu.vector_opcode() as usize].1;
        let notes = &mut self.usage.notes;
        questions::alu(alu, source_count, |question| note_once(notes, question));
    }

    pub(super) fn alu(&mut self, alu: Alu) -> Result<(), String> {
        self.note_alu(alu);
        if let Some(wanted) = alu.predicate() {
            return self.when_predicate(wanted, false, |builder| builder.alu_body(alu));
        }
        self.alu_body(alu)
    }

    fn resolve_dest(&self, dest: u32, relative: bool, export: bool) -> Result<DestTarget, String> {
        if export || !relative {
            return Ok(DestTarget::Fixed(dest));
        }
        match self.current_loop_al() {
            LoopAl::Static(al) => relative_register(dest, al).map(DestTarget::Fixed),
            LoopAl::Dynamic {
                counter,
                start,
                step,
                count,
            } => Ok(DestTarget::Relative(RelativeDest {
                counter,
                offset: dest as i32 + start,
                step,
                registers: relative_registers(dest, start, step, count)?,
            })),
        }
    }

    pub(super) fn read_scalar_operands(&mut self, alu: Alu) -> ScalarOperands {
        let scalar_opcode = alu.scalar_opcode();
        if !scalar_active(alu) {
            return ScalarOperands::Inactive;
        }
        if (CONSTANT_SCALAR_FIRST..=CONSTANT_SCALAR_LAST).contains(&scalar_opcode) {
            // *_CONST reads a register as well as a constant. The co-issued
            // vector operation may overwrite that exact register channel.
            return ScalarOperands::ConstantResult(self.constant_scalar(alu, scalar_opcode));
        }
        if scalar_opcode == PREDICATE_CLEAR {
            return ScalarOperands::ClearPredicate;
        }
        if scalar_folds_to_zero(alu) {
            return ScalarOperands::Folded(0.0);
        }
        let w = self.source_channel(alu, 3, 3);
        let x = if scalar_reads_two_channels(scalar_opcode) {
            self.source_channel(alu, 3, 0)
        } else {
            0
        };
        ScalarOperands::Channels { x, w }
    }

    fn scalar_result(&mut self, alu: Alu, operands: ScalarOperands) -> Result<Option<Id>, String> {
        let scalar_opcode = alu.scalar_opcode();
        let is_folded = matches!(operands, ScalarOperands::Folded(_));
        let mut result = match operands {
            ScalarOperands::Inactive => return Ok(None),
            ScalarOperands::Folded(value) => self.fconst(value),
            ScalarOperands::ConstantResult(value) => value,
            ScalarOperands::ClearPredicate => self.clear_predicate(),
            ScalarOperands::Channels { x, w } => self.scalar_operation(scalar_opcode, x, w)?,
        };
        if alu.scalar_clamp() && !is_folded {
            result = self.saturate(result);
        }
        if scalar_opcode != RETAIN_PREVIOUS {
            self.store_state(StateRegister::Previous, result);
        }
        Ok(Some(result))
    }

    pub(super) fn emit_coissued_scalar(
        &mut self,
        alu: Alu,
        both_write: u32,
        vector_dest: DestTarget,
        scalar_dest: DestTarget,
        operands: ScalarOperands,
    ) -> Result<(), String> {
        let Some(result) = self.scalar_result(alu, operands)? else {
            return Ok(());
        };
        let scalar_mask = alu.scalar_write_mask() & !both_write;
        if scalar_mask != 0 {
            // An export's scalar result goes to the vector's export: D3D splits a colour as
            // vector .xyz + scalar .w of one export with scalar_dest 0 (Beyond Good & Evil HD's
            // white title text came out green from export1's unset channels)
            let dest = if alu.export() {
                vector_dest
            } else {
                scalar_dest
            };
            return self.write_scalar_target(dest, scalar_mask, alu.export(), result);
        }
        Ok(())
    }

    pub(super) fn alu_body(&mut self, alu: Alu) -> Result<(), String> {
        // Relative addressing applies to registers; NFS sets the scalar bit on an export
        // (RETAIN_PREV export0.w), where no register is addressed — ignored there.
        // Relative register destinations are r[n + aL] (static in unrolled loops, dynamic in
        // structured SPIR-V OpLoopMerge loops).
        let vector_dest =
            self.resolve_dest(alu.vector_dest(), alu.vector_dest_relative(), alu.export())?;
        let scalar_dest =
            self.resolve_dest(alu.scalar_dest(), alu.scalar_dest_relative(), alu.export())?;
        let both_write = shared_export_mask(alu);
        let mask = alu.vector_write_mask() & !both_write;

        // Both units read the old registers. Commit only after both reads.
        let scalar = self.read_scalar_operands(alu);
        let vector = self.compute_vector(alu, mask)?;
        let vector = self.clamp_vector_result(alu, vector);
        // An eMn record is a whole element. Emitting one per unit would
        // overwrite the first result. Only combine fully defined elements.
        if alu.export()
            && (EXPORT_DATA_FIRST..=EXPORT_DATA_LAST).contains(&alu.vector_dest())
            && alu.vector_write_mask() != 0
            && alu.scalar_write_mask() != 0
            && (mask | alu.scalar_write_mask()) == 0xf
            && !discards(alu)
        {
            if let Some(value) = self.scalar_result(alu, scalar)? {
                let element = self.export_element(vector, mask, value, both_write);
                return self.write_target(vector_dest, 0xf, true, element);
            }
        }
        if both_write != 0 {
            let one = self.vconst([1.0; 4]);
            self.write_target(vector_dest, both_write, true, one)?;
        }
        self.write_vector_result(alu, vector_dest, mask, vector)?;
        self.emit_coissued_scalar(alu, both_write, vector_dest, scalar_dest, scalar)
    }

    fn export_element(&mut self, vector: VectorResult, mask: u32, scalar: Id, ones: u32) -> Id {
        let mut lanes = [scalar; 4];
        for lane in active_channels(ones) {
            lanes[lane as usize] = self.fconst(1.0);
        }
        for lane in active_channels(mask) {
            lanes[lane as usize] = match vector {
                VectorResult::Channels(values) => values[lane as usize],
                VectorResult::Scalar(v) => v,
                VectorResult::Vector(v) => self.component(v, lane),
                VectorResult::Inactive => unreachable!("nonempty vector mask"),
            };
        }
        self.vector_from_channels(lanes)
    }

    fn compute_vector(&mut self, alu: Alu, mask: u32) -> Result<VectorResult, String> {
        use VectorResult::*;
        let opcode = alu.vector_opcode();
        if !needs_vector(opcode, mask) {
            return Ok(Inactive);
        }
        let result = match opcode {
            0..=14 if self.ssa_registers() || mask.is_power_of_two() => {
                let mut values = [0; 4];
                for channel in active_channels(mask) {
                    values[channel as usize] = self.compute_channel(alu, channel);
                }
                Channels(values)
            }
            dot4::DOT4 if self.stage == Stage::Vertex => Scalar(self.compensated_dot4_alu(alu)),
            16 => {
                // DOT3v
                let a = self.source_vec3(alu, 1);
                let b = self.source_vec3(alu, 2);
                Scalar(self.legacy_dot_vec3(a, b))
            }
            17 => Scalar(self.dot2_add(alu)),
            PREDICATE_PUSH_FIRST..=PREDICATE_PUSH_LAST => {
                let counter = self.source_channel(alu, 1, 0);
                let cond = self.source_channel(alu, 2, 0);
                Scalar(self.vector_predicate_push(opcode, counter, cond))
            }
            _ => return self.compute_wide_vector(alu, mask),
        };
        Ok(result)
    }

    fn dot2_add(&mut self, alu: Alu) -> Id {
        let a0 = self.source_channel(alu, 1, 0);
        let a1 = self.source_channel(alu, 1, 1);
        let b0 = self.source_channel(alu, 2, 0);
        let b1 = self.source_channel(alu, 2, 1);
        let c0 = self.source_channel(alu, 3, 0);
        let p0 = self.legacy_mul(a0, b0, false);
        let p1 = self.legacy_mul(a1, b1, false);
        let dot = self.compute(op::F_ADD, self.float, &[p0, p1]);
        self.compute(op::F_ADD, self.float, &[dot, c0])
    }

    fn clamp_vector_result(&mut self, alu: Alu, result: VectorResult) -> VectorResult {
        use VectorResult::*;
        match result {
            Scalar(value) if alu.vector_clamp() => Scalar(self.saturate(value)),
            Vector(value) if alu.vector_clamp() => {
                let (zero, one) = (self.vconst([0.0; 4]), self.vconst([1.0; 4]));
                Vector(self.glsl(self.vec4, glsl::N_CLAMP, &[value, zero, one]))
            }
            // Per-channel results are already clamped by compute_channel.
            other => other,
        }
    }

    fn write_vector_result(
        &mut self,
        alu: Alu,
        dest: DestTarget,
        mask: u32,
        result: VectorResult,
    ) -> Result<(), String> {
        use VectorResult::*;
        match result {
            Inactive => Ok(()),
            Channels(values) => self.write_channels(dest, mask, alu.export(), values),
            Scalar(value) => self.write_scalar_target(dest, mask, alu.export(), value),
            Vector(value) => self.write_target(dest, mask, alu.export(), value),
        }
    }

    fn write_channels(
        &mut self,
        dest: DestTarget,
        mask: u32,
        export: bool,
        mut values: [Id; 4],
    ) -> Result<(), String> {
        if !export && self.ssa_registers() {
            let DestTarget::Fixed(index) = dest else {
                return Err("a relative destination outside a loop".into());
            };
            for channel in active_channels(mask) {
                self.write_channel(index, channel, values[channel as usize]);
            }
            return Ok(());
        }
        if mask.is_power_of_two() {
            let value = values[mask.trailing_zeros() as usize];
            return self.write_scalar_target(dest, mask, export, value);
        }
        let zero = self.fconst(0.0);
        for channel in active_channels(!mask) {
            values[channel as usize] = zero;
        }
        let vector = self.compute(op::COMPOSITE_CONSTRUCT, self.vec4, &values);
        self.write_target(dest, mask, export, vector)
    }

    /// Component-wise vector opcodes `0..=14`. `wide` is a vec4 operation; otherwise one channel.
    /// The two translators used to repeat this table, so a vec4 and a scalar lane could drift.
    fn component_wise(&mut self, alu: Alu, mask: u32, [a, b, c]: [Id; 3], wide: bool) -> Id {
        let opcode = alu.vector_opcode();
        let ty = if wide { self.vec4 } else { self.float };
        match opcode {
            0 => self.compute(op::F_ADD, ty, &[a, b]),
            VECTOR_MUL => {
                let product = self.legacy_mul(a, b, wide);
                self.reciprocal_product(alu, mask, [a, b], product, wide)
            }
            2 if a == b => a,
            2 => self.glsl(ty, glsl::N_MAX, &[a, b]),
            3 if a == b => a,
            3 => self.glsl(ty, glsl::N_MIN, &[a, b]),
            // GT and NE of a scalar with itself are zero. The vec4 path keeps the compare
            // so a full-vector result stays the same sequence of SPIR-V operations.
            5 | 7 if !wide && a == b => self.fconst(0.0),
            4..=7 => {
                let compare = COMPARISONS[(opcode - 4) as usize];
                let condition = self.compare(compare, a, b, wide);
                self.select_one(condition, wide)
            }
            8 => self.glsl(ty, glsl::FRACT, &[a]),
            9 => self.glsl(ty, glsl::TRUNC, &[a]),
            10 => self.glsl(ty, glsl::FLOOR, &[a]),
            11 => {
                let product = self.legacy_mul(a, b, wide);
                self.compute(op::F_ADD, ty, &[product, c])
            }
            12..=14 => {
                let zero = if wide {
                    self.vconst([0.0; 4])
                } else {
                    self.fconst(0.0)
                };
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_GREATER_THAN_EQUAL,
                    op::F_ORD_GREATER_THAN,
                ][opcode as usize - 12];
                let condition = self.compare(compare, a, zero, wide);
                self.compute(op::SELECT, ty, &[condition, b, c])
            }
            _ => unreachable!(),
        }
    }

    /// Compute one active lane before committing any co-issued writes.
    fn compute_channel(&mut self, alu: Alu, ch: u32) -> Id {
        let sources = vector_sources(alu, |n| self.source_channel(alu, n, ch));
        let value = self.component_wise(alu, 1 << ch, sources, false);
        if alu.vector_clamp() {
            self.saturate(value)
        } else {
            value
        }
    }

    fn vector_predicate_push(&mut self, opcode: u32, counter: Id, condition: Id) -> Id {
        if CAPTURE_THIS.with(|capture| capture.get()) {
            eprintln!("FREY_VS_CAPTURE: vector predicate push, opcode {opcode}");
        }
        // A nested condition (AMD R600 ISA, PRED_SET*_PUSH; mesa's ir2 emits it for a
        // nested if with the counter in src1 and the condition in src2, as NFS MW's
        // ps 3742ffc4 does): execute where the condition holds and the counter is 0,
        // result 0; else skip, result counter + 1. X of each source.
        let float = self.float;
        let compare = PREDICATE_COMPARISONS[(opcode - PREDICATE_PUSH_FIRST) as usize];
        let zero = self.fconst(0.0);
        let one = self.fconst(1.0);
        let holds = self.compare(compare, condition, zero, false);
        let outermost = self.compare(op::F_ORD_EQUAL, counter, zero, false);
        let boolean = self.boolean;
        let execute = self.compute(op::LOGICAL_AND, boolean, &[holds, outermost]);
        self.store_state(StateRegister::Predicate, execute);
        let deeper = self.compute(op::F_ADD, float, &[counter, one]);
        self.compute(op::SELECT, float, &[execute, zero, deeper])
    }

    fn compute_wide_vector(&mut self, alu: Alu, mask: u32) -> Result<VectorResult, String> {
        use VectorResult::*;
        let opcode = alu.vector_opcode();
        let sources @ [a, b, _] = vector_sources(alu, |n| self.source(alu, n));
        let float = self.float;
        let result = match opcode {
            0..=14 => Vector(self.component_wise(alu, mask, sources, true)),
            dot4::DOT4 => Scalar(self.legacy_dot(a, b, 4)),
            18 => Vector(self.cube(a)),
            19 => {
                let parts = [0, 1, 2, 3].map(|i| self.component(a, i));
                let xy = self.glsl(float, glsl::N_MAX, &[parts[0], parts[1]]);
                let zw = self.glsl(float, glsl::N_MAX, &[parts[2], parts[3]]);
                let maximum = self.glsl(float, glsl::N_MAX, &[xy, zw]);
                Scalar(maximum)
            }
            VECTOR_DISTANCE => {
                let product = self.legacy_mul(a, b, true);
                let parts = [
                    self.fconst(1.0),
                    self.component(product, 1),
                    self.component(a, 2),
                    self.component(b, 3),
                ];
                Vector(self.vector_from_channels(parts))
            }
            VECTOR_KILL_FIRST..=VECTOR_KILL_LAST => {
                let compare = COMPARISONS[(opcode - VECTOR_KILL_FIRST) as usize];
                let condition = self.compare(compare, a, b, true);
                let boolean = self.boolean;
                let any = self.compute(op::ANY, boolean, &[condition]);
                // Only pixel shaders kill; other stages just take the comparison's result
                // (AMD R600 ISA, KILL: "ignored in other program types")
                if !no_kill() && self.stage == Stage::Pixel {
                    self.kill_if(any);
                }
                Vector(self.select_one(condition, true))
            }
            other => {
                return Err(format!(
                    "vector {}",
                    VECTOR_OPCODES.get(other as usize).map_or("?", |o| o.0)
                ))
            }
        };
        Ok(result)
    }

    /// CUBEv: cube map face coordinates of a direction, as AMD's R600 ISA defines CUBE (the
    /// same family): the vector comes in as src1 = (z, z, x, y) (src2 = (y, x, z, z) repeats
    /// it); the result is (tc, sc, 2 * major axis, face id 0..5 for +x -x +y -y +z -z).
    fn cube(&mut self, source: Id) -> Id {
        let (float, boolean) = (self.float, self.boolean);
        let (z, x, y) = (
            self.component(source, 0),
            self.component(source, 2),
            self.component(source, 3),
        );
        let absolute = |builder: &mut Self, v: Id| builder.glsl(float, glsl::F_ABS, &[v]);
        let (ax, ay, az) = (absolute(self, x), absolute(self, y), absolute(self, z));
        let zero = self.fconst(0.0);
        let ge = |builder: &mut Self, a: Id, b: Id| {
            builder.compute(op::F_ORD_GREATER_THAN_EQUAL, boolean, &[a, b])
        };
        let (z_over_x, z_over_y, y_over_x) = (ge(self, az, ax), ge(self, az, ay), ge(self, ay, ax));
        let z_major = self.compute(op::LOGICAL_AND, boolean, &[z_over_x, z_over_y]);
        let (x_positive, y_positive, z_positive) =
            (ge(self, x, zero), ge(self, y, zero), ge(self, z, zero));
        let negate = |builder: &mut Self, v: Id| builder.compute(op::F_NEGATE, float, &[v]);
        let (nx, ny, nz) = (negate(self, x), negate(self, y), negate(self, z));
        let select = |builder: &mut Self, c: Id, a: Id, b: Id| {
            builder.compute(op::SELECT, float, &[c, a, b])
        };
        // Y major unless Z major; X major otherwise
        let tc_y = select(self, y_positive, z, nz);
        let tc_xy = select(self, y_over_x, tc_y, ny);
        let tc = select(self, z_major, ny, tc_xy);
        let sc_z = select(self, z_positive, x, nx);
        let sc_x = select(self, x_positive, nz, z);
        let sc_xy = select(self, y_over_x, x, sc_x);
        let sc = select(self, z_major, sc_z, sc_xy);
        let major_xy = select(self, y_over_x, y, x);
        let major = select(self, z_major, z, major_xy);
        let two = self.fconst(2.0);
        let ma = self.compute(op::F_MUL, float, &[major, two]);
        let face = |builder: &mut Self, positive: Id, plus: f32, minus: f32| {
            let (p, m) = (builder.fconst(plus), builder.fconst(minus));
            builder.compute(op::SELECT, float, &[positive, p, m])
        };
        let (face_x, face_y, face_z) = (
            face(self, x_positive, 0.0, 1.0),
            face(self, y_positive, 2.0, 3.0),
            face(self, z_positive, 4.0, 5.0),
        );
        let face_xy = select(self, y_over_x, face_y, face_x);
        let face_id = select(self, z_major, face_z, face_xy);
        self.vector_from_channels([tc, sc, ma, face_id])
    }

    fn saturate(&mut self, value: Id) -> Id {
        let (zero, one) = (self.fconst(0.0), self.fconst(1.0));
        self.glsl(self.float, glsl::N_CLAMP, &[value, zero, one])
    }
}
