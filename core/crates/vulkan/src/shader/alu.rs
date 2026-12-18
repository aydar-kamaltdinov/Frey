// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! ALU emission. Read both co-issued operations before writing either destination.
//! Instruction semantics and sources are documented in the parent shader module.

use super::*;

/// RETAIN_PREV with no destination keeps PS and reads no operand.
pub(super) fn scalar_active(alu: Alu) -> bool {
    let opcode = alu.scalar_opcode();
    opcode != SCALAR_NONE && (opcode != RETAIN_PREVIOUS || alu.scalar_write_mask() != 0)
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

impl Builder {
    pub(super) fn alu(&mut self, alu: Alu) -> Result<(), String> {
        let source_count = VECTOR_OPCODES[alu.vector_opcode() as usize].1;
        let notes = &mut self.notes;
        questions::alu(alu, source_count, |question| note_once(notes, question));
        if alu.predicate_select() & 2 != 0 {
            let wanted = alu.predicate_select() & 1 != 0;
            return self.when_predicate(wanted, false, |builder| builder.alu_body(alu));
        }
        self.alu_body(alu)
    }

    fn resolve_dest(&self, dest: u32, relative: bool, export: bool) -> Result<DestTarget, String> {
        if export || !relative {
            return Ok(DestTarget::Fixed(dest));
        }
        match self.current_loop_al() {
            LoopAl::Static(loop_index) => {
                let index = dest as i32 + loop_index;
                if !(0..REGISTERS as i32).contains(&index) {
                    return Err(format!("relative destination r{dest} + aL {loop_index}"));
                }
                Ok(DestTarget::Fixed(index as u32))
            }
            LoopAl::Dynamic {
                counter,
                start,
                step,
                count,
            } => {
                for it in 0..count as i32 {
                    let al = start + it * step;
                    let index = dest as i32 + al;
                    if !(0..REGISTERS as i32).contains(&index) {
                        return Err(format!("relative destination r{dest} + aL {al}"));
                    }
                }
                Ok(DestTarget::Relative {
                    base: dest,
                    counter,
                    start,
                    step,
                    count,
                })
            }
        }
    }

    pub(super) fn read_scalar_operands(&mut self, alu: Alu) -> ScalarOperands {
        let scalar_opcode = alu.scalar_opcode();
        if !scalar_active(alu) {
            return ScalarOperands::Inactive;
        }
        if (CONSTANT_SCALAR_FIRST..=CONSTANT_SCALAR_LAST).contains(&scalar_opcode) {
            return ScalarOperands::ConstantOp;
        }
        if scalar_opcode == PREDICATE_CLEAR {
            return ScalarOperands::ClearPredicate;
        }
        let src3 = alu.source(3);
        // `SETGTs -|x|` (`OpFOrdGreaterThan(-|x|, 0.0)`) is `false` for all IEEE-754 floats
        // (`±0.0`, finite, `±Inf`, `NaN`) — `fxc`'s standard scalar `0.0` load idiom.
        if scalar_opcode == SCALAR_SET_GREATER && src3.absolute && src3.negate {
            return ScalarOperands::Folded(0.0);
        }
        let w = self.source_channel(alu, 3, 3);
        let z = if scalar_reads_two_channels(scalar_opcode) {
            self.source_channel(alu, 3, 0)
        } else {
            0
        };
        ScalarOperands::Channels { z, w }
    }

    pub(super) fn emit_coissued_scalar(
        &mut self,
        alu: Alu,
        both_write: u32,
        vector_dest: DestTarget,
        scalar_dest: DestTarget,
        operands: ScalarOperands,
    ) -> Result<(), String> {
        let scalar_opcode = alu.scalar_opcode();
        let is_folded = matches!(operands, ScalarOperands::Folded(_));
        let mut result = match operands {
            ScalarOperands::Inactive => return Ok(()),
            ScalarOperands::Folded(value) => self.fconst(value),
            ScalarOperands::ConstantOp => self.constant_scalar(alu, scalar_opcode),
            ScalarOperands::ClearPredicate => self.scalar_operation(scalar_opcode, 0, 0)?,
            ScalarOperands::Channels { z, w } => self.scalar_operation(scalar_opcode, z, w)?,
        };
        if alu.scalar_clamp() && !is_folded {
            result = self.saturate(result);
        }
        if scalar_opcode != RETAIN_PREVIOUS {
            self.store_previous(result);
        }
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
        let vector_opcode = alu.vector_opcode();
        let (_, source_count) = VECTOR_OPCODES[vector_opcode as usize];
        let both_write = shared_export_mask(alu);
        let vector_mask = alu.vector_write_mask() & !both_write;
        let vector_needs_compute = needs_vector(vector_opcode, vector_mask);
        // Read every source first (before either unit writes), evaluating component-wise
        // vector opcodes per active write-mask lane so dead channels and vec4 shuffles vanish.
        let scalar_ops = self.read_scalar_operands(alu);
        let use_per_channel = vector_needs_compute
            && vector_opcode <= 14
            && (self.ssa_registers() || vector_mask.count_ones() == 1);
        let mut channel_results = [0 as Id; 4];
        let vector_result: Option<(Id, bool)> = if !vector_needs_compute {
            None
        } else if use_per_channel {
            for ch in 0..4 {
                if vector_mask & (1 << ch) == 0 {
                    continue;
                }
                channel_results[ch as usize] = self.compute_channel(alu, source_count, ch);
            }
            None
        } else if vector_opcode == dot4::DOT4 && self.stage == Stage::Vertex {
            Some((self.compensated_dot4_alu(alu), true))
        } else if vector_opcode == 16 {
            let a = self.source_vec3(alu, 1);
            let b = self.source_vec3(alu, 2);
            Some((self.legacy_dot_vec3(a, b), true))
        } else if vector_opcode == 17 {
            let a0 = self.source_channel(alu, 1, 0);
            let a1 = self.source_channel(alu, 1, 1);
            let b0 = self.source_channel(alu, 2, 0);
            let b1 = self.source_channel(alu, 2, 1);
            let c0 = self.source_channel(alu, 3, 0);
            let p0 = self.legacy_mul(a0, b0, false);
            let p1 = self.legacy_mul(a1, b1, false);
            let float = self.float;
            let dot = self.compute(op::F_ADD, float, &[p0, p1]);
            Some((self.compute(op::F_ADD, float, &[dot, c0]), true))
        } else if (PREDICATE_PUSH_FIRST..=PREDICATE_PUSH_LAST).contains(&vector_opcode) {
            let counter = self.source_channel(alu, 1, 0);
            let cond = self.source_channel(alu, 2, 0);
            Some((
                self.vector_predicate_push(vector_opcode, counter, cond),
                true,
            ))
        } else {
            let [a, b, c] = [1, 2, 3].map(|n| {
                if n <= source_count {
                    self.source(alu, n)
                } else {
                    0
                }
            });
            let (mut value, scalar) = self.vector_operation(vector_opcode, a, b, c)?;
            if vector_opcode == VECTOR_MUL {
                value = self.reciprocal_product(alu, vector_mask, [a, b], value, true);
            }
            Some((value, scalar))
        };
        if both_write != 0 {
            let one = self.vconst([1.0; 4]);
            self.write_target(vector_dest, both_write, true, one)?;
        }
        if use_per_channel && vector_mask != 0 {
            if !alu.export() && self.ssa_registers() {
                // Registers are SSA values only outside loops, where no destination is
                // relative to aL
                let DestTarget::Fixed(index) = vector_dest else {
                    return Err("a relative destination outside a loop".into());
                };
                for ch in 0..4 {
                    if vector_mask & (1 << ch) != 0 {
                        self.write_channel(index, ch, channel_results[ch as usize]);
                    }
                }
            } else if vector_mask.count_ones() == 1 {
                let ch = vector_mask.trailing_zeros() as usize;
                self.write_scalar_target(
                    vector_dest,
                    vector_mask,
                    alu.export(),
                    channel_results[ch],
                )?;
            } else {
                let zero = self.fconst(0.0);
                for ch in 0..4 {
                    if vector_mask & (1 << ch) == 0 {
                        channel_results[ch] = zero;
                    }
                }
                let vec4 = self.vec4;
                let vector = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &channel_results);
                self.write_target(vector_dest, vector_mask, alu.export(), vector)?;
            }
        } else if let Some((mut result, is_scalar)) = vector_result {
            if is_scalar {
                if alu.vector_clamp() {
                    result = self.saturate(result);
                }
                self.write_scalar_target(vector_dest, vector_mask, alu.export(), result)?;
            } else {
                if alu.vector_clamp() {
                    let (zero, one) = (self.vconst([0.0; 4]), self.vconst([1.0; 4]));
                    let vec4 = self.vec4;
                    result = self.glsl(vec4, glsl::N_CLAMP, &[result, zero, one]);
                }
                self.write_target(vector_dest, vector_mask, alu.export(), result)?;
            }
        }
        self.emit_coissued_scalar(alu, both_write, vector_dest, scalar_dest, scalar_ops)
    }

    /// Component-wise vector opcodes `0..=14`. `wide` is a vec4 operation; otherwise one channel.
    /// The two translators used to repeat this table, so a vec4 and a scalar lane could drift.
    fn component_wise(&mut self, opcode: u32, a: Id, b: Id, c: Id, wide: bool) -> Id {
        let ty = if wide { self.vec4 } else { self.float };
        match opcode {
            0 => self.compute(op::F_ADD, ty, &[a, b]),
            1 => self.legacy_mul(a, b, wide),
            2 if a == b => a,
            2 => self.glsl(ty, glsl::N_MAX, &[a, b]),
            3 if a == b => a,
            3 => self.glsl(ty, glsl::N_MIN, &[a, b]),
            // GT and NE of a scalar with itself are zero. The vec4 path keeps the compare
            // so a full-vector result stays the same sequence of SPIR-V operations.
            5 | 7 if !wide && a == b => self.fconst(0.0),
            4..=7 => {
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_GREATER_THAN,
                    op::F_ORD_GREATER_THAN_EQUAL,
                    op::F_ORD_NOT_EQUAL,
                ][opcode as usize - 4];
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
    fn compute_channel(&mut self, alu: Alu, source_count: u32, ch: u32) -> Id {
        let vector_opcode = alu.vector_opcode();
        let [a, b, c] = [1, 2, 3].map(|n| {
            if n <= source_count {
                self.source_channel(alu, n, ch)
            } else {
                0
            }
        });
        let mut val = self.component_wise(vector_opcode, a, b, c, false);
        if vector_opcode == VECTOR_MUL {
            val = self.reciprocal_product(alu, 1 << ch, [a, b], val, false);
        }
        if alu.vector_clamp() {
            val = self.saturate(val);
        }
        val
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
        let compare = [
            op::F_ORD_EQUAL,
            op::F_ORD_NOT_EQUAL,
            op::F_ORD_GREATER_THAN,
            op::F_ORD_GREATER_THAN_EQUAL,
        ][(opcode - PREDICATE_PUSH_FIRST) as usize];
        let zero = self.fconst(0.0);
        let one = self.fconst(1.0);
        let holds = self.compare(compare, condition, zero, false);
        let outermost = self.compare(op::F_ORD_EQUAL, counter, zero, false);
        let boolean = self.boolean;
        let execute = self.compute(op::LOGICAL_AND, boolean, &[holds, outermost]);
        self.store_predicate(execute);
        let deeper = self.compute(op::F_ADD, float, &[counter, one]);
        self.compute(op::SELECT, float, &[execute, zero, deeper])
    }

    fn vector_operation(&mut self, opcode: u32, a: Id, b: Id, c: Id) -> Result<(Id, bool), String> {
        let vec4 = self.vec4;
        let float = self.float;
        let result = match opcode {
            0..=14 => (self.component_wise(opcode, a, b, c, true), false),
            15 => (self.legacy_dot(a, b, 4), true),
            18 => (self.cube(a), false),
            19 => {
                let parts = [0, 1, 2, 3].map(|i| self.component(a, i));
                let xy = self.glsl(float, glsl::N_MAX, &[parts[0], parts[1]]);
                let zw = self.glsl(float, glsl::N_MAX, &[parts[2], parts[3]]);
                let maximum = self.glsl(float, glsl::N_MAX, &[xy, zw]);
                (maximum, true)
            }
            VECTOR_DISTANCE => {
                let product = self.legacy_mul(a, b, true);
                let parts = [
                    self.fconst(1.0),
                    self.component(product, 1),
                    self.component(a, 2),
                    self.component(b, 3),
                ];
                (self.compute(op::COMPOSITE_CONSTRUCT, vec4, &parts), false)
            }
            VECTOR_KILL_FIRST..=VECTOR_KILL_LAST => {
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_GREATER_THAN,
                    op::F_ORD_GREATER_THAN_EQUAL,
                    op::F_ORD_NOT_EQUAL,
                ][opcode as usize - 24];
                let condition = self.compare(compare, a, b, true);
                let boolean = self.boolean;
                let any = self.compute(op::ANY, boolean, &[condition]);
                // Only pixel shaders kill; other stages just take the comparison's result
                // (AMD R600 ISA, KILL: "ignored in other program types")
                if !no_kill() && self.stage == Stage::Pixel {
                    self.kill_if(any);
                }
                (self.select_one(condition, true), false)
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

    /// RECIP_FF and RECIPSQ_FF: an infinite result (a zero operand) is 0, not the largest float
    /// of the _CLAMP variants (AMD R600 ISA, RECIP_FF / RECIPSQRT_FF: "+-INFINITY becomes
    /// +-ZERO"). `value` is the clamped result of the other variants, taken unless `applies`.
    fn fixed_function_zero(&mut self, applies: bool, operand: Id, value: Id) -> Id {
        if !applies {
            return value;
        }
        let (float, zero) = (self.float, self.fconst(0.0));
        let divides_by_zero = self.compare(op::F_ORD_EQUAL, operand, zero, false);
        self.compute(op::SELECT, float, &[divides_by_zero, zero, value])
    }

    /// MUL/ADD/SUB_CONST_0/1: a constant channel with a register channel, decoded by
    /// `Alu::constant_scalar_operands`. Read this way the game's shaders make sense: R7 =
    /// C5.yxz * R1.y next to R10 = C6.yxz * R1.y (vs 0fa57320), pow() as exp(C12.x * log x),
    /// Schlick's Fresnel C5.x + R7.y next to C5.y + R1.x and C5.z + R1.y (car paint ps
    /// b8b2790c), clamp(C254.y * R7.x) with R7.x = N.L (ps 1ff73a4e). SUB is constant -
    /// register, and src3's negate bit negates its result (register - constant) rather than the
    /// constant: in Fable II, 1 - fog in its terrain's alpha (ps 57738d98, no negate; register -
    /// constant left the ground black), C78.y - depth and, negated, depth - C78.z for depth of
    /// field's near and far ranges (ps 40c30db0; -C - R left its fog out).
    /// ADD takes the same rule, -(constant + register): Forza Horizon 2's far shadow cascades
    /// (ps 793cd355, 6fd21975) size their filter by `0.25 * (next row's depth + ADD_CONST)`
    /// with the negated ADD_CONST of 0.5 and this row's depth, a depth slope minus 0.5 only
    /// when the sum is negated; -C + R gave depth sums, always the widest filter, and washed
    /// the far shadows out. The compiler's choice of forms agrees: of that title's 2500 such
    /// operations no MUL is negated (the sign folds into the constant), 413 SUBs are (register -
    /// constant: its alpha tests are `SUB_CONST -C255.x, alpha` then KILLGT 0 > result) and only
    /// 4 ADDs, the one form no other spelling gives; -C + R or C - R would be SUBs.
    fn constant_scalar(&mut self, alu: Alu, opcode: u32) -> Id {
        let float = self.float;
        let operands = alu.constant_scalar_operands();
        let mut a = self.load_constant_channel(
            operands.constant,
            ConstantAddress::Absolute,
            operands.constant_channel,
        );
        let b = self.load_register_channel(operands.register, operands.register_channel);
        let subtract = opcode - CONSTANT_SCALAR_FIRST >= 4;
        if subtract {
            return match operands.negate {
                false => self.compute(op::F_SUB, float, &[a, b]),
                true => self.compute(op::F_SUB, float, &[b, a]),
            };
        }
        if opcode - CONSTANT_SCALAR_FIRST >= 2 {
            let sum = self.compute(op::F_ADD, float, &[a, b]);
            return match operands.negate {
                false => sum,
                true => self.compute(op::F_NEGATE, float, &[sum]),
            };
        }
        if operands.negate {
            a = self.compute(op::F_NEGATE, float, &[a]);
        }
        self.legacy_mul(a, b, false)
    }

    /// CUBEv: cube map face coordinates of a direction, as AMD's R600 ISA defines CUBE (the
    /// same family): the vector comes in as src1 = (z, z, x, y) (src2 = (y, x, z, z) repeats
    /// it); the result is (tc, sc, 2 * major axis, face id 0..5 for +x -x +y -y +z -z).
    fn cube(&mut self, source: Id) -> Id {
        let (float, boolean, vec4) = (self.float, self.boolean, self.vec4);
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
        self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[tc, sc, ma, face_id])
    }

    fn saturate(&mut self, value: Id) -> Id {
        let (zero, one) = (self.fconst(0.0), self.fconst(1.0));
        self.glsl(self.float, glsl::N_CLAMP, &[value, zero, one])
    }

    fn scalar_operation(&mut self, opcode: u32, z: Id, w: Id) -> Result<Id, String> {
        let float = self.float;
        // One operand from W; two from X and W. Mesa's ir2 lays two operands out A, B, A, B
        // ("hardware seems to take from ZW"), which X and W read the same way; NFS MW's
        // shaders (Microsoft's compiler) lay them out A, A, B, B: `MULs C44.xxww`,
        // `C44.yyww`, `C44.zzww` in vs 370481 are the tint C44.xyz * C44.w only when read
        // from X and W (from Z and W all three were C44.w * C44.w, and lighting came out
        // several times too bright: white trees and signs)
        let a = w;
        let previous = if matches!(opcode, 1 | 3 | 26) {
            self.load_previous()
        } else {
            0
        };
        let zero = self.fconst(0.0);
        let one = self.fconst(1.0);
        let result = match opcode {
            0 => self.compute(op::F_ADD, float, &[z, w]),
            1 => self.compute(op::F_ADD, float, &[a, previous]),
            2 => self.legacy_mul(z, w, false),
            3 => self.legacy_mul(a, previous, false),
            5 if z == w => z,
            5 => self.glsl(float, glsl::N_MAX, &[z, w]),
            6 if z == w => z,
            6 => self.glsl(float, glsl::N_MIN, &[z, w]),
            7..=10 => {
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_GREATER_THAN,
                    op::F_ORD_GREATER_THAN_EQUAL,
                    op::F_ORD_NOT_EQUAL,
                ][opcode as usize - 7];
                let condition = self.compare(compare, a, zero, false);
                self.select_one(condition, false)
            }
            PREDICATE_SET_FIRST..=PREDICATE_SET_LAST => {
                if CAPTURE_THIS.with(|capture| capture.get()) {
                    eprintln!("FREY_VS_CAPTURE: scalar predicate set, opcode {opcode}");
                }
                // The predicate takes the comparison; the result is 0 where it holds, else 1
                // (AMD R600 ISA, PRED_SET*: same family, single operand against 0 here)
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_NOT_EQUAL,
                    op::F_ORD_GREATER_THAN,
                    op::F_ORD_GREATER_THAN_EQUAL,
                ][(opcode - PREDICATE_SET_FIRST) as usize];
                let condition = self.compare(compare, a, zero, false);
                self.store_predicate(condition);
                self.compute(op::SELECT, float, &[condition, zero, one])
            }
            MOVE_ADDRESS | MOVE_ADDRESS_FLOOR => {
                // MOVA rounds as floor(x + 0.5) (AMD R600 ISA, MOVA), MOVA_FLOOR as floor(x)
                let operand = if opcode == MOVE_ADDRESS {
                    let half = self.fconst(0.5);
                    self.compute(op::F_ADD, float, &[a, half])
                } else {
                    a
                };
                let rounded = self.glsl(float, glsl::FLOOR, &[operand]);
                let int = self.int;
                let whole = self.compute(op::CONVERT_F_TO_S, int, &[rounded]);
                let (low, high) = (
                    self.m.int_constant(ADDRESS_MIN),
                    self.m.int_constant(ADDRESS_MAX),
                );
                let address = self.glsl(int, glsl::S_CLAMP, &[whole, low, high]);
                self.store_address(address);
                self.compute(op::CONVERT_S_TO_F, float, &[address])
            }
            PREDICATE_INVERT => {
                // 1 → 0 and execute; else skip, 0 → 1, other values kept
                let condition = self.compare(op::F_ORD_EQUAL, a, one, false);
                self.store_predicate(condition);
                let boolean = self.boolean;
                let was_zero = self.compute(op::F_ORD_EQUAL, boolean, &[a, zero]);
                let skipped = self.compute(op::SELECT, float, &[was_zero, one, a]);
                self.compute(op::SELECT, float, &[condition, zero, skipped])
            }
            PREDICATE_POP => {
                // Leaves one nesting level (R600's POP with one level; NFS MW's ps 3742ffc4
                // closes PUSH / INV with it): a counter <= 1 executes with 0, a deeper one
                // skips with counter - 1
                let condition = self.compare(op::F_ORD_LESS_THAN_EQUAL, a, one, false);
                self.store_predicate(condition);
                let outer = self.compute(op::F_SUB, float, &[a, one]);
                self.compute(op::SELECT, float, &[condition, zero, outer])
            }
            PREDICATE_CLEAR => {
                let false_value = self.m.bool_constant(false);
                self.store_predicate(false_value);
                self.fconst(f32::MAX)
            }
            PREDICATE_RESTORE => {
                let condition = self.compare(op::F_ORD_EQUAL, a, zero, false);
                self.store_predicate(condition);
                self.compute(op::SELECT, float, &[condition, zero, a])
            }
            11 => self.glsl(float, glsl::FRACT, &[a]),
            12 => self.glsl(float, glsl::TRUNC, &[a]),
            13 => self.glsl(float, glsl::FLOOR, &[a]),
            14 => {
                let val = self.glsl(float, glsl::EXP2, &[a]);
                let hi = self.fconst(f32::MAX);
                self.glsl(float, glsl::N_CLAMP, &[val, zero, hi])
            }
            15 | 16 => {
                // Clamp -Inf (log2(0)) and NaN to ±FLT_MAX (AMD R600 LOG_CLAMP) so `0 * x` stays 0.
                let val = self.glsl(float, glsl::LOG2, &[a]);
                let (lo, hi) = (self.fconst(-f32::MAX), self.fconst(f32::MAX));
                self.glsl(float, glsl::N_CLAMP, &[val, lo, hi])
            }
            17 | 18 | 19 => {
                // Clamp ±Inf (1/0) and NaN to ±FLT_MAX (AMD R600 RECIP_CLAMP).
                let val = self.compute(op::F_DIV, float, &[one, a]);
                let (lo, hi) = (self.fconst(-f32::MAX), self.fconst(f32::MAX));
                let clamped = self.glsl(float, glsl::N_CLAMP, &[val, lo, hi]);
                self.fixed_function_zero(opcode == 18, a, clamped)
            }
            20 | 21 | 22 => {
                // Clamp +Inf (rsqrt(0)) and NaN to [0, FLT_MAX] (AMD R600 RECIPSQ_CLAMP).
                let val = self.glsl(float, glsl::INVERSE_SQRT, &[a]);
                let hi = self.fconst(f32::MAX);
                let clamped = self.glsl(float, glsl::N_CLAMP, &[val, zero, hi]);
                self.fixed_function_zero(opcode == 21, a, clamped)
            }
            // The operand from W minus the one from X: Beyond Good & Evil HD's linear fog
            // takes 1 / (end - start) from `SUBs C4.xxyy` with C4 = (start 0, end 5000); X - W
            // gave a negative factor and every surface came out the fog colour
            25 => self.compute(op::F_SUB, float, &[w, z]),
            26 => self.compute(op::F_SUB, float, &[a, previous]),
            SCALAR_KILL_FIRST..=SCALAR_KILL_LAST => {
                let (compare, reference) = match opcode {
                    35 => (op::F_ORD_EQUAL, zero),
                    36 => (op::F_ORD_GREATER_THAN, zero),
                    37 => (op::F_ORD_GREATER_THAN_EQUAL, zero),
                    38 => (op::F_ORD_NOT_EQUAL, zero),
                    _ => (op::F_ORD_EQUAL, one),
                };
                let condition = self.compare(compare, a, reference, false);
                if self.stage == Stage::Pixel {
                    self.kill_if(condition);
                }
                self.select_one(condition, false)
            }
            40 => {
                // Clamp NaN (sqrt(neg)) to [0, FLT_MAX]; every finite non-negative sqrt is exact.
                let val = self.glsl(float, glsl::SQRT, &[a]);
                let hi = self.fconst(f32::MAX);
                self.glsl(float, glsl::N_CLAMP, &[val, zero, hi])
            }
            48 => self.glsl(float, glsl::SIN, &[a]),
            49 => self.glsl(float, glsl::COS, &[a]),
            // RETAIN_PREV: the operand passes through and PS keeps its value (see `alu`). As
            // "the previous scalar" it squared NFS MW's movies: their pixel shader writes
            // export0.w with it from C0 (a fade, 1.0) and blends by source alpha, while PS
            // still held luma
            50 => a,
            other => return Err(format!("scalar {}", SCALAR_OPCODES[other as usize])),
        };
        Ok(result)
    }
}
