// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Xenos scalar ALU operations. The caller handles co-issue and writeback.

use super::*;

impl Builder {
    pub(super) fn scalar_operation(&mut self, opcode: u32, x: Id, w: Id) -> Result<Id, String> {
        // One operand from W; two from X and W. Mesa's ir2 lays two operands out A, B, A, B
        // ("hardware seems to take from ZW"), which X and W read the same way; NFS MW's
        // shaders (Microsoft's compiler) lay them out A, A, B, B: `MULs C44.xxww`,
        // `C44.yyww`, `C44.zzww` in vs 370481 are the tint C44.xyz * C44.w only when read
        // from X and W (from Z and W all three were C44.w * C44.w, and lighting came out
        // several times too bright: white trees and signs)
        let float = self.float;
        let zero = self.fconst(0.0);
        let one = self.fconst(1.0);
        let result = match opcode {
            SCALAR_ADD => self.compute(op::F_ADD, float, &[x, w]),
            SCALAR_MULTIPLY => self.legacy_mul(x, w, false),
            1 | 3 | 26 => self.with_previous(opcode, w),
            SCALAR_MAX | SCALAR_MIN if x == w => x,
            SCALAR_MAX => self.glsl(float, glsl::N_MAX, &[x, w]),
            SCALAR_MIN => self.glsl(float, glsl::N_MIN, &[x, w]),
            7..=10 => {
                let compare = COMPARISONS[(opcode - 7) as usize];
                let condition = self.compare(compare, w, zero, false);
                self.select_one(condition, false)
            }
            11 => self.glsl(float, glsl::FRACT, &[w]),
            12 => self.glsl(float, glsl::TRUNC, &[w]),
            13 => self.glsl(float, glsl::FLOOR, &[w]),
            14..=22 | SCALAR_SQUARE_ROOT => self.finite_math(opcode, w, zero, one),
            MOVE_ADDRESS | MOVE_ADDRESS_FLOOR => self.move_address(opcode, w),
            // The operand from W minus the one from X: Beyond Good & Evil HD's linear fog
            // takes 1 / (end - start) from `SUBs C4.xxyy` with C4 = (start 0, end 5000); X - W
            // gave a negative factor and every surface came out the fog colour
            SCALAR_SUBTRACT => self.compute(op::F_SUB, float, &[w, x]),
            PREDICATE_SET_FIRST..=PREDICATE_POP | PREDICATE_RESTORE => {
                self.scalar_predicate(opcode, w, zero, one)
            }
            SCALAR_KILL_FIRST..=SCALAR_KILL_LAST => self.scalar_kill(opcode, w, zero, one),
            SCALAR_SINE => self.glsl(float, glsl::SIN, &[w]),
            49 => self.glsl(float, glsl::COS, &[w]),
            // RETAIN_PREV: the operand passes through and PS keeps its value (see `alu`). As
            // "the previous scalar" it squared NFS MW's movies: their pixel shader writes
            // export0.w with it from C0 (a fade, 1.0) and blends by source alpha, while PS
            // still held luma
            RETAIN_PREVIOUS => w,
            other => return Err(format!("scalar {}", SCALAR_OPCODES[other as usize])),
        };
        Ok(result)
    }

    fn with_previous(&mut self, opcode: u32, w: Id) -> Id {
        let previous = self.load_state(StateRegister::Previous);
        match opcode {
            1 => self.compute(op::F_ADD, self.float, &[w, previous]),
            3 => self.legacy_mul(w, previous, false),
            26 => self.compute(op::F_SUB, self.float, &[w, previous]),
            _ => unreachable!(),
        }
    }

    /// MOVA rounds as floor(x + 0.5), MOVA_FLOOR as floor(x) (AMD R600 ISA).
    fn move_address(&mut self, opcode: u32, value: Id) -> Id {
        let operand = if opcode == MOVE_ADDRESS {
            let half = self.fconst(0.5);
            self.compute(op::F_ADD, self.float, &[value, half])
        } else {
            value
        };
        let rounded = self.glsl(self.float, glsl::FLOOR, &[operand]);
        let whole = self.compute(op::CONVERT_F_TO_S, self.int, &[rounded]);
        let low = self.m.int_constant(ADDRESS_MIN);
        let high = self.m.int_constant(ADDRESS_MAX);
        let address = self.glsl(self.int, glsl::S_CLAMP, &[whole, low, high]);
        self.store_state(StateRegister::Address, address);
        self.compute(op::CONVERT_S_TO_F, self.float, &[address])
    }

    pub(super) fn clear_predicate(&mut self) -> Id {
        let disabled = self.m.bool_constant(false);
        self.store_state(StateRegister::Predicate, disabled);
        self.fconst(f32::MAX)
    }

    /// The predicate decides execution. The scalar result is zero for active
    /// lanes and the nesting counter for skipped lanes (AMD R600 PRED_SET*).
    fn scalar_predicate(&mut self, opcode: u32, counter: Id, zero: Id, one: Id) -> Id {
        let (compare, reference) = match opcode {
            PREDICATE_SET_FIRST..=PREDICATE_SET_LAST => {
                if CAPTURE_THIS.with(|capture| capture.get()) {
                    eprintln!("FREY_VS_CAPTURE: scalar predicate set, opcode {opcode}");
                }
                (
                    PREDICATE_COMPARISONS[(opcode - PREDICATE_SET_FIRST) as usize],
                    zero,
                )
            }
            PREDICATE_INVERT => (op::F_ORD_EQUAL, one),
            PREDICATE_POP => (op::F_ORD_LESS_THAN_EQUAL, one),
            PREDICATE_RESTORE => (op::F_ORD_EQUAL, zero),
            _ => unreachable!(),
        };
        let active = self.compare(compare, counter, reference, false);
        self.store_state(StateRegister::Predicate, active);
        let skipped = match opcode {
            PREDICATE_INVERT => {
                let was_zero = self.compute(op::F_ORD_EQUAL, self.boolean, &[counter, zero]);
                self.compute(op::SELECT, self.float, &[was_zero, one, counter])
            }
            PREDICATE_POP => self.compute(op::F_SUB, self.float, &[counter, one]),
            PREDICATE_RESTORE => counter,
            _ => one,
        };
        self.compute(op::SELECT, self.float, &[active, zero, skipped])
    }

    fn scalar_kill(&mut self, opcode: u32, value: Id, zero: Id, one: Id) -> Id {
        let (compare, reference) = if opcode == SCALAR_KILL_LAST {
            (op::F_ORD_EQUAL, one)
        } else {
            (COMPARISONS[(opcode - SCALAR_KILL_FIRST) as usize], zero)
        };
        let condition = self.compare(compare, value, reference, false);
        if self.stage == Stage::Pixel {
            self.kill_if(condition);
        }
        self.select_one(condition, false)
    }

    /// Keep infinities and NaNs out of subsequent products. Only LOG and
    /// RECIP can return negative values. RECIP_FF and RECIPSQ_FF return zero
    /// for a zero operand instead of the clamped infinity (AMD R600 ISA).
    fn finite_math(&mut self, opcode: u32, w: Id, zero: Id, one: Id) -> Id {
        let float = self.float;
        let value = match opcode {
            14 => self.glsl(float, glsl::EXP2, &[w]),
            15 | 16 => self.glsl(float, glsl::LOG2, &[w]),
            17..=19 => self.compute(op::F_DIV, float, &[one, w]),
            20..=22 => self.glsl(float, glsl::INVERSE_SQRT, &[w]),
            SCALAR_SQUARE_ROOT => self.glsl(float, glsl::SQRT, &[w]),
            _ => unreachable!(),
        };
        let low = if matches!(opcode, 15..=19) {
            self.fconst(-f32::MAX)
        } else {
            zero
        };
        let high = self.fconst(f32::MAX);
        let clamped = self.glsl(float, glsl::N_CLAMP, &[value, low, high]);
        if !matches!(opcode, 18 | 21) {
            return clamped;
        }
        let divides_by_zero = self.compare(op::F_ORD_EQUAL, w, zero, false);
        self.compute(op::SELECT, float, &[divides_by_zero, zero, clamped])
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
    pub(super) fn constant_scalar(&mut self, alu: Alu, opcode: u32) -> Id {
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
}
