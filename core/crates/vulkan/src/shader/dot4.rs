// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Compensated four-term vertex dot products. SIMD lanes may evaluate independent
//! corrections or independent guest instructions; each result keeps its rounding order.

use super::*;

pub(super) const DOT4: u32 = 15;

pub(super) fn writes_predicate_alu(alu: Alu) -> bool {
    (PREDICATE_PUSH_FIRST..=PREDICATE_PUSH_LAST).contains(&alu.vector_opcode())
        || (PREDICATE_SET_FIRST..=PREDICATE_RESTORE).contains(&alu.scalar_opcode())
}

fn scalar_is_active(alu: Alu) -> bool {
    let op = alu.scalar_opcode();
    op != SCALAR_NONE && !(op == RETAIN_PREVIOUS && alu.scalar_write_mask() == 0)
}

fn row_eligible(
    alu: Alu,
    exports: bool,
    ignore_predicate: bool,
    pending_vchannels: &mut [u8; REGISTERS as usize],
) -> bool {
    let scalar_opcode = alu.scalar_opcode();
    let basic = alu.vector_opcode() == DOT4
        && alu.export() == exports
        && (!exports || matches!(alu.vector_dest(), 0..=15 | 62))
        && alu.vector_write_mask().count_ones() == 1
        && (ignore_predicate || alu.predicate_select() & 2 == 0)
        && !alu.vector_dest_relative()
        && !alu.scalar_dest_relative()
        && !writes_predicate_alu(alu)
        && !is_scalar_kill(scalar_opcode);
    if !basic {
        return false;
    }
    if exports {
        return !alu.has_relative_constant()
            && alu.scalar_write_mask() == 0
            && matches!(scalar_opcode, RETAIN_PREVIOUS | SCALAR_NONE);
    }
    // All vector operands are latched before deferred vector destinations are written.
    // A later row reading a channel queued by an earlier row's DOT4 must stop the batch.
    for number in [1, 2] {
        let src = alu.source(number);
        if src.temporary {
            let read_mask = src
                .channels()
                .iter()
                .fold(0u8, |mask, &ch| mask | (1u8 << ch));
            if pending_vchannels[src.index as usize] & read_mask != 0 {
                return false;
            }
        }
    }
    let scalar_active = scalar_is_active(alu);
    if scalar_active {
        if (CONSTANT_SCALAR_FIRST..=CONSTANT_SCALAR_LAST).contains(&scalar_opcode) {
            let ops = alu.constant_scalar_operands();
            if pending_vchannels[ops.register as usize] & (1u8 << ops.register_channel) != 0 {
                return false;
            }
        } else if scalar_opcode != PREDICATE_CLEAR {
            let src3 = alu.source(3);
            if src3.temporary {
                let ch = src3.channels();
                let mut read_mask = 1u8 << ch[3];
                if scalar_reads_two_channels(scalar_opcode) {
                    read_mask |= 1u8 << ch[0];
                }
                if pending_vchannels[src3.index as usize] & read_mask != 0 {
                    return false;
                }
            }
        }
    }
    let next_v = pending_vchannels[alu.vector_dest() as usize] | (alu.vector_write_mask() as u8);
    let smask = alu.scalar_write_mask() as u8;
    if scalar_active && smask != 0 {
        let target_pending = if alu.scalar_dest() == alu.vector_dest() {
            next_v
        } else {
            pending_vchannels[alu.scalar_dest() as usize]
        };
        if target_pending & smask != 0 {
            return false;
        }
    }
    pending_vchannels[alu.vector_dest() as usize] = next_v;
    true
}

fn independent_rows(slots: &[Slot], sequence: u32) -> usize {
    let mut pending_vchannels = [0u8; REGISTERS as usize];
    let exports = slots.first().is_some_and(|&slot| Alu(slot).export());
    slots
        .iter()
        .take(4)
        .enumerate()
        .take_while(|&(i, slot)| {
            sequence >> (2 * i) & 3 == 0
                && row_eligible(Alu(*slot), exports, false, &mut pending_vchannels)
        })
        .count()
}

fn independent_pair_rows(pairs: &[(Option<bool>, Alu)], ignore_predicate: bool) -> usize {
    let Some(&(first_mask, first_alu)) = pairs.first() else {
        return 0;
    };
    let exports = first_alu.export();
    let mut pending_vchannels = [0u8; REGISTERS as usize];
    pairs
        .iter()
        .take(4)
        .take_while(|&&(mask, alu)| {
            mask == first_mask
                && row_eligible(alu, exports, ignore_predicate, &mut pending_vchannels)
        })
        .count()
}

impl Builder {
    fn precise_binary(&mut self, opcode: u16, ty: Id, left: Id, right: Id) -> Id {
        let result = self.compute(opcode, ty, &[left, right]);
        let index = result as usize;
        if index >= self.no_contraction.len() {
            self.no_contraction.resize(index + 1, false);
        }
        self.no_contraction[index] = true;
        result
    }

    fn compensated_dot4_products(&mut self, [p0, p1, p2, p3]: [Id; 4]) -> Id {
        let (float, vec3) = (self.float, self.m.vector(self.float, 3));
        let s01 = self.precise_binary(op::F_ADD, float, p0, p1);
        let s23 = self.precise_binary(op::F_ADD, float, p2, p3);
        let sum = self.precise_binary(op::F_ADD, float, s01, s23);

        let left = self.compute(op::COMPOSITE_CONSTRUCT, vec3, &[p0, p2, s01]);
        let right = self.compute(op::COMPOSITE_CONSTRUCT, vec3, &[p1, p3, s23]);
        let sums = self.compute(op::COMPOSITE_CONSTRUCT, vec3, &[s01, s23, sum]);
        let errors = self.sum_residual(vec3, sums, left, right);
        let [e01, e23, e] = [0, 1, 2].map(|lane| self.component(errors, lane));
        let pair_error = self.precise_binary(op::F_ADD, float, e01, e23);
        let error = self.precise_binary(op::F_ADD, float, pair_error, e);
        self.precise_binary(op::F_ADD, float, sum, error)
    }

    /// The same three Knuth TwoSum residuals, evaluated componentwise. Each residual
    /// depends only on its input pair and rounded sum. The final correction keeps its
    /// scalar addition order, including cancellation and the signs of zero.
    pub(super) fn compensated_dot4(&mut self, a: Id, b: Id) -> Id {
        let products = self.precise_binary(op::F_MUL, self.vec4, a, b);
        let lanes = [0, 1, 2, 3].map(|lane| self.component(products, lane));
        self.compensated_dot4_products(lanes)
    }

    /// Direct scalar-channel `DOT4v` lowering avoiding `vec4` operand shuffles and extracts.
    pub(super) fn compensated_dot4_alu(&mut self, alu: Alu) -> Id {
        let float = self.float;
        let products = [0, 1, 2, 3].map(|ch| {
            let a = self.source_channel(alu, 1, ch);
            let b = self.source_channel(alu, 2, ch);
            self.precise_binary(op::F_MUL, float, a, b)
        });
        self.compensated_dot4_products(products)
    }

    fn sum_residual(&mut self, ty: Id, sums: Id, left: Id, right: Id) -> Id {
        let right_part = self.precise_binary(op::F_SUB, ty, sums, left);
        let left_part = self.precise_binary(op::F_SUB, ty, sums, right_part);
        let left_error = self.precise_binary(op::F_SUB, ty, left, left_part);
        let right_error = self.precise_binary(op::F_SUB, ty, right, right_part);
        self.precise_binary(op::F_ADD, ty, left_error, right_error)
    }

    fn emit_dot4_rows(&mut self, rows: &[Alu]) -> Result<(), String> {
        let count = rows.len();
        let mut a_cols = [[0 as Id; 4]; 4];
        let mut b_cols = [[0 as Id; 4]; 4];
        for (lane, &alu) in rows.iter().enumerate() {
            questions::alu(alu, 2, |question| note_once(&mut self.notes, question));
            for ch in 0..4 {
                a_cols[ch][lane] = self.source_channel(alu, 1, ch as u32);
                b_cols[ch][lane] = self.source_channel(alu, 2, ch as u32);
            }
            if !alu.export() {
                let scalar_ops = self.read_scalar_operands(alu);
                self.emit_coissued_scalar(
                    alu,
                    0,
                    DestTarget::Fixed(alu.vector_dest()),
                    DestTarget::Fixed(alu.scalar_dest()),
                    scalar_ops,
                )?;
            }
        }
        let ty = self.m.vector(self.float, count as u32);
        let [p0, p1, p2, p3] = [0, 1, 2, 3].map(|ch| {
            let col_a = self.compute(op::COMPOSITE_CONSTRUCT, ty, &a_cols[ch][..count]);
            let col_b = self.compute(op::COMPOSITE_CONSTRUCT, ty, &b_cols[ch][..count]);
            self.precise_binary(op::F_MUL, ty, col_a, col_b)
        });
        let s01 = self.precise_binary(op::F_ADD, ty, p0, p1);
        let s23 = self.precise_binary(op::F_ADD, ty, p2, p3);
        let sum = self.precise_binary(op::F_ADD, ty, s01, s23);
        let e01 = self.sum_residual(ty, s01, p0, p1);
        let e23 = self.sum_residual(ty, s23, p2, p3);
        let e = self.sum_residual(ty, sum, s01, s23);
        let pair_error = self.precise_binary(op::F_ADD, ty, e01, e23);
        let error = self.precise_binary(op::F_ADD, ty, pair_error, e);
        let results = self.precise_binary(op::F_ADD, ty, sum, error);
        for (lane, &alu) in rows.iter().enumerate() {
            let mut output = self.component(results, lane as u32);
            if alu.vector_clamp() {
                let (zero, one) = (self.fconst(0.0), self.fconst(1.0));
                let float = self.float;
                output = self.glsl(float, glsl::N_CLAMP, &[output, zero, one]);
            }
            self.write_scalar(
                alu.vector_dest(),
                alu.vector_write_mask(),
                alu.export(),
                output,
            )?;
        }
        Ok(())
    }

    /// Read independent source rows before writing their destinations. Transpose
    /// up to four independent product rows, then run the same reduction in each lane.
    pub(super) fn try_dot4_batch(&mut self, slots: &[Slot], sequence: u32) -> Result<u32, String> {
        let count = independent_rows(slots, sequence);
        if count < 2 {
            return Ok(0);
        }
        let mut rows = [Alu(Slot(0)); 4];
        for (dst, &slot) in rows[..count].iter_mut().zip(&slots[..count]) {
            *dst = Alu(slot);
        }
        self.emit_dot4_rows(&rows[..count])?;
        Ok(count as u32)
    }

    /// Batches `2..=4` consecutive eligible `DOT4` rows inside a flattened `predicate_runs` stream.
    pub(super) fn try_dot4_pair_batch(
        &mut self,
        pairs: &[(Option<bool>, Alu)],
        ignore_predicate: bool,
    ) -> Result<usize, String> {
        let count = independent_pair_rows(pairs, ignore_predicate);
        if count < 2 {
            return Ok(0);
        }
        let mut rows = [Alu(Slot(0)); 4];
        for (dst, &(_, alu)) in rows[..count].iter_mut().zip(&pairs[..count]) {
            *dst = alu;
        }
        self.emit_dot4_rows(&rows[..count])?;
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Each row takes C0 and its own coefficient vector. Write the position in a
    // non-sequential order to detect a transpose or an incorrect destination lane.
    fn rows() -> [Slot; 4] {
        [2, 0, 3, 1].map(|lane| {
            let dest = SCALAR_NONE << 26 | 1 << (16 + lane) | 1 << 15 | 62;
            let sources = DOT4 << 24 | (lane + 1) << 8;
            Slot(u128::from(dest) | u128::from(sources) << 64)
        })
    }

    #[test]
    fn exports_stop_at_instruction_dependencies_and_clause_boundaries() {
        let dots = rows();
        assert_eq!(independent_rows(&dots, 0), 4);
        assert_eq!(independent_rows(&dots, 1 << 4), 2); // fetch
        assert_eq!(independent_rows(&dots, 2 << 6), 3); // serialize
        let mut clamped = dots;
        clamped[2].0 |= 1 << 24; // vector_clamp stays eligible
        assert_eq!(independent_rows(&clamped, 0), 4);
        for bit in [6, 15, 20, 32 + 28] {
            let mut slots = dots;
            slots[2].0 ^= 1 << bit;
            assert_eq!(independent_rows(&slots, 0), 2);
        }
    }

    #[test]
    fn temporary_dot_rows_stop_before_a_read_after_write() {
        let mut slots = rows();
        for slot in &mut slots {
            slot.0 &= !(1 << 15);
        }
        assert_eq!(independent_rows(&slots, 0), 4);
        for (operand, selector) in [(80, 95), (72, 94)] {
            let mut hazard = slots;
            hazard[2].0 |= (62 << operand) | (1 << selector);
            assert_eq!(independent_rows(&hazard, 0), 2);
        }
    }

    #[test]
    fn temporary_dot_rows_batch_with_coissued_scalars_and_relative_constants_unless_hazarded() {
        let mut slots = rows();
        for slot in &mut slots {
            slot.0 &= !(1 << 15); // write R62.{z, x, w, y}
        }
        // Enable C[a0 + index] on row 0 and co-issued MAXs writing R10.x on row 1.
        slots[0].0 |= (1u128 << (32 + 31)) | (1u128 << (32 + 29)); // const_0_relative + a0 mode
        slots[1].0 = (slots[1].0 & !(0x3fu128 << 26))
            | (5u128 << 26) // MAXs
            | (1u128 << 20) // scalar_write_mask = .x
            | (10u128 << 8); // scalar_dest = R10
        assert_eq!(independent_rows(&slots, 0), 4);

        // If row 1's scalar writes R62.z (already queued by row 0's vector DOT4), stop at 1.
        let mut waw_hazard = slots;
        waw_hazard[1].0 =
            (waw_hazard[1].0 & !(0xffu128 << 8) & !(0xfu128 << 20)) | (62u128 << 8) | (4u128 << 20); // scalar R62.z collides with row 0 vector R62.z
        assert_eq!(independent_rows(&waw_hazard, 0), 1);
    }

    fn program(count: usize, batched: bool, temporary: bool) -> Translated {
        let mut shader = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        let mut rows = rows();
        if temporary {
            for row in &mut rows {
                row.0 &= !(1 << 15);
            }
        }
        if batched {
            assert_eq!(shader.try_dot4_batch(&rows[..count], 0), Ok(count as u32));
        } else {
            for &row in &rows[..count] {
                shader.alu(Alu(row)).unwrap();
            }
        }
        let raw = if temporary {
            shader.load_register(62)
        } else {
            shader.compute(op::LOAD, shader.vec4, &[shader.raw_position])
        };
        let address = shader.vconst([0.0; 4]);
        shader.memory_export(EXPORT_ADDRESS, 0xf, address).unwrap();
        shader.memory_export(EXPORT_DATA_FIRST, 0xf, raw).unwrap();
        shader.finish()
    }

    #[test]
    #[ignore = "requires a headless Vulkan device with vertex stores"]
    fn batched_position_exports_match_individual_instructions_bitwise() {
        let mut constants = [
            [16_777_216.0, 1.0, -16_777_216.0, -0.75],
            [1.0; 4],
            [0.0, -0.0, 0.25, -1.0],
            [-0.25, -2.0, -0.25, 0.0],
            [1.0, 0.0, 1.0, 0.0],
        ]
        .map(|row| row.map(f32::to_bits));
        let mut inputs = vec![constants];
        for point in [
            [0x8aa5_3d75, 0x8c7a_f5f0, 1, 0],
            [(-0.0_f32).to_bits(); 4],
            [0x7f7f_ffff, 0x8080_0000, 0, 1.0_f32.to_bits()],
        ] {
            constants[0] = point;
            inputs.push(constants);
        }
        for (count, temporary) in [
            (2, false),
            (3, false),
            (4, false),
            (2, true),
            (3, true),
            (4, true),
        ] {
            let programs = [
                program(count, false, temporary),
                program(count, true, temporary),
            ];
            for program in &programs {
                super::super::tests::validate(&program.spirv);
            }
            let Some(results) = super::super::vertex_test::exports(
                programs,
                inputs.iter().map(|v| v.as_flattened()),
            ) else {
                return;
            };
            for (index, [ordinary, batched]) in results.into_iter().enumerate() {
                assert_eq!(batched, ordinary, "{count} export rows, input {index}");
                if index == 0 && count >= 3 {
                    assert_eq!(batched[0], 0.25_f32.to_bits());
                }
            }
        }
    }

    #[test]
    fn clamped_and_duplicate_operand_dot4_batches_validate_without_duplicate_decorations() {
        let mut shader = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        let mut pair = [rows()[0], rows()[1]];
        // Give both rows identical (C0, C1) operands so CSE deduplicates their product vec4,
        // and mark row 0 with vector_clamp.
        pair[1].0 = (pair[1].0 & !(0xffu128 << 72)) | (1u128 << 72);
        pair[0].0 |= 1 << 24;
        assert_eq!(shader.try_dot4_batch(&pair, 0), Ok(2));
        let translated = shader.finish();
        super::super::tests::validate(&translated.spirv);

        let mut decorated = std::collections::HashSet::new();
        let mut clamps = 0usize;
        let mut insts = &translated.spirv[5..];
        while let Some(&word) = insts.first() {
            let size = (word >> 16) as usize;
            let opc = word as u16;
            if opc == op::DECORATE && insts[2] == value::DECORATION_NO_CONTRACTION {
                assert!(
                    decorated.insert(insts[1]),
                    "duplicate NoContraction on %{}",
                    insts[1]
                );
            }
            if opc == op::EXT_INST && insts.get(4) == Some(&glsl::N_CLAMP) {
                clamps += 1;
            }
            insts = &insts[size..];
        }
        assert!(!decorated.is_empty(), "expected precise DOT4 arithmetic");
        assert!(
            clamps >= 1,
            "expected NClamp on clamped DOT4 lane, got {clamps}"
        );
    }
}
