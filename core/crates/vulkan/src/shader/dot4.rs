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

/// DOT4 results are written after the whole batch. A later vector or co-issued
/// scalar must not read a pending channel or overwrite it before that store.
type PendingWrites = [u8; REGISTERS as usize];

fn reads_pending(source: AluSource, lanes: u32, pending: &PendingWrites) -> bool {
    source.temporary && pending[source.index as usize] & source.read_mask(lanes) != 0
}

fn scalar_reads_pending(alu: Alu, pending: &PendingWrites) -> bool {
    let opcode = alu.scalar_opcode();
    match opcode {
        PREDICATE_CLEAR => false,
        CONSTANT_SCALAR_FIRST..=CONSTANT_SCALAR_LAST => {
            let operands = alu.constant_scalar_operands();
            pending[operands.register as usize] & (1 << operands.register_channel) != 0
        }
        _ => {
            // Scalar inputs use W alone or W and X of the third operand.
            let lanes = if scalar_reads_two_channels(opcode) {
                0b1001
            } else {
                0b1000
            };
            reads_pending(alu.source(3), lanes, pending)
        }
    }
}

fn accept_row(alu: Alu, pending: &mut PendingWrites) -> bool {
    if alu.vector_opcode() != DOT4
        || alu.vector_write_mask().count_ones() != 1
        || alu.vector_dest_relative()
        || alu.scalar_dest_relative()
        || writes_predicate_alu(alu)
        || is_scalar_kill(alu.scalar_opcode())
    {
        return false;
    }
    let dest = alu.vector_dest();
    if alu.export() {
        return (dest < INTERPOLANTS || dest == EXPORT_POSITION)
            && !alu.has_relative_constant()
            && alu.scalar_write_mask() == 0
            && matches!(alu.scalar_opcode(), RETAIN_PREVIOUS | SCALAR_NONE);
    }
    if reads_pending(alu.source(1), 0xf, pending) || reads_pending(alu.source(2), 0xf, pending) {
        return false;
    }
    let next = pending[dest as usize] | alu.vector_write_mask() as u8;
    if alu::scalar_active(alu) {
        let scalar = alu.scalar_dest();
        let conflicts = if scalar == dest {
            next
        } else {
            pending[scalar as usize]
        };
        if conflicts & alu.scalar_write_mask() as u8 != 0 || scalar_reads_pending(alu, pending) {
            return false;
        }
    }
    pending[dest as usize] = next;
    true
}

/// A raw clause can mix fetches, exports and predicated instructions.
/// Stop at the first boundary, even when later rows could be batched.
fn clause_rows(slots: &[Slot], sequence: ExecSequence) -> impl Iterator<Item = Alu> + '_ {
    let exports = slots.first().is_some_and(|&slot| Alu(slot).export());
    slots.iter().enumerate().map_while(move |(i, &slot)| {
        let alu = Alu(slot);
        let i = i as u32;
        (!sequence.is_fetch(i)
            && !sequence.serializes(i)
            && alu.export() == exports
            && alu.predicate().is_none())
        .then_some(alu)
    })
}

/// Keep the independent prefix in issue order. A batch fits in one SPIR-V vector.
fn collect_rows(candidates: impl Iterator<Item = Alu>, rows: &mut [Alu; 4]) -> usize {
    let mut pending = [0; REGISTERS as usize];
    let mut count = 0;
    for alu in candidates.take(rows.len()) {
        if !accept_row(alu, &mut pending) {
            break;
        }
        rows[count] = alu;
        count += 1;
    }
    count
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
            self.note_alu(alu);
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
        let results = self.dot4_columns(count, a_cols, b_cols);
        self.write_dot4_rows(rows, results)
    }

    fn dot4_columns(&mut self, count: usize, a_cols: [[Id; 4]; 4], b_cols: [[Id; 4]; 4]) -> Id {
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
        self.precise_binary(op::F_ADD, ty, sum, error)
    }

    fn write_dot4_rows(&mut self, rows: &[Alu], results: Id) -> Result<(), String> {
        let dest = rows[0].vector_dest();
        if rows
            .iter()
            .all(|row| row.export() && row.vector_dest() == dest && !row.vector_clamp())
        {
            // Each row writes one channel. Later rows win, untouched channels stay masked.
            let mut lanes = [0; 4];
            let mut mask = 0;
            for (lane, row) in rows.iter().enumerate() {
                let channel = row.vector_write_mask();
                lanes[channel.trailing_zeros() as usize] = lane as u32;
                mask |= channel;
            }
            let value = self.shuffle(results, lanes);
            return self.write(dest, mask, true, value);
        }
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
    pub(super) fn try_dot4_batch(
        &mut self,
        slots: &[Slot],
        sequence: ExecSequence,
    ) -> Result<u32, String> {
        let consumed = self.try_dot4_rows(clause_rows(slots, sequence))?;
        Ok(consumed as u32)
    }

    pub(super) fn try_dot4_rows(
        &mut self,
        candidates: impl Iterator<Item = Alu>,
    ) -> Result<usize, String> {
        let mut rows = [Alu(Slot(0)); 4];
        let count = collect_rows(candidates, &mut rows);
        if count < 2 {
            return Ok(0);
        }
        self.emit_dot4_rows(&rows[..count])?;
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn independent_rows(slots: &[Slot], sequence: ExecSequence) -> usize {
        collect_rows(clause_rows(slots, sequence), &mut [Alu(Slot(0)); 4])
    }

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
        assert_eq!(independent_rows(&dots, ExecSequence(0)), 4);
        assert_eq!(independent_rows(&dots, ExecSequence(1 << 4)), 2); // fetch
        assert_eq!(independent_rows(&dots, ExecSequence(2 << 6)), 3); // serialize
        let mut clamped = dots;
        clamped[2].0 |= 1 << 24; // vector_clamp stays eligible
        assert_eq!(independent_rows(&clamped, ExecSequence(0)), 4);
        for bit in [6, 15, 20, 32 + 28] {
            let mut slots = dots;
            slots[2].0 ^= 1 << bit;
            assert_eq!(independent_rows(&slots, ExecSequence(0)), 2);
        }
    }

    #[test]
    fn repeated_export_channel_uses_last_row_and_preserves_unwritten_channels() {
        let mut shader = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        let [z, x, _, _] = rows();
        let results = shader.m.vector(shader.float, 3);
        let one = shader.fconst(1.0);
        let values = shader.m.constant_composite(results, &[one; 3]);
        shader
            .write_dot4_rows(&[Alu(z), Alu(x), Alu(z)], values)
            .unwrap();

        let mut shuffles = shader
            .body
            .iter()
            .filter(|(op, _)| *op == op::VECTOR_SHUFFLE);
        let (_, packed) = shuffles.next().unwrap();
        assert_eq!((packed[4], packed[6]), (1, 2)); // x and z from the last two rows
        let (_, merged) = shuffles.next().unwrap();
        assert_eq!(&merged[4..], &[4, 1, 6, 3]); // y and w from the previous position
        assert!(shuffles.next().is_none());
        assert_eq!(
            shader
                .body
                .iter()
                .filter(|(op, _)| *op == op::STORE)
                .count(),
            1
        );
    }

    #[test]
    fn temporary_dot_rows_stop_before_a_read_after_write() {
        let mut slots = rows();
        for slot in &mut slots {
            slot.0 &= !(1 << 15);
        }
        assert_eq!(independent_rows(&slots, ExecSequence(0)), 4);
        for (operand, selector) in [(80, 95), (72, 94)] {
            let mut hazard = slots;
            hazard[2].0 |= (62 << operand) | (1 << selector);
            assert_eq!(independent_rows(&hazard, ExecSequence(0)), 2);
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
        assert_eq!(independent_rows(&slots, ExecSequence(0)), 4);

        // If row 1's scalar writes R62.z (already queued by row 0's vector DOT4), stop at 1.
        let mut waw_hazard = slots;
        waw_hazard[1].0 =
            (waw_hazard[1].0 & !(0xffu128 << 8) & !(0xfu128 << 20)) | (62u128 << 8) | (4u128 << 20); // scalar R62.z collides with row 0 vector R62.z
        assert_eq!(independent_rows(&waw_hazard, ExecSequence(0)), 1);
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
            assert_eq!(
                shader.try_dot4_batch(&rows[..count], ExecSequence(0)),
                Ok(count as u32)
            );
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
        assert_eq!(shader.try_dot4_batch(&pair, ExecSequence(0)), Ok(2));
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
