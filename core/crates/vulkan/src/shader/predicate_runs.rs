// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Combine adjacent vertex ALU instructions governed by the same predicate and batch
//! independent `DOT4` rows across `EXEC` clause boundaries. An `EXEC` samples its
//! condition at entry, so clauses which can change that predicate keep their boundary.

use super::dot4::{writes_predicate_alu, DOT4};
use super::*;

fn alu_clause<'a>(
    cf: Cf,
    slots: &'a [Slot],
    control: &ControlConstants,
) -> Option<(&'a [Slot], bool)> {
    let opcode = cf.opcode();
    if !matches!(
        opcode,
        CfOpcode::Exec | CfOpcode::CondPredExec | CfOpcode::CondExec | CfOpcode::CondExecPredClean
    ) || cf.exec_count() == 0
    {
        return None;
    }
    let sequence = cf.exec_sequence();
    if !(0..cf.exec_count()).all(|i| (sequence >> (2 * i)) & 1 == 0) {
        return None;
    }
    let begin = cf.exec_address() as usize;
    let code = slots.get(begin..begin + cf.exec_count() as usize)?;
    if !code.iter().all(|&slot| {
        let alu = Alu(slot);
        !alu.export() && (opcode != CfOpcode::CondPredExec || !writes_predicate_alu(alu))
    }) {
        return None;
    }
    let enabled = match opcode {
        CfOpcode::CondExec | CfOpcode::CondExecPredClean => {
            control.bool(cf.bool_address()) == cf.condition()
        }
        _ => true,
    };
    Some((code, enabled))
}

/// Return the number of clauses examined starting at `start_index` and whether they
/// were emitted. Stops at jump targets and backward-jump loop headers so CFG boundaries
/// stay exact.
pub(super) fn emit(
    builder: &mut Builder,
    cfs: &[Cf],
    start_index: usize,
    range_end: usize,
    slots: &[Slot],
    control: &ControlConstants,
) -> Result<(usize, bool), String> {
    let mut count = 0;
    let mut has_conditional = false;
    let mut dot4_count = 0usize;
    while start_index + count < range_end {
        let idx = start_index + count;
        if count > 0
            && (builder.is_jump_target(idx) || backward_jump_to(cfs, idx, range_end).is_some())
        {
            break;
        }
        if count == 0 && backward_jump_to(cfs, idx, range_end).is_some() {
            break;
        }
        let cf = cfs[idx];
        let Some((code, enabled)) = alu_clause(cf, slots, control) else {
            break;
        };
        if enabled {
            has_conditional |= cf.opcode() == CfOpcode::CondPredExec
                || code
                    .iter()
                    .any(|&slot| Alu(slot).predicate_select() & 2 != 0);
            dot4_count += code
                .iter()
                .filter(|&&slot| Alu(slot).vector_opcode() == DOT4)
                .count();
        }
        count += 1;
    }
    if count == 0 || (!has_conditional && !(count >= 2 && dot4_count >= 2)) {
        return Ok((count.max(1), false));
    }
    let mut instructions = Vec::new();
    for &cf in &cfs[start_index..start_index + count] {
        questions::control_flow(cf, |q| note_once(&mut builder.notes, q));
        let (code, enabled) = alu_clause(cf, slots, control).unwrap();
        if !enabled {
            continue;
        }
        builder.emitted_instructions += cf.exec_count();
        if builder.emitted_instructions > MAX_EMITTED_INSTRUCTIONS {
            return Err(format!(
                "unrolled loops past {MAX_EMITTED_INSTRUCTIONS} instructions"
            ));
        }
        let clause_pred = (cf.opcode() == CfOpcode::CondPredExec).then(|| cf.condition());
        for &slot in code {
            let alu = Alu(slot);
            let vop = alu.vector_opcode();
            let sop = alu.scalar_opcode();
            let v_active = alu.vector_write_mask() != 0
                || is_vector_kill(vop)
                || (PREDICATE_PUSH_FIRST..=PREDICATE_PUSH_LAST).contains(&vop);
            let s_active =
                sop != SCALAR_NONE && !(sop == RETAIN_PREVIOUS && alu.scalar_write_mask() == 0);
            if !v_active && !s_active {
                questions::alu(alu, VECTOR_OPCODES[vop as usize].1, |q| {
                    note_once(&mut builder.notes, q)
                });
                continue;
            }
            let mask = alu.predicate_select();
            let local = (mask & 2 != 0).then_some(mask & 1 != 0);
            if local.is_some() && clause_pred.is_some() && local != clause_pred {
                continue;
            }
            instructions.push((clause_pred.or(local), alu));
        }
    }
    let mut code = instructions.as_slice();
    while let Some(&(mask, first)) = code.first() {
        let Some(wanted) = mask else {
            let batched = builder.try_dot4_pair_batch(code, false)?;
            if batched != 0 {
                code = &code[batched..];
            } else {
                builder.alu(first)?;
                code = &code[1..];
            }
            continue;
        };
        let mut length = 1;
        // The instruction that changes the predicate is the last user of its old value.
        while length < code.len()
            && !writes_predicate_alu(code[length - 1].1)
            && code[length].0 == mask
        {
            length += 1;
        }
        let condition = builder.predicate_condition(wanted);
        let group = &code[..length];
        // A short sequence needs fewer instructions with masked writes. Longer
        // sequences share one branch and merge only live final channel values.
        if length >= 4 {
            builder.branch_merging(condition, |b| {
                let mut sub = group;
                while let Some(&(_, alu)) = sub.first() {
                    let batched = b.try_dot4_pair_batch(sub, true)?;
                    if batched != 0 {
                        sub = &sub[batched..];
                    } else {
                        questions::alu(alu, VECTOR_OPCODES[alu.vector_opcode() as usize].1, |q| {
                            note_once(&mut b.notes, q)
                        });
                        b.alu_body(alu)?;
                        sub = &sub[1..];
                    }
                }
                Ok(())
            })?;
        } else {
            builder.when_active(condition, |b| {
                for &(_, alu) in group {
                    questions::alu(alu, VECTOR_OPCODES[alu.vector_opcode() as usize].1, |q| {
                        note_once(&mut b.notes, q)
                    });
                    b.alu_body(alu)?;
                }
                Ok(())
            })?;
        }
        code = &code[length..];
    }
    Ok((count, true))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clause(opcode: u64, start: u64, count: u64, wanted: bool) -> Cf {
        Cf(opcode << 44 | u64::from(wanted) << 42 | count << 12 | start)
    }

    // MAXv R2, Cn, Cn copies the supplied finite constants. RETAIN_PREV has no writes.
    fn copy(constant: u32, mask: u32, predicate: u32) -> Slot {
        Slot::from_words([
            2 | mask << 16 | 50 << 26,
            predicate << 27,
            2 << 24 | constant << 16 | constant << 8,
        ])
    }

    #[test]
    fn clause_entry_predicate_survives_an_internal_write() {
        let ctrl = ControlConstants::default();
        let set = Slot::from_words([27 << 26, 0, 2 << 24]);
        let block = [copy(0, 1, 0), set, copy(1, 2, 3)];
        assert!(alu_clause(clause(5, 0, 3, true), &block, &ctrl).is_none());
        assert!(alu_clause(clause(1, 0, 3, true), &block, &ctrl).is_some());
        assert!(alu_clause(clause(5, 2, 2, true), &block, &ctrl).is_none());
    }

    fn program(combined: bool) -> Translated {
        let ctrl = ControlConstants::default();
        let mut b = Builder::new(Stage::Vertex, 0, &ctrl);
        let input = b.load_constant_at(0, ConstantAddress::Absolute);
        let x = b.component(input, 0);
        let zero = b.fconst(0.0);
        let condition = b.compare(op::F_ORD_GREATER_THAN, x, zero, false);
        b.store_predicate(condition);
        b.write(2, 15, false, input).unwrap();
        let slots = [
            copy(1, 1, 3),
            copy(1, 2, 3),
            copy(1, 4, 0),
            copy(1, 8, 3),
            copy(2, 15, 2),
        ];
        let clauses = [clause(1, 0, 2, false), clause(5, 2, 3, true)];
        if combined {
            assert_eq!(
                emit(&mut b, &clauses, 0, clauses.len(), &slots, &ctrl).unwrap(),
                (2, true)
            );
        } else {
            for &slot in &slots[..2] {
                b.alu(Alu(slot)).unwrap();
            }
            b.branch_merging(condition, |b| {
                for &slot in &slots[2..] {
                    b.alu(Alu(slot))?;
                }
                Ok(())
            })
            .unwrap();
        }
        let address = b.initial_register(2);
        let output = b.load_register(2);
        b.memory_export(EXPORT_ADDRESS, 15, address).unwrap();
        b.memory_export(EXPORT_DATA_FIRST, 15, output).unwrap();
        b.finish()
    }

    #[test]
    fn cross_clause_series_has_one_selection() {
        let result = program(true);
        super::super::tests::validate(&result.spirv);
        let mut instructions = &result.spirv[5..];
        let mut branches = 0;
        while let Some(&word) = instructions.first() {
            branches += usize::from(word as u16 == op::SELECTION_MERGE);
            instructions = &instructions[(word >> 16) as usize..];
        }
        assert_eq!(branches, 1);
    }

    #[test]
    fn single_exec_clause_with_per_instruction_predication_merges_into_one_selection() {
        let ctrl = ControlConstants::default();
        let mut b = Builder::new(Stage::Vertex, 0, &ctrl);
        let input = b.load_constant_at(0, ConstantAddress::Absolute);
        let x = b.component(input, 0);
        let zero = b.fconst(0.0);
        let condition = b.compare(op::F_ORD_GREATER_THAN, x, zero, false);
        b.store_predicate(condition);
        let slots = [copy(1, 1, 3), copy(1, 2, 3), copy(1, 4, 3), copy(1, 8, 3)];
        let clauses = [clause(1, 0, 4, false)];
        assert_eq!(
            emit(&mut b, &clauses, 0, clauses.len(), &slots, &ctrl).unwrap(),
            (1, true)
        );
        let output = b.load_register(2);
        b.write(EXPORT_POSITION, 0xf, true, output).unwrap();
        let result = b.finish();
        super::super::tests::validate(&result.spirv);
        let mut instructions = &result.spirv[5..];
        let mut branches = 0;
        while let Some(&word) = instructions.first() {
            branches += usize::from(word as u16 == op::SELECTION_MERGE);
            instructions = &instructions[(word >> 16) as usize..];
        }
        assert_eq!(branches, 1);
    }

    #[test]
    #[ignore = "requires headless Vulkan with vertex stores"]
    fn both_paths_match_the_original_on_gpu() {
        let data = [1.0_f32, -1.0]
            .map(|v| [v, v, v, v, 2.0, 3.0, 4.0, 5.0, 9.0, 9.0, 9.0, 9.0].map(f32::to_bits));
        let Some(actual) = super::super::vertex_test::exports(
            [program(false), program(true)],
            data.iter().map(|v| v.as_slice()),
        ) else {
            return;
        };
        assert_eq!(
            actual,
            vec![
                [[2.0, 3.0, 4.0, 5.0].map(f32::to_bits); 2],
                [[(-1.0f32).to_bits(); 4]; 2]
            ]
        );
    }
}
