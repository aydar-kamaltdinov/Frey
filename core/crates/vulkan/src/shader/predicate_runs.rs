// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Combine adjacent vertex ALU instructions governed by the same predicate. An EXEC
//! samples its condition at entry, so clauses which can change that predicate keep
//! the original clause lowering.

use super::*;

// DOT4 has a separate lowering that batches independent rows.
const DOT4: u32 = 15;

fn writes_predicate(alu: Alu) -> bool {
    (PREDICATE_PUSH_FIRST..=PREDICATE_PUSH_LAST).contains(&alu.vector_opcode())
        || (PREDICATE_SET_FIRST..=PREDICATE_RESTORE).contains(&alu.scalar_opcode())
}

fn alu_clause(cf: Cf, slots: &[Slot]) -> Option<&[Slot]> {
    if !matches!(cf.opcode(), CfOpcode::Exec | CfOpcode::CondPredExec)
        || cf.exec_sequence() != 0
        || cf.exec_count() == 0
    {
        return None;
    }
    let begin = cf.exec_address() as usize;
    let code = slots.get(begin..begin + cf.exec_count() as usize)?;
    code.iter()
        .all(|&slot| {
            let alu = Alu(slot);
            !alu.export()
                && alu.vector_opcode() != DOT4
                && (cf.opcode() != CfOpcode::CondPredExec || !writes_predicate(alu))
        })
        .then_some(code)
}

/// Return the number of clauses examined and whether they were emitted. A plain
/// ALU region needs only one scan before falling back to the ordinary translator.
pub(super) fn emit(
    builder: &mut Builder,
    clauses: &[Cf],
    slots: &[Slot],
) -> Result<(usize, bool), String> {
    let mut count = 0;
    let mut has_conditional = false;
    for &cf in clauses {
        if alu_clause(cf, slots).is_none() {
            break;
        }
        has_conditional |= cf.opcode() == CfOpcode::CondPredExec;
        count += 1;
    }
    if count < 2 || !has_conditional {
        return Ok((count.max(1), false));
    }
    let mut instructions = Vec::new();
    for &cf in &clauses[..count] {
        questions::control_flow(cf, |q| note_once(&mut builder.notes, q));
        builder.emitted_instructions += cf.exec_count();
        if builder.emitted_instructions > MAX_EMITTED_INSTRUCTIONS {
            return Err(format!(
                "unrolled loops past {MAX_EMITTED_INSTRUCTIONS} instructions"
            ));
        }
        let clause_pred = (cf.opcode() == CfOpcode::CondPredExec).then(|| cf.condition());
        for &slot in alu_clause(cf, slots).unwrap() {
            let alu = Alu(slot);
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
            builder.alu(first)?;
            code = &code[1..];
            continue;
        };
        let mut length = 1;
        // The instruction that changes the predicate is the last user of its old value.
        while length < code.len() && !writes_predicate(code[length - 1].1) && code[length].0 == mask
        {
            length += 1;
        }
        let condition = builder.predicate_condition(wanted);
        let body = |b: &mut Builder| {
            for &(_, alu) in &code[..length] {
                questions::alu(alu, VECTOR_OPCODES[alu.vector_opcode() as usize].1, |q| {
                    note_once(&mut b.notes, q)
                });
                b.alu_body(alu)?;
            }
            Ok(())
        };
        // A short sequence needs fewer instructions with masked writes. Longer
        // sequences share one branch and merge only their final register values.
        if length >= 4 {
            builder.branch_merging(condition, body)?;
        } else {
            builder.when_active(condition, body)?;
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
        let set = Slot::from_words([27 << 26, 0, 2 << 24]);
        let block = [copy(0, 1, 0), set, copy(1, 2, 3)];
        assert!(alu_clause(clause(5, 0, 3, true), &block).is_none());
        assert!(alu_clause(clause(1, 0, 3, true), &block).is_some());
        assert!(alu_clause(clause(5, 2, 2, true), &block).is_none());
    }

    fn program(combined: bool) -> Translated {
        let mut b = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        let input = b.load_constant_at(0, false);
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
            assert_eq!(emit(&mut b, &clauses, &slots).unwrap(), (2, true));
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
