// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Combine adjacent vertex ALU instructions governed by the same predicate and batch
//! independent `DOT4` rows across `EXEC` clause boundaries. An `EXEC` samples its
//! condition at entry, so clauses which can change that predicate keep their boundary.

use super::dot4::{writes_predicate_alu, DOT4};
use super::*;

type Instruction = (Option<bool>, Alu);

fn clause_slots(cf: Cf) -> std::ops::Range<usize> {
    let start = cf.exec_address() as usize;
    start..start + cf.exec_count() as usize
}

#[derive(Default)]
struct ClauseInfo {
    instructions: usize,
    conditional: bool,
    dots: usize,
}

/// Exports and writes to the clause predicate must keep their original boundary.
fn alu_clause(
    cf: Cf,
    slots: &[Slot],
    control: &ControlConstants,
    flags: RuntimeFlags,
) -> Option<ClauseInfo> {
    let opcode = cf.opcode();
    if !opcode.is_exec() || opcode.is_end() || cf.exec_count() == 0 {
        return None;
    }
    let code = slots.get(clause_slots(cf))?;
    let condition = Condition::exec(cf, control, flags);
    if matches!(condition, Condition::Flag(..)) {
        return None;
    }
    let predicated = matches!(condition, Condition::Predicate(_));
    let mut info = ClauseInfo::default();
    for (i, &slot) in code.iter().enumerate() {
        let alu = Alu(slot);
        if cf.exec_flags().is_fetch(i as u32)
            || alu.export()
            || (predicated && writes_predicate_alu(alu))
        {
            return None;
        }
        if condition != Condition::Never {
            info.instructions += 1;
            info.conditional |= predicated || alu.predicate().is_some();
            info.dots += usize::from(alu.vector_opcode() == DOT4);
        }
    }
    Some(info)
}

/// Only collect instructions when a predicate can be shared or a DOT4 batch
/// may cross a clause boundary. The caller skips rescanning rejected prefixes.
pub(super) fn emit(
    builder: &mut Builder,
    cfs: &[Cf],
    start: usize,
    end: usize,
    slots: &[Slot],
    control: &ControlConstants,
) -> Result<(usize, bool), String> {
    let mut count = 0;
    let mut capacity = 0;
    let mut conditional = false;
    let mut dots = 0;
    for &cf in &cfs[start..end] {
        if count > 0 && builder.is_jump_target(start + count) {
            break;
        }
        let Some(info) = alu_clause(cf, slots, control, builder.usage.flags) else {
            break;
        };
        count += 1;
        capacity += info.instructions;
        conditional |= info.conditional;
        dots += info.dots;
    }
    let cross_clause_dots = count >= 2 && dots >= 2;
    if !conditional && !cross_clause_dots {
        return Ok((count.max(1), false));
    }
    let mut instructions = Vec::with_capacity(capacity.min(MAX_EMITTED_INSTRUCTIONS as usize));
    for &cf in &cfs[start..start + count] {
        questions::control_flow(cf, |q| note_once(&mut builder.usage.notes, q));
        let predicate = match Condition::exec(cf, control, builder.usage.flags) {
            // `alu_clause` ends a run before a clause with a runtime flag
            Condition::Never | Condition::Flag(..) => continue,
            Condition::Always => None,
            Condition::Predicate(wanted) => Some(wanted),
        };
        exec::account_instructions(&mut builder.emitted_instructions, cf)?;
        collect_clause(
            builder,
            &slots[clause_slots(cf)],
            predicate,
            &mut instructions,
        );
    }
    emit_groups(builder, &instructions)?;
    Ok((count, true))
}

fn collect_clause(
    builder: &mut Builder,
    code: &[Slot],
    predicate: Option<bool>,
    out: &mut Vec<Instruction>,
) {
    for &slot in code {
        let alu = Alu(slot);
        if !alu::needs_vector(alu.vector_opcode(), alu.vector_write_mask())
            && !alu::scalar_active(alu)
        {
            builder.note_alu(alu);
            continue;
        }
        // Opposite conditions on the clause and instruction cannot both hold.
        let local = alu.predicate();
        if matches!((predicate, local), (Some(a), Some(b)) if a != b) {
            continue;
        }
        out.push((predicate.or(local), alu));
    }
}

/// A predicate write is the last instruction to see the old value.
fn same_group(&(predicate, alu): &Instruction, &(next, _): &Instruction) -> bool {
    predicate == next && (predicate.is_none() || !writes_predicate_alu(alu))
}

fn emit_groups(builder: &mut Builder, code: &[Instruction]) -> Result<(), String> {
    for group in code.chunk_by(same_group) {
        let Some(wanted) = group[0].0 else {
            emit_rows(builder, group)?;
            continue;
        };
        let condition = builder.predicate_condition(wanted);
        // Short groups cost fewer instructions with masked writes.
        if group.len() < 4 {
            builder.when_active(condition, |b| emit_rows(b, group))?;
        } else {
            builder.branch_merging(condition, |b| emit_rows(b, group))?;
        }
    }
    Ok(())
}

fn emit_rows(builder: &mut Builder, mut code: &[Instruction]) -> Result<(), String> {
    while let Some(&(_, alu)) = code.first() {
        if builder.active.is_none() && alu.vector_opcode() == DOT4 {
            let consumed = builder.try_dot4_rows(code.iter().map(|&(_, alu)| alu))?;
            if consumed != 0 {
                code = &code[consumed..];
                continue;
            }
        }
        builder.note_alu(alu);
        builder.alu_body(alu)?;
        code = &code[1..];
    }
    Ok(())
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
        assert!(alu_clause(
            clause(5, 0, 3, true),
            &block,
            &ctrl,
            RuntimeFlags::default()
        )
        .is_none());
        assert!(alu_clause(
            clause(1, 0, 3, true),
            &block,
            &ctrl,
            RuntimeFlags::default()
        )
        .is_some());
        assert!(alu_clause(
            clause(5, 2, 2, true),
            &block,
            &ctrl,
            RuntimeFlags::default()
        )
        .is_none());
    }

    fn program(combined: bool) -> Translated {
        let ctrl = ControlConstants::default();
        let mut b = Builder::new(Stage::Vertex, 0, &ctrl);
        let input = b.load_constant_at(0, ConstantAddress::Absolute);
        let x = b.component(input, 0);
        let zero = b.fconst(0.0);
        let condition = b.compare(op::F_ORD_GREATER_THAN, x, zero, false);
        b.store_state(StateRegister::Predicate, condition);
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
        b.store_state(StateRegister::Predicate, condition);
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
