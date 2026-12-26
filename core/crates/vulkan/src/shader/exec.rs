// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! EXEC conditions apply once to the whole clause. Within it, independent
//! vertex instructions may be batched until a dependency or trace boundary.

use super::*;

/// Whether EXEC clause `clause` of a pixel shader takes a texture sample (a fetch that is not a
/// vertex fetch): its guard keeps every lane of the quad running (`Builder::guarded`)
fn clause_samples(stage: Stage, clause: Cf, slots: &[Slot]) -> bool {
    if stage != Stage::Pixel {
        return false;
    }
    clause.exec_instructions().any(|(address, is_fetch)| {
        is_fetch
            && slots
                .get(address)
                .is_none_or(|&slot| Fetch(slot).opcode() != FETCH_VERTEX)
    })
}

impl Builder {
    /// One vertex branch can guard adjacent EXEC clauses until a jump target
    /// or a change to the skip register. Metadata alone needs no branch.
    pub(super) fn emit_guarded_span(
        &mut self,
        shader: &DecodedShader,
        range: std::ops::Range<usize>,
        control: &ControlConstants,
    ) -> Result<Option<usize>, String> {
        let start = range.start;
        let mut next = start;
        let mut has_exec = false;
        for clause in &shader.clauses[range] {
            if next != start && self.is_jump_target(next) {
                break;
            }
            match clause.opcode() {
                CfOpcode::Nop | CfOpcode::Alloc | CfOpcode::MarkVsFetchDone => {}
                op if op.is_exec() && !op.is_end() => has_exec = true,
                _ => break,
            }
            next += 1;
        }
        if !has_exec {
            return Ok(None);
        }
        let condition = self.skip_condition(start);
        let saved = self.skip_known;
        self.branch_merging(condition, |builder| {
            builder.skip_known = SkipKnown::AtMost(start as i32);
            shader.emit_clauses(builder, start..next, control)
        })?;
        self.skip_known = saved;
        Ok(Some(next))
    }

    pub(super) fn emit_exec(
        &mut self,
        index: usize,
        reach: Reach,
        clause: Cf,
        slots: &[Slot],
        control: &ControlConstants,
    ) -> Result<(), String> {
        let condition = Condition::exec(clause, control, self.usage.flags);
        // Only a runtime guard needs to know whether to keep the pixel quad together.
        let guarded = matches!(condition, Condition::Predicate(_)) || reach == Reach::Partial;
        let samples = guarded && clause_samples(self.stage, clause, slots);
        self.unless_skipped(index, reach, samples, |builder| {
            let run = |b: &mut Builder| b.emit_instructions(clause, slots);
            match condition {
                Condition::Never => {}
                Condition::Always => run(builder)?,
                // Every lane goes the same way, so a quad's derivatives hold inside
                Condition::Flag(index, wanted) => {
                    let flag = builder.flag_condition(index, wanted);
                    builder.branch_merging(flag, run)?;
                }
                Condition::Predicate(wanted)
                    if builder.stage == Stage::Vertex && builder.trace.is_none() =>
                {
                    let predicate = builder.predicate_condition(wanted);
                    builder.branch_merging(predicate, run)?;
                }
                Condition::Predicate(wanted) => builder.when_predicate(wanted, samples, run)?,
            }
            if clause.opcode().is_end() {
                builder.set_skip(SKIP_ALL);
            }
            Ok(())
        })
    }

    fn emit_instructions(&mut self, clause: Cf, slots: &[Slot]) -> Result<(), String> {
        account_instructions(&mut self.emitted_instructions, clause)?;
        let end = (clause.exec_address() + clause.exec_count()) as usize;
        // A truncated clause takes the scalar path so the first bad slot is reported.
        let batch = self.stage == Stage::Vertex
            && self.active.is_none()
            && self.trace.is_none()
            && end <= slots.len();
        let mut i = 0;
        while i < clause.exec_count() {
            let address = (clause.exec_address() + i) as usize;
            let slot = *slots
                .get(address)
                .ok_or_else(|| format!("instruction {address} past the end"))?;
            let sequence = clause.exec_flags().starting_at(i);
            let is_fetch = sequence.is_fetch(0);
            if batch && address + 1 < end {
                let remaining = &slots[address..end];
                let consumed = if is_fetch {
                    self.try_vertex_batch(remaining, sequence)?
                } else {
                    self.try_dot4_batch(remaining, sequence)?
                };
                if consumed != 0 {
                    i += consumed;
                    continue;
                }
            }
            if is_fetch {
                self.fetch(Fetch(slot))?;
            } else {
                self.alu(Alu(slot))?;
            }
            self.show_snapshot_after(address as u32);
            self.trace_after(address as u32, slot, is_fetch);
            i += 1;
        }
        Ok(())
    }
}

pub(super) fn account_instructions(total: &mut u32, clause: Cf) -> Result<(), String> {
    *total += clause.exec_count();
    if *total > MAX_EMITTED_INSTRUCTIONS {
        return Err(format!(
            "unrolled loops past {MAX_EMITTED_INSTRUCTIONS} instructions"
        ));
    }
    Ok(())
}
