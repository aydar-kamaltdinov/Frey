// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Counted Xenos loops. Interface inspection and SPIR-V emission must agree
//! on iteration bounds and the instruction budget before walking the body.

use super::*;
use std::ops::Range;

/// Loops with at least this many iterations (or >= 2 iterations with a large body of
/// >= SPIRV_LOOP_MIN_BODY instructions) are emitted as real SPIR-V OpLoopMerge loops
/// instead of unrolled, shrinking cold-start SPIR-V size and driver compile time.
const SPIRV_LOOP_MIN_ITERATIONS: u32 = 3;
const SPIRV_LOOP_MIN_BODY: u64 = 8;

/// The LOOP_END that closes the LOOP_START at `start` (loops nest).
pub(super) fn loop_end(cfs: &[Cf], start: usize) -> Option<usize> {
    if cfs[start].opcode() != CfOpcode::LoopStart {
        return None;
    }
    let mut depth = 0;
    (start..cfs.len()).find(|&index| {
        match cfs[index].opcode() {
            CfOpcode::LoopStart => depth += 1,
            CfOpcode::LoopEnd => depth -= 1,
            _ => {}
        }
        depth == 0
    })
}

pub(super) struct LoopPlan {
    index: usize,
    pub(super) close: usize,
    /// Iterations of this draw; the shader may serve others too (`runtime`)
    pub(super) count: u32,
    /// The count is read from the constant block (`RuntimeLoops`)
    runtime: bool,
    pub(super) instructions: u32,
    pub(super) structured: bool,
    jump_target: Option<i32>,
}

pub(super) struct LoopFlow {
    pub(super) entry: SkipKnown,
    pub(super) after: SkipKnown,
    exit_on_skip: bool,
}

impl LoopPlan {
    pub(super) fn new(
        cfs: &[Cf],
        slots: &[Slot],
        range: Range<usize>,
        control: &ControlConstants,
        skip: Option<SkipKnown>,
        emitted: u32,
        traced: bool,
        runtime: RuntimeLoops,
    ) -> Result<Self, String> {
        let index = range.start;
        let close = loop_end(&cfs[..range.end], index).ok_or("LOOP_START without its LOOP_END")?;
        let count = control.loop_count(cfs[index].loop_id());
        if count == 0 || matches!(skip, Some(SkipKnown::Exactly(target)) if target > close as i32) {
            return Ok(Self {
                index,
                close,
                count: 0,
                runtime: false,
                instructions: 0,
                structured: false,
                jump_target: None,
            });
        }
        let size = unrolled_size(&mut cfs[index + 1..close].iter(), control, runtime);
        let runtime = runtime.has(cfs[index].loop_id());
        let structured = (runtime
            || count >= SPIRV_LOOP_MIN_ITERATIONS
            || (count >= 2 && size >= SPIRV_LOOP_MIN_BODY))
            && loop_can_use_spirv(cfs, slots, index, close, traced);
        if !structured && count > MAX_UNROLLED_ITERATIONS {
            return Err(format!("loop of {count} iterations"));
        }
        let copies = if structured { 1 } else { count };
        let instructions = size.saturating_mul(u64::from(copies));
        if instructions > u64::from(MAX_EMITTED_INSTRUCTIONS.saturating_sub(emitted)) {
            return Err(format!(
                "unrolled loops past {MAX_EMITTED_INSTRUCTIONS} instructions"
            ));
        }
        Ok(Self {
            index,
            close,
            count,
            runtime,
            instructions: instructions as u32,
            structured,
            jump_target: cfs[index + 1..close]
                .iter()
                .filter(|cf| cf.opcode() == CfOpcode::CondJmp)
                .map(|cf| cf.jump_address() as i32)
                .max(),
        })
    }

    /// Structured loops emit their body once. It must cover every iteration,
    /// but only jumps past LOOP_END can still skip clauses after the loop.
    pub(super) fn flow(&self, outer: SkipKnown, jumps: bool, vertex_exit: bool) -> LoopFlow {
        let mut entry = outer;
        let mut after = outer;
        let mut exits_loop = false;
        if let Some(target) = self.jump_target {
            entry.store(target, false);
            exits_loop = target > self.close as i32;
            after = if exits_loop {
                entry
            } else {
                SkipKnown::AtMost(outer.upper_bound())
            };
            // All lanes enter the first iteration. The continue block resets
            // internal jumps before re-entry, including jumps from nested loops.
            if !exits_loop && outer.reach(self.index, jumps) == Reach::All {
                entry = after;
            }
        }
        if jumps && vertex_exit {
            // Vertex shaders can leave the loop instead of masking its body.
            entry = SkipKnown::AtMost(self.index as i32);
        }
        let exit_on_skip = jumps
            && vertex_exit
            && (exits_loop || outer.reach(self.index, jumps) == Reach::Partial);
        LoopFlow {
            entry,
            after,
            exit_on_skip,
        }
    }

    pub(super) fn emit(
        &self,
        builder: &mut Builder,
        shader: &DecodedShader,
        control: &ControlConstants,
    ) -> Result<(), String> {
        if self.count == 0 {
            return Ok(());
        }
        let (start, step) = control.loop_start_step(shader.clauses[self.index].loop_id());
        let vertex_exit = builder.stage == Stage::Vertex && builder.active.is_none();
        let flow = self.flow(builder.skip_known, builder.jumps, vertex_exit);
        let has_jumps = self.jump_target.is_some();
        let body = |b: &mut Builder, al| {
            b.loop_al.push(al);
            let result = shader.emit_clauses(b, self.index + 1..self.close, control);
            b.loop_al.pop();
            result
        };
        if self.structured {
            let limit = if self.runtime {
                builder.loop_count(shader.clauses[self.index].loop_id())
            } else {
                builder.m.int_constant(self.count as i32)
            };
            self.emit_structured(
                builder,
                limit,
                flow.exit_on_skip,
                has_jumps,
                |b, counter| {
                    b.skip_known = flow.entry;
                    body(
                        b,
                        LoopAl::Dynamic {
                            counter,
                            start,
                            step,
                            count: self.count,
                        },
                    )
                },
            )?;
            builder.skip_known = flow.after;
        } else {
            for iteration in 0..self.count {
                body(builder, LoopAl::Static(start + iteration as i32 * step))?;
                if has_jumps && iteration + 1 < self.count {
                    self.reset_inner_jump(builder);
                    builder.skip_known = flow.after;
                }
            }
        }
        Ok(())
    }

    fn emit_structured(
        &self,
        builder: &mut Builder,
        limit: Id,
        exit_on_skip: bool,
        has_inner_jumps: bool,
        body: impl FnOnce(&mut Builder, Id) -> Result<(), String>,
    ) -> Result<(), String> {
        let close = self.close;
        builder.enter_loop();
        let counter = builder.m.id();
        builder.loop_counters.push(counter);
        let zero = builder.m.int_constant(0);
        let one = builder.m.int_constant(1);
        let (int, boolean) = (builder.int, builder.boolean);
        let (header, body_label, cont, merge) = (
            builder.m.id(),
            builder.m.id(),
            builder.m.id(),
            builder.m.id(),
        );
        builder.code(op::STORE, &[counter, zero]);
        builder.code(op::BRANCH, &[header]);
        builder.label(header);
        let current = builder.compute(op::LOAD, int, &[counter]);
        let mut keep_going = builder.compute(op::S_LESS_THAN, boolean, &[current, limit]);
        if exit_on_skip {
            let skip_cur = builder.load_state(StateRegister::Skip);
            let close_const = builder.m.int_constant(close as i32);
            let active_in_loop =
                builder.compute(op::S_LESS_THAN_EQUAL, boolean, &[skip_cur, close_const]);
            keep_going = builder.compute(op::LOGICAL_AND, boolean, &[keep_going, active_in_loop]);
        }
        builder.code(
            op::LOOP_MERGE,
            &[merge, cont, value::LOOP_CONTROL_DONT_UNROLL],
        );
        builder.code(op::BRANCH_CONDITIONAL, &[keep_going, body_label, merge]);
        builder.label(body_label);
        body(builder, counter)?;
        builder.code(op::BRANCH, &[cont]);
        builder.label(cont);
        if has_inner_jumps {
            self.reset_inner_jump(builder);
        }
        let current = builder.compute(op::LOAD, int, &[counter]);
        let next = builder.compute(op::I_ADD, int, &[current, one]);
        builder.code(op::STORE, &[counter, next]);
        builder.code(op::BRANCH, &[header]);
        builder.label(merge);
        builder.leave_loop();
        Ok(())
    }

    fn reset_inner_jump(&self, builder: &mut Builder) {
        let skip = builder.load_state(StateRegister::Skip);
        let close = builder.m.int_constant(self.close as i32);
        let zero = builder.m.int_constant(0);
        let inside = builder.compute(op::S_LESS_THAN_EQUAL, builder.boolean, &[skip, close]);
        let next = builder.compute(op::SELECT, builder.int, &[inside, zero, skip]);
        builder.store_state(StateRegister::Skip, next);
    }
}

/// Count a balanced body once, a loop inside as often as it is written out: once when its
/// count is read at run time, so that the budget does not depend on it. A nested call consumes its own LOOP_END.
/// Saturate before checking the budget, even for deeply nested guest loops.
fn unrolled_size(
    body: &mut std::slice::Iter<'_, Cf>,
    control: &ControlConstants,
    runtime: RuntimeLoops,
) -> u64 {
    let mut size = 0u64;
    while let Some(clause) = body.next() {
        let added = match clause.opcode() {
            CfOpcode::LoopEnd => break,
            CfOpcode::LoopStart => {
                let id = clause.loop_id();
                let count = match control.loop_count(id) {
                    0 => 0,
                    _ if runtime.has(id) => 1,
                    count => count,
                };
                u64::from(count).saturating_mul(unrolled_size(body, control, runtime))
            }
            opcode if opcode.is_exec() => u64::from(clause.exec_count()),
            _ => continue,
        };
        size = size.saturating_add(added);
    }
    size
}

/// Whether one translation can serve every nonzero count of the loop at `index`: its body
/// can be a SPIR-V loop's and writes no r[n + aL] (the count bounds the registers written)
pub(crate) fn loop_count_can_vary(cfs: &[Cf], slots: &[Slot], index: usize) -> bool {
    let Some(close) = loop_end(cfs, index) else {
        return false;
    };
    let relative_writes = cfs[index + 1..close]
        .iter()
        .filter(|cf| cf.opcode().is_exec())
        .flat_map(|cf| cf.exec_instructions())
        .filter(|&(_, is_fetch)| !is_fetch)
        .filter_map(|(address, _)| slots.get(address))
        .any(|&slot| Alu(slot).vector_dest_relative() || Alu(slot).scalar_dest_relative());
    !relative_writes && loop_can_use_spirv(cfs, slots, index, close, false)
}

/// Whether `LOOP_START..LOOP_END` at `loop_index..=close` can be emitted as a structured
/// SPIR-V `OpLoopMerge` loop (including intra-body forward `CondJmp`s and early-exit breaks).
fn loop_can_use_spirv(
    cfs: &[Cf],
    slots: &[Slot],
    loop_index: usize,
    close: usize,
    traced: bool,
) -> bool {
    for (i, cf) in cfs.iter().enumerate() {
        if !(loop_index..=close).contains(&i) && cf.opcode() == CfOpcode::CondJmp {
            let target = cf.jump_address() as usize;
            if (loop_index + 1..=close).contains(&target) {
                return false;
            }
        }
    }
    for j in (loop_index + 1)..close {
        let clause = cfs[j];
        let opcode = clause.opcode();
        if opcode.is_end() {
            return false;
        }
        match opcode {
            CfOpcode::Nop
            | CfOpcode::Alloc
            | CfOpcode::MarkVsFetchDone
            | CfOpcode::LoopStart
            | CfOpcode::LoopEnd => {}
            CfOpcode::CondJmp if clause.jump_address() as usize > j => {}
            op if op.is_exec() && clause_allows_loop(clause, slots, traced) => {}
            _ => return false,
        }
    }
    true
}

fn clause_allows_loop(clause: Cf, slots: &[Slot], traced: bool) -> bool {
    for (address, is_fetch) in clause.exec_instructions() {
        if is_fetch {
            continue;
        }
        // The emitter reports a missing slot if the clause actually executes.
        let Some(&slot) = slots.get(address) else {
            continue;
        };
        let alu = Alu(slot);
        let unsupported = if alu.export() {
            (EXPORT_DATA_FIRST..EXPORT_DATA_FIRST + MEMEXPORT_DATA).contains(&alu.vector_dest())
        } else {
            traced && (alu.vector_dest_relative() || alu.scalar_dest_relative())
        };
        if unsupported {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: Cf = Cf(7 << 44);
    const END: Cf = Cf(8 << 44);
    const NOP: Cf = Cf(0);

    fn jump(target: u64) -> Cf {
        Cf(11 << 44 | 1 << 14 | target)
    }

    fn plan(clauses: &[Cf], start: usize) -> LoopPlan {
        let mut control = ControlConstants::default();
        control.loops[0] = 3;
        LoopPlan::new(
            clauses,
            &[],
            start..clauses.len(),
            &control,
            None,
            0,
            false,
            RuntimeLoops::default(),
        )
        .unwrap()
    }

    #[test]
    fn only_jumps_past_the_current_loop_can_mask_its_next_iteration() {
        // The jump exits the inner loop but only reaches the outer LOOP_END.
        let clauses = [START, START, jump(5), NOP, END, END];
        let outer = plan(&clauses, 0);
        let inner = plan(&clauses, 1);
        assert!(outer.structured && inner.structured);
        let flow = outer.flow(SkipKnown::Exactly(0), true, false);
        assert_eq!(flow.entry.reach(1, true), Reach::All);
        let nested = inner.flow(flow.entry, true, false);
        assert_eq!(nested.entry.reach(2, true), Reach::Partial);
        assert_eq!(nested.after.reach(5, true), Reach::All);

        let masked = outer.flow(SkipKnown::AtMost(6), true, false);
        assert_eq!(masked.entry.reach(1, true), Reach::Partial);
        assert_eq!(masked.after.reach(5, true), Reach::Partial);
    }

    #[test]
    fn jumps_into_a_loop_or_backwards_require_unrolling() {
        assert!(!plan(&[jump(2), START, NOP, END], 1).structured);
        assert!(!plan(&[START, NOP, jump(1), END], 0).structured);
        assert!(plan(&[jump(1), START, jump(3), END], 1).structured);
    }
}
