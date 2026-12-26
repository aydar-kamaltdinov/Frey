// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Lower Xenos clauses to SPIR-V. Forward jumps advance a per-lane skip
//! register. Counted loops and nested back edges each own their body range.

use super::*;
use std::ops::Range;

impl DecodedShader {
    pub(super) fn emit_clauses(
        &self,
        builder: &mut Builder,
        range: Range<usize>,
        control: &ControlConstants,
    ) -> Result<(), String> {
        let Self {
            clauses: cfs,
            slots,
            ..
        } = self;
        let Range { start, end } = range;
        let mut index = start;
        let combine_predicates =
            builder.stage == Stage::Vertex && builder.trace.is_none() && builder.active.is_none();
        let mut next_region = start;
        while index < end {
            if let Some(back) = self.back_edge(builder, index, end) {
                self.emit_jump_loop(builder, index..back, control)?;
                index = back + 1;
                continue;
            }
            let clause = cfs[index];
            let opcode = clause.opcode();
            let reach = builder.skip_known.reach(index, builder.jumps);
            if reach == Reach::None && opcode != CfOpcode::LoopStart {
                index += 1;
                continue;
            }
            if combine_predicates && reach == Reach::Partial && !predicate_branches() {
                if let Some(next) = builder.emit_guarded_span(self, index..end, control)? {
                    index = next;
                    continue;
                }
            }
            if combine_predicates && reach == Reach::All && index >= next_region {
                let (examined, emitted) =
                    predicate_runs::emit(builder, cfs, index, end, slots, control)?;
                next_region = index + examined;
                if emitted {
                    index = next_region;
                    continue;
                }
            }
            let notes = &mut builder.usage.notes;
            questions::control_flow(clause, |question| note_once(notes, question));
            match opcode {
                CfOpcode::Nop | CfOpcode::Alloc | CfOpcode::MarkVsFetchDone => {}
                op if op.is_exec() => builder.emit_exec(index, reach, clause, slots, control)?,
                CfOpcode::CondJmp => {
                    let (target, condition) = Condition::forward_jump(index, clause, control)?;
                    builder.emit_forward_jump(index, reach, target, condition)?;
                }
                CfOpcode::LoopStart => {
                    let plan = loops::LoopPlan::new(
                        cfs,
                        slots,
                        index..end,
                        control,
                        builder.jumps.then_some(builder.skip_known),
                        builder.emitted_instructions,
                        builder.trace.is_some(),
                        builder.usage.loops,
                    )?;
                    plan.emit(builder, self, control)?;
                    index = plan.close + 1;
                    continue;
                }
                other => return Err(format!("control flow {other:?}")),
            }
            index += 1;
        }
        Ok(())
    }

    /// The outermost loop closes last when nested loops share a start.
    /// Forward-only shaders never need to search the remaining clauses.
    fn back_edge(&self, builder: &Builder, start: usize, end: usize) -> Option<usize> {
        if self.jumps != Jumps::IncludesBackEdge || !builder.is_jump_target(start) {
            return None;
        }
        (start + 1..end).rev().find(|&index| {
            let clause = self.clauses[index];
            clause.opcode() == CfOpcode::CondJmp && clause.jump_address() as usize == start
        })
    }

    /// The body runs under a lane mask. A lane can jump into the middle or
    /// skip past the entire loop. Only lanes taking the back edge reset skip.
    /// Pixel loops keep all four lanes together for implicit texture LODs.
    fn emit_jump_loop(
        &self,
        builder: &mut Builder,
        body: Range<usize>,
        control: &ControlConstants,
    ) -> Result<(), String> {
        let Range { start, end: back } = body;
        if builder.branch_depth > 0 {
            return Err(format!("jump loop {start}..={back} inside a selection"));
        }
        if predicate_branches() {
            return Err(format!(
                "jump loop {start}..={back} with FREY_PREDICATE_BRANCHES"
            ));
        }
        let jump = self.clauses[back];
        builder.enter_loop();
        // A lane can enter and leave at different clauses on each iteration.
        builder.skip_known = SkipKnown::AtMost(SKIP_ALL);
        let lane = builder.m.id();
        builder.jump_loop_lanes.push(lane);
        let entering = builder
            .active
            .unwrap_or_else(|| builder.m.bool_constant(true));
        builder.code(op::STORE, &[lane, entering]);
        let [header, body, cont, merge] = std::array::from_fn(|_| builder.m.id());
        builder.code(op::BRANCH, &[header]);
        builder.label(header);
        builder.code(
            op::LOOP_MERGE,
            &[merge, cont, value::LOOP_CONTROL_DONT_UNROLL],
        );
        builder.code(op::BRANCH, &[body]);
        builder.label(body);
        let running = builder.compute(op::LOAD, builder.boolean, &[lane]);
        builder.when_active(running, |builder| {
            self.emit_clauses(builder, start..back, control)
        })?;
        builder.skip_known = SkipKnown::AtMost(SKIP_ALL);
        let again = builder.jump_again(start, back, running, Condition::jump(jump, control));
        builder.code(op::STORE, &[lane, again]);
        let repeat = if builder.stage == Stage::Pixel {
            builder.quad_any(again)
        } else {
            again
        };
        builder.code(op::BRANCH, &[cont]);
        builder.label(cont);
        builder.code(op::BRANCH_CONDITIONAL, &[repeat, header, merge]);
        builder.label(merge);
        builder.leave_loop();
        Ok(())
    }
}

impl Builder {
    fn emit_forward_jump(
        &mut self,
        index: usize,
        reach: Reach,
        target: i32,
        condition: Condition,
    ) -> Result<(), String> {
        let jump = |b: &mut Self| {
            b.set_skip(target);
            Ok(())
        };
        self.unless_skipped(index, reach, false, |b| match condition {
            Condition::Always => jump(b),
            // Flags that steer jumps are always baked (`RuntimeFlags::of`)
            Condition::Never | Condition::Flag(..) => Ok(()),
            Condition::Predicate(wanted) => b.when_predicate(wanted, false, jump),
        })
    }

    fn jump_again(&mut self, start: usize, back: usize, running: Id, condition: Condition) -> Id {
        // Only active lanes that reached the jump can take it.
        let skip = self.load_state(StateRegister::Skip);
        let here = self.m.int_constant(back as i32);
        let reached = self.compute(op::S_LESS_THAN_EQUAL, self.boolean, &[skip, here]);
        let reached = self.compute(op::LOGICAL_AND, self.boolean, &[reached, running]);
        let again = match condition {
            Condition::Always => reached,
            Condition::Never | Condition::Flag(..) => self.m.bool_constant(false),
            Condition::Predicate(wanted) => {
                let predicate = self.predicate_condition(wanted);
                self.compute(op::LOGICAL_AND, self.boolean, &[reached, predicate])
            }
        };
        let resume = self.m.int_constant(start as i32);
        let next_skip = self.compute(op::SELECT, self.int, &[again, resume, skip]);
        self.store_state(StateRegister::Skip, next_skip);
        again
    }

    /// Fine derivatives of the 0/1 flags propagate a true flag across
    /// the row, then between rows. All lanes execute both derivatives.
    fn quad_any(&mut self, predicate: Id) -> Id {
        self.m.enable_derivative_control();
        let float = self.float;
        let (one, zero) = (self.fconst(1.0), self.fconst(0.0));
        let flag = self.compute(op::SELECT, float, &[predicate, one, zero]);
        let across = self.compute(op::DPDX_FINE, float, &[flag]);
        let across = self.glsl(float, glsl::F_ABS, &[across]);
        let row = self.compute(op::F_ADD, float, &[flag, across]);
        let down = self.compute(op::DPDY_FINE, float, &[row]);
        let down = self.glsl(float, glsl::F_ABS, &[down]);
        let quad = self.compute(op::F_ADD, float, &[row, down]);
        self.compute(op::F_ORD_GREATER_THAN, self.boolean, &[quad, zero])
    }
}
