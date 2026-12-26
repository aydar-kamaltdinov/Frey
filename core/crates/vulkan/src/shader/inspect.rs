// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Fast single-pass microcode interface inspection (`O(clauses)`, without loop unrolling or
//! SPIR-V SSA construction) so the GPU thread can bind vertex buffers, constants, interpolants,
//! and textures immediately while `frey-pipelines` worker threads translate SPIR-V and create
//! the `VkShaderModule`.
//!
//! Shaders whose binding layout depends on loop-unrolled record counts (`memexport`) or SPIR-V
//! SSA expression solving (computed vertex fetch indices) return `Ok(None)` and use synchronous
//! `translate_decoded` as the single source of truth.

use frey_gpu::shader::disasm::Stage;
use frey_gpu::shader::questions;
use frey_gpu::shader::ucode::*;

use crate::shader_analysis::ControlConstants;

use super::{
    interface::Export, loops::LoopPlan, note_once, predicate_branches, relative_registers,
    scalar_operation_translated, vector_operation_translated, Condition, DecodedShader, Jumps,
    Reach, SamplerMode, ShaderUsage, SkipKnown, Translated, FETCH_GET_GRADIENTS,
    FETCH_SET_TEXTURE_LOD, PREDICATE_CLEAR, SKIP_ALL,
};

pub(crate) fn inspect_interface(
    decoded: &DecodedShader,
    stage: Stage,
    control: &ControlConstants,
    volumes: u32,
    cubes: u32,
) -> Result<Option<Translated>, String> {
    if predicate_branches() {
        return Ok(None);
    }
    decoded.validate(stage, control)?;
    if decoded.jumps == Jumps::IncludesBackEdge {
        return Ok(None);
    }
    SamplerMode::Instruction.with_fallback(|sampler_mode| {
        let mut usage = ShaderUsage::new(stage, control.patch, sampler_mode);
        usage.flags = decoded.flags(stage);
        usage.loops = decoded.loops(stage);
        let mut inspector = Inspector {
            stage,
            usage,
            volumes,
            cubes,
            jumps: decoded.jumps != Jumps::None,
            skip_known: SkipKnown::Exactly(0),
            loop_range: None,
            emitted_instructions: 0,
            needs_full_translate: false,
            index_written: false,
        };
        let res = inspector.walk_clauses(decoded, 0..decoded.clauses.len(), control);
        let full = inspector.usage.bindings_full;
        (res.map(|()| inspector.finish()), full)
    })
}

struct Inspector {
    stage: Stage,
    usage: ShaderUsage,
    volumes: u32,
    cubes: u32,
    jumps: bool,
    skip_known: SkipKnown,
    /// Innermost (start, step, count) for aL-relative destinations.
    loop_range: Option<(i32, i32, u32)>,
    emitted_instructions: u32,
    needs_full_translate: bool,
    index_written: bool,
}

impl Inspector {
    fn walk_clauses(
        &mut self,
        shader: &DecodedShader,
        range: std::ops::Range<usize>,
        control: &ControlConstants,
    ) -> Result<(), String> {
        let mut index = range.start;
        while index < range.end && !self.needs_full_translate {
            let clause = shader.clauses[index];
            let opcode = clause.opcode();
            let reach = self.skip_known.reach(index, self.jumps);
            if reach == Reach::None && opcode != CfOpcode::LoopStart {
                index += 1;
                continue;
            }
            questions::control_flow(clause, |question| {
                note_once(&mut self.usage.notes, question)
            });
            match opcode {
                CfOpcode::Nop | CfOpcode::Alloc | CfOpcode::MarkVsFetchDone => {}
                op if op.is_exec() => self.inspect_exec(clause, &shader.slots, control, reach)?,
                CfOpcode::CondJmp => self.inspect_jump(index, clause, control, reach)?,
                CfOpcode::LoopStart => {
                    index = self.inspect_loop(shader, index..range.end, control)?;
                }
                other => return Err(format!("control flow {other:?}")),
            }
            index += 1;
        }
        Ok(())
    }

    fn inspect_jump(
        &mut self,
        index: usize,
        clause: Cf,
        control: &ControlConstants,
        reach: Reach,
    ) -> Result<(), String> {
        let (target, condition) = Condition::forward_jump(index, clause, control)?;
        if condition != Condition::Never {
            let all_lanes = reach == Reach::All && condition == Condition::Always;
            self.skip_known.store(target, all_lanes);
        }
        Ok(())
    }

    /// Return the matching LOOP_END so the outer walk can advance past it.
    fn inspect_loop(
        &mut self,
        shader: &DecodedShader,
        range: std::ops::Range<usize>,
        control: &ControlConstants,
    ) -> Result<usize, String> {
        let start = range.start;
        let plan = LoopPlan::new(
            &shader.clauses,
            &shader.slots,
            range,
            control,
            self.jumps.then_some(self.skip_known),
            self.emitted_instructions,
            false,
            self.usage.loops,
        )?;
        if plan.count == 0 {
            return Ok(plan.close);
        }
        // An unrolled loop can visit different clauses in each copy.
        let body = start + 1..plan.close;
        if !plan.structured
            && plan.count > 1
            && shader.clauses[body.clone()]
                .iter()
                .any(|c| c.opcode() == CfOpcode::CondJmp || c.opcode().is_end())
        {
            self.needs_full_translate = true;
            return Ok(plan.close);
        }
        let (initial, step) = control.loop_start_step(shader.clauses[start].loop_id());
        let outer = self.loop_range.replace((initial, step, plan.count));
        let before = self.emitted_instructions;
        if plan.structured {
            let flow = plan.flow(self.skip_known, self.jumps, self.stage == Stage::Vertex);
            self.skip_known = flow.entry;
            self.walk_clauses(shader, body, control)?;
            self.skip_known = flow.after;
        } else {
            self.walk_clauses(shader, body, control)?;
        }
        self.loop_range = outer;
        self.emitted_instructions = before + plan.instructions;
        Ok(plan.close)
    }

    fn inspect_exec(
        &mut self,
        clause: Cf,
        slots: &[Slot],
        control: &ControlConstants,
        reach: Reach,
    ) -> Result<(), String> {
        let condition = Condition::exec(clause, control, self.usage.flags);
        if condition != Condition::Never {
            // Only pixel fetches with implicit LOD need lane-mask diagnostics.
            let masked = self.stage == Stage::Pixel
                && (reach == Reach::Partial || matches!(condition, Condition::Predicate(_)));
            self.inspect_instructions(clause, slots, masked)?;
        }
        // EXEC_END terminates every lane that reached it, even with a false predicate.
        if clause.opcode().is_end() {
            self.skip_known.store(SKIP_ALL, reach == Reach::All);
        }
        Ok(())
    }

    fn inspect_instructions(
        &mut self,
        clause: Cf,
        slots: &[Slot],
        masked: bool,
    ) -> Result<(), String> {
        super::exec::account_instructions(&mut self.emitted_instructions, clause)?;
        for (address, is_fetch) in clause.exec_instructions() {
            if self.needs_full_translate {
                return Ok(());
            }
            let slot = *slots
                .get(address)
                .ok_or_else(|| format!("instruction {address} past the end"))?;
            if is_fetch {
                let fetch = Fetch(slot);
                self.inspect_fetch(fetch, masked || fetch.predicate_select())?;
            } else {
                self.inspect_alu(Alu(slot))?;
            }
        }
        Ok(())
    }

    fn touch_source(&mut self, alu: Alu, number: u32) {
        let source = alu.source(number);
        if !source.temporary {
            let relative = alu.constant_relative(number);
            self.usage.constants.record(source.index, relative);
        }
    }

    fn note_register_write(&mut self, dest: u32, relative: bool, mask: u32) -> Result<(), String> {
        let writes_r0 = if relative {
            let (start, step, count) = self.loop_range.unwrap_or((0, 0, 1));
            relative_registers(dest, start, step, count)? & 1 != 0
        } else {
            dest == 0
        };
        self.index_written |= writes_r0 && mask & 1 != 0;
        Ok(())
    }

    fn inspect_scalar(&mut self, alu: Alu) -> Result<(), String> {
        let opcode = alu.scalar_opcode();
        match opcode {
            CONSTANT_SCALAR_FIRST..=CONSTANT_SCALAR_LAST => {
                self.usage
                    .constants
                    .record(alu.constant_scalar_operands().constant, false);
            }
            PREDICATE_CLEAR => {}
            _ if !scalar_operation_translated(opcode) => {
                return Err(format!("scalar {}", SCALAR_OPCODES[opcode as usize]));
            }
            _ if !super::alu::scalar_folds_to_zero(alu) => self.touch_source(alu, 3),
            _ => {}
        }
        Ok(())
    }

    fn inspect_alu(&mut self, alu: Alu) -> Result<(), String> {
        let opcode = alu.vector_opcode();
        let &(name, source_count) = VECTOR_OPCODES
            .get(opcode as usize)
            .ok_or_else(|| "vector ?".to_string())?;
        questions::alu(alu, source_count, |question| {
            note_once(&mut self.usage.notes, question)
        });

        let scalar = super::alu::scalar_active(alu);
        let scalar_mask = if scalar { alu.scalar_write_mask() } else { 0 };
        let vector_mask = alu.vector_write_mask();
        // Like alu_body, validate both register destinations before reading operands,
        // even for a masked write. Only writes to R0.x change later vertex indexing.
        if !alu.export() {
            self.note_register_write(alu.vector_dest(), alu.vector_dest_relative(), vector_mask)?;
            self.note_register_write(alu.scalar_dest(), alu.scalar_dest_relative(), scalar_mask)?;
        }
        if scalar {
            self.inspect_scalar(alu)?;
        }
        let computed = vector_mask & !super::alu::shared_export_mask(alu);
        if super::alu::needs_vector(opcode, computed) {
            if !vector_operation_translated(opcode) {
                return Err(format!("vector {name}"));
            }
            for src in 1..=source_count {
                self.touch_source(alu, src);
            }
        }
        // Both units export through vector_dest, including channels set to 1.0.
        if alu.export() && (vector_mask | scalar_mask) != 0 {
            let export = self.usage.record_export(self.stage, alu.vector_dest())?;
            self.needs_full_translate |= matches!(export, Export::Memory);
        }
        Ok(())
    }

    fn validate_fetch_dest(&mut self, fetch: Fetch) -> Result<(), String> {
        if fetch.dest_channels().contains(&SELECT_RESERVED) {
            return Err(format!("fetch destination select {SELECT_RESERVED}"));
        }
        self.index_written |= fetch.writes_vertex_index();
        Ok(())
    }

    fn inspect_fetch(&mut self, fetch: Fetch, masked: bool) -> Result<(), String> {
        match fetch.opcode() {
            FETCH_SET_TEXTURE_LOD => Ok(()),
            FETCH_GET_GRADIENTS => {
                if self.stage != Stage::Pixel {
                    return Err("TEX_GET_GRADIENTS outside a pixel shader".into());
                }
                self.validate_fetch_dest(fetch)
            }
            FETCH_VERTEX => self.inspect_vertex_fetch(fetch),
            FETCH_SET_GRADIENTS_HORIZONTAL | FETCH_SET_GRADIENTS_VERTICAL => Ok(()),
            _ => self.inspect_texture_fetch(fetch, masked),
        }
    }

    fn inspect_vertex_fetch(&mut self, fetch: Fetch) -> Result<(), String> {
        let notes = &mut self.usage.notes;
        questions::vertex_fetch(fetch, |question| note_once(notes, question));
        if self.stage != Stage::Vertex {
            return Err("vertex fetch in a pixel shader".into());
        }
        if self.loop_range.is_some() {
            self.needs_full_translate = true;
            return Ok(());
        }
        let access = self.usage.inputs.record(fetch, self.index_written)?;
        if access.computed {
            self.needs_full_translate = true;
            return Ok(());
        }
        self.validate_fetch_dest(fetch)
    }

    fn inspect_texture_fetch(&mut self, fetch: Fetch, masked: bool) -> Result<(), String> {
        self.usage
            .texture_plan(fetch, self.stage, masked, self.volumes, self.cubes)?;
        self.validate_fetch_dest(fetch)
    }

    fn finish(self) -> Option<Translated> {
        if self.needs_full_translate {
            return None;
        }
        let vertex_computed = vec![None; self.usage.inputs.slots.len()];
        Some(self.usage.finish(Vec::new(), vertex_computed, 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::tests::{sampler_overflow_program, FABLE_DOWNSAMPLE, VERTEX};
    use crate::shader::translate;

    fn assert_interface_matches(
        words: &[u32],
        stage: Stage,
        interpolants: u32,
        volumes: u32,
        cubes: u32,
        control: &ControlConstants,
    ) {
        let full = translate(words, stage, interpolants, volumes, cubes, control);
        let inspected =
            inspect_interface(&DecodedShader::new(words), stage, control, volumes, cubes);
        match (inspected, full) {
            (Ok(Some(fast)), Ok(full)) => {
                assert_eq!(fast.interface_difference(&full), None);
            }
            (Ok(None), _) => {}
            (Err(fast_err), Err(full_err)) => assert_eq!(fast_err, full_err),
            (other_fast, other_full) => {
                panic!("mismatch: fast={other_fast:?} vs full={other_full:?}")
            }
        }
    }

    #[test]
    fn fast_interface_matches_full_translation_across_stages_and_sampler_overflow() {
        let control = ControlConstants::default();
        assert_interface_matches(&VERTEX, Stage::Vertex, 0, 0, 0, &control);
        assert_interface_matches(&FABLE_DOWNSAMPLE, Stage::Pixel, 0, 0, 0, &control);

        let with_param_gen = ControlConstants {
            param_gen: 1,
            ..control
        };
        assert_interface_matches(&FABLE_DOWNSAMPLE, Stage::Pixel, 0, 0, 0, &with_param_gen);

        let overflow_words = sampler_overflow_program();
        assert_interface_matches(&overflow_words, Stage::Pixel, 0, 0, 0, &control);
    }

    #[test]
    fn an_interface_differing_from_the_translation_names_the_field() {
        // The pipeline thread refuses such a module: its draws were bound by the inspection
        let control = ControlConstants::default();
        let full = translate(&FABLE_DOWNSAMPLE, Stage::Pixel, 0, 0, 0, &control).unwrap();
        let fast = inspect_interface(
            &DecodedShader::new(&FABLE_DOWNSAMPLE),
            Stage::Pixel,
            &control,
            0,
            0,
        )
        .unwrap()
        .unwrap();
        assert_eq!(fast.interface_difference(&full), None);
        let mut textures = fast.clone();
        textures.textures.push(31);
        assert_eq!(textures.interface_difference(&full), Some("textures"));
        let mut constants = fast.clone();
        constants.constants_used[3] ^= 1;
        assert_eq!(
            constants.interface_difference(&full),
            Some("constants used")
        );
        let mut notes = fast;
        notes
            .notes
            .push("an approximation the translation does not make");
        assert_eq!(notes.interface_difference(&full), Some("notes"));
    }
}
