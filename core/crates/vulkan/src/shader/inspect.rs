// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Fast single-pass microcode interface inspection (`O(clauses)`, without loop unrolling or
//! SPIR-V SSA construction) so the GPU thread can bind vertex buffers, constants, interpolants,
//! and textures immediately while `frey-pipelines` worker threads translate SPIR-V and create
//! the `VkShaderModule`.
//!
//! Shaders whose binding layout depends on loop-unrolled record counts (`memexport`) or SPIR-V
//! SSA expression solving (computed vertex fetch indices) return `Ok(None)` and use synchronous
//! `translate_with_sampler_lod_bias` as the single source of truth.

use frey_gpu::shader::disasm::{slots, Stage};
use frey_gpu::shader::questions;
use frey_gpu::shader::ucode::*;

use crate::sampler_cache::{SamplerOverride, TextureBinding};
use crate::shader_analysis::{control_flow, ControlConstants, FETCH_GET_WEIGHTS};

use super::{
    backward_jump_to, constant_runs, format, loop_can_use_spirv, note_once, packed_layout,
    predicate_branches, scalar_operation_translated, unrolled_size, vector_operation_translated,
    SkipKnown, Translated, ANISOTROPY_FROM_CONSTANT, COLOR_TARGETS, EXPORT_ADDRESS,
    EXPORT_DATA_FIRST, EXPORT_DEPTH, EXPORT_POINT_SIZE, EXPORT_POSITION, FETCH_GET_GRADIENTS,
    FETCH_SET_TEXTURE_LOD, FILTER_FROM_CONSTANT, INTERPOLANTS, MAX_EMITTED_INSTRUCTIONS,
    MAX_UNROLLED_ITERATIONS, MEMEXPORT_DATA, PATCH_HARDWARE, PATCH_QUAD, PREDICATE_CLEAR,
    PREDICATE_PUSH_FIRST, PREDICATE_PUSH_LAST, REGISTERS, RELATIVE_FIRST_CONSTANT,
    RELATIVE_SECOND_CONSTANT, RETAIN_PREVIOUS, SCALAR_NONE, SCALAR_SET_GREATER, SELECT_KEEP,
    SELECT_ONE, SELECT_ZERO, SKIP_ALL, SPIRV_LOOP_MIN_BODY, SPIRV_LOOP_MIN_ITERATIONS,
    STAGE_CONSTANTS, TEXTURE_BINDINGS, VERTEX_FETCH_MINI_BIT, VERTEX_SLOTS, VERTEX_TEXTURES,
    VERTEX_TEXTURE_FIRST,
};

pub(crate) fn inspect_interface(
    words: &[u32],
    stage: Stage,
    control: &ControlConstants,
    volumes: u32,
    cubes: u32,
) -> Result<Option<Translated>, String> {
    if predicate_branches() {
        return Ok(None);
    }
    if stage == Stage::Pixel
        && control.param_gen != 0
        && !(1..=REGISTERS).contains(&(control.param_gen & 0xFF))
    {
        return Err("PARAM_GEN position register outside the pixel register file".into());
    }
    let slots = slots(words);
    let cfs = control_flow(&slots);
    if !cfs.iter().any(|clause| clause.opcode().is_end()) {
        return Err("no EXEC_END".into());
    }
    if cfs
        .iter()
        .enumerate()
        .any(|(i, _)| backward_jump_to(&cfs, i, cfs.len()).is_some())
    {
        return Ok(None);
    }
    let jumps = cfs
        .iter()
        .any(|clause| clause.opcode() == CfOpcode::CondJmp);
    let run = |overrides: bool, exhausted: bool| {
        let mut inspector = Inspector {
            stage,
            patch: control.patch,
            volumes,
            cubes,
            jumps,
            skip_known: SkipKnown::Exactly(0),
            masked_depth: 0,
            branch_depth: 0,
            loop_ranges: Vec::new(),
            emitted_instructions: 0,
            sampler_overrides: overrides,
            sampler_bindings_full: false,
            needs_full_translate: false,
            samplers: Vec::new(),
            vertex_slots: Vec::new(),
            vertex_words: Vec::new(),
            vertex_strides: Vec::new(),
            vertex_range_strides: Vec::new(),
            position_fetch: None,
            position_format: 0,
            position_signed: false,
            position_index_computed: false,
            last_fetch: None,
            index_written: false,
            interpolants_written: 0,
            colors_written: 0,
            constants_read: 0,
            constants_used: [0; 4],
            notes: Vec::new(),
        };
        if exhausted {
            inspector.note(
                "sampler overrides exceed this stage's descriptor slots; using fetch constants",
            );
        }
        let res = inspector.walk_clauses(&cfs, &slots, 0, cfs.len(), control);
        let full = inspector.sampler_bindings_full;
        (res.map(|()| inspector.finish()), full)
    };
    let (result, full) = run(true, false);
    if full {
        run(false, true).0
    } else {
        result
    }
}

struct Inspector {
    stage: Stage,
    patch: u32,
    volumes: u32,
    cubes: u32,
    jumps: bool,
    skip_known: SkipKnown,
    /// Non-zero when executing under a runtime lane mask (`when_active` in `Builder`).
    masked_depth: u32,
    /// Non-zero when executing inside a structured selection (`branch_merging` in `Builder`).
    branch_depth: u32,
    /// Enclosing `(start, step, count)` loop bounds for `aL`-relative register destinations.
    loop_ranges: Vec<(i32, i32, u32)>,
    emitted_instructions: u32,
    sampler_overrides: bool,
    sampler_bindings_full: bool,
    needs_full_translate: bool,
    samplers: Vec<TextureBinding>,
    vertex_slots: Vec<u32>,
    vertex_words: Vec<u32>,
    vertex_strides: Vec<u32>,
    vertex_range_strides: Vec<u32>,
    position_fetch: Option<(usize, u32)>,
    position_format: u32,
    position_signed: bool,
    position_index_computed: bool,
    last_fetch: Option<(u32, u32)>,
    index_written: bool,
    interpolants_written: u32,
    colors_written: u32,
    constants_read: u32,
    constants_used: [u64; 4],
    notes: Vec<&'static str>,
}

impl Inspector {
    fn tessellated(&self) -> bool {
        self.stage == Stage::Vertex
            && self.patch & PATCH_QUAD != 0
            && self.patch & PATCH_HARDWARE != 0
    }

    fn note(&mut self, what: &'static str) {
        note_once(&mut self.notes, what);
    }

    fn needs_runtime_skip_check(&self, index: usize) -> bool {
        if !self.jumps {
            return false;
        }
        let clause = index as i32;
        match self.skip_known {
            SkipKnown::Exactly(skip) if skip > clause => false,
            SkipKnown::Exactly(skip) | SkipKnown::AtMost(skip) if skip <= clause => false,
            SkipKnown::Exactly(_) | SkipKnown::AtMost(_) => true,
        }
    }

    fn set_skip(&mut self, clause: i32) {
        self.skip_known = if self.masked_depth == 0 && self.branch_depth == 0 {
            SkipKnown::Exactly(clause)
        } else {
            match self.skip_known {
                SkipKnown::Exactly(skip) | SkipKnown::AtMost(skip) => {
                    SkipKnown::AtMost(skip.max(clause))
                }
            }
        };
    }

    fn with_masked(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        self.masked_depth += 1;
        let result = body(self);
        self.masked_depth -= 1;
        result
    }

    fn with_branch(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        self.branch_depth += 1;
        let result = body(self);
        self.branch_depth -= 1;
        result
    }

    fn unless_skipped(
        &mut self,
        index: usize,
        body: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        if !self.jumps {
            return body(self);
        }
        let clause = index as i32;
        match self.skip_known {
            SkipKnown::Exactly(skip) if skip > clause => return Ok(()),
            SkipKnown::Exactly(skip) | SkipKnown::AtMost(skip) if skip <= clause => {
                return body(self);
            }
            SkipKnown::Exactly(_) | SkipKnown::AtMost(_) => {}
        }
        self.with_masked(body)
    }

    fn walk_clauses(
        &mut self,
        cfs: &[Cf],
        slots: &[Slot],
        start: usize,
        end: usize,
        control: &ControlConstants,
    ) -> Result<(), String> {
        let mut index = start;
        while index < end {
            if self.needs_full_translate {
                return Ok(());
            }
            let clause = cfs[index];
            let opcode = clause.opcode();
            if self.jumps {
                if let SkipKnown::Exactly(skip) = self.skip_known {
                    if opcode != CfOpcode::LoopStart && skip > index as i32 {
                        index += 1;
                        continue;
                    }
                }
            }
            let notes = &mut self.notes;
            questions::control_flow(clause, |question| note_once(notes, question));
            match opcode {
                CfOpcode::Nop | CfOpcode::Alloc | CfOpcode::MarkVsFetchDone => {}
                CfOpcode::Exec
                | CfOpcode::ExecEnd
                | CfOpcode::CondExec
                | CfOpcode::CondExecEnd
                | CfOpcode::CondPredExec
                | CfOpcode::CondPredExecEnd
                | CfOpcode::CondExecPredClean
                | CfOpcode::CondExecPredCleanEnd => {
                    let is_end = opcode.is_end();
                    // In Stage::Vertex without active lane mask, runtime skip checks coalesce
                    // into a structured `branch_merging` (`active == None`), whereas Stage::Pixel
                    // uses `when_active`.
                    let vertex_branch_skip = self.stage == Stage::Vertex
                        && self.masked_depth == 0
                        && self.needs_runtime_skip_check(index)
                        && !is_end;
                    let exec_clause = |inspector: &mut Self| -> Result<(), String> {
                        match opcode {
                            CfOpcode::Exec | CfOpcode::ExecEnd => {
                                inspector.inspect_exec(clause, slots)?
                            }
                            CfOpcode::CondExec
                            | CfOpcode::CondExecEnd
                            | CfOpcode::CondExecPredClean
                            | CfOpcode::CondExecPredCleanEnd => {
                                if control.bool(clause.bool_address()) == clause.condition() {
                                    inspector.inspect_exec(clause, slots)?;
                                }
                            }
                            _ if inspector.stage == Stage::Vertex => {
                                inspector.with_branch(|s| s.inspect_exec(clause, slots))?;
                            }
                            _ => {
                                inspector.with_masked(|s| s.inspect_exec(clause, slots))?;
                            }
                        }
                        if is_end {
                            inspector.set_skip(SKIP_ALL);
                        }
                        Ok(())
                    };
                    if vertex_branch_skip {
                        let saved = self.skip_known;
                        self.with_branch(|s| {
                            s.skip_known = SkipKnown::AtMost(index as i32);
                            exec_clause(s)
                        })?;
                        self.skip_known = saved;
                    } else {
                        self.unless_skipped(index, exec_clause)?;
                    }
                }
                CfOpcode::CondJmp => {
                    let target = clause.jump_address() as usize;
                    if target <= index {
                        return Err(format!(
                            "jump {index} -> {target} (backward, not a nested loop)"
                        ));
                    }
                    self.unless_skipped(index, |inspector| {
                        if clause.force_call() {
                            inspector.set_skip(target as i32);
                        } else if clause.predicated_jump() {
                            inspector.with_masked(|s| {
                                s.set_skip(target as i32);
                                Ok(())
                            })?;
                        } else if control.bool(clause.bool_address()) == clause.condition() {
                            inspector.set_skip(target as i32);
                        }
                        Ok(())
                    })?;
                }
                CfOpcode::LoopStart => {
                    let mut depth = 0;
                    let close = (index + 1..end)
                        .find(|&i| match cfs[i].opcode() {
                            CfOpcode::LoopStart => {
                                depth += 1;
                                false
                            }
                            CfOpcode::LoopEnd if depth == 0 => true,
                            CfOpcode::LoopEnd => {
                                depth -= 1;
                                false
                            }
                            _ => false,
                        })
                        .ok_or("LOOP_START without its LOOP_END")?;
                    let count = control.loop_count(clause.loop_id());
                    if count > MAX_UNROLLED_ITERATIONS {
                        return Err(format!("loop of {count} iterations"));
                    }
                    if self.jumps {
                        if let SkipKnown::Exactly(skip) = self.skip_known {
                            if skip > close as i32 {
                                index = close + 1;
                                continue;
                            }
                        }
                    }
                    let body_size = unrolled_size(cfs, index + 1, close, control);
                    let use_spirv = (count >= SPIRV_LOOP_MIN_ITERATIONS
                        || (count >= 2 && body_size >= SPIRV_LOOP_MIN_BODY))
                        && loop_can_use_spirv(cfs, slots, index, close, false);
                    let added = if use_spirv {
                        body_size
                    } else {
                        u64::from(count) * body_size
                    };
                    if u64::from(self.emitted_instructions) + added
                        > u64::from(MAX_EMITTED_INSTRUCTIONS)
                    {
                        return Err(format!(
                            "unrolled loops past {MAX_EMITTED_INSTRUCTIONS} instructions"
                        ));
                    }
                    if count == 0 {
                        index = close + 1;
                        continue;
                    }
                    // If a multi-iteration loop contains jumps or ends inside its body, defer
                    // to `Builder` so intra-loop skip state across unrolled vs SPIR-V loops
                    // stays single-sourced.
                    if count > 1
                        && cfs[index + 1..close]
                            .iter()
                            .any(|c| c.opcode() == CfOpcode::CondJmp || c.opcode().is_end())
                    {
                        self.needs_full_translate = true;
                        return Ok(());
                    }
                    let (loop_start, loop_step) = control.loop_start_step(clause.loop_id());
                    let before_instructions = self.emitted_instructions;
                    self.loop_ranges.push((loop_start, loop_step, count));
                    let body_res = self.walk_clauses(cfs, slots, index + 1, close, control);
                    self.loop_ranges.pop();
                    body_res?;
                    self.emitted_instructions = before_instructions.saturating_add(added as u32);
                    index = close + 1;
                    continue;
                }
                other => return Err(format!("control flow {other:?}")),
            }
            index += 1;
        }
        Ok(())
    }

    fn inspect_exec(&mut self, clause: Cf, slots: &[Slot]) -> Result<(), String> {
        self.emitted_instructions += clause.exec_count();
        if self.emitted_instructions > MAX_EMITTED_INSTRUCTIONS {
            return Err(format!(
                "unrolled loops past {MAX_EMITTED_INSTRUCTIONS} instructions"
            ));
        }
        let sequence = clause.exec_sequence();
        for i in 0..clause.exec_count() {
            if self.needs_full_translate {
                return Ok(());
            }
            let address = (clause.exec_address() + i) as usize;
            let slot = *slots
                .get(address)
                .ok_or_else(|| format!("instruction {address} past the end"))?;
            let is_fetch = (sequence >> (2 * i)) & 1 != 0;
            if is_fetch {
                let fetch = Fetch(slot);
                if fetch.predicate_select() {
                    self.with_masked(|s| s.inspect_fetch(fetch))?;
                } else {
                    self.inspect_fetch(fetch)?;
                }
            } else {
                let alu = Alu(slot);
                if alu.predicate_select() & 2 != 0 {
                    self.with_masked(|s| s.inspect_alu(alu))?;
                } else {
                    self.inspect_alu(alu)?;
                }
            }
        }
        Ok(())
    }

    fn record_constant(&mut self, index: u32, relative: bool) {
        if !relative {
            self.constants_read = self.constants_read.max(index + 1);
            if index < STAGE_CONSTANTS {
                self.constants_used[index as usize / 64] |= 1 << (index % 64);
            }
        } else {
            self.constants_read = STAGE_CONSTANTS;
            self.constants_used = [u64::MAX; 4];
        }
    }

    fn source_is_relative(&self, alu: Alu, number: u32) -> bool {
        alu.relative_address() && {
            let earlier = (1..number).filter(|&n| !alu.source(n).temporary).count();
            match earlier {
                0 => alu.0.bit(RELATIVE_FIRST_CONSTANT),
                1 => alu.0.bit(RELATIVE_SECOND_CONSTANT),
                _ => false,
            }
        }
    }

    fn touch_source(&mut self, alu: Alu, number: u32) {
        let source = alu.source(number);
        if !source.temporary {
            let relative = self.source_is_relative(alu, number);
            self.record_constant(source.index, relative);
        }
    }

    fn validate_and_note_dest(
        &mut self,
        dest: u32,
        relative: bool,
        export: bool,
        mask: u32,
    ) -> Result<(), String> {
        if export {
            if mask == 0 {
                return Ok(());
            }
            if (EXPORT_ADDRESS..EXPORT_DATA_FIRST + MEMEXPORT_DATA).contains(&dest) {
                if self.stage != Stage::Vertex {
                    return Err(format!("{:?} memory export", self.stage));
                }
                self.needs_full_translate = true;
                return Ok(());
            }
            match (self.stage, dest) {
                (Stage::Vertex, EXPORT_POSITION | EXPORT_POINT_SIZE) => {}
                (Stage::Vertex, n) if n < INTERPOLANTS => {
                    self.interpolants_written |= 1 << n;
                }
                (Stage::Pixel, EXPORT_DEPTH) => {}
                (Stage::Pixel, n) if n < COLOR_TARGETS => {
                    self.colors_written |= 1 << n;
                }
                (stage, n) => return Err(format!("{stage:?} export {n}")),
            }
            return Ok(());
        }
        if !relative {
            if mask != 0 && dest == 0 && mask & 1 != 0 {
                self.index_written = true;
            }
            return Ok(());
        }
        let (start, step, count) = self.loop_ranges.last().copied().unwrap_or((0, 0, 1));
        for it in 0..count as i32 {
            let al = start + it * step;
            let index = dest as i32 + al;
            if !(0..REGISTERS as i32).contains(&index) {
                return Err(format!("relative destination r{dest} + aL {al}"));
            }
            if mask != 0 && index == 0 && mask & 1 != 0 {
                self.index_written = true;
            }
        }
        Ok(())
    }

    fn inspect_alu(&mut self, alu: Alu) -> Result<(), String> {
        let vector_opcode = alu.vector_opcode();
        let (_, source_count) = *VECTOR_OPCODES
            .get(vector_opcode as usize)
            .ok_or_else(|| "vector ?".to_string())?;
        let notes = &mut self.notes;
        questions::alu(alu, source_count, |question| note_once(notes, question));

        // Validate destination indices before reading operands, matching `Builder::alu_body`.
        self.validate_and_note_dest(
            alu.vector_dest(),
            alu.vector_dest_relative(),
            alu.export(),
            0,
        )?;
        self.validate_and_note_dest(
            alu.scalar_dest(),
            alu.scalar_dest_relative(),
            alu.export(),
            0,
        )?;

        let scalar_opcode = alu.scalar_opcode();
        let vector_active = alu.vector_write_mask() != 0
            || matches!(vector_opcode, 24..=27)
            || (PREDICATE_PUSH_FIRST..=PREDICATE_PUSH_LAST).contains(&vector_opcode);
        let scalar_active = scalar_opcode != SCALAR_NONE
            && !(scalar_opcode == RETAIN_PREVIOUS && alu.scalar_write_mask() == 0);
        let both_write = if alu.export() && vector_active && scalar_active {
            alu.vector_write_mask() & alu.scalar_write_mask()
        } else {
            0
        };
        let vector_mask = alu.vector_write_mask() & !both_write;
        let vector_needs_compute = vector_mask != 0
            || matches!(vector_opcode, 24..=27)
            || (PREDICATE_PUSH_FIRST..=PREDICATE_PUSH_LAST).contains(&vector_opcode);

        // Scalar operand constant tracking + opcode validation (`read_scalar_operands` + `scalar_operation`).
        let mut scalar_writes = false;
        if scalar_active {
            if (CONSTANT_SCALAR_FIRST..=CONSTANT_SCALAR_LAST).contains(&scalar_opcode) {
                let operands = alu.constant_scalar_operands();
                self.record_constant(operands.constant, false);
                scalar_writes = true;
            } else if scalar_opcode == PREDICATE_CLEAR {
                scalar_writes = true;
            } else {
                let src3 = alu.source(3);
                // The translator's one fold (`SETGTs -|x|` is 0.0) reads no register
                let folded_zero =
                    scalar_opcode == SCALAR_SET_GREATER && src3.absolute && src3.negate;
                if !folded_zero {
                    self.touch_source(alu, 3);
                }
                if !scalar_operation_translated(scalar_opcode) {
                    let name = SCALAR_OPCODES
                        .get(scalar_opcode as usize)
                        .copied()
                        .unwrap_or("?");
                    return Err(format!("scalar {name}"));
                }
                scalar_writes = true;
            }
        }

        // Vector operand constant tracking + opcode validation (`alu_body` + `vector_operation`).
        let mut vector_writes = false;
        if vector_needs_compute {
            if !vector_operation_translated(vector_opcode) {
                let name = VECTOR_OPCODES
                    .get(vector_opcode as usize)
                    .map_or("?", |o| o.0);
                return Err(format!("vector {name}"));
            }
            for src in 1..=source_count {
                self.touch_source(alu, src);
            }
            vector_writes = true;
        }

        if both_write != 0 {
            self.validate_and_note_dest(
                alu.vector_dest(),
                alu.vector_dest_relative(),
                true,
                both_write,
            )?;
        }
        if vector_writes && vector_mask != 0 {
            self.validate_and_note_dest(
                alu.vector_dest(),
                alu.vector_dest_relative(),
                alu.export(),
                vector_mask,
            )?;
        }
        if scalar_writes {
            let scalar_mask = alu.scalar_write_mask() & !both_write;
            if scalar_mask != 0 {
                let (dest, rel) = if alu.export() {
                    (alu.vector_dest(), alu.vector_dest_relative())
                } else {
                    (alu.scalar_dest(), alu.scalar_dest_relative())
                };
                self.validate_and_note_dest(dest, rel, alu.export(), scalar_mask)?;
            }
        }
        Ok(())
    }

    fn validate_fetch_dest(&mut self, fetch: Fetch) -> Result<(), String> {
        let mut mask = 0u32;
        let mut swizzle = fetch.dest_swizzle();
        for channel in 0..4 {
            let select = swizzle & 7;
            swizzle >>= 3;
            match select {
                0..=3 | SELECT_ZERO | SELECT_ONE => mask |= 1 << channel,
                SELECT_KEEP => {}
                other => return Err(format!("fetch destination select {other}")),
            }
        }
        if mask != 0 && fetch.dest_register() == 0 && mask & 1 != 0 {
            self.index_written = true;
        }
        Ok(())
    }

    fn inspect_fetch(&mut self, fetch: Fetch) -> Result<(), String> {
        match fetch.opcode() {
            FETCH_SET_TEXTURE_LOD => Ok(()),
            FETCH_GET_GRADIENTS => {
                if self.stage != Stage::Pixel {
                    return Err("TEX_GET_GRADIENTS outside a pixel shader".into());
                }
                self.validate_fetch_dest(fetch)
            }
            FETCH_VERTEX => self.inspect_vertex_fetch(fetch),
            FETCH_TEXTURE => self.inspect_texture_fetch(fetch, false),
            FETCH_GET_WEIGHTS => self.inspect_texture_fetch(fetch, true),
            other => Err(format!("fetch opcode {other}")),
        }
    }

    fn inspect_vertex_fetch(&mut self, fetch: Fetch) -> Result<(), String> {
        let notes = &mut self.notes;
        questions::vertex_fetch(fetch, |question| note_once(notes, question));
        if self.stage != Stage::Vertex {
            return Err("vertex fetch in a pixel shader".into());
        }
        if !self.loop_ranges.is_empty() {
            self.needs_full_translate = true;
            return Ok(());
        }
        if fetch.vertex_exponent_adjust() != 0 {
            return Err("vertex fetch exponent adjust".into());
        }
        let mini = fetch.0.bit(VERTEX_FETCH_MINI_BIT);
        let (constant, stride) = match (mini, self.last_fetch) {
            (true, Some(previous)) => previous,
            _ => (fetch.vertex_constant(), fetch.vertex_stride()),
        };
        self.last_fetch = Some((constant, stride));
        let slot = match self.vertex_slots.iter().position(|&c| c == constant) {
            Some(slot) => slot,
            None if self.vertex_slots.len() < VERTEX_SLOTS => {
                self.vertex_slots.push(constant);
                self.vertex_words.push(0);
                self.vertex_strides.push(stride);
                self.vertex_range_strides.push(stride);
                self.vertex_slots.len() - 1
            }
            None => return Err("too many vertex buffers".into()),
        };
        let format_words = match fetch.vertex_format() {
            format::K_32_FLOAT => 1,
            format::K_32_32_FLOAT => 2,
            format::K_32_32_32_FLOAT => 3,
            format::K_32_32_32_32_FLOAT => 4,
            other => {
                let Some((fields, _)) = packed_layout(other) else {
                    return Err(format!("vertex format {other}"));
                };
                fields.iter().map(|f| f.0 + 1).max().unwrap_or(1)
            }
        };
        let computed = fetch.source_register() != 0
            || fetch.vertex_source_swizzle() != 0
            || self.index_written;
        if computed {
            self.needs_full_translate = true;
            return Ok(());
        }
        let used = stride.max(fetch.vertex_offset() + format_words);
        if self.position_fetch.is_none() && fetch.vertex_format() != format::K_8_8_8_8 {
            self.position_fetch = Some((slot, fetch.vertex_offset()));
            self.position_format = fetch.vertex_format();
            self.position_signed = fetch.vertex_signed();
            self.position_index_computed = false;
        }
        if self.vertex_range_strides[slot] != stride {
            self.vertex_range_strides[slot] = 0;
        }
        self.vertex_words[slot] = self.vertex_words[slot].max(used);
        self.validate_fetch_dest(fetch)
    }

    fn inspect_texture_fetch(&mut self, fetch: Fetch, weights: bool) -> Result<(), String> {
        let notes = &mut self.notes;
        questions::texture_fetch(fetch, |question| note_once(notes, question));
        let vertex = self.stage == Stage::Vertex;
        let constant = fetch.texture_constant();
        if fetch.texture_register_gradients() {
            self.note("texture fetch with USE_REG_GRADIENTS: the set gradients ignored");
        }
        let [mag, min, mip] = fetch.texture_filters();
        let exact_sampler = self.sampler_overrides && self.volumes & (1 << constant) == 0;
        let sampler = if exact_sampler && !weights {
            SamplerOverride::from_fetch(fetch)
        } else {
            SamplerOverride::default()
        };
        if !weights {
            if mag == 2 || min == 2 {
                self.note("texture fetch with reserved magnification or minification filter");
            }
            if !exact_sampler && mip != FILTER_FROM_CONSTANT {
                self.note("texture fetch MIP filter override ignored (the fetch constant's used)");
            }
            let anisotropy = fetch.texture_anisotropy();
            if anisotropy == 6 || !exact_sampler && anisotropy != ANISOTROPY_FROM_CONSTANT {
                self.note("texture fetch anisotropy override ignored (the fetch constant's used)");
            }
            if fetch.texture_volume_filters() != [FILTER_FROM_CONSTANT; 2] {
                self.note(
                    "texture fetch volume filter override ignored (the fetch constant's used)",
                );
            }
        }
        let texture = TextureBinding { constant, sampler };
        if vertex && (self.cubes | self.volumes) & (1 << constant) != 0 {
            return Err("cube or 3D texture fetch in a vertex shader".into());
        }
        let unnormalized = fetch.texture_unnormalized();
        if unnormalized && self.cubes & (1 << constant) != 0 {
            return Err("unnormalized cube texture coordinates".into());
        }
        if !self.samplers.contains(&texture) {
            let limit = if vertex {
                VERTEX_TEXTURES
            } else if self.sampler_overrides {
                VERTEX_TEXTURE_FIRST
            } else {
                TEXTURE_BINDINGS
            };
            if self.samplers.len() as u32 >= limit {
                self.sampler_bindings_full = true;
                return Err("too many shader texture bindings".into());
            }
            self.samplers.push(texture);
        }
        if weights {
            if self.cubes & (1 << constant) != 0 {
                return Err("bilinear weights of a cube texture".into());
            }
            return self.validate_fetch_dest(fetch);
        }
        if fetch.texture_lod_bias() != 0 {
            self.note("texture fetch LOD_BIAS: 1/16 level units assumed");
        }
        let computed = fetch.texture_computed_lod() && !vertex;
        if computed && self.masked_depth > 0 {
            self.note("implicit-LOD sample under a predicate: taken by every lane (lane mask)");
        }
        if fetch.dest_swizzle() == 0o3210 {
            if fetch.dest_register() == 0 {
                self.index_written = true;
            }
            return Ok(());
        }
        self.validate_fetch_dest(fetch)
    }

    fn finish(self) -> Option<Translated> {
        if self.needs_full_translate {
            return None;
        }
        let tessellated = self.tessellated();
        let vertex_computed = vec![None; self.vertex_slots.len()];
        let mut texture_mask = 0;
        let texture_bindings = self.samplers;
        let textures = texture_bindings
            .iter()
            .map(|texture| texture.constant)
            .filter(|&constant| {
                let bit = 1 << constant;
                let first = texture_mask & bit == 0;
                texture_mask |= bit;
                first
            })
            .collect();
        Some(Translated {
            spirv: Vec::new(),
            vertex_slots: self.vertex_slots,
            vertex_words: self.vertex_words,
            vertex_strides: self.vertex_strides,
            vertex_range_strides: self.vertex_range_strides,
            vertex_computed,
            position_fetch: self.position_fetch,
            position_format: self.position_format,
            position_signed: self.position_signed,
            position_index_computed: self.position_index_computed,
            textures,
            texture_bindings,
            texture_mask,
            memexport: false,
            memexport_records: 0,
            tessellated,
            interpolants: self.interpolants_written,
            colors: self.colors_written,
            constants: self.constants_read,
            constants_used: self.constants_used,
            constant_runs: constant_runs(&self.constants_used),
            notes: self.notes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::tests::{sample_program, FABLE_DOWNSAMPLE, VERTEX};
    use crate::shader::translate_with_sampler_lod_bias;

    fn assert_interface_matches(
        words: &[u32],
        stage: Stage,
        interpolants: u32,
        volumes: u32,
        cubes: u32,
        control: &ControlConstants,
    ) {
        let full = translate_with_sampler_lod_bias(
            words,
            stage,
            interpolants,
            volumes,
            cubes,
            control,
            None,
        );
        let inspected = inspect_interface(words, stage, control, volumes, cubes);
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

        let overflow_samples: Vec<_> = (0..TEXTURE_BINDINGS)
            .map(|slot| (slot, [0, 0, 0]))
            .collect();
        let overflow_words = sample_program(&overflow_samples);
        assert_interface_matches(&overflow_words, Stage::Pixel, 0, 0, 0, &control);
    }

    #[test]
    fn an_interface_differing_from_the_translation_names_the_field() {
        // The pipeline thread refuses such a module: its draws were bound by the inspection
        let control = ControlConstants::default();
        let full = translate_with_sampler_lod_bias(
            &FABLE_DOWNSAMPLE,
            Stage::Pixel,
            0,
            0,
            0,
            &control,
            None,
        )
        .unwrap();
        let fast = inspect_interface(&FABLE_DOWNSAMPLE, Stage::Pixel, &control, 0, 0)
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
