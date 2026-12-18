// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Shared analysis of Xenos shader microcode before translation. Sources and encodings live
//! in `frey_gpu::shader::ucode`. Both shader execution paths consume the same clause prefix,
//! and cache specialization hashes only the boolean and loop constants the shader reads.

use frey_gpu::shader::disasm::slots;
pub(crate) use frey_gpu::shader::ucode::control_flow;
use frey_gpu::shader::ucode::{CfOpcode, Fetch, FETCH_GET_COMPUTED_LOD, FETCH_TEXTURE};

/// Texture fetch constants in a stage.
pub const TEXTURE_CONSTANTS: u32 = 32;

/// TEX_GET_WEIGHTS (instr_fetch_opc_t)
pub(crate) const FETCH_GET_WEIGHTS: u32 = 19;

/// The boolean and loop constants a shader's control flow reads (SQ bool constants 0x4900..,
/// loop constants 0x4908..), baked into its translation: bit n of `bools[n / 32]` is bool
/// constant n; a loop constant holds the count in bits 0-7 (start and step above, unused).
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Debug)]
pub struct ControlConstants {
    /// Vertex shaders: the position output is declared for transform feedback (buffer
    /// `POSITION_CAPTURE_BUFFER`, one vec4 a vertex), so the draws before an `EVENT_WRITE_EXT`
    /// can hand their positions to the screen extents (`extents`). Only those draws' variant
    /// has it: on Turnip a shader with transform feedback outputs loses its position-only
    /// binning variant, every draw of it runs the whole shader twice
    pub capture_position: bool,
    /// Emit near and far clip distances from the position before polygon offset: Xenos clips
    /// first and offsets the depth of what is left (PA_SU_POLY_OFFSET_*, after the clipper),
    /// clamping the result. Gears of War 3's depth downsampling rectangle lies on the far plane
    /// with an offset of 6e-5: offset before clipping it vanished and occlusion queries hid rooms
    pub clip_unbiased_depth: bool,
    pub bools: [u32; 8],
    pub loops: [u32; 32],
    /// Pixel shaders: colour outputs (bit per target) drawn into 2:10:10:10 float targets,
    /// whose stored range the output is clamped to (RGB 0..31.875 as 7e3 floats, alpha 0..1
    /// as its two bits)
    pub float10_targets: u32,
    /// Pixel shaders: colour outputs drawn into 2:10:10:10 integer targets (stored as floats
    /// with their float views), clamped to 0..1 as the integer format holds them
    pub unorm_targets: u32,
    /// Vertex shaders of patches (`PATCH_*`; 0: not a patch draw): quad patches as grids
    /// (`quad_patch_vertex`), triangle patches as their triangle, vertex 3p + k corner k of p
    pub patch: u32,
    /// Pixel shaders: the register the hardware loads the pixel's position into
    /// (SQ_PROGRAM_CNTL PARAM_GEN, register SQ_CONTEXT_MISC PARAM_GEN_POS) plus 1, 0 for none;
    /// `PARAM_GEN_OPENGL_CENTER` for OpenGL pixel centres and `PARAM_GEN_POINT_COORD`
    /// when the draw rasterizes points.
    pub param_gen: u32,
    /// Pixel shaders: the depth they export (export 61) is the pixel's depth, as SQ_PROGRAM_CNTL
    /// PS_EXPORT_MODE bit 0 says; without it the rasterized depth stays and the export goes
    /// nowhere. Gears of War 3 draws its occlusion query boxes with its depth downsampling
    /// pixel shader and mode 0: given the shader's depth (the scene's own) instead of the
    /// boxes', visible objects counted no samples and were not drawn
    pub depth_export: bool,
    /// The fixed-function alpha test is disabled or passes unconditionally for this draw.
    /// Instructions that discard fragments in the guest shader still apply.
    pub skip_fixed_alpha_test: bool,
}

impl ControlConstants {
    pub(crate) fn bool(&self, index: u32) -> bool {
        self.bools[(index / 32) as usize % 8] & (1 << (index % 32)) != 0
    }
    pub(crate) fn loop_count(&self, id: u32) -> u32 {
        self.loops[id as usize % 32] & 0xFF
    }

    /// The loop index aL's first value and step: bits 8-15 and 16-23, signed (as Direct3D's
    /// integer constants (count, start, step); assumed)
    pub(crate) fn loop_start_step(&self, id: u32) -> (i32, i32) {
        let word = self.loops[id as usize % 32];
        (
            ((word >> 8) & 0xFF) as u8 as i8 as i32,
            ((word >> 16) & 0xFF) as u8 as i8 as i32,
        )
    }
}

/// The bool constants and loop ids a shader's control flow reads: only those enter the key of
/// its translation
pub fn control_constants_used(words: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let inputs = program_inputs(words);
    (inputs.bools, inputs.loops)
}

pub(crate) struct ProgramInputs {
    pub bools: Vec<u32>,
    pub loops: Vec<u32>,
    pub used_slots: usize,
}

/// Include the complete control region and every EXEC range, even conditional
/// clauses and jump targets after the first EXEC_END.
pub(crate) fn program_inputs(words: &[u32]) -> ProgramInputs {
    let clauses = control_flow(&slots(words));
    let mut used_slots = clauses.len().div_ceil(2);
    let (mut bools, mut loops) = (Vec::new(), Vec::new());
    for clause in clauses {
        if clause.opcode().is_exec() && clause.exec_count() != 0 {
            used_slots = used_slots.max((clause.exec_address() + clause.exec_count()) as usize);
        }
        match clause.opcode() {
            CfOpcode::CondExec
            | CfOpcode::CondExecEnd
            | CfOpcode::CondExecPredClean
            | CfOpcode::CondExecPredCleanEnd => bools.push(clause.bool_address()),
            CfOpcode::CondJmp if !clause.force_call() && !clause.predicated_jump() => {
                bools.push(clause.bool_address())
            }
            CfOpcode::LoopStart => loops.push(clause.loop_id()),
            _ => {}
        }
    }
    ProgramInputs {
        bools,
        loops,
        used_slots,
    }
}

/// Texture fetch constants (`0..32`) referenced by `FETCH_TEXTURE`, `FETCH_GET_WEIGHTS` or
/// `FETCH_GET_COMPUTED_LOD`
/// instructions in `words`, paired with `Some((bool_address, expected))` when the enclosing
/// clause is bool-conditioned (`CondExec`/`CondExecEnd`) or `None` when unconditional/predicated.
/// Used by the renderer to compute 3D/cube texture dimension masks before translating and
/// pre-compiling a pixel shader, avoiding a throwaway `(0, 0)` translation and pipeline part.
pub fn texture_constants_used(words: &[u32]) -> Vec<(u32, Option<(u32, bool)>)> {
    let slots = slots(words);
    let mut textures: Vec<(u32, Option<(u32, bool)>)> = Vec::new();
    for clause in control_flow(&slots) {
        let cond = match clause.opcode() {
            CfOpcode::Exec
            | CfOpcode::ExecEnd
            | CfOpcode::CondPredExec
            | CfOpcode::CondPredExecEnd => None,
            CfOpcode::CondExec
            | CfOpcode::CondExecEnd
            | CfOpcode::CondExecPredClean
            | CfOpcode::CondExecPredCleanEnd => Some((clause.bool_address(), clause.condition())),
            _ => continue,
        };
        let mut sequence = clause.exec_sequence();
        for i in 0..clause.exec_count() {
            if sequence & 1 != 0 {
                let address = (clause.exec_address() + i) as usize;
                if let Some(&slot) = slots.get(address) {
                    let fetch = Fetch(slot);
                    if matches!(
                        fetch.opcode(),
                        FETCH_TEXTURE | FETCH_GET_WEIGHTS | FETCH_GET_COMPUTED_LOD
                    ) {
                        let constant = fetch.texture_constant();
                        if constant < TEXTURE_CONSTANTS {
                            if cond.is_none() {
                                if !textures.contains(&(constant, None)) {
                                    textures.retain(|&(c, _)| c != constant);
                                    textures.push((constant, None));
                                }
                            } else if !textures.contains(&(constant, None))
                                && !textures.contains(&(constant, cond))
                            {
                                textures.push((constant, cond));
                            }
                        }
                    }
                }
            }
            sequence >>= 2;
        }
    }
    textures
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_gpu::shader::ucode::{cf_pair, Cf, Slot};

    // Previous eager scan retained as a compatibility oracle for the bounded pass above.
    fn reference(slots: &[Slot]) -> Vec<Cf> {
        let all: Vec<Cf> = slots.iter().flat_map(|slot| cf_pair(*slot)).collect();
        // An empty shader (none loaded) has no clauses: the translation reports it, no panic
        if all.is_empty() {
            return all;
        }
        let is_exec = |clause: &Cf| {
            matches!(
                clause.opcode(),
                CfOpcode::Exec
                    | CfOpcode::ExecEnd
                    | CfOpcode::CondExec
                    | CfOpcode::CondExecEnd
                    | CfOpcode::CondPredExec
                    | CfOpcode::CondPredExecEnd
                    | CfOpcode::CondExecPredClean
                    | CfOpcode::CondExecPredCleanEnd
            )
        };
        // Up to the first EXEC_END the code is surely control flow: its EXECs bound the rest
        let first_end = all
            .iter()
            .position(|c| c.opcode().is_end())
            .unwrap_or(all.len());
        let first_instruction = all[..=first_end.min(all.len().saturating_sub(1))]
            .iter()
            .filter(|c| is_exec(c) && c.exec_count() > 0)
            .map(|c| c.exec_address() as usize)
            .min()
            .unwrap_or(slots.len());
        all.into_iter()
            .take((2 * first_instruction).max(first_end + 1))
            .collect()
    }

    #[test]
    fn lazy_clause_scan_matches_the_eager_prefix() {
        let mut state = 0x6d2b_79f5u32;
        assert_eq!(control_flow(&[]), reference(&[]));
        for size in 1..=128 {
            for _ in 0..24 {
                let mut random_word = || {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    state
                };
                let slots: Vec<_> = (0..size)
                    .map(|_| Slot::from_words(std::array::from_fn(|_| random_word())))
                    .collect();
                assert_eq!(control_flow(&slots), reference(&slots));
            }
        }
        // Without an end marker the existing parser keeps every clause.
        let no_end = vec![Slot(0); 128];
        assert_eq!(control_flow(&no_end).len(), 256);
    }
}
