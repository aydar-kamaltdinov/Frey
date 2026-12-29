// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Shared analysis of Xenos shader microcode before translation. Sources and encodings live
//! in `frey_gpu::shader::ucode`. Both shader execution paths consume the same clause prefix,
//! and cache specialization hashes only the boolean and loop constants the shader reads.

use crate::constant_blocks::{ControlWords, VECTOR_WORDS};
use frey_gpu::shader::disasm::{slots, Stage};
pub(crate) use frey_gpu::shader::ucode::control_flow;
use frey_gpu::shader::ucode::{
    Alu, Cf, CfOpcode, Fetch, Slot, FETCH_GET_COMPUTED_LOD, FETCH_TEXTURE, FETCH_VERTEX,
};

/// Texture fetch constants in a stage.
pub const TEXTURE_CONSTANTS: u32 = 32;

/// TEX_GET_WEIGHTS (instr_fetch_opc_t)
pub(crate) const FETCH_GET_WEIGHTS: u32 = 19;

/// Single-sample E4M20 stores a D32 representative of the rounded value.
/// Only unmodified raster depth can promise a conservative depth output.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum DepthOutput {
    #[default]
    Native,
    Float24,
    Float24Less,
}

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
    pub bools: [u32; BOOL_WORDS],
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
    pub depth_output: DepthOutput,
    /// The fixed-function alpha test is disabled or passes unconditionally for this draw.
    /// Instructions that discard fragments in the guest shader still apply.
    pub skip_fixed_alpha_test: bool,
}

impl ControlConstants {
    pub(crate) fn bool(&self, index: u32) -> bool {
        self.bools[(index / 32) as usize % 8] & (1 << (index % 32)) != 0
    }
    /// The stage's own 128 bool constants, a bit each
    pub(crate) fn stage_flags(&self, stage: Stage) -> [u32; VECTOR_WORDS] {
        let first = stage_flag_word(stage);
        std::array::from_fn(|word| self.bools[first + word])
    }
    /// Both as a constant block holds them
    pub(crate) fn stage_words(&self, stage: Stage) -> ControlWords {
        [self.stage_flags(stage), self.stage_loop_counts(stage)]
    }
    /// The counts of the stage's own loop constants, a byte each
    pub(crate) fn stage_loop_counts(&self, stage: Stage) -> [u32; VECTOR_WORDS] {
        let first = stage_loop_first(stage);
        pack_loop_bytes(|own| self.loop_count(first + own) as u8)
    }
    pub(crate) fn loop_constant(&self, id: u32) -> u32 {
        self.loops[id as usize % self.loops.len()]
    }
    pub(crate) fn loop_count(&self, id: u32) -> u32 {
        self.loop_constant(id) & LOOP_COUNT_MASK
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
    let slots = slots(words);
    let inputs = ProgramInputs::references(&slots, &control_flow(&slots));
    (inputs.bools, inputs.loops)
}

/// A texture constant and the optional boolean test on its EXEC clause.
pub(crate) type TextureUse = (u32, Option<(u32, bool)>);

/// Constants referenced by texture fetches, in use order. A use outside
/// a boolean guard supersedes any earlier guarded uses of the same constant.
pub fn texture_constants_used(words: &[u32]) -> Vec<TextureUse> {
    let slots = slots(words);
    ProgramInputs::references(&slots, &control_flow(&slots)).textures
}

/// Whether every bool and loop constant is baked: to compare against, and for the
/// interpreter, which resolves control flow on the CPU
fn control_constants_baked() -> bool {
    static BAKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BAKED.get_or_init(|| {
        ["FREY_BAKED_FLAGS", "FREY_INTERPRETER"]
            .iter()
            .any(|name| std::env::var_os(name).is_some())
    })
}

/// Loops whose iteration count is read while the shader runs, a bit per loop constant.
/// A draw with a count of 0 keeps a translation of its own, without the loop: the body may
/// fetch from textures and buffers such a draw never set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RuntimeLoops(u32);

impl RuntimeLoops {
    pub(crate) fn of(slots: &[Slot], clauses: &[Cf]) -> Self {
        if control_constants_baked() {
            return Self::default();
        }
        let (mut read, mut baked) = (0u32, 0u32);
        for (index, clause) in clauses.iter().enumerate() {
            if clause.opcode() == CfOpcode::LoopStart {
                let id = 1 << clause.loop_id();
                if crate::shader::loop_count_can_vary(clauses, slots, index) {
                    read |= id;
                } else {
                    baked |= id;
                }
            }
        }
        Self(read & !baked)
    }

    /// Only the loops `stage` finds in its constant block, which holds the stage's own half
    pub(crate) fn of_stage(self, stage: Stage) -> Self {
        Self(self.0 & STAGE_LOOPS_MASK << stage_loop_first(stage))
    }

    pub(crate) fn has(self, id: u32) -> bool {
        self.0 & 1 << (id % u32::BITS) != 0
    }

    /// The bytes of `ControlConstants::stage_loop_counts` that are read (after `of_stage`)
    pub(crate) fn count_masks(self) -> [u32; VECTOR_WORDS] {
        pack_loop_bytes(|own| {
            if self.has(own) || self.has(own + STAGE_LOOPS) {
                u8::MAX
            } else {
                0
            }
        })
    }

    /// What of loop constant `id` a translation depends on
    pub(crate) fn baked_part(self, id: u32, constant: u32) -> u32 {
        const ANY_COUNT: u32 = 1;
        if self.has(id) && constant & LOOP_COUNT_MASK != 0 {
            constant & !LOOP_COUNT_MASK | ANY_COUNT
        } else {
            constant
        }
    }
}

/// Loop constants of one stage: vertex shaders have 0-15, pixel shaders 16-31
pub(crate) const STAGE_LOOPS: u32 = 16;
/// A stage's loop constants, a bit each
const STAGE_LOOPS_MASK: u32 = (1 << STAGE_LOOPS) - 1;
/// The iterations are the low byte of a loop constant
const LOOP_COUNT_MASK: u32 = u8::MAX as u32;
/// Loop counts in a word of the constant block
pub(crate) const LOOP_COUNTS_PER_WORD: u32 = u32::BITS / u8::BITS;

/// A byte for each of a stage's loop constants, the first in the lowest bits
fn pack_loop_bytes(byte: impl Fn(u32) -> u8) -> [u32; VECTOR_WORDS] {
    std::array::from_fn(|word| {
        let first = word as u32 * LOOP_COUNTS_PER_WORD;
        u32::from_le_bytes(std::array::from_fn(|at| byte(first + at as u32)))
    })
}

fn stage_loop_first(stage: Stage) -> u32 {
    if stage == Stage::Pixel {
        STAGE_LOOPS
    } else {
        0
    }
}

/// Bool constants read while the shader runs instead of being baked into its translation.
/// Halo: Reach flips one that guards 5 of 150 instructions: baked, each value was a shader
/// of its own for the driver to build.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RuntimeFlags([u32; BOOL_WORDS]);

/// A flag may guard at most one instruction in this many. Without the limit recordings of
/// four titles made no fewer shaders, and Fable II's grew 5 %.
const RUNTIME_FLAG_SHARE: u32 = 8;

impl RuntimeFlags {
    /// Baked too: flags that steer jumps (they decide which clauses exist), and flags
    /// guarding what the draw is set up from (exports, vertex fetches, discards).
    pub(crate) fn of(slots: &[Slot], clauses: &[Cf]) -> Self {
        if control_constants_baked() {
            return Self::default();
        }
        let (mut seen, mut baked) = ([0u32; BOOL_WORDS], [0u32; BOOL_WORDS]);
        let mut guarded = [0u32; BOOL_CONSTANTS];
        let mut total = 0;
        for &clause in clauses {
            let opcode = clause.opcode();
            let conditional = match opcode {
                CfOpcode::CondJmp => !clause.force_call() && !clause.predicated_jump(),
                _ => clause.tests_bool(),
            };
            if opcode.is_exec() {
                total += clause.exec_count();
            }
            if !conditional {
                continue;
            }
            let index = clause.bool_address() as usize % BOOL_CONSTANTS;
            let (word, bit) = (index / WORD_BOOLS, 1 << (index % WORD_BOOLS));
            seen[word] |= bit;
            guarded[index] += if opcode.is_exec() {
                clause.exec_count()
            } else {
                0
            };
            if opcode == CfOpcode::CondJmp || !clause_can_branch(slots, clause) {
                baked[word] |= bit;
            }
        }
        Self(std::array::from_fn(|word| {
            (0..WORD_BOOLS)
                .filter(|bit| guarded[word * WORD_BOOLS + bit] * RUNTIME_FLAG_SHARE <= total)
                .fold(0, |mask, bit| mask | 1 << bit)
                & seen[word]
                & !baked[word]
        }))
    }

    /// Only the flags `stage` finds in its constant block, which holds the stage's own half
    pub(crate) fn of_stage(mut self, stage: Stage) -> Self {
        let own = stage_flag_word(stage);
        for (word, mask) in self.0.iter_mut().enumerate() {
            if word / VECTOR_WORDS != own / VECTOR_WORDS {
                *mask = 0;
            }
        }
        self
    }

    /// The stage's four words, bit per flag (after `of_stage`)
    pub(crate) fn words(self) -> [u32; VECTOR_WORDS] {
        std::array::from_fn(|word| self.0[word] | self.0[word + VECTOR_WORDS])
    }

    pub(crate) fn has(self, index: u32) -> bool {
        self.0[index as usize % BOOL_CONSTANTS / WORD_BOOLS] & 1 << (index % u32::BITS) != 0
    }
}

/// Bool constants of both stages, packed a bit each: a vector of words for each stage
const WORD_BOOLS: usize = u32::BITS as usize;
const BOOL_WORDS: usize = 2 * VECTOR_WORDS;
const BOOL_CONSTANTS: usize = BOOL_WORDS * WORD_BOOLS;
/// Bool constants of one stage
pub(crate) const STAGE_BOOLS: u32 = VECTOR_WORDS as u32 * u32::BITS;

/// First bool constant word of a stage: vertex shaders have 0-127, pixel shaders 128-255
pub(crate) fn stage_flag_word(stage: Stage) -> usize {
    if stage == Stage::Pixel {
        VECTOR_WORDS
    } else {
        0
    }
}

fn clause_can_branch(slots: &[Slot], clause: Cf) -> bool {
    clause.exec_instructions().all(|(address, is_fetch)| {
        let Some(&slot) = slots.get(address) else {
            return false;
        };
        if is_fetch {
            return Fetch(slot).opcode() != FETCH_VERTEX;
        }
        let alu = Alu(slot);
        !alu.export() && !crate::shader::discards(alu)
    })
}

/// Whether any instruction of pixel shader `words` can discard its pixel, run or not
pub(crate) fn may_discard(words: &[u32]) -> bool {
    let slots = frey_gpu::shader::disasm::slots(words);
    control_flow(&slots)
        .iter()
        .filter(|clause| clause.opcode().is_exec())
        .flat_map(|clause| clause.exec_instructions())
        .any(|(address, is_fetch)| {
            !is_fetch
                && slots
                    .get(address)
                    .is_none_or(|&slot| crate::shader::discards(Alu(slot)))
        })
}

/// Texture constants no enabled flag leads to: the shader names them but does not sample
/// them in this draw. Their fetch constants can hold anything.
pub(crate) fn idle_textures(
    textures: &[TextureUse],
    flags: RuntimeFlags,
    control: &ControlConstants,
) -> u32 {
    let (mut idle, mut used) = (0u32, 0u32);
    for &(constant, guard) in textures {
        match guard {
            Some((flag, wanted)) if flags.has(flag) && control.bool(flag) != wanted => {
                idle |= 1 << constant
            }
            _ => used |= 1 << constant,
        }
    }
    idle & !used
}

#[derive(Default)]
pub(crate) struct ProgramInputs {
    pub bools: Vec<u32>,
    pub flags: RuntimeFlags,
    pub loops: Vec<u32>,
    pub runtime_loops: RuntimeLoops,
    pub textures: Vec<TextureUse>,
    pub used_slots: usize,
}

impl ProgramInputs {
    /// Include the complete control region and every EXEC range, even conditional
    /// clauses and jump targets after the first EXEC_END.
    pub(crate) fn references(slots: &[Slot], clauses: &[Cf]) -> Self {
        let mut inputs = Self {
            used_slots: clauses.len().div_ceil(2),
            ..Self::default()
        };
        for &clause in clauses {
            match clause.opcode() {
                CfOpcode::CondJmp if !clause.force_call() && !clause.predicated_jump() => {
                    inputs.bools.push(clause.bool_address())
                }
                CfOpcode::LoopStart => inputs.loops.push(clause.loop_id()),
                op if op.is_exec() => inputs.record_exec(slots, clause),
                _ => {}
            }
        }
        inputs
    }

    fn record_exec(&mut self, slots: &[Slot], clause: Cf) {
        let guard = clause.tests_bool().then(|| {
            self.bools.push(clause.bool_address());
            (clause.bool_address(), clause.condition())
        });
        if clause.exec_count() == 0 {
            return;
        }
        self.used_slots = self
            .used_slots
            .max((clause.exec_address() + clause.exec_count()) as usize);
        for (address, is_fetch) in clause.exec_instructions() {
            if !is_fetch {
                continue;
            }
            let Some(&slot) = slots.get(address) else {
                continue;
            };
            let fetch = Fetch(slot);
            if matches!(
                fetch.opcode(),
                FETCH_TEXTURE | FETCH_GET_WEIGHTS | FETCH_GET_COMPUTED_LOD
            ) {
                self.record_texture(fetch.texture_constant(), guard);
            }
        }
    }

    fn record_texture(&mut self, constant: u32, guard: Option<(u32, bool)>) {
        if constant >= TEXTURE_CONSTANTS || self.textures.contains(&(constant, None)) {
            return;
        }
        if guard.is_none() {
            self.textures.retain(|&(c, _)| c != constant);
        } else if self.textures.contains(&(constant, guard)) {
            return;
        }
        self.textures.push((constant, guard));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_gpu::shader::ucode::cf_pair;

    #[test]
    fn unconditional_texture_use_replaces_only_its_own_guards() {
        let mut inputs = ProgramInputs::default();
        inputs.record_texture(3, Some((2, true)));
        inputs.record_texture(4, Some((1, false)));
        inputs.record_texture(3, Some((2, false)));
        inputs.record_texture(3, Some((2, true)));
        assert_eq!(inputs.textures.len(), 3);
        inputs.record_texture(3, None);
        inputs.record_texture(3, Some((4, true)));
        assert_eq!(inputs.textures, [(4, Some((1, false))), (3, None)]);
    }

    #[test]
    fn a_translation_depends_on_a_runtime_count_only_by_its_being_zero() {
        let loops = RuntimeLoops(1 << 15);
        assert_eq!(
            loops.baked_part(15, 0x0001_000E),
            loops.baked_part(15, 0x0001_0004)
        );
        assert_ne!(
            loops.baked_part(15, 0x0001_000E),
            loops.baked_part(15, 0x0001_0000)
        );
        assert_ne!(
            loops.baked_part(15, 0x0001_000E),
            loops.baked_part(15, 0x0002_000E)
        );
        assert_eq!(loops.baked_part(14, 0x0001_000E), 0x0001_000E);
    }

    #[test]
    fn a_texture_is_idle_only_when_no_enabled_flag_or_plain_fetch_uses_it() {
        let mut flags = RuntimeFlags::default();
        flags.0[0] = 1 << 7;
        let mut control = ControlConstants::default();
        let uses = [
            (3, Some((7, true))),
            (4, Some((7, false))),
            (5, Some((9, true))),
            (6, None),
        ];
        assert_eq!(idle_textures(&uses, flags, &control), 1 << 3);
        control.bools[0] = 1 << 7;
        assert_eq!(idle_textures(&uses, flags, &control), 1 << 4);
        let both = [(3, Some((7, true))), (3, Some((7, false)))];
        assert_eq!(idle_textures(&both, flags, &control), 0);
    }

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
