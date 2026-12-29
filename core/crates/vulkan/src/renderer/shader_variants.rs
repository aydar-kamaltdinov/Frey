// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Shader specialization keys. The folded hash is stable for dumps and traces.
//! Two variants may share a hash, so always compare their full specialization state.

use super::{debug, interpreter_mode, shader, HashMap, InterpreterMode, Stage};
use crate::shader_analysis::{idle_textures, ProgramInputs, RuntimeLoops, TextureUse};

const PROBE_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

// Folding the control key multiplies by an odd number, preserving this top bit.
const SKIP_ALPHA: u64 = 1 << 63;

pub(super) struct Variant {
    flags: StageFlags,
    skip_alpha: bool,
    pub key: u64,
    pub collisions: usize,
    pub kinds: (u32, u32),
    /// Texture constants this draw's flags lead no sample to
    pub idle_textures: u32,
    /// On first use the module can take the same decode used to find the program inputs.
    pub decoded: Option<shader::DecodedShader>,
}

#[derive(Default)]
pub(super) struct ShaderVariants {
    preserve_raw: bool,
    programs: HashMap<u64, (u64, ProgramInputs)>,
    // Only programs with an unused trailing slot need a copy for exact comparison.
    padded: HashMap<Box<[u32]>, u64>,
    identities: HashMap<u64, VariantSlot>,
    scratch: ShaderIdentity,
}

struct VariantSlot {
    identity: ShaderIdentity,
    skip_alpha: bool,
    module_key: u64,
}

/// What a translated shader was made for (`VulkanRenderer::shader`)
#[derive(Clone, Default, PartialEq, Eq)]
struct ShaderIdentity {
    words_hash: u64,
    /// Stage and interpolants
    variant: u64,
    /// Volume and cube texture masks
    kinds: (u32, u32),
    flags: StageFlags,
    /// The values of the bool and loop constants the control flow reads, in their order
    control: Vec<u32>,
}

impl ShaderIdentity {
    /// Reserve each specialization once. If a shader with a dynamic alpha
    /// test already exists, ALWAYS can use it. Keep a discard-free module
    /// when requested first, so those draws retain early depth testing.
    fn intern(
        &self,
        slots: &mut HashMap<u64, VariantSlot>,
        hash: u64,
        skip: bool,
        preserve_raw: bool,
        on_new: impl FnOnce(u64),
    ) -> (u64, usize) {
        let mut key = hash;
        let mut collisions = 0;
        while let Some(slot) = slots.get(&key) {
            if slot.skip_alpha == skip && slot.identity == *self {
                return (slot.module_key, collisions);
            }
            key = key.wrapping_add(PROBE_STEP);
            collisions += 1;
        }
        // A collision at the expected hash can only cost a reuse opportunity.
        let module_key = if skip && !preserve_raw {
            slots
                .get(&(hash ^ SKIP_ALPHA))
                .filter(|slot| !slot.skip_alpha && slot.identity == *self)
                .map_or(key, |slot| slot.module_key)
        } else {
            key
        };
        if module_key == key {
            on_new(key);
        }
        slots.insert(
            key,
            VariantSlot {
                identity: self.clone(),
                skip_alpha: skip,
                module_key,
            },
        );
        (module_key, collisions)
    }

    /// Record the values in the same pass that folds them into the key.
    fn control_key(
        &mut self,
        control: &shader::ControlConstants,
        bools: impl Iterator<Item = u32>,
        loops: &[u32],
        runtime_loops: RuntimeLoops,
    ) -> u64 {
        self.control.clear();
        let mut key = 0u64;
        for index in bools {
            let value = control.bool(index) as u32;
            self.control.push(value);
            key = key.rotate_left(5) ^ (index as u64) << 1 ^ value as u64;
        }
        for &id in loops {
            let value = runtime_loops.baked_part(id, control.loop_constant(id));
            self.control.push(value);
            key = key.rotate_left(7) ^ (id as u64) << 32 ^ value as u64;
        }
        key
    }
}

/// Only these settings affect the selected stage. Target formats are
/// passed dynamically, so changing them never creates a shader variant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StageFlags {
    patch: u32,
    param_gen: u32,
    capture_position: bool,
    clip_unbiased_depth: bool,
    depth_export: bool,
    depth_output: shader::DepthOutput,
}

impl StageFlags {
    fn new(stage: Stage, draw: &shader::ControlConstants) -> Self {
        match stage {
            Stage::Vertex => Self {
                patch: draw.patch,
                capture_position: draw.capture_position,
                clip_unbiased_depth: draw.clip_unbiased_depth,
                ..Self::default()
            },
            Stage::Pixel => Self {
                param_gen: draw.param_gen,
                depth_export: draw.depth_export,
                depth_output: draw.depth_output,
                ..Self::default()
            },
        }
    }

    fn key(self) -> u64 {
        (self.param_gen as u64) << 20
            ^ (self.patch as u64) << 40
            ^ (self.depth_output as u64) << 58
            ^ (self.clip_unbiased_depth as u64) << 60
            ^ (self.depth_export as u64) << 61
            ^ (self.capture_position as u64) << 62
    }
}

impl Variant {
    /// Only a new module needs its own snapshot of all 40 control words.
    pub(super) fn constants(&self, draw: &shader::ControlConstants) -> shader::ControlConstants {
        shader::ControlConstants {
            bools: draw.bools,
            loops: draw.loops,
            patch: self.flags.patch,
            param_gen: self.flags.param_gen,
            capture_position: self.flags.capture_position,
            clip_unbiased_depth: self.flags.clip_unbiased_depth,
            depth_export: self.flags.depth_export,
            depth_output: self.flags.depth_output,
            skip_fixed_alpha_test: self.skip_alpha,
            float10_targets: 0,
            unorm_targets: 0,
        }
    }
}

impl ShaderVariants {
    pub(super) fn new() -> Self {
        // Captures, replacements and interpreter programs use raw shader identities.
        let preserve_raw = interpreter_mode() != InterpreterMode::Off
            || debug().dump_spirv.is_some()
            || env_once!("FREY_SPIRV_REPLACE").is_some()
            || env_once!("FREY_PS_SHOW_HASH").is_some()
            || env_once!("FREY_VS_CAPTURE").is_some()
            || env_once!("FREY_LOG_SHADER_KEYS").is_some()
            || env_once!("FREY_LOG_PIXEL_KEY").is_some()
            || frey_gpu::renderer::pipeline_trace_enabled();
        Self {
            preserve_raw,
            ..Self::default()
        }
    }

    /// Return the resolved key and number of probes for renderer diagnostics.
    pub(super) fn resolve(
        &mut self,
        (words, words_hash): (&[u32], u64),
        stage: Stage,
        interpolants: u32,
        texture_kinds: impl FnOnce(&[TextureUse]) -> (u32, u32),
        control: &shader::ControlConstants,
        frames: u64,
    ) -> Variant {
        let mut decoded = None;
        let (program, inputs) = self.programs.entry(words_hash).or_insert_with(|| {
            let program = shader::DecodedShader::new(words);
            let inputs = program.program_inputs();
            decoded = Some(program);
            let used = inputs.used_slots * 3;
            // Only ignore a single complete slot beyond all referenced instructions.
            // Keep the original program for translation and compare the entire prefix.
            if self.preserve_raw || words.len() != used + 3 {
                return (words_hash, inputs);
            }
            let code = &words[..used];
            let program = *self.padded.entry(code.into()).or_insert(words_hash);
            (program, inputs)
        });
        // Only the references are static. The bound dimensions may change on every draw.
        let (volumes, cubes) = texture_kinds(&inputs.textures);
        let state = &mut self.scratch;
        let skip = stage == Stage::Pixel && control.skip_fixed_alpha_test;
        state.flags = StageFlags::new(stage, control);
        state.words_hash = *program;
        state.variant = (stage == Stage::Pixel) as u64 | (interpolants as u64) << 1;
        state.kinds = (volumes, cubes);
        // Flags and loop counts the shader reads itself never make another module
        let flags = inputs.flags.of_stage(stage);
        let baked = inputs.bools.iter().copied().filter(|&b| !flags.has(b));
        let idle_textures = idle_textures(&inputs.textures, flags, control);
        let control_key = state.control_key(
            control,
            baked,
            &inputs.loops,
            inputs.runtime_loops.of_stage(stage),
        ) ^ state.flags.key()
            ^ if skip { SKIP_ALPHA } else { 0 };
        let hash = state.words_hash
            ^ state.variant.wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ (volumes as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (cubes as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ control_key.wrapping_mul(0x1656_67B1_9E37_79F9);
        let note = |key| {
            let label = if stage == Stage::Pixel { "ps" } else { "vs" };
            if frey_gpu::renderer::pipeline_trace_enabled() {
                let at_s = frey_gpu::freeze_journal::seconds();
                eprintln!(
                    "pipeline trace shader variant at_s={at_s:.6} renderer_frame={frames} stage={label} raw={words_hash:016x} key={key:016x}"
                );
            }
            if env_once!("FREY_LOG_SHADER_KEYS").is_some() {
                eprintln!(
                    "shader key {words_hash:016x} {label} interpolants {interpolants} volumes {volumes:x} cubes {cubes:x} flags {:?} skip_alpha {skip} control {:?}",
                    state.flags, state.control
                );
            }
        };
        let (key, collisions) =
            state.intern(&mut self.identities, hash, skip, self.preserve_raw, note);
        Variant {
            flags: state.flags,
            skip_alpha: skip,
            key,
            collisions,
            kinds: (volumes, cubes),
            idle_textures,
            decoded,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel(variants: &mut ShaderVariants, skip: bool, volumes: u32) -> u64 {
        let control = shader::ControlConstants {
            skip_fixed_alpha_test: skip,
            ..Default::default()
        };
        variants
            .resolve((&[], 1), Stage::Pixel, 0, |_| (volumes, 0), &control, 0)
            .key
    }

    #[test]
    fn only_constants_for_the_selected_stage_reach_translation() {
        let draw = shader::ControlConstants {
            bools: [7; 8],
            loops: [0x00ff_0102; 32],
            patch: 3,
            capture_position: true,
            clip_unbiased_depth: true,
            param_gen: 12,
            depth_export: true,
            depth_output: shader::DepthOutput::Float24,
            skip_fixed_alpha_test: true,
            float10_targets: 1,
            unorm_targets: 2,
        };
        let shared = shader::ControlConstants {
            bools: draw.bools,
            loops: draw.loops,
            ..Default::default()
        };
        let mut variants = ShaderVariants::default();
        let mut snapshot = |stage| {
            variants
                .resolve((&[], 1), stage, 0, |_| (0, 0), &draw, 0)
                .constants(&draw)
        };
        assert_eq!(
            snapshot(Stage::Vertex),
            shader::ControlConstants {
                patch: 3,
                capture_position: true,
                clip_unbiased_depth: true,
                ..shared
            }
        );
        assert_eq!(
            snapshot(Stage::Pixel),
            shader::ControlConstants {
                param_gen: 12,
                depth_export: true,
                depth_output: shader::DepthOutput::Float24,
                skip_fixed_alpha_test: true,
                ..shared
            }
        );
    }

    #[test]
    fn only_a_matching_dynamic_shader_can_serve_both_alpha_modes() {
        let mut variants = ShaderVariants::default();
        let tested = pixel(&mut variants, false, 0);
        assert_eq!(tested, pixel(&mut variants, true, 0));
        let plain = pixel(&mut variants, true, 1);
        assert_ne!(tested, plain);
        assert_ne!(plain, pixel(&mut variants, false, 1));
        assert_eq!(plain, pixel(&mut variants, true, 1));
        assert_eq!(tested, pixel(&mut variants, true, 0));
    }

    #[test]
    fn captures_keep_distinct_alpha_variants() {
        let mut variants = ShaderVariants {
            preserve_raw: true,
            ..Default::default()
        };
        assert_ne!(
            pixel(&mut variants, false, 0),
            pixel(&mut variants, true, 0)
        );
    }

    #[test]
    fn a_colliding_dynamic_hash_cannot_replace_another_shader() {
        let mut slots = HashMap::default();
        let a = ShaderIdentity::default();
        let b = ShaderIdentity {
            control: vec![1],
            ..Default::default()
        };
        a.intern(&mut slots, 0, false, false, |_| {});
        let (key, _) = b.intern(&mut slots, SKIP_ALPHA, true, false, |_| {});
        assert_eq!(key, SKIP_ALPHA);
    }
}
