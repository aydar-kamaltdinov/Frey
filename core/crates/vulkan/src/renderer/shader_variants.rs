// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Shader specialization keys. The folded hash is stable for dumps and traces.
//! Two variants may share a hash, so always compare their full specialization state.

use super::{debug, interpreter_mode, shader, HashMap, InterpreterMode, Stage};
use crate::shader_analysis::{program_inputs, ProgramInputs};
use std::collections::hash_map::Entry;

const PROBE_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Default)]
pub(super) struct ShaderVariants {
    preserve_raw: bool,
    programs: HashMap<u64, (u64, ProgramInputs)>,
    // Only programs with an unused trailing slot need a copy for exact comparison.
    padded: HashMap<Box<[u32]>, u64>,
    identities: HashMap<u64, ShaderIdentity>,
    scratch: ShaderIdentity,
}

/// What a translated shader was made for (`VulkanRenderer::shader`)
#[derive(Clone, Default, PartialEq, Eq)]
struct ShaderIdentity {
    words_hash: u64,
    /// Stage and interpolants
    variant: u64,
    /// Volume and cube texture masks
    kinds: (u32, u32),
    /// Stage-specific translation settings in the order used by `resolve`
    flags: [u32; 6],
    /// The values of the bool and loop constants the control flow reads, in their order
    control: Vec<u32>,
}

impl ShaderIdentity {
    /// Record the values in the same pass that folds them into the key.
    fn control_key(
        &mut self,
        control: &shader::ControlConstants,
        bools: &[u32],
        loops: &[u32],
    ) -> u64 {
        self.control.clear();
        let mut key = 0u64;
        for &index in bools {
            let value = control.bool(index) as u32;
            self.control.push(value);
            key = key.rotate_left(5) ^ (index as u64) << 1 ^ value as u64;
        }
        for &id in loops {
            let value = control.loops[id as usize % 32];
            self.control.push(value);
            key = key.rotate_left(7) ^ (id as u64) << 32 ^ value as u64;
        }
        key
    }
}

fn specialize(stage: Stage, control: &mut shader::ControlConstants) -> u64 {
    let mut control_key = 0;
    // float10_targets / unorm_targets are applied dynamically from PIXEL_ALPHA_TEST_VECTOR.zw
    // so pixel shaders share one SPIR-V / GPL part across all render target formats.
    control.float10_targets = 0;
    control.unorm_targets = 0;
    if stage == Stage::Pixel {
        control_key ^= (control.param_gen as u64) << 20;
        control_key ^= (control.depth_export as u64) << 61;
        control_key ^= (control.skip_fixed_alpha_test as u64) << 63;
        control.patch = 0;
        control.capture_position = false;
        control.clip_unbiased_depth = false;
    } else {
        control_key ^= (control.patch as u64) << 40;
        // The captured variant is its own shader (and pipeline): a position written to
        // transform feedback costs every draw of it Turnip's position-only binning shader
        // (the whole shader runs in the binning pass), so only captured draws have it
        control_key ^= (control.capture_position as u64) << 62;
        control_key ^= (control.clip_unbiased_depth as u64) << 60;
        control.param_gen = 0;
        control.depth_export = false;
        control.skip_fixed_alpha_test = false;
    }
    control_key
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
        (volumes, cubes): (u32, u32),
        control: &mut shader::ControlConstants,
        frames: u64,
    ) -> (u64, usize) {
        let (program, inputs) = self.programs.entry(words_hash).or_insert_with(|| {
            let inputs = program_inputs(words);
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
        let state = &mut self.scratch;
        let control_key =
            state.control_key(control, &inputs.bools, &inputs.loops) ^ specialize(stage, control);
        state.words_hash = *program;
        state.variant = (stage == Stage::Pixel) as u64 | (interpolants as u64) << 1;
        state.kinds = (volumes, cubes);
        state.flags = [
            control.patch,
            control.capture_position as u32,
            control.depth_export as u32,
            control.param_gen,
            control.skip_fixed_alpha_test as u32,
            control.clip_unbiased_depth as u32,
        ];
        let mut key = state.words_hash
            ^ state.variant.wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ (volumes as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (cubes as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ control_key.wrapping_mul(0x1656_67B1_9E37_79F9);
        let mut collisions = 0;
        loop {
            match self.identities.entry(key) {
                Entry::Occupied(entry) if entry.get() == state => break,
                Entry::Occupied(_) => {
                    collisions += 1;
                    key = key.wrapping_add(PROBE_STEP);
                }
                Entry::Vacant(entry) => {
                    if frey_gpu::renderer::pipeline_trace_enabled() {
                        let at_s = frey_gpu::freeze_journal::seconds();
                        let label = if stage == Stage::Pixel { "ps" } else { "vs" };
                        eprintln!(
                            "pipeline trace shader variant at_s={at_s:.6} renderer_frame={} stage={label} raw={words_hash:016x} key={key:016x}",
                            frames,
                        );
                    }
                    // Debugging (env FREY_LOG_SHADER_KEYS=1): what each new shader variant differs by
                    if env_once!("FREY_LOG_SHADER_KEYS").is_some() {
                        eprintln!(
                            "shader key {words_hash:016x} {} interpolants {interpolants} volumes {volumes:x} cubes {cubes:x} flags {:?} control {:?}",
                            if stage == Stage::Pixel { "ps" } else { "vs" }, state.flags, state.control
                        );
                    }
                    entry.insert(state.clone());
                    break;
                }
            }
        }
        (key, collisions)
    }
}
