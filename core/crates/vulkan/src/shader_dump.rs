// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Debugging dumps of translated shaders (env FREY_DUMP_SPIRV=<dir>): each module as
//! `<key>-<stage>.spv`, and next to it what it was translated from as `<key>-<stage>.input`,
//! so the translator can be run again on a game's shaders without the game
//! (`frey-shader-words`).
//!
//! The input file is little-endian u32 words: `INPUT_MAGIC`, `INPUT_VERSION`, stage (0 vertex,
//! 1 pixel), interpolants, volumes, cubes, the sampler LOD bias limit's f32 bits
//! (`NO_BIAS_LIMIT` for none), indexed vertex buffers (v4), the control constants
//! (`control_words`), the microcode's length, the microcode.

use crate::shader::{ControlConstants, DepthOutput, DeviceOptions};
use frey_gpu::shader::disasm::Stage;

const INPUT_MAGIC: u32 = u32::from_le_bytes(*b"FRYI");
const INPUT_VERSION: u32 = 4;
/// The sampler LOD bias limit word of a translation without one (a NaN no limit has)
const NO_BIAS_LIMIT: u32 = u32::MAX;
/// Words before the control constants
const HEADER_WORDS: usize = 8;
/// Words of `control_words`
const CONTROL_WORDS: usize = 2 + 8 + 32 + 4 + 2;

/// What one shader module was translated from
#[derive(Clone, Debug, PartialEq)]
pub struct ShaderInput {
    pub words: Vec<u32>,
    pub stage: Stage,
    pub interpolants: u32,
    pub volumes: u32,
    pub cubes: u32,
    pub control: ControlConstants,
    pub device: DeviceOptions,
}

fn stage_name(stage: Stage) -> &'static str {
    if stage == Stage::Pixel {
        "ps"
    } else {
        "vs"
    }
}

fn control_words(control: &ControlConstants) -> [u32; CONTROL_WORDS] {
    let mut words = [0; CONTROL_WORDS];
    words[0] = control.capture_position as u32;
    words[1] = control.clip_unbiased_depth as u32;
    words[2..10].copy_from_slice(&control.bools);
    words[10..42].copy_from_slice(&control.loops);
    words[42..46].copy_from_slice(&[
        control.float10_targets,
        control.unorm_targets,
        control.patch,
        control.param_gen,
    ]);
    words[46] = u32::from(control.depth_export) | ((control.depth_output as u32) << 1);
    words[47] = control.skip_fixed_alpha_test as u32;
    words
}

fn control_from(words: &[u32]) -> ControlConstants {
    let mut control = ControlConstants {
        capture_position: words[0] != 0,
        clip_unbiased_depth: words[1] != 0,
        float10_targets: words[42],
        unorm_targets: words[43],
        patch: words[44],
        param_gen: words[45],
        depth_export: words[46] & 1 != 0,
        depth_output: match words[46] >> 1 {
            1 => DepthOutput::Float24,
            2 => DepthOutput::Float24Less,
            _ => DepthOutput::Native,
        },
        skip_fixed_alpha_test: words[47] != 0,
        ..Default::default()
    };
    control.bools.copy_from_slice(&words[2..10]);
    control.loops.copy_from_slice(&words[10..42]);
    control
}

impl ShaderInput {
    pub fn to_words(&self) -> Vec<u32> {
        let limit = self
            .device
            .sampler_lod_bias_limit
            .map_or(NO_BIAS_LIMIT, f32::to_bits);
        let mut out = vec![
            INPUT_MAGIC,
            INPUT_VERSION,
            (self.stage == Stage::Pixel) as u32,
            self.interpolants,
            self.volumes,
            self.cubes,
            limit,
            self.device.indexed_vertex_buffers as u32,
        ];
        out.extend(control_words(&self.control));
        out.push(self.words.len() as u32);
        out.extend(&self.words);
        out
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        let header = match words.get(1) {
            Some(3) => HEADER_WORDS - 1,
            Some(&INPUT_VERSION) => HEADER_WORDS,
            _ => return Err("not a shader input of this version".into()),
        };
        let fixed = header + CONTROL_WORDS + 1;
        if words.len() < fixed || words[0] != INPUT_MAGIC {
            return Err("not a shader input of this version".into());
        }
        let length = words[fixed - 1] as usize;
        let microcode = words
            .get(fixed..fixed + length)
            .ok_or("shader input shorter than its microcode")?;
        Ok(Self {
            words: microcode.to_vec(),
            stage: if words[2] != 0 {
                Stage::Pixel
            } else {
                Stage::Vertex
            },
            interpolants: words[3],
            volumes: words[4],
            cubes: words[5],
            control: control_from(&words[header..header + CONTROL_WORDS]),
            device: DeviceOptions {
                indexed_vertex_buffers: header == HEADER_WORDS && words[7] != 0,
                sampler_lod_bias_limit: (words[6] != NO_BIAS_LIMIT)
                    .then(|| f32::from_bits(words[6])),
            },
        })
    }
}

fn write_words(path: String, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let _ = std::fs::write(path, bytes);
}

/// Writes a translated module and what it was translated from into `directory`
/// Measurement (env FREY_SPIRV_REPLACE=<dir>): the module `<key>-<stage>.spv` in that directory
/// (made from a dump, e.g. by spirv-opt) to build instead of the translation; none when the
/// switch is off or the file is missing. A/B of what the driver's compile costs per module.
pub(crate) fn replacement(key: u64, stage: Stage) -> Option<Vec<u32>> {
    static DIRECTORY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let directory = DIRECTORY
        .get_or_init(|| std::env::var("FREY_SPIRV_REPLACE").ok())
        .as_deref()?;
    let path =
        std::path::Path::new(directory).join(format!("{key:016x}-{}.spv", stage_name(stage)));
    let bytes = std::fs::read(path).ok()?;
    Some(
        bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect(),
    )
}

pub(crate) fn write(directory: &str, key: u64, spirv: &[u32], input: &ShaderInput) {
    let name = stage_name(input.stage);
    write_words(format!("{directory}/{key:016x}-{name}.spv"), spirv);
    write_words(
        format!("{directory}/{key:016x}-{name}.input"),
        &input.to_words(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shader_input_reads_back_as_written() {
        let mut control = ControlConstants {
            capture_position: true,
            float10_targets: 2,
            unorm_targets: 4,
            patch: 1,
            param_gen: 3,
            skip_fixed_alpha_test: true,
            ..Default::default()
        };
        control.bools[7] = 0x8000_0001;
        control.loops[31] = 0x0001_0203;
        for input in [
            ShaderInput {
                words: vec![1, 2, 3],
                stage: Stage::Pixel,
                interpolants: 5,
                volumes: 6,
                cubes: 7,
                control,
                device: DeviceOptions {
                    sampler_lod_bias_limit: Some(15.99),
                    indexed_vertex_buffers: true,
                },
            },
            ShaderInput {
                words: vec![],
                stage: Stage::Vertex,
                interpolants: 0,
                volumes: 0,
                cubes: 0,
                control: ControlConstants {
                    clip_unbiased_depth: true,
                    depth_export: true,
                    depth_output: DepthOutput::Float24,
                    ..Default::default()
                },
                device: DeviceOptions::default(),
            },
        ] {
            let mut words = input.to_words();
            assert_eq!(ShaderInput::from_words(&words).as_ref(), Ok(&input));
            words[1] = 3;
            words.remove(7);
            let mut old = input;
            old.device.indexed_vertex_buffers = false;
            assert_eq!(ShaderInput::from_words(&words), Ok(old));
        }
    }
}
