// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Optional GPU interpreter. A draw falls back to its translated pipeline on refusal.

use super::*;
use crate::pipeline_pool::PipelineRef;

/// Most shaders never use the interpreter. Keep static refusals allocation-free.
pub(super) type Program = Result<ProgramEntry, std::borrow::Cow<'static, str>>;

#[derive(Clone, Copy, Debug)]
pub(super) struct ProgramEntry {
    entry: u32,
    writes_depth: bool,
    register_file: usize,
}

/// When draws use the interpreter (env FREY_INTERPRETER: "hybrid" draws with it while a draw's
/// own pipeline is being made, "only" every draw it can run; off by default)
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum InterpreterMode {
    Off,
    Hybrid,
    Only,
}

pub(super) fn select_draw_pipeline(
    translated: PipelineRef,
    interpreted: Option<(PipelineRef, [u32; 2])>,
) -> (PipelineRef, Option<[u32; 2]>) {
    match interpreted {
        Some((pipeline, programs)) => (pipeline, Some(programs)),
        None => (translated, None),
    }
}

#[cfg(test)]
mod draw_pipeline_selection_tests {
    use super::select_draw_pipeline;

    #[test]
    fn a_refused_interpreter_keeps_the_translated_pipeline() {
        use crate::pipeline_pool::PipelineRef;
        use ash::vk::{self, Handle};

        let translated = vk::Pipeline::from_raw(1);
        let interpreted = vk::Pipeline::from_raw(2);
        let (selected, programs) = select_draw_pipeline(PipelineRef::Ready(translated), None);
        assert!(matches!(selected, PipelineRef::Ready(pipeline) if pipeline == translated));
        assert_eq!(programs, None);

        let (selected, programs) = select_draw_pipeline(
            PipelineRef::Ready(translated),
            Some((PipelineRef::Ready(interpreted), [0, 1])),
        );
        assert!(matches!(selected, PipelineRef::Ready(pipeline) if pipeline == interpreted));
        assert_eq!(programs, Some([0, 1]));
    }
}

/// Debugging (env FREY_INTERPRETER_DRAWS=a-b): the interpreter draws only draws a..b (the
/// renderer's draw count), to find a draw it gets wrong
fn interpreter_draw_range() -> Option<&'static std::ops::Range<u64>> {
    static RANGE: std::sync::OnceLock<Option<std::ops::Range<u64>>> = std::sync::OnceLock::new();
    RANGE
        .get_or_init(|| {
            let text = std::env::var("FREY_INTERPRETER_DRAWS").ok()?;
            let (a, b) = text.split_once('-')?;
            Some(a.parse().ok()?..b.parse().ok()?)
        })
        .as_ref()
}

/// The interpreter's FREY_PS_SHOW constants for a pixel shader.
fn show_for(pixel_hash: u64) -> [i32; 3] {
    let none = crate::interpreter::SHOW_DISABLED;
    let (Some(what), Some(prefix)) = (env_once!("FREY_PS_SHOW"), env_once!("FREY_PS_SHOW_HASH"))
    else {
        return none;
    };
    if !format!("{pixel_hash:016x}").starts_with(prefix) {
        return none;
    }
    let scale = env_once!("FREY_PS_SHOW_SCALE")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0 / 16.0);
    crate::interpreter::show_constants(what, scale).unwrap_or(none)
}

pub(super) fn interpreter_mode() -> InterpreterMode {
    static MODE: std::sync::OnceLock<InterpreterMode> = std::sync::OnceLock::new();
    // Off by default: on Adreno 830 the interpreter's pixel shader runs ~100x slower than a
    // translated one (GoW: 1.3 s of GPU a frame), too slow to stand in even for a few frames
    *MODE.get_or_init(|| match std::env::var("FREY_INTERPRETER").as_deref() {
        Ok("hybrid") => InterpreterMode::Hybrid,
        Ok("only") => InterpreterMode::Only,
        _ => InterpreterMode::Off,
    })
}

/// Words of the interpreter's program buffer (`programs`): 4 MiB
pub(super) const PROGRAM_WORDS: usize = 1 << 20;

/// An interpreter pipeline's fixed state: the pipeline key without its shaders, the pixel
/// program's depth export and the targets the pixel shader clamps (specialization constants)
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct InterpreterState {
    key: PipelineKey,
    writes_depth: bool,
    /// The vertex and pixel programs' register files (`interpreter::register_file`)
    register_files: [usize; 2],
    /// Debugging (FREY_PS_SHOW with FREY_PS_SHOW_HASH): shown register, component, scale bits
    show: [i32; 3],
}

impl VulkanRenderer {
    pub(super) fn should_interpret(&self, draw: &Draw, translated: &PipelineRef) -> bool {
        match interpreter_mode() {
            InterpreterMode::Off => return false,
            InterpreterMode::Hybrid if !matches!(translated, PipelineRef::Pending(_)) => {
                return false
            }
            _ => {}
        }
        if interpreter_draw_range().is_some_and(|range| !range.contains(&self.draws)) {
            return false;
        }
        let Some(filter) = env_once!("FREY_INTERPRETER_SHADERS") else {
            return true;
        };
        let vs = format!("{:016x}", draw.vertex_hash);
        let ps = format!("{:016x}", draw.pixel_hash);
        filter
            .split(',')
            .any(|prefix| vs.starts_with(prefix) || ps.starts_with(prefix))
    }

    /// Lowers a shader for the interpreter and appends its program to `programs`: its first
    /// entry and whether it exports depth
    pub(super) fn prepare_program(
        &mut self,
        words: &[u32],
        stage: Stage,
        translated: &Translated,
        (volumes, cubes): (u32, u32),
        control: &shader::ControlConstants,
    ) -> Program {
        let layout = crate::interpreter::Layout {
            vertex_slots: &translated.vertex_slots,
            texture_bindings: &translated.texture_bindings,
            volumes,
            cubes,
        };
        let program = crate::interpreter::lower(words, stage, &layout, control)?;
        let start = self.programs_used;
        if start + program.words.len() > PROGRAM_WORDS {
            return Err("program buffer full".into());
        }
        let Some(mapped) = self.programs.mapped else {
            return Err("program buffer not mapped".into());
        };
        // SAFETY: inside the mapped buffer (checked above); the GPU reads only entries of
        // programs already written (a draw names its program after this returns)
        unsafe {
            std::ptr::copy_nonoverlapping(
                program.words.as_ptr(),
                mapped.cast::<u32>().add(start),
                program.words.len(),
            );
        }
        self.programs_used += program.words.len();
        Ok(ProgramEntry {
            entry: (start / crate::interpreter::ENTRY_WORDS) as u32,
            writes_depth: program.writes_depth,
            register_file: crate::interpreter::register_file(program.registers),
        })
    }
    /// The interpreter pipeline for a draw of `key` (made on the pipeline threads into the
    /// shared cache: after the first, the driver reuses the compiled interpreter and a new
    /// state costs about nothing), with the two programs' entries; None when a shader cannot
    /// run there (counted by reason)
    pub(super) fn interpreter_pipeline(
        &mut self,
        key: PipelineKey,
        topology: vk::PrimitiveTopology,
        pixel_hash: u64,
    ) -> Option<(PipelineRef, [u32; 2])> {
        let interpreter = self.interpreter?;
        let stages = env_once!("FREY_INTERPRETER_STAGES").unwrap_or_default();
        // The generic pixel interpreter cannot encode single-sample E4M20.
        // Keep the translated pixel stage on this attachment.
        if stages != "vs" && self.control.depth_output != crate::shader::DepthOutput::Native {
            *self
                .interpreter_refusals
                .entry("float24 depth".to_owned())
                .or_default() += 1;
            return None;
        }
        if self.context.device.sampler_lod_bias_in_shader.is_some() {
            let samples = |key| {
                self.shaders
                    .get(&key)
                    .and_then(|shader| shader.as_ref().ok())
                    .is_some_and(|shader| shader.interface().texture_mask != 0)
            };
            if (stages != "ps" && samples(key.vertex)) || (stages != "vs" && samples(key.pixel)) {
                *self
                    .interpreter_refusals
                    .entry("shader sampler LOD bias".into())
                    .or_default() += 1;
                return None;
            }
        }
        let program = |key: u64| match self.shaders.get(&key) {
            Some(Ok(shader)) => shader.program.clone(),
            _ => Err("shader not translated".into()),
        };
        let (vertex, pixel) = match (program(key.vertex), program(key.pixel)) {
            (Ok(vertex), Ok(pixel)) => (vertex, pixel),
            (Err(reason), _) | (_, Err(reason)) => {
                *self
                    .interpreter_refusals
                    .entry(reason.into_owned())
                    .or_default() += 1;
                return None;
            }
        };
        // Debugging (env FREY_INTERPRETER_STAGES=vs|ps): one stage interpreted, the other the
        // translation (its shader key stays in the state), to tell which stage is wrong
        let state = InterpreterState {
            key: PipelineKey {
                vertex: if stages == "ps" { key.vertex } else { 0 },
                pixel: if stages == "vs" { key.pixel } else { 0 },
                alpha_to_coverage: key.alpha_to_coverage
                    && env_once!("FREY_INTERPRETER_NO_A2C").is_none(),
                ..key
            },
            writes_depth: pixel.writes_depth,
            register_files: [vertex.register_file, pixel.register_file],
            show: show_for(pixel_hash),
        };
        let pipeline = match self.interpreter_pipelines.get_mut(&state) {
            Some(cached) => match cached.poll() {
                Ok(pipeline) => pipeline,
                Err(reason) => {
                    *self
                        .interpreter_refusals
                        .entry(format!("interpreter pipeline: {reason}"))
                        .or_default() += 1;
                    return None;
                }
            },
            None => {
                let pipeline =
                    self.compile_interpreter_pipeline(state, topology, stages, interpreter);
                self.interpreter_pipelines.insert(state, pipeline.clone());
                pipeline
            }
        };
        self.interpreter_draws += 1;
        Some((pipeline, [vertex.entry, pixel.entry]))
    }

    fn compile_interpreter_pipeline(
        &self,
        state: InterpreterState,
        topology: vk::PrimitiveTopology,
        stages: &str,
        interpreter: crate::interpreter::Interpreter,
    ) -> PipelineRef {
        let device = self.context.device.clone();
        let cache = self.pipeline_cache.cache;
        let layout = self.pipeline_layout;
        let mut build = self.pipeline_build(state.key, topology);
        let module = |key: u64| {
            self.shaders
                .get(&key)
                .and_then(|s| s.as_ref().ok())
                .and_then(|s| s.module.get_or_build().ok().map(|c| c.module))
        };
        let [vertex_file, pixel_file] = state.register_files;
        let pixel_module = if stages == "vs" {
            module(state.key.pixel).unwrap_or(interpreter.pixel[pixel_file])
        } else if state.writes_depth {
            interpreter.pixel_depth[pixel_file]
        } else {
            interpreter.pixel[pixel_file]
        };
        let vertex_module = if stages == "ps" {
            module(state.key.vertex).unwrap_or(interpreter.vertex[vertex_file])
        } else {
            interpreter.vertex[vertex_file]
        };
        if stages != "vs" {
            build.pixel_spec = Some(state.show.map(|value| value as u32));
        }
        let pending = self.pipeline_pool.make(
            move || {
                build_pipeline(
                    &build,
                    &device.device,
                    cache,
                    layout,
                    vertex_module,
                    pixel_module,
                )
            },
            "interpreter".to_string(),
        );
        PipelineRef::Pending(pending)
    }
}
