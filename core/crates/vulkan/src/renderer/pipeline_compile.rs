// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Select a cached pipeline or schedule its library link or full compilation.

use super::*;
use crate::pipeline_pool::PipelineRef;
use crate::shader_module::LazyShaderModule;
use std::fmt::Write as _;
use std::sync::Arc;

impl VulkanRenderer {
    /// The pipeline for `key`: made, or being made on the pipeline threads (`pipeline_pool`;
    /// the recording thread waits for it at the draw that uses it)
    pub(super) fn pipeline(
        &mut self,
        key: PipelineKey,
        topology: vk::PrimitiveTopology,
    ) -> Result<PipelineRef, String> {
        if let Some(cached) = self.pipelines.get_mut(&key) {
            return cached
                .poll()
                .inspect_err(|_| self.forget_failed_pipeline(key));
        }
        self.note_pipeline_variant(key);
        self.compile_pipeline(key, topology)
    }

    /// Retry a failed pipeline on the next draw, unless a module itself failed.
    #[cold]
    fn forget_failed_pipeline(&mut self, key: PipelineKey) {
        self.pipelines.remove(&key);
        for shader in [key.vertex, key.pixel] {
            let Some(entry) = self.shaders.get_mut(&shader) else {
                continue;
            };
            if let Some(reason) = entry.as_ref().ok().and_then(|s| s.module.error()) {
                *entry = Err(reason.to_owned());
            }
        }
    }

    fn compile_pipeline(
        &mut self,
        key: PipelineKey,
        topology: vk::PrimitiveTopology,
    ) -> Result<PipelineRef, String> {
        let module = |key| {
            self.shaders[&key]
                .as_ref()
                .map(|shader| shader.module.clone())
                .map_err(Clone::clone)
        };
        let vertex = module(key.vertex)?;
        let pixel = module(key.pixel)?;
        let tessellated = vertex.interface.tessellated;
        let patches = self.patch_stages.filter(|_| tessellated);
        let label = if self.libraries.is_some() {
            "link "
        } else if patches.is_some() {
            "tessellated "
        } else {
            ""
        };
        let description = self.describe_pipeline(key, label, &vertex, &pixel);
        let pipeline = if let Some(libraries) = &self.libraries {
            let job = libraries.link_async(
                &self.pipeline_pool,
                key,
                topology,
                vertex,
                pixel,
                tessellated,
                description,
            );
            submitted(job)
        } else {
            let mut build = self.pipeline_build(key, topology);
            build.tessellation = patches;
            self.compile_whole(build, vertex, pixel, description)
        };
        self.pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }

    fn compile_whole(
        &self,
        build: pipeline_build::PipelineBuild,
        vertex: Arc<LazyShaderModule>,
        pixel: Arc<LazyShaderModule>,
        description: String,
    ) -> PipelineRef {
        let device = self.context.device.clone();
        let cache = self.pipeline_cache.cache;
        let layout = self.pipeline_layout;
        let tessellated = build.tessellation.is_some();
        let helpers =
            (!tessellated && !self.helpers.helpers.is_empty()).then(|| self.helpers.clone());
        let make = move || {
            let vertex = vertex.get_or_build()?;
            let pixel = pixel.get_or_build()?;
            let compile = |device: &ash::Device, cache, layout, v, p| {
                build_pipeline(&build, device, cache, layout, v, p)
            };
            let local = |cache| compile(&device.device, cache, layout, vertex.module, pixel.module);
            let helper = helpers.as_ref().and_then(|pool| pool.for_this_thread());
            match (helper, &vertex.spirv, &pixel.spirv) {
                (Some(helper), Some(v), Some(p)) => {
                    helper.build_with_cache(&device.device, v, p, &compile, local)
                }
                _ => local(cache),
            }
        };
        let job = self.pipeline_pool.make(make, description);
        // Patch draws keep the queued reference until the next lookup.
        if tessellated {
            PipelineRef::Pending(job)
        } else {
            submitted(job)
        }
    }

    fn describe_pipeline(
        &self,
        key: PipelineKey,
        label: &str,
        vertex: &LazyShaderModule,
        pixel: &LazyShaderModule,
    ) -> String {
        let mut describe = String::with_capacity(80);
        for (prefix, module) in [(label, vertex), ("/", pixel)] {
            describe.push_str(prefix);
            match module.spirv_words() {
                Some(words) => write!(describe, "{words}").unwrap(),
                None => describe.push('?'),
            }
        }
        write!(describe, " words {:016x}/{:016x}", key.vertex, key.pixel).unwrap();
        if frey_gpu::renderer::pipeline_trace_enabled() {
            let _ = write!(
                describe,
                " targets={} slots={} formats={:?} samples={} blend={:08x?} color_mask={:04x} a2c={} topology={:?} cull={:x} depth={:08x} clip_disabled={}",
                key.targets,
                self.context.device.eds3.color_slots(key.targets),
                key.formats,
                key.samples,
                key.blend,
                key.color_mask,
                key.alpha_to_coverage,
                vk::PrimitiveTopology::from_raw(key.topology),
                key.cull,
                key.depth,
                key.clip_disabled,
            );
        }
        describe
    }

    /// The draw's pipeline, or the interpreter's while that pipeline is still being made.
    pub(super) fn lookup_draw_pipeline(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        inputs: PipelineLookupInputs<'_>,
    ) -> Result<(PipelineRef, Option<[u32; 2]>), String> {
        let PipelineLookupInputs {
            key,
            topology,
            null_pixel,
            raster_depth,
            log_pixel_key,
            log_draw_index,
        } = inputs;
        let pipeline = self.pipeline(key, topology)?;
        // Debugging (env FREY_LOG_PIXEL_KEY=<key prefix>@<frame>): every draw of that frame whose
        // pixel shader part key starts with the prefix, with what makes it costly on the GPU
        if let Some(spec) = log_pixel_key {
            let (prefix, frame) = spec.split_once('@').unwrap_or((&spec[..], "0"));
            if frame.parse() == Ok(self.frames) && format!("{:016x}", key.pixel).starts_with(prefix)
            {
                let r = bus.registers();
                eprintln!(
                    "pixel key draw: frame {} draw {} vs key {:016x} primitive {} count {} source {} point size reg {:08x} minmax {:08x} program cntl {:08x} depth control {:08x} query open {} color mask {:x} targets {} formats {:?} | vte {:08x} window scissor {:08x}/{:08x}",
                    self.frames, self.draws, key.vertex, draw.primitive(), draw.count(), draw.source_select(),
                    r.get(reg::PA_SU_POINT_SIZE), r.get(reg::PA_SU_POINT_MINMAX), r.get(frey_gpu::registers::SQ_PROGRAM_CNTL), r.get(reg::RB_DEPTHCONTROL), self.slot.open_query_scale.is_some(), key.color_mask, key.targets, key.formats,
                    r.get(reg::PA_CL_VTE_CNTL), r.get(reg::PA_SC_WINDOW_SCISSOR_TL), r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
                );
                static LISTED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !LISTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    use frey_gpu::shader::disasm::{disassemble, Stage as DisasmStage};
                    eprintln!(
                        "pixel key draw vertex shader:\n{}",
                        disassemble(draw.vertex_shader, DisasmStage::Vertex)
                    );
                }
            }
        }
        // Debugging (env FREY_LOG_DRAW_INDEX=n,m,...): the shaders of those draws
        if let Some(list) = log_draw_index {
            let listed = list.split(',').any(|n| match n.split_once('-') {
                Some((a, b)) => {
                    a.parse().is_ok_and(|a: u64| a <= self.draws)
                        && b.parse().is_ok_and(|b: u64| self.draws < b)
                }
                None => n.parse() == Ok(self.draws),
            });
            if listed {
                eprintln!(
                    "draw {}: vs {:016x} ps {:016x} (keys {:016x}/{:016x}) blend {:08x?} mask {:x} a2c {} formats {:?} depth {:x} raster depth {:x} targets {} float10 {:x} unorm {:x} memexport vs {:?} ps {:?}",
                    self.draws, draw.vertex_hash, draw.pixel_hash, key.vertex, key.pixel, key.blend, key.color_mask, key.alpha_to_coverage, key.formats, key.depth, raster_depth, key.targets, self.control.float10_targets, self.control.unorm_targets,
                    self.shaders.get(&key.vertex).map(|s| s.as_ref().map(|s| s.interface().memexport).ok()),
                    self.shaders.get(&key.pixel).map(|s| s.as_ref().map(|s| s.interface().memexport).ok())
                );
            }
        }
        let effective_pixel_hash = if null_pixel {
            self.null_pixel_hash
        } else {
            draw.pixel_hash
        };
        let interpreted = self
            .should_interpret(draw, &pipeline)
            .then(|| self.interpreter_pipeline(key, topology, effective_pixel_hash))
            .flatten();
        Ok(interpreted_draw::select_draw_pipeline(
            pipeline,
            interpreted,
        ))
    }
}

fn submitted(job: Arc<crate::pipeline_pool::Pending>) -> PipelineRef {
    match job.try_get() {
        Some(Ok(pipeline)) => PipelineRef::Ready(pipeline),
        _ => PipelineRef::Pending(job),
    }
}
