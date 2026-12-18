// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The `Renderer` entry points: draw dispatch, frame end, capture, and the interpreter.

use super::*;

impl VulkanRenderer {
    /// `Renderer::draw` without its time accounting
    pub(super) fn draw_any(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        // Debugging (env FREY_LOG_FRAME_DRAWS=<frame>): every draw of that frame in order
        if debug().frame_draws == Some(self.frames) {
            let r = bus.registers();
            eprintln!(
                "frame draw {} vs {:08x} ps {:08x} prim {} count {} source {} major {} vgt {:08X?} ib {:08X} surface {:08X} color {:08X} depth {:08X} blend {:08X} colorcontrol {:08X} alpharef {} mode {:08X} depthcontrol {:08X} mask {:08X} window {:08X} t0 {:08X} vport {:?} vte {:08X} clip {:08X} sc_mode {:08X} poly_offset {:?} stencil {:08X} {:08X} depth_clear {:08X} fetch {:08X?} const windows {:08X} {:08X} ps c0-5 {:?} window scissor {:08X}-{:08X} screen scissor {:08X}-{:08X} bools {:08X?}",
                self.draws,
                draw.vertex_hash >> 32,
                draw.pixel_hash >> 32,
                draw.primitive(),
                draw.count(),
                draw.source_select(),
                // VGT_DRAW_INITIATOR major mode (bits 2-3), and VGT 0x2284-0x228F: output path,
                // tessellation, the grouper's prim type and vector 0/1 layout (R600's order)
                (draw.initiator >> 2) & 3,
                (0x2284..0x2290).map(|i| r.get(i)).collect::<Vec<_>>(),
                if draw.source_select() == SOURCE_DMA { draw.payload.first().copied().unwrap_or(0) } else { 0 },
                r.get(reg::RB_SURFACE_INFO),
                r.get(reg::RB_COLOR_INFO),
                r.get(reg::RB_DEPTH_INFO),
                r.get(reg::RB_BLEND_CONTROL),
                r.get(reg::RB_COLORCONTROL),
                f32::from_bits(r.get(reg::RB_ALPHA_REF)),
                r.get(reg::RB_MODECONTROL),
                r.get(reg::RB_DEPTHCONTROL),
                r.get(reg::RB_COLOR_MASK),
                r.get(reg::PA_SC_WINDOW_OFFSET),
                r.get(reg::FETCH_CONSTANTS + 1),
                (0x210F..0x2115).map(|i| f32::from_bits(r.get(i))).collect::<Vec<_>>(),
                r.get(reg::PA_CL_VTE_CNTL),
                r.get(reg::PA_CL_CLIP_CNTL),
                // PA_SU_SC_MODE_CNTL and PA_SU_POLY_OFFSET_FRONT/BACK_SCALE/OFFSET (a2xx rnndb)
                r.get(reg::PA_SU_SC_MODE_CNTL),
                (0x2380..0x2384).map(|i| f32::from_bits(r.get(i))).collect::<Vec<_>>(),
                r.get(reg::RB_STENCILREFMASK),
                r.get(reg::RB_STENCILREFMASK_BF),
                r.get(reg::RB_DEPTH_CLEAR),
                (0..42).map(|i| r.get(reg::FETCH_CONSTANTS + i)).collect::<Vec<_>>(),
                r.get(reg::SQ_VS_CONST),
                r.get(reg::SQ_PS_CONST),
                (0..24).map(|i| f32::from_bits(r.get(reg::FLOAT_CONSTANTS + shader::STAGE_CONSTANTS * 4 + i))).collect::<Vec<_>>(),
                r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
                r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
                r.get(reg::PA_SC_SCREEN_SCISSOR_TL),
                r.get(reg::PA_SC_SCREEN_SCISSOR_BR),
                (0..8).map(|i| r.get(BOOL_CONSTANTS + i)).collect::<Vec<_>>(),
            );
        }
        match bus.registers().get(reg::RB_MODECONTROL) & 7 {
            MODE_COLOR_DEPTH => self.draw_color(bus, draw),
            MODE_DEPTH_ONLY => {
                self.depth_only = true;
                let result = self.draw_color(bus, draw);
                self.depth_only = false;
                result
            }
            MODE_COPY => self.resolve(bus, draw),
            0 => {
                self.ignored_note("draw with EDRAM mode 0 (nothing written) skipped");
                Ok(())
            }
            other => Err(format!("EDRAM mode {other}")),
        }
    }
    /// The pipeline libraries when the driver has them, and the device (`shader_part_bench`)
    pub(crate) fn shader_part_libraries(&self) -> Option<&crate::pipeline_library::Libraries> {
        self.libraries.as_deref()
    }
    pub(crate) fn device(&self) -> &ash::Device {
        self.context.vk()
    }
    /// `Renderer::frame_end` without its time accounting
    pub(super) fn end_frame(&mut self, bus: &mut dyn GpuBus, front_buffer: u32) {
        self.frames += 1;
        self.pipeline_cache.save(&self.context.device, false);
        self.update_presenter();
        self.log_front_buffer(front_buffer);
        if !self.present_front_buffer(bus, front_buffer) && !crate::present::active() {
            self.copy_front_buffer(bus, front_buffer);
        }
        // Exported memory into memory once done, without waiting (`publish_exports`)
        if let Err(error) = self.publish_exports(bus) {
            self.log
                .push(format!("memory export at frame end: {error}"));
        }
        if self.flush().is_ok() {
            self.gpu_timing
                .trace_frame_boundary(self.frames, self.submissions);
        }
        // At most one frame queued ahead of the screen: the GPU finishes the previous frame
        // before this thread takes the next one's commands. Frames queued deeper only add
        // latency ("buffer-stuffing", Android frame pacing guide; libretro's Hard GPU Sync
        // limits "how many frames ahead the cpu can calculate"). FREY_FRAMES_AHEAD_UNLIMITED=1
        // turns the limit off (the submission slots alone bound the queue then).
        if env_once!("FREY_FRAMES_AHEAD_UNLIMITED").is_none() {
            if let Some(previous) = self.previous_frame_submission {
                let before = std::mem::replace(
                    &mut self.wait_reason,
                    "previous frame (one frame ahead at most)",
                );
                while self
                    .in_flight
                    .front()
                    .is_some_and(|flight| flight.number <= previous)
                {
                    if let Err(error) = self.retire_oldest() {
                        self.log.push(format!("frame pacing wait: {error}"));
                        break;
                    }
                }
                self.wait_reason = before;
            }
            self.previous_frame_submission = self.submissions.checked_sub(1);
        }
        self.poll();
        self.write_back(bus);
        if debug().output_stats.contains(&self.frames) {
            self.log_output_stats();
        }
        // In order with the recording thread's commands: the capture holds what it records
        if let Some(renderdoc) = self.renderdoc {
            match self.capture {
                Capture::Asked => {
                    self.rec.host(move || renderdoc.start());
                    self.capture = Capture::Capturing;
                }
                Capture::Capturing => {
                    self.rec.host(move || renderdoc.end());
                    self.capture = Capture::Idle;
                }
                Capture::Idle => {}
            }
        }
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
    ) -> Result<(u32, bool, usize), String> {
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
        Ok((
            (start / crate::interpreter::ENTRY_WORDS) as u32,
            program.writes_depth,
            crate::interpreter::register_file(program.registers),
        ))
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
    ) -> Option<(crate::pipeline_pool::PipelineRef, [u32; 2])> {
        use crate::pipeline_pool::PipelineRef;
        let interpreter = self.interpreter?;
        let stages = interpreter_stages();
        if self.context.device.sampler_lod_bias_in_shader.is_some() {
            let samples = |key| {
                self.shaders
                    .get(&key)
                    .and_then(|shader| shader.as_ref().ok())
                    .is_some_and(|shader| shader.translated.texture_mask != 0)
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
                *self.interpreter_refusals.entry(reason).or_default() += 1;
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
            writes_depth: pixel.1,
            register_files: [vertex.2, pixel.2],
            show: show_for(pixel_hash),
        };
        let pipeline = match self.interpreter_pipelines.get(&state) {
            Some(PipelineRef::Pending(pending)) => match pending.try_get() {
                Some(Ok(made)) => {
                    self.interpreter_pipelines
                        .insert(state, PipelineRef::Ready(made));
                    PipelineRef::Ready(made)
                }
                Some(Err(reason)) => {
                    *self
                        .interpreter_refusals
                        .entry(format!("interpreter pipeline: {reason}"))
                        .or_default() += 1;
                    return None;
                }
                None => PipelineRef::Pending(pending.clone()),
            },
            Some(ready) => ready.clone(),
            None => {
                let (device, cache, layout) = (
                    self.context.vk().clone(),
                    self.pipeline_cache.cache,
                    self.pipeline_layout,
                );
                let depth_clamp = self.context.device.depth_clamp;
                let eds3 = self.context.device.eds3;
                let module = |key: u64| {
                    self.shaders
                        .get(&key)
                        .and_then(|s| s.as_ref().ok())
                        .and_then(|s| s.module.get_or_build().ok().map(|c| c.module))
                };
                let [vertex_file, pixel_file] = state.register_files;
                let pixel_module = if stages == "vs" {
                    module(key.pixel).unwrap_or(interpreter.pixel[pixel_file])
                } else if state.writes_depth {
                    interpreter.pixel_depth[pixel_file]
                } else {
                    interpreter.pixel[pixel_file]
                };
                let vertex_module = if stages == "ps" {
                    module(key.vertex).unwrap_or(interpreter.vertex[vertex_file])
                } else {
                    interpreter.vertex[vertex_file]
                };
                let spec_used = stages != "vs";
                let spec = state.show.map(|value| value as u32);
                let pending = self.pipeline_pool.make(
                    move || {
                        build_pipeline_spec(
                            &device,
                            cache,
                            layout,
                            state.key,
                            topology,
                            vertex_module,
                            pixel_module,
                            depth_clamp,
                            eds3,
                            spec_used.then_some(spec),
                        )
                    },
                    "interpreter".to_string(),
                );
                self.interpreter_pipelines
                    .insert(state, PipelineRef::Pending(pending.clone()));
                PipelineRef::Pending(pending)
            }
        };
        self.interpreter_draws += 1;
        Some((pipeline, [vertex.0, pixel.0]))
    }
    /// Measuring (env FREY_INTERPRETER_MEASURE=1): makes one interpreter pipeline per fixed
    /// state of the pipelines made (no pipeline cache: as on a first launch), timed
    pub(super) fn measure_interpreter(&self) -> String {
        let device = self.context.vk();
        let interpreter = match crate::interpreter::Interpreter::new(device) {
            Ok(interpreter) => interpreter,
            Err(reason) => return format!("\n  interpreter: {reason}"),
        };
        let mut states = HashMap::default();
        for key in self.pipelines.keys() {
            let state = (
                key.blend,
                key.color_mask,
                key.alpha_to_coverage,
                key.targets,
                key.formats,
                key.clip_disabled,
                key.topology,
                key.cull,
                key.depth,
            );
            states.entry(state).or_insert(*key);
        }
        let depth_clamp = self.context.device.depth_clamp;
        let eds3 = self.context.device.eds3;
        let make = |key: &PipelineKey,
                    cache: vk::PipelineCache,
                    extra: vk::PipelineCreateFlags,
                    base: vk::Pipeline| {
            let began = std::time::Instant::now();
            let made = build_pipeline_from(
                device,
                cache,
                self.pipeline_layout,
                *key,
                vk::PrimitiveTopology::from_raw(key.topology),
                interpreter.vertex[2],
                interpreter.pixel[2],
                depth_clamp,
                eds3,
                extra,
                base,
                None,
                None,
            );
            (began.elapsed().as_secs_f64() * 1e3, made.ok())
        };
        let destroy = |pipeline: Option<vk::Pipeline>| {
            if let Some(pipeline) = pipeline {
                // SAFETY: never bound
                unsafe { device.destroy_pipeline(pipeline, None) };
            }
        };
        let keys: Vec<PipelineKey> = states.values().copied().collect();
        let summary = |times: &[f64]| {
            let total: f64 = times.iter().sum();
            let mut sorted = times.to_vec();
            sorted.sort_by(|a, b| a.total_cmp(b));
            format!(
                "{} in {total:.0} ms (first {:.0}, median {:.0}, longest {:.0})",
                times.len(),
                times.first().copied().unwrap_or(0.0),
                sorted.get(sorted.len() / 2).copied().unwrap_or(0.0),
                sorted.last().copied().unwrap_or(0.0)
            )
        };
        let mut lines = Vec::new();
        // 1. One shared pipeline cache for all states
        // SAFETY: an empty cache, destroyed below
        let cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .unwrap_or(vk::PipelineCache::null());
        let times: Vec<f64> = keys
            .iter()
            .map(|key| {
                let (ms, p) = make(
                    key,
                    cache,
                    vk::PipelineCreateFlags::empty(),
                    vk::Pipeline::null(),
                );
                destroy(p);
                ms
            })
            .collect();
        lines.push(format!("shared cache: {}", summary(&times)));
        // SAFETY: no pipeline creation uses it any more
        unsafe { device.destroy_pipeline_cache(cache, None) };
        // 2. Derivatives of the first
        let (first_ms, base) = make(
            &keys[0],
            vk::PipelineCache::null(),
            vk::PipelineCreateFlags::ALLOW_DERIVATIVES,
            vk::Pipeline::null(),
        );
        let mut times = vec![first_ms];
        for key in &keys[1..] {
            let (ms, p) = make(
                key,
                vk::PipelineCache::null(),
                vk::PipelineCreateFlags::DERIVATIVE,
                base.unwrap_or(vk::Pipeline::null()),
            );
            destroy(p);
            times.push(ms);
        }
        destroy(base);
        lines.push(format!("derivatives: {}", summary(&times)));
        // 3. One field changed from a base, each against a shared cache holding the base
        // SAFETY: as above
        let cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .unwrap_or(vk::PipelineCache::null());
        let base_key = keys[0];
        let (base_ms, p) = make(
            &base_key,
            cache,
            vk::PipelineCreateFlags::empty(),
            vk::Pipeline::null(),
        );
        destroy(p);
        let (same_ms, p) = make(
            &base_key,
            cache,
            vk::PipelineCreateFlags::empty(),
            vk::Pipeline::null(),
        );
        destroy(p);
        let mut variants = vec![
            format!("base {base_ms:.0}"),
            format!("same again {same_ms:.0}"),
        ];
        let mut changed = |name: &str, key: PipelineKey| {
            let (ms, p) = make(
                &key,
                cache,
                vk::PipelineCreateFlags::empty(),
                vk::Pipeline::null(),
            );
            destroy(p);
            variants.push(format!("{name} {ms:.0}"));
        };
        changed(
            "cull",
            PipelineKey {
                cull: base_key.cull ^ 3,
                ..base_key
            },
        );
        changed(
            "depth",
            PipelineKey {
                depth: base_key.depth ^ 0x6,
                ..base_key
            },
        );
        changed(
            "topology",
            PipelineKey {
                topology: if base_key.topology == vk::PrimitiveTopology::TRIANGLE_LIST.as_raw() {
                    vk::PrimitiveTopology::TRIANGLE_STRIP.as_raw()
                } else {
                    vk::PrimitiveTopology::TRIANGLE_LIST.as_raw()
                },
                ..base_key
            },
        );
        let mut blend = base_key.blend;
        blend[0] = if blend[0] == 0 { 0x0001_0405 } else { 0 };
        changed("blend", PipelineKey { blend, ..base_key });
        changed(
            "color mask",
            PipelineKey {
                color_mask: base_key.color_mask ^ 0x8,
                ..base_key
            },
        );
        let mut formats = base_key.formats;
        formats[0] = if formats[0] == vk::Format::R8G8B8A8_UNORM {
            vk::Format::R16G16_SFLOAT
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        changed(
            "format",
            PipelineKey {
                formats,
                ..base_key
            },
        );
        // SAFETY: as above
        unsafe { device.destroy_pipeline_cache(cache, None) };
        lines.push(format!(
            "one field changed (ms, shared cache): {}",
            variants.join(", ")
        ));
        interpreter.destroy(device);
        format!(
            "\n  interpreter pipelines (one thread):\n    {}",
            lines.join("\n    ")
        )
    }
}

impl Renderer for VulkanRenderer {
    fn captures_extents(&self) -> bool {
        self.extents.is_some()
    }

    fn capture_extents_of_next_draw(&mut self) {
        if let Some(extents) = self.extents.as_mut() {
            extents.capture_next_draw();
        }
    }

    fn extents_event(&mut self, _bus: &mut dyn GpuBus, address: u32) {
        if let Some(extents) = self.extents.as_mut() {
            extents.event(address);
        }
    }

    fn write_extents(&mut self, bus: &mut dyn GpuBus) {
        if !self
            .extents
            .as_ref()
            .is_some_and(|extents| extents.has_events())
        {
            return;
        }
        // The captured positions and counters made visible to the host, then everything
        // submitted finished (the console's GPU waits here too, for the title's handler)
        self.end_pass(PassEnd::Submission);
        self.rec.commands(|device, command| {
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFORM_FEEDBACK_EXT)
                .src_access_mask(
                    vk::AccessFlags2::TRANSFORM_FEEDBACK_WRITE_EXT
                        | vk::AccessFlags2::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT,
                )
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            // SAFETY: outside any rendering pass, recording into the command buffer
            unsafe {
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().memory_barriers(&barrier),
                )
            };
        });
        if let Err(error) = self.finish_for("extents") {
            self.log.push(format!("extents: {error}"));
            if let Some(extents) = self.extents.as_mut() {
                extents.reset();
            }
            return;
        }
        let dump = frey_gpu::renderer::extents_dump(self.frames).then_some(self.frames);
        if let Some(extents) = self.extents.as_mut() {
            extents.write(bus, dump);
        }
    }

    fn materialize_gpu_read(&mut self, bus: &mut dyn GpuBus, physical: u32) {
        self.materialize_gpu_range(bus, physical & !0xFFF, 4096, true, true);
    }

    fn request_gpu_read(&mut self, bus: &mut dyn GpuBus, physical: u32) {
        self.materialize_gpu_range(bus, physical & !0xFFF, 4096, true, false);
    }

    fn idle(&mut self, bus: &mut dyn GpuBus) {
        // Exported memory goes to the GPU and into memory as soon as it is done, without
        // waiting here (`publish_exports`)
        if let Err(error) = self.publish_exports(bus) {
            self.log.push(format!("memory export at idle: {error}"));
        }
        let flush_samples =
            !self.slot.sample_events.is_empty() && occlusion_results() == OcclusionResults::Exact;
        let flush_writebacks = !self.writebacks_recorded.is_empty();
        if flush_samples || flush_writebacks {
            // The title may poll memory for these counts or write-backs and send nothing until
            // they arrive: their work goes to the GPU now
            if flush_samples && debug().sample_wait {
                if let Err(error) = self.finish_for("sample counts") {
                    self.log.push(format!("sample count finish: {error}"));
                }
            } else if let Err(error) = self.flush() {
                self.log.push(format!("idle results flush: {error}"));
            }
        }
        // Only requested copies may block. Poll speculative transfers and
        // occlusion results while still accepting new packets.
        self.wait_pending_writebacks();
        if !self.sample_writes.is_empty()
            || !self.delayed_samples.is_empty()
            || !self.writebacks_ready.is_empty()
        {
            self.write_back(bus);
        }
    }

    fn results_pending(&self) -> bool {
        if self.rec.failed() {
            return false;
        }
        // Memory exports and adaptive resolve write-backs sent ahead are read out when their
        // submission retires: the thread keeps looking (`poll`) while one is on the GPU, or a
        // CPU trap / draw reading them waits for it later. With previous occlusion results
        // nothing else kept it looking, and Fable II's export readers waited 10 s in a run
        // (402 waits; 1 with exact results)
        if !self.exports_pending.is_empty()
            || !self.exports_ready.is_empty()
            || !self.writebacks_ready.is_empty()
            || !self.writebacks_recorded.is_empty()
            || self
                .in_flight
                .iter()
                .any(|flight| !flight.writebacks.is_empty())
        {
            return true;
        }
        // Previous results: the title got its answers at the events, nothing is owed
        if occlusion_results() == OcclusionResults::Previous {
            return false;
        }
        !self.slot.sample_events.is_empty()
            || self
                .in_flight
                .iter()
                .any(|flight| !flight.slot.sample_events.is_empty())
    }

    fn sample_count(&mut self, bus: &mut dyn GpuBus, address: u32) -> bool {
        // An event with no draw since the previous event uses the same query prefix.
        // The next query begins at the next draw, with that draw's sample scale.
        self.close_query();
        self.sample_events += 1;
        self.sample_event_frames.insert(address, self.frames);
        self.slot
            .sample_events
            .push((address, self.slot.queries_ended, self.slot.fails_ended));
        if self.logging_samples() {
            eprintln!(
                "sample event frame {} {address:08X} window {:08X} scissor {:08X}-{:08X} draws {} closed {}",
                self.frames,
                bus.registers().get(reg::PA_SC_WINDOW_OFFSET),
                bus.registers().get(reg::PA_SC_WINDOW_SCISSOR_TL),
                bus.registers().get(reg::PA_SC_WINDOW_SCISSOR_BR),
                self.draws,
                self.slot.queries_ended
            );
        }
        self.counting_samples = true;
        if occlusion_results() == OcclusionResults::Previous {
            // The count this address got the last time, now: the title reads it at once (its
            // query loop never waits); this event's count is kept for the next time
            let (count, fail) = match self.previous_samples.get(&address) {
                Some(&counts) => counts,
                None => {
                    self.unknown_samples = self.unknown_samples.wrapping_add(UNKNOWN_SAMPLES_STEP);
                    (self.unknown_samples, 0)
                }
            };
            write_sample_counters(bus, address, count, fail);
            self.ignored_note(
                "occlusion query answered with its previous result (FREY_OCCLUSION=previous)",
            );
        }
        if self.slot.queries_ended + 1 >= SAMPLE_QUERIES {
            // The pool is full: the next recording opens a query of its own
            if let Err(error) = self.flush() {
                self.log.push(format!("sample count flush: {error}"));
            }
        }
        true
    }

    fn viz_query(&mut self, word: u32) {
        self.visibility_packet(word);
    }

    fn draw_viz(&mut self, bus: &mut dyn GpuBus, draw: &Draw, word: u32) -> Result<(), String> {
        self.prepare_visibility(word);
        let result = self.draw(bus, draw);
        self.visibility.predicate = None;
        result
    }

    fn draw(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        let began = crate::frame_costs::now_nanos();
        let result = self.draw_any(bus, draw);
        // A capture asked for belongs to this draw only: one that did not reach it (another
        // path, an error) leaves its event the whole surface, never the next draw captured
        if let Some(extents) = self.extents.as_mut() {
            extents.disarm();
        }
        self.busy_nanos += crate::frame_costs::now_nanos() - began;
        result
    }

    fn frame_end(&mut self, bus: &mut dyn GpuBus, front_buffer: u32) {
        let began = crate::frame_costs::now_nanos();
        // Captures no interrupt read this frame: finish in-flight GPU writes before reusing
        // the single-buffered positions/counters from offset 0 on the next frame.
        if self
            .extents
            .as_ref()
            .is_some_and(|extents| extents.has_captures())
        {
            let _ = self.finish_for("extents");
        }
        if let Some(extents) = self.extents.as_mut() {
            extents.reset();
        }
        self.visibility.reset();
        self.end_frame(bus, front_buffer);
        self.busy_nanos += crate::frame_costs::now_nanos() - began;
        // Pipelines the threads made since: the disk cache has them to save
        let (pipelines_made, pipeline_nanos) = self.pipeline_pool.counters();
        for _ in self.pipelines_seen..pipelines_made {
            self.pipeline_cache.note_created();
        }
        self.pipelines_seen = pipelines_made;
        let counters = crate::frame_costs::Counters {
            busy: self.busy_nanos,
            shader_nanos: self.shader_nanos.0,
            shaders: self.shaders.len() as u64,
            pipeline_nanos,
            pipelines: pipelines_made,
            texture_nanos: self.texture_upload_nanos,
            textures: self.upload_reasons.iter().sum(),
            outputs: self.outputs_made[0] + self.outputs_made[1],
            submissions: self.submissions,
            draws: self.draws,
            recording: self.rec.busy_nanos(),
            submission_waits: self.rec.submission_wait_nanos(),
            fence_waits: self.fence_wait_nanos,
            pipeline_waits: self.rec.pipeline_wait_nanos(),
            gpu_work: self.gpu_timing.completed().1 as u64,
        };
        self.frame_costs
            .frame_end(counters, self.frames, self.rec.presenting());
        // Published now and then: the session's report reads it without the processor's lock
        if self.frames % REPORT_PUBLISH_FRAMES == 0 {
            let began = std::time::Instant::now();
            crate::stall::publish_report(self.report());
            if env_once!("FREY_LONG_FRAME_LOG").is_some() {
                eprintln!(
                    "report published at frame {}: {:.2} ms",
                    self.frames,
                    began.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        // Screen extents so far, with the pass timing's window (the CLI prints no final report)
        if self.frames % crate::pass_timing::WINDOW_FRAMES == 0 {
            if let Some(e) = self.extents.as_ref() {
                eprintln!(
                    "screen extents at frame {}: draws captured {}, events written {}, of them whole surface {}; draws without room {}, captured without vertices {}",
                    self.frames, e.captured, e.written, e.whole, e.overflows, e.uncaptured
                );
            }
        }
        // FREY_PASS_TIMING: the device time by pass of the last window, then counted afresh
        if self.frames % crate::pass_timing::WINDOW_FRAMES == 0 {
            let window = std::mem::take(&mut self.pass_totals);
            let text = window.report(crate::pass_timing::WINDOW_FRAMES);
            if !text.is_empty() {
                let names = [
                    "hit",
                    "no entry",
                    "short",
                    "rewritten",
                    "cached",
                    "no version",
                    "no room",
                    "volatile",
                    "part",
                ];
                let mut words = String::new();
                for (why, row) in self.vertex_words_window.iter().enumerate() {
                    for (went, &count) in row.iter().enumerate().filter(|(_, c)| **c > 0) {
                        words += &format!(
                            " {}->{} {:.0}k",
                            names[why],
                            names[went],
                            count as f64 / crate::pass_timing::WINDOW_FRAMES as f64 / 1000.0
                        );
                    }
                }
                eprintln!(
                    "frame {}:{text}\n  vertex words copied a frame (why missed -> where):{words}; volatile words an earlier copy served {:.0}k",
                    self.frames,
                    self.volatile_reused_words as f64 / crate::pass_timing::WINDOW_FRAMES as f64 / 1000.0
                );
            }
            self.vertex_words_window = Default::default();
            self.volatile_reused_words = 0;
        }
    }
    fn request_capture(&mut self) -> bool {
        if self.renderdoc.is_none() {
            return false;
        }
        if self.capture == Capture::Idle {
            self.capture = Capture::Asked;
        }
        true
    }

    fn finish(&mut self) {
        let _ = self.finish();
    }

    fn latest_frame_into(&mut self, rgba: &mut Vec<u8>) -> Option<(u32, u32)> {
        let info = self.latest_frame_after(None, rgba)?;
        Some((info.width, info.height))
    }

    fn latest_frame_after(&mut self, after: Option<u64>, rgba: &mut Vec<u8>) -> Option<FrameInfo> {
        self.poll();
        let (buffer, readback) = self.shown.as_ref()?;
        let info = readback.info;
        if after.is_some_and(|after| info.sequence <= after) {
            return None;
        }
        let (width, height, format) = (info.width, info.height, readback.format);
        let mapped = buffer.mapped?;
        let size = (width * height * texel_bytes(format)) as usize;
        // SAFETY: the buffer holds the frame a finished submission copied there
        let texels = unsafe { std::slice::from_raw_parts(mapped, size) };
        rgba.clear();
        match format {
            vk::Format::R8G8B8A8_UNORM => rgba.extend_from_slice(texels),
            other => rgba.extend(rgba8(other, texels.to_vec(), 1.0)),
        }
        Some(info)
    }

    fn latest_frame(&mut self) -> Option<(u32, u32, Vec<u8>)> {
        self.poll();
        let mut rgba = Vec::new();
        let (width, height) = self.latest_frame_into(&mut rgba)?;
        Some((width, height, rgba))
    }

    fn capture(&mut self, address: u32) -> Option<(u32, u32, Vec<u8>)> {
        self.read_resolved(frey_gpu::bus::physical_address(address))
    }

    fn log_lines(&self) -> Vec<String> {
        let mut lines = self.log.clone();
        lines.extend(self.rec.take_notes());
        lines
    }

    fn resolved_images(&mut self) -> Vec<(u32, u32, u32, Vec<u8>)> {
        let mut addresses: Vec<u32> = self.resolved.keys().copied().collect();
        addresses.sort_unstable();
        if let Some(directory) = env_once!("FREY_DUMP_RESOLVES_RAW") {
            self.dump_resolves_raw(directory, &addresses);
        }
        addresses
            .into_iter()
            .filter_map(|address| {
                let (width, height, pixels) = self.read_resolved(address)?;
                Some((address, width, height, pixels))
            })
            .collect()
    }

    fn completed_work(&self) -> Option<RendererWork> {
        let (count, elapsed_ns, ..) = self.gpu_timing.completed();
        Some(RendererWork {
            device_elapsed_ns: (count != 0).then_some(elapsed_ns as u64),
            submission_wait_ns: self.rec.submission_wait_nanos(),
            fence_wait_ns: self.fence_wait_nanos,
        })
    }

    fn report(&self) -> String {
        let mut report = self.diagnostic_report();
        if self.visibility.references > 0 {
            report.push_str(&format!(
                "\n  visibility: {} references, {} conditional draws, {} batches, enabled {}\n",
                self.visibility.references, self.visibility.draws, self.visibility.batches,
                self.context.device.conditional_rendering.is_some()
            ));
        }
        report
    }
}
