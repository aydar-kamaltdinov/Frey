// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The `Renderer` entry points: draw dispatch, frame end and capture.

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
    /// The texture decoder builds one compute pipeline outside the graphics pool.
    pub(super) fn cache_pipeline_count(&self, graphics: u64) -> u64 {
        graphics + u64::from(self.texture_decoder.is_some())
    }
    /// `Renderer::frame_end` without its time accounting
    pub(super) fn end_frame(&mut self, bus: &mut dyn GpuBus, front_buffer: u32) {
        self.frames += 1;
        self.update_presenter();
        self.log_front_buffer(front_buffer);
        if !self.present_front_buffer(bus, front_buffer) && !crate::present::active() {
            self.copy_front_buffer(bus, front_buffer);
        }
        // Exported memory into memory once done, without waiting (`publish_exports`)
        if let Err(error) = self.publish_exports(bus) {
            return self
                .rec
                .fail_readback(format!("memory export at frame end: {error}"));
        }
        if let Err(error) = self.flush() {
            return self.rec.fail_readback(format!("frame submission: {error}"));
        }
        self.gpu_timing
            .trace_frame_boundary(self.frames, self.submissions);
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
}

impl Renderer for VulkanRenderer {
    fn on_failure(&mut self, handler: frey_gpu::renderer::FailureHandler) {
        self.rec.on_failure(handler);
    }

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
        self.cpu_reads
            .asked(physical & !0xFFF, writeback::ReadSource::Immediate);
        self.materialize_gpu_range(bus, physical & !0xFFF, 4096, true);
        self.cpu_reads.answered(bus);
    }

    fn request_gpu_read(&mut self, bus: &mut dyn GpuBus, physical: u32) {
        self.cpu_reads
            .asked(physical & !0xFFF, writeback::ReadSource::Queued);
        self.materialize_gpu_range(bus, physical & !0xFFF, 4096, false);
        self.cpu_reads.answered(bus);
    }

    fn caches_invalidated(&mut self, physical: u32, bytes: u32) {
        self.texture_flushes.flush_range(physical, bytes);
    }

    fn texture_cache_invalidated(&mut self) {
        self.texture_flushes.flush_all();
    }

    fn forget_texture_flushes(&mut self) {
        self.texture_flushes.forget();
    }

    fn idle(&mut self, bus: &mut dyn GpuBus) {
        if self.rec.failed() {
            return;
        }
        // Exported memory goes to the GPU and into memory as soon as it is done, without
        // waiting here (`publish_exports`)
        if let Err(error) = self.publish_exports(bus) {
            return self
                .rec
                .fail_readback(format!("memory export at idle: {error}"));
        }
        let flush_samples =
            !self.slot.sample_events.is_empty() && occlusion_results() == OcclusionResults::Exact;
        let flush_writebacks = !self.writebacks_recorded.is_empty();
        if flush_samples || flush_writebacks {
            // The title may poll memory for these counts or write-backs and send nothing until
            // they arrive: their work goes to the GPU now
            let result = if flush_samples && debug().sample_wait {
                self.finish_for("sample counts")
            } else {
                self.flush()
            };
            if let Err(error) = result {
                return self
                    .rec
                    .fail_readback(format!("idle results submission: {error}"));
            }
        }
        // Only requested copies may block. Poll other transfers and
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
        // Memory exports and resolve write-backs sent ahead are read out when their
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

    fn arm_result_wake(&mut self) -> bool {
        self.watch_front_submission()
    }

    fn exports_recorded(&self) -> u64 {
        // Records move to exports_ready on retirement, before complete_work puts
        // them in RAM. Keep the ticket across both transitions.
        self.exports_pending
            .last()
            .map_or(self.last_export, |export| export.submission + 1)
    }

    fn work_recorded(&self) -> u64 {
        if !self.slot.sample_events.is_empty() || !self.writebacks_recorded.is_empty() {
            self.submissions + 1
        } else {
            self.last_guest_write.max(self.exports_recorded())
        }
    }

    fn complete_work(&mut self, bus: &mut dyn GpuBus) -> u64 {
        use frey_gpu::renderer::FAILED_TICKET;
        if self.rec.failed() {
            return FAILED_TICKET;
        }
        if let Err(error) = self.poll_ready() {
            self.rec
                .fail_readback(format!("retiring a guest fence: {error}"));
            return FAILED_TICKET;
        }
        if self.apply_ready_exports(bus).is_err() {
            return FAILED_TICKET;
        }
        if !self.sample_writes.is_empty() || !self.writebacks_ready.is_empty() {
            self.write_back(bus);
        }
        if self.rec.failed() {
            FAILED_TICKET
        } else {
            self.completed_submissions()
        }
    }

    fn submit_work(&mut self, ticket: u64, now: bool) {
        if ticket <= self.submissions || !(now || self.gpu_idle()) {
            return;
        }
        if let Err(error) = self.flush() {
            self.rec
                .fail_readback(format!("submission for a fence: {error}"));
        }
    }

    fn finish_work(&mut self, ticket: u64) {
        if let Err(error) = self.finish_submissions(ticket) {
            self.rec
                .fail_readback(format!("waiting for guest memory: {error}"));
        }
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
                self.rec
                    .fail_readback(format!("sample count flush: {error}"));
            }
        }
        true
    }

    fn sample_ticket(&self) -> u64 {
        match occlusion_results() {
            OcclusionResults::Exact => self.work_recorded(),
            OcclusionResults::Previous => 0, // Already answered by sample_count.
        }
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
        let (pipelines_made, pipeline_nanos) = self.pipeline_pool.counters();
        let completed = self.cache_pipeline_count(pipelines_made);
        self.pipeline_cache
            .save(&self.context.device, completed, false);
        self.busy_nanos += crate::frame_costs::now_nanos() - began;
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
        report.push_str(&format!("\n  {}\n", self.texture_flushes.report()));
        if self.visibility.references > 0 {
            report.push_str(&format!(
                "\n  visibility: {} references, {} conditional draws, {} batches, enabled {}\n",
                self.visibility.references,
                self.visibility.draws,
                self.visibility.batches,
                self.context.device.conditional_rendering.is_some()
            ));
        }
        report
    }
}
