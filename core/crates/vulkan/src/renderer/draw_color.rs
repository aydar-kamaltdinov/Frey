// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! One colour or depth draw, as the sequence of stages that prepare and record it.
//!
//! `draw_color` retires finished GPU work and retries the draw when the upload buffer fills.
//! Each attempt keeps the same control state, shaders and index list through recording.
//! Late culling may still open a pass to apply clears and begin a query.

use super::*;

impl VulkanRenderer {
    pub(super) fn draw_color(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        self.retire_draw_results(bus);
        self.submit_if_idle()?;
        // Index lists reused from draw to draw (no allocation per draw)
        let (mut indices, mut words) = (
            std::mem::take(&mut self.index_list),
            std::mem::take(&mut self.index_words),
        );
        // Prepared again from the start when its uploads went to the GPU midway: the next try
        // begins in an empty buffer
        let mut result = Ok(());
        for _ in 0..DRAW_ATTEMPTS {
            self.preparing_draw = true;
            result = self.draw_color_with(bus, draw, &mut indices, &mut words);
            self.preparing_draw = false;
            if !std::mem::take(&mut self.restart_draw) {
                break;
            }
            self.draws_restarted += 1;
        }
        (self.index_list, self.index_words) = (indices, words);
        result
    }

    /// Retire pending results between passes or when a guest CPU read is blocked.
    fn retire_draw_results(&mut self, bus: &mut dyn GpuBus) {
        // A retired copy no longer has a flight carrying readback_requested.
        // Its CPU reader need not wait for the current render pass to end.
        if !self.writebacks_ready.is_empty() {
            return self.write_back(bus);
        }
        let pending_results = !self.sample_writes.is_empty()
            || self
                .exports_pending
                .first()
                .is_some_and(|record| record.submission < self.submissions)
            || self.in_flight.iter().any(|flight| {
                !flight.writebacks.is_empty() || !flight.slot.sample_events.is_empty()
            });
        if pending_results
            && (self.pass.is_none()
                || self
                    .in_flight
                    .iter()
                    .any(|flight| flight.readback_requested)
                || bus.has_gpu_read_requests())
        {
            self.poll();
            if !self.sample_writes.is_empty() || !self.writebacks_ready.is_empty() {
                self.write_back(bus);
            }
        }
    }

    /// Keep an idle GPU working between passes without flushing a busy one.
    fn submit_if_idle(&mut self) -> Result<(), String> {
        if EARLY_SUBMISSIONS.with(|on| *on)
            && self.pass.is_none()
            && self.draws.saturating_sub(self.draws_at_submit) >= EARLY_SUBMIT_DRAWS
            && self.gpu_idle()
        {
            self.early_submissions += 1;
            self.flush()?;
        }
        Ok(())
    }

    /// Asks for the draw to be prepared again when `submission` went to the GPU meanwhile:
    /// its constants, vertices and export records lie in that submission's upload buffer.
    /// A texture over a resolve's output submits to bring that output into memory.
    pub(super) fn restart_if_submitted_since(&mut self, submission: u64) -> Result<(), String> {
        if self.submissions == submission {
            return Ok(());
        }
        self.restart_draw = true;
        Err(RESTART_DRAW.into())
    }

    fn skip_debug_draw(&self, bus: &mut dyn GpuBus, draw: &Draw) -> bool {
        if !self.skip_shaders.is_empty() {
            let (vertex, pixel) = (
                format!("{:016x}", draw.vertex_hash),
                format!("{:016x}", draw.pixel_hash),
            );
            if self
                .skip_shaders
                .iter()
                .any(|prefix| vertex.starts_with(prefix) || pixel.starts_with(prefix))
            {
                return true;
            }
        }
        // Debugging (env FREY_SKIP_T0_WIDTH=<w>): skip draws whose texture 0 has this width
        debug().skip_t0_width.as_ref().is_some_and(|width| {
            let words =
                std::array::from_fn(|i| bus.registers().get(reg::FETCH_CONSTANTS + i as u32));
            FetchConstant::decode(&words).width.to_string() == *width
        })
    }

    fn ensure_draw_capacity(&mut self) -> Result<(), String> {
        // A draw's uploads must land in one submission (their offsets are recorded); so must
        // the query its pass may open
        if self.slot.upload.used() > UPLOAD_BYTES / 2
            || ((self.counting_samples || self.visibility.measuring())
                && (self.slot.queries_ended + 1 >= SAMPLE_QUERIES
                    || self.slot.fails_ended >= SAMPLE_QUERIES))
        {
            self.flush()?;
        }
        Ok(())
    }

    fn draw_color_with(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        index_list: &mut Vec<u32>,
        index_words: &mut Vec<u32>,
    ) -> Result<(), String> {
        let mut stages = DrawStages::start();
        if self.skip_debug_draw(bus, draw) {
            return Ok(());
        }
        if self.copy_instead_of_draw(bus, draw)? {
            return Ok(());
        }
        self.ensure_draw_capacity()?;
        let control = self.prepare_draw_control(bus, draw)?;
        stages.mark(DrawStage::TargetsAndControl);
        let shaders = self.prepare_draw_shaders(
            bus,
            draw,
            &mut stages,
            control.clip_disabled,
            control.alpha_to_coverage,
        )?;
        let (vertex, pixel) = (shaders.vertex.key, shaders.pixel.key);
        let exporting = shaders.exporting();
        self.synchronize_draw_exports(bus, draw, (vertex, pixel), exporting, &mut stages)?;
        // A resolve does not change RAM versions until read back. Settle it
        // before consulting caches or taking offsets in the current submission.
        if draw.source_select() == SOURCE_DMA {
            let dma = crate::geometry::DmaIndices::from_draw(draw);
            self.prepare_ram_access(bus, dma.start, dma.bytes)?;
        }
        let uploads_begin = self.submissions;
        self.note_draw_shaders(bus, draw, pixel);
        stages.mark(DrawStage::BeforeIndices);
        let list = self.prepared_indices(
            bus,
            draw,
            exporting,
            shaders.vertex.tessellated,
            index_words,
            index_list,
        )?;
        stages.mark(DrawStage::Indices);

        let setup = DrawSetup {
            control,
            shaders,
            list,
            indices: index_list,
        };
        let Some(plan) = self.prepare_draw_raster(bus, draw, &setup)? else {
            return Ok(());
        };
        stages.mark(DrawStage::PipelineKey);
        let (pipeline, programs) =
            self.lookup_draw_pipeline(bus, draw, &plan, setup.shaders.null_pixel)?;
        stages.mark(DrawStage::PipelineLookup);
        let (vertex_constants_offset, pixel_constants_offset) =
            self.bind_draw_constants(bus, vertex, pixel, programs, setup.control.alpha_function)?;
        stages.mark(DrawStage::Constants);
        let vertices = self.prepare_draw_vertices(bus, draw, &setup, &plan)?;
        stages.mark(DrawStage::VertexBuffers);
        let Some(set) = self.bind_draw_textures(
            bus,
            draw,
            &plan.pipeline.key,
            [
                setup.shaders.pixel.idle_textures,
                setup.shaders.vertex.idle_textures,
            ],
            setup.control.target_key,
            plan.empty_scissor,
            exporting,
        )?
        else {
            return Ok(());
        };
        self.restart_if_submitted_since(uploads_begin)?;
        stages.mark(DrawStage::Textures);
        let buffer_set = self.buffer_set()?;
        let stencil = [reg::RB_STENCILREFMASK, reg::RB_STENCILREFMASK_BF]
            .map(|register| bus.registers().get(register));
        stages.mark(DrawStage::Viewport);
        let Some(pass) = self.prepare_draw_pass(bus, draw, &setup, &plan, &vertices, programs)?
        else {
            return Ok(());
        };
        stages.mark(DrawStage::PassAndTargets);

        let record = ColorDrawRecord {
            pass,
            pipeline,
            vertices,
            stencil,
            set,
            buffer_set,
            vertex_constants_offset,
            pixel_constants_offset,
        };
        if self.record_color_draw(bus, draw, &setup, &plan, record)? {
            stages.mark(DrawStage::Recording);
            stages.add_to(&mut self.draw_stage_nanos, &mut self.draws_staged);
        }
        Ok(())
    }
}

impl DrawShaders {
    pub(super) fn exporting(&self) -> bool {
        self.vertex.export_records != 0 || self.pixel.export_records != 0
    }
}
