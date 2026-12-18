// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! One colour or depth draw, as the sequence of stages that prepare and record it.
//!
//! `draw_color` retires finished GPU work and retries the draw when the upload buffer fills.
//! `draw_color_with` is the sequence. Each stage decides something the later stages use, and a
//! stage that drops the draw returns before anything is recorded.

use super::*;

impl VulkanRenderer {
    pub(super) fn draw_color(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        // Between passes, with draws recorded since the last submission and the GPU done with
        // everything sent: the commands go now. The GPU works through the frame as it is
        // recorded instead of idling until the frame's end, and a title waiting for a result
        // in the same frame (Fable II's render thread spins on occlusion results) waits for
        // less. A busy GPU gets nothing early: submissions follow the GPU's own pace
        // Between passes (or immediately when a guest CPU thread is blocked on a GPU readback),
        // retire finished submissions without waiting when exports, resolve write-backs, or
        // occlusion queries are pending. `poll` and `write_back` do not record Vulkan commands.
        let pending_results = !self.writebacks_ready.is_empty()
            || !self.sample_writes.is_empty()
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
        if EARLY_SUBMISSIONS.with(|on| *on)
            && self.pass.is_none()
            && self.draws.saturating_sub(self.draws_at_submit) >= EARLY_SUBMIT_DRAWS
            && self.gpu_idle()
        {
            self.early_submissions += 1;
            self.flush()?;
        }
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
    /// Asks for the draw to be prepared again when `submission` went to the GPU meanwhile:
    /// its constants, vertices and export records lie in that submission's upload buffer.
    /// A texture over a resolve's output submits to bring that output into memory.
    fn restart_if_submitted_since(&mut self, submission: u64) -> Result<(), String> {
        if self.submissions == submission {
            return Ok(());
        }
        self.restart_draw = true;
        Err(RESTART_DRAW.into())
    }

    pub(super) fn draw_color_with(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        index_list: &mut Vec<u32>,
        index_words: &mut Vec<u32>,
    ) -> Result<(), String> {
        let mut stages = DrawStages::start();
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
                return Ok(());
            }
        }
        // Debugging (env FREY_SKIP_T0_WIDTH=<w>): skip draws whose texture 0 has this width
        if let Some(width) = &debug().skip_t0_width {
            let words: [u32; 6] =
                std::array::from_fn(|i| bus.registers().get(reg::FETCH_CONSTANTS + i as u32));
            if FetchConstant::decode(&words).width.to_string() == *width {
                return Ok(());
            }
        }
        // A draw's uploads must land in one submission (their offsets are recorded); so must
        // the query its pass may open
        if self.slot.upload.used() > UPLOAD_BYTES / 2
            || ((self.counting_samples || self.visibility.measuring())
                && (self.slot.queries_ended + 1 >= SAMPLE_QUERIES
                    || self.slot.fails_ended >= SAMPLE_QUERIES))
        {
            self.flush()?;
        }
        let DrawControl {
            target_key,
            scale,
            sample_scale,
            depth_offset,
            depth_bias_slope,
            clip_cntl,
            clip_disabled,
            color_control,
            alpha_to_coverage,
            alpha_function,
        } = self.prepare_draw_control(bus, draw)?;
        stages.mark(DrawStage::TargetsAndControl);
        let DrawShaders {
            vertex,
            pixel,
            tessellated,
            exporting,
            null_pixel,
        } = self.prepare_draw_shaders(bus, draw, &mut stages, clip_disabled, alpha_to_coverage)?;
        self.synchronize_draw_exports(bus, draw, (vertex, pixel), exporting, &mut stages)?;
        let uploads_begin = self.submissions;
        self.note_draw_shaders(bus, draw, pixel);
        stages.mark(DrawStage::BeforeIndices);
        let PreparedList {
            topology,
            maximum: maximum_index,
            lowest: lowest_index,
            range: cached_indices,
        } = self.prepared_indices(bus, draw, exporting, tessellated, index_words, index_list)?;
        stages.mark(DrawStage::Indices);
        let indices: &Vec<u32> = index_list;
        let Some(DrawRasterPlan {
            rectangles,
            topology,
            key,
            raster,
            blend_state,
            depth_clamp_draw,
            eds3,
            scissor,
            empty_scissor,
            position_cull_late,
            keys,
            color_mask,
            log_pixel_key,
            log_draw_index,
        }) = self.prepare_draw_raster(
            bus,
            draw,
            indices,
            cached_indices,
            DrawKeyInputs {
                topology,
                color_control,
                target_key,
                scale,
                sample_scale,
                clip_cntl,
                clip_disabled,
                vertex,
                pixel,
                alpha_to_coverage,
                tessellated,
                exporting,
            },
        )?
        else {
            return Ok(());
        };
        stages.mark(DrawStage::PipelineKey);
        let (pipeline, programs) = self.lookup_draw_pipeline(
            bus,
            draw,
            PipelineLookupInputs {
                key,
                topology,
                null_pixel,
                raster_depth: raster.depth,
                log_pixel_key,
                log_draw_index,
            },
        )?;
        stages.mark(DrawStage::PipelineLookup);
        let (vertex_constants_offset, pixel_constants_offset) =
            self.bind_draw_constants(bus, vertex, pixel, programs, alpha_function)?;
        stages.mark(DrawStage::Constants);
        let PreparedVertices {
            indices,
            slots,
            slots_in_cache,
            index_buffer,
            index_type,
            draw_indices,
            index_count,
            memexport_region,
        } = self.prepare_draw_vertices(
            bus,
            draw,
            VertexUploadInputs {
                indices,
                cached_indices,
                vertex,
                pixel,
                maximum_index,
                lowest_index,
                tessellated,
                rectangles,
                scissor,
            },
        )?;
        stages.mark(DrawStage::VertexBuffers);
        let Some(set) = self.bind_draw_textures(bus, draw, &key, target_key, empty_scissor, exporting)?
        else {
            return Ok(());
        };
        self.restart_if_submitted_since(uploads_begin)?;
        stages.mark(DrawStage::Textures);
        let (transform, viewport, vport_snap, round_mode) = Self::transform(
            bus,
            target_key.pitch as f32,
            TARGET_HEIGHT as f32,
            scale as f32,
            target_key.samples,
        );
        let buffer_set = self.buffer_set()?;
        let stencil = [reg::RB_STENCILREFMASK, reg::RB_STENCILREFMASK_BF]
            .map(|register| bus.registers().get(register));
        stages.mark(DrawStage::Viewport);
        let Some(pass) = self.prepare_draw_pass(
            bus,
            draw,
            DrawPassInputs {
                keys,
                tessellated,
                target_key,
                scissor,
                scale,
                pixel,
                color_mask,
                transform: &transform,
                slots: &slots,
                depth_offset,
                vport_snap: &vport_snap,
                slots_in_cache,
                programs,
                round_mode,
            },
        )?
        else {
            return Ok(());
        };
        stages.mark(DrawStage::PassAndTargets);
        if self.record_color_draw(
            bus,
            draw,
            ColorDrawRecord {
                pass,
                vertices: RecordedVertices {
                    indices: &indices,
                    index_buffer,
                    index_type,
                    draw_indices,
                    index_count,
                    memexport_region,
                },
                binding: DrawBinding {
                    viewport,
                    stencil,
                    set,
                    buffer_set,
                    vertex_constants_offset,
                    pixel_constants_offset,
                },
                state: ColorDrawState {
                    pipeline,
                    key,
                    raster,
                    scissor,
                    depth_bias_slope,
                    blend_state,
                    eds3,
                    alpha_to_coverage,
                    depth_clamp_draw,
                },
                tessellated,
                sample_scale,
                position_cull_late,
                scale,
                target_key,
            },
        )? {
            stages.mark(DrawStage::Recording);
            stages.add_to(&mut self.draw_stage_nanos, &mut self.draws_staged);
        }
        Ok(())
    }
}
