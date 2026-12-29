// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The recording stage of one colour or depth draw: the pass, the draw command, and the
//! notes taken before the next command.

use super::*;

/// A second draw with the opposite depth test would also repeat shader memory writes.
fn can_repeat_for_depth_fails(
    color_mask: u32,
    depth: u32,
    memexport_region: Option<(u64, usize)>,
) -> bool {
    memexport_region.is_none()
        && color_mask == 0
        && depth & (DEPTH_ENABLE | DEPTH_WRITE | STENCIL_ENABLE) == DEPTH_ENABLE
}

impl VulkanRenderer {
    #[cold]
    fn log_tall_pass(&self, bus: &mut dyn GpuBus, pass: &DrawPass, viewport: vk::Viewport) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        let Some(limit) = env_once!("FREY_TALL_PASS_LOG").and_then(|v| v.parse::<u32>().ok())
        else {
            return;
        };
        if LOGGED.fetch_add(1, Ordering::Relaxed) >= limit {
            return;
        }
        let r = bus.registers();
        eprintln!(
            "tall pass: frame {} draw {} area {}x{} bottom {} targets {:?} depth base {} | window scissor TL {:08X} BR {:08X} offset {:08X} | screen scissor TL {:08X} BR {:08X} | viewport y {} h {} | VTE {:08X} clip {:08X} surface {:08X}",
            self.frames, self.draws, pass.area_width, pass.area_height, pass.bottom,
            pass.bound.iter().flatten().map(|t| (t.base, t.pitch, t.format)).collect::<Vec<_>>(),
            pass.pass_key.1,
            r.get(reg::PA_SC_WINDOW_SCISSOR_TL), r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
            r.get(reg::PA_SC_WINDOW_OFFSET),
            r.get(reg::PA_SC_SCREEN_SCISSOR_TL), r.get(reg::PA_SC_SCREEN_SCISSOR_BR),
            viewport.y, viewport.height,
            r.get(reg::PA_CL_VTE_CNTL), r.get(reg::PA_CL_CLIP_CNTL), r.get(reg::RB_SURFACE_INFO),
        );
    }

    /// Preparation has already ended any incompatible pass and closed its query.
    fn open_draw_pass(
        &mut self,
        bus: &mut dyn GpuBus,
        pass: &DrawPass,
        viewport: vk::Viewport,
        tessellated: bool,
    ) {
        if self.pass.is_some() {
            debug_assert!(self.open_pass_is(pass.pass_key, pass.depth_key, pass.gamma));
            return;
        }
        if pass.area_height > TALL_PASS_ROWS {
            self.log_tall_pass(bus, pass, viewport);
        }
        let DrawPass {
            pass_key,
            depth_key,
            gamma,
            area_width,
            area_height,
            bottom,
            bound,
            depth_view,
            color_views,
            attachment_count,
            ..
        } = *pass;
        // Within every attachment: a second target of half the pitch (Fable II, 640
        // beside 1280) made the area larger than it
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: area_width,
                height: area_height,
            },
        };
        let mut dependencies = [None; MAX_TARGETS + 1];
        let mut clears = Vec::new();
        let mut color_clears = [None; MAX_TARGETS];
        for (slot, target) in bound.iter().flatten().enumerate() {
            color_clears[slot] = attachment_clear::take_load_clear(
                &mut self.pending_clears,
                area,
                &mut clears,
                |c| {
                    (c.key == *target)
                        .then(|| (c.rect, c.attachment(slot as u32, gamma.contains(slot))))
                },
            );
            let image = self.targets.get_mut(target).expect("bound");
            dependencies[slot] = image.rendering_access(color_clears[slot].is_none());
        }
        let depth_clear = attachment_clear::take_load_clear(
            &mut self.pending_depth_clears,
            area,
            &mut clears,
            |c| (c.key == depth_key).then(|| (c.rect, c.attachment())),
        );
        // All slots with unused attachments (null views past the targets), so every
        // pipeline fits every pass (`Eds3Caps::color_slots`)
        let (colors, count) = (
            color_views,
            self.context
                .device
                .eds3
                .color_slots(attachment_count as u32),
        );
        if depth_view != vk::ImageView::null() {
            dependencies[MAX_TARGETS] = self
                .depth_targets
                .get_mut(&depth_key)
                .expect("bound")
                .rendering_access(depth_clear.is_none());
        }
        self.mark(|| {
            format!(
                "draw pass {}x{} targets {:?} depth {}",
                area.extent.width,
                area.extent.height,
                bound
                    .iter()
                    .flatten()
                    .map(|t| (t.pitch, t.format))
                    .collect::<Vec<_>>(),
                if depth_view == vk::ImageView::null() {
                    "-".to_string()
                } else {
                    format!("{}", pass_key.1)
                }
            )
        });
        self.rec.clear_in_pass(move |device, command| {
            attachment_sync::record(device, command, &dependencies);
            begin_target_pass(
                device,
                command,
                area,
                &colors[..count],
                &color_clears[..count],
                depth_view,
                depth_clear,
            );
            for (attachment, rectangle) in clears {
                // SAFETY: inside the pass just begun, the rectangle within its area
                unsafe { device.cmd_clear_attachments(command, &[attachment], &[rectangle]) };
            }
        });
        self.passes_reopened += (self.last_pass == Some(pass_key)) as u64;
        self.last_pass = Some(pass_key);
        if let Some((key, reason)) = self.last_pass_end.take() {
            if key == pass_key {
                self.passes_resumed[reason as usize] += 1;
            }
        }
        self.pass = Some(pass_key);
        self.pass_depth = depth_key;
        self.pass_gamma = gamma;
        self.pass_tessellated = tessellated;
        self.pass_height = area_height;
        self.pass_target_drawn = [None; MAX_TARGETS];
        self.pass_seed = Some((bus.registers().get(reg::PA_SC_WINDOW_OFFSET), bottom));
        *self.area_heights.entry(area_height).or_default() += 1;
        self.passes_begun[0] += 1;
    }

    /// Positions an `EVENT_WRITE_EXT` will read back. A tessellated draw covers the whole
    /// screen. Any other draw is captured with the window the vertex shader moved it by and
    /// the target's scale. `None` when extents are not being collected.
    fn capture_draw_extents(
        &mut self,
        bus: &mut dyn GpuBus,
        tessellated: bool,
        index_count: u32,
        viewport: vk::Viewport,
        scale: u32,
    ) -> Option<crate::extents::CaptureOp> {
        match self.extents.as_mut() {
            Some(extents) if tessellated => {
                extents.mark_whole();
                None
            }
            Some(extents) => {
                let r = bus.registers();
                let window = if r.get(reg::PA_SU_SC_MODE_CNTL) & VTX_WINDOW_OFFSET_ENABLE != 0 {
                    window_offset(r.get(reg::PA_SC_WINDOW_OFFSET))
                } else {
                    (0, 0)
                };
                extents.capture(index_count, viewport, window, scale)
            }
            None => None,
        }
    }

    /// The rows a draw can write: down to its scissor's bottom inside the pass, in the targets
    /// its colour mask writes. A target's `drawn_height` grows by its draws only (not by the
    /// passes it is bound in), so a later whole clear of a target drawn only in its top rows,
    /// or never, can still be skipped or done inside the open pass (`clear_whole`) rather than
    /// as a clear of its own between passes.
    fn note_drawn_rows(
        &mut self,
        bus: &mut dyn GpuBus,
        bottom: u32,
        bound: &[Option<TargetKey>; MAX_TARGETS],
    ) {
        if self.depth_only {
            return;
        }
        let write_mask = bus.registers().get(reg::RB_COLOR_MASK);
        let written_rows = bottom.min(self.pass_height);
        for (i, target) in bound.iter().enumerate() {
            let Some(target_key) = target else { continue };
            if (write_mask >> (4 * i)) & 0xF == 0 {
                continue;
            }
            let set_float10 = (self.control.float10_targets >> i) & 1 != 0;
            let clear_float10 = !set_float10 && (self.control.unorm_targets >> i) & 1 != 0;
            if let Some((cached_rows, cached_float10)) = self.pass_target_drawn[i] {
                let next_float10 = if set_float10 {
                    true
                } else if clear_float10 {
                    false
                } else {
                    cached_float10
                };
                if written_rows <= cached_rows && next_float10 == cached_float10 {
                    continue;
                }
            }
            if let Some(entry) = self.targets.get_mut(target_key) {
                entry.drawn_height = entry.drawn_height.max(written_rows);
                if set_float10 {
                    entry.has_float10 = true;
                } else if clear_float10 {
                    entry.has_float10 = false;
                }
                self.pass_target_drawn[i] = Some((entry.drawn_height, entry.has_float10));
            }
        }
    }

    /// Begins the pass when this draw cannot stay in the open one, records the draw, and
    /// keeps the bookkeeping that has to happen before the next command.
    ///
    /// `Ok(false)` drops the draw after the pass is ready: every triangle was outside the
    /// scissor, and that draw is left out of the stage times.
    pub(super) fn record_color_draw(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        setup: &DrawSetup<'_>,
        plan: &DrawRasterPlan,
        record: ColorDrawRecord<'_>,
    ) -> Result<bool, String> {
        let DrawControl {
            target_key,
            scale,
            sample_scale,
            depth_bias_slope,
            alpha_to_coverage,
            ..
        } = setup.control;
        let tessellated = setup.shaders.vertex.tessellated;
        let viewport = plan.projection.viewport;
        let RasterPipeline {
            key,
            raster,
            blend_state,
            eds3,
            depth_clamp_draw,
            ..
        } = plan.pipeline;
        let scissor = plan.scissor;
        let ColorDrawRecord {
            pass,
            pipeline,
            vertices,
            stencil,
            set,
            buffer_set,
            vertex_constants_offset,
            pixel_constants_offset,
        } = record;
        let PreparedVertices {
            indices,
            index_buffer,
            index_type,
            draw_indices,
            index_count,
            memexport_region,
            ..
        } = vertices;
        // Recorded on the recording thread, with resources that live until the submission ends
        self.open_draw_pass(bus, &pass, viewport, tessellated);
        self.note_drawn_rows(bus, pass.bottom, &pass.bound);
        if self.counting_samples || self.visibility.measuring() {
            self.begin_sample_query(sample_scale);
        }
        if let Some(blocked) = plan.position_cull_late {
            self.position_culled[1][0] += 1;
            self.position_culled[1][1] += u64::from(draw.count());
            blocked.count(&mut self.position_early_blocked);
            return Ok(false);
        }
        // Without BACKFACE_ENABLE back faces take the front face's state (`stencil_states`)
        let back = if raster.depth & STENCIL_BACKFACE != 0 {
            stencil[1]
        } else {
            stencil[0]
        };
        let capture = self.capture_draw_extents(bus, tessellated, index_count, viewport, scale);
        let predicate = match (self.visibility.predicate, &self.visibility.buffer) {
            (Some(offset), Some(buffer)) if capture.is_none() && memexport_region.is_none() => {
                self.visibility.draws += 1;
                Some((buffer.buffer, offset))
            }
            _ => None,
        };
        self.rec.draw(crate::recorder::DrawOp {
            predicate,
            pipeline,
            layout: self.pipeline_layout,
            buffers: (
                buffer_set,
                vertex_constants_offset as u32,
                pixel_constants_offset as u32,
            ),
            textures: set,
            textures_index: shader::TEXTURE_SET,
            push: pass.push,
            viewport,
            scissor,
            stencil: [stencil[0], back],
            depth_bias_slope,
            blend_constants: std::array::from_fn(|i| {
                f32::from_bits(bus.registers().get(reg::RB_BLEND_RED + i as u32))
            }),
            raster: crate::dynamic_state::enabled().then_some(raster),
            blend: eds3.blend.then_some(blend_state),
            alpha_to_coverage: eds3.alpha_to_coverage.then_some(alpha_to_coverage),
            depth_clamp: eds3.depth_clamp.then_some(depth_clamp_draw),
            has_colour: key.targets > 0,
            index_buffer,
            index_type,
            indices: draw_indices,
            capture,
        });
        // Debugging (env FREY_LOG_SAMPLES): the occlusion query each counted draw lands in
        if self.logging_samples() && self.slot.open_query_scale.is_some() {
            eprintln!(
                "sample draw {} frame {} query {} first index {} count {} vs {:016x} ps {:016x} scissor {:?}",
                self.draws,
                self.frames,
                self.slot.queries_ended,
                indices.first().copied().unwrap_or(0),
                index_count,
                draw.vertex_hash,
                draw.pixel_hash,
                scissor
            );
        }
        if self.counting_samples
            // FREY_OCCLUSION_DEPTH_FAILS=0: no depth-fail draws (the counters as before: all
            // samples passed), to measure what they cost the GPU
            && env_once!("FREY_OCCLUSION_DEPTH_FAILS").is_none_or(|v| v != "0")
            && crate::dynamic_state::enabled()
            && can_repeat_for_depth_fails(blend_state.color_mask, raster.depth, memexport_region)
        {
            self.measure_depth_fails(raster.depth, draw_indices, sample_scale);
        }
        // Register the current slot’s exports before a diagnostic can submit it.
        if let Some((offset, bytes)) = memexport_region {
            // Only ordinary vertex shaders start with the list index in R0.x.
            let indices = if setup.shaders.vertex.export_records != 0
                && self.control.patch == 0
                && !plan.rectangles
            {
                setup.list.maximum.map(|high| (setup.list.lowest, high))
            } else {
                None
            };
            self.record_exports(&setup.shaders, offset, bytes, indices);
        }
        if debug().no_pass_batch {
            self.end_pass(PassEnd::Debugging);
        }
        self.draws += 1;
        self.slot.pass_marks.count_draw(key.pixel);
        if let Some((draws, dir)) = &debug().dump_after_draw {
            if draws.contains(&(self.draws - 1)) {
                self.dump_targets(
                    target_key,
                    DepthKey::for_surface(bus.registers().get(reg::RB_DEPTH_INFO), target_key),
                    &format!("{dir}/draw-{}", self.draws - 1),
                )?;
            }
        }
        let pixel_history = debug().pixel_history;
        #[cfg(test)]
        let pixel_history = self.pixel_history_for_test.or(pixel_history);
        if let Some((x, y, frame)) = pixel_history {
            if frame.is_none_or(|frame| frame == self.frames) {
                let what = format!(
                    "draw {} vs {:08x} ps {:08x} mode {:X} target {:03X}/{} fmt {} depth {:08X} stencilref {:08X} blend {:08X} mask {:X} surface {:08X} depthinfo {:08X} colorinfo {:08X?}",
                    self.draws - 1,
                    draw.vertex_hash >> 32,
                    draw.pixel_hash >> 32,
                    bus.registers().get(reg::RB_MODECONTROL) & 7,
                    target_key.base,
                    target_key.pitch,
                    target_key.format,
                    bus.registers().get(reg::RB_DEPTHCONTROL),
                    bus.registers().get(reg::RB_STENCILREFMASK),
                    bus.registers().get(reg::RB_BLEND_CONTROL),
                    bus.registers().get(reg::RB_COLOR_MASK),
                    bus.registers().get(reg::RB_SURFACE_INFO),
                    bus.registers().get(reg::RB_DEPTH_INFO),
                    reg::COLOR_INFO_REGISTERS.map(|r| bus.registers().get(r)),
                );
                let key =
                    DepthKey::for_surface(bus.registers().get(reg::RB_DEPTH_INFO), target_key);
                let depth = self.pixel_history_depth(key, x, y)?;
                self.pixel_history_sample(target_key, x, y, &what, &depth)?;
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_fail_query_can_repeat_a_read_only_depth_test() {
        assert!(can_repeat_for_depth_fails(0, DEPTH_ENABLE, None));
        assert!(!can_repeat_for_depth_fails(1, DEPTH_ENABLE, None));
        for depth in [0, DEPTH_ENABLE | DEPTH_WRITE, DEPTH_ENABLE | STENCIL_ENABLE] {
            assert!(!can_repeat_for_depth_fails(0, depth, None));
        }
    }

    #[test]
    fn depth_fail_query_never_repeats_memory_exports() {
        assert!(!can_repeat_for_depth_fails(0, DEPTH_ENABLE, Some((0, 32))));
    }
}
