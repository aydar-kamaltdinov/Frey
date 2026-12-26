// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Occlusion queries, which pass a draw joins, and the notes taken while recording.

use super::*;

impl VulkanRenderer {
    /// Opens the next occlusion query, inside the open rendering pass: a query lives within
    /// one pass (Vulkan: one begun in a pass ends in it), so each pass while samples are
    /// counted has its own and `end_pass` closes it. Begin at the first draw after an event or
    /// a change of the guest-to-host sample scale. Counts between two ZPASS_DONE events sum
    /// their queries. (Queries spanned passes before, so every event ended the pass: a pass
    /// begun again per event, 8 % of the GPU thread in vkCmdBeginRendering in an NFS race.)
    pub(super) fn begin_sample_query(&mut self, scale: u32) {
        if self.slot.open_query_scale == Some(scale) {
            return;
        }
        self.close_query();
        // Debugging (env FREY_OCCLUSION_IMPRECISE=1): queries without PRECISE (any non-zero
        // count for a visible object), to measure what exact counting costs the GPU
        let precise = self.context.device.precise_occlusion
            && env_once!("FREY_OCCLUSION_IMPRECISE").is_none();
        let flags = if precise {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        let (pool, query) = (self.slot.query_pool, self.slot.queries_ended);
        // SAFETY: a reset query of this recording's pool, none open
        self.rec.preserve_graphics(move |device, command| unsafe {
            device.cmd_begin_query(command, pool, query, flags)
        });
        self.slot.open_query_scale = Some(scale);
    }
    /// Counts the samples of the draw just recorded that fail its depth test, for the
    /// console's depth-fail and all-samples counters (`write_sample_counters`): Fable II
    /// divides one by the other (8220BE44) and treats a partly hidden object (10-90 %) apart
    /// (822166C8). Only for draws that write nothing (no colour, depth or stencil writes), so
    /// drawing them again changes no picture: the same draw with the opposite depth function
    /// (Xenos and Vulkan number them alike, 7 - f is the opposite) into a query of its own.
    /// Two occlusion queries cannot be active at once (Vulkan), so the counting query is
    /// closed before the fail draw and restarted at the next counted draw.
    pub(super) fn measure_depth_fails(
        &mut self,
        depth_control: u32,
        indices: crate::recorder::IndexedDraw,
        scale: u32,
    ) {
        let function = ((depth_control >> 4) & 7) as i32;
        let passing = vk::CompareOp::from_raw(function);
        if passing == vk::CompareOp::ALWAYS {
            return;
        }
        let failing = vk::CompareOp::from_raw(7 - function);
        let flags = if self.context.device.precise_occlusion
            && env_once!("FREY_OCCLUSION_IMPRECISE").is_none()
        {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        self.close_query();
        let (pool, query) = (self.slot.fail_pool, self.slot.fails_ended);
        // SAFETY: a reset query of this recording's fail pool, no occlusion query active; the
        // draw's pipeline, buffers and index buffer are still bound; the depth function is
        // put back to what the recording thread last set (`dynamic_state::record`), so the
        // bound graphics state stays valid for the next draw
        self.rec.preserve_graphics(move |device, command| unsafe {
            device.cmd_begin_query(command, pool, query, flags);
            device.cmd_set_depth_compare_op(command, failing);
            indices.emit(device, command);
            device.cmd_set_depth_compare_op(command, passing);
            device.cmd_end_query(command, pool, query);
        });
        self.slot.fails_ended += 1;
        self.slot.fail_scales.push(scale);
    }
    /// Closes the open occlusion query, if any (in the pass it was opened in)
    pub(super) fn close_query(&mut self) {
        if let Some(scale) = self.slot.open_query_scale.take() {
            let (pool, query) = (self.slot.query_pool, self.slot.queries_ended);
            // SAFETY: the query opened by `begin_sample_query`
            self.rec.preserve_graphics(move |device, command| unsafe {
                device.cmd_end_query(command, pool, query)
            });
            self.slot.queries_ended += 1;
            self.slot.query_scales.push(scale);
        }
    }
    /// Ends the open rendering pass, if any: before transfers, barriers and submissions.
    pub(super) fn end_pass(&mut self, reason: PassEnd) {
        self.close_query();
        self.pass_seed = None;
        self.pass_claim = None;
        self.pass_target_drawn = [None; MAX_TARGETS];
        if let Some(key) = self.pass.take() {
            self.passes_ended[reason as usize] += 1;
            self.last_pass_end = Some((key, reason));
            // SAFETY: a pass begun by draw_color on this command buffer
            self.rec
                .preserve_graphics(|device, command| unsafe { device.cmd_end_rendering(command) });
            // The work after it until the next pass, by why the pass ended (FREY_PASS_TIMING)
            self.mark(|| format!("{} after {reason:?}", crate::pass_timing::BETWEEN_PASSES));
            // A pass recorded whole goes to the recording thread (`recorder`: batches end at
            // passes and submissions)
            self.rec.hand_over();
        }
    }
    /// A device timestamp between passes labelled `label` (FREY_PASS_TIMING; nothing otherwise)
    pub(super) fn mark(&mut self, label: impl FnOnce() -> String) {
        if let Some((pool, index)) = self.slot.pass_marks.next(label) {
            // SAFETY: outside any pass; the query was reset at this recording's begin
            self.rec.preserve_graphics(move |device, command| unsafe {
                device.cmd_write_timestamp2(
                    command,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    pool,
                    index,
                )
            });
        }
    }
    /// Debugging (`FREY_PS_TRACE`, `FREY_VS_TRACE`): the traced register writes, in the order the
    /// GPU made them (stderr; the GPU is idle), by invocation: a vertex, or for the pixel a new
    /// one where the address goes back (another draw or triangle). `eN` is export N (62:
    /// position)
    pub(super) fn print_trace(&self) {
        let traced = std::env::var("FREY_PS_TRACE").or_else(|_| std::env::var("FREY_VS_TRACE"));
        let (Ok(what), Some(mapped)) = (traced, self.trace_buffer.mapped) else {
            return;
        };
        // SAFETY: the mapping covers the buffer, the GPU wrote it and is idle
        let words = unsafe {
            std::slice::from_raw_parts(mapped as *const u32, (self.trace_buffer.size / 4) as usize)
        };
        let used = (words[0] as usize).min(words.len() - 1);
        eprintln!("shader trace {what}: {} words", words[0]);
        let (mut last, mut invocation, mut count) = (u32::MAX, u32::MAX, 0);
        for record in words[1..=used].chunks_exact(shader::TRACE_RECORD_WORDS as usize) {
            let (address, register, vertex) = (record[0] >> 8, record[0] & 0xFF, record[1]);
            if vertex != invocation || (last != u32::MAX && address < last) {
                count += 1;
                eprintln!("shader trace invocation {count} (vertex {vertex}):");
                invocation = vertex;
            }
            last = address;
            let name = if register >= shader::TRACE_EXPORT {
                format!("e{}", register - shader::TRACE_EXPORT)
            } else {
                format!("r{register}")
            };
            let values: Vec<String> = record[2..]
                .iter()
                .map(|&bits| format!("{:.6}", f32::from_bits(bits)))
                .collect();
            eprintln!("  {address:02x} {name} = {}", values.join(" "));
        }
    }
    pub(super) fn ignored_note(&mut self, what: &str) {
        if let Some(count) = self.ignored_fetch.get_mut(what) {
            *count += 1;
        } else {
            self.ignored_fetch.insert(what.to_string(), 1);
        }
    }
    pub(super) fn record_note_scratch(&mut self) {
        if let Some(count) = self.ignored_fetch.get_mut(self.note_scratch.as_str()) {
            *count += 1;
        } else {
            self.ignored_fetch.insert(self.note_scratch.clone(), 1);
        }
    }
    pub(super) fn note_empty_scissor(
        &mut self,
        r: &frey_gpu::registers::Registers,
        draw: &Draw,
        exporting: bool,
    ) {
        // Some titles issue dummy draws when repartitioning shader registers.
        // Count these without formatting a warning for every draw. Keep the
        // detailed diagnostic for potential writes and ordinary clipped draws.
        if !exporting
            && r.get(reg::RB_SURFACE_INFO) & 0x3FFF == 0
            && r.get(reg::RB_COLOR_MASK) & 0xFFFF == 0
            && r.get(reg::RB_DEPTHCONTROL) == 0
        {
            self.zero_pitch_draws += 1;
            return;
        }
        let note = format!(
            "draw with an empty scissor skipped{}: vs {:08x}{} ps {:08x} tl {:08X} br {:08X} window {:08X} surface {:08X}",
            if self.counting_samples { " while samples are counted" } else { "" },
            draw.vertex_hash >> 32,
            if exporting { " (memory export)" } else { "" },
            draw.pixel_hash >> 32,
            r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
            r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
            r.get(reg::PA_SC_WINDOW_OFFSET),
            r.get(reg::RB_SURFACE_INFO),
        );
        self.ignored_note(&note);
    }
    /// Whether the open pass has the targets and depth base `key` and the depth image
    /// `depth_key` (two passes without colour targets differ only by it), the targets bound
    /// through the same views (`gamma`)
    pub(super) fn open_pass_is(
        &self,
        key: ([Option<TargetKey>; MAX_TARGETS], u32),
        depth_key: DepthKey,
        gamma: GammaTargets,
    ) -> bool {
        self.pass == Some(key) && self.pass_depth == depth_key && self.pass_gamma == gamma
    }
    /// FREY_LOG_SAMPLES in its frame window
    pub(super) fn logging_samples(&self) -> bool {
        debug().log_samples
            && debug()
                .log_samples_frames
                .is_none_or(|(first, last)| (first..=last).contains(&self.frames))
    }

    /// Chooses the pass this draw joins, grows its targets to the rows it needs, and packs
    /// the draw's push constants.
    ///
    /// `None` is a depth-only rectangle that filled its depth clear in place: the draw is done.
    /// A wide-open scissor on a screen-space rectangle is cut to the rectangles' pixel
    /// bottom, so a clear does not load and store 2048 rows of EDRAM.
    fn rectangle_pass_bottom(bus: &mut dyn GpuBus, draw: &Draw, bottom: u32, scale: u32) -> u32 {
        if bottom < TARGET_HEIGHT {
            return bottom;
        }
        let vtx_wy = {
            let registers = bus.registers();
            if registers.get(reg::PA_SU_SC_MODE_CNTL) & VTX_WINDOW_OFFSET_ENABLE != 0 {
                window_offset(registers.get(reg::PA_SC_WINDOW_OFFSET)).1
            } else {
                0
            }
        };
        let Ok(rects) = crate::resolve_rect::rectangles(bus, draw) else {
            return bottom;
        };
        rects
            .iter()
            .map(|rect| ((rect[3] + vtx_wy).max(0) as u32).saturating_mul(scale))
            .max()
            .filter(|&bottom| bottom > 0 && bottom < TARGET_HEIGHT)
            .unwrap_or(bottom)
    }

    /// How many rows this pass covers. A tiling band keeps the bottom of its own window
    /// offset, and an unbounded scissor is not stored: one such draw would lift every later
    /// pass on these targets to 2048 rows. The count is then whole EDRAM tiles.
    fn pass_row_count(
        &mut self,
        pass_key: ([Option<TargetKey>; MAX_TARGETS], u32),
        depth_key: DepthKey,
        gamma: GammaTargets,
        bottom: u32,
        layout: u32,
        window: u32,
    ) -> u32 {
        let seed = match self.pass_seed {
            Some((seed_window, first_bottom))
                if self.open_pass_is(pass_key, depth_key, gamma) && seed_window == window =>
            {
                (seed_window, first_bottom)
            }
            _ => (window, bottom),
        };
        let reached = self
            .pass_heights
            .entry((pass_key, seed.0, seed.1))
            .or_insert(0);
        if bottom < TARGET_HEIGHT {
            *reached = (*reached).max(bottom);
        }
        let effective = if *reached > 0 {
            (*reached).min(layout)
        } else {
            layout
        };
        effective
            .max(bottom)
            .min(TARGET_HEIGHT)
            .next_multiple_of(edram_claims::depth_surface(depth_key).rows_per_tile())
            .min(TARGET_HEIGHT)
    }

    pub(super) fn prepare_draw_pass(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        setup: &DrawSetup<'_>,
        plan: &DrawRasterPlan,
        vertices: &PreparedVertices<'_>,
        programs: Option<[u32; 2]>,
    ) -> Result<Option<DrawPass>, String> {
        let DrawControl {
            target_key,
            scale,
            depth_offset,
            ..
        } = setup.control;
        let tessellated = setup.shaders.vertex.tessellated;
        let exported_colors = setup.shaders.pixel.colors;
        let DrawRasterPlan {
            scissor,
            color_mask,
            ..
        } = *plan;
        let mut bound = plan.keys;
        let mut gamma = plan.gamma;
        let mut pass_key = (bound, bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF);
        // Before the unused-attachment merge, so a patch pass keeps this draw's own targets
        // (`PassEnd::Tessellation`)
        if self.pass.is_some()
            && self.pass_tessellated != tessellated
            && env_once!("FREY_TESS_PASS").is_some()
        {
            self.end_pass(PassEnd::Tessellation);
        }
        // With unused attachments, a draw writing the first targets of the open pass (the
        // same targets in the same attachment places, the same depth) draws in it: its
        // pipeline leaves the pass's other attachments alone (formats undefined past its own)
        if self.context.device.eds3.unused_attachments {
            if let Some(open) = self
                .pass
                .filter(|open| open.1 == pass_key.1 && open.0 != bound)
            {
                let mut theirs = open.0.iter().flatten();
                let mut mine_count = 0usize;
                let mut prefix_matches = true;
                for mine_target in bound.iter().flatten() {
                    mine_count += 1;
                    if theirs.next() != Some(mine_target) {
                        prefix_matches = false;
                        break;
                    }
                }
                // At least the first target shared: the same pitch and samples, so the same
                // depth buffer (a draw without colour targets keeps its own pass)
                let same_views = self.pass_gamma.first(mine_count) == gamma;
                if mine_count > 0 && prefix_matches && same_views {
                    bound = open.0;
                    gamma = self.pass_gamma;
                    pass_key = open;
                    self.passes_kept_for_fewer_targets += 1;
                }
            }
        }
        let depth_key = (
            pass_key.1,
            target_key.pitch,
            target_key.samples.max(1),
            target_key.msaa,
        );
        let bottom = Self::rectangle_pass_bottom(
            bus,
            draw,
            (scissor.offset.y.max(0) as u32 + scissor.extent.height).min(TARGET_HEIGHT),
            scale,
        );
        // Fast path (~95% of draws): the pass is already open on the exact same targets and
        // depth buffer (already in attachment layouts), the draw's scissor fits inside the
        // open pass height, and there are no pending clears to settle.
        let mut depth_view = vk::ImageView::null();
        let mut color_views = [vk::ImageView::null(); MAX_TARGETS];
        let mut attachment_count = 0;
        let mut area_width = 0;
        let mut area_height = self.pass_height;
        // A masked-in attachment keeps its old EDRAM contents if the shader never exports it.
        let edram_need = Self::edram_need(
            &mut self.depth_planes_memo,
            bus,
            &bound,
            color_mask,
            exported_colors,
            bottom,
        );
        if self.depth_only
            && edram_need.written == 0
            && draw.primitive() == primitive::RECTANGLE_LIST
            && self.clear_draw_as_fill(bus, draw, depth_key, scissor, scale)
        {
            return Ok(None);
        }
        if !(self.open_pass_is(pass_key, depth_key, gamma)
            && bottom <= self.pass_height
            && self
                .pass_claim
                .is_some_and(|claimed| claimed.covers(&edram_need))
            && !attachment_clear::color_clear_in_pass(
                &self.pending_clears,
                &bound,
                self.pass_height,
            )
            && !attachment_clear::depth_clear_in_pass(
                &self.pending_depth_clears,
                depth_key,
                self.pass_height,
            ))
        {
            self.pass_target_drawn = [None; MAX_TARGETS];
            area_width = bound
                .iter()
                .flatten()
                .map(|target| target.pitch)
                .min()
                .unwrap_or(target_key.pitch);
            // Rows the pass covers: down to the lowest row its draws' scissors have reached, no
            // further than its surfaces hold in EDRAM before the next surface of the pass begins
            // (a pass of one surface is bounded by the scissors alone), and never above the draw's
            // own scissor (a title writing past the next base)
            let layout = Self::edram_rows(bus, &bound, pass_key.1, scale);
            let window = bus.registers().get(reg::PA_SC_WINDOW_OFFSET);
            // Whole rows of EDRAM tiles: a tile is claimed and filled whole, and the part of
            // its clear below the pass would wait for a pass of its own
            area_height = self.pass_row_count(pass_key, depth_key, gamma, bottom, layout, window);
            self.depth_rows(depth_key, area_height)?;
            for target in bound.iter().flatten() {
                self.target_rows(*target, area_height)?;
            }
            // What other images hold of the pass's tiles comes into its own first
            let same_pass = self.open_pass_is(pass_key, depth_key, gamma);
            let overwrite = if edram_need.written == 0 {
                Self::rectangles_overwrite(bus, draw, scissor, scale)
            } else {
                None
            };
            let colours = if edram_need.written == 0 {
                None
            } else {
                Self::colour_overwrite(bus, draw, setup, plan)
            };
            self.claim_pass(
                bus, &bound, depth_key, edram_need, overwrite, colours, same_pass,
            )?;
            let pass_stays_open =
                self.open_pass_is(pass_key, depth_key, gamma) && area_height <= self.pass_height;
            if pass_stays_open {
                self.clear_inside_open_pass(&bound, depth_key, (area_width, self.pass_height));
            }
            if !self.pending_clears.is_empty() {
                self.settle_clears_for_pass(&bound, (area_width, area_height), pass_stays_open)?;
            }
            // A depth clear reaching below the pass is cut at its bottom, like the colour ones
            let depth_clears_fit = if pass_stays_open {
                !attachment_clear::depth_clear_in_pass(
                    &self.pending_depth_clears,
                    depth_key,
                    self.pass_height,
                )
            } else {
                attachment_clear::partition_depth_for_pass(
                    &mut self.pending_depth_clears,
                    depth_key,
                    (area_width, area_height),
                )
            };
            if !depth_clears_fit {
                self.flush_depth_clears(Some(depth_key))?;
            }
            depth_view = self.depth_layout_rows(depth_key, area_height, DEPTH_LAYOUT)?;
            for target in bound.iter().flatten() {
                self.transition_rows(
                    *target,
                    area_height,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                )?;
                let image = &self.targets[target].image;
                color_views[attachment_count] = if gamma.contains(attachment_count) {
                    image.srgb_view.expect("8:8:8:8 targets have one")
                } else {
                    image.view
                };
                attachment_count += 1;
            }
            if !self.open_pass_is(pass_key, depth_key, gamma) || area_height > self.pass_height {
                // Closes the pass's query too. The claim made above is of the pass that
                // begins now, not of the one ended: its next draw finds it
                let claim = self.pass_claim;
                self.end_pass(PassEnd::OtherTargets);
                self.pass_claim = claim;
            }
        }
        // PA_SU_POINT_SIZE: half the point's height (bits 0-15) and width (16-31), 12.4 fixed
        // point (a2xx rnndb); points are drawn square, as wide as the register says
        let mut point_size =
            ((bus.registers().get(reg::PA_SU_POINT_SIZE) >> 16) as f32 / 16.0 * 2.0).max(1.0);
        // Debugging (env FREY_POINT_SIZE_ONE=1): every register-sized point one pixel, to
        // measure what point sizes cost the GPU
        if env_once!("FREY_POINT_SIZE_ONE").is_some() {
            point_size = 1.0;
        }
        // A sprite export mode (SQ_PROGRAM_CNTL VS_EXPORT_MODE 2 or 5: the second export vector
        // carries the point size): the shader's size, clamped to PA_SU_POINT_MINMAX (radii,
        // 12.4 fixed point, as diameters here); max 0 tells the shader to use the register's
        let (point_min, point_max) = {
            let r = bus.registers();
            let mode = (r.get(frey_gpu::registers::SQ_PROGRAM_CNTL) >> 24) & 7;
            if matches!(mode, VS_EXPORT_SPRITE | VS_EXPORT_SPRITE_KILL) {
                let minmax = r.get(reg::PA_SU_POINT_MINMAX);
                let radius = |v: u32| (v & 0xFFFF) as f32 / 16.0;
                (
                    (radius(minmax) * 2.0).max(1.0),
                    (radius(minmax >> 16) * 2.0).max(1.0),
                )
            } else {
                (0.0, 0.0)
            }
        };

        let push = pack_push_constants(
            &plan.projection.transform,
            &vertices.slots,
            [point_size, depth_offset, point_min, point_max],
            &plan.projection.vport_snap,
            vertices.slots_in_cache << shader::SLOTS_IN_CACHE_SHIFT,
            programs,
            plan.projection.round_mode,
        );
        Ok(Some(DrawPass {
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
            push,
        }))
    }
}
