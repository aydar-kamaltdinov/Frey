// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Pipeline selection, index buffers, and raster state for one draw.

use super::*;
use frey_gpu::registers::Registers;

/// Colour targets a draw binds, and the mask nibbles that still write them.
struct DrawColorTargets {
    keys: [Option<TargetKey>; MAX_TARGETS],
    targets: u32,
    gamma: GammaTargets,
    color_mask: u32,
}

/// How many colour targets a mask binds. RT0 is bound even when its nibble is 0;
/// targets 1-3 extend the count through the last nibble that writes.
fn enabled_color_targets(color_mask: u32) -> u32 {
    (1..MAX_TARGETS as u32)
        .rev()
        .find(|&target| (color_mask >> (4 * target)) & 0xF != 0)
        .map_or(1, |target| target + 1)
}

/// The nibbles of targets that were actually bound. `targets` is at most [`MAX_TARGETS`].
fn bound_color_mask(color_mask: u32, targets: u32) -> u32 {
    color_mask & ((1u32 << (4 * targets)) - 1)
}

/// Colour attachment `place` on the sample layout the pass already resolved. A 4x surface
/// aliased as 1x is wider; every attachment uses that width, so a narrow MRT keeps the full
/// pass (Forza's screen-wide lighting mask clear).
fn color_attachment(place: TargetKey, layout: TargetKey) -> TargetKey {
    TargetKey {
        base: place.base,
        format: place.format,
        pitch: layout.pitch,
        samples: layout.samples,
        msaa: layout.msaa,
    }
}

/// Attachments up to the first key that repeats an earlier one. The same image as two
/// attachments of a pass is undefined; Beyond Good & Evil HD's clear enables all four
/// masks with every RB_COLOR_INFO 0.
fn take_unique_targets(found: &[TargetKey]) -> ([Option<TargetKey>; MAX_TARGETS], u32) {
    let mut keys = [None; MAX_TARGETS];
    let mut count = 0usize;
    for &key in found.iter().take(MAX_TARGETS) {
        if keys[..count].contains(&Some(key)) {
            break;
        }
        keys[count] = Some(key);
        count += 1;
    }
    (keys, count as u32)
}

impl VulkanRenderer {
    /// The depth offset of polygon offset (PA_SU_SC_MODE_CNTL POLY_OFFSET_FRONT/BACK_ENABLE,
    /// PA_SU_POLY_OFFSET_FRONT/BACK_OFFSET, a2xx rnndb; the title sets it, e.g. 0.0001 on Fable
    /// II's occlusion boxes and points).
    /// Returns `(constant_depth_offset, slope_scale)`. The constant offset is in D3D9 depth
    /// units (added in the vertex shader), while `PA_SU_POLY_OFFSET_*_SCALE` is stored in 1/16
    /// subpixel units (16x D3D9 `SLOPESCALEDEPTHBIAS`) and divided by 16 before being passed
    /// to Vulkan's dynamic `vkCmdSetDepthBias` (`depthBiasSlopeFactor`).
    pub(super) fn polygon_offset(&mut self, bus: &mut dyn GpuBus) -> (f32, f32) {
        let r = bus.registers();
        let mode = r.get(reg::PA_SU_SC_MODE_CNTL);
        let (front, back) = (
            mode & POLY_OFFSET_FRONT_ENABLE != 0,
            mode & POLY_OFFSET_BACK_ENABLE != 0,
        );
        let (scale, offset) = match (front, back) {
            (true, _) => (
                r.get(reg::PA_SU_POLY_OFFSET_FRONT_SCALE),
                r.get(reg::PA_SU_POLY_OFFSET_FRONT_OFFSET),
            ),
            (false, true) => (
                r.get(reg::PA_SU_POLY_OFFSET_BACK_SCALE),
                r.get(reg::PA_SU_POLY_OFFSET_BACK_OFFSET),
            ),
            (false, false) => return (0.0, 0.0),
        };
        let back_differs = front
            && back
            && (
                r.get(reg::PA_SU_POLY_OFFSET_BACK_OFFSET),
                r.get(reg::PA_SU_POLY_OFFSET_BACK_SCALE),
            ) != (offset, scale);
        if back_differs {
            self.ignored_note("polygon offset: back faces take the front offset");
        }
        // Debugging (env FREY_POLY_OFFSET_SCALE=<x>): offsets x times larger (units test)
        static FACTOR: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let factor = *FACTOR.get_or_init(|| {
            std::env::var("FREY_POLY_OFFSET_SCALE")
                .ok()
                .and_then(|t| t.parse().ok())
                .unwrap_or(1.0)
        });
        (
            f32::from_bits(offset) * factor,
            (f32::from_bits(scale) / 16.0) * factor,
        )
    }

    pub(super) fn draw_scissor(
        r: &frey_gpu::registers::Registers,
        pitch: u32,
        scale: u32,
    ) -> vk::Rect2D {
        let (tl, br) = (
            r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
            r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
        );
        // The window scissor moves with the window offset unless TL bit 31 disables it
        let (wx, wy) = if tl & SCISSOR_WINDOW_OFFSET_DISABLE == 0 {
            window_offset(r.get(reg::PA_SC_WINDOW_OFFSET))
        } else {
            (0, 0)
        };
        let shift = |v: u32, by: i32| (v as i32 + by).max(0) as u32;
        let (mut x0, mut y0) = (
            shift(tl & 0x7FFF, wx) * scale,
            shift((tl >> 16) & 0x7FFF, wy) * scale,
        );
        let (mut x1, mut y1) = (
            shift(br & 0x7FFF, wx) * scale,
            shift((br >> 16) & 0x7FFF, wy) * scale,
        );
        // Xenos always intersects window scissor with screen scissor (in EDRAM coordinates,
        // without PA_SC_WINDOW_OFFSET). D3D9 often leaves PA_SC_WINDOW_SCISSOR_BR wide open
        // (0x7FFF -> TARGET_HEIGHT = 2048) while setting PA_SC_SCREEN_SCISSOR_BR to the real
        // render target dimensions.
        let (screen_tl, screen_br) = (
            r.get(reg::PA_SC_SCREEN_SCISSOR_TL),
            r.get(reg::PA_SC_SCREEN_SCISSOR_BR),
        );
        if screen_br != 0 {
            x0 = x0.max((screen_tl & 0x7FFF) * scale);
            y0 = y0.max(((screen_tl >> 16) & 0x7FFF) * scale);
            x1 = x1.min((screen_br & 0x7FFF) * scale);
            y1 = y1.min(((screen_br >> 16) & 0x7FFF) * scale);
        }
        let (x1, y1) = (x1.min(pitch), y1.min(TARGET_HEIGHT));
        vk::Rect2D {
            offset: vk::Offset2D {
                x: x0 as i32,
                y: y0 as i32,
            },
            extent: vk::Extent2D {
                width: x1.saturating_sub(x0),
                height: y1.saturating_sub(y0),
            },
        }
    }

    /// The colour targets this draw binds. A depth-only draw borrows the open pass's targets.
    /// A colour draw binds the targets `RB_COLOR_MASK` names, on the surface's layout.
    fn draw_color_targets(
        &mut self,
        bus: &mut dyn GpuBus,
        target_key: TargetKey,
    ) -> Result<DrawColorTargets, String> {
        if self.depth_only {
            Ok(self.borrowed_color_targets(bus, target_key))
        } else {
            self.masked_color_targets(bus, target_key)
        }
    }

    /// Colour targets a depth-only draw borrows from the open pass on its depth image.
    /// The pipeline keeps that pass's formats and attachment count, and the colour mask
    /// stays clear (VUID-vkCmdDraw-colorAttachmentCount-06179,
    /// dynamicRenderingUnusedAttachments-08910). Those formats stay the pass's own: Turnip
    /// treats a pipeline whose colour formats are all undefined as a pipeline without colour
    /// attachments, and that dropped the colour of Fable II's 2x MSAA scene pass. With no
    /// such pass the draw opens depth alone and has no colour attachments.
    fn borrowed_color_targets(
        &mut self,
        bus: &mut dyn GpuBus,
        surface: TargetKey,
    ) -> DrawColorTargets {
        let depth_base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
        let depth_key = (
            depth_base,
            surface.pitch,
            surface.samples.max(1),
            surface.msaa,
        );
        let open = self
            .pass
            .filter(|&open| self.open_pass_is(open, depth_key, self.pass_gamma))
            .map(|(open, _)| open);
        self.passes_kept_for_fewer_targets += open.is_some() as u64;
        let (keys, targets) = depth_only_targets(open);
        DrawColorTargets {
            keys,
            targets,
            gamma: if open.is_some() {
                self.pass_gamma
            } else {
                GammaTargets::default()
            },
            color_mask: 0,
        }
    }

    /// Colour targets `RB_COLOR_MASK` names. Each keeps its own EDRAM place and format and
    /// takes `surface`'s layout. A repeated key ends the list, and the mask keeps the
    /// nibbles of the targets that were bound.
    fn masked_color_targets(
        &mut self,
        bus: &mut dyn GpuBus,
        surface: TargetKey,
    ) -> Result<DrawColorTargets, String> {
        let color_mask = bus.registers().get(reg::RB_COLOR_MASK) & 0xFFFF;
        let wanted = enabled_color_targets(color_mask);
        let mut found = [surface; MAX_TARGETS];
        let mut kept = 0usize;
        for index in 0..wanted as usize {
            found[kept] = color_attachment(self.color_target_at(bus, index)?, surface);
            // A repeated key leaves the unique count where it was: the list ends here.
            if take_unique_targets(&found[..=kept]).1 as usize == kept {
                break;
            }
            kept += 1;
        }
        let (keys, targets) = take_unique_targets(&found[..kept]);
        Ok(DrawColorTargets {
            keys,
            targets,
            gamma: self.gamma_targets(bus.registers(), &keys, color_mask),
            color_mask: bound_color_mask(color_mask, targets),
        })
    }

    /// The targets of `keys` in the gamma format. One this draw does not write stays as the
    /// open pass has it: the view makes no difference to it, another pass would
    fn gamma_targets(
        &self,
        registers: &Registers,
        keys: &[Option<TargetKey>; MAX_TARGETS],
        color_mask: u32,
    ) -> GammaTargets {
        let mut gamma = GammaTargets::default();
        for (index, key) in keys.iter().enumerate().filter(|(_, key)| key.is_some()) {
            let written = bound_color_mask(color_mask >> (4 * index), 1) != 0;
            let open = self.pass.is_some_and(|(open, _)| open[index] == *key);
            gamma.set(
                index,
                if open && !written {
                    self.pass_gamma.contains(index)
                } else {
                    is_gamma_color_format(color_info_format(
                        registers.get(reg::COLOR_INFO_REGISTERS[index]),
                    ))
                },
            );
        }
        gamma
    }

    fn can_cull_triangles(&self, draw: &Draw, tessellated: bool) -> bool {
        !tessellated
            && matches!(
                draw.primitive(),
                primitive::TRIANGLE_LIST | primitive::TRIANGLE_STRIP | primitive::TRIANGLE_FAN
            )
            && interpreter_mode() == InterpreterMode::Off
            && self.extents.is_none()
            && self.renderdoc.is_none()
            && !self.logging_samples()
            && debug().dump_after_draw.is_none()
            && env_once!("FREY_SPIRV_REPLACE").is_none()
            && env_once!("FREY_VS_TRACE").is_none()
            && env_once!("FREY_PS_TRACE").is_none()
    }

    /// Even a fully clipped draw can change the pass or start a query.
    fn cull_blockers(
        &self,
        r: &Registers,
        setup: &DrawSetup<'_>,
        (keys, gamma): (&[Option<TargetKey>; MAX_TARGETS], GammaTargets),
        scissor: vk::Rect2D,
    ) -> EarlyCullBlock {
        let DrawControl {
            target_key,
            sample_scale,
            ..
        } = setup.control;
        let tessellated = setup.shaders.vertex.tessellated;
        let depth_base = r.get(reg::RB_DEPTH_INFO) & 0xFFF;
        let depth_key = (
            depth_base,
            target_key.pitch,
            target_key.samples.max(1),
            target_key.msaa,
        );
        let write_mask = r.get(reg::RB_COLOR_MASK);
        let color_encoding = !self.depth_only
            && keys.iter().enumerate().any(|(i, target)| {
                let Some(target) = target else { return false };
                let bit = 1 << i;
                let float10 = self.control.float10_targets & bit != 0;
                let writes = (write_mask >> (4 * i)) & 0xF != 0;
                writes
                    && (float10 || self.control.unorm_targets & bit != 0)
                    && self
                        .targets
                        .get(target)
                        .is_none_or(|entry| entry.has_float10 != float10)
            });
        EarlyCullBlock {
            clears: has_pending_attachment_clear(
                keys,
                depth_key,
                self.pass_height,
                &self.pending_clears,
                &self.pending_depth_clears,
            ),
            pass: !self.open_pass_is((*keys, depth_base), depth_key, gamma)
                || (self.pass_tessellated != tessellated && env_once!("FREY_TESS_PASS").is_some()),
            height: scissor.offset.y as u32 + scissor.extent.height > self.pass_height,
            query: self.counting_samples && self.slot.open_query_scale != Some(sample_scale),
            color_encoding,
        }
    }

    fn note_raster_state(&mut self, registers: &Registers, control: &DrawControl) {
        let DrawControl {
            clip_cntl,
            alpha_to_coverage,
            target_key,
            ..
        } = *control;
        if clip_cntl & 0x3F != 0 {
            self.ignored_note("reg::PA_CL_CLIP_CNTL user clip planes enabled (ignored)");
        }
        if clip_cntl & ((1 << 26) | (1 << 27)) != 0 {
            self.ignored_note("reg::PA_CL_CLIP_CNTL ZCLIP_NEAR/FAR_DISABLE (ignored)");
        }
        if clip_cntl & CLIP_DISABLE == 0 && clip_cntl & (1 << 19) == 0 {
            self.ignored_note(
                "reg::PA_CL_CLIP_CNTL OpenGL [-1,1] clip space (DX_CLIP_SPACE_DEF=0)",
            );
        }
        let vs_const_base = registers.get(reg::SQ_VS_CONST) & 0x1FF;
        let ps_const_base = registers.get(reg::SQ_PS_CONST) & 0x1FF;
        if vs_const_base != 0 || (ps_const_base != 0 && ps_const_base != shader::STAGE_CONSTANTS) {
            self.ignored_note(
                "reg::SQ_VS_CONST / reg::SQ_PS_CONST non-default constant window base",
            );
        }
        if alpha_to_coverage && target_key.samples == 1 {
            self.ignored_note("reg::RB_COLORCONTROL ALPHA_TO_MASK_ENABLE on 1x MSAA fallback");
        }
    }

    /// The pipeline key, with culling, depth, blend, and topology left in the dynamic state
    /// when the device sets those at the draw.
    fn raster_pipeline(
        &self,
        registers: &Registers,
        draw: &Draw,
        setup: &DrawSetup<'_>,
        colors: &DrawColorTargets,
        rectangles: bool,
    ) -> RasterPipeline {
        let DrawControl {
            target_key,
            color_control,
            clip_disabled,
            alpha_to_coverage,
            ..
        } = setup.control;
        let DrawColorTargets {
            keys,
            targets,
            gamma,
            color_mask,
        } = *colors;
        let topology = if rectangles {
            vk::PrimitiveTopology::TRIANGLE_LIST
        } else {
            setup.list.topology
        };
        let blend = if color_control & (1 << 5) != 0 {
            [0; MAX_TARGETS]
        } else {
            std::array::from_fn(|target| {
                let mask = (color_mask >> (4 * target)) & 0xF;
                blend_control_for_mask(registers.get(reg::BLEND_REGISTERS[target]), mask)
            })
        };
        let formats = pipeline_attachment_formats(keys, gamma);
        let mut key = PipelineKey {
            formats,
            clip_disabled,
            samples: target_key.samples.max(1),
            vertex: setup.shaders.vertex.key,
            pixel: setup.shaders.pixel.key,
            blend,
            targets,
            color_mask,
            alpha_to_coverage,
            // Rectangles have no facing to cull
            cull: if rectangles {
                0
            } else {
                registers.get(reg::PA_SU_SC_MODE_CNTL) & 0x7
            },
            topology: topology.as_raw(),
            depth: registers.get(reg::RB_DEPTHCONTROL)
                & (DEPTH_ENABLE | DEPTH_WRITE | 0x70 | STENCIL_FIELDS),
        };
        // Debugging (env FREY_DEBUG_RASTER): "nocull" draws both faces, "always" passes
        // every depth test
        // FREY_DEBUG_RASTER_VS=<hash prefix>[,<prefix>...]: only those vertex shaders' draws
        if let Some(debug) = debug().raster.as_ref().filter(|_| {
            env_once!("FREY_DEBUG_RASTER_VS").is_none_or(|prefixes| {
                let hash = format!("{:016x}", draw.vertex_hash);
                prefixes.split(',').any(|prefix| hash.starts_with(prefix))
            })
        }) {
            if debug.contains("nocull") {
                key.cull &= !3;
            }
            // "always" for every draw, "always4" / "always5" for colour / depth-only ones
            let always = if debug.contains("always4") {
                !self.depth_only
            } else if debug.contains("always5") {
                self.depth_only
            } else {
                debug.contains("always")
            };
            if always {
                key.depth = (key.depth & !0x70) | (7 << 4);
            }
        }
        // Debugging: a shown register (FREY_PS_SHOW) is written as it is, not blended
        static SHOW_HASH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let show_hash = SHOW_HASH.get_or_init(|| std::env::var("FREY_PS_SHOW_HASH").ok());
        if show_hash
            .as_ref()
            .is_some_and(|prefix| format!("{:016x}", draw.pixel_hash).starts_with(prefix.as_str()))
        {
            key.blend = [0; MAX_TARGETS];
        }
        // Culling, depth, stencil and the exact topology are set at the draw (`dynamic_state`):
        // the pipelines leave them out of their key
        let raster = crate::dynamic_state::Raster {
            cull: key.cull,
            depth: key.depth,
            topology: topology.as_raw(),
        };
        // Slots past the targets (unused attachments) neither blend nor write: masks 0
        let own = key.targets as usize;
        let blend_state = crate::dynamic_state::Blend {
            blend: std::array::from_fn(|target| if target < own { key.blend[target] } else { 0 }),
            color_mask: key.color_mask & (((1u64 << (4 * own)) - 1) as u32),
            targets: self.context.device.eds3.color_slots(key.targets) as u32,
        };
        let depth_clamp_draw = key.clip_disabled && self.context.device.depth_clamp;
        let eds3 = self.context.device.eds3;
        let (key, topology) = if crate::dynamic_state::enabled() {
            let class = crate::dynamic_state::topology_class(topology);
            let mut key = PipelineKey {
                cull: 0,
                depth: 0,
                topology: class.as_raw(),
                ..key
            };
            if eds3.blend {
                key.blend = [0; MAX_TARGETS];
                key.color_mask = 0;
            }
            if eds3.alpha_to_coverage {
                key.alpha_to_coverage = false;
            }
            if eds3.depth_clamp {
                key.clip_disabled = false;
            }
            (key, class)
        } else {
            (key, topology)
        };
        RasterPipeline {
            key,
            topology,
            raster,
            blend_state,
            depth_clamp_draw,
            eds3,
        }
    }

    /// Colour targets, pipeline key, scissor, and the draws that never reach the recorder.
    ///
    /// `None` skips the draw: it has no indices, its scissor is empty and nothing else needs
    /// the pass, or every triangle is outside the scissor and the pass is already in the
    /// state this draw would have left.
    pub(super) fn prepare_draw_raster(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        setup: &DrawSetup<'_>,
    ) -> Result<Option<DrawRasterPlan>, String> {
        let DrawControl {
            target_key, scale, ..
        } = setup.control;
        if setup.indices.is_empty() && setup.list.range.is_none() {
            self.ignored_note(&format!(
                "draw without indices skipped (primitive {})",
                draw.primitive()
            ));
            return Ok(None);
        }
        let colors = self.draw_color_targets(bus, target_key)?;
        let DrawColorTargets {
            keys,
            targets,
            gamma,
            color_mask,
        } = colors;
        // Debugging (env FREY_LOG_FRAME_DRAWS=<frame>): the images each draw of that frame
        // goes into (after `edram_alias`)
        if debug().frame_draws == Some(self.frames) {
            let images: Vec<String> = keys
                .iter()
                .take(targets as usize)
                .flatten()
                .map(|key| {
                    let size = self
                        .targets
                        .get(key)
                        .map(|t| (t.image.width, t.image.height, t.drawn_height));
                    format!(
                        "{:03X}/{}/{}x{} {size:?}",
                        key.base, key.pitch, key.format, key.samples
                    )
                })
                .collect();
            eprintln!("frame draw targets: scale {scale} mask {color_mask:04X} {images:?}");
        }
        let registers = bus.registers();
        self.note_raster_state(registers, &setup.control);
        let scissor = Self::draw_scissor(registers, target_key.pitch, scale);
        let empty_scissor = scissor.extent.width == 0 || scissor.extent.height == 0;
        let log_pixel_key = env_once!("FREY_LOG_PIXEL_KEY");
        let log_draw_index = env_once!("FREY_LOG_DRAW_INDEX");
        // No raster work can reach the recorder with this scissor. Shader checks, export
        // synchronization and colour/depth alias bookkeeping have already run.
        let can_skip = !setup.shaders.exporting()
            && self.log_left == 0
            && log_pixel_key.is_none()
            && log_draw_index.is_none()
            && self.texture_dump.is_none()
            && !debug().log_dropped_draws
            && debug().dump_draw.is_none()
            && debug().skip_texture.is_none();
        if empty_scissor && can_skip {
            self.note_empty_scissor(bus.registers(), draw, setup.shaders.exporting());
            return Ok(None);
        }

        let projection = DrawViewport::from_registers(registers, &setup.control);
        let position_cull_late = if can_skip
            && projection.vport_snap[0] != 0.0
            && self.can_cull_triangles(draw, setup.shaders.vertex.tessellated)
            && self.position_bounds.misses(
                bus,
                draw,
                projection.viewport,
                projection.vport_snap,
                projection.transform[0],
                scissor,
            ) {
            let blocked = self.cull_blockers(bus.registers(), setup, (&keys, gamma), scissor);
            if !blocked.blocks() {
                self.position_culled[0][0] += 1;
                self.position_culled[0][1] += u64::from(draw.count());
                return Ok(None);
            }
            Some(blocked)
        } else {
            None
        };

        // geometry::indices marks rectangle lists with the patch topology.
        let rectangles = setup.list.topology == vk::PrimitiveTopology::PATCH_LIST
            && !setup.shaders.vertex.tessellated;
        let pipeline = self.raster_pipeline(bus.registers(), draw, setup, &colors, rectangles);
        Ok(Some(DrawRasterPlan {
            projection,
            rectangles,
            pipeline,
            scissor,
            empty_scissor,
            position_cull_late,
            keys,
            gamma,
            color_mask,
            log_pixel_key,
            log_draw_index,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{bound_color_mask, enabled_color_targets};

    #[test]
    fn rt0_is_bound_when_its_nibble_is_clear() {
        assert_eq!(enabled_color_targets(0), 1);
        assert_eq!(enabled_color_targets(0x000F), 1);
    }

    #[test]
    fn the_count_runs_through_the_last_nibble_that_writes() {
        assert_eq!(enabled_color_targets(0x00F0), 2);
        assert_eq!(enabled_color_targets(0x0F00), 3);
        assert_eq!(enabled_color_targets(0xF000), 4);
    }

    #[test]
    fn the_mask_keeps_only_the_bound_targets() {
        assert_eq!(bound_color_mask(0xFFFF, 1), 0x000F);
        assert_eq!(bound_color_mask(0xFFFF, 2), 0x00FF);
        assert_eq!(bound_color_mask(0, 4), 0);
    }

    fn key(base: u32, format: u32) -> super::super::TargetKey {
        super::super::TargetKey {
            base,
            format,
            pitch: 80,
            samples: 4,
            msaa: 2,
        }
    }

    #[test]
    fn an_attachment_keeps_its_place_and_takes_the_pass_layout() {
        let place = key(0x100, 6);
        let layout = super::super::TargetKey {
            base: 0,
            format: 0,
            pitch: 160,
            samples: 1,
            msaa: 0,
        };
        let bound = super::color_attachment(place, layout);
        assert_eq!(bound.base, place.base);
        assert_eq!(bound.format, place.format);
        assert_eq!(bound.pitch, layout.pitch);
        assert_eq!(bound.samples, layout.samples);
        assert_eq!(bound.msaa, layout.msaa);
    }

    #[test]
    fn a_repeated_edram_key_ends_the_list_before_later_targets() {
        let first = key(0, 6);
        let later = key(0x200, 6);
        let (keys, count) = super::take_unique_targets(&[first, first, later]);
        assert_eq!(count, 1);
        assert_eq!(keys[0], Some(first));
        assert_eq!(keys[1], None);
    }
}
