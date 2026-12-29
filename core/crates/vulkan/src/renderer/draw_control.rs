// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The EDRAM target and shader control constants fixed before a draw's shaders are chosen.

use super::*;

impl VulkanRenderer {
    /// The EDRAM target this draw writes, and the control constants its shaders specialize on.
    pub(super) fn prepare_draw_control(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
    ) -> Result<DrawControl, String> {
        // RB_MODECONTROL DEPTH_ONLY (a2xx rnndb a2xx_rb_edram_mode: COLOR_DEPTH 4, DEPTH_ONLY 5)
        // writes no colour, so RB_COLOR_INFO is not used: only the surface's pitch and samples
        // (RB_SURFACE_INFO) and the depth place
        let target_key = if self.depth_only {
            self.depth_surface(bus)
        } else {
            self.color_target(bus)?
        };
        // A 4x surface's samples lie in EDRAM as the pixels of a surface without MSAA twice as
        // wide and tall. When that wide surface has an image, the draw goes there at twice the
        // scale, each sample a pixel: nothing is copied between the two readings (Beyond Good &
        // Evil HD clears its shadow maps as a 4x surface of half the pitch; Fable II marks the
        // borders of its passes so). Any other reading of the tiles comes by `claim_pass`
        let (target_key, scale) = self.wide_twin(bus, target_key, !self.depth_only);
        self.current_samples = target_key.samples.max(1);
        // Hardware MSAA occlusion queries already count `target_key.samples` per pixel.
        let requested_samples =
            1u32 << ((bus.registers().get(reg::RB_SURFACE_INFO) >> 16) & 3).min(2);
        let sample_scale = (requested_samples / self.current_samples).max(1);
        // Counted here, listed in the report (a string per draw cost an allocation each)
        if !self.depth_only {
            self.target_formats[(target_key.format & 0xF) as usize] += 1;
        }
        let clip_cntl = bus.registers().get(reg::PA_CL_CLIP_CNTL);
        // Polygon offset moves the depth of what clipping left:
        // a draw with an offset and clipping on clips depth by the clip distances on the
        // depth before the offset, with depth clamping on (the offset depth clamped, as the
        // console does) in place of the built-in depth clipping
        let (depth_offset, depth_bias_slope) = self.polygon_offset(bus);
        let clip_unbiased = depth_offset != 0.0 && clip_cntl & CLIP_DISABLE == 0;
        let clip_unbiased = if clip_unbiased
            && (!self.context.device.clip_distance
                || !self.context.device.depth_clamp
                || interpreter_mode() != InterpreterMode::Off)
        {
            self.ignored_note(
                "polygon offset applied before depth clipping (no clip distances or depth clamp, or the interpreter)",
            );
            false
        } else {
            clip_unbiased
        };
        // Bool constants 0x4900.. (8 words), loop constants 0x4908.. (32 words)
        let r = bus.registers();
        let targets_of = |formats: &[u32]| {
            (0..MAX_TARGETS)
                .filter(|&i| formats.contains(&((r.get(reg::COLOR_INFO_REGISTERS[i]) >> 16) & 0xF)))
                .fold(0, |mask, i| mask | 1 << i)
        };
        let (mut float10_targets, mut unorm_targets) = (
            targets_of(&[
                COLOR_2_10_10_10_FLOAT,
                COLOR_2_10_10_10_FLOAT_AS_16_16_16_16,
            ]),
            targets_of(&[COLOR_2_10_10_10, COLOR_2_10_10_10_AS_16_16_16_16]),
        );
        // Restoring a 7e3 float EDRAM surface saved via FORMAT_2_10_10_10 (UE3 / Gears of War
        // saves 2:10:10:10_FLOAT EDRAM as 2:10:10:10 UNORM and draws it back into format 2): on
        // hardware the raw 10-10-10-2 bits round-trip untouched, so keep the 7e3 float range
        // instead of clamping to [0, 1].
        self.float10_restoring = false;
        if unorm_targets != 0 {
            let restoring_float10 = (0..shader::PIXEL_TEXTURES).any(|slot| {
                let base = reg::FETCH_CONSTANTS + slot * 6;
                let word1 = r.get(base + 1);
                let fmt = word1 & 0x3F;
                if fmt != FORMAT_2_10_10_10 && fmt != FORMAT_2_10_10_10_AS_16_16_16_16 {
                    return false;
                }
                let address = frey_gpu::bus::physical_address(word1 & !0xFFF);
                self.resolved
                    .get(&address)
                    .is_some_and(|res| res.float10_alias)
            });
            self.float10_restoring = restoring_float10;
            if restoring_float10 {
                float10_targets |= unorm_targets;
                unorm_targets = 0;
            }
        }
        let patch = if draw.primitive() == primitive::QUAD_PATCH {
            // Quad patches by default (Fable II's terrain shader takes a whole grid cell
            // from each patch index, its two triangles from R1.x: 0 and 2 mirror (u, v);
            // drawn as triangles the cells came out half missing)
            // Hardware tessellation (`crate::tessellation`): quad patches only, translated
            // shaders only (not the interpreter, not a debugging convention)
            let hardware = if self.patch_stages.is_some()
                && debug().patch.is_none()
                && interpreter_mode() == InterpreterMode::Off
            {
                shader::PATCH_HARDWARE
            } else {
                0
            };
            shader::PATCH_ON | debug().patch.unwrap_or(shader::PATCH_QUAD) | hardware
        } else if draw.primitive() == primitive::TRIANGLE_PATCH {
            shader::PATCH_ON | shader::PATCH_TRIANGLE
        } else {
            0
        };
        let color_control = r.get(reg::RB_COLORCONTROL);
        let alpha_to_coverage = draw_alpha_to_coverage(self.depth_only, color_control);
        let alpha_function = if !self.depth_only && color_control & ALPHA_TEST_ENABLE != 0 {
            color_control & ALPHA_FUNCTION_MASK
        } else {
            ALPHA_FUNCTION_ALWAYS
        };
        self.control = shader::ControlConstants {
            clip_unbiased_depth: clip_unbiased,
            skip_fixed_alpha_test: alpha_function == ALPHA_FUNCTION_ALWAYS,
            // Hardware-tessellated patches emit up to 1536 vertices per patch index, which
            // cannot be bounded by `3 * indices`; leave their extents as whole surface.
            capture_position: patch & shader::PATCH_HARDWARE == 0
                && self.extents.as_ref().is_some_and(|extents| extents.armed()),
            bools: r.block(BOOL_CONSTANTS),
            loops: r.block(LOOP_CONSTANTS),
            float10_targets,
            unorm_targets,
            // Debugging (env FREY_PATCH=<bits>, `shader::PATCH_*`) while the convention is settled
            patch,
            // SQ_PROGRAM_CNTL PARAM_GEN (bit 18): the pixel's position loaded into register
            // SQ_CONTEXT_MISC PARAM_GEN_POS (bits 8-15) of the pixel shader (a2xx rnndb)
            param_gen: if r.get(frey_gpu::registers::SQ_PROGRAM_CNTL) & PARAM_GEN != 0 {
                ((r.get(reg::SQ_CONTEXT_MISC) >> 8) & 0xFF) + 1
                    | if r.get(reg::PA_SU_VTX_CNTL) & PIX_CENTER_OPENGL != 0 {
                        shader::PARAM_GEN_OPENGL_CENTER
                    } else {
                        0
                    }
                    | if draw.primitive() == primitive::POINT_LIST {
                        shader::PARAM_GEN_POINT_COORD
                    } else {
                        0
                    }
            } else {
                0
            },
            // SQ_PROGRAM_CNTL PS_EXPORT_MODE (bits 27-30) bit 0: the pixel shader's depth export
            // is the depth (inferred: Gears of War 3 sets mode 3 for its depth downsampling pass
            // and 0 for occlusion boxes drawn with the same shader; freedreno writes 2 for
            // shaders without depth)
            depth_export: r.get(frey_gpu::registers::SQ_PROGRAM_CNTL) & PS_EXPORT_DEPTH != 0,
            // A fragment depth export covers every sample. Keep per-sample
            // interpolation in the rasterizer for multisampled surfaces.
            depth_output: if self.current_samples != 1
                || r.get(reg::RB_DEPTH_INFO) & DEPTH_FLOAT == 0
                || r.get(reg::RB_DEPTHCONTROL) & DEPTH_ENABLE == 0
            {
                shader::DepthOutput::Native
            } else if clip_cntl & CLIP_DISABLE == 0
                && depth_offset == 0.0
                && depth_bias_slope == 0.0
                && r.get(frey_gpu::registers::SQ_PROGRAM_CNTL) & PS_EXPORT_DEPTH == 0
            {
                // The clipped, unbiased raster depth lies in [0,1]. Its
                // E4M20 lower bound cannot increase it, allowing early rejection.
                shader::DepthOutput::Float24Less
            } else {
                shader::DepthOutput::Float24
            },
        };
        // Depth clamping on: clipping disabled, or depth clipped by the clip distances
        let clip_disabled = clip_cntl & CLIP_DISABLE != 0 || clip_unbiased;
        Ok(DrawControl {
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
        })
    }
}
