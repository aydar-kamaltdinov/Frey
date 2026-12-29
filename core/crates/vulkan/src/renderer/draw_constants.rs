// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Vertex and pixel constant blocks for one draw.

use super::*;

use crate::constant_blocks::{Asked, BlockUse, ControlWords};

/// Vertex blocks end with texture gains, pixel blocks start with the header
/// and gains. Reserve the used prefix but keep the full descriptor in bounds.
fn block_vectors(stage: Stage, read: u32, textures: u32, flags: bool) -> (u32, u32) {
    use shader::{
        PIXEL_STAGE_FIRST, PIXEL_TEXTURE_GAIN_FIRST, PIXEL_UNIFORM_VECTORS, TEXTURE_GAIN_FIRST,
        UNIFORM_VECTORS,
    };
    let gains = u32::BITS - textures.leading_zeros();
    match stage {
        Stage::Vertex if gains == 0 && !flags => (read.max(1), UNIFORM_VECTORS),
        Stage::Vertex => (TEXTURE_GAIN_FIRST + gains, UNIFORM_VECTORS),
        Stage::Pixel if read == 0 => (PIXEL_TEXTURE_GAIN_FIRST + gains, PIXEL_UNIFORM_VECTORS),
        Stage::Pixel => (PIXEL_STAGE_FIRST + read, PIXEL_UNIFORM_VECTORS),
    }
}

impl VulkanRenderer {
    fn upload_constants(
        &mut self,
        stage: Stage,
        key: u64,
        read: u32,
        asked: &Asked<'_>,
        last: &mut LastConstants,
    ) -> Result<(), String> {
        let (advance, capacity) = block_vectors(stage, read, asked.textures, asked.reads_flags());
        let offset = self.reserve_with_tail(u64::from(advance) * 16, u64::from(capacity) * 16)?;
        let at = |vector: u32| offset + u64::from(vector) * 16;
        let upload = &mut self.slot.upload;
        if asked.reads_flags() {
            let vector = match stage {
                Stage::Vertex => shader::VERTEX_FLAGS_VECTOR,
                Stage::Pixel => shader::PIXEL_FLAGS_VECTOR,
            };
            // The loop counts' vector follows the flags'
            upload.write(at(vector), word_bytes(asked.flags.as_flattened()));
        }
        let (block, constants_first, gains_first, index) = match stage {
            Stage::Vertex => (&mut last.vertex, 0, shader::TEXTURE_GAIN_FIRST, 0),
            Stage::Pixel => {
                upload.write(at(shader::PIXEL_ALPHA_TEST_VECTOR), word_bytes(&last.test));
                upload.write(
                    at(shader::PIXEL_COLOR_BIAS_VECTOR),
                    word_bytes(&last.color_bias),
                );
                (
                    &mut last.pixel,
                    shader::PIXEL_STAGE_FIRST,
                    shader::PIXEL_TEXTURE_GAIN_FIRST,
                    1,
                )
            }
        };
        for slot in asked.texture_slots() {
            upload.write(
                at(gains_first + slot as u32),
                word_bytes(&block.texture_gains[slot]),
            );
        }

        // Translation builds runs from the same 256-bit mask used for reuse.
        // Both the register slice and the CPU mirror cover that entire stage.
        let mut written = 0;
        if let Ok(shader) = &self.shaders[&key] {
            for &(first, count) in &shader.interface().constant_runs {
                debug_assert!(first + count <= read);
                let start = first as usize * 4;
                let end = start + count as usize * 4;
                let words = &mut block.data[start..end];
                upload.write_constant_run(
                    at(constants_first + first),
                    asked.constants,
                    start,
                    words,
                );
                written += words.len() as u64;
            }
        }
        block.wrote(asked, offset);
        self.constant_blocks += 1;
        self.constant_words += written;
        self.constant_stage_words[index] += written;
        Ok(())
    }

    /// Uploads the vertex and pixel constant blocks this draw's shaders read, or reuses the
    /// blocks still in the upload buffer when those vectors are unchanged. Each binding covers
    /// its full block; only the vectors that stage reads are written.
    ///
    /// The alpha test and the colour bias share the pixel block's header. A change there
    /// invalidates that block and leaves cached pixel constants in place for a later colour draw.
    pub(super) fn bind_draw_constants(
        &mut self,
        bus: &mut dyn GpuBus,
        vertex: u64,
        pixel: u64,
        programs: Option<[u32; 2]>,
        alpha_function: u32,
    ) -> Result<(u64, u64), String> {
        let info = |key: u64| {
            self.shaders[&key].as_ref().map_or(
                (0, [0u64; 4], 0u32, 0u32, ControlWords::default()),
                |shader| {
                    let interface = shader.interface();
                    (
                        interface.constants,
                        interface.constants_used,
                        interface.texture_mask,
                        interface.colors,
                        [interface.flags, interface.loop_counts],
                    )
                },
            )
        };
        let (vertex_read, vertex_used, vertex_tex_mask, _, vertex_flags) = info(vertex);
        let (pixel_read, pixel_used, pixel_tex_mask, pixel_colors, pixel_flags) = info(pixel);
        let reads_pixel_header = programs.is_some() || pixel_colors != 0;
        let registers = bus.registers();
        let shader_lod_bias = self.context.device.sampler_lod_bias_in_shader.is_some();
        let fetch_texture_uniform = |constant: usize| {
            let base = reg::FETCH_CONSTANTS + constant as u32 * 6;
            let mut gains = fetch_gain_bits(
                registers.get(base),
                registers.get(base + 1),
                registers.get(base + 3),
            );
            if shader_lod_bias {
                crate::sampler_cache::pack_sampler_lod_bias(&mut gains, registers.get(base + 4));
            }
            gains
        };
        let dirty = registers.take_constant_dirty();
        let stage_words = shader::STAGE_CONSTANTS * 4;
        // Move only the box while uploads borrow the renderer. Both stage mirrors stay in place.
        let mut last = self.last_constants.take().unwrap_or_default();
        let vertex_asked = Asked {
            submission: self.submissions,
            written: &dirty[..4],
            constants: registers.range(reg::FLOAT_CONSTANTS, stage_words),
            vectors: &vertex_used,
            textures: vertex_tex_mask,
            flags: self.control.stage_words(Stage::Vertex),
            flags_read: vertex_flags,
        };
        let pixel_asked = Asked {
            submission: self.submissions,
            written: &dirty[4..8],
            constants: registers.range(reg::FLOAT_CONSTANTS + stage_words, stage_words),
            vectors: &pixel_used,
            textures: pixel_tex_mask,
            flags: self.control.stage_words(Stage::Pixel),
            flags_read: pixel_flags,
        };
        // Depth-only draws that ignore the header can keep a previous colour block.
        if reads_pixel_header {
            let test = [
                (alpha_function as f32).to_bits(),
                registers.get(reg::RB_ALPHA_REF),
                (self.control.float10_targets as f32).to_bits(),
                (self.control.unorm_targets as f32).to_bits(),
            ];
            let color_bias = if self.depth_only {
                [1.0f32.to_bits(); MAX_TARGETS]
            } else {
                reg::COLOR_INFO_REGISTERS.map(|reg| color_exp_scale(registers.get(reg)).to_bits())
            };
            if last.test != test || last.color_bias != color_bias {
                last.pixel.invalidate();
                last.test = test;
                last.color_bias = color_bias;
            }
        }
        let vs = last.vertex.check(&vertex_asked, fetch_texture_uniform);
        let ps = last.pixel.check(&pixel_asked, fetch_texture_uniform);
        let upload_vertex = vs == BlockUse::Upload;
        let upload_pixel = ps == BlockUse::Upload;
        if upload_vertex || upload_pixel {
            self.constant_stage_changes[upload_vertex as usize + 2 * upload_pixel as usize] += 1;
        } else {
            self.constants_reused += 1;
            if vs == BlockUse::EqualValues || ps == BlockUse::EqualValues {
                self.constants_reused_by_values += 1;
            }
        }
        if upload_vertex {
            self.upload_constants(Stage::Vertex, vertex, vertex_read, &vertex_asked, &mut last)?;
        }
        if upload_pixel {
            self.upload_constants(Stage::Pixel, pixel, pixel_read, &pixel_asked, &mut last)?;
        }
        let offsets = (last.vertex.offset, last.pixel.offset);
        self.last_constants = Some(last);
        Ok(offsets)
    }
}
