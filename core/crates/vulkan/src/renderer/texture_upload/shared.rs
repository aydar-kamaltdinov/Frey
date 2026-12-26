// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Read tiled texels and compressed blocks in the decoder itself. The fallback
//! writes the original bytes into the slot and executes the same shader.
use super::*;
use crate::texture_decode::Pass;

impl GuestContext<'_> {
    fn shared_decode(&self) -> Option<(Output, u32)> {
        let f = self.fetch;
        let l = self.layout;
        if !l.face_stride.is_multiple_of(4) || !l.bytes.is_multiple_of(4) {
            return None;
        }
        if let Some((bits, compressed)) = l.sign_conv {
            let format = crate::texture_sign::converted_format(bits);
            return (compressed
                && l.sign & 0x55 == 0
                && TextureDecoder::decodes(f.format)
                && crate::texture_sign::converted_bytes(format) == 8)
                .then_some((Output::Snorm16 { signs: l.sign }, 8));
        }
        let swizzle = l.swizzle;
        if TextureDecoder::decodes(f.format) {
            return Some((Output::Rgba8 { swizzle }, 4));
        }
        if f.tiled && f.format == FORMAT_8_8_8_8 && env_once!("FREY_CHECK_MIPS").is_none() {
            return Some((Output::TiledRgba8 { swizzle }, 4));
        }
        if l.cube {
            return None;
        }
        let (unit, _, _) = typed_texels(f.format)?;
        if !matches!(unit, 4 | 8 | 16)
            || f.format == FORMAT_24_8_FLOAT
            || (!f.tiled && f.endian == 0)
        {
            return None;
        }
        Some((
            Output::Words {
                log_words: (unit / 4).ilog2(),
            },
            unit,
        ))
    }
}

impl VulkanRenderer {
    pub(super) fn shared_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        g: &GuestContext<'_>,
    ) -> Option<Result<(SampledView, TextureMemoKind), String>> {
        self.guest_ram.as_ref()?;
        if self.texture_dump.is_some() || !self.texture_writable_early(&g.upload.key) {
            return None;
        }
        let (output, unit) = g.shared_decode()?;
        let l = g.layout;
        let source = self.slot.upload.used();
        let size = u64::from(l.width) * u64::from(l.height) * u64::from(unit) * u64::from(l.faces);
        let target = source + u64::from(l.bytes).next_multiple_of(256);
        let bytes = target - source + size;
        if target + size > UPLOAD_BYTES {
            return None;
        }
        let tail = match output {
            Output::Words { .. } => (0, 0),
            _ => packed_base_offset(g.words, l.width, l.height)
                .map_or((0, 0), |(x, y)| (x / l.block, y / l.block)),
        };
        let pass = Pass {
            cube_stride_words: l.cube.then_some(l.face_stride / 4),
            source_word: (source / 4) as u32,
            target_word: (target / 4) as u32,
            blocks_x: l.blocks_x,
            blocks_y: l.blocks_y,
            width: l.width,
            height: l.height,
            format: g.fetch.format,
            output,
            tiled: g.fetch.tiled,
            tail,
            pitch_blocks: l.pitch_blocks,
            endian: g.fetch.endian,
            words: l.bytes / 4,
        };
        let read = Some(ImageRead::Compute(self.borrow_words(
            bus,
            g.address,
            [pass],
        )?));
        self.slot.upload.try_reserve(bytes, bytes)?;
        if !matches!(output, Output::Words { .. }) {
            self.record_gpu_texels(g.fetch.format, size);
        }
        let typed = match output {
            Output::Words { .. } => {
                let (_, format, replicate) = typed_texels(g.fetch.format)?;
                Some((format, 1, replicate))
            }
            Output::Snorm16 { .. } => Some((
                crate::texture_sign::converted_format(l.sign_conv?.0),
                l.mips.levels,
                false,
            )),
            _ => None,
        };
        if let Some((format, levels, replicate)) = typed {
            let rows = TypedSource::Rows {
                offset: target,
                pitch: 0,
                read,
            };
            let view = self.upload_typed_texture(g, rows, format, levels, replicate);
            return Some(view.map(|v| self.texture_memory_result(v, &g.upload.key, g.words)));
        }
        self.early_uploads += 1;
        Some(self.place_rgba_image(bus, g, target, g.upload.needs_image(), true, read))
    }
}
