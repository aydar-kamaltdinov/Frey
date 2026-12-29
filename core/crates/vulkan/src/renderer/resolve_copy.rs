// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Copy colour targets to resolve outputs and sample those outputs as textures.
//! Transfer and draw copies must both invalidate derived views and leave the
//! destination readable by shaders. Cube layers manage their own transitions.

use super::*;
use crate::copy::Clamp;
use crate::xenos_formats::output_channels;

/// A cached crop can track a bounded list of live outputs covering the entire height.
fn cropped_memo_kind(parts: &[Part], height: u32) -> TextureMemoKind {
    let full = TextureMemoKind::Full { polled: false };
    if parts.is_empty() || parts.len() > MAX_MEMO_RESOLVE_PARTS {
        return full;
    }
    let mut sources = [0; MAX_MEMO_RESOLVE_PARTS];
    let mut rows = 0;
    for (dst, part) in sources.iter_mut().zip(parts) {
        let Source::Live(address) = part.source else {
            return full;
        };
        *dst = address;
        rows += part.rows;
    }
    if rows != height {
        return full;
    }
    TextureMemoKind::CroppedResolve {
        sources,
        count: parts.len() as u8,
    }
}

impl VulkanRenderer {
    // Transition outside the pass so the next sampling draw need not interrupt it.
    fn finish_resolve_copy(&mut self, address: u32, layout: vk::ImageLayout) {
        let resolved = self.resolved.get_mut(&address).expect("made");
        self.rec.barrier(
            resolved.image.image,
            resolved.image.aspect,
            layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    }

    /// Copies `area` of the colour target into the resolve output at `address` with
    /// `vkCmdCopyImage` when that is the same texels the draw would write. False leaves the
    /// draw path to do it. Not on the proprietary Adreno driver: it mapped fresh GPU memory
    /// for every such copy. `FREY_NO_COPY_IMAGE=1` keeps the draw path for comparisons.
    pub(super) fn transfer_copy(
        &mut self,
        source_key: TargetKey,
        address: u32,
        area: vk::Rect2D,
        delta: [i32; 2],
        scale: f32,
    ) -> Result<bool, String> {
        if self.context.device.driver_id == vk::DriverId::QUALCOMM_PROPRIETARY
            || scale != 1.0
            || source_key.samples > 1
            || env_once!("FREY_NO_COPY_IMAGE").is_some()
        {
            return Ok(false);
        }
        let source = self.target(source_key)?;
        let (src_image, src_format, src_width, src_height) = (
            source.image.image,
            source.image.format,
            source.image.width,
            source.image.height,
        );
        let src_x = area.offset.x + delta[0];
        let src_y = area.offset.y + delta[1];
        if src_x < 0
            || src_y < 0
            || src_x as u32 + area.extent.width > src_width
            || src_y as u32 + area.extent.height > src_height
        {
            return Ok(false);
        }
        let Some(dest) = self.resolved.get(&address) else {
            return Ok(false);
        };
        if dest.image.format != src_format {
            return Ok(false);
        }
        let (dst_image, dst_aspect, dst_layout) =
            (dest.image.image, dest.image.aspect, dest.layout);
        self.transition(source_key, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        // Even when the destination is already in the transfer layout (a new image just
        // cleared, or the previous band): the clear or the earlier copy must finish first.
        self.rec.barrier(
            dst_image,
            dst_aspect,
            dst_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        if dst_layout != vk::ImageLayout::TRANSFER_DST_OPTIMAL {
            self.resolved_states += 1;
        }
        let src_offset = vk::Offset3D {
            x: src_x,
            y: src_y,
            z: 0,
        };
        let dst_offset = vk::Offset3D {
            x: area.offset.x,
            y: area.offset.y,
            z: 0,
        };
        let extent = vk::Extent3D {
            width: area.extent.width,
            height: area.extent.height,
            depth: 1,
        };
        self.rec.commands(move |device, command| {
            let layer = vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(0)
                .base_array_layer(0)
                .layer_count(1);
            let region = vk::ImageCopy::default()
                .src_subresource(layer)
                .src_offset(src_offset)
                .dst_subresource(layer)
                .dst_offset(dst_offset)
                .extent(extent);
            // SAFETY: both images are in the transfer layouts, the region inside each
            unsafe {
                device.cmd_copy_image(
                    command,
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                )
            }
        });
        self.mark_written(address, area);
        self.finish_resolve_copy(address, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        self.transfer_copies += 1;
        Ok(true)
    }

    /// Copies `copy` into the resolve output at its address by drawing.
    pub(super) fn copy_by_drawing(&mut self, copy: DrawnCopy) -> Result<(), String> {
        let DrawnCopy {
            source,
            address,
            layer,
            area,
            delta,
            scale,
            gather,
            clamp,
        } = copy;
        if area.extent.width == 0 || area.extent.height == 0 {
            return Ok(());
        }
        self.end_pass(PassEnd::CopyByDrawing);
        self.passes_begun[1] += 1;
        let set = self.slot.descriptors.image_set(
            self.context.vk(),
            &mut self.slot_pools_added,
            ImageBindings::Copy(source),
            |device, pool| self.copier.set(device, pool, source, self.sampler),
        )?;
        let (target, format) = match layer {
            Some(face) => face,
            None => {
                self.mark_written(address, area);
                let resolved = self.resolved.get_mut(&address).expect("made");
                // Only colour outputs are drawn into (`resolve` makes them so)
                if !crate::copy::FORMATS.contains(&resolved.image.format) {
                    return Err(format!(
                        "copy into a {:?} resolve output at {address:08X}",
                        resolved.image.format
                    ));
                }
                if resolved.layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                    self.rec.barrier(
                        resolved.image.image,
                        resolved.image.aspect,
                        resolved.layout,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    );
                    resolved.layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    self.resolved_states += 1;
                }
                (resolved.image.view, resolved.image.format)
            }
        };
        let copier = self.copier;
        self.rec.commands(move |device, command| {
            copier.record(
                device, command, set, target, format, area, delta, scale, gather, clamp,
            )
        });
        if layer.is_none() {
            self.finish_resolve_copy(address, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        }
        // Its own pipeline layout and set were bound: draws bind theirs again
        self.last_binding = None;
        self.last_textures = None;
        Ok(())
    }

    /// Makes the outputs readable by the draw being prepared
    fn prepare_resolve_sources(&mut self, parts: &[Part]) {
        for part in parts {
            let output = self.source(part.source);
            let (image, aspect, layout) = (output.image.image, output.image.aspect, output.layout);
            if layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                self.end_pass(PassEnd::ResolveOutputSampled);
                self.rec.barrier(
                    image,
                    aspect,
                    layout,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
                self.source_mut(part.source).layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }
        }
    }

    /// A texture whose texels are already resolve outputs on the GPU: the whole output, a crop
    /// of it, or several outputs stacked into the fetch's height.
    pub(super) fn sample_resolved_texture(
        &mut self,
        address: u32,
        words: &[u32; 6],
        fetch: &FetchConstant,
        parts: &[Part],
    ) -> Result<(SampledView, TextureMemoKind), String> {
        self.prepare_resolve_sources(parts);
        let output = self.source(parts[0].source);
        let reading = OutputReading::of(
            fetch.format,
            output.image.format,
            output.float10_alias && !self.float10_restoring,
        );
        let swizzle = (words[3] >> 1) & 0xFFF;
        // A tiled 2:10:10:10 fetch may span both native and byte-packed rows.
        // For these crops every band enters the image in memory channel order.
        let mixed = parts.len() > 1
            && texture_bind::word_2101010(
                fetch.format,
                output.image.format,
                output.memory.texel_bytes,
            )
            && parts[1..].iter().any(|part| {
                let other = self.source(part.source);
                other.image.format != output.image.format || other.swapped != output.swapped
            });
        let (convert, channels) = if mixed {
            (
                CropConversion::Words2101010,
                Some(output_channels(swizzle, false)),
            )
        } else {
            (
                CropConversion::Uniform(reading.conversion(output.swapped, words[0] >> 2)),
                reading.channels(swizzle, output.swapped),
            )
        };

        // A texture smaller than the output (its pitch padded: Gears of War's 322-wide bloom in
        // a 352-wide output) or made of rows of outputs is copied together at its size
        let whole = convert == CropConversion::Uniform(Clamp::None)
            && parts.len() == 1
            && parts[0].source == Source::Live(address)
            && (fetch.width, fetch.height) == (output.image.width, output.image.height);
        let (views, kind) = if whole {
            let views = Views::of(&output.image);
            (views, TextureMemoKind::WholeResolve(address))
        } else {
            let (width, height) = (fetch.width, fetch.height);
            let views = self.cropped_texture_with(address, parts, width, height, false, convert)?;
            (views, cropped_memo_kind(parts, height))
        };

        // Gamma channels (sign 3 on X, Y and Z) decode to linear as with textures in memory:
        // Gears of War 3's menu draws a picture into an 8:8:8:8 surface in gamma space and
        // reads its output so (read undecoded the menu came out white)
        let gamma = convert == CropConversion::Uniform(Clamp::None)
            && ((words[0] >> 2) & GAMMA_RGB_MASK) == GAMMA_RGB;
        let mut view = self.gamma_view(views, gamma);
        if let Some(channels) = channels {
            view = self.channel_view(view, channels)?;
        }
        Ok((view, kind))
    }
}

/// Signs refer to memory channels. Convert in image order before the view
/// swizzles them, so repeated selectors and constant zero/one stay correct.
fn biased_channels(field: u32, swapped: bool) -> Clamp {
    use crate::texture_sign::{signs, Sign};
    let mut channels = signs(field);
    if swapped {
        channels.swap(0, 2);
    }
    let mut mask = 0;
    for (i, sign) in channels.into_iter().enumerate() {
        if sign == Sign::Biased {
            mask |= 1 << i;
        }
    }
    match mask {
        0 => Clamp::None,
        _ => Clamp::Biased(mask),
    }
}

/// What a texture fetch takes the words of a resolve output for
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputReading {
    /// The image as it is, with its own channels
    Image,
    /// Normalized channels picked by the fetch's swizzle after per-channel bias
    Channels { has_alpha: bool },
    /// The bits of 7e3 values. A 7e3 surface resolved as 2:10:10:10 is kept as its values
    /// (`float10_alias`), but Gears of War 3's final pass decodes the scene's exponent and
    /// mantissa itself: given the values its menu came out bright, flat and cyan. Only a draw
    /// restoring the surface reads the values (`float10_restoring`)
    Float7e3Bits,
    /// 8:8:8:8 words taken for 2:10:10:10 fields. Halo Reach lights debris into a 7e3 surface,
    /// resolves its tiles as 8:8:8:8 with the rest of the scene and decodes the 7e3 bits
    /// itself (given bytes the debris came out coloured)
    Word2101010,
}

impl OutputReading {
    /// `float10_bits`: the output keeps 7e3 values and this draw wants their bits
    fn of(fetch_format: u32, output: vk::Format, float10_bits: bool) -> Self {
        let bytes = output == vk::Format::R8G8B8A8_UNORM;
        match fetch_format {
            FORMAT_2_10_10_10 | FORMAT_2_10_10_10_AS_16_16_16_16 if float10_bits => {
                Self::Float7e3Bits
            }
            FORMAT_2_10_10_10 | FORMAT_2_10_10_10_AS_16_16_16_16 if bytes => Self::Word2101010,
            // Halo 4 reconstructs normals from biased XY in a native 2:10:10:10 resolve.
            FORMAT_2_10_10_10 | FORMAT_2_10_10_10_AS_16_16_16_16
                if output == vk::Format::A2B10G10R10_UNORM_PACK32 =>
            {
                Self::Channels { has_alpha: true }
            }
            FORMAT_8_8_8_8 | FORMAT_4_4_4_4 if bytes => Self::Channels { has_alpha: true },
            FORMAT_5_6_5 if bytes => Self::Channels { has_alpha: false },
            _ => Self::Image,
        }
    }

    /// The copy that brings the output's words into the fetch's format
    fn conversion(self, swapped: bool, sign: u32) -> Clamp {
        match self {
            Self::Image => Clamp::None,
            Self::Channels { .. } => biased_channels(sign, swapped),
            Self::Float7e3Bits => Clamp::Float7e3Bits,
            Self::Word2101010 if swapped => Clamp::SwappedWord8888As2101010,
            Self::Word2101010 => Clamp::Word8888As2101010,
        }
    }

    /// Where each component comes from, None for the image's own channels
    fn channels(self, swizzle: u32, swapped: bool) -> Option<[u32; 4]> {
        const W: u32 = 3;
        const ONE: u32 = 5;
        match self {
            Self::Image | Self::Float7e3Bits => None,
            Self::Channels { has_alpha } => {
                let channels = output_channels(swizzle, swapped);
                Some(channels.map(|c| if c == W && !has_alpha { ONE } else { c }))
            }
            // The copy already has memory's component order
            Self::Word2101010 => Some(output_channels(swizzle, false)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_complete_live_crops_track_their_sources() {
        let part = |source| Part {
            source,
            from_y: 0,
            to_y: 0,
            rows: 4,
        };
        let live = [part(Source::Live(7)), part(Source::Live(3))];
        let TextureMemoKind::CroppedResolve { sources, count } = cropped_memo_kind(&live, 8) else {
            panic!("expected a tracked crop")
        };
        assert_eq!(&sources[..count as usize], &[7, 3]);
        let packed = [part(Source::Packed(7))];
        let many = vec![part(Source::Live(1)); MAX_MEMO_RESOLVE_PARTS + 1];
        for (parts, height) in [
            (&live[..], 9),
            (&packed[..], 4),
            (&[], 0),
            (&many[..], many.len() as u32 * 4),
        ] {
            assert!(matches!(
                cropped_memo_kind(parts, height),
                TextureMemoKind::Full { polled: false }
            ));
        }
    }

    #[test]
    fn the_fetch_format_decides_how_an_outputs_words_are_read() {
        const BYTES: vk::Format = vk::Format::R8G8B8A8_UNORM;
        const PACKED: vk::Format = vk::Format::A2B10G10R10_UNORM_PACK32;
        const HALF: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
        const XYZW: u32 = 0o3210;
        let opaque = OutputReading::Channels { has_alpha: false };
        let full = OutputReading::Channels { has_alpha: true };
        for (fetch, output, float10_bits, expected) in [
            (FORMAT_8_8_8_8, BYTES, false, full),
            (FORMAT_4_4_4_4, BYTES, true, full),
            (FORMAT_5_6_5, BYTES, false, opaque),
            (FORMAT_8_8_8_8, HALF, false, OutputReading::Image),
            (FORMAT_2_10_10_10, PACKED, false, full),
            (FORMAT_2_10_10_10_AS_16_16_16_16, PACKED, false, full),
            (FORMAT_2_10_10_10, HALF, false, OutputReading::Image),
            (FORMAT_2_10_10_10, HALF, true, OutputReading::Float7e3Bits),
            (FORMAT_2_10_10_10, BYTES, true, OutputReading::Float7e3Bits),
            (
                FORMAT_2_10_10_10_AS_16_16_16_16,
                BYTES,
                false,
                OutputReading::Word2101010,
            ),
        ] {
            assert_eq!(OutputReading::of(fetch, output, float10_bits), expected);
        }
        assert_eq!(full.channels(XYZW, true), Some(output_channels(XYZW, true)));
        assert_eq!(opaque.channels(XYZW, false).unwrap()[3], 5);
        // Bias X and W in memory, even when the image keeps X in blue.
        let xw = 0b10_00_00_10;
        assert_eq!(full.conversion(false, xw), Clamp::Biased(0b1001));
        assert_eq!(full.conversion(true, xw), Clamp::Biased(0b1100));
        assert_eq!(full.conversion(false, GAMMA_RGB), Clamp::None);
        assert_eq!(OutputReading::Image.conversion(false, xw), Clamp::None);
        // Swapped words are put in order by the copy, not by the view
        let word = OutputReading::Word2101010;
        assert_eq!(word.conversion(true, 0), Clamp::SwappedWord8888As2101010);
        assert_eq!(word.channels(XYZW, true), word.channels(XYZW, false));
    }
}
