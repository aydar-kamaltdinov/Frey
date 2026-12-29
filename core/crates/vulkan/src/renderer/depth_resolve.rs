// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Depth resolves from EDRAM into numeric and packed texture storage.

use ash::vk;
use frey_gpu::bus::GpuBus;

use super::resolve_pass::{
    color_resolve_span, destination_past_edge, resolve_output_rect, ColorResolveSpan,
};
use super::{debug, Image, PassEnd, Resolved, VulkanRenderer, DEPTH_FLOAT};
use crate::geometry_state::reg;
use crate::resolve_memory::{Layout, Ranges};
use crate::slot_descriptors::ImageBindings;
use crate::xenos_formats::{scissor_point, window_offset, DEPTH_STENCIL, RESOLVE_SWAP_RED_BLUE};

impl VulkanRenderer {
    /// A depth resolve (RB_COPY_CONTROL source 4): the depth target's scissored region goes to
    /// an R32 float image at the destination, sampled as the 24_8 texture there (NFS MW's
    /// 1600×1600 shadow map). The companion RGBA8 image holds the packed
    /// depth and stencil for byte fetches and CPU reads.
    pub(super) fn resolve_depth(
        &mut self,
        bus: &mut dyn GpuBus,
        rect: vk::Rect2D,
        crop: [u32; 2],
    ) -> Result<(), String> {
        let dest_base = bus.registers().get(reg::RB_COPY_DEST_BASE) & !0xFFF;
        let pitch_register = bus.registers().get(reg::RB_COPY_DEST_PITCH);
        let (dest_width, dest_height) = (pitch_register & 0x3FFF, (pitch_register >> 16) & 0x3FFF);
        let pitch = bus.registers().get(reg::RB_SURFACE_INFO) & 0x3FFF;
        let samples = self.surface_samples(bus);
        let depth_key = Self::depth_key_now(bus, pitch, samples);
        let base = depth_key.base;
        if dest_base == 0 || dest_width == 0 || dest_height == 0 {
            return Ok(());
        }
        if !self.has_depth_image(depth_key) {
            self.ignored_note("depth resolve of a depth target never drawn skipped");
            return Ok(());
        }
        let (address, crop) = destination_past_edge(
            frey_gpu::bus::physical_address(dest_base),
            [dest_width, dest_height],
            crop,
            4,
        );
        let Some(ColorResolveSpan {
            width: image_width,
            height: image_height,
            copy_width: width,
            copy_height: height,
        }) = color_resolve_span(dest_width, dest_height, crop, rect.extent)
        else {
            self.ignored_note("depth resolve of an empty area skipped");
            return Ok(());
        };
        let (top_left, bottom_right) = (
            scissor_point(bus.registers().get(reg::PA_SC_WINDOW_SCISSOR_TL)),
            scissor_point(bus.registers().get(reg::PA_SC_WINDOW_SCISSOR_BR)),
        );
        let (wx, wy) = window_offset(bus.registers().get(reg::PA_SC_WINDOW_OFFSET));
        let source_x = rect.offset.x as u32;
        let source_y = rect.offset.y as u32;
        self.end_pass(PassEnd::ResolveDepth);
        self.depth_color.prepare_resolve(&self.context)?;
        // Sampled by the drawing that writes both outputs
        let source_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let resolve_rect = vk::Rect2D {
            offset: vk::Offset2D {
                x: source_x as i32,
                y: source_y as i32,
            },
            extent: vk::Extent2D { width, height },
        };
        if samples > 1 {
            self.resolve_msaa_depth(depth_key, resolve_rect, source_layout)?;
        } else {
            self.depth_rows(depth_key, source_y.saturating_add(height))?;
            // What another image holds of the depth's tiles comes into it first
            self.claim_depth_read(depth_key, resolve_rect)?;
            self.depth_target(depth_key, source_layout)?;
        }
        // A band of a larger depth output (`Layout::place`), as colour bands are
        let written = Layout {
            base: address,
            pitch: dest_width,
            height: crop[1] + height,
            texel_bytes: 4,
        };
        let band = self.resolve_band(
            &written,
            crop[0] + width,
            vk::Format::R32_SFLOAT,
            image_width,
            image_height,
            (wx, wy),
            false,
        );
        if debug().log_resolves && self.log.len() < 4000 {
            self.log.push(format!(
                "depth resolve dest {address:08X} {dest_width}x{dest_height} band {band:X?} source ({source_x},{source_y}) copy {width}x{height} scissor {top_left:?}-{bottom_right:?} window ({wx},{wy}) depth base {base:03X} pitch {pitch}"
            ));
        }
        let (address, dest_x, dest_y) = band.unwrap_or((address, 0, 0));
        let (dest_x, dest_y) = (dest_x + crop[0], dest_y + crop[1]);
        let (bound_w, bound_h) = match band {
            Some(_) => {
                let image = &self.resolved[&address].image;
                (image.width, image.height)
            }
            None => (image_width, image_height),
        };
        let Some(area) = resolve_output_rect(dest_x, dest_y, width, height, bound_w, bound_h)
        else {
            return Err("depth resolve rectangle outside its output image".into());
        };
        let (width, height) = (area.extent.width, area.extent.height);
        let info = bus.registers().get(reg::RB_COPY_DEST_INFO);
        let tiled = info & (1 << 3) == 0;
        let copied_end = written.copied_watch_end(crop, [width, height], tiled);
        self.settle_exports_in(bus, (written.base, copied_end))?;
        self.drain_overlapping_writebacks(
            bus,
            address,
            image_width.saturating_mul(image_height).saturating_mul(4),
        );
        self.ensure_resolve_output(
            address,
            image_width,
            image_height,
            vk::Format::R32_SFLOAT,
            4,
            band.is_some(),
            true,
        )?;
        self.prepare_resolve_write(bus, address, info, true)?;
        let output_version = self.mark_written(address, area);
        let floating = bus.registers().get(reg::RB_DEPTH_INFO) & DEPTH_FLOAT != 0;
        // An RGBA8 fetch of the same memory needs the stored depth/stencil bits, rather than
        // (z,0,0,1) from the numeric R32 view. Preserve them now, before EDRAM is reused.
        self.ensure_packed_depth(address, output_version)?;
        let swapped = info & RESOLVE_SWAP_RED_BLUE != 0;
        self.packed_depth.get_mut(&address).expect("made").swapped = swapped;
        if samples > 1 {
            let dst = self
                .msaa_depth_resolved
                .get_mut(&depth_key)
                .expect("resolved above");
            let old_layout = dst.layout;
            if old_layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                dst.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                self.rec.barrier(
                    dst.image.image,
                    DEPTH_STENCIL,
                    old_layout,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            }
        } else {
            self.depth_target(depth_key, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        }
        let [depth, stencil] = self.depth_views(depth_key)?;
        let set = self.slot.descriptors.image_set(
            self.context.vk(),
            &mut self.slot_pools_added,
            ImageBindings::Depth { depth, stencil },
            |device, pool| self.depth_color.set(device, pool, depth, stencil),
        )?;
        let packed = self.packed_depth.get_mut(&address).expect("made");
        self.rec.barrier(
            packed.image.image,
            packed.image.aspect,
            packed.layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
        let delta = [
            source_x as i32 - area.offset.x,
            source_y as i32 - area.offset.y,
        ];
        let (pipeline, view) = (self.depth_color, packed.image.view);
        let numeric = {
            let resolved = self.resolved.get_mut(&address).expect("inserted");
            self.rec.barrier(
                resolved.image.image,
                resolved.image.aspect,
                resolved.layout,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
            resolved.layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
            self.resolved_states += 1;
            resolved.image.view
        };
        self.packed_depth_uses.entry(address).or_default()[0] += 1;
        // One drawing writes the numeric depth and its packed depth-stencil bits
        self.rec.commands(move |device, command| {
            pipeline.record_resolve(
                device, command, set, view, numeric, area, floating, samples, delta,
            );
        });
        self.rec.barrier(
            packed.image.image,
            packed.image.aspect,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        packed.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        packed.version = output_version;
        let resolved = self.resolved.get_mut(&address).expect("inserted");
        self.rec.barrier(
            resolved.image.image,
            resolved.image.aspect,
            resolved.layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        self.resolved_states += 1;
        self.last_binding = None;
        self.last_textures = None;
        self.resolves += 1;
        let ranges = written.copied_ranges(crop, [width, height], tiled, info & 3);
        self.publish_resolve_rect(bus, address, info, area, ranges);
        Ok(())
    }

    /// Match the RGBA8 companion to the numeric depth output. An unchanged
    /// size must preserve prior bands. A resized output starts entirely clear.
    fn ensure_packed_depth(&mut self, address: u32, version: u64) -> Result<(), String> {
        let numeric = &self.resolved[&address].image;
        let (width, height) = (numeric.width, numeric.height);
        let fits = |image: &Image| image.width == width && image.height == height;
        if self
            .packed_depth
            .get(&address)
            .is_some_and(|p| fits(&p.image))
        {
            return Ok(());
        }

        // Reuse storage only. The previous layout orders the clear after any
        // earlier reads on the queue, even when the previous draw is in flight.
        let (image, layout) = match self.spare_packed_depth.take_if(|(image, _)| fits(image)) {
            Some(spare) => spare,
            None => {
                let image = self
                    .context
                    .image(
                        width,
                        height,
                        vk::Format::R8G8B8A8_UNORM,
                        vk::ImageUsageFlags::SAMPLED
                            | vk::ImageUsageFlags::COLOR_ATTACHMENT
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | vk::ImageUsageFlags::TRANSFER_SRC,
                        vk::ImageAspectFlags::COLOR,
                    )
                    .map_err(|error| error.to_string())?;
                (image, vk::ImageLayout::UNDEFINED)
            }
        };
        self.clear_color_image(image.image, layout);
        let memory = Layout {
            base: address,
            pitch: width,
            height,
            texel_bytes: 4,
        };
        let mut output = Resolved::new(
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            version,
            memory,
        );
        output.stale = Ranges::default();
        self.set_packed_depth(address, output);
        Ok(())
    }

    /// The bits it replaces stay with their output while that one is parked
    pub(super) fn set_packed_depth(&mut self, address: u32, bits: Resolved) {
        let Some(old) = self.packed_depth.insert(address, bits) else {
            return;
        };
        let owner = self
            .parked
            .iter()
            .find(|(key, output)| key.0 == address && output.version == old.version);
        let unused = match owner {
            Some((&key, _)) => self.parked_depth.insert(key, old).map(|bits| bits.image),
            None => self
                .spare_packed_depth
                .replace((old.image, old.layout))
                .map(|(image, _)| image),
        };
        if let Some(image) = unused {
            self.discard_image(image);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::coverage_tests::rectangle_bus;
    use super::*;

    #[test]
    fn depth_format_alias_loads_both_planes_only_for_single_sample_images() {
        use super::super::edram_claims::Holder;
        use frey_gpu::edram::tiles::{Access, Planes, Tiles};

        let mut bus = rectangle_bus(80, 16);
        for samples in [1, 4] {
            bus.registers.set(reg::RB_DEPTH_INFO, 1);
            let a = Holder::Depth(VulkanRenderer::depth_key_now(&mut bus, 80, samples));
            bus.registers.set(reg::RB_DEPTH_INFO, 1 | DEPTH_FLOAT);
            let b = Holder::Depth(VulkanRenderer::depth_key_now(&mut bus, 80, samples));
            let mut tiles = Tiles::new();
            tiles.claim(
                a,
                [1],
                Access::planes(Planes::WORD, Planes::WORD),
                &[1],
                Planes::WORD,
            );
            let read = tiles.claim(
                b,
                [1],
                Access::planes(Planes::WORD, Planes::NONE),
                &[],
                Planes::NONE,
            );
            if samples == 1 {
                assert_eq!(read.loads.len(), 1);
                assert_eq!(read.loads[0].image, Some(a));
                assert_eq!(read.loads[0].image_planes, Planes::WORD);
            } else {
                assert_eq!(a, b);
                assert!(read.loads.is_empty());
            }
        }
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn switching_depth_format_reinterprets_the_same_edram_words() {
        use frey_gpu::edram::format::DepthFormat;

        const DEST: u32 = 0x4000;
        const SIDE: u32 = 32; // Partial tile, so the clear lives in the image.
        const ORIGINAL: u32 = 0xE000_00A5;
        const PATCH: u32 = 0xD000_005A;
        let area = vk::Rect2D::default().extent(vk::Extent2D {
            width: SIDE,
            height: SIDE,
        });
        for initial in [0, DEPTH_FLOAT] {
            let mut renderer = VulkanRenderer::new().unwrap();
            let mut bus = rectangle_bus(SIDE, SIDE);
            bus.registers.set(reg::RB_COPY_DEST_BASE, DEST);
            bus.registers
                .set(reg::RB_COPY_DEST_PITCH, SIDE | (SIDE << 16));
            let target = renderer.color_target(&mut bus).unwrap();
            for (width, clear, format) in [
                (SIDE, ORIGINAL, initial),
                (SIDE / 2, PATCH, initial ^ DEPTH_FLOAT),
            ] {
                let mut rect = area;
                rect.extent.width = width;
                bus.registers.set(reg::RB_DEPTH_INFO, 1 | format);
                bus.registers.set(reg::RB_DEPTH_CLEAR, clear);
                renderer
                    .clear_rect(&mut bus, target, rect, false, true)
                    .unwrap();

                // Same base, pitch and samples, now interpreted in the other format.
                let other = format ^ DEPTH_FLOAT;
                bus.registers.set(reg::RB_DEPTH_INFO, 1 | other);
                renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
                renderer.finish().unwrap();
                let read = |image: &Resolved| {
                    renderer
                        .context
                        .read_image(&image.image, image.layout)
                        .unwrap()
                };
                let packed = read(&renderer.packed_depth[&DEST]);
                let numeric = read(&renderer.resolved[&DEST]);
                for x in [0, SIDE - 1] {
                    let expected = if x < width { clear } else { ORIGINAL };
                    let at = x as usize * 4;
                    assert_eq!(&packed[at..at + 4], &expected.to_le_bytes());
                    let actual = f32::from_le_bytes(numeric[at..at + 4].try_into().unwrap());
                    let (z, _) = DepthFormat::from_field(other >> 16).decode(expected);
                    assert!((actual - z).abs() <= f32::EPSILON, "{actual} vs {z}");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn packed_depth_stays_with_its_output_across_sizes() {
        const BASE: u32 = 0x4000;
        const SIDE: u32 = 32;
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = rectangle_bus(SIDE, SIDE);
        for (reg, value) in [
            (reg::RB_DEPTH_INFO, DEPTH_FLOAT | 1),
            (reg::RB_DEPTH_CLEAR, 0xE000_00A5), // E4M20 .5, stencil A5.
            (reg::RB_COPY_DEST_BASE, BASE),
            (reg::RB_COPY_DEST_PITCH, SIDE | (SIDE << 16)),
        ] {
            bus.registers.set(reg, value);
        }
        let target = renderer.color_target(&mut bus).unwrap();
        let area = vk::Rect2D::default().extent(vk::Extent2D {
            width: SIDE,
            height: SIDE,
        });
        renderer
            .clear_rect(&mut bus, target, area, false, true)
            .unwrap();
        renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
        let original = renderer.packed_depth[&BASE].image.image;

        let ensure = |r: &mut VulkanRenderer, width| {
            r.ensure_resolve_output(BASE, width, SIDE, vk::Format::R32_SFLOAT, 4, false, true)
                .unwrap();
            r.ensure_packed_depth(BASE, r.resolved[&BASE].version)
                .unwrap();
            r.packed_depth[&BASE].image.image
        };
        let read = |r: &mut VulkanRenderer| {
            r.finish().unwrap();
            let packed = &r.packed_depth[&BASE];
            r.context.read_image(&packed.image, packed.layout).unwrap()
        };
        assert_eq!(ensure(&mut renderer, SIDE), original);
        let pixels = (SIDE * SIDE) as usize;
        assert_eq!(read(&mut renderer), [0xA5u8, 0, 0, 0xE0].repeat(pixels));

        assert_ne!(ensure(&mut renderer, 2 * SIDE), original);
        assert_eq!(read(&mut renderer), vec![0; 2 * pixels * 4]);
        assert_eq!(ensure(&mut renderer, SIDE), original);
        assert_eq!(read(&mut renderer), [0xA5u8, 0, 0, 0xE0].repeat(pixels));
    }
}
