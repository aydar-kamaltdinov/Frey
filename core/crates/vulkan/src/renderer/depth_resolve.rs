// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Depth resolves from EDRAM into numeric and packed texture storage.

use ash::vk;
use frey_gpu::bus::GpuBus;

use super::{debug, PassEnd, Resolved, VulkanRenderer, DEPTH_FLOAT};
use crate::geometry_state::reg;
use crate::resolve_memory::{Layout, Ranges};
use crate::slot_descriptors::ImageBindings;
use crate::xenos_formats::{scissor_point, window_offset, DEPTH_STENCIL, TARGET_HEIGHT};

impl VulkanRenderer {
    /// A depth resolve (RB_COPY_CONTROL source 4): the depth target's scissored region goes to
    /// an R32 float image at the destination, sampled as the 24_8 texture there (NFS MW's
    /// 1600×1600 shadow map). The depth is copied through a buffer (depth and color images
    /// cannot be copied into each other); the bits in memory are not written.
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
        let base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
        let msaa = (bus.registers().get(reg::RB_SURFACE_INFO) >> 16) & 3;
        let depth_key = (base, pitch, samples, msaa);
        if dest_base == 0 || dest_width == 0 || dest_height == 0 {
            return Ok(());
        }
        if !self.depth_targets.contains_key(&depth_key) {
            self.ignored_note("depth resolve of a depth target never drawn skipped");
            return Ok(());
        }
        // The destination's own size, as for colour: the EDRAM surface may be narrower, a tile of
        // it (Far Cry 3 renders its 1280-wide depth in two tiles of an 880-wide surface; cut to
        // the surface, the band beside the first fell outside it)
        let (width, height) = (dest_width, dest_height.min(TARGET_HEIGHT));
        let (top_left, bottom_right) = (
            scissor_point(bus.registers().get(reg::PA_SC_WINDOW_SCISSOR_TL)),
            scissor_point(bus.registers().get(reg::PA_SC_WINDOW_SCISSOR_BR)),
        );
        let (wx, wy) = window_offset(bus.registers().get(reg::PA_SC_WINDOW_OFFSET));
        let source_x = rect.offset.x as u32;
        let source_y = rect.offset.y as u32;
        // The image is the whole destination; the copy is this band of it
        let (image_width, image_height) = (width, height);
        let (width, height) = (
            width.saturating_sub(crop[0]).min(rect.extent.width),
            height.saturating_sub(crop[1]).min(rect.extent.height),
        );
        if width == 0 || height == 0 {
            self.ignored_note("depth resolve of an empty area skipped");
            return Ok(());
        }
        let address = frey_gpu::bus::physical_address(dest_base);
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
            self.depth_target(bus, pitch, samples, source_layout)?;
        }
        // A band of a larger depth output (`Layout::place`), as colour bands are
        let written = Layout {
            base: address,
            pitch: dest_width,
            height: crop[1] + height,
            texel_bytes: 4,
        };
        let band = self.resolved.iter().find_map(|(&start, r)| {
            (r.image.format == vk::Format::R32_SFLOAT)
                .then(|| r.memory.place(&written, crop[0] + width))
                .flatten()
                .map(|(band_x, band_y)| (start, band_x, band_y))
        });
        if debug().log_resolves && self.log.len() < 4000 {
            self.log.push(format!(
                "depth resolve dest {address:08X} {dest_width}x{dest_height} band {band:X?} source ({source_x},{source_y}) copy {width}x{height} scissor {top_left:?}-{bottom_right:?} window ({wx},{wy}) depth base {base:03X} pitch {pitch}"
            ));
        }
        let (address, dest_x, dest_y) = band.unwrap_or((address, 0, 0));
        let (dest_x, dest_y) = (dest_x + crop[0], dest_y + crop[1]);
        let (width, height) = match band {
            Some(_) => {
                let image = &self.resolved[&address].image;
                (
                    width.min(image.width.saturating_sub(dest_x)),
                    height.min(image.height.saturating_sub(dest_y)),
                )
            }
            None => (width, height),
        };
        if width == 0 || height == 0 {
            return Err("depth resolve rectangle outside its output image".into());
        }
        let fits = band.is_some()
            || self.resolved.get(&address).is_some_and(|r| {
                r.image.width == image_width
                    && r.image.height == image_height
                    && r.image.format == vk::Format::R32_SFLOAT
            });
        if !fits && self.unpark(address, vk::Format::R32_SFLOAT, image_width, image_height) {
            // The depth output made here before, kept while colour was resolved here
        } else if !fits {
            self.park(address);
            let usage = crate::depth_color::NUMERIC_RESOLVE_USAGE;
            let image = self
                .context
                .image(
                    image_width,
                    image_height,
                    vk::Format::R32_SFLOAT,
                    usage,
                    vk::ImageAspectFlags::COLOR,
                )
                .map_err(|e| e.to_string())?;
            self.outputs_made[1] += 1;
            self.clear_new_image(image.image);
            self.resolved_writes += 1;
            // A resolve output appeared or went (`resolved_generation`)
            self.resolved_generation += 1;
            self.resolved.insert(
                address,
                Resolved::new(
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    self.resolved_writes,
                    Layout {
                        base: address,
                        pitch: image_width,
                        height: image_height,
                        texel_bytes: 4,
                    },
                ),
            );
        }
        let area = vk::Rect2D {
            offset: vk::Offset2D {
                x: dest_x as i32,
                y: dest_y as i32,
            },
            extent: vk::Extent2D { width, height },
        };
        let tiled = bus.registers().get(reg::RB_COPY_DEST_INFO) & (1 << 3) == 0;
        let copied_end = written.copied_watch_end(crop, [width, height], tiled);
        self.note_resolve_memory(bus, address, 4, copied_end);
        self.mark_written(address, area);
        self.resolved_writes += 1;
        let output_version = self.resolved_writes;
        self.resolved.get_mut(&address).expect("inserted").version = output_version;
        let floating = bus.registers().get(reg::RB_DEPTH_INFO) & DEPTH_FLOAT != 0;
        // An RGBA8 fetch of the same memory needs the stored depth/stencil bits, rather than
        // (z,0,0,1) from the numeric R32 view. Preserve them now, before EDRAM is reused.
        self.ensure_packed_depth(address, output_version)?;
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
            self.depth_target(
                bus,
                pitch,
                samples,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )?;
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
            pipeline.record_resolve(device, command, set, view, numeric, area, floating, delta);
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
        Ok(())
    }

    /// The RGBA8 companion of the depth output at `address`, sized as the numeric output
    /// (a differently sized one discarded); written by the caller
    fn ensure_packed_depth(&mut self, address: u32, version: u64) -> Result<(), String> {
        let numeric = &self.resolved[&address].image;
        let (width, height) = (numeric.width, numeric.height);
        let fits = self
            .packed_depth
            .get(&address)
            .is_some_and(|output| output.image.width == width && output.image.height == height);
        if !fits {
            if let Some(old) = self.packed_depth.remove(&address) {
                self.discard_image(old.image);
            }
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
            self.clear_new_image(image.image);
            let mut output = Resolved::new(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                version,
                Layout {
                    base: address,
                    pitch: width,
                    height,
                    texel_bytes: 4,
                },
            );
            output.stale = Ranges::default();
            self.packed_depth.insert(address, output);
        }
        Ok(())
    }
}
