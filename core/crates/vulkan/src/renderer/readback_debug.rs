// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Explicit diagnostic readbacks of render targets. These methods can submit the recording.

use ash::vk;
use frey_gpu::bus::GpuBus;

use super::{DepthKey, dump_rgba8, PassEnd, TargetKey, VulkanRenderer};
use crate::context::{image_barrier, layers};

impl VulkanRenderer {
    /// Debugging (`FREY_PIXEL_HISTORY`): reads pixel (x, y) of target `key` now (the GPU
    /// waited for) and prints `what` with the value when it changed since the last sample of
    /// that target (with the depth `depth`)
    pub(super) fn pixel_history_sample(
        &mut self,
        key: TargetKey,
        x: u32,
        y: u32,
        what: &str,
        depth: &str,
    ) -> Result<(), String> {
        let Some(target) = self.targets.get(&key) else {
            return Ok(());
        };
        if x >= target.image.width || y >= target.image.height {
            return Ok(());
        }
        let format = target.image.format;
        let pixel_bytes = match format {
            vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_SFLOAT => 8,
            _ => 4,
        };
        self.end_pass(PassEnd::Debugging);
        self.transition(key, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let image = self.targets[&key].image.image;
        let offset = vk::Offset3D {
            x: x as i32,
            y: y as i32,
            z: 0,
        };
        let (image, offset) = if key.samples > 1 {
            (
                self.resolve_history_pixel(image, format, offset)?,
                vk::Offset3D::default(),
            )
        } else {
            (image, offset)
        };
        let buffer = self
            .context
            .buffer(pixel_bytes, vk::BufferUsageFlags::TRANSFER_DST, true)
            .map_err(|e| e.to_string())?;
        let copy = vk::BufferImageCopy::default()
            .image_offset(offset)
            .image_extent(vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            })
            .image_subresource(layers(vk::ImageAspectFlags::COLOR));
        // SAFETY: the image is in TRANSFER_SRC layout; the buffer is read after the wait
        let target = buffer.buffer;
        self.rec.commands(move |device, command| unsafe {
            device.cmd_copy_image_to_buffer(
                command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                target,
                &[copy],
            )
        });
        self.finish()?;
        let Some(mapped) = buffer.mapped else {
            return Ok(());
        };
        // SAFETY: the finished copy initialized this texel.
        let bytes = unsafe { std::slice::from_raw_parts(mapped, pixel_bytes as usize) }.to_vec();
        self.garbage.buffers.push(buffer);
        let half = |b: &[u8]| {
            let bits = u16::from_le_bytes([b[0], b[1]]);
            let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
            let e = ((bits >> 10) & 0x1F) as i32;
            let m = (bits & 0x3FF) as f32;
            sign * match e {
                0 => m * 2f32.powi(-24),
                31 => f32::INFINITY,
                _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
            }
        };
        let value: Vec<f32> = match format {
            vk::Format::R16G16B16A16_SFLOAT => bytes[..8].chunks(2).map(half).collect(),
            vk::Format::R16G16_SFLOAT => bytes[..4].chunks(2).map(half).collect(),
            vk::Format::R32_SFLOAT => vec![f32::from_le_bytes(bytes[..4].try_into().unwrap())],
            vk::Format::R32G32_SFLOAT => bytes[..8]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            vk::Format::A2B10G10R10_UNORM_PACK32 => {
                let w = u32::from_le_bytes(bytes[..4].try_into().unwrap());
                vec![
                    (w & 1023) as f32 / 1023.0,
                    ((w >> 10) & 1023) as f32 / 1023.0,
                    ((w >> 20) & 1023) as f32 / 1023.0,
                    (w >> 30) as f32 / 3.0,
                ]
            }
            _ => bytes[..4].iter().map(|&b| b as f32 / 255.0).collect(),
        };
        let text: Vec<String> = value.iter().map(|v| format!("{v:.4}")).collect();
        let text = format!("{} z {depth}", text.join(" "));
        let changed = self.pixel_history_last.get(&key) != Some(&text);
        if changed {
            eprintln!("pixel {what}: {text}");
            self.pixel_history_last.insert(key, text);
        }
        Ok(())
    }

    /// Vulkan image-to-buffer copies require a single-sample source. Resolve only the
    /// diagnostic pixel so the renderer's cached resolves and their coverage stay intact.
    fn resolve_history_pixel(
        &mut self,
        image: vk::Image,
        format: vk::Format,
        offset: vk::Offset3D,
    ) -> Result<vk::Image, String> {
        let color = vk::ImageAspectFlags::COLOR;
        let resolved = self
            .context
            .image(
                1,
                1,
                format,
                vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                color,
            )
            .map_err(|e| e.to_string())?;
        let destination = resolved.image;
        let region = vk::ImageResolve::default()
            .src_subresource(layers(color))
            .src_offset(offset)
            .dst_subresource(layers(color))
            .extent(vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            });
        self.rec.commands(move |device, command| {
            let source_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            let destination_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            image_barrier(
                device,
                command,
                destination,
                color,
                vk::ImageLayout::UNDEFINED,
                destination_layout,
            );
            // SAFETY: the source is multisampled, the destination is single-sampled,
            // and both have the same format and valid transfer layouts.
            unsafe {
                device.cmd_resolve_image(
                    command,
                    image,
                    source_layout,
                    destination,
                    destination_layout,
                    &[region],
                );
            }
            image_barrier(
                device,
                command,
                destination,
                color,
                destination_layout,
                source_layout,
            );
        });
        self.garbage.images.push(resolved);
        Ok(destination)
    }

    /// Debugging (`FREY_DUMP_AFTER_DRAW`): colour target `key` and depth target `depth` now,
    /// as `<path>-color.ppm` and `<path>-depth.ppm` (the GPU waited for)
    pub(super) fn dump_targets(
        &mut self,
        key: TargetKey,
        depth: DepthKey,
        path: &str,
    ) -> Result<(), String> {
        self.end_pass(PassEnd::Debugging);
        self.finish()?;
        let mut images = Vec::new();
        if key.samples == 1 {
            if let Some(target) = self.targets.get(&key) {
                images.push(("color", &target.image, target.layout));
            }
        }
        if depth.2 == 1 {
            if let Some(target) = self.depth_targets.get(&depth) {
                images.push(("depth", &target.image, target.layout));
            }
        }
        for (name, image, layout) in images {
            let pixels = self
                .context
                .read_image(image, layout)
                .map_err(|e| e.to_string())?;
            let format = if image.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                vk::Format::R32_SFLOAT
            } else {
                image.format
            };
            // Depth also as its raw 32-bit floats (`.f32`, row by row): 8 bits hide reversed-Z
            // values near 0
            if format == vk::Format::R32_SFLOAT {
                let _ = std::fs::write(format!("{path}-{name}.f32"), &pixels);
            } else {
                // Colour as its raw texels too, named by the image format (`.raw`, row by
                // row): 8-bit pictures hide half-float and 7e3 values
                let _ = std::fs::write(format!("{path}-{name}.{format:?}.raw"), &pixels);
            }
            let rgba = dump_rgba8(format, pixels);
            let mut ppm = format!("P6\n{} {}\n255\n", image.width, image.height).into_bytes();
            ppm.extend(rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(format!("{path}-{name}.ppm"), ppm).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Debugging (`FREY_PIXEL_HISTORY`): the depth and stencil at (x, y) of depth target `key`
    /// now
    pub(super) fn pixel_history_depth(
        &mut self,
        bus: &mut dyn GpuBus,
        key: DepthKey,
        x: u32,
        y: u32,
    ) -> Result<String, String> {
        if key.2 > 1 || !self.depth_targets.contains_key(&key) {
            return Ok("-".into());
        }
        self.end_pass(PassEnd::Debugging);
        self.depth_target(bus, key.1, key.2, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let target = &self.depth_targets[&key];
        if x >= target.image.width || y >= target.image.height {
            return Ok("-".into());
        }
        let image = target.image.image;
        let buffer = self
            .context
            .buffer(16, vk::BufferUsageFlags::TRANSFER_DST, true)
            .map_err(|e| e.to_string())?;
        // Depth at byte 0 (32-bit float), the stencil byte at byte 4
        const STENCIL_OFFSET: u64 = 4;
        let copy = |aspect, offset| {
            vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_offset(vk::Offset3D {
                    x: x as i32,
                    y: y as i32,
                    z: 0,
                })
                .image_extent(vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                })
                .image_subresource(layers(aspect))
        };
        let copies = [
            copy(vk::ImageAspectFlags::DEPTH, 0),
            copy(vk::ImageAspectFlags::STENCIL, STENCIL_OFFSET),
        ];
        // SAFETY: the depth image is in TRANSFER_SRC layout; read after the wait
        let target = buffer.buffer;
        self.rec.commands(move |device, command| unsafe {
            device.cmd_copy_image_to_buffer(
                command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                target,
                &copies,
            )
        });
        self.finish()?;
        let value = buffer.mapped.map(|mapped| {
            // SAFETY: the finished copies wrote the depth's 4 bytes and the stencil byte
            let bytes = unsafe { std::slice::from_raw_parts(mapped, 8) };
            (
                f32::from_le_bytes(bytes[..4].try_into().unwrap()),
                bytes[STENCIL_OFFSET as usize],
            )
        });
        self.garbage.buffers.push(buffer);
        // The bits too: depths a draw's test tells apart can print alike in 5 decimals
        Ok(value.map_or("-".into(), |(v, stencil)| {
            format!("{v:.5} ({:08X}) stencil {stencil:02X}", v.to_bits())
        }))
    }
}
