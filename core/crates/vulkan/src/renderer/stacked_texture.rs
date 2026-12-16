// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Stacked 2D textures (SQ_TEX_1 STACKED) made of resolve outputs kept on the GPU, as 3D
//! images of their slices. A game fills the slices in one of two ways:
//! - one resolve of all of them, one under another: Gears of War 3 renders its 16³
//!   colour-grading table into a 32-wide output every frame;
//! - a resolve per slice, each to the slice's own address: Shadow of Mordor's sun shadow maps,
//!   512×512 a cascade. Their lights were dropped while only the first kind was known, and its
//!   characters stood black.

use ash::vk;
use frey_gpu::texture::FetchConstant;

use super::{Image, PassEnd, SampledView, VulkanRenderer};
use crate::context::layers;

/// The resolve output a slice was copied from: its address, the first row of the slice in it
/// and its version then (`Resolved::version`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SliceSource {
    output: u32,
    row: u32,
    version: u64,
}

pub(super) struct StackedTexture {
    pub(super) image: Image,
    /// Width, height, slices
    dims: [u32; 3],
    /// What each slice holds; None: zeros, no output was at its address yet
    slices: Vec<Option<SliceSource>>,
}

/// Guest bytes from a slice to the next: whole rows of the pitch, on a 4 KiB boundary
fn slice_stride(pitch: u32, slice_rows: u32, texel_bytes: u32) -> u32 {
    (pitch * slice_rows * texel_bytes).next_multiple_of(TEXTURE_SLICE_ALIGNMENT)
}

const TEXTURE_SLICE_ALIGNMENT: u32 = 4096;

/// The copy of one slice: the rows from `row` on of an output into layer `slice` of the volume
fn slice_copy(width: u32, height: u32, row: u32, slice: u32) -> vk::ImageCopy {
    vk::ImageCopy::default()
        .src_subresource(layers(vk::ImageAspectFlags::COLOR))
        .src_offset(vk::Offset3D {
            x: 0,
            y: row as i32,
            z: 0,
        })
        .dst_subresource(layers(vk::ImageAspectFlags::COLOR))
        .dst_offset(vk::Offset3D {
            x: 0,
            y: 0,
            z: slice as i32,
        })
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
}

impl VulkanRenderer {
    /// The stacked texture at `address` as the 3D image of its slices; slices whose output did
    /// not change since stay as they were copied. Read as a 2D texture, the first slice of
    /// Gears of War 3's table (no blue) graded every pixel and the screen came out yellow-green
    pub(super) fn texture_stacked(
        &mut self,
        address: u32,
        words: &[u32; 6],
        fetch: &FetchConstant,
    ) -> Result<SampledView, String> {
        let (width, height, depth) = (fetch.width, fetch.height, ((words[2] >> 26) & 0x3F) + 1);
        let dims = [width, height, depth];
        let (format, wanted) = self.stacked_sources(address, dims, fetch)?;
        let current = self
            .stacked
            .get(&address)
            .filter(|stacked| stacked.dims == dims && stacked.image.format == format);
        if let Some(stacked) = current.filter(|stacked| stacked.slices == wanted) {
            return Ok(SampledView::of(&stacked.image));
        }
        let reuse = current.is_some();
        self.end_pass(PassEnd::CroppedTexture);
        if !reuse {
            let image = self
                .context
                .image_3d(
                    width,
                    height,
                    depth,
                    format,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ComponentMapping::default(),
                )
                .map_err(|e| e.to_string())?;
            // Zeros where no slice is copied; leaves the image ready to be copied to
            self.clear_new_image(image.image);
            let made = StackedTexture {
                image,
                dims,
                slices: vec![None; depth as usize],
            };
            if let Some(old) = self.stacked.insert(address, made) {
                self.discard_image(old.image);
            }
        }
        let stacked = self.stacked.get_mut(&address).expect("made");
        let held = std::mem::replace(&mut stacked.slices, wanted.clone());
        let (target, target_aspect) = (stacked.image.image, stacked.image.aspect);
        if reuse {
            self.rec.barrier(
                target,
                target_aspect,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
        }
        if wanted.contains(&None) {
            self.ignored_note("stacked texture: a slice without a resolve output keeps zeros");
        }
        let mut copies: Vec<(u32, Vec<vk::ImageCopy>)> = Vec::new();
        for (slice, (source, held)) in (0..).zip(wanted.iter().zip(&held)) {
            let Some(source) = source.filter(|_| source != held) else {
                continue;
            };
            let region = slice_copy(width, height, source.row, slice);
            match copies.last_mut() {
                Some((output, regions)) if *output == source.output => regions.push(region),
                _ => copies.push((source.output, vec![region])),
            }
        }
        for (output, regions) in copies {
            self.copy_output_slices(output, target, regions);
        }
        self.rec.barrier(
            target,
            target_aspect,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        Ok(SampledView::of(&self.stacked[&address].image))
    }

    /// Where the slices of the stacked texture at `address` are, and their format. An output
    /// holding all of them is taken whole; else each slice is the output at its own address
    fn stacked_sources(
        &self,
        address: u32,
        [width, height, depth]: [u32; 3],
        fetch: &FetchConstant,
    ) -> Result<(vk::Format, Vec<Option<SliceSource>>), String> {
        let slice_rows = if fetch.tiled {
            height.next_multiple_of(32)
        } else {
            height
        };
        let Some(first) = self.resolved.get(&address) else {
            return Err(format!(
                "stacked texture {width}x{height}x{depth} at {address:08X} not a resolve output"
            ));
        };
        let format = first.image.format;
        if first.image.width < width || first.image.height < height {
            return Err(format!(
                "stacked texture {width}x{height}x{depth} larger than its output ({}x{})",
                first.image.width, first.image.height
            ));
        }
        if first.image.height >= slice_rows * (depth - 1) + height {
            let version = first.version;
            let slices = (0..depth).map(|slice| {
                Some(SliceSource {
                    output: address,
                    row: slice * slice_rows,
                    version,
                })
            });
            return Ok((format, slices.collect()));
        }
        let stride = slice_stride(fetch.pitch, slice_rows, first.memory.texel_bytes);
        let slices = (0..depth).map(|slice| {
            let output = address + slice * stride;
            self.resolved
                .get(&output)
                .filter(|held| {
                    held.image.format == format
                        && held.image.width >= width
                        && held.image.height >= height
                })
                .map(|held| SliceSource {
                    output,
                    row: 0,
                    version: held.version,
                })
        });
        Ok((format, slices.collect()))
    }

    /// Copies `regions` of the resolve output at `address` into `target` (ready to be copied
    /// to), and leaves the output in the layout draws sample it in (no pass-ending barrier for
    /// a draw sampling it next, `PassEnd::ResolveOutputSampled`)
    fn copy_output_slices(&mut self, address: u32, target: vk::Image, regions: Vec<vk::ImageCopy>) {
        let output = self.resolved.get_mut(&address).expect("found");
        let (source, aspect, layout) = (output.image.image, output.image.aspect, output.layout);
        output.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        self.resolved_states += 1;
        self.rec.barrier(
            source,
            aspect,
            layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        // SAFETY: both images in their transfer layouts; the regions lie inside them
        self.rec.commands(move |device, command| unsafe {
            device.cmd_copy_image(
                command,
                source,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            )
        });
        self.rec.barrier(
            source,
            aspect,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{slice_copy, slice_stride, SliceSource};
    use crate::renderer::{Layout, Resolved, VulkanRenderer, TEXTURE_STACKED};
    use ash::vk;
    use frey_gpu::texture::FetchConstant;

    #[test]
    fn a_slice_is_rows_of_the_output_and_a_layer_of_the_volume() {
        let copy = slice_copy(16, 16, 64, 2);
        assert_eq!(copy.src_offset.y, 64);
        assert_eq!(copy.dst_offset.z, 2);
        assert_eq!(
            [copy.extent.width, copy.extent.height, copy.extent.depth],
            [16, 16, 1]
        );
    }

    /// Shadow of Mordor resolves its cascades to 05809000, 05909000 and 05A09000
    #[test]
    fn slices_of_their_own_start_a_whole_slice_apart() {
        assert_eq!(slice_stride(512, 512, 4), 0x10_0000);
        assert_eq!(slice_stride(32, 16, 4), 4096);
    }

    /// Three of four slices resolved each to its own address: they are found there, the
    /// fourth stays zeros, and a slice resolved again is taken at its new version
    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn slices_resolved_one_by_one_make_a_stacked_texture() {
        const BASE: u32 = 0x20_0000;
        const SIZE: u32 = 32;
        const STRIDE: u32 = 4096;
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        for slice in 0..3 {
            let usage = vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST;
            let image = renderer
                .context
                .image(
                    SIZE,
                    SIZE,
                    vk::Format::R32_SFLOAT,
                    usage,
                    vk::ImageAspectFlags::COLOR,
                )
                .unwrap();
            renderer.clear_new_image(image.image);
            let memory = Layout {
                base: BASE + slice * STRIDE,
                pitch: SIZE,
                height: SIZE,
                texel_bytes: 4,
            };
            let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            let output = Resolved::new(image, layout, u64::from(slice) + 1, memory);
            renderer.resolved.insert(memory.base, output);
        }
        let words = [
            1 << 31 | 1 << 22 | 2, // tiled, pitch 32, a texture
            BASE | TEXTURE_STACKED | 23,
            (SIZE - 1) | (SIZE - 1) << 13 | 3 << 26, // four slices
            0,
            0,
            1 << 9, // 2D
        ];
        let fetch = FetchConstant::decode(&words);
        let source = |slice: u32, version| {
            Some(SliceSource {
                output: BASE + slice * STRIDE,
                row: 0,
                version,
            })
        };
        let view = renderer.texture_stacked(BASE, &words, &fetch).unwrap();
        let wanted = vec![source(0, 1), source(1, 2), source(2, 3), None];
        assert_eq!(renderer.stacked[&BASE].slices, wanted);

        let second = BASE + STRIDE;
        renderer.resolved.get_mut(&second).unwrap().version = 9;
        assert_eq!(
            renderer.texture_stacked(BASE, &words, &fetch).unwrap(),
            view
        );
        assert_eq!(renderer.stacked[&BASE].slices[1], source(1, 9));
        renderer.finish().unwrap();
    }
}
