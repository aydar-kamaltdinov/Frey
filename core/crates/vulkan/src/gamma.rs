// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The display gamma ramp at scanout, on the GPU: before the front buffer is blitted into the
//! window, a full-viewport draw (`copy/gamma.frag`) puts each pixel through the display
//! controller's lookup table (`frey_gpu::display::GammaLut`) into an 8:8:8:8 image.
//!
//! The table is a 1024 x 1 16-bit image (`RAMP_FORMAT`), texel i the output of 10-bit input i;
//! the renderer uploads it when the ramp changes. Identity ramps skip the pass.

use crate::context::{image_barrier, layers, Buffer, Context, Image};
use ash::vk;

const FRAGMENT_SPIRV: &[u8] = include_bytes!("copy/gamma.frag.spv");
pub const RAMP_ENTRIES: u32 = 1024;
pub const RAMP_FORMAT: vk::Format = vk::Format::R16G16B16A16_UNORM;
const RAMP_TEXEL_BYTES: u64 = 8;
/// What the pass draws into (then blitted to the window)
pub const OUTPUT_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const VERTICES: u32 = 3;

/// Handles only: copied into the recording thread's commands (`recorder`)
#[derive(Clone, Copy)]
pub struct GammaPipeline {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl GammaPipeline {
    pub fn new(device: &ash::Device) -> Result<Self, vk::Result> {
        let binding = |index| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(index)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        };
        let bindings = [binding(0), binding(1)];
        // SAFETY: object creation with valid infos; destroyed in `destroy`
        unsafe {
            let set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let set_layouts = [set_layout];
            let layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                None,
            )?;
            let vertex = crate::copy::fullscreen_vertex(device)?;
            let fragment = crate::copy::shader_module(device, FRAGMENT_SPIRV)?;
            let pipeline =
                crate::copy::fullscreen_pipeline(device, layout, vertex, fragment, OUTPUT_FORMAT);
            device.destroy_shader_module(vertex, None);
            device.destroy_shader_module(fragment, None);
            Ok(Self {
                set_layout,
                layout,
                pipeline: pipeline?,
            })
        }
    }

    /// The pass's descriptor set, from `pool`: `source` and `ramp` (both
    /// SHADER_READ_ONLY_OPTIMAL when the pass runs)
    pub fn set(
        &self,
        device: &ash::Device,
        pool: vk::DescriptorPool,
        sampler: vk::Sampler,
        source: vk::ImageView,
        ramp: vk::ImageView,
    ) -> Result<vk::DescriptorSet, vk::Result> {
        let layouts = [self.set_layout];
        let image_info = |view| {
            [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
        };
        let (source_info, ramp_info) = (image_info(source), image_info(ramp));
        // SAFETY: allocation from the caller's pool, then valid writes into the new set
        unsafe {
            let set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )?[0];
            let writes = [(0, &source_info), (1, &ramp_info)].map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(info)
            });
            device.update_descriptor_sets(&writes, &[]);
            Ok(set)
        }
    }

    /// Records the pass with `set` (`set`) into `target` (an `OUTPUT_FORMAT` image and view
    /// of `width` × `height`, left in TRANSFER_SRC_OPTIMAL for the blit), outside any
    /// rendering pass
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        set: vk::DescriptorSet,
        target: vk::Image,
        target_view: vk::ImageView,
        target_layout: vk::ImageLayout,
        width: u32,
        height: u32,
    ) {
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D { width, height },
        };
        image_barrier(
            device,
            command,
            target,
            vk::ImageAspectFlags::COLOR,
            target_layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
        let attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(target_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)];
        // SAFETY: recording into a command buffer being recorded, outside any rendering pass
        unsafe {
            device.cmd_begin_rendering(
                command,
                &vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .color_attachments(&attachments),
            );
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[set],
                &[],
            );
            device.cmd_set_viewport(
                command,
                0,
                &[vk::Viewport::default()
                    .width(width as f32)
                    .height(height as f32)
                    .max_depth(1.0)],
            );
            device.cmd_set_scissor(command, 0, &[area]);
            device.cmd_draw(command, VERTICES, 1, 0, 0);
            device.cmd_end_rendering(command);
        }
        image_barrier(
            device,
            command,
            target,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
    }

    pub fn destroy(&self, device: &ash::Device) {
        // SAFETY: the GPU is idle (the renderer's drop waited)
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// Bytes of a ramp's texels (the staging buffer `upload_ramp` needs)
pub const RAMP_BYTES: u64 = RAMP_ENTRIES as u64 * RAMP_TEXEL_BYTES;

/// A new ramp image for `texels` (red, green, blue, 1 per 10-bit input), written into
/// `staging` (mapped, `RAMP_BYTES` at least); `record_ramp_upload` copies it into the image
pub fn upload_ramp(
    context: &Context,
    texels: &[[u16; 4]],
    staging: &Buffer,
) -> Result<Image, vk::Result> {
    let image = context.image(
        RAMP_ENTRIES,
        1,
        RAMP_FORMAT,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageAspectFlags::COLOR,
    )?;
    let bytes: Vec<u8> = texels
        .iter()
        .flatten()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let mapped = staging.mapped.expect("host buffer");
    // SAFETY: the staging buffer is mapped and holds RAMP_BYTES
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped, bytes.len().min(RAMP_BYTES as usize))
    };
    Ok(image)
}

/// Copies the ramp `upload_ramp` wrote into `staging` into `image`, left in
/// SHADER_READ_ONLY_OPTIMAL (the caller frees the staging buffer once the commands ran)
pub fn record_ramp_upload(
    device: &ash::Device,
    command: vk::CommandBuffer,
    image: vk::Image,
    staging: vk::Buffer,
) {
    image_barrier(
        device,
        command,
        image,
        vk::ImageAspectFlags::COLOR,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
    );
    let region = vk::BufferImageCopy::default()
        .image_subresource(layers(vk::ImageAspectFlags::COLOR))
        .image_extent(vk::Extent3D {
            width: RAMP_ENTRIES,
            height: 1,
            depth: 1,
        });
    // SAFETY: the image in TRANSFER_DST layout, the buffer holding the ramp
    unsafe {
        device.cmd_copy_buffer_to_image(
            command,
            staging,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        )
    };
    image_barrier(
        device,
        command,
        image,
        vk::ImageAspectFlags::COLOR,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
}
