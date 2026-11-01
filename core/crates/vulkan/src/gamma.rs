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
            let layout = device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts), None)?;
            let vertex = crate::copy::fullscreen_vertex(device)?;
            let fragment = crate::copy::shader_module(device, FRAGMENT_SPIRV)?;
            let pipeline = crate::copy::fullscreen_pipeline(device, layout, vertex, fragment, OUTPUT_FORMAT);
            device.destroy_shader_module(vertex, None);
            device.destroy_shader_module(fragment, None);
            Ok(Self { set_layout, layout, pipeline: pipeline? })
        }
    }

    /// Records the pass: `source` (SHADER_READ_ONLY_OPTIMAL) through `ramp` into `target` (an
    /// `OUTPUT_FORMAT` image of the same size, left in TRANSFER_SRC_OPTIMAL for the blit). The
    /// descriptor set comes from `pool`.
    pub fn record(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        pool: vk::DescriptorPool,
        sampler: vk::Sampler,
        source: vk::ImageView,
        ramp: vk::ImageView,
        target: &Image,
    ) -> Result<(), vk::Result> {
        let layouts = [self.set_layout];
        let image_info = |view| {
            [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
        };
        let (source_info, ramp_info) = (image_info(source), image_info(ramp));
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D { width: target.width, height: target.height },
        };
        // SAFETY: allocation from the caller's pool and recording into a command buffer being
        // recorded, outside any rendering pass
        unsafe {
            let set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts),
            )?[0];
            let writes = [(0, &source_info), (1, &ramp_info)].map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(info)
            });
            device.update_descriptor_sets(&writes, &[]);
            image_barrier(
                device,
                command,
                target.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
            let attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(target.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)];
            device.cmd_begin_rendering(
                command,
                &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&attachments),
            );
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_bind_descriptor_sets(command, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[set], &[]);
            device.cmd_set_viewport(
                command,
                0,
                &[vk::Viewport::default()
                    .width(target.width as f32)
                    .height(target.height as f32)
                    .max_depth(1.0)],
            );
            device.cmd_set_scissor(command, 0, &[area]);
            device.cmd_draw(command, VERTICES, 1, 0, 0);
            device.cmd_end_rendering(command);
            image_barrier(
                device,
                command,
                target.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
        }
        Ok(())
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

/// A new ramp image holding `texels` (red, green, blue, 1 per 10-bit input), left in
/// SHADER_READ_ONLY_OPTIMAL by commands recorded into `command` that read `staging` (mapped,
/// `RAMP_BYTES` at least; the caller frees it once they ran).
pub fn upload_ramp(
    context: &Context,
    command: vk::CommandBuffer,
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
    let size = RAMP_BYTES;
    let bytes: Vec<u8> = texels.iter().flatten().flat_map(|value| value.to_le_bytes()).collect();
    let device = context.vk();
    // SAFETY: the staging buffer is mapped and holds `size` bytes; the image is ours, its
    // layouts set by the barriers around the copy
    unsafe {
        let mapped = staging.mapped.expect("host buffer");
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped, bytes.len().min(size as usize));
        image_barrier(
            device,
            command,
            image.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(layers(vk::ImageAspectFlags::COLOR))
            .image_extent(vk::Extent3D { width: RAMP_ENTRIES, height: 1, depth: 1 });
        device.cmd_copy_buffer_to_image(
            command,
            staging.buffer,
            image.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
        image_barrier(
            device,
            command,
            image.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
    }
    Ok(image)
}
