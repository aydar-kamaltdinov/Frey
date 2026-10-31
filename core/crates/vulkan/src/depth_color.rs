//! Depth and stencil read as colour by drawing: EDRAM is one memory, so a depth-only draw at
//! the place of an 8:8:8:8 colour target overwrites its pixels with the D24S8 bits (depth in
//! the top 24, stencil in the low 8). Gears of War clears its shadow mask to white this way
//! (depth 1, stencil 0xFF) before multiplying the shadows into it. The fragment shader
//! (`copy/depth_color.frag`, compiled like `copy`'s) packs each pixel's depth and stencil as the
//! colour target reads them; the vertex shader is `copy`'s triangle over the viewport.

use ash::vk;

const VERTEX_SPIRV: &[u8] = include_bytes!("copy/copy.vert.spv");
const FRAGMENT_SPIRV: &[u8] = include_bytes!("copy/depth_color.frag.spv");
/// The colour targets it writes: 8:8:8:8
const TARGET_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
/// One triangle covers the viewport
const VERTICES: u32 = 3;
/// The fragment shader's push constant: where the stencil byte comes from (`Stencil`)
const PUSH_BYTES: u32 = 8;

/// The stencil byte of the packed colour
#[derive(Clone, Copy)]
pub enum Stencil {
    /// The draw wrote none: the colour's low byte (blue) is left as it is
    Kept,
    /// The draw replaced every pixel's with this value
    Constant(u32),
    /// The stencil image's values
    Image,
}

pub struct DepthColorPipeline {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    /// All channels, and all but blue (`Stencil::Kept`)
    pipelines: [vk::Pipeline; 2],
    /// Texel fetches only: nearest (the stencil view is an integer format)
    sampler: vk::Sampler,
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("4 bytes")))
        .collect()
}

impl DepthColorPipeline {
    pub fn new(device: &ash::Device) -> Result<Self, vk::Result> {
        // SAFETY: object creation with valid infos; destroyed in `destroy`
        unsafe {
            let binding = |index: u32| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(index)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            };
            let bindings = [binding(0), binding(1)];
            let set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let set_layouts = [set_layout];
            let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::FRAGMENT).size(PUSH_BYTES)];
            let layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&ranges),
                None,
            )?;
            let (vertex_words, fragment_words) = (words(VERTEX_SPIRV), words(FRAGMENT_SPIRV));
            let vertex = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vertex_words), None)?;
            let fragment =
                device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fragment_words), None)?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vertex)
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fragment)
                    .name(c"main"),
            ];
            let formats = [TARGET_FORMAT];
            let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly =
                vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let multisample =
                vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default();
            let masks = [
                vk::ColorComponentFlags::RGBA,
                vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::A,
            ];
            let mut pipelines = [vk::Pipeline::null(); 2];
            for (pipeline, mask) in pipelines.iter_mut().zip(masks) {
                let attachments = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask)];
                let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
                let info = vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&assembly)
                    .viewport_state(&viewport)
                    .rasterization_state(&raster)
                    .multisample_state(&multisample)
                    .color_blend_state(&blend)
                    .depth_stencil_state(&depth)
                    .dynamic_state(&dynamic)
                    .layout(layout)
                    .push_next(&mut rendering);
                *pipeline = device
                    .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
                    .map_err(|(_, e)| e)?[0];
            }
            device.destroy_shader_module(vertex, None);
            device.destroy_shader_module(fragment, None);
            let sampler = device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;
            Ok(Self { set_layout, layout, pipelines, sampler })
        }
    }

    /// Whether it can write a target of `format`
    pub fn writes(format: vk::Format) -> bool {
        format == TARGET_FORMAT
    }

    /// A descriptor set for reading `depth` and `stencil` (views of one depth image, in
    /// SHADER_READ_ONLY_OPTIMAL), from `pool`.
    pub fn set(
        &self,
        device: &ash::Device,
        pool: vk::DescriptorPool,
        depth: vk::ImageView,
        stencil: vk::ImageView,
    ) -> Result<vk::DescriptorSet, vk::Result> {
        let layouts = [self.set_layout];
        // SAFETY: allocation from a pool of the caller's, then valid writes into the new set
        unsafe {
            let set = device
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))?[0];
            let info = |view: vk::ImageView| {
                [vk::DescriptorImageInfo::default()
                    .sampler(self.sampler)
                    .image_view(view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
            };
            let images = [info(depth), info(stencil)];
            let writes: Vec<vk::WriteDescriptorSet> = images
                .iter()
                .enumerate()
                .map(|(binding, image)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding as u32)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(image)
                })
                .collect();
            device.update_descriptor_sets(&writes, &[]);
            Ok(set)
        }
    }

    /// Records the conversion into `target` (a COLOR_ATTACHMENT_OPTIMAL 8:8:8:8 view) over
    /// `area`, the stencil byte from `stencil`, outside any rendering pass; binds its own
    /// pipeline and set.
    pub fn record(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        set: vk::DescriptorSet,
        target: vk::ImageView,
        area: vk::Rect2D,
        stencil: Stencil,
    ) {
        let (pipeline, push) = match stencil {
            Stencil::Kept => (self.pipelines[1], [0u32, 0]),
            Stencil::Constant(value) => (self.pipelines[0], [1, value]),
            Stencil::Image => (self.pipelines[0], [0, 0]),
        };
        let push: Vec<u8> = push.iter().flat_map(|value| value.to_le_bytes()).collect();
        let attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(target)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        // SAFETY: recording into a command buffer being recorded, outside rendering
        unsafe {
            device.cmd_begin_rendering(
                command,
                &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&attachments),
            );
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_bind_descriptor_sets(command, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[set], &[]);
            device.cmd_push_constants(command, self.layout, vk::ShaderStageFlags::FRAGMENT, 0, &push);
            device.cmd_set_viewport(
                command,
                0,
                &[vk::Viewport::default()
                    .x(area.offset.x as f32)
                    .y(area.offset.y as f32)
                    .width(area.extent.width as f32)
                    .height(area.extent.height as f32)
                    .max_depth(1.0)],
            );
            device.cmd_set_scissor(command, 0, &[area]);
            device.cmd_draw(command, VERTICES, 1, 0, 0);
            device.cmd_end_rendering(command);
        }
    }

    pub fn destroy(&self, device: &ash::Device) {
        // SAFETY: the GPU is idle (the renderer's drop waited)
        unsafe {
            device.destroy_sampler(self.sampler, None);
            for &pipeline in &self.pipelines {
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
