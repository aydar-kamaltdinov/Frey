// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Depth and stencil read as colour by drawing: EDRAM is one memory, so a depth-only draw at
//! the place of an 8:8:8:8 colour target overwrites its pixels with the D24S8 bits (depth in
//! the top 24, stencil in the low 8). Gears of War clears its shadow mask to white this way
//! (depth 1, stencil 0xFF) before multiplying the shadows into it. The fragment shader
//! (`copy/depth_color.frag`, compiled like `copy`'s) packs each pixel's depth and stencil as the
//! colour target reads them; the vertex shader is `copy`'s triangle over the viewport.
//! Float depth uses E4M20 with bias 15 (AMD R6xx registers, NUMBER_FLOAT; confirmed by the
//! title's packed-depth decoder). Its exponent bits must survive this reinterpretation.

use ash::vk;

const VERTEX_SPIRV: &[u8] = include_bytes!("copy/copy.vert.spv");
const FRAGMENT_SPIRV: &[u8] = include_bytes!("copy/depth_color.frag.spv");
/// The colour targets it writes: 8:8:8:8
const TARGET_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
/// One triangle covers the viewport
const VERTICES: u32 = 3;
/// The fragment shader's push constants: source displacement, stencil source/value and
/// depth number format. The ivec2 comes first so the following scalars need no padding.
const PUSH_BYTES: u32 = 20;
const FLOAT24_MANTISSA_BITS: u32 = 20;
const FLOAT24_EXPONENT_BIAS: u32 = 15;

/// RB_DEPTH_CLEAR's depth field, interpreted in the depth target's number format.
pub(crate) fn clear_depth(bits: u32, floating: bool) -> f32 {
    let bits = bits >> 8;
    if !floating {
        return bits as f32 / 0xFF_FFFF as f32;
    }
    let exponent = bits >> FLOAT24_MANTISSA_BITS;
    let mantissa = bits & ((1 << FLOAT24_MANTISSA_BITS) - 1);
    let value = if exponent == 0 {
        mantissa as f32 * 2f32.powi(1 - FLOAT24_EXPONENT_BIAS as i32 - FLOAT24_MANTISSA_BITS as i32)
    } else {
        f32::from_bits(((exponent + 127 - FLOAT24_EXPONENT_BIAS) << 23) | (mantissa << 3))
    };
    value.min(1.0)
}

/// The stencil byte of the packed colour
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stencil {
    /// The draw wrote none: the colour's low byte (blue) is left as it is
    Kept,
    /// The draw replaced every pixel's with this value
    Constant(u32),
    /// The stencil image's values
    Image,
}

/// Handles only: copied into the recording thread's commands (`recorder`)
#[derive(Clone, Copy)]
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
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .size(PUSH_BYTES)];
            let layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&ranges),
                None,
            )?;
            let (vertex_words, fragment_words) = (words(VERTEX_SPIRV), words(FRAGMENT_SPIRV));
            let vertex = device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&vertex_words),
                None,
            )?;
            let fragment = device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&fragment_words),
                None,
            )?;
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
            let mut rendering =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default();
            let masks = [
                vk::ColorComponentFlags::RGBA,
                vk::ColorComponentFlags::R
                    | vk::ColorComponentFlags::G
                    | vk::ColorComponentFlags::A,
            ];
            let mut pipelines = [vk::Pipeline::null(); 2];
            for (pipeline, mask) in pipelines.iter_mut().zip(masks) {
                let attachments =
                    [vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask)];
                let blend =
                    vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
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
            Ok(Self {
                set_layout,
                layout,
                pipelines,
                sampler,
            })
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
            let set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )?[0];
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
    /// pipeline and set. Source coordinates are destination coordinates plus `delta`, so
    /// an EDRAM band can be copied to a different position in the resolve image.
    pub fn record(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        set: vk::DescriptorSet,
        target: vk::ImageView,
        area: vk::Rect2D,
        stencil: Stencil,
        floating_depth: bool,
        delta: [i32; 2],
    ) {
        self.record_many(
            device,
            command,
            set,
            target,
            area,
            &[area],
            stencil,
            floating_depth,
            delta,
        );
    }

    /// Records the conversion for all `areas` inside a single rendering pass covering
    /// `render_area`.
    pub fn record_many(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        set: vk::DescriptorSet,
        target: vk::ImageView,
        render_area: vk::Rect2D,
        areas: &[vk::Rect2D],
        stencil: Stencil,
        floating_depth: bool,
        delta: [i32; 2],
    ) {
        if areas.is_empty() {
            return;
        }
        let (pipeline, use_constant, constant) = match stencil {
            Stencil::Kept => (self.pipelines[1], 0, 0),
            Stencil::Constant(value) => (self.pipelines[0], 1, value),
            Stencil::Image => (self.pipelines[0], 0, 0),
        };
        let push = [
            delta[0] as u32,
            delta[1] as u32,
            use_constant,
            constant,
            floating_depth as u32,
        ];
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
                &vk::RenderingInfo::default()
                    .render_area(render_area)
                    .layer_count(1)
                    .color_attachments(&attachments),
            );
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[set],
                &[],
            );
            device.cmd_push_constants(
                command,
                self.layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &push,
            );
            for &area in areas {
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
            }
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

const COLOR_DEPTH_SPIRV: &[u8] = include_bytes!("copy/color_depth.frag.spv");
const COLOR_STENCIL_SPIRV: &[u8] = include_bytes!("copy/color_stencil.frag.spv");

/// The reverse of `DepthColorPipeline`: 8:8:8:8 colour read as depth by drawing
/// (`copy/color_depth.frag`). EDRAM is one memory, so colour drawn at the place of a depth
/// buffer is that buffer's D24S8 bits. Fallout: New Vegas restores its scene depth this way:
/// after drawing the scene with MSAA it resolves the depth, then a full-screen pass copies the
/// resolved bits (an integer 8:8:8:8 fetch times 1/255) into an 8:8:8:8 target at the depth
/// buffer's place, and the lighting passes test against it. The stencil byte (blue) is written
/// too, without shader stencil export (`copy/color_stencil.frag`): a pass that zeroes it, then
/// one a bit that writes the bit where the byte has it. Gears of War 3 clears the stencil its
/// shadow volumes count in by modulating the depth buffer's bytes through colour (depth kept,
/// stencil zeroed); kept as it was, the counts piled up and shadows fell in the wrong places.
#[derive(Clone, Copy)]
pub struct ColorDepthPipeline {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// Writes the stencil (`STENCIL_PASSES`), depth untouched
    stencil_pipeline: vk::Pipeline,
    sampler: vk::Sampler,
}

/// Its push constants: the depth number format, then the stencil pass's bit
const COLOR_DEPTH_PUSH_BYTES: u32 = 8;
/// The stencil passes: (bit, reference, write mask); bit 8 zeroes the byte first
/// (`copy/color_stencil.frag` CLEAR_PASS)
const STENCIL_PASSES: [(u32, u32, u32); 9] = [
    (8, 0, 0xFF),
    (0, 0xFF, 1),
    (1, 0xFF, 2),
    (2, 0xFF, 4),
    (3, 0xFF, 8),
    (4, 0xFF, 16),
    (5, 0xFF, 32),
    (6, 0xFF, 64),
    (7, 0xFF, 128),
];

impl ColorDepthPipeline {
    pub fn new(device: &ash::Device, depth_format: vk::Format) -> Result<Self, vk::Result> {
        // SAFETY: object creation with valid infos; destroyed in `destroy`
        unsafe {
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let set_layouts = [set_layout];
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .size(COLOR_DEPTH_PUSH_BYTES)];
            let layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&ranges),
                None,
            )?;
            let vertex_words = words(VERTEX_SPIRV);
            let vertex = device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&vertex_words),
                None,
            )?;
            let fragment_words = words(COLOR_DEPTH_SPIRV);
            let fragment = device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&fragment_words),
                None,
            )?;
            let stencil_words = words(COLOR_STENCIL_SPIRV);
            let stencil_fragment = device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&stencil_words),
                None,
            )?;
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
            let stencil_stages = [
                stages[0],
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(stencil_fragment)
                    .name(c"main"),
            ];
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .depth_attachment_format(depth_format)
                .stencil_attachment_format(depth_format);
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::ALWAYS);
            let blend = vk::PipelineColorBlendStateCreateInfo::default();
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
            let pipeline = device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
                .map_err(|(_, e)| e)?[0];
            // The stencil passes: the reference written through the write mask wherever the
            // shader keeps the pixel, depth neither tested nor written
            let stencil_op = vk::StencilOpState::default()
                .fail_op(vk::StencilOp::KEEP)
                .pass_op(vk::StencilOp::REPLACE)
                .depth_fail_op(vk::StencilOp::REPLACE)
                .compare_op(vk::CompareOp::ALWAYS)
                .compare_mask(0xFF);
            let stencil_depth = vk::PipelineDepthStencilStateCreateInfo::default()
                .stencil_test_enable(true)
                .front(stencil_op)
                .back(stencil_op);
            let stencil_dynamic_states = [
                vk::DynamicState::VIEWPORT,
                vk::DynamicState::SCISSOR,
                vk::DynamicState::STENCIL_WRITE_MASK,
                vk::DynamicState::STENCIL_REFERENCE,
            ];
            let stencil_dynamic = vk::PipelineDynamicStateCreateInfo::default()
                .dynamic_states(&stencil_dynamic_states);
            let mut stencil_rendering = vk::PipelineRenderingCreateInfo::default()
                .depth_attachment_format(depth_format)
                .stencil_attachment_format(depth_format);
            let stencil_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stencil_stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .color_blend_state(&blend)
                .depth_stencil_state(&stencil_depth)
                .dynamic_state(&stencil_dynamic)
                .layout(layout)
                .push_next(&mut stencil_rendering);
            let stencil_pipeline = device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[stencil_info], None)
                .map_err(|(_, e)| e)?[0];
            device.destroy_shader_module(vertex, None);
            device.destroy_shader_module(fragment, None);
            device.destroy_shader_module(stencil_fragment, None);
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
            Ok(Self {
                set_layout,
                layout,
                pipeline,
                stencil_pipeline,
                sampler,
            })
        }
    }

    /// Whether colour of `format` can be read as depth
    pub fn reads(format: vk::Format) -> bool {
        format == TARGET_FORMAT
    }

    /// A descriptor set for reading `color` (in SHADER_READ_ONLY_OPTIMAL), from `pool`
    pub fn set(
        &self,
        device: &ash::Device,
        pool: vk::DescriptorPool,
        color: vk::ImageView,
    ) -> Result<vk::DescriptorSet, vk::Result> {
        let layouts = [self.set_layout];
        // SAFETY: allocation from a pool of the caller's, then a valid write into the new set
        unsafe {
            let set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )?[0];
            let image = [vk::DescriptorImageInfo::default()
                .sampler(self.sampler)
                .image_view(color)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&image);
            device.update_descriptor_sets(&[write], &[]);
            Ok(set)
        }
    }

    /// Records the conversion into `depth` (a view of both aspects of a depth image in
    /// `depth_layout`) over `area`, outside any rendering pass
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        set: vk::DescriptorSet,
        depth: vk::ImageView,
        depth_layout: vk::ImageLayout,
        area: vk::Rect2D,
        floating_depth: bool,
    ) {
        let push = |bit: u32| {
            let mut bytes = [0u8; COLOR_DEPTH_PUSH_BYTES as usize];
            bytes[..4].copy_from_slice(&(floating_depth as u32).to_le_bytes());
            bytes[4..].copy_from_slice(&bit.to_le_bytes());
            bytes
        };
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(depth)
            .image_layout(depth_layout)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        // SAFETY: recording into a command buffer being recorded, outside rendering
        unsafe {
            device.cmd_begin_rendering(
                command,
                &vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .depth_attachment(&attachment)
                    .stencil_attachment(&attachment),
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
            device.cmd_push_constants(
                command,
                self.layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &push(0),
            );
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
            // The stencil byte, a bit a pass (same set and layout)
            device.cmd_bind_pipeline(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                self.stencil_pipeline,
            );
            for (bit, reference, mask) in STENCIL_PASSES {
                device.cmd_push_constants(
                    command,
                    self.layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    &push(bit),
                );
                device.cmd_set_stencil_reference(
                    command,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    reference,
                );
                device.cmd_set_stencil_write_mask(
                    command,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    mask,
                );
                device.cmd_draw(command, VERTICES, 1, 0, 0);
            }
            device.cmd_end_rendering(command);
        }
    }

    pub fn destroy(&self, device: &ash::Device) {
        // SAFETY: the GPU is idle (the renderer's drop waited)
        unsafe {
            device.destroy_sampler(self.sampler, None);
            device.destroy_pipeline(self.stencil_pipeline, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{barrier, layers, Context};

    #[test]
    fn floating_depth_clear_decodes_normal_and_subnormal_fields() {
        for (bits, expected) in [
            (0, 0.0),
            (1, 2f32.powi(-34)),
            (0x0F_FFFF, 2f32.powi(-14) - 2f32.powi(-34)),
            (0x10_0000, 2f32.powi(-14)),
            (0x10_0001, 2f32.powi(-14) + 2f32.powi(-34)),
            (0xD0_0000, 0.25),
            (0xD8_0000, 0.375),
            (0xE0_0000, 0.5),
            (0xF0_0000, 1.0),
            (0xFF_FFFF, 1.0),
        ] {
            assert_eq!(
                clear_depth(bits << 8 | 0xA5, true),
                expected,
                "depth {bits:06X}"
            );
        }
    }

    #[test]
    fn normalized_depth_clear_ignores_stencil_and_preserves_unorm_range() {
        assert_eq!(clear_depth(0x0000_00A5, false), 0.0);
        assert_eq!(clear_depth(0xFFFF_FF5A, false), 1.0);
        assert_eq!(
            clear_depth(0x8000_00FF, false),
            0x80_0000 as f32 / 0xFF_FFFF as f32
        );
    }

    /// Exercise the checked-in SPIR-V on actual D32 samples, including the smallest E4M20
    /// subnormal. A UNORM24 packer cannot pass the float-mode assertions for nonzero depths.
    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn compiled_depth_packer_distinguishes_float24_from_unorm24() {
        const WIDTH: u32 = 6;
        let context = Context::new().expect("headless Vulkan required");
        let pipeline = DepthColorPipeline::new(context.vk()).unwrap();
        let source_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let depth = context
            .image(
                WIDTH,
                1,
                vk::Format::D32_SFLOAT,
                source_usage,
                vk::ImageAspectFlags::DEPTH,
            )
            .unwrap();
        // A sampled integer image supplies distinct stencil bytes without relying on a
        // host's combined depth/stencil transfer layout.
        let stencil = context
            .image(
                WIDTH,
                1,
                vk::Format::R8_UINT,
                source_usage,
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        let targets = [false, true].map(|_| {
            context
                .image(
                    WIDTH,
                    1,
                    TARGET_FORMAT,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                    vk::ImageAspectFlags::COLOR,
                )
                .unwrap()
        });
        let staging = context
            .buffer(32, vk::BufferUsageFlags::TRANSFER_SRC, true)
            .unwrap();
        let depths = [0.0f32, 2f32.powi(-34), 2f32.powi(-14), 0.25, 0.5, 1.0];
        let stencils = [0x00u8, 0x01, 0x5A, 0x80, 0xA5, 0xFF];
        // SAFETY: the coherent host mapping has 32 bytes and no submission reads it yet.
        unsafe {
            let bytes = std::slice::from_raw_parts_mut(staging.mapped.unwrap(), 32);
            for (out, value) in bytes[..24].chunks_exact_mut(4).zip(depths) {
                out.copy_from_slice(&value.to_le_bytes());
            }
            bytes[24..30].copy_from_slice(&stencils);
        }
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(2)];
        // SAFETY: a pool reserved for the two descriptors in the test's one set.
        let pool = unsafe {
            context
                .vk()
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .unwrap()
        };
        let set = pipeline
            .set(context.vk(), pool, depth.view, stencil.view)
            .unwrap();
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: WIDTH,
                height: 1,
            },
        };
        context
            .submit_and_wait(|device, command| {
                for (image, offset) in [(&depth, 0), (&stencil, 24)] {
                    barrier(
                        device,
                        command,
                        image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    );
                    let regions = [vk::BufferImageCopy::default()
                        .buffer_offset(offset)
                        .image_subresource(layers(image.aspect))
                        .image_extent(vk::Extent3D {
                            width: WIDTH,
                            height: 1,
                            depth: 1,
                        })];
                    // SAFETY: tightly packed source bytes fit the staging buffer and image.
                    unsafe {
                        device.cmd_copy_buffer_to_image(
                            command,
                            staging.buffer,
                            image.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &regions,
                        );
                    }
                    barrier(
                        device,
                        command,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    );
                }
                for (target, floating) in targets.iter().zip([false, true]) {
                    barrier(
                        device,
                        command,
                        target,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    );
                    pipeline.record(
                        device,
                        command,
                        set,
                        target.view,
                        area,
                        Stencil::Image,
                        floating,
                        [0, 0],
                    );
                }
            })
            .unwrap();
        // Independent literal encodings: [0, min subnormal, min normal, 1/4, 1/2, 1].
        let encodings = [
            [0, 0, 0x000400, 0x400000, 0x800000, 0xFFFFFF],
            [0, 1, 0x100000, 0xD00000, 0xE00000, 0xF00000],
        ];
        for (target, expected_depths) in targets.iter().zip(encodings) {
            let pixels = context
                .read_image(target, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .unwrap();
            for (index, ((pixel, encoded), stencil)) in pixels
                .chunks_exact(4)
                .zip(expected_depths)
                .zip(stencils)
                .enumerate()
            {
                let expected = [
                    (encoded >> 8) as u8,
                    encoded as u8,
                    stencil,
                    (encoded >> 16) as u8,
                ];
                assert_eq!(pixel, expected, "pixel {index}, depth {}", depths[index]);
            }
        }
        // submit_and_wait and read_image have waited for every use of these resources.
        pipeline.destroy(context.vk());
        unsafe {
            context.vk().destroy_descriptor_pool(pool, None);
        }
        context.destroy_buffer(&staging);
        context.destroy_image(&depth);
        context.destroy_image(&stencil);
        for target in &targets {
            context.destroy_image(target);
        }
    }
}
