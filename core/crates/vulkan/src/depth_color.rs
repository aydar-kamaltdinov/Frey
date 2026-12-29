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

use crate::copy::{
    allocate_sampler_set, fragment_pipeline_layout, fragment_sampler_set_layout,
    fullscreen_pipeline_with, fullscreen_vertex, nearest_sampler, shader_module, viewport_of,
    STENCIL_BIT_PASSES,
};

const FRAGMENT_SPIRV: &[u8] = include_bytes!("copy/depth_color.frag.spv");
// Build this variant with glslangValidator -V --target-env vulkan1.2
// -DNUMERIC_DEPTH=1 depth_color.frag -o depth_resolve.frag.spv.
const RESOLVE_SPIRV: &[u8] = include_bytes!("copy/depth_resolve.frag.spv");
/// The colour targets it writes: 8:8:8:8
const TARGET_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
pub(crate) const NUMERIC_RESOLVE_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::SAMPLED.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw()
        | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw(),
);
/// One triangle covers the viewport
const VERTICES: u32 = 3;
/// The fragment shader's push constants: source displacement, stencil source/value and
/// depth number format. The ivec2 comes first so the following scalars need no padding.
const PUSH_BYTES: u32 = 20;

/// The numeric centre is used when decoding guest textures and for MSAA.
pub(crate) fn clear_depth(word: u32, floating: bool) -> f32 {
    frey_gpu::edram::format::DepthFormat::from_field(floating as u32)
        .decode(word)
        .0
}

/// A single-sample D32 image holds the lowest f32 rounding to this E4M20
/// code. The midpoint belongs to the even code, so odd codes start one
/// float later. Repacking the image recovers the original EDRAM bits.
pub(crate) fn attachment_depth(word: u32, floating: bool) -> f32 {
    let depth = clear_depth(word, floating);
    if !floating || depth == 0.0 {
        return depth;
    }
    let midpoint = if depth <= 2f32.powi(-14) {
        (depth - 2f32.powi(-35)).to_bits()
    } else {
        depth.to_bits() - 4
    };
    let code = (word >> 8).min(0xF0_0000);
    f32::from_bits(midpoint + (code & 1))
}

/// The stencil byte of the packed colour
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stencil {
    /// The draw wrote none: the colour's low byte (red) is left as it is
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
    /// All channels, and all but red (`Stencil::Kept`)
    pipelines: [vk::Pipeline; 2],
    /// None before the first resolve, a null pipeline when dual output is unavailable.
    resolve: Option<vk::Pipeline>,
    /// Texel fetches only: nearest (the stencil view is an integer format)
    sampler: vk::Sampler,
}

fn depth_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vertex: vk::ShaderModule,
    fragment: vk::ShaderModule,
    formats: &[vk::Format],
    mask: vk::ColorComponentFlags,
) -> Result<vk::Pipeline, vk::Result> {
    fullscreen_pipeline_with(
        device,
        layout,
        vertex,
        fragment,
        formats,
        mask,
        None,
        vk::PipelineDepthStencilStateCreateInfo::default(),
        &[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR],
    )
}

impl DepthColorPipeline {
    pub fn new(device: &ash::Device) -> Result<Self, vk::Result> {
        let set_layout = fragment_sampler_set_layout(device, 2)?;
        let layout = fragment_pipeline_layout(device, set_layout, PUSH_BYTES)?;
        let vertex = fullscreen_vertex(device)?;
        let fragment = shader_module(device, FRAGMENT_SPIRV)?;
        let masks = [
            vk::ColorComponentFlags::RGBA,
            vk::ColorComponentFlags::G | vk::ColorComponentFlags::B | vk::ColorComponentFlags::A,
        ];
        let mut pipelines = [vk::Pipeline::null(); 2];
        for (pipeline, mask) in pipelines.iter_mut().zip(masks) {
            *pipeline = depth_pipeline(device, layout, vertex, fragment, &[TARGET_FORMAT], mask)?;
        }
        // SAFETY: shader modules are no longer needed once pipelines are created
        unsafe {
            device.destroy_shader_module(vertex, None);
            device.destroy_shader_module(fragment, None);
        }
        let sampler = nearest_sampler(device)?;
        Ok(Self {
            set_layout,
            layout,
            pipelines,
            resolve: None,
            sampler,
        })
    }

    /// Makes the depth resolve's pipeline on its first use: one drawing writes the numeric
    /// R32 output and the packed 8:8:8:8 bits (`record_resolve`)
    pub(crate) fn prepare_resolve(
        &mut self,
        context: &crate::context::Context,
    ) -> Result<(), String> {
        if self.resolve.is_none() {
            let pipeline = self
                .make_resolve_pipeline(context)
                .map_err(|error| format!("depth resolve pipeline: {error}"))?;
            self.resolve = Some(pipeline);
        }
        Ok(())
    }

    fn make_resolve_pipeline(
        &self,
        context: &crate::context::Context,
    ) -> Result<vk::Pipeline, vk::Result> {
        let device = context.vk();
        // SAFETY: query the selected device for R32_SFLOAT support.
        unsafe {
            let _ = context
                .device
                .instance
                .get_physical_device_image_format_properties(
                    context.device.physical,
                    vk::Format::R32_SFLOAT,
                    vk::ImageType::TYPE_2D,
                    vk::ImageTiling::OPTIMAL,
                    NUMERIC_RESOLVE_USAGE,
                    vk::ImageCreateFlags::empty(),
                )?;
        }
        let vertex = fullscreen_vertex(device)?;
        let result = shader_module(device, RESOLVE_SPIRV).and_then(|fragment| {
            let result = depth_pipeline(
                device,
                self.layout,
                vertex,
                fragment,
                &[TARGET_FORMAT, vk::Format::R32_SFLOAT],
                vk::ColorComponentFlags::RGBA,
            );
            // SAFETY: fragment module created above
            unsafe { device.destroy_shader_module(fragment, None) };
            result
        });
        // SAFETY: vertex module created above
        unsafe { device.destroy_shader_module(vertex, None) };
        result
    }

    /// Whether it can write a target of `format` with `samples` samples a pixel: 8:8:8:8
    /// (`TARGET_FORMAT`) without MSAA. Its pipelines draw one sample a pixel and the shader
    /// reads depth and stencil through `sampler2D`/`usampler2D` (`copy/depth_color.frag`),
    /// which an MSAA depth image cannot be bound to
    pub fn writes(format: vk::Format, samples: u32) -> bool {
        format == TARGET_FORMAT && samples <= 1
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
        allocate_sampler_set(
            device,
            pool,
            self.set_layout,
            self.sampler,
            &[depth, stencil],
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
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
        self.record_outputs(
            device,
            command,
            set,
            target,
            None,
            render_area,
            areas,
            stencil,
            floating_depth as u32,
            delta,
        );
    }

    /// Records both depth views into the same rectangle from one sampled depth/stencil image.
    pub(crate) fn record_resolve(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        set: vk::DescriptorSet,
        packed: vk::ImageView,
        numeric: vk::ImageView,
        area: vk::Rect2D,
        floating_depth: bool,
        source_samples: u32,
        delta: [i32; 2],
    ) {
        // Bit 1 asks the numeric output to undo the D32 lower-bound encoding.
        // A resolved MSAA source already contains numeric depth.
        let lower_bound = floating_depth && source_samples == 1;
        self.record_outputs(
            device,
            command,
            set,
            packed,
            Some(numeric),
            area,
            &[area],
            Stencil::Image,
            floating_depth as u32 | ((lower_bound as u32) << 1),
            delta,
        );
    }

    fn record_outputs(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        set: vk::DescriptorSet,
        target: vk::ImageView,
        numeric: Option<vk::ImageView>,
        render_area: vk::Rect2D,
        areas: &[vk::Rect2D],
        stencil: Stencil,
        depth_flags: u32,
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
        let pipeline = if numeric.is_some() {
            self.resolve.expect("prepared dual resolve pipeline")
        } else {
            pipeline
        };
        let words = [
            delta[0] as u32,
            delta[1] as u32,
            use_constant,
            constant,
            depth_flags,
        ];
        let mut push = [0u8; PUSH_BYTES as usize];
        for (out, word) in push.chunks_exact_mut(4).zip(words) {
            out.copy_from_slice(&word.to_le_bytes());
        }
        let attachments = [target, numeric.unwrap_or_default()].map(|view| {
            vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
        });
        // SAFETY: recording into a command buffer being recorded, outside rendering
        unsafe {
            device.cmd_begin_rendering(
                command,
                &vk::RenderingInfo::default()
                    .render_area(render_area)
                    .layer_count(1)
                    .color_attachments(&attachments[..1 + usize::from(numeric.is_some())]),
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
                device.cmd_set_viewport(command, 0, &[viewport_of(area)]);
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
            if let Some(resolve) = self.resolve {
                device.destroy_pipeline(resolve, None);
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
    /// Writes the stencil (`STENCIL_BIT_PASSES`), depth untouched
    stencil_pipeline: vk::Pipeline,
    sampler: vk::Sampler,
}

/// Its push constants: the depth number format, then the stencil pass's bit
const COLOR_DEPTH_PUSH_BYTES: u32 = 8;

impl ColorDepthPipeline {
    pub fn new(device: &ash::Device, depth_format: vk::Format) -> Result<Self, vk::Result> {
        let set_layout = fragment_sampler_set_layout(device, 1)?;
        let layout = fragment_pipeline_layout(device, set_layout, COLOR_DEPTH_PUSH_BYTES)?;
        let vertex = fullscreen_vertex(device)?;
        let fragment = shader_module(device, COLOR_DEPTH_SPIRV)?;
        let stencil_fragment = shader_module(device, COLOR_STENCIL_SPIRV)?;
        let depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::ALWAYS);
        let pipeline = fullscreen_pipeline_with(
            device,
            layout,
            vertex,
            fragment,
            &[],
            vk::ColorComponentFlags::empty(),
            Some(depth_format),
            depth,
            &[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR],
        )?;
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
        let stencil_pipeline = fullscreen_pipeline_with(
            device,
            layout,
            vertex,
            stencil_fragment,
            &[],
            vk::ColorComponentFlags::empty(),
            Some(depth_format),
            stencil_depth,
            &[
                vk::DynamicState::VIEWPORT,
                vk::DynamicState::SCISSOR,
                vk::DynamicState::STENCIL_WRITE_MASK,
                vk::DynamicState::STENCIL_REFERENCE,
            ],
        )?;
        // SAFETY: shader modules are no longer needed once pipelines are created
        unsafe {
            device.destroy_shader_module(vertex, None);
            device.destroy_shader_module(fragment, None);
            device.destroy_shader_module(stencil_fragment, None);
        }
        let sampler = nearest_sampler(device)?;
        Ok(Self {
            set_layout,
            layout,
            pipeline,
            stencil_pipeline,
            sampler,
        })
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
        allocate_sampler_set(
            device,
            pool,
            self.set_layout,
            self.sampler,
            &[color],
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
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
            device.cmd_set_viewport(command, 0, &[viewport_of(area)]);
            device.cmd_set_scissor(command, 0, &[area]);
            device.cmd_draw(command, VERTICES, 1, 0, 0);
            // The stencil byte, a bit a pass (same set and layout)
            device.cmd_bind_pipeline(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                self.stencil_pipeline,
            );
            for (bit, reference, mask) in STENCIL_BIT_PASSES {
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
    fn packing_writes_only_single_sample_8888_targets() {
        assert!(DepthColorPipeline::writes(TARGET_FORMAT, 1));
        // MSAA: the shader's sampler2D cannot read an MSAA depth image
        for samples in [2, 4] {
            assert!(!DepthColorPipeline::writes(TARGET_FORMAT, samples));
        }
        for format in [
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R16G16_SFLOAT,
            vk::Format::R32_SFLOAT,
        ] {
            assert!(!DepthColorPipeline::writes(format, 1));
        }
    }

    #[test]
    fn float24_attachment_edges_round_trip_and_exclude_the_preceding_float() {
        use frey_gpu::edram::format::DepthFormat::Float24;
        assert_eq!(attachment_depth(0xff, true), 0.0);
        for exponent in 0..=15 {
            for mantissa in [0, 1, 2, 3, 0x7ffff, 0x80000, 0xffffe, 0xfffff] {
                let code = (exponent << 20) | mantissa;
                if !(1..=0xF0_0000).contains(&code) {
                    continue;
                }
                let edge = attachment_depth(code << 8 | 0xff, true);
                assert_eq!(Float24.encode(edge, 0) >> 8, code);
                assert_eq!(
                    Float24.encode(f32::from_bits(edge.to_bits() - 1), 0) >> 8,
                    code - 1
                );
            }
        }
        assert_eq!(
            attachment_depth(u32::MAX, true),
            attachment_depth(0xf000_0000, true)
        );
        assert_eq!(attachment_depth(u32::MAX, false), 1.0);
    }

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
        const WIDTH: u32 = 8;
        const DEPTH_BYTES: usize = WIDTH as usize * 4;
        let context = Context::new().expect("headless Vulkan required");
        let mut pipeline = DepthColorPipeline::new(context.vk()).unwrap();
        let source_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let depth = context
            .image(
                WIDTH,
                1,
                vk::Format::D32_SFLOAT,
                source_usage | vk::ImageUsageFlags::TRANSFER_SRC,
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
        pipeline
            .prepare_resolve(&context)
            .expect("depth resolve pipeline");
        let dual = [(false, 1), (true, 1), (true, 4)].map(|(floating, samples)| {
            let images = [TARGET_FORMAT, vk::Format::R32_SFLOAT].map(|format| {
                context
                    .image(
                        WIDTH + 2,
                        1,
                        format,
                        NUMERIC_RESOLVE_USAGE,
                        vk::ImageAspectFlags::COLOR,
                    )
                    .unwrap()
            });
            (floating, samples, images)
        });
        let staging = context
            .buffer(
                u64::from(WIDTH) * 5,
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )
            .unwrap();
        let depths = [
            0.0f32,
            // Lower bounds for codes 1 (odd) and 0x100000 (even).
            f32::from_bits(2f32.powi(-35).to_bits() + 1),
            2f32.powi(-14) - 2f32.powi(-35),
            0.25,
            0.5,
            1.0,
            -0.0,
            f32::from_bits(1),
        ];
        let stencils = [0x00u8, 0x01, 0x5A, 0x80, 0xA5, 0xFF, 0x33, 0x11];
        // SAFETY: the coherent host mapping contains the allocated depth and stencil words.
        unsafe {
            let bytes = std::slice::from_raw_parts_mut(staging.mapped.unwrap(), WIDTH as usize * 5);
            for (out, value) in bytes[..DEPTH_BYTES].chunks_exact_mut(4).zip(depths) {
                out.copy_from_slice(&value.to_le_bytes());
            }
            bytes[DEPTH_BYTES..].copy_from_slice(&stencils);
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
                for (image, offset) in [(&depth, 0), (&stencil, DEPTH_BYTES as u64)] {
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
                for (floating, samples, images) in &dual {
                    for image in images {
                        barrier(
                            device,
                            command,
                            image,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        );
                        // SAFETY: the whole color image has transfer-destination usage/layout.
                        unsafe {
                            device.cmd_clear_color_image(
                                command,
                                image.image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                &vk::ClearColorValue { float32: [1.0; 4] },
                                &[crate::context::range(image.aspect)],
                            );
                        }
                        barrier(
                            device,
                            command,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        );
                    }
                    pipeline.record_resolve(
                        device,
                        command,
                        set,
                        images[0].view,
                        images[1].view,
                        vk::Rect2D {
                            offset: vk::Offset2D { x: 1, y: 0 },
                            ..area
                        },
                        *floating,
                        *samples,
                        [-1, 0],
                    );
                }
            })
            .unwrap();
        // Independent literal encodings: [0, min subnormal, min normal, 1/4, 1/2, 1].
        let encodings: [[u32; WIDTH as usize]; 2] = [
            [0, 0, 0x000400, 0x400000, 0x800000, 0xFFFFFF, 0, 0],
            [0, 1, 0x100000, 0xD00000, 0xE00000, 0xF00000, 0, 0],
        ];
        for (mode, (target, expected_depths)) in targets.iter().zip(encodings).enumerate() {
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
                    stencil,
                    encoded as u8,
                    (encoded >> 8) as u8,
                    (encoded >> 16) as u8,
                ];
                assert_eq!(pixel, expected, "pixel {index}, depth {}", depths[index]);
            }
            for (_, _, [packed, _]) in dual
                .iter()
                .filter(|(floating, ..)| *floating as usize == mode)
            {
                let result = context
                    .read_image(packed, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .unwrap();
                assert_eq!(&result[4..4 + DEPTH_BYTES], pixels);
                assert_eq!(&result[..4], &[255; 4]);
                assert_eq!(&result[4 + DEPTH_BYTES..], &[255; 4]);
            }
        }
        let source = context
            .read_image(&depth, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .unwrap();
        for (floating, samples, images) in &dual {
            let numeric = context
                .read_image(&images[1], vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .unwrap();
            if *floating && *samples == 1 {
                let expected = encodings[1].map(|code| clear_depth(code << 8, true).to_le_bytes());
                assert_eq!(&numeric[4..4 + DEPTH_BYTES], expected.as_flattened());
            } else {
                assert_eq!(&numeric[4..4 + DEPTH_BYTES], source);
            }
            assert_eq!(&numeric[..4], &1.0f32.to_le_bytes());
            assert_eq!(&numeric[4 + DEPTH_BYTES..], &1.0f32.to_le_bytes());
            for target in images {
                context.destroy_image(target);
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
