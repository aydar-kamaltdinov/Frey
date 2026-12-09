// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! EDRAM loads on the GPU: an image takes the bits another image holds for the same EDRAM
//! words (`frey_gpu::edram::tiles` says when and which), each image read as the surface it is
//! (`frey_gpu::edram` for the addresses, `frey_gpu::edram::format` for the bits; the shader in
//! edram_transfer/ follows both and the tests here compare them). One draw from the source
//! image into the destination: no copy of EDRAM in between, no compute pass.
//!
//! A load of a known fill word (a clear another reading made) is a clear of the destination's
//! rectangles, which the renderer does inside the image's next pass (`fill_colour_value`,
//! `fill_depth_value` give the clear values).
//!
//! Images hold one value a pixel (MSAA surfaces are drawn at pixel size): every sample of a
//! source pixel is its value, a destination pixel takes its first sample. Images of more
//! hardware samples are not handled here (the caller refuses them).

use ash::vk;

use frey_gpu::edram::format::{ColorFormat, DepthFormat};
use frey_gpu::edram::tiles::Planes;
use frey_gpu::edram::Surface;

const VERTEX_SPIRV: &[u8] = include_bytes!("copy/copy.vert.spv");

/// The one triangle covering the viewport (`copy.vert`)
const VERTICES: u32 = 3;

/// What a source image is sampled as (`transfer.frag` SRC_*)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceKind {
    Colour,
    Depth,
}

const SOURCE_KINDS: [SourceKind; 2] = [SourceKind::Colour, SourceKind::Depth];

/// What a load writes (`transfer.frag` OUT_*)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Output {
    Colour(vk::Format),
    Depth,
    /// One stencil bit a draw (`STENCIL_BIT_PASSES`), without shader stencil export
    StencilBit,
    /// The stencil byte from the shader (VK_EXT_shader_stencil_export)
    Stencil,
    DepthStencil,
}

/// The colour image formats loads write: every format `xenos_formats::color_format` gives
pub(crate) const COLOUR_FORMATS: [vk::Format; 5] = [
    vk::Format::R8G8B8A8_UNORM,
    vk::Format::R16G16B16A16_SFLOAT,
    vk::Format::R16G16_SFLOAT,
    vk::Format::R32_SFLOAT,
    vk::Format::R32G32_SFLOAT,
];

fn fragment_spirv(source: SourceKind, output: Output) -> &'static [u8] {
    match (source, output) {
        (SourceKind::Colour, Output::Colour(_)) => {
            include_bytes!("edram_transfer/colour_to_colour.spv")
        }
        (SourceKind::Colour, Output::Depth) => include_bytes!("edram_transfer/colour_to_depth.spv"),
        (SourceKind::Colour, Output::StencilBit) => {
            include_bytes!("edram_transfer/colour_to_stencil_bit.spv")
        }
        (SourceKind::Colour, Output::Stencil) => {
            include_bytes!("edram_transfer/colour_to_stencil.spv")
        }
        (SourceKind::Colour, Output::DepthStencil) => {
            include_bytes!("edram_transfer/colour_to_depth_stencil.spv")
        }
        (SourceKind::Depth, Output::Colour(_)) => {
            include_bytes!("edram_transfer/depth_to_colour.spv")
        }
        (SourceKind::Depth, Output::Depth) => include_bytes!("edram_transfer/depth_to_depth.spv"),
        (SourceKind::Depth, Output::StencilBit) => {
            include_bytes!("edram_transfer/depth_to_stencil_bit.spv")
        }
        (SourceKind::Depth, Output::Stencil) => {
            include_bytes!("edram_transfer/depth_to_stencil.spv")
        }
        (SourceKind::Depth, Output::DepthStencil) => {
            include_bytes!("edram_transfer/depth_to_depth_stencil.spv")
        }
    }
}

/// `transfer.frag` ZERO_PASS: the draw that zeroes the stencil byte
const ZERO_PASS: u32 = 8;
const STENCIL_ALL: u32 = 0xFF;

/// The draws of a stencil plane load without stencil export: (bit, reference, write mask).
/// The first zeroes the byte, each of the others sets one bit where the loaded word has it
const STENCIL_BIT_PASSES: [(u32, u32, u32); 9] = [
    (ZERO_PASS, 0, STENCIL_ALL),
    (0, STENCIL_ALL, 1),
    (1, STENCIL_ALL, 2),
    (2, STENCIL_ALL, 4),
    (3, STENCIL_ALL, 8),
    (4, STENCIL_ALL, 16),
    (5, STENCIL_ALL, 32),
    (6, STENCIL_ALL, 64),
    (7, STENCIL_ALL, 128),
];

/// An image as a reading of EDRAM: its surface and the format its values are EDRAM bits of
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Reading {
    pub surface: Surface,
    /// Colour: RB_COLOR_INFO COLOR_FORMAT; depth: RB_DEPTH_INFO DEPTH_FORMAT
    pub format: u32,
}

/// A load's source image: its reading, the planes of each word taken from it, and the bits of
/// the other planes (`frey_gpu::edram::tiles::Load`)
#[derive(Clone, Copy, Debug)]
pub(crate) struct Source {
    pub reading: Reading,
    pub set: vk::DescriptorSet,
    pub image_planes: Planes,
    pub fill: u32,
}

/// Words of the push constants (`transfer.frag` Push)
const PUSH_WORDS: usize = 17;
const PUSH_BYTES: usize = PUSH_WORDS * 4;

fn surface_words(reading: &Reading) -> [u32; 7] {
    let (across, down) = reading.surface.samples.grid();
    [
        reading.surface.base,
        reading.surface.pitch,
        across,
        down,
        reading.surface.size.words(),
        reading.surface.depth as u32,
        reading.format,
    ]
}

fn push(to: &Reading, source: &Source, bit: u32) -> [u8; PUSH_BYTES] {
    let mut words = [0u32; PUSH_WORDS];
    words[..7].copy_from_slice(&surface_words(to));
    words[7..14].copy_from_slice(&surface_words(&source.reading));
    words[14] = source.image_planes.bits();
    words[15] = source.fill;
    words[16] = bit;
    let mut bytes = [0u8; PUSH_BYTES];
    for (out, word) in bytes.chunks_exact_mut(4).zip(words) {
        out.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn viewport(rect: vk::Rect2D) -> vk::Viewport {
    vk::Viewport::default()
        .x(rect.offset.x as f32)
        .y(rect.offset.y as f32)
        .width(rect.extent.width as f32)
        .height(rect.extent.height as f32)
        .max_depth(1.0)
}

/// The smallest rectangle holding all of `rects` (a pass's render area)
pub(crate) fn bounds(rects: &[vk::Rect2D]) -> vk::Rect2D {
    let left = rects.iter().map(|r| r.offset.x).min().unwrap_or(0);
    let top = rects.iter().map(|r| r.offset.y).min().unwrap_or(0);
    let right = rects
        .iter()
        .map(|r| r.offset.x + r.extent.width as i32)
        .max()
        .unwrap_or(0);
    let bottom = rects
        .iter()
        .map(|r| r.offset.y + r.extent.height as i32)
        .max()
        .unwrap_or(0);
    vk::Rect2D {
        offset: vk::Offset2D { x: left, y: top },
        extent: vk::Extent2D {
            width: (right - left) as u32,
            height: (bottom - top) as u32,
        },
    }
}

/// The value an image of colour format field `format` holds where EDRAM's words are `word`
pub(crate) fn fill_colour_value(format: u32, word: u32) -> [f32; 4] {
    ColorFormat::from_field(format).map_or([0.0; 4], |format| format.decode([word, word]))
}

/// Depth and stencil of a depth image (float depth when `floating`) where EDRAM's words are
/// `word`
pub(crate) fn fill_depth_value(floating: bool, word: u32) -> (f32, u32) {
    let (depth, stencil) = DepthFormat::from_field(floating as u32).decode(word);
    (depth, u32::from(stencil))
}

/// Handles only: copied into the recording thread's commands
#[derive(Clone, Copy)]
pub(crate) struct EdramTransfer {
    colour_set_layout: vk::DescriptorSetLayout,
    depth_set_layout: vk::DescriptorSetLayout,
    /// By `SourceKind`
    layouts: [vk::PipelineLayout; 2],
    /// By `SourceKind`, then `COLOUR_FORMATS`
    to_colour: [[vk::Pipeline; COLOUR_FORMATS.len()]; 2],
    /// By `SourceKind`
    to_depth: [vk::Pipeline; 2],
    /// By `SourceKind`: `Output::Stencil` with stencil export, else `Output::StencilBit`
    to_stencil: [vk::Pipeline; 2],
    /// By `SourceKind`: with stencil export only (else depth then stencil)
    to_depth_stencil: [vk::Pipeline; 2],
    stencil_export: bool,
    sampler: vk::Sampler,
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// A load pipeline: one triangle over the viewport with `transfer.frag` for `source` and
/// `output` (dynamic rendering; viewport and scissor dynamic, the stencil reference and write mask
/// too for `Output::StencilBit`)
fn pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vertex: vk::ShaderModule,
    source: SourceKind,
    output: Output,
    depth_format: vk::Format,
) -> Result<vk::Pipeline, vk::Result> {
    let code = words(fragment_spirv(source, output));
    // SAFETY: valid SPIR-V compiled from this crate's sources; destroyed below
    let fragment = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?
    };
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
    let colour_formats: Vec<vk::Format> = match output {
        Output::Colour(format) => vec![format],
        _ => Vec::new(),
    };
    let mut rendering =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&colour_formats);
    if !matches!(output, Output::Colour(_)) {
        rendering = rendering
            .depth_attachment_format(depth_format)
            .stencil_attachment_format(depth_format);
    }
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
    let attachments = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(&attachments[..colour_formats.len()]);
    let writes_depth = matches!(output, Output::Depth | Output::DepthStencil);
    let writes_stencil = matches!(
        output,
        Output::StencilBit | Output::Stencil | Output::DepthStencil
    );
    // Every fragment kept writes: the stencil reference (the shader's, or all ones for a bit
    // draw) replaces the byte under the write mask
    let stencil_op = vk::StencilOpState::default()
        .fail_op(vk::StencilOp::KEEP)
        .pass_op(vk::StencilOp::REPLACE)
        .depth_fail_op(vk::StencilOp::REPLACE)
        .compare_op(vk::CompareOp::ALWAYS)
        .compare_mask(STENCIL_ALL)
        .write_mask(STENCIL_ALL)
        .reference(STENCIL_ALL);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(writes_depth)
        .depth_write_enable(writes_depth)
        .depth_compare_op(vk::CompareOp::ALWAYS)
        .stencil_test_enable(writes_stencil)
        .front(stencil_op)
        .back(stencil_op);
    let mut dynamic_states = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    if output == Output::StencilBit {
        dynamic_states.push(vk::DynamicState::STENCIL_WRITE_MASK);
        dynamic_states.push(vk::DynamicState::STENCIL_REFERENCE);
    }
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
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
    // SAFETY: valid infos; the caller destroys the pipeline, the module goes here
    unsafe {
        let made = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, error)| error)
            .map(|pipelines| pipelines[0]);
        device.destroy_shader_module(fragment, None);
        made
    }
}

impl EdramTransfer {
    pub fn new(
        device: &ash::Device,
        depth_format: vk::Format,
        stencil_export: bool,
    ) -> Result<Self, vk::Result> {
        let binding = |binding: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        };
        // SAFETY: object creation with valid infos; destroyed in `destroy`
        unsafe {
            let set_layout = |bindings: &[vk::DescriptorSetLayoutBinding]| {
                device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings),
                    None,
                )
            };
            let colour_set_layout = set_layout(&[binding(0)])?;
            let depth_set_layout = set_layout(&[binding(0), binding(1)])?;
            let pipeline_layout = |set: vk::DescriptorSetLayout| {
                let sets = [set];
                let ranges = [vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                    .size(PUSH_BYTES as u32)];
                device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&sets)
                        .push_constant_ranges(&ranges),
                    None,
                )
            };
            let layouts = [
                pipeline_layout(colour_set_layout)?,
                pipeline_layout(depth_set_layout)?,
            ];
            let vertex_code = words(VERTEX_SPIRV);
            let vertex = device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&vertex_code),
                None,
            )?;
            let make = |source: SourceKind, output: Output| {
                pipeline(
                    device,
                    layouts[source as usize],
                    vertex,
                    source,
                    output,
                    depth_format,
                )
            };
            let mut to_colour = [[vk::Pipeline::null(); COLOUR_FORMATS.len()]; 2];
            let mut to_depth = [vk::Pipeline::null(); 2];
            let mut to_stencil = [vk::Pipeline::null(); 2];
            let mut to_depth_stencil = [vk::Pipeline::null(); 2];
            for source in SOURCE_KINDS {
                for (index, &format) in COLOUR_FORMATS.iter().enumerate() {
                    to_colour[source as usize][index] = make(source, Output::Colour(format))?;
                }
                to_depth[source as usize] = make(source, Output::Depth)?;
                if stencil_export {
                    to_stencil[source as usize] = make(source, Output::Stencil)?;
                    to_depth_stencil[source as usize] = make(source, Output::DepthStencil)?;
                } else {
                    to_stencil[source as usize] = make(source, Output::StencilBit)?;
                }
            }
            device.destroy_shader_module(vertex, None);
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
                colour_set_layout,
                depth_set_layout,
                layouts,
                to_colour,
                to_depth,
                to_stencil,
                to_depth_stencil,
                stencil_export,
                sampler,
            })
        }
    }

    fn allocate(
        &self,
        device: &ash::Device,
        pool: vk::DescriptorPool,
        layout: vk::DescriptorSetLayout,
        views: &[vk::ImageView],
        image_layout: vk::ImageLayout,
    ) -> Result<vk::DescriptorSet, vk::Result> {
        let layouts = [layout];
        // SAFETY: allocation from a pool of the caller's, then valid writes into the new set
        unsafe {
            let set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )?[0];
            for (binding, &view) in views.iter().enumerate() {
                let image = [vk::DescriptorImageInfo::default()
                    .sampler(self.sampler)
                    .image_view(view)
                    .image_layout(image_layout)];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&image);
                device.update_descriptor_sets(&[write], &[]);
            }
            Ok(set)
        }
    }

    /// A set for loads from a colour image (`view`, in SHADER_READ_ONLY_OPTIMAL)
    pub fn colour_set(
        &self,
        device: &ash::Device,
        pool: vk::DescriptorPool,
        view: vk::ImageView,
    ) -> Result<vk::DescriptorSet, vk::Result> {
        self.allocate(
            device,
            pool,
            self.colour_set_layout,
            &[view],
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
    }

    /// A set for loads from a depth image (views of its depth and stencil aspects, in
    /// DEPTH_STENCIL_READ_ONLY_OPTIMAL)
    pub fn depth_set(
        &self,
        device: &ash::Device,
        pool: vk::DescriptorPool,
        depth: vk::ImageView,
        stencil: vk::ImageView,
    ) -> Result<vk::DescriptorSet, vk::Result> {
        self.allocate(
            device,
            pool,
            self.depth_set_layout,
            &[depth, stencil],
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        )
    }

    fn bind(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        pipeline: vk::Pipeline,
        source: &Source,
    ) {
        let kind = source_kind(source);
        // SAFETY: inside the caller's recording; the set matches the layout of its kind
        unsafe {
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                self.layouts[kind as usize],
                0,
                &[source.set],
                &[],
            );
        }
    }

    fn draw_rects(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        to: &Reading,
        source: &Source,
        bit: u32,
        rects: &[vk::Rect2D],
    ) {
        let kind = source_kind(source);
        // SAFETY: inside a rendering pass with a load pipeline of this kind bound
        unsafe {
            device.cmd_push_constants(
                command,
                self.layouts[kind as usize],
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &push(to, source, bit),
            );
            for &rect in rects {
                device.cmd_set_viewport(command, 0, &[viewport(rect)]);
                device.cmd_set_scissor(command, 0, &[rect]);
                device.cmd_draw(command, VERTICES, 1, 0, 0);
            }
        }
    }

    /// Records the load of `rects` of a colour image (`view`, of `format`, in
    /// COLOR_ATTACHMENT_OPTIMAL) read as `to` from `source`. Outside any rendering pass; binds
    /// its own pipeline and set. The rest of the image is kept
    pub fn load_colour(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        view: vk::ImageView,
        format: vk::Format,
        to: &Reading,
        source: &Source,
        rects: &[vk::Rect2D],
    ) -> Result<(), String> {
        let index = COLOUR_FORMATS
            .iter()
            .position(|&known| known == format)
            .ok_or_else(|| format!("EDRAM load into a colour image of {format:?}"))?;
        let kind = source_kind(source);
        let attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        // SAFETY: the view is a colour attachment in the stated layout
        unsafe {
            device.cmd_begin_rendering(
                command,
                &vk::RenderingInfo::default()
                    .render_area(bounds(rects))
                    .layer_count(1)
                    .color_attachments(&attachment),
            );
        }
        self.bind(
            device,
            command,
            self.to_colour[kind as usize][index],
            source,
        );
        self.draw_rects(device, command, to, source, 0, rects);
        // SAFETY: ends the pass begun above
        unsafe { device.cmd_end_rendering(command) };
        Ok(())
    }

    /// Records the load of `planes` of `rects` of a depth image (`view`, in `layout`) read as
    /// `to` from `source`. Outside any rendering pass. The other plane and the rest of the
    /// image are kept
    #[allow(clippy::too_many_arguments)]
    pub fn load_depth(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        view: vk::ImageView,
        layout: vk::ImageLayout,
        to: &Reading,
        source: &Source,
        planes: Planes,
        rects: &[vk::Rect2D],
    ) {
        let kind = source_kind(source) as usize;
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(layout)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        // SAFETY: the view is a depth and stencil attachment in the stated layout
        unsafe {
            device.cmd_begin_rendering(
                command,
                &vk::RenderingInfo::default()
                    .render_area(bounds(rects))
                    .layer_count(1)
                    .depth_attachment(&attachment)
                    .stencil_attachment(&attachment),
            );
        }
        let (depth, stencil) = (
            planes.contains(Planes::HIGH24),
            planes.contains(Planes::LOW8),
        );
        if depth && stencil && self.stencil_export {
            self.bind(device, command, self.to_depth_stencil[kind], source);
            self.draw_rects(device, command, to, source, 0, rects);
        } else {
            if depth {
                self.bind(device, command, self.to_depth[kind], source);
                self.draw_rects(device, command, to, source, 0, rects);
            }
            if stencil {
                self.bind(device, command, self.to_stencil[kind], source);
                self.stencil_draws(device, command, to, source, rects);
            }
        }
        // SAFETY: ends the pass begun above
        unsafe { device.cmd_end_rendering(command) };
    }

    /// The stencil plane's draws with the stencil pipeline bound: one with stencil export, one
    /// a bit and one to zero the byte without
    fn stencil_draws(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        to: &Reading,
        source: &Source,
        rects: &[vk::Rect2D],
    ) {
        if self.stencil_export {
            self.draw_rects(device, command, to, source, 0, rects);
            return;
        }
        for (bit, reference, mask) in STENCIL_BIT_PASSES {
            let faces = vk::StencilFaceFlags::FRONT_AND_BACK;
            // SAFETY: the bit pipeline's reference and write mask are dynamic
            unsafe {
                device.cmd_set_stencil_reference(command, faces, reference);
                device.cmd_set_stencil_write_mask(command, faces, mask);
            }
            self.draw_rects(device, command, to, source, bit, rects);
        }
    }

    pub fn destroy(&self, device: &ash::Device) {
        // SAFETY: the caller has waited for the device to be idle
        unsafe {
            device.destroy_sampler(self.sampler, None);
            let pipelines = self
                .to_colour
                .iter()
                .flatten()
                .chain(&self.to_depth)
                .chain(&self.to_stencil)
                .chain(&self.to_depth_stencil);
            for &pipeline in pipelines {
                if pipeline != vk::Pipeline::null() {
                    device.destroy_pipeline(pipeline, None);
                }
            }
            for layout in self.layouts {
                device.destroy_pipeline_layout(layout, None);
            }
            device.destroy_descriptor_set_layout(self.colour_set_layout, None);
            device.destroy_descriptor_set_layout(self.depth_set_layout, None);
        }
    }
}

fn source_kind(source: &Source) -> SourceKind {
    if source.reading.surface.depth {
        SourceKind::Depth
    } else {
        SourceKind::Colour
    }
}
