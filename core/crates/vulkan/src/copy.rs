// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Image copies by drawing: a triangle over the destination rectangle whose pixels fetch the
//! source texels (`copy/copy.vert`, `copy/copy.frag`, compiled with
//! `glslangValidator -V --target-env vulkan1.1 <file> -o <file>.spv`).
//!
//! Resolves and cube faces were vkCmdCopyImage; Adreno's driver maps fresh GPU memory for every
//! such copy and unmaps it when the command pool resets (over a third of the GPU thread in an
//! NFS MW race, simpleperf). A draw needs nothing from the driver's allocator.

use ash::vk;

const VERTEX_SPIRV: &[u8] = include_bytes!("copy/copy.vert.spv");
const FRAGMENT_SPIRV: &[u8] = include_bytes!("copy/copy.frag.spv");
/// The fragment shader's push constant: the source origin minus the destination origin, the
/// colour scale (a resolve's exponent bias; 1 otherwise) and the gather (`Gather`) with the
/// conversion starting at bit 9 (`Clamp`)
const PUSH_BYTES: u32 = 16;

/// How a destination pixel takes the source (`copy/copy.frag`): one texel, or the samples of a
/// 4x MSAA surface drawn at its samples (2×2 a pixel: the wide image `edram_alias` gives),
/// as RB_COPY_CONTROL COPY_SAMPLE_SELECT asks (a2xx rnndb `a2xx_rb_copy_sample_select`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gather {
    Texel,
    /// Sample 0-3 alone
    Sample(u32),
    /// The mean of samples 0 and 1 (0) or 2 and 3 (1)
    Pair(u32),
    /// The mean of all four
    All,
}

/// Where sample n lies in its pixel's 2×2 block: (n & 1, n >> 1). Not known from a document:
/// a resolve of one sample or a pair names it in the report; the mean of all four does not
/// depend on it
pub const SAMPLE_PLACES: &str = "sample n at (n & 1, n >> 1) of its 2x2 block";

impl Gather {
    /// RB_COPY_CONTROL bits 4-6 of a resolve of a 4x surface drawn at its samples
    pub fn from_sample_select(select: u32) -> Self {
        match select {
            0..=3 => Gather::Sample(select),
            4 => Gather::Pair(0),
            5 => Gather::Pair(1),
            _ => Gather::All,
        }
    }

    fn code(self) -> u32 {
        match self {
            Gather::Texel => 0,
            Gather::Sample(n) => 1 + n.min(3),
            Gather::Pair(pair) => 5 + pair.min(1),
            Gather::All => 7,
        }
    }
}
/// Destination formats (resolve outputs), one pipeline each: every format `resolve_format`
/// gives (16 float: Alone in the Dark's shadow map)
pub const FORMATS: [vk::Format; 8] = [
    vk::Format::R8G8B8A8_UNORM,
    vk::Format::R16G16B16A16_SFLOAT,
    vk::Format::A2B10G10R10_UNORM_PACK32,
    vk::Format::R16G16_SFLOAT,
    vk::Format::R32_SFLOAT,
    vk::Format::R8_UNORM,
    vk::Format::R16_SFLOAT,
    vk::Format::R16_UNORM,
];
/// First conversion bit in the gather word (`Clamp`)
const CLAMP_SHIFT: u32 = 9;

/// Conversion applied by the copy shader when storing or reading a resolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Clamp {
    None,
    /// 0..1 (unsigned normalized)
    Unit,
    /// -1..1 (signed normalized)
    SignedUnit,
    /// RGB as the bits of the nearest 7e3 float over 1023: a 2:10:10:10 texture of a 7e3
    /// surface's output (`float10_alias`) reads the bits the resolve kept
    Float7e3Bits,
    /// RGB 0..31.875, alpha 0..1: what a 7e3 surface holds (blending into it saturates there;
    /// kept as half floats, the surface's copies clamp)
    Float7e3Range,
    /// Unsigned 16-bit integers (0..65535, rounded) over 65535: a resolve into a 16-bit
    /// fixed-point format with an integer number format stores the integers, and the output
    /// holds what a fetch of them reads as a fraction (an integer fetch times the range again)
    Unsigned16Integer,
    /// The word of an 8:8:8:8 texel as the four fields of a 2:10:10:10 one: a 2:10:10:10
    /// texture of an 8:8:8:8 output reads its bits
    Word8888As2101010,
    /// The same, the word with red and blue swapped (`RESOLVE_SWAP_RED_BLUE`)
    SwappedWord8888As2101010,
    /// Map selected image channels from [0, 1] to [-1, 1] before sampling.
    Biased(u8),
}

impl Clamp {
    // copy.frag: three range bits followed by the four biased channel bits.
    fn code(self) -> u32 {
        const RANGE_BITS: u32 = 3;
        match self {
            Self::None => 0,
            Self::Unit => 1,
            Self::SignedUnit => 2,
            Self::Float7e3Bits => 3,
            Self::Float7e3Range => 4,
            Self::Unsigned16Integer => 5,
            Self::Word8888As2101010 => 6,
            Self::SwappedWord8888As2101010 => 7,
            Self::Biased(mask) => u32::from(mask) << RANGE_BITS,
        }
    }
}
/// One triangle covers the viewport
const VERTICES: u32 = 3;

/// Handles only: copied into the recording thread's commands (`recorder`)
#[derive(Clone, Copy)]
pub struct CopyPipeline {
    pub set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    /// One per `FORMATS` entry
    pipelines: [vk::Pipeline; FORMATS.len()],
}

/// The draws of a stencil plane load without shader stencil export: (bit, reference, write mask).
/// Bit 8 zeroes the byte first; bits 0..7 set each bit where the source has it.
pub(crate) const STENCIL_BIT_PASSES: [(u32, u32, u32); 9] = [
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

/// A shader module from SPIR-V bytes
pub(crate) fn shader_module(
    device: &ash::Device,
    bytes: &[u8],
) -> Result<vk::ShaderModule, vk::Result> {
    let code: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("4 bytes")))
        .collect();
    // SAFETY: valid SPIR-V compiled from this crate's sources; the caller destroys the module
    unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }
}

/// The vertex shader every full-viewport pass draws its one triangle with
pub(crate) fn fullscreen_vertex(device: &ash::Device) -> Result<vk::ShaderModule, vk::Result> {
    shader_module(device, VERTEX_SPIRV)
}

/// Nearest-filtered, clamp-to-edge sampler shared by texel-fetching helper passes
pub(crate) fn nearest_sampler(device: &ash::Device) -> Result<vk::Sampler, vk::Result> {
    // SAFETY: valid sampler info; the caller destroys the sampler
    unsafe {
        device.create_sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
            None,
        )
    }
}

/// Descriptor set layout with `count` fragment combined-image-sampler bindings (0..count)
pub(crate) fn fragment_sampler_set_layout(
    device: &ash::Device,
    count: u32,
) -> Result<vk::DescriptorSetLayout, vk::Result> {
    let bindings: Vec<_> = (0..count)
        .map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        })
        .collect();
    // SAFETY: valid descriptor set layout info; the caller destroys the layout
    unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            None,
        )
    }
}

/// Pipeline layout with one descriptor set and a fragment push-constant range of `push_bytes`
pub(crate) fn fragment_pipeline_layout(
    device: &ash::Device,
    set_layout: vk::DescriptorSetLayout,
    push_bytes: u32,
) -> Result<vk::PipelineLayout, vk::Result> {
    let set_layouts = [set_layout];
    let ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .size(push_bytes)];
    // SAFETY: valid pipeline layout info; the caller destroys the layout
    unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&ranges),
            None,
        )
    }
}

/// Allocates one descriptor set from `pool` and writes `views` to bindings `0..views.len()`
pub(crate) fn allocate_sampler_set(
    device: &ash::Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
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
        let infos: Vec<_> = views
            .iter()
            .map(|&view| {
                [vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(view)
                    .image_layout(image_layout)]
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(info)
            })
            .collect();
        device.update_descriptor_sets(&writes, &[]);
        Ok(set)
    }
}

/// A full-depth viewport matching `area`
pub(crate) fn viewport_of(area: vk::Rect2D) -> vk::Viewport {
    vk::Viewport::default()
        .x(area.offset.x as f32)
        .y(area.offset.y as f32)
        .width(area.extent.width as f32)
        .height(area.extent.height as f32)
        .max_depth(1.0)
}

/// A pipeline drawing one triangle over the viewport with dynamic rendering.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fullscreen_pipeline_with(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vertex: vk::ShaderModule,
    fragment: vk::ShaderModule,
    color_formats: &[vk::Format],
    color_mask: vk::ColorComponentFlags,
    depth_stencil_format: Option<vk::Format>,
    depth_stencil: vk::PipelineDepthStencilStateCreateInfo<'_>,
    dynamic_states: &[vk::DynamicState],
) -> Result<vk::Pipeline, vk::Result> {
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
    let mut rendering =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(color_formats);
    if let Some(format) = depth_stencil_format {
        rendering = rendering
            .depth_attachment_format(format)
            .stencil_attachment_format(format);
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
    let attachments =
        [vk::PipelineColorBlendAttachmentState::default().color_write_mask(color_mask); 2];
    let blend = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(&attachments[..color_formats.len()]);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dynamic_states);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .depth_stencil_state(&depth_stencil)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    // SAFETY: valid infos; the caller destroys the pipeline
    unsafe {
        match device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) {
            Ok(pipelines) => Ok(pipelines[0]),
            Err((pipelines, error)) => {
                for pipeline in pipelines {
                    device.destroy_pipeline(pipeline, None);
                }
                Err(error)
            }
        }
    }
}

/// A pipeline drawing one triangle over the viewport into one colour attachment of
/// `format` with `fragment` (dynamic rendering; viewport and scissor dynamic, no blending)
pub(crate) fn fullscreen_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vertex: vk::ShaderModule,
    fragment: vk::ShaderModule,
    format: vk::Format,
) -> Result<vk::Pipeline, vk::Result> {
    fullscreen_pipeline_with(
        device,
        layout,
        vertex,
        fragment,
        &[format],
        vk::ColorComponentFlags::RGBA,
        None,
        vk::PipelineDepthStencilStateCreateInfo::default(),
        &[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR],
    )
}

impl CopyPipeline {
    pub fn new(device: &ash::Device) -> Result<Self, vk::Result> {
        let set_layout = fragment_sampler_set_layout(device, 1)?;
        let layout = fragment_pipeline_layout(device, set_layout, PUSH_BYTES)?;
        let vertex = fullscreen_vertex(device)?;
        let fragment = shader_module(device, FRAGMENT_SPIRV)?;
        let mut pipelines = [vk::Pipeline::null(); FORMATS.len()];
        for (pipeline, &format) in pipelines.iter_mut().zip(FORMATS.iter()) {
            *pipeline = fullscreen_pipeline(device, layout, vertex, fragment, format)?;
        }
        // SAFETY: shader modules are no longer needed once pipelines are created
        unsafe {
            device.destroy_shader_module(vertex, None);
            device.destroy_shader_module(fragment, None);
        }
        Ok(Self {
            set_layout,
            layout,
            pipelines,
        })
    }

    /// A descriptor set for sampling `view` (in SHADER_READ_ONLY_OPTIMAL), from `pool`.
    pub fn set(
        &self,
        device: &ash::Device,
        pool: vk::DescriptorPool,
        view: vk::ImageView,
        sampler: vk::Sampler,
    ) -> Result<vk::DescriptorSet, vk::Result> {
        allocate_sampler_set(
            device,
            pool,
            self.set_layout,
            sampler,
            &[view],
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
    }

    /// Records the copy of the source behind `set` into `target` (a COLOR_ATTACHMENT_OPTIMAL
    /// view of `format`, one of `FORMATS`): the destination rectangle `area` gets the texels from `area`'s origin moved by
    /// `delta` (source origin minus destination origin), RGB times `scale`, clamped as
    /// `clamp` says. Outside any rendering pass; binds its
    /// own pipeline and set (the caller rebinds its own afterwards).
    pub fn record(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        set: vk::DescriptorSet,
        target: vk::ImageView,
        format: vk::Format,
        area: vk::Rect2D,
        delta: [i32; 2],
        scale: f32,
        gather: Gather,
        clamp: Clamp,
    ) {
        let pipeline = FORMATS
            .iter()
            .position(|&f| f == format)
            .map_or(self.pipelines[0], |index| self.pipelines[index]);
        // The triangle writes every component of every pixel in `area`. Pixels outside the
        // render area retain their contents, including between adjacent partial copies.
        let attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(target)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let gather = gather.code() | clamp.code() << CLAMP_SHIFT;
        let mut push = [0u8; PUSH_BYTES as usize];
        push[0..4].copy_from_slice(&delta[0].to_le_bytes());
        push[4..8].copy_from_slice(&delta[1].to_le_bytes());
        push[8..12].copy_from_slice(&scale.to_le_bytes());
        push[12..16].copy_from_slice(&gather.to_le_bytes());
        // SAFETY: recording into a command buffer being recorded, outside rendering
        unsafe {
            device.cmd_begin_rendering(
                command,
                &vk::RenderingInfo::default()
                    .render_area(area)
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
            device.cmd_set_viewport(command, 0, &[viewport_of(area)]);
            device.cmd_set_scissor(command, 0, &[area]);
            device.cmd_draw(command, VERTICES, 1, 0, 0);
            device.cmd_end_rendering(command);
        }
    }

    pub fn destroy(&self, device: &ash::Device) {
        // SAFETY: the GPU is idle (the renderer's drop waited)
        unsafe {
            for &pipeline in &self.pipelines {
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

#[cfg(test)]
mod gather_tests {
    use super::Gather;

    #[test]
    fn sample_select_values_give_their_gathers() {
        // a2xx rnndb a2xx_rb_copy_sample_select: SAMPLE_0..3, SAMPLE_01, SAMPLE_23, SAMPLE_0123
        assert_eq!(Gather::from_sample_select(2), Gather::Sample(2));
        assert_eq!(Gather::from_sample_select(4), Gather::Pair(0));
        assert_eq!(Gather::from_sample_select(5), Gather::Pair(1));
        // Alone in the Dark's controller picture: RB_COPY_CONTROL 00100060
        assert_eq!(
            Gather::from_sample_select((0x0010_0060 >> 4) & 7),
            Gather::All
        );
        assert_eq!(Gather::Texel.code(), 0);
        assert_eq!(Gather::All.code(), 7);
    }
}

#[cfg(test)]
mod copy_tests {
    use super::{vk, Clamp, CopyPipeline, Gather};
    use crate::context::{barrier, layers, range, Context};

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn partial_copy_preserves_pixels_outside_each_render_area() {
        const SIZE: u32 = 9;
        const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
        const SENTINEL: [u8; 4] = [255, 0, 255, 255];

        let source_color = |x, y| [(17 * x) as u8, (19 * y) as u8, 73, 137];
        let source_bytes: Vec<u8> = (0..SIZE)
            .flat_map(|y| (0..SIZE).flat_map(move |x| source_color(x, y)))
            .collect();
        let context = Context::new().expect("headless Vulkan required");
        let source = context
            .image(
                SIZE,
                SIZE,
                FORMAT,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        let target = context
            .image(
                SIZE,
                SIZE,
                FORMAT,
                vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        let staging = context
            .buffer(
                source_bytes.len() as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )
            .unwrap();
        let device = context.vk();
        let pipeline = CopyPipeline::new(device).unwrap();
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)];
        // SAFETY: the coherent mapping holds the tightly packed source image, and the pool and
        // sampler are valid for the copy's sole combined image sampler descriptor.
        let (pool, sampler) = unsafe {
            std::ptr::copy_nonoverlapping(
                source_bytes.as_ptr(),
                staging.mapped.unwrap(),
                source_bytes.len(),
            );
            let pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .unwrap();
            let sampler = device
                .create_sampler(&vk::SamplerCreateInfo::default(), None)
                .unwrap();
            (pool, sampler)
        };
        let set = pipeline.set(device, pool, source.view, sampler).unwrap();
        let copies = [
            (3, [-2, 1], Gather::Texel),
            (5, [-4, -2], Gather::Sample(2)),
        ];
        context
            .submit_and_wait(|device, command| {
                use vk::ImageLayout as L;
                barrier(
                    device,
                    command,
                    &source,
                    L::UNDEFINED,
                    L::TRANSFER_DST_OPTIMAL,
                );
                barrier(
                    device,
                    command,
                    &target,
                    L::UNDEFINED,
                    L::TRANSFER_DST_OPTIMAL,
                );
                let region = vk::BufferImageCopy::default()
                    .image_subresource(layers(source.aspect))
                    .image_extent(vk::Extent3D {
                        width: SIZE,
                        height: SIZE,
                        depth: 1,
                    });
                // SAFETY: both images are transfer destinations with matching usages and extents.
                unsafe {
                    device.cmd_copy_buffer_to_image(
                        command,
                        staging.buffer,
                        source.image,
                        L::TRANSFER_DST_OPTIMAL,
                        &[region],
                    );
                    device.cmd_clear_color_image(
                        command,
                        target.image,
                        L::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue {
                            float32: [1.0, 0.0, 1.0, 1.0],
                        },
                        &[range(target.aspect)],
                    );
                }
                barrier(
                    device,
                    command,
                    &source,
                    L::TRANSFER_DST_OPTIMAL,
                    L::SHADER_READ_ONLY_OPTIMAL,
                );
                let mut target_layout = L::TRANSFER_DST_OPTIMAL;
                for (x, delta, gather) in copies {
                    // Two consecutive rendering instances, as for cropped texture parts.
                    barrier(
                        device,
                        command,
                        &target,
                        target_layout,
                        L::COLOR_ATTACHMENT_OPTIMAL,
                    );
                    target_layout = L::COLOR_ATTACHMENT_OPTIMAL;
                    pipeline.record(
                        device,
                        command,
                        set,
                        target.view,
                        FORMAT,
                        vk::Rect2D {
                            offset: vk::Offset2D { x, y: 2 },
                            extent: vk::Extent2D {
                                width: 2,
                                height: 3,
                            },
                        },
                        delta,
                        1.0,
                        gather,
                        Clamp::None,
                    );
                }
            })
            .unwrap();
        let pixels = context
            .read_image(&target, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .unwrap();
        // SAFETY: both the copies and the readback have completed.
        unsafe {
            device.destroy_descriptor_pool(pool, None);
            device.destroy_sampler(sampler, None);
        }
        pipeline.destroy(device);
        context.destroy_buffer(&staging);
        context.destroy_image(&target);
        context.destroy_image(&source);

        for y in 0..SIZE {
            for x in 0..SIZE {
                let expected = match (x, y) {
                    (3..=4, 2..=4) => source_color(x - 2, y + 1),
                    (5..=6, 2..=4) => source_color(2 * (x - 4), 2 * (y - 2) + 1),
                    _ => SENTINEL,
                };
                let offset = (4 * (y * SIZE + x)) as usize;
                assert_eq!(pixels[offset..offset + 4], expected, "pixel ({x}, {y})");
            }
        }
    }

    /// Half-float bits of `value` (exact for the test's values: small integers over 65535 are
    /// compared with a tolerance)
    fn half_to_f32(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = ((bits >> 10) & 0x1F) as i32;
        let mantissa = (bits & 0x3FF) as f32;
        sign * match exponent {
            0 => mantissa * 2f32.powi(-24),
            _ => (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
        }
    }

    fn f32_to_half(value: f32) -> u16 {
        // Values of this test are normal halves exactly representable
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        if value == 0.0 {
            return sign;
        }
        let exponent = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mantissa = ((bits >> 13) & 0x3FF) as u16;
        sign | ((exponent as u16) << 10) | mantissa
    }

    /// A resolve into a 16-bit fixed format with the unsigned integer number format (Far Cry
    /// 3's 7e3 scene with bias +11): the output holds the stored integers, rounded and clamped
    /// to 0..65535, over 65535; alpha takes no bias
    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn an_integer_resolve_keeps_its_integers_as_fractions_of_the_range() {
        const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
        const SCALE: f32 = 2048.0;
        let texels: [[f32; 4]; 2] = [[4.0, 31.875, 0.25, 2.0], [-1.0, 40.0, 0.0, 0.0]];
        let expected: [[f32; 4]; 2] = [[8192.0, 65280.0, 512.0, 2.0], [0.0, 65535.0, 0.0, 0.0]];
        let source_bytes: Vec<u8> = texels
            .iter()
            .flatten()
            .flat_map(|&value| f32_to_half(value).to_le_bytes())
            .collect();
        let pixels = copy_once(FORMAT, &source_bytes, 2, SCALE, Clamp::Unsigned16Integer);
        for (index, expected) in expected.iter().flatten().enumerate() {
            let value = half_to_f32(u16::from_le_bytes([
                pixels[2 * index],
                pixels[2 * index + 1],
            ]));
            let integer = value * 65535.0;
            // Half floats near 1 step by 2^-11: 32 integers
            assert!(
                (integer - expected).abs() <= 32.0,
                "component {index}: {integer} read as an integer, {expected} stored"
            );
        }
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn single_channel_fixed_copy_preserves_all_sixteen_bits() {
        let bytes: Vec<_> = [0u16, 1, 12345, 32768, 65534, 65535]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let pixels = copy_once(vk::Format::R16_UNORM, &bytes, 6, 1.0, Clamp::Unit);
        assert_eq!(pixels, bytes);
    }

    /// One copy of a `width`×1 source of `format` (its texels `source_bytes`) into a target of
    /// the same size and format, RGB times `scale`, clamped as `clamp` says: the target's bytes
    fn copy_once(
        format: vk::Format,
        source_bytes: &[u8],
        width: u32,
        scale: f32,
        clamp: Clamp,
    ) -> Vec<u8> {
        let context = Context::new().expect("headless Vulkan required");
        let source = context
            .image(
                width,
                1,
                format,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        let target = context
            .image(
                width,
                1,
                format,
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        let staging = context
            .buffer(
                source_bytes.len() as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )
            .unwrap();
        let device = context.vk();
        let pipeline = CopyPipeline::new(device).unwrap();
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)];
        // SAFETY: the coherent mapping holds the tightly packed source image; the pool and
        // sampler serve the copy's one descriptor
        let (pool, sampler) = unsafe {
            std::ptr::copy_nonoverlapping(
                source_bytes.as_ptr(),
                staging.mapped.unwrap(),
                source_bytes.len(),
            );
            let pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .unwrap();
            let sampler = device
                .create_sampler(&vk::SamplerCreateInfo::default(), None)
                .unwrap();
            (pool, sampler)
        };
        let set = pipeline.set(device, pool, source.view, sampler).unwrap();
        context
            .submit_and_wait(|device, command| {
                use vk::ImageLayout as L;
                barrier(
                    device,
                    command,
                    &source,
                    L::UNDEFINED,
                    L::TRANSFER_DST_OPTIMAL,
                );
                let region = vk::BufferImageCopy::default()
                    .image_subresource(layers(source.aspect))
                    .image_extent(vk::Extent3D {
                        width,
                        height: 1,
                        depth: 1,
                    });
                // SAFETY: the source is a transfer destination of the buffer's extent
                unsafe {
                    device.cmd_copy_buffer_to_image(
                        command,
                        staging.buffer,
                        source.image,
                        L::TRANSFER_DST_OPTIMAL,
                        &[region],
                    );
                }
                barrier(
                    device,
                    command,
                    &source,
                    L::TRANSFER_DST_OPTIMAL,
                    L::SHADER_READ_ONLY_OPTIMAL,
                );
                barrier(
                    device,
                    command,
                    &target,
                    L::UNDEFINED,
                    L::COLOR_ATTACHMENT_OPTIMAL,
                );
                pipeline.record(
                    device,
                    command,
                    set,
                    target.view,
                    format,
                    vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height: 1 },
                    },
                    [0, 0],
                    scale,
                    Gather::Texel,
                    clamp,
                );
            })
            .unwrap();
        let pixels = context
            .read_image(&target, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .unwrap();
        // SAFETY: the copy and the readback have completed
        unsafe {
            device.destroy_descriptor_pool(pool, None);
            device.destroy_sampler(sampler, None);
        }
        pipeline.destroy(device);
        context.destroy_buffer(&staging);
        context.destroy_image(&target);
        context.destroy_image(&source);
        pixels
    }
}
