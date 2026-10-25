//! The Vulkan renderer of Xenos draws (Obsidian "Frey/10 GPU Xenos").
//!
//! Everything stays on the GPU (decision F8, and the lesson of frey_old's readback): a resolve
//! copies the render target into an image kept by its destination address, and textures at
//! that address sample it directly; textures from guest memory are uploaded once and again
//! only when the CPU wrote their pages (`GpuBus::watch` / `take_dirty`). One submission per
//! frame. Pixels come back to the host only for debug captures (`Renderer::capture`). Each draw
//! still has its own rendering pass: batching draws per target is the next step.
//!
//! Register layouts, Xenos-specific where they differ from Adreno 2xx (gpu-005 `xe.c`):
//! - RB_SURFACE_INFO: pitch 0-13, MSAA 16-17 (0/1/2 = 1x/2x/4x)
//! - RB_COLOR_INFO: EDRAM base (tile) 0-11, format 16-19 (0, 1: 8:8:8:8)
//! - RB_COPY_CONTROL: source 0-2 (0-3 color, 4 depth), sample select 4-6, clear color 8,
//!   clear depth 9, copy 20; RB_COPY_DEST_PITCH: width 0-13, height 16-29; RB_COPY_DEST_INFO:
//!   endian 0-2, format 7-12 (texture format numbers)
//! - Fetch constants at 0x4800: vertex = 2 words (address | 3, size words << 2 | endian),
//!   texture = 6 words (`frey_gpu::texture`)

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use ash::vk;
use frey_gpu::bus::GpuBus;
use frey_gpu::renderer::{Draw, Renderer};
use frey_gpu::shader::disasm::Stage;
use frey_gpu::texture::FetchConstant;

use crate::context::{barrier, image_barrier, layers, Buffer, Context, Image};
use crate::shader::{self, Translated};
use frey_gpu::tiling;

/// Registers (freedreno rnndb numbers)
mod reg {
    pub const RB_SURFACE_INFO: u32 = 0x2000;
    pub const RB_COLOR_INFO: u32 = 0x2001;
    pub const PA_SC_WINDOW_SCISSOR_TL: u32 = 0x2081;
    pub const PA_SC_WINDOW_SCISSOR_BR: u32 = 0x2082;
    pub const RB_COLOR_MASK: u32 = 0x2104;
    pub const PA_CL_VPORT_XSCALE: u32 = 0x210F;
    /// Added to every vertex index of a draw (DrawPrimitive's start vertex)
    pub const VGT_INDX_OFFSET: u32 = 0x2102;
    pub const RB_DEPTHCONTROL: u32 = 0x2200;
    pub const RB_BLEND_CONTROL: u32 = 0x2201;
    pub const RB_COLORCONTROL: u32 = 0x2202;
    pub const PA_SU_SC_MODE_CNTL: u32 = 0x2205;
    pub const PA_CL_VTE_CNTL: u32 = 0x2206;
    pub const RB_MODECONTROL: u32 = 0x2208;
    pub const RB_COPY_CONTROL: u32 = 0x2318;
    pub const RB_COPY_DEST_BASE: u32 = 0x2319;
    pub const RB_COPY_DEST_PITCH: u32 = 0x231A;
    pub const RB_COPY_DEST_INFO: u32 = 0x231B;
    pub const RB_COLOR_CLEAR: u32 = 0x231F;
    pub const FLOAT_CONSTANTS: u32 = 0x4000;
    pub const FETCH_CONSTANTS: u32 = 0x4800;
}

/// RB_MODECONTROL EDRAM modes
const MODE_COLOR_DEPTH: u32 = 4;
const MODE_COPY: u32 = 6;
/// Primitive types (pc_di_primtype; 13 = quad list on Xenos)
mod primitive {
    pub const POINT_LIST: u32 = 1;
    pub const LINE_LIST: u32 = 2;
    pub const LINE_STRIP: u32 = 3;
    pub const TRIANGLE_LIST: u32 = 4;
    pub const TRIANGLE_FAN: u32 = 5;
    pub const TRIANGLE_STRIP: u32 = 6;
    pub const RECTANGLE_LIST: u32 = 8;
    pub const QUAD_LIST: u32 = 13;
}
/// Index source selects
const SOURCE_DMA: u32 = 0;
const SOURCE_IMMEDIATE: u32 = 1;
const SOURCE_AUTO: u32 = 2;
/// Endian swap modes of fetch constants and copies
const ENDIAN_NONE: u32 = 0;
const ENDIAN_8_IN_32: u32 = 2;
/// Texture format 8:8:8:8 (a2xx_sq_surfaceformat)
const FORMAT_8_8_8_8: u32 = 6;
/// Render targets are this tall at most (EDRAM holds 1280×720 at 32 bpp with MSAA 2x)
const TARGET_HEIGHT: u32 = 1024;
const TEXTURE_SLOTS: u32 = 16;
/// Upload memory per submission
const UPLOAD_BYTES: u64 = 64 << 20;

fn hash_words(words: &[u32], extra: u32) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    words.hash(&mut hasher);
    extra.hash(&mut hasher);
    hasher.finish()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    vertex: u64,
    pixel: u64,
    blend: u32,
    color_mask: u32,
    cull: u32,
    topology: i32,
}

struct Shader {
    translated: Translated,
    module: vk::ShaderModule,
}

/// A render target in EDRAM: (base tile, format)
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TargetKey {
    base: u32,
    format: u32,
    pitch: u32,
}

struct Target {
    image: Image,
    layout: vk::ImageLayout,
}

/// A resolve's output, by destination (physical) address
struct Resolved {
    image: Image,
    layout: vk::ImageLayout,
}

/// A texture uploaded from guest memory
struct Texture {
    image: Image,
    /// The fetch constant words it was made from (address, size, format)
    words: [u32; 3],
    bytes: u32,
}

/// Per-submission resources freed after the GPU is done
#[derive(Default)]
struct Garbage {
    images: Vec<Image>,
}

pub struct VulkanRenderer {
    context: Context,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    descriptor_pool: vk::DescriptorPool,
    sampler: vk::Sampler,
    shaders: HashMap<u64, Result<Shader, String>>,
    pipelines: HashMap<PipelineKey, vk::Pipeline>,
    targets: HashMap<TargetKey, Target>,
    resolved: HashMap<u32, Resolved>,
    textures: HashMap<u32, Texture>,
    /// Open command buffer of the current submission
    command: vk::CommandBuffer,
    upload: Buffer,
    upload_used: u64,
    garbage: Garbage,
    /// A placeholder texture for unbound slots
    blank: Image,
    pub draws: u64,
    pub resolves: u64,
    /// Submissions by the source line that asked for them
    flush_sites: HashMap<u32, u64>,
    /// `FREY_DUMP_TEXTURES`: uploaded textures as raw RGBA (path, texels)
    texture_dump: Option<String>,
    pub dumped_textures: Vec<(String, Vec<u8>)>,
    /// Draw descriptions for `FREY_RENDER_LOG` (count left, lines)
    log_left: usize,
    pub log: Vec<String>,
    pub submissions: u64,
}

impl VulkanRenderer {
    pub fn new() -> Result<Self, String> {
        let context = Context::new().map_err(|e| format!("vulkan: {e:?}"))?;
        let device = context.vk();
        // SAFETY: object creation with valid infos; destroyed in Drop
        unsafe {
            let mut bindings = vec![
                vk::DescriptorSetLayoutBinding::default()
                    .binding(shader::BINDING_CONSTANTS)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(shader::BINDING_VERTICES)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
            ];
            for slot in 0..TEXTURE_SLOTS {
                bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(shader::BINDING_FIRST_TEXTURE + slot)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                );
            }
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let set_layouts = [set_layout];
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX)
                .size(shader::PUSH_BYTES)];
            let pipeline_layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&set_layouts)
                        .push_constant_ranges(&push),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(4096),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(4096),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(4096 * TEXTURE_SLOTS),
            ];
            let descriptor_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(4096)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let sampler = device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .max_lod(0.0),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let upload = context
                .buffer(
                    UPLOAD_BYTES,
                    vk::BufferUsageFlags::UNIFORM_BUFFER
                        | vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::INDEX_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC,
                    true,
                )
                .map_err(|e| e.to_string())?;
            let blank = context
                .image(
                    1,
                    1,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageAspectFlags::COLOR,
                )
                .map_err(|e| e.to_string())?;
            let mut renderer = Self {
                context,
                set_layout,
                pipeline_layout,
                descriptor_pool,
                sampler,
                shaders: HashMap::new(),
                pipelines: HashMap::new(),
                targets: HashMap::new(),
                resolved: HashMap::new(),
                textures: HashMap::new(),
                command: vk::CommandBuffer::null(),
                upload,
                upload_used: 0,
                garbage: Garbage::default(),
                blank,
                draws: 0,
                resolves: 0,
                flush_sites: HashMap::new(),
                log_left: std::env::var("FREY_RENDER_LOG")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0),
                log: Vec::new(),
                texture_dump: std::env::var("FREY_DUMP_TEXTURES").ok(),
                dumped_textures: Vec::new(),
                submissions: 0,
            };
            renderer.begin()?;
            let blank = renderer.blank.image;
            let command = renderer.command;
            let color = vk::ImageAspectFlags::COLOR;
            image_barrier(
                renderer.context.vk(),
                command,
                blank,
                color,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            renderer.context.vk().cmd_clear_color_image(
                command,
                blank,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue { float32: [0.0; 4] },
                &[crate::context::range(vk::ImageAspectFlags::COLOR)],
            );
            image_barrier(
                renderer.context.vk(),
                command,
                blank,
                color,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            Ok(renderer)
        }
    }

    pub fn device_name(&self) -> &str {
        &self.context.device.name
    }

    fn begin(&mut self) -> Result<(), String> {
        let device = self.context.vk();
        // SAFETY: a fresh primary command buffer from our pool
        unsafe {
            self.command = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.context.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| e.to_string())?[0];
            device
                .begin_command_buffer(
                    self.command,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Submits the recorded work, waits, frees what it used, opens a new command buffer.
    #[track_caller]
    fn flush(&mut self) -> Result<(), String> {
        *self
            .flush_sites
            .entry(std::panic::Location::caller().line())
            .or_default() += 1;
        let device = self.context.vk();
        // SAFETY: the command buffer was recorded by us; waiting idle makes freeing safe
        unsafe {
            device
                .end_command_buffer(self.command)
                .map_err(|e| e.to_string())?;
            let commands = [self.command];
            device
                .queue_submit(
                    self.context.device.queue,
                    &[vk::SubmitInfo::default().command_buffers(&commands)],
                    vk::Fence::null(),
                )
                .map_err(|e| e.to_string())?;
            device
                .queue_wait_idle(self.context.device.queue)
                .map_err(|e| e.to_string())?;
            device.free_command_buffers(self.context.pool, &commands);
            device
                .reset_descriptor_pool(self.descriptor_pool, vk::DescriptorPoolResetFlags::empty())
                .map_err(|e| e.to_string())?;
        }
        for image in std::mem::take(&mut self.garbage.images) {
            self.context.destroy_image(&image);
        }
        self.upload_used = 0;
        self.submissions += 1;
        self.begin()
    }

    /// Space in the upload buffer (aligned to 256); flushes when full.
    fn upload(&mut self, bytes: &[u8]) -> Result<u64, String> {
        let size = bytes.len() as u64;
        if self.upload_used + size > UPLOAD_BYTES {
            self.flush()?;
            if size > UPLOAD_BYTES {
                return Err("upload larger than the upload buffer".into());
            }
        }
        let offset = self.upload_used;
        // SAFETY: inside the mapped buffer; the GPU reads it only after submission
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.upload.mapped.expect("mapped").add(offset as usize),
                bytes.len(),
            );
        }
        self.upload_used = (offset + size).next_multiple_of(256);
        Ok(offset)
    }

    fn shader(&mut self, words: &[u32], stage: Stage, interpolants: u32) -> Result<u64, String> {
        let key = hash_words(words, (stage == Stage::Pixel) as u32 | interpolants << 1);
        if !self.shaders.contains_key(&key) {
            let result = shader::translate(words, stage, interpolants).and_then(|translated| {
                // SAFETY: valid SPIR-V (the translator's output)
                let module = unsafe {
                    self.context.vk().create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(&translated.spirv),
                        None,
                    )
                }
                .map_err(|e| e.to_string())?;
                Ok(Shader { translated, module })
            });
            self.shaders.insert(key, result);
        }
        match &self.shaders[&key] {
            Ok(_) => Ok(key),
            Err(reason) => Err(format!("{stage:?} shader: {reason}")),
        }
    }

    fn target(&mut self, key: TargetKey) -> Result<&mut Target, String> {
        if !self.targets.contains_key(&key) {
            let image = self
                .context
                .image(
                    key.pitch.max(1),
                    TARGET_HEIGHT,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::SAMPLED,
                    vk::ImageAspectFlags::COLOR,
                )
                .map_err(|e| e.to_string())?;
            self.targets.insert(
                key,
                Target {
                    image,
                    layout: vk::ImageLayout::UNDEFINED,
                },
            );
        }
        Ok(self.targets.get_mut(&key).expect("inserted"))
    }

    fn transition(&mut self, key: TargetKey, layout: vk::ImageLayout) -> Result<(), String> {
        let command = self.command;
        let target = self.target(key)?;
        if target.layout != layout {
            let from = target.layout;
            target.layout = layout;
            let (image, aspect) = (target.image.image, target.image.aspect);
            image_barrier(self.context.vk(), command, image, aspect, from, layout);
        }
        Ok(())
    }

    fn color_target(bus: &mut dyn GpuBus) -> Result<TargetKey, String> {
        let info = bus.registers().get(reg::RB_COLOR_INFO);
        let format = (info >> 16) & 0xF;
        if format > 1 {
            return Err(format!("render target format {format}"));
        }
        let pitch = bus.registers().get(reg::RB_SURFACE_INFO) & 0x3FFF;
        Ok(TargetKey {
            base: info & 0xFFF,
            format,
            pitch,
        })
    }

    fn pipeline(
        &mut self,
        key: PipelineKey,
        topology: vk::PrimitiveTopology,
    ) -> Result<vk::Pipeline, String> {
        if let Some(&pipeline) = self.pipelines.get(&key) {
            return Ok(pipeline);
        }
        let vertex = self.shaders[&key.vertex]
            .as_ref()
            .map_err(Clone::clone)?
            .module;
        let pixel = self.shaders[&key.pixel]
            .as_ref()
            .map_err(Clone::clone)?
            .module;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vertex)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(pixel)
                .name(c"main"),
        ];
        let formats = [vk::Format::R8G8B8A8_UNORM];
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let cull = match key.cull & 3 {
            1 => vk::CullModeFlags::FRONT,
            2 => vk::CullModeFlags::BACK,
            3 => vk::CullModeFlags::FRONT_AND_BACK,
            _ => vk::CullModeFlags::NONE,
        };
        // PA_SU_SC_MODE_CNTL.FACE: 1 = clockwise front (D3D) — y flips with the viewport
        let front = if key.cull & 4 != 0 {
            vk::FrontFace::CLOCKWISE
        } else {
            vk::FrontFace::COUNTER_CLOCKWISE
        };
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(cull)
            .front_face(front)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let mut attachment = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::from_raw(key.color_mask & 0xF));
        if key.blend != 0 {
            let factor = |bits: u32| blend_factor(bits & 0x1F);
            let operation = |bits: u32| blend_operation(bits & 0x7);
            attachment = attachment
                .blend_enable(true)
                .src_color_blend_factor(factor(key.blend)?)
                .color_blend_op(operation(key.blend >> 5)?)
                .dst_color_blend_factor(factor(key.blend >> 8)?)
                .src_alpha_blend_factor(factor(key.blend >> 16)?)
                .alpha_blend_op(operation(key.blend >> 21)?)
                .dst_alpha_blend_factor(factor(key.blend >> 24)?);
        }
        let attachments = [attachment];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.pipeline_layout)
            .push_next(&mut rendering);
        // SAFETY: a pipeline from validated modules and our layout
        let pipeline = unsafe {
            self.context
                .vk()
                .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
        }
        .map_err(|(_, e)| e.to_string())?[0];
        self.pipelines.insert(key, pipeline);
        Ok(pipeline)
    }

    /// The vertex indices of a draw as a triangle/line/point list for Vulkan.
    fn indices(
        bus: &mut dyn GpuBus,
        draw: &Draw,
    ) -> Result<(Vec<u32>, vk::PrimitiveTopology), String> {
        let count = draw.count();
        let source: Vec<u32> = match draw.source_select() {
            SOURCE_AUTO => (0..count).collect(),
            SOURCE_IMMEDIATE => {
                if draw.index_32() {
                    draw.payload.iter().take(count as usize).copied().collect()
                } else {
                    // Two 16-bit indices per word, the first in the low half
                    draw.payload
                        .iter()
                        .flat_map(|&word| [word & 0xFFFF, word >> 16])
                        .take(count as usize)
                        .collect()
                }
            }
            SOURCE_DMA => {
                let base = draw.payload.first().copied().unwrap_or(0) & !3;
                let swap = draw.payload.get(1).copied().unwrap_or(0) >> 30;
                let size = if draw.index_32() { 4 } else { 2 };
                let mut bytes = vec![0u8; (count * size) as usize];
                bus.read_bytes(base, &mut bytes);
                bytes
                    .chunks_exact(size as usize)
                    .map(|chunk| match (size, swap) {
                        (4, 0) => u32::from_le_bytes(chunk.try_into().unwrap()),
                        (4, _) => u32::from_be_bytes(chunk.try_into().unwrap()),
                        (_, 0) => u16::from_le_bytes(chunk.try_into().unwrap()) as u32,
                        _ => u16::from_be_bytes(chunk.try_into().unwrap()) as u32,
                    })
                    .collect()
            }
            other => return Err(format!("index source {other}")),
        };
        let offset = bus.registers().get(reg::VGT_INDX_OFFSET);
        let source: Vec<u32> = source
            .into_iter()
            .map(|index| index.wrapping_add(offset))
            .collect();
        use primitive::*;
        Ok(match draw.primitive() {
            POINT_LIST => (source, vk::PrimitiveTopology::POINT_LIST),
            LINE_LIST => (source, vk::PrimitiveTopology::LINE_LIST),
            LINE_STRIP => (source, vk::PrimitiveTopology::LINE_STRIP),
            TRIANGLE_LIST => (source, vk::PrimitiveTopology::TRIANGLE_LIST),
            TRIANGLE_STRIP => (source, vk::PrimitiveTopology::TRIANGLE_STRIP),
            TRIANGLE_FAN => (source, vk::PrimitiveTopology::TRIANGLE_FAN),
            QUAD_LIST => (
                source
                    .chunks_exact(4)
                    .flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]])
                    .collect(),
                vk::PrimitiveTopology::TRIANGLE_LIST,
            ),
            // Expanded to quads with the vertex data (`expand_rectangles`)
            RECTANGLE_LIST => (source, vk::PrimitiveTopology::PATCH_LIST),
            other => return Err(format!("primitive type {other}")),
        })
    }

    /// Rectangle lists: three corners per rectangle, the hardware completes the fourth. The
    /// corner with the right angle is found from the positions (the first float fetch); the
    /// fourth vertex is i + j - k on every float word (words equal in all three, like a packed
    /// color, are copied). Vertex data is rewritten as four vertices per rectangle.
    fn expand_rectangles(
        indices: &[u32],
        data: &mut [Vec<u32>],
        strides: &[u32],
        position: Option<(usize, u32)>,
    ) -> Result<Vec<u32>, String> {
        let (position_slot, position_offset) =
            position.ok_or("rectangle list without float positions")?;
        let mut expanded: Vec<Vec<u32>> = vec![Vec::new(); data.len()];
        let mut out = Vec::with_capacity(indices.len() * 2);
        for (rectangle, corners) in indices.chunks_exact(3).enumerate() {
            let stride = strides[position_slot] as usize;
            let point = |v: u32| -> (f32, f32) {
                let at = v as usize * stride + position_offset as usize;
                let word =
                    |i: usize| f32::from_bits(data[position_slot].get(i).copied().unwrap_or(0));
                (word(at), word(at + 1))
            };
            let p: Vec<(f32, f32)> = corners.iter().map(|&v| point(v)).collect();
            // The corner whose two edges are most nearly perpendicular
            let right = (0..3)
                .min_by(|&a, &b| {
                    let cosine = |k: usize| {
                        let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                        let (u, w) = (
                            (p[i].0 - p[k].0, p[i].1 - p[k].1),
                            (p[j].0 - p[k].0, p[j].1 - p[k].1),
                        );
                        (u.0 * w.0 + u.1 * w.1).abs()
                            / ((u.0.hypot(u.1) * w.0.hypot(w.1)).max(1e-9))
                    };
                    cosine(a).total_cmp(&cosine(b))
                })
                .expect("three corners");
            let (k, i, j) = (
                corners[right],
                corners[(right + 1) % 3],
                corners[(right + 2) % 3],
            );
            for (slot, slot_data) in data.iter().enumerate() {
                let stride = strides[slot] as usize;
                let vertex = |v: u32| -> Vec<u32> {
                    (0..stride)
                        .map(|w| slot_data.get(v as usize * stride + w).copied().unwrap_or(0))
                        .collect()
                };
                let (vk_, vi, vj) = (vertex(k), vertex(i), vertex(j));
                let fourth: Vec<u32> = (0..stride)
                    .map(|w| {
                        if vk_[w] == vi[w] && vi[w] == vj[w] {
                            vk_[w]
                        } else {
                            let value = f32::from_bits(vi[w]) + f32::from_bits(vj[w])
                                - f32::from_bits(vk_[w]);
                            value.to_bits()
                        }
                    })
                    .collect();
                for words in [vk_, vi, vj, fourth] {
                    expanded[slot].extend(words);
                }
            }
            let base = 4 * rectangle as u32;
            out.extend([base + 1, base, base + 2, base + 1, base + 2, base + 3]);
        }
        for (slot, words) in expanded.into_iter().enumerate() {
            data[slot] = words;
        }
        Ok(out)
    }

    /// Clip-space transform for the vertex shader's push constants (shader.rs).
    fn transform(bus: &mut dyn GpuBus, width: f32, height: f32) -> [f32; 8] {
        let r = bus.registers();
        let vte = r.get(reg::PA_CL_VTE_CNTL);
        let value = |register: u32, enabled: bool, default: f32| {
            if enabled {
                f32::from_bits(r.get(register))
            } else {
                default
            }
        };
        let base = reg::PA_CL_VPORT_XSCALE;
        let (sx, ox) = (
            value(base, vte & 1 != 0, 1.0),
            value(base + 1, vte & 2 != 0, 0.0),
        );
        let (sy, oy) = (
            value(base + 2, vte & 4 != 0, 1.0),
            value(base + 3, vte & 8 != 0, 0.0),
        );
        let (sz, oz) = (
            value(base + 4, vte & 16 != 0, 1.0),
            value(base + 5, vte & 32 != 0, 0.0),
        );
        let xy_as_is = (vte >> 8) & 1;
        let z_as_is = (vte >> 9) & 1;
        [
            2.0 * sx / width,
            2.0 * ox / width - 1.0,
            2.0 * sy / height,
            2.0 * oy / height - 1.0,
            sz,
            oz,
            xy_as_is as f32,
            z_as_is as f32,
        ]
    }

    /// Uploads the buffer of vertex fetch constant `constant` with its endianness applied;
    /// returns its word offset in the upload buffer.
    /// Only the words the draw's vertices reach are uploaded (`needed`).
    fn vertex_words(bus: &mut dyn GpuBus, constant: u32, needed: u32) -> Result<Vec<u32>, String> {
        let base = reg::FETCH_CONSTANTS + 2 * constant;
        let (first, second) = (bus.registers().get(base), bus.registers().get(base + 1));
        let address = first & !3;
        let words = ((second >> 2) & 0xFF_FFFF).min(needed);
        let endian = second & 3;
        let mut bytes = vec![0u8; (words * 4) as usize];
        bus.read_bytes(address, &mut bytes);
        match endian {
            ENDIAN_8_IN_32 => {
                for word in bytes.chunks_exact_mut(4) {
                    word.reverse();
                }
            }
            ENDIAN_NONE => {}
            other => return Err(format!("vertex endian mode {other}")),
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect())
    }

    /// The image to sample for fetch constant `constant`: a resolve's output at its address, or
    /// the texture uploaded from guest memory (again when its pages were written).
    fn texture(&mut self, bus: &mut dyn GpuBus, constant: u32) -> Result<vk::ImageView, String> {
        let base = reg::FETCH_CONSTANTS + 6 * constant;
        let words: [u32; 6] = std::array::from_fn(|i| bus.registers().get(base + i as u32));
        let fetch = FetchConstant::decode(&words);
        let address = frey_gpu::bus::physical_address(fetch.base);
        let command = self.command;
        if let Some(resolved) = self.resolved.get_mut(&address) {
            if resolved.layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                image_barrier(
                    self.context.vk(),
                    command,
                    resolved.image.image,
                    resolved.image.aspect,
                    resolved.layout,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
                resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }
            return Ok(resolved.image.view);
        }
        // Elements: 8:8:8:8 texels, or 4×4 blocks of a compressed format
        let (block, element) = match fetch.format {
            FORMAT_8_8_8_8 => (1, 4),
            format => match frey_gpu::compressed::block_bytes(format) {
                Some(bytes) => (4, bytes),
                None => return Err(format!("texture format {format}")),
            },
        };
        let (width, height) = (fetch.width, fetch.height);
        let pitch = fetch.pitch.max(width);
        let (blocks_x, blocks_y) = (width.div_ceil(block), height.div_ceil(block));
        let pitch_blocks = pitch.div_ceil(block);
        let bytes = if fetch.tiled {
            tiling::tiled_size(pitch_blocks, blocks_y, element)
        } else {
            pitch_blocks * blocks_y * element
        };
        let key_words = [words[0], words[1], words[2]];
        let cached = self
            .textures
            .get(&address)
            .is_some_and(|texture| texture.words == key_words && texture.bytes == bytes);
        if cached && !bus.take_dirty(address, bytes) {
            return Ok(self.textures[&address].image.view);
        }
        let mut source = vec![0u8; bytes as usize];
        bus.read_bytes(address, &mut source);
        bus.watch(address, bytes);
        let mut texels = vec![0u8; (width * height * 4) as usize];
        if block > 1 {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
        }
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                let index = if fetch.tiled {
                    tiling::tiled_offset(bx, by, pitch_blocks, element)
                } else {
                    by * pitch_blocks + bx
                } as usize;
                let data = &source[index * element as usize..(index + 1) * element as usize];
                if block == 1 {
                    // 8:8:8:8 as A,R,G,B from the most significant byte (big-endian view)
                    let at = ((by * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[data[1], data[2], data[3], data[0]]);
                    continue;
                }
                let decoded = frey_gpu::compressed::decode_block(fetch.format, data);
                for (i, texel) in decoded.iter().enumerate() {
                    let (x, y) = (bx * 4 + i as u32 % 4, by * 4 + i as u32 / 4);
                    if x < width && y < height {
                        let at = ((y * width + x) * 4) as usize;
                        texels[at..at + 4].copy_from_slice(texel);
                    }
                }
            }
        }
        if let Some(directory) = &self.texture_dump {
            self.dumped_textures.push((
                format!(
                    "{directory}/texture-{address:08x}-{width}x{height}-fmt{}.rgba",
                    fetch.format
                ),
                texels.clone(),
            ));
        }
        let offset = self.upload(&texels)?;
        if !cached {
            if let Some(old) = self.textures.remove(&address) {
                self.garbage.images.push(old.image);
            }
            let image = self
                .context
                .image(
                    width,
                    height,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageAspectFlags::COLOR,
                )
                .map_err(|e| e.to_string())?;
            barrier(
                self.context.vk(),
                command,
                &image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            self.textures.insert(
                address,
                Texture {
                    image,
                    words: key_words,
                    bytes,
                },
            );
        }
        let device = self.context.vk();
        let texture = &self.textures[&address];
        barrier(
            device,
            command,
            &texture.image,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(layers(vk::ImageAspectFlags::COLOR))
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        // SAFETY: recording a copy from our upload buffer into the texture
        unsafe {
            device.cmd_copy_buffer_to_image(
                command,
                self.upload.buffer,
                texture.image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            )
        };
        barrier(
            device,
            command,
            &texture.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        Ok(texture.image.view)
    }

    fn draw_color(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        // A draw's uploads must land in one submission (their offsets are recorded)
        if self.upload_used > UPLOAD_BYTES / 2 {
            self.flush()?;
        }
        let depth = bus.registers().get(reg::RB_DEPTHCONTROL);
        let target_key = Self::color_target(bus)?;
        let vertex = self.shader(draw.vertex_shader, Stage::Vertex, 0)?;
        let interpolants = self.shaders[&vertex]
            .as_ref()
            .expect("ok")
            .translated
            .interpolants;
        let pixel = self.shader(draw.pixel_shader, Stage::Pixel, interpolants)?;
        let (indices, topology) = Self::indices(bus, draw)?;
        if indices.is_empty() {
            return Ok(());
        }
        let rectangles = topology == vk::PrimitiveTopology::PATCH_LIST;
        let topology = if rectangles {
            vk::PrimitiveTopology::TRIANGLE_LIST
        } else {
            topology
        };
        let _ = depth;
        let colorcontrol = bus.registers().get(reg::RB_COLORCONTROL);
        let blend = if colorcontrol & (1 << 5) != 0 {
            0
        } else {
            let control = bus.registers().get(reg::RB_BLEND_CONTROL);
            // ONE, ADD, ZERO for color and alpha = no blending
            if control & 0x1FFF_1FFF == 0x0000_0001 | (0x0000_0001 << 16) {
                0
            } else {
                control | 0x8000_0000
            }
        };
        let key = PipelineKey {
            vertex,
            pixel,
            blend: blend & 0x1FFF_1FFF,
            color_mask: bus.registers().get(reg::RB_COLOR_MASK) & 0xF,
            // Rectangles have no facing to cull
            cull: if rectangles {
                0
            } else {
                bus.registers().get(reg::PA_SU_SC_MODE_CNTL) & 0x7
            },
            topology: topology.as_raw(),
        };
        let pipeline = self.pipeline(key, topology)?;
        // Uploads: constants, vertex buffers, indices, textures
        let mut constants = Vec::with_capacity(shader::CONSTANT_VECTORS as usize * 16);
        for index in 0..shader::CONSTANT_VECTORS * 4 {
            constants.extend_from_slice(
                &bus.registers()
                    .get(reg::FLOAT_CONSTANTS + index)
                    .to_le_bytes(),
            );
        }
        let constants_offset = self.upload(&constants)?;
        let translated = &self.shaders[&vertex].as_ref().expect("ok").translated;
        let (vertex_slots, vertex_words, strides, position) = (
            translated.vertex_slots.clone(),
            translated.vertex_words.clone(),
            translated.vertex_strides.clone(),
            translated.position_fetch,
        );
        let vertices = indices.iter().max().map_or(0, |&max| max + 1);
        let mut data = Vec::with_capacity(vertex_slots.len());
        for (slot, &constant) in vertex_slots.iter().enumerate() {
            let needed = vertices.saturating_mul(vertex_words[slot].max(strides[slot]));
            data.push(Self::vertex_words(bus, constant, needed)?);
        }
        let indices = if rectangles {
            Self::expand_rectangles(&indices, &mut data, &strides, position)?
        } else {
            indices
        };
        let mut slots = [0u32; shader::VERTEX_SLOTS];
        let vertex_start = self.upload_used;
        for (slot, words) in data.iter().enumerate() {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let offset = self.upload(&bytes)?;
            slots[slot] = ((offset - vertex_start) / 4) as u32;
        }
        let vertex_end = self.upload_used.max(vertex_start + 16);
        let index_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let index_offset = self.upload(&index_bytes)?;
        let textures = self.shaders[&pixel]
            .as_ref()
            .expect("ok")
            .translated
            .textures
            .clone();
        if self.log_left > 0 {
            self.log_left -= 1;
            let described: Vec<String> = textures
                .iter()
                .map(|&constant| {
                    let base = reg::FETCH_CONSTANTS + 6 * constant;
                    let words: [u32; 6] =
                        std::array::from_fn(|i| bus.registers().get(base + i as u32));
                    let f = FetchConstant::decode(&words);
                    let resolved = self
                        .resolved
                        .contains_key(&frey_gpu::bus::physical_address(f.base));
                    format!(
                        "t{constant} {:08X?} {:08X} {}x{} fmt {}{}",
                        words,
                        frey_gpu::bus::physical_address(f.base),
                        f.width,
                        f.height,
                        f.format,
                        if resolved { " (resolve)" } else { "" }
                    )
                })
                .collect();
            let r = bus.registers();
            let state = format!(
                "indx offset {:08X} min {:08X} max {:08X} colorcontrol {:08X} blend {:08X} {:08X} {:08X} {:08X} vte {:08X}",
                r.get(0x2102),
                r.get(0x2100),
                r.get(0x2101),
                r.get(reg::RB_COLORCONTROL),
                r.get(0x2201),
                r.get(0x2209),
                r.get(0x220A),
                r.get(0x220B),
                r.get(reg::PA_CL_VTE_CNTL)
            );
            self.log.push(format!(
                "draw {} prim {} count {} target {:03X}/{} vs {:04x} ps {:04x} blend {:08X} {state} | {}",
                self.draws,
                draw.primitive(),
                draw.count(),
                target_key.base,
                target_key.pitch,
                vertex & 0xFFFF,
                pixel & 0xFFFF,
                key.blend,
                described.join(", ")
            ));
        }
        // Debugging: FREY_SKIP_TEXTURE=<physical hex> drops draws sampling that address
        if let Ok(skip) = std::env::var("FREY_SKIP_TEXTURE") {
            let skip = u32::from_str_radix(&skip, 16).unwrap_or(0);
            for &constant in &textures {
                let base = bus.registers().get(reg::FETCH_CONSTANTS + 6 * constant + 1) & !0xFFF;
                if frey_gpu::bus::physical_address(base) == skip {
                    return Ok(());
                }
            }
        }
        let mut views = Vec::new();
        for &constant in &textures {
            views.push(self.texture(bus, constant)?);
        }
        let (width, height) = (target_key.pitch as f32, TARGET_HEIGHT as f32);
        let transform = Self::transform(bus, width, height);
        let scissor = {
            let r = bus.registers();
            let (tl, br) = (
                r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
                r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
            );
            let (x0, y0) = (tl & 0x7FFF, (tl >> 16) & 0x7FFF);
            let (x1, y1) = (br & 0x7FFF, (br >> 16) & 0x7FFF);
            let (x1, y1) = (x1.min(target_key.pitch), y1.min(TARGET_HEIGHT));
            vk::Rect2D {
                offset: vk::Offset2D {
                    x: x0 as i32,
                    y: y0 as i32,
                },
                extent: vk::Extent2D {
                    width: x1.saturating_sub(x0),
                    height: y1.saturating_sub(y0),
                },
            }
        };
        if scissor.extent.width == 0 || scissor.extent.height == 0 {
            return Ok(());
        }
        // Descriptor set
        let device = self.context.vk();
        let set_layouts = [self.set_layout];
        // SAFETY: allocation from our pool (reset per submission)
        let set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&set_layouts),
            )
        }
        .map_err(|e| e.to_string())?[0];
        let constant_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.upload.buffer)
            .offset(constants_offset)
            .range(constants.len() as u64)];
        let vertex_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.upload.buffer)
            .offset(vertex_start)
            .range(vertex_end - vertex_start)];
        let image_infos: Vec<[vk::DescriptorImageInfo; 1]> = (0..TEXTURE_SLOTS as usize)
            .map(|slot| {
                [vk::DescriptorImageInfo::default()
                    .sampler(self.sampler)
                    .image_view(views.get(slot).copied().unwrap_or(self.blank.view))
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
            })
            .collect();
        let mut writes = vec![
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(shader::BINDING_CONSTANTS)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&constant_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(shader::BINDING_VERTICES)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&vertex_info),
        ];
        for (slot, info) in image_infos.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_FIRST_TEXTURE + slot as u32)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(info),
            );
        }
        // SAFETY: valid writes into a fresh set
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        self.transition(target_key, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
        let view = self.targets[&target_key].image.view;
        let device = self.context.vk();
        let command = self.command;
        let attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let mut push = Vec::with_capacity(shader::PUSH_BYTES as usize);
        for value in transform {
            push.extend_from_slice(&value.to_le_bytes());
        }
        for slot in slots {
            push.extend_from_slice(&slot.to_le_bytes());
        }
        // SAFETY: recording a draw with resources that live until the submission ends
        unsafe {
            device.cmd_begin_rendering(
                command,
                &vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent: vk::Extent2D {
                            width: target_key.pitch,
                            height: TARGET_HEIGHT,
                        },
                    })
                    .layer_count(1)
                    .color_attachments(&attachments),
            );
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[set],
                &[],
            );
            device.cmd_push_constants(
                command,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                &push,
            );
            device.cmd_set_viewport(
                command,
                0,
                &[vk::Viewport::default()
                    .width(width)
                    .height(height)
                    .max_depth(1.0)],
            );
            device.cmd_set_scissor(command, 0, &[scissor]);
            device.cmd_bind_index_buffer(
                command,
                self.upload.buffer,
                index_offset,
                vk::IndexType::UINT32,
            );
            device.cmd_draw_indexed(command, indices.len() as u32, 1, 0, 0, 0);
            device.cmd_end_rendering(command);
        }
        self.draws += 1;
        Ok(())
    }

    /// EDRAM → memory copy and clears (RB_MODECONTROL = 6).
    fn resolve(&mut self, bus: &mut dyn GpuBus) -> Result<(), String> {
        let control = bus.registers().get(reg::RB_COPY_CONTROL);
        let source = control & 7;
        if source > 3 {
            // Depth copies and clears: depth is not emulated yet
            return Ok(());
        }
        let target_key = Self::color_target(bus)?;
        let dest_base = bus.registers().get(reg::RB_COPY_DEST_BASE) & !0xFFF;
        let pitch_register = bus.registers().get(reg::RB_COPY_DEST_PITCH);
        let (dest_width, dest_height) = (pitch_register & 0x3FFF, (pitch_register >> 16) & 0x3FFF);
        let info = bus.registers().get(reg::RB_COPY_DEST_INFO);
        let dest_format = (info >> 7) & 0x3F;
        let clear_color = control & (1 << 8) != 0;
        let copy = control & (1 << 20) != 0;
        if copy && dest_base != 0 && dest_width > 0 && dest_height > 0 {
            if dest_format != FORMAT_8_8_8_8 {
                return Err(format!("resolve format {dest_format}"));
            }
            let address = frey_gpu::bus::physical_address(dest_base);
            let (width, height) = (
                dest_width.min(target_key.pitch),
                dest_height.min(TARGET_HEIGHT),
            );
            let fits = self
                .resolved
                .get(&address)
                .is_some_and(|r| r.image.width == width && r.image.height == height);
            if !fits {
                if let Some(old) = self.resolved.remove(&address) {
                    self.garbage.images.push(old.image);
                }
                let image = self
                    .context
                    .image(
                        width,
                        height,
                        vk::Format::R8G8B8A8_UNORM,
                        vk::ImageUsageFlags::SAMPLED
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | vk::ImageUsageFlags::TRANSFER_SRC,
                        vk::ImageAspectFlags::COLOR,
                    )
                    .map_err(|e| e.to_string())?;
                self.resolved.insert(
                    address,
                    Resolved {
                        image,
                        layout: vk::ImageLayout::UNDEFINED,
                    },
                );
            }
            self.transition(target_key, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let command = self.command;
            let source = self.targets[&target_key].image.image;
            let device = self.context.vk();
            let resolved = self.resolved.get_mut(&address).expect("inserted");
            image_barrier(
                device,
                command,
                resolved.image.image,
                resolved.image.aspect,
                resolved.layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            resolved.layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            let region = vk::ImageCopy::default()
                .src_subresource(layers(vk::ImageAspectFlags::COLOR))
                .dst_subresource(layers(vk::ImageAspectFlags::COLOR))
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            // SAFETY: both images are in the transfer layouts set above
            unsafe {
                device.cmd_copy_image(
                    command,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    resolved.image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                )
            };
            self.resolves += 1;
        }
        if clear_color {
            let value = bus.registers().get(reg::RB_COLOR_CLEAR);
            let [a, r, g, b] = value.to_be_bytes();
            let color = [r, g, b, a].map(|c| c as f32 / 255.0);
            self.transition(target_key, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;
            let image = self.targets[&target_key].image.image;
            // SAFETY: the image is in TRANSFER_DST layout
            unsafe {
                self.context.vk().cmd_clear_color_image(
                    self.command,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue { float32: color },
                    &[crate::context::range(vk::ImageAspectFlags::COLOR)],
                )
            };
        }
        Ok(())
    }

    /// A resolve's output as RGBA8 (debug captures only: waits for the GPU).
    fn read_resolved(&mut self, address: u32) -> Option<(u32, u32, Vec<u8>)> {
        self.flush().ok()?;
        let resolved = self.resolved.get_mut(&address)?;
        let layout = resolved.layout;
        let image = &resolved.image;
        let (width, height) = (image.width, image.height);
        let pixels = self.context.read_image(image, layout).ok()?;
        Some((width, height, pixels))
    }
}

/// adreno_rb_blend_factor → Vulkan
fn blend_factor(bits: u32) -> Result<vk::BlendFactor, String> {
    use vk::BlendFactor as F;
    Ok(match bits {
        0 => F::ZERO,
        1 => F::ONE,
        4 => F::SRC_COLOR,
        5 => F::ONE_MINUS_SRC_COLOR,
        6 => F::SRC_ALPHA,
        7 => F::ONE_MINUS_SRC_ALPHA,
        8 => F::DST_COLOR,
        9 => F::ONE_MINUS_DST_COLOR,
        10 => F::DST_ALPHA,
        11 => F::ONE_MINUS_DST_ALPHA,
        12 => F::CONSTANT_COLOR,
        13 => F::ONE_MINUS_CONSTANT_COLOR,
        14 => F::CONSTANT_ALPHA,
        15 => F::ONE_MINUS_CONSTANT_ALPHA,
        16 => F::SRC_ALPHA_SATURATE,
        other => return Err(format!("blend factor {other}")),
    })
}

/// a2xx_rb_blend_opcode → Vulkan
fn blend_operation(bits: u32) -> Result<vk::BlendOp, String> {
    Ok(match bits {
        0 => vk::BlendOp::ADD,
        1 => vk::BlendOp::SUBTRACT,
        2 => vk::BlendOp::MIN,
        3 => vk::BlendOp::MAX,
        4 => vk::BlendOp::REVERSE_SUBTRACT,
        other => return Err(format!("blend operation {other}")),
    })
}

impl Renderer for VulkanRenderer {
    fn draw(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        match bus.registers().get(reg::RB_MODECONTROL) & 7 {
            MODE_COLOR_DEPTH => self.draw_color(bus, draw),
            MODE_COPY => self.resolve(bus),
            0 => Ok(()),
            other => Err(format!("EDRAM mode {other}")),
        }
    }

    fn frame_end(&mut self, _bus: &mut dyn GpuBus) {
        let _ = self.flush();
    }

    fn capture(&mut self, address: u32) -> Option<(u32, u32, Vec<u8>)> {
        self.read_resolved(frey_gpu::bus::physical_address(address))
    }

    fn log_lines(&self) -> Vec<String> {
        self.log.clone()
    }

    fn resolved_images(&mut self) -> Vec<(u32, u32, u32, Vec<u8>)> {
        let mut addresses: Vec<u32> = self.resolved.keys().copied().collect();
        addresses.sort_unstable();
        addresses
            .into_iter()
            .filter_map(|address| {
                let (width, height, pixels) = self.read_resolved(address)?;
                Some((address, width, height, pixels))
            })
            .collect()
    }

    fn report(&self) -> String {
        format!(
            "vulkan ({}): {} draws, {} resolves, {} submissions (by line {:?}), {} shaders, {} pipelines",
            self.context.device.name,
            self.draws,
            self.resolves,
            self.submissions,
            self.flush_sites,
            self.shaders.len(),
            self.pipelines.len()
        )
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        if let Some(directory) = &self.texture_dump {
            let _ = std::fs::create_dir_all(directory);
            for (path, texels) in &self.dumped_textures {
                let _ = std::fs::write(path, texels);
            }
        }
        let _ = self.flush();
        let device = self.context.vk();
        // SAFETY: the GPU is idle (flush waited); everything here is ours
        unsafe {
            for pipeline in self.pipelines.values() {
                device.destroy_pipeline(*pipeline, None);
            }
            for shader in self.shaders.values().flatten() {
                device.destroy_shader_module(shader.module, None);
            }
            device.destroy_sampler(self.sampler, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
        for target in self.targets.values() {
            self.context.destroy_image(&target.image);
        }
        for resolved in self.resolved.values() {
            self.context.destroy_image(&resolved.image);
        }
        for texture in self.textures.values() {
            self.context.destroy_image(&texture.image);
        }
        self.context.destroy_image(&self.blank);
        self.context.destroy_buffer(&self.upload);
    }
}
