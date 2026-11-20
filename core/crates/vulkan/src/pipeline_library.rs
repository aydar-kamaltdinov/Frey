//! Graphics pipeline libraries (`VK_EXT_graphics_pipeline_library` with fast linking), as in
//! Loki's renderer (`pipeline_library.rs` there), fitted to Frey's pipelines.
//!
//! A pipeline is linked from four parts instead of compiled whole:
//! - vertex input: no vertex buffers (shaders read the vertices themselves), the topology class;
//! - the vertex shader (pre-rasterization), with depth clamping (Xenos clipping off) as state;
//! - the pixel shader;
//! - fragment output: the blending, write masks and target formats.
//!
//! Cull mode, front face, the exact topology, depth and stencil state are dynamic
//! (`dynamic_state`), so a shader's part depends on the shader alone: it is built as soon as the
//! shader is translated, long before a draw pairs it with another one, and the draw's pipeline
//! is linked from ready parts in a moment. Qualcomm's driver has no libraries (it compiles every
//! vertex + pixel pair whole: 60-300 ms on Adreno 830); Turnip has them.
//!
//! Parts are built on whichever thread first needs them (a pipeline thread right after the
//! translation, or the GPU thread at a link): others needing the same part wait for that build.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;

use crate::renderer::{color_attachments, color_format, PipelineKey, DEPTH_FORMAT};

/// A part being built or built: the first thread to need it builds it, the others wait
type Part = Arc<OnceLock<Result<vk::Pipeline, vk::Result>>>;

/// The dynamic states each part declares (each those of its own stage); together the same as
/// a whole pipeline's (`build_pipeline_from`)
const VERTEX_INPUT_DYNAMIC: [vk::DynamicState; 1] = [vk::DynamicState::PRIMITIVE_TOPOLOGY];
const PRE_RASTER_DYNAMIC: [vk::DynamicState; 5] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::DEPTH_BIAS,
];
const FRAGMENT_DYNAMIC: [vk::DynamicState; 8] = [
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
    vk::DynamicState::STENCIL_REFERENCE,
];
const OUTPUT_DYNAMIC_BLEND: [vk::DynamicState; 3] = crate::dynamic_state::BLEND_STATES;

/// Fragment output key: blending per target, write mask, targets and their formats,
/// alpha-to-coverage
type OutputKey = ([u32; crate::renderer::MAX_TARGETS], u32, u32, [u32; crate::renderer::MAX_TARGETS], bool);

/// The parts, by what each depends on
pub(crate) struct Libraries {
    device: ash::Device,
    layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
    depth_clamp: bool,
    eds3: crate::dynamic_state::Eds3Caps,
    vertex_inputs: Mutex<HashMap<i32, Part>>,
    /// By vertex shader key and depth clamping
    vertex_shaders: Mutex<HashMap<(u64, bool), Part>>,
    /// By pixel shader key and alpha-to-coverage (the multisample state both pixel parts give)
    fragment_shaders: Mutex<HashMap<(u64, bool), Part>>,
    outputs: Mutex<HashMap<OutputKey, Part>>,
    /// Links made and their time; parts a link found ready or had to build or wait for
    stats: Mutex<LinkStats>,
}

#[derive(Default)]
struct LinkStats {
    links: u64,
    link_nanos: u64,
    longest_link: u64,
    shader_parts_ready: u64,
    shader_parts_missed: u64,
    missed_nanos: u64,
}

/// A part a link got in less than this was ready; longer, it was built or waited for
const READY_NANOS: u64 = 200_000;

/// Flags of every part: a library, keeping what an optimized link would need
fn part_flags() -> vk::PipelineCreateFlags {
    vk::PipelineCreateFlags::LIBRARY_KHR | vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT
}

impl Libraries {
    pub(crate) fn new(device: ash::Device, layout: vk::PipelineLayout, cache: vk::PipelineCache, depth_clamp: bool, eds3: crate::dynamic_state::Eds3Caps) -> Self {
        Self {
            device,
            layout,
            cache,
            depth_clamp,
            eds3,
            vertex_inputs: Mutex::default(),
            vertex_shaders: Mutex::default(),
            fragment_shaders: Mutex::default(),
            outputs: Mutex::default(),
            stats: Mutex::default(),
        }
    }

    /// The part in `map` under `key`, built by `build` if nobody has
    fn part<K: std::hash::Hash + Eq>(
        map: &Mutex<HashMap<K, Part>>,
        key: K,
        build: impl FnOnce() -> Result<vk::Pipeline, vk::Result>,
    ) -> Result<vk::Pipeline, vk::Result> {
        let part = map.lock().unwrap_or_else(|p| p.into_inner()).entry(key).or_default().clone();
        *part.get_or_init(build)
    }

    fn create(&self, info: vk::GraphicsPipelineCreateInfo) -> Result<vk::Pipeline, vk::Result> {
        // SAFETY: the info's pointers live through the call; the device outlives the parts
        unsafe { self.device.create_graphics_pipelines(self.cache, &[info], None) }
            .map(|pipelines| pipelines[0])
            .map_err(|(_, error)| error)
    }

    fn vertex_input(&self, topology: vk::PrimitiveTopology) -> Result<vk::Pipeline, vk::Result> {
        Self::part(&self.vertex_inputs, topology.as_raw(), || {
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&VERTEX_INPUT_DYNAMIC);
            let mut library = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
            self.create(
                vk::GraphicsPipelineCreateInfo::default()
                    .flags(part_flags())
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&assembly)
                    .dynamic_state(&dynamic)
                    .push_next(&mut library),
            )
        })
    }

    /// The vertex shader's part (`module` must live through the call); `clip_disabled`: Xenos
    /// clipping off, depth clamped instead
    pub(crate) fn vertex_shader(&self, key: u64, module: vk::ShaderModule, clip_disabled: bool) -> Result<vk::Pipeline, vk::Result> {
        let clamp = !self.eds3.depth_clamp && clip_disabled && self.depth_clamp;
        Self::part(&self.vertex_shaders, (key, clamp), || {
            let stage = [vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(module)
                .name(c"main")];
            let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .depth_clamp_enable(clamp)
                .depth_bias_enable(true)
                .line_width(1.0);
            let mut states = PRE_RASTER_DYNAMIC.to_vec();
            if self.eds3.depth_clamp {
                states.push(vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT);
            }
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
            let mut rendering = vk::PipelineRenderingCreateInfo::default();
            let mut library = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
            self.create(
                vk::GraphicsPipelineCreateInfo::default()
                    .flags(part_flags())
                    .stages(&stage)
                    .viewport_state(&viewport)
                    .rasterization_state(&raster)
                    .dynamic_state(&dynamic)
                    .layout(self.layout)
                    .push_next(&mut rendering)
                    .push_next(&mut library),
            )
        })
    }

    fn multisample(alpha_to_coverage: bool) -> vk::PipelineMultisampleStateCreateInfo<'static> {
        vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1)
            .alpha_to_coverage_enable(alpha_to_coverage)
    }

    /// The pixel shader's part (`module` must live through the call)
    pub(crate) fn fragment_shader(&self, key: u64, module: vk::ShaderModule, alpha_to_coverage: bool) -> Result<vk::Pipeline, vk::Result> {
        let a2c = !self.eds3.alpha_to_coverage && alpha_to_coverage;
        Self::part(&self.fragment_shaders, (key, a2c), || {
            let stage = [vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(c"main")];
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
            let multisample = Self::multisample(a2c);
            let mut states = FRAGMENT_DYNAMIC.to_vec();
            if self.eds3.alpha_to_coverage {
                states.push(vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT);
            }
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
            let mut rendering = vk::PipelineRenderingCreateInfo::default();
            let mut library = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
            self.create(
                vk::GraphicsPipelineCreateInfo::default()
                    .flags(part_flags())
                    .stages(&stage)
                    .depth_stencil_state(&depth_stencil)
                    .multisample_state(&multisample)
                    .dynamic_state(&dynamic)
                    .layout(self.layout)
                    .push_next(&mut rendering)
                    .push_next(&mut library),
            )
        })
    }

    fn output(&self, key: &PipelineKey) -> Result<vk::Pipeline, String> {
        let a2c = !self.eds3.alpha_to_coverage && key.alpha_to_coverage;
        let map_key = (key.blend, key.color_mask, key.targets, key.formats, a2c);
        let attachments = color_attachments(key)?;
        Self::part(&self.outputs, map_key, || {
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
            let multisample = Self::multisample(a2c);
            let formats: Vec<vk::Format> = key.formats[..key.targets as usize]
                .iter()
                .map(|&format| color_format(format).unwrap_or(vk::Format::R8G8B8A8_UNORM))
                .collect();
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&formats)
                .depth_attachment_format(DEPTH_FORMAT)
                .stencil_attachment_format(DEPTH_FORMAT);
            let mut library = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
            let mut states = Vec::new();
            if self.eds3.blend {
                states.extend_from_slice(&OUTPUT_DYNAMIC_BLEND);
            }
            if self.eds3.alpha_to_coverage {
                states.push(vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT);
            }
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
            let mut info = vk::GraphicsPipelineCreateInfo::default()
                .flags(part_flags())
                .color_blend_state(&blend)
                .multisample_state(&multisample)
                .push_next(&mut rendering)
                .push_next(&mut library);
            if !states.is_empty() {
                info = info.dynamic_state(&dynamic);
            }
            self.create(info)
        })
        .map_err(|e| e.to_string())
    }

    /// The draw's pipeline linked from its parts (built first where missing): the fast link a
    /// draw can wait for
    pub(crate) fn link(
        &self,
        key: &PipelineKey,
        topology: vk::PrimitiveTopology,
        vertex: vk::ShaderModule,
        pixel: vk::ShaderModule,
    ) -> Result<vk::Pipeline, String> {
        let began = std::time::Instant::now();
        let vertex_input = self.vertex_input(topology).map_err(|e| e.to_string())?;
        let shaders_began = std::time::Instant::now();
        let vertex_part = self.vertex_shader(key.vertex, vertex, key.clip_disabled).map_err(|e| e.to_string())?;
        let pixel_part = self.fragment_shader(key.pixel, pixel, key.alpha_to_coverage).map_err(|e| e.to_string())?;
        let shader_nanos = shaders_began.elapsed().as_nanos() as u64;
        let output = self.output(key)?;
        let libraries = [vertex_input, vertex_part, pixel_part, output];
        let mut library_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libraries);
        let linked = self
            .create(vk::GraphicsPipelineCreateInfo::default().layout(self.layout).push_next(&mut library_info))
            .map_err(|e| e.to_string());
        let nanos = began.elapsed().as_nanos() as u64;
        let mut stats = self.stats.lock().unwrap_or_else(|p| p.into_inner());
        stats.links += 1;
        stats.link_nanos += nanos;
        stats.longest_link = stats.longest_link.max(nanos);
        if shader_nanos < READY_NANOS {
            stats.shader_parts_ready += 1;
        } else {
            stats.shader_parts_missed += 1;
            stats.missed_nanos += shader_nanos;
        }
        linked
    }

    /// Links and their parts, for the report
    pub(crate) fn report(&self) -> String {
        let stats = self.stats.lock().unwrap_or_else(|p| p.into_inner());
        let count = |map: &Mutex<HashMap<_, Part>>| map.lock().map(|m| m.len()).unwrap_or(0);
        format!(
            "\n  pipeline libraries: {} links ({:.2} ms each, longest {:.1} ms); shader parts ready at {} links, built or waited for at {} ({:.0} ms); parts: {} vertex shaders, {} pixel shaders, {} outputs, {} vertex inputs",
            stats.links,
            stats.link_nanos as f64 / 1e6 / stats.links.max(1) as f64,
            stats.longest_link as f64 / 1e6,
            stats.shader_parts_ready,
            stats.shader_parts_missed,
            stats.missed_nanos as f64 / 1e6,
            count(&self.vertex_shaders),
            count(&self.fragment_shaders),
            self.outputs.lock().map(|m| m.len()).unwrap_or(0),
            self.vertex_inputs.lock().map(|m| m.len()).unwrap_or(0),
        )
    }

    /// Destroys every part; no build may be running (the pipeline threads finished)
    pub(crate) fn destroy(&self) {
        let mut parts: Vec<Part> = Vec::new();
        parts.extend(self.vertex_inputs.lock().unwrap_or_else(|p| p.into_inner()).drain().map(|(_, p)| p));
        parts.extend(self.vertex_shaders.lock().unwrap_or_else(|p| p.into_inner()).drain().map(|(_, p)| p));
        parts.extend(self.fragment_shaders.lock().unwrap_or_else(|p| p.into_inner()).drain().map(|(_, p)| p));
        parts.extend(self.outputs.lock().unwrap_or_else(|p| p.into_inner()).drain().map(|(_, p)| p));
        for part in parts {
            if let Some(Ok(pipeline)) = part.get() {
                // SAFETY: nothing uses the parts any more; linked pipelines do not need them
                unsafe { self.device.destroy_pipeline(*pipeline, None) };
            }
        }
    }
}
