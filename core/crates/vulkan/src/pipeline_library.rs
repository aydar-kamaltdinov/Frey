// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Graphics pipeline libraries (`VK_EXT_graphics_pipeline_library` with fast linking).
//!
//! A pipeline is linked from four parts instead of compiled whole:
//! - vertex input: no vertex buffers (shaders read the vertices themselves), the topology class;
//! - the vertex shader (pre-rasterization), with depth clamping (Xenos clipping off) as state;
//! - the pixel shader;
//! - fragment output: the blending, write masks and target formats.
//!
//! Cull mode, front face, the exact topology, depth and stencil state are dynamic
//! (`dynamic_state`), so a shader's part depends on the shader alone: its microcode is translated
//! to SPIR-V, wrapped in a `VkShaderModule`, and compiled into a library part on the
//! `frey-pipelines` worker threads long before a draw pairs it with another stage, and the draw's
//! pipeline is linked from ready parts in a moment. Qualcomm's driver has no libraries (it
//! compiles every vertex + pixel pair whole: 60-300 ms on Adreno 830); Turnip has them.
//!
//! Pipeline workers build the parts and link them. Other links needing the same part share
//! that build, and guest vertex shaders that translate to identical SPIR-V share one compiled
//! pre-rasterization library part.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use ash::vk;
use ash::vk::Handle;
use frey_gpu::fast_hash::{FastMap as HashMap, FastSet};

use crate::pipeline_pool::{Pending, PipelinePool, PoolStats, Waiters};
use crate::renderer::{color_attachments, PipelineKey, DEPTH_FORMAT};
use crate::shader_module::LazyShaderModule;

/// A fast-built non-shader part (vertex input or fragment output)
type Part = Arc<OnceLock<Result<vk::Pipeline, vk::Result>>>;

/// A compiled vertex library part shared by identical translated SPIR-V binaries
type SharedVertexPipeline = Arc<OnceLock<Result<vk::Pipeline, String>>>;

enum ShaderPartState {
    Pending(Waiters),
    Ready(Result<vk::Pipeline, String>),
}

/// A shader library part with non-blocking completion waiters so linking never blocks
/// a `frey-pipelines` worker thread while another thread compiles the vertex/pixel shader.
pub(crate) struct ShaderPart {
    started: AtomicBool,
    job: OnceLock<Weak<Pending>>,
    state: Mutex<ShaderPartState>,
}

impl Default for ShaderPart {
    fn default() -> Self {
        Self {
            started: AtomicBool::new(false),
            job: OnceLock::new(),
            state: Mutex::new(ShaderPartState::Pending(Vec::new())),
        }
    }
}

impl ShaderPart {
    fn ensure_built(
        self: &Arc<Self>,
        pool: &PipelinePool,
        build: impl FnOnce() -> Result<vk::Pipeline, String> + Send + 'static,
        describe: String,
    ) {
        if self
            .started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let part = self.clone();
        let job = pool.make_with_waiters(
            move || {
                let result = build();
                let waiters = part.finish(result.clone());
                (result, waiters)
            },
            describe,
        );
        let _ = self.job.set(Arc::downgrade(&job));
    }

    fn finish(&self, result: Result<vk::Pipeline, String>) -> Waiters {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        match std::mem::replace(&mut *state, ShaderPartState::Ready(result)) {
            ShaderPartState::Pending(waiters) => waiters,
            ShaderPartState::Ready(_) => Vec::new(),
        }
    }

    /// Registers `waiter` to run when the part finishes, or returns `true` if already ready.
    fn register_waiter(&self, waiter: impl FnOnce() + Send + 'static) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        match &mut *state {
            ShaderPartState::Ready(_) => true,
            ShaderPartState::Pending(waiters) => {
                waiters.push(Box::new(waiter));
                false
            }
        }
    }

    fn get_ready(&self) -> Option<Result<vk::Pipeline, String>> {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        match &*state {
            ShaderPartState::Ready(result) => Some(result.clone()),
            ShaderPartState::Pending(_) => None,
        }
    }
}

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
/// alpha-to-coverage, sample count
type OutputKey = (
    [u32; crate::renderer::MAX_TARGETS],
    u32,
    u32,
    [vk::Format; crate::renderer::MAX_TARGETS],
    bool,
    u32,
);

/// The parts, by what each depends on
pub(crate) struct Libraries {
    device: ash::Device,
    layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
    depth_clamp: bool,
    eds3: crate::dynamic_state::Eds3Caps,
    vertex_inputs: Mutex<HashMap<i32, Part>>,
    /// By vertex shader key and depth clamping
    vertex_shaders: Mutex<HashMap<(u64, bool), Arc<ShaderPart>>>,
    /// Deduplicated compiled pre-rasterization pipelines by `(spirv_hash, clamp, tessellated)`
    /// with full SPIR-V word equality check so guest stream differences compile only once
    vertex_spirv_parts: Mutex<HashMap<(u64, bool, bool), Vec<(Arc<[u32]>, SharedVertexPipeline)>>>,
    /// Hardware tessellation's fixed stages: the pre-rasterization part of a tessellated
    /// patch shader holds them with the title's shader as evaluation stage (`crate::tessellation`)
    patch_stages: Option<crate::tessellation::PatchStages>,
    /// By pixel shader key, alpha-to-coverage, MSAA sample count
    fragment_shaders: Mutex<HashMap<(u64, bool, u32), Arc<ShaderPart>>>,
    outputs: Mutex<HashMap<OutputKey, Part>>,
    /// Links made and their time; parts a link found ready or had to build or wait for
    stats: Mutex<LinkStats>,
    /// The driver's statistics of its compiled shaders (`Device::executable_statistics`)
    executable_statistics: Option<ash::khr::pipeline_executable_properties::Device>,
    /// What each shader part cost the driver (`ShaderPartCost`), for the report
    shader_part_costs: Mutex<Vec<ShaderPartCost>>,
}

/// A shader part as the driver reported it: its creation time (`VK_EXT_pipeline_creation_
/// feedback`, core 1.3), whether its pipeline cache had it, and the statistics of each of its
/// executables by the driver's names (`VK_KHR_pipeline_executable_properties`)
struct ShaderPartCost {
    pixel: bool,
    key: u64,
    nanos: u64,
    cache_hit: bool,
    executables: Vec<(String, Vec<(String, f64)>)>,
}

/// Shader parts listed with their statistics in the report, slowest first
const SHADER_PARTS_LISTED: usize = 8;

/// A driver statistic's value as a number (booleans as 0 and 1)
pub(crate) fn statistic_value(statistic: &vk::PipelineExecutableStatisticKHR) -> f64 {
    // SAFETY: the union member read is the one `format` names
    unsafe {
        match statistic.format {
            vk::PipelineExecutableStatisticFormatKHR::BOOL32 => f64::from(statistic.value.b32),
            vk::PipelineExecutableStatisticFormatKHR::INT64 => statistic.value.i64 as f64,
            vk::PipelineExecutableStatisticFormatKHR::UINT64 => statistic.value.u64 as f64,
            _ => statistic.value.f64,
        }
    }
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

/// The shader key the bench's parts are noted under in the build log (`build_part_now`)
const BENCH_KEY: u64 = 0;

/// The creation flags of every part: a pipeline library, linked as it is
const PART_FLAGS: vk::PipelineCreateFlags = vk::PipelineCreateFlags::LIBRARY_KHR;

impl Libraries {
    pub(crate) fn new(
        device: ash::Device,
        layout: vk::PipelineLayout,
        cache: vk::PipelineCache,
        depth_clamp: bool,
        eds3: crate::dynamic_state::Eds3Caps,
        executable_statistics: Option<ash::khr::pipeline_executable_properties::Device>,
        patch_stages: Option<crate::tessellation::PatchStages>,
    ) -> Self {
        Self {
            device,
            layout,
            cache,
            depth_clamp,
            eds3,
            vertex_inputs: Mutex::default(),
            vertex_shaders: Mutex::default(),
            vertex_spirv_parts: Mutex::default(),
            patch_stages,
            fragment_shaders: Mutex::default(),
            outputs: Mutex::default(),
            stats: Mutex::default(),
            executable_statistics,
            shader_part_costs: Mutex::default(),
        }
    }

    /// A shader part made from `info` (one stage): with its creation time asked of the driver,
    /// and its statistics when the driver gives them, both kept for the report
    fn create_shader_part(
        &self,
        info: vk::GraphicsPipelineCreateInfo,
        pixel: bool,
        key: u64,
    ) -> Result<vk::Pipeline, vk::Result> {
        let mut feedback = vk::PipelineCreationFeedback::default();
        let mut stage_feedback = [vk::PipelineCreationFeedback::default()];
        let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
            .pipeline_creation_feedback(&mut feedback)
            .pipeline_stage_creation_feedbacks(&mut stage_feedback);
        let flags = if self.executable_statistics.is_some() {
            info.flags | vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
        } else {
            info.flags
        };
        let began = std::time::Instant::now();
        let part = self.create(info.flags(flags).push_next(&mut feedback_info))?;
        let elapsed = began.elapsed();
        let host_nanos = elapsed.as_nanos() as u64;
        if frey_gpu::renderer::pipeline_trace_enabled() {
            crate::pipeline_pool::record_shader_part(began, elapsed, feedback, stage_feedback[0]);
        }
        let valid = feedback
            .flags
            .contains(vk::PipelineCreationFeedbackFlags::VALID);
        let executables = self
            .executable_statistics
            .as_ref()
            .map_or(Vec::new(), |loader| {
                // SAFETY: the part was just made with CAPTURE_STATISTICS and is not destroyed
                let properties = unsafe {
                    loader.get_pipeline_executable_properties(
                        &vk::PipelineInfoKHR::default().pipeline(part),
                    )
                }
                .unwrap_or_default();
                properties
                    .iter()
                    .enumerate()
                    .map(|(index, executable)| {
                        let info = vk::PipelineExecutableInfoKHR::default()
                            .pipeline(part)
                            .executable_index(index as u32);
                        // SAFETY: as above, `index` below the executable count
                        let statistics =
                            unsafe { loader.get_pipeline_executable_statistics(&info) }
                                .unwrap_or_default();
                        let name = executable
                            .name_as_c_str()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        let values = statistics
                            .iter()
                            .map(|s| {
                                let name = s
                                    .name_as_c_str()
                                    .map(|n| n.to_string_lossy().into_owned())
                                    .unwrap_or_default();
                                (name, statistic_value(s))
                            })
                            .collect();
                        (name, values)
                    })
                    .collect()
            });
        // FREY_EXECUTABLE_STATISTICS: every part's statistics as it is made, to match the
        // pass timing's shader keys
        for (name, statistics) in executables.iter() {
            let statistics: &Vec<(String, f64)> = statistics;
            let list: Vec<String> = statistics.iter().map(|(n, v)| format!("{n}={v}")).collect();
            eprintln!(
                "shader part {} {key:016x} {name}: {}",
                if pixel { "pixel" } else { "vertex" },
                list.join(", ")
            );
        }
        self.shader_part_costs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(ShaderPartCost {
                pixel,
                key,
                nanos: if valid { feedback.duration } else { host_nanos },
                cache_hit: valid
                    && feedback.flags.contains(
                        vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT,
                    ),
                executables,
            });
        Ok(part)
    }

    /// The part in `map` under `key`, built by `build` if nobody has
    fn part<K: std::hash::Hash + Eq>(
        map: &Mutex<HashMap<K, Part>>,
        key: K,
        build: impl FnOnce() -> Result<vk::Pipeline, vk::Result>,
    ) -> Result<vk::Pipeline, vk::Result> {
        let part = map
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(key)
            .or_default()
            .clone();
        *part.get_or_init(build)
    }

    fn create(&self, info: vk::GraphicsPipelineCreateInfo) -> Result<vk::Pipeline, vk::Result> {
        // SAFETY: the info's pointers live through the call; the device outlives the parts
        unsafe {
            self.device
                .create_graphics_pipelines(self.cache, &[info], None)
        }
        .map(|pipelines| pipelines[0])
        .map_err(|(_, error)| error)
    }

    fn vertex_input(&self, topology: vk::PrimitiveTopology) -> Result<vk::Pipeline, vk::Result> {
        Self::part(&self.vertex_inputs, topology.as_raw(), || {
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&VERTEX_INPUT_DYNAMIC);
            let mut library = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
            self.create(
                vk::GraphicsPipelineCreateInfo::default()
                    .flags(PART_FLAGS)
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&assembly)
                    .dynamic_state(&dynamic)
                    .push_next(&mut library),
            )
        })
    }

    /// The vertex shader's part (`module` must live through the call); `clip_disabled`: Xenos
    /// clipping off, depth clamped instead
    /// `tessellated`: the module is a patch shader's evaluation stage (`crate::tessellation`),
    /// the part holds the fixed vertex and control stages too (shader keys of tessellated and
    /// plain variants differ: their control constants do)
    /// Measuring (`shader_part_bench`): the part of a plain vertex or a pixel shader built
    /// now on this thread, as a draw's first use builds it (no depth clamp baked in, one
    /// sample, no alpha to coverage). The caller destroys it
    pub(crate) fn build_part_now(
        &self,
        module: vk::ShaderModule,
        pixel: bool,
    ) -> Result<vk::Pipeline, vk::Result> {
        if pixel {
            self.build_fragment_shader(BENCH_KEY, module, false, 1)
        } else {
            self.build_vertex_shader(BENCH_KEY, module, false, false)
        }
    }

    fn build_vertex_shader(
        &self,
        key: u64,
        module: vk::ShaderModule,
        clamp: bool,
        tessellated: bool,
    ) -> Result<vk::Pipeline, vk::Result> {
        let stage_info = |stage, module| {
            vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(module)
                .name(c"main")
        };
        let patch_stages = self.patch_stages.filter(|_| tessellated);
        let (stage_buf, stage_len) = match patch_stages {
            Some(fixed) => (
                [
                    stage_info(vk::ShaderStageFlags::VERTEX, fixed.vertex),
                    stage_info(vk::ShaderStageFlags::TESSELLATION_CONTROL, fixed.control),
                    stage_info(vk::ShaderStageFlags::TESSELLATION_EVALUATION, module),
                ],
                3,
            ),
            None => (
                [
                    stage_info(vk::ShaderStageFlags::VERTEX, module),
                    vk::PipelineShaderStageCreateInfo::default(),
                    vk::PipelineShaderStageCreateInfo::default(),
                ],
                1,
            ),
        };
        let stage = &stage_buf[..stage_len];
        let tessellation_state = vk::PipelineTessellationStateCreateInfo::default()
            .patch_control_points(crate::tessellation::CONTROL_POINTS);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .depth_clamp_enable(clamp)
            .depth_bias_enable(true)
            .line_width(1.0);
        let mut states_buf = [vk::DynamicState::VIEWPORT; PRE_RASTER_DYNAMIC.len() + 1];
        states_buf[..PRE_RASTER_DYNAMIC.len()].copy_from_slice(&PRE_RASTER_DYNAMIC);
        let mut states_len = PRE_RASTER_DYNAMIC.len();
        if self.eds3.depth_clamp {
            states_buf[states_len] = vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT;
            states_len += 1;
        }
        let dynamic =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states_buf[..states_len]);
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let mut library = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .flags(PART_FLAGS)
            .stages(&stage)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .dynamic_state(&dynamic)
            .layout(self.layout)
            .push_next(&mut rendering)
            .push_next(&mut library);
        let info = if patch_stages.is_some() {
            info.tessellation_state(&tessellation_state)
        } else {
            info
        };
        self.create_shader_part(info, false, key)
    }

    fn build_deduped_vertex_shader(
        &self,
        key: u64,
        module: &LazyShaderModule,
        clamp: bool,
        tessellated: bool,
    ) -> Result<vk::Pipeline, String> {
        let compiled = module.get_or_build()?;
        let Some(spirv) = &compiled.vertex_spirv else {
            return self
                .build_vertex_shader(key, compiled.module, clamp, tessellated)
                .map_err(|e| e.to_string());
        };
        let shared = {
            let mut map = self
                .vertex_spirv_parts
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let bucket = map
                .entry((compiled.spirv_hash, clamp, tessellated))
                .or_default();
            if let Some((_, existing)) = bucket.iter().find(|(words, _)| words[..] == spirv[..]) {
                existing.clone()
            } else {
                let fresh = Arc::new(OnceLock::new());
                bucket.push((spirv.clone(), fresh.clone()));
                fresh
            }
        };
        shared
            .get_or_init(|| {
                self.build_vertex_shader(key, compiled.module, clamp, tessellated)
                    .map_err(|e| e.to_string())
            })
            .clone()
    }

    fn vertex_clamp(&self, clip_disabled: bool) -> bool {
        !self.eds3.depth_clamp && clip_disabled && self.depth_clamp
    }

    fn vertex_part_slot(&self, key: u64, clamp: bool) -> Arc<ShaderPart> {
        self.vertex_shaders
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry((key, clamp))
            .or_default()
            .clone()
    }

    pub(crate) fn prebuild_vertex_shader(
        self: &Arc<Self>,
        pool: &PipelinePool,
        key: u64,
        module: Arc<LazyShaderModule>,
        clip_disabled: bool,
        tessellated: bool,
    ) -> Arc<ShaderPart> {
        let clamp = self.vertex_clamp(clip_disabled);
        let slot = self.vertex_part_slot(key, clamp);
        let libs = self.clone();
        slot.ensure_built(
            pool,
            move || libs.build_deduped_vertex_shader(key, &module, clamp, tessellated),
            format!("vertex part {key:016x}"),
        );
        slot
    }

    fn multisample(
        alpha_to_coverage: bool,
        samples: u32,
    ) -> vk::PipelineMultisampleStateCreateInfo<'static> {
        vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::from_raw(samples.max(1)))
            .alpha_to_coverage_enable(alpha_to_coverage)
    }

    fn build_fragment_shader(
        &self,
        key: u64,
        module: vk::ShaderModule,
        a2c: bool,
        samples: u32,
    ) -> Result<vk::Pipeline, vk::Result> {
        let stage = [vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(module)
            .name(c"main")];
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
        let multisample = Self::multisample(a2c, samples);
        let mut states_buf = [vk::DynamicState::DEPTH_TEST_ENABLE; FRAGMENT_DYNAMIC.len() + 1];
        states_buf[..FRAGMENT_DYNAMIC.len()].copy_from_slice(&FRAGMENT_DYNAMIC);
        let mut states_len = FRAGMENT_DYNAMIC.len();
        if self.eds3.alpha_to_coverage {
            states_buf[states_len] = vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT;
            states_len += 1;
        }
        let dynamic =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states_buf[..states_len]);
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let mut library = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
        self.create_shader_part(
            vk::GraphicsPipelineCreateInfo::default()
                .flags(PART_FLAGS)
                .stages(&stage)
                .depth_stencil_state(&depth_stencil)
                .multisample_state(&multisample)
                .dynamic_state(&dynamic)
                .layout(self.layout)
                .push_next(&mut rendering)
                .push_next(&mut library),
            true,
            key,
        )
    }

    fn fragment_coverage(&self, alpha_to_coverage: bool) -> bool {
        !self.eds3.alpha_to_coverage && alpha_to_coverage
    }

    fn fragment_part_slot(&self, key: u64, a2c: bool, samples: u32) -> Arc<ShaderPart> {
        self.fragment_shaders
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry((key, a2c, samples))
            .or_default()
            .clone()
    }

    pub(crate) fn prebuild_fragment_shader(
        self: &Arc<Self>,
        pool: &PipelinePool,
        key: u64,
        module: Arc<LazyShaderModule>,
        alpha_to_coverage: bool,
        samples: u32,
    ) -> Arc<ShaderPart> {
        let a2c = self.fragment_coverage(alpha_to_coverage);
        let samples = samples.max(1);
        let slot = self.fragment_part_slot(key, a2c, samples);
        let libs = self.clone();
        slot.ensure_built(
            pool,
            move || {
                let compiled = module.get_or_build()?;
                libs.build_fragment_shader(key, compiled.module, a2c, samples)
                    .map_err(|e| e.to_string())
            },
            format!("pixel part {key:016x}"),
        );
        slot
    }

    fn output(&self, key: &PipelineKey) -> Result<vk::Pipeline, String> {
        let a2c = self.fragment_coverage(key.alpha_to_coverage);
        let samples = key.samples.max(1);
        let map_key = (
            key.blend,
            key.color_mask,
            key.targets,
            key.formats,
            a2c,
            samples,
        );
        // Fast path: avoid computing and allocating color_attachments on cache hits.
        if let Some(existing) = self
            .outputs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&map_key)
            .cloned()
        {
            if let Some(&result) = existing.get() {
                return result.map_err(|e| e.to_string());
            }
        }
        let attachments = color_attachments(key, self.eds3.color_slots(key.targets))?;
        Self::part(&self.outputs, map_key, || {
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
            let multisample = Self::multisample(a2c, samples);
            let formats = crate::renderer::color_formats(key, self.eds3.color_slots(key.targets));
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(formats)
                .depth_attachment_format(DEPTH_FORMAT)
                .stencil_attachment_format(DEPTH_FORMAT);
            let mut library = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
            // The blend constant (RB_BLEND_RED..ALPHA) is set at the draw (core Vulkan)
            let mut states_buf =
                [vk::DynamicState::BLEND_CONSTANTS; 2 + OUTPUT_DYNAMIC_BLEND.len()];
            let mut states_len = 1;
            if self.eds3.blend {
                states_buf[states_len..states_len + OUTPUT_DYNAMIC_BLEND.len()]
                    .copy_from_slice(&OUTPUT_DYNAMIC_BLEND);
                states_len += OUTPUT_DYNAMIC_BLEND.len();
            }
            if self.eds3.alpha_to_coverage {
                states_buf[states_len] = vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT;
                states_len += 1;
            }
            let dynamic = vk::PipelineDynamicStateCreateInfo::default()
                .dynamic_states(&states_buf[..states_len]);
            self.create(
                vk::GraphicsPipelineCreateInfo::default()
                    .flags(PART_FLAGS)
                    .color_blend_state(&blend)
                    .multisample_state(&multisample)
                    .dynamic_state(&dynamic)
                    .push_next(&mut rendering)
                    .push_next(&mut library),
            )
        })
        .map_err(|e| e.to_string())
    }

    fn link_parts(
        &self,
        key: &PipelineKey,
        topology: vk::PrimitiveTopology,
        vertex_part: &ShaderPart,
        pixel_part: &ShaderPart,
    ) -> Result<vk::Pipeline, String> {
        // Each failure names its part: a driver's bare VkResult (the Adreno 840 driver's
        // ERROR_UNKNOWN for every draw of Fable II) did not tell which of the five failed
        let vertex_input = self
            .vertex_input(topology)
            .map_err(|e| format!("vertex input part: {e}"))?;
        let v = vertex_part
            .get_ready()
            .ok_or("vertex library is unavailable")?
            .map_err(|e| format!("vertex shader part: {e}"))?;
        let p = pixel_part
            .get_ready()
            .ok_or("fragment library is unavailable")?
            .map_err(|e| format!("pixel shader part: {e}"))?;
        let output = self.output(key).map_err(|e| format!("output part: {e}"))?;
        let libraries = [vertex_input, v, p, output];
        let mut library_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libraries);
        self.create(
            vk::GraphicsPipelineCreateInfo::default()
                .layout(self.layout)
                .push_next(&mut library_info),
        )
        .map_err(|e| format!("link of the parts: {e}"))
    }

    /// Links a pipeline once both `vertex_part` and `pixel_part` are ready.
    fn link_ready(
        &self,
        key: &PipelineKey,
        topology: vk::PrimitiveTopology,
        vertex_part: &ShaderPart,
        pixel_part: &ShaderPart,
        waited_nanos: u64,
        had_wait: bool,
    ) -> (Result<vk::Pipeline, String>, u64) {
        let began = std::time::Instant::now();
        let result = self.link_parts(key, topology, vertex_part, pixel_part);
        let link_nanos = began.elapsed().as_nanos() as u64;
        let mut stats = self.stats.lock().unwrap_or_else(|p| p.into_inner());
        stats.links += 1;
        stats.link_nanos += link_nanos;
        stats.longest_link = stats.longest_link.max(link_nanos);
        if !had_wait || waited_nanos < READY_NANOS {
            stats.shader_parts_ready += 1;
        } else {
            stats.shader_parts_missed += 1;
            stats.missed_nanos += waited_nanos;
        }
        (result, link_nanos)
    }

    /// Ensures both shader parts are compiling on `pool`. The last part's worker links the
    /// pipeline once both are ready. If both parts finish before registration ends, enqueue
    /// the link on the pool so the emulation thread can continue preparing draws.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn link_async(
        self: &Arc<Self>,
        pool: &PipelinePool,
        key: PipelineKey,
        topology: vk::PrimitiveTopology,
        vertex: Arc<LazyShaderModule>,
        pixel: Arc<LazyShaderModule>,
        tessellated: bool,
        describe: String,
    ) -> Arc<Pending> {
        let requested_at = std::time::Instant::now();
        let v_part =
            self.prebuild_vertex_shader(pool, key.vertex, vertex, key.clip_disabled, tessellated);
        let p_part = self.prebuild_fragment_shader(
            pool,
            key.pixel,
            pixel,
            key.alpha_to_coverage,
            key.samples,
        );
        let pending = Arc::new(Pending::link());
        struct LinkTask {
            remaining: AtomicUsize,
            had_wait: AtomicBool,
            libraries: Arc<Libraries>,
            key: PipelineKey,
            topology: vk::PrimitiveTopology,
            v_part: Arc<ShaderPart>,
            p_part: Arc<ShaderPart>,
            pending: Arc<Pending>,
            pool_stats: PoolStats,
            describe: String,
            requested_at: std::time::Instant,
        }
        impl LinkTask {
            fn link(&self, waited_nanos: u64) -> (Result<vk::Pipeline, String>, u64) {
                self.libraries.link_ready(
                    &self.key,
                    self.topology,
                    &self.v_part,
                    &self.p_part,
                    waited_nanos,
                    self.had_wait.load(Ordering::Acquire),
                )
            }

            fn release(&self) {
                if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                    let waited_nanos = self.requested_at.elapsed().as_nanos() as u64;
                    self.pending.trace_link_begin();
                    let (result, link_nanos) = self.link(waited_nanos);
                    self.pending.set(result);
                    self.pending.trace_link_finished(&self.describe);
                    self.pool_stats.record(link_nanos, self.describe.clone());
                }
            }
        }
        let task = Arc::new(LinkTask {
            remaining: AtomicUsize::new(1),
            had_wait: AtomicBool::new(false),
            libraries: self.clone(),
            key,
            topology,
            v_part: v_part.clone(),
            p_part: p_part.clone(),
            pending: pending.clone(),
            pool_stats: pool.stats_handle(),
            describe,
            requested_at,
        });
        for part in [&v_part, &p_part] {
            task.remaining.fetch_add(1, Ordering::Relaxed);
            let t = task.clone();
            if part.register_waiter(move || t.release()) {
                task.remaining.fetch_sub(1, Ordering::AcqRel);
            } else {
                task.had_wait.store(true, Ordering::Release);
            }
        }
        if task.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let waited_nanos = requested_at.elapsed().as_nanos() as u64;
            let describe = task.describe.clone();
            pool.queue_link(pending, move || task.link(waited_nanos).0, describe)
        } else {
            pool.prioritize_dependencies(
                &pending,
                [&v_part, &p_part].map(|part| part.job.get().cloned().unwrap_or_default()),
            );
            pending
        }
    }

    /// Links and their parts, for the report
    pub(crate) fn report(&self) -> String {
        let stats = self.stats.lock().unwrap_or_else(|p| p.into_inner());
        let unique_vertex = self
            .vertex_spirv_parts
            .lock()
            .map(|m| m.values().map(Vec::len).sum::<usize>())
            .unwrap_or(0);
        let vertex_slots = self.vertex_shaders.lock().map(|m| m.len()).unwrap_or(0);
        format!(
            "\n  pipeline libraries: {} links ({:.2} ms each, longest {:.1} ms); shader parts ready at {} links, built or waited for at {} ({:.0} ms); parts: {} vertex shaders, {} pixel shaders, {} outputs, {} vertex inputs",
            stats.links,
            stats.link_nanos as f64 / 1e6 / stats.links.max(1) as f64,
            stats.longest_link as f64 / 1e6,
            stats.shader_parts_ready,
            stats.shader_parts_missed,
            stats.missed_nanos as f64 / 1e6,
            if unique_vertex > 0 { unique_vertex } else { vertex_slots },
            self.fragment_shaders.lock().map(|m| m.len()).unwrap_or(0),
            self.outputs.lock().map(|m| m.len()).unwrap_or(0),
            self.vertex_inputs.lock().map(|m| m.len()).unwrap_or(0),
        ) + &self.shader_parts_report()
    }

    /// The shader parts as the driver reported them: time per stage, cache hits, every
    /// statistic summed by its name and executable, the slowest parts with theirs
    fn shader_parts_report(&self) -> String {
        let mut costs = self
            .shader_part_costs
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if costs.is_empty() {
            return String::new();
        }
        let stage_total = |costs: &[ShaderPartCost], pixel: bool| {
            let (count, nanos) = costs
                .iter()
                .filter(|c| c.pixel == pixel)
                .fold((0u64, 0u64), |(n, t), c| (n + 1, t + c.nanos));
            format!("{count} in {:.0} ms", nanos as f64 / 1e6)
        };
        let (vertex_total, pixel_total) = (stage_total(&costs, false), stage_total(&costs, true));
        let hits = costs.iter().filter(|c| c.cache_hit).count();
        let mut sums: Vec<(String, f64)> = Vec::new();
        for cost in costs.iter() {
            for (executable, statistics) in &cost.executables {
                for (name, value) in statistics {
                    let label = format!("{executable} {name}");
                    match sums.iter_mut().find(|(l, _)| *l == label) {
                        Some((_, sum)) => *sum += value,
                        None => sums.push((label, *value)),
                    }
                }
            }
        }
        let list = |statistics: &[(String, f64)]| {
            statistics
                .iter()
                .map(|(n, v)| format!("{n}={v}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        costs.sort_by_key(|c| std::cmp::Reverse(c.nanos));
        let slowest: Vec<String> = costs
            .iter()
            .take(SHADER_PARTS_LISTED)
            .map(|c| {
                let executables: Vec<String> = c
                    .executables
                    .iter()
                    .map(|(name, statistics)| format!("{name}: {}", list(statistics)))
                    .collect();
                format!(
                    "\n    {} {:016x} {:.1} ms{}: {}",
                    if c.pixel { "pixel" } else { "vertex" },
                    c.key,
                    c.nanos as f64 / 1e6,
                    if c.cache_hit { " (driver cache)" } else { "" },
                    executables.join("; ")
                )
            })
            .collect();
        format!(
            "\n  shader parts by the driver: vertex {}, pixel {}; found in the pipeline cache {hits}; statistics summed: {}\n  slowest shader parts:{}",
            vertex_total,
            pixel_total,
            if sums.is_empty() { "none (no VK_KHR_pipeline_executable_properties)".into() } else { list(&sums) },
            slowest.join("")
        )
    }

    /// Destroys every part; no build may be running (the pipeline threads finished)
    pub(crate) fn destroy(&self) {
        let mut destroyed = FastSet::default();
        let mut destroy_once = |pipeline: vk::Pipeline| {
            if destroyed.insert(pipeline.as_raw()) {
                // SAFETY: nothing uses the parts any more; linked pipelines do not need them
                unsafe { self.device.destroy_pipeline(pipeline, None) };
            }
        };
        for part in self
            .vertex_inputs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .drain()
            .map(|(_, p)| p)
            .chain(
                self.outputs
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .drain()
                    .map(|(_, p)| p),
            )
        {
            if let Some(&Ok(pipeline)) = part.get() {
                destroy_once(pipeline);
            }
        }
        self.vertex_spirv_parts
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        for part in self
            .vertex_shaders
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .drain()
            .map(|(_, p)| p)
            .chain(
                self.fragment_shaders
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .drain()
                    .map(|(_, p)| p),
            )
        {
            if let Some(Ok(pipeline)) = part.get_ready() {
                destroy_once(pipeline);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::{ControlConstants, NULL_PIXEL_SHADER};
    use crate::shader_module::{ModuleRecipe, ShaderCompileStats};
    use frey_gpu::shader::disasm::Stage;

    #[test]
    fn a_shader_parts_time_excludes_its_inline_links() {
        let mut pool = PipelinePool::new();
        let part = Arc::new(ShaderPart::default());
        // Each link runs on the part's worker, so all four intervals must fit
        // into the time from enqueueing the part until its worker exits.
        for _ in 0..3 {
            let stats = pool.stats_handle();
            let ready = part.clone();
            assert!(!part.register_waiter(move || {
                assert_eq!(ready.get_ready(), Some(Ok(vk::Pipeline::null())));
                let began = std::time::Instant::now();
                std::thread::sleep(std::time::Duration::from_millis(4));
                stats.record(began.elapsed().as_nanos() as u64, "link".into());
            }));
        }
        let began = std::time::Instant::now();
        part.ensure_built(&pool, || Ok(vk::Pipeline::null()), "part".into());
        pool.finish();
        let stats = pool.statistics();
        assert_eq!(stats.made, 4);
        assert_eq!(pool.counters(), (stats.made, stats.nanos));
        assert!(u128::from(stats.nanos) <= began.elapsed().as_nanos());
    }

    #[test]
    fn already_built_shader_parts_link_on_a_worker() {
        static PARTS: AtomicUsize = AtomicUsize::new(0);
        // A Vulkan dispatch stub whose handles tell worker builds from the caller's.
        unsafe extern "system" fn create_pipelines(
            _device: vk::Device,
            _cache: vk::PipelineCache,
            count: u32,
            infos: *const vk::GraphicsPipelineCreateInfo<'_>,
            _allocator: *const vk::AllocationCallbacks<'_>,
            pipelines: *mut vk::Pipeline,
        ) -> vk::Result {
            let worker = std::thread::current()
                .name()
                .is_some_and(|name| name.starts_with("frey-pipelines-"));

            for index in 0..count as usize {
                // SAFETY: ash passes count creation infos and result handles.
                let flags = unsafe { (*infos.add(index)).flags };
                if flags.contains(vk::PipelineCreateFlags::LIBRARY_KHR) {
                    if flags != PART_FLAGS {
                        return vk::Result::ERROR_INITIALIZATION_FAILED;
                    }
                    PARTS.fetch_add(1, Ordering::Relaxed);
                }
                let handle = vk::Pipeline::from_raw(if worker { 1 } else { 2 });
                unsafe { pipelines.add(index).write(handle) };
            }
            vk::Result::SUCCESS
        }

        // SAFETY: this test only calls vkCreateGraphicsPipelines with the local stub above.
        let device = unsafe {
            ash::Device::load_with(
                |name| match name.to_bytes() {
                    b"vkCreateGraphicsPipelines" => create_pipelines as *const core::ffi::c_void,
                    _ => std::ptr::null(),
                },
                vk::Device::null(),
            )
        };
        let libraries = Arc::new(Libraries::new(
            device.clone(),
            vk::PipelineLayout::null(),
            vk::PipelineCache::null(),
            false,
            Default::default(),
            None,
            None,
        ));
        let mut pool = PipelinePool::new();
        let topology = vk::PrimitiveTopology::TRIANGLE_LIST;
        let key = PipelineKey {
            vertex: 3,
            pixel: 4,
            blend: [0; crate::renderer::MAX_TARGETS],
            color_mask: 0,
            alpha_to_coverage: false,
            targets: 0,
            cull: 0,
            topology: topology.as_raw(),
            depth: 0,
            formats: [vk::Format::UNDEFINED; crate::renderer::MAX_TARGETS],
            clip_disabled: false,
            samples: 1,
        };
        let module = LazyShaderModule::ready(device, vk::ShaderModule::null(), None, false);
        let vertex =
            libraries.prebuild_vertex_shader(&pool, key.vertex, module.clone(), false, false);
        let pixel = libraries.prebuild_fragment_shader(&pool, key.pixel, module.clone(), false, 1);
        for part in [vertex, pixel] {
            if let Some(job) = part.job.get().and_then(Weak::upgrade) {
                assert_eq!(job.wait().unwrap().as_raw(), 1);
            }
            assert_eq!(part.get_ready(), Some(Ok(vk::Pipeline::from_raw(1))));
        }
        let linked = libraries.link_async(
            &pool,
            key,
            topology,
            module.clone(),
            module,
            false,
            "link".into(),
        );
        assert_eq!(linked.wait().unwrap().as_raw(), 1);
        assert_eq!(PARTS.load(Ordering::Relaxed), 4);
        pool.finish();
        assert_eq!(pool.statistics().made, 3);
        assert_eq!(libraries.stats.lock().unwrap().links, 1);
    }

    #[test]
    fn deferred_modules_translate_on_workers_and_deduplicate_identical_vertex_spirv() {
        static MODULES_ON_WORKERS: AtomicUsize = AtomicUsize::new(0);
        static VERTEX_LIBRARY_CREATES: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn create_shader_module(
            _device: vk::Device,
            info: *const vk::ShaderModuleCreateInfo<'_>,
            _allocator: *const vk::AllocationCallbacks<'_>,
            out: *mut vk::ShaderModule,
        ) -> vk::Result {
            let on_worker = std::thread::current()
                .name()
                .is_some_and(|name| name.starts_with("frey-pipelines-"));
            let code_size = unsafe { (*info).code_size };
            if !on_worker || code_size == 0 {
                return vk::Result::ERROR_INITIALIZATION_FAILED;
            }
            let id = MODULES_ON_WORKERS.fetch_add(1, Ordering::Relaxed) as u64 + 10;
            unsafe { out.write(vk::ShaderModule::from_raw(id)) };
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn create_pipelines(
            _device: vk::Device,
            _cache: vk::PipelineCache,
            count: u32,
            infos: *const vk::GraphicsPipelineCreateInfo<'_>,
            _allocator: *const vk::AllocationCallbacks<'_>,
            pipelines: *mut vk::Pipeline,
        ) -> vk::Result {
            for index in 0..count as usize {
                let info = unsafe { &*infos.add(index) };
                if info.flags.contains(vk::PipelineCreateFlags::LIBRARY_KHR)
                    && info.stage_count == 1
                {
                    let stage = unsafe { (*info.p_stages).stage };
                    if stage == vk::ShaderStageFlags::VERTEX {
                        VERTEX_LIBRARY_CREATES.fetch_add(1, Ordering::Relaxed);
                    }
                }
                unsafe { pipelines.add(index).write(vk::Pipeline::from_raw(77)) };
            }
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn destroy_shader_module(
            _device: vk::Device,
            _module: vk::ShaderModule,
            _allocator: *const vk::AllocationCallbacks<'_>,
        ) {
        }

        unsafe extern "system" fn destroy_pipeline(
            _device: vk::Device,
            _pipeline: vk::Pipeline,
            _allocator: *const vk::AllocationCallbacks<'_>,
        ) {
        }

        let device = unsafe {
            ash::Device::load_with(
                |name| match name.to_bytes() {
                    b"vkCreateShaderModule" => create_shader_module as *const core::ffi::c_void,
                    b"vkCreateGraphicsPipelines" => create_pipelines as *const core::ffi::c_void,
                    b"vkDestroyShaderModule" => destroy_shader_module as *const core::ffi::c_void,
                    b"vkDestroyPipeline" => destroy_pipeline as *const core::ffi::c_void,
                    _ => std::ptr::null(),
                },
                vk::Device::null(),
            )
        };

        let libraries = Arc::new(Libraries::new(
            device.clone(),
            vk::PipelineLayout::null(),
            vk::PipelineCache::null(),
            true,
            Default::default(),
            None,
            None,
        ));
        let mut pool = PipelinePool::new();
        let stats = Arc::new(ShaderCompileStats::default());

        // Two vertex shaders differing only in guest vertex stream binding (`0` vs `3`), which
        // translate to byte-for-byte identical SPIR-V.
        let mut vs_a = [
            0x30052003u32,
            0x00001200,
            0xc4000000,
            0x00001005,
            0x00001200,
            0xc2000000,
            0x00001006,
            0x10071200,
            0x22000000,
            0x30081000,
            (crate::shader::format::K_32_32_32_32_FLOAT << 16) | 0x688,
            8,
            0x00080000,
            (crate::shader::format::K_32_32_32_32_FLOAT << 16) | 0x688,
            (4 << 8) | 8,
            0xc80f8000,
            0x00000000,
            0xc2000000,
            0xc80f803e,
            0x00000000,
            0xc2010100,
            0xc8000000,
            0x00000000,
            0x02000000,
        ];
        vs_a[9] &= !(7 << 27);
        let mut vs_b = vs_a;
        vs_b[9] |= 3 << 20;
        vs_b[13] |= 1 << 30; // mini fetch inherits stream 3

        // The interface the GPU thread would bind each shader with
        let inspected = |words: &[u32], stage| {
            crate::shader::inspect_interface(words, stage, &ControlConstants::default(), 0, 0)
                .expect("inspected")
                .expect("inspectable")
        };
        let make_vs = |key: u64, words: &[u32]| {
            LazyShaderModule::deferred(
                device.clone(),
                ModuleRecipe {
                    key,
                    words: Arc::from(words),
                    stage: Stage::Vertex,
                    interpolants: 0,
                    volumes: 0,
                    cubes: 0,
                    control: ControlConstants::default(),
                    device: Default::default(),
                    dump_spirv: None,
                    keep_vertex_spirv: true,
                    interface: inspected(words, Stage::Vertex),
                },
                stats.clone(),
            )
        };
        let mod_a = make_vs(101, &vs_a);
        let mod_b = make_vs(102, &vs_b);
        let mod_ps = LazyShaderModule::deferred(
            device.clone(),
            ModuleRecipe {
                key: 201,
                words: Arc::from(NULL_PIXEL_SHADER.as_slice()),
                stage: Stage::Pixel,
                interpolants: 0,
                volumes: 0,
                cubes: 0,
                control: ControlConstants::default(),
                device: Default::default(),
                dump_spirv: None,
                keep_vertex_spirv: false,
                interface: inspected(&NULL_PIXEL_SHADER, Stage::Pixel),
            },
            stats.clone(),
        );
        // None translated on the caller thread yet.
        assert!(mod_a.spirv_words().is_none());
        assert!(mod_ps.spirv_words().is_none());

        let part_a = libraries.prebuild_vertex_shader(&pool, 101, mod_a.clone(), true, false);
        let part_b = libraries.prebuild_vertex_shader(&pool, 102, mod_b.clone(), true, false);
        let part_ps = libraries.prebuild_fragment_shader(&pool, 201, mod_ps.clone(), false, 1);

        for part in [&part_a, &part_b, &part_ps] {
            if let Some(job) = part.job.get().and_then(Weak::upgrade) {
                assert_eq!(job.wait().unwrap().as_raw(), 77);
            }
        }
        assert_eq!(MODULES_ON_WORKERS.load(Ordering::Relaxed), 3);
        assert_eq!(VERTEX_LIBRARY_CREATES.load(Ordering::Relaxed), 1);
        assert!(mod_a.spirv_words().unwrap() > 0);
        assert!(stats.snapshot().0 > 0);

        pool.finish();
        libraries.destroy();
        unsafe {
            mod_a.destroy();
            mod_b.destroy();
            mod_ps.destroy();
        }
    }
}
