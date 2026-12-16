// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Monolithic graphics pipeline creation for translated, interpreted, and tessellated draws.
//! The renderer selects the variant and the worker builds it from the captured draw state.

use ash::vk;

use super::{
    color_attachments, color_formats, stencil_states, PipelineKey, DEPTH_ENABLE, DEPTH_FORMAT,
    DEPTH_WRITE, STENCIL_ENABLE,
};

/// Makes the graphics pipeline for `key` (any thread: the pipeline threads, `pipeline_pool`)
#[allow(clippy::too_many_arguments)]
pub(super) fn build_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    key: PipelineKey,
    topology: vk::PrimitiveTopology,
    vertex: vk::ShaderModule,
    pixel: vk::ShaderModule,
    depth_clamp: bool,
    eds3: crate::dynamic_state::Eds3Caps,
) -> Result<vk::Pipeline, String> {
    build_pipeline_from(
        device,
        cache,
        layout,
        key,
        topology,
        vertex,
        pixel,
        depth_clamp,
        eds3,
        vk::PipelineCreateFlags::empty(),
        vk::Pipeline::null(),
        None,
        None,
    )
}

/// `build_pipeline` with the interpreter's debug pixel specialization constants
#[allow(clippy::too_many_arguments)]
pub(super) fn build_pipeline_spec(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    key: PipelineKey,
    topology: vk::PrimitiveTopology,
    vertex: vk::ShaderModule,
    pixel: vk::ShaderModule,
    depth_clamp: bool,
    eds3: crate::dynamic_state::Eds3Caps,
    pixel_spec: Option<[u32; 3]>,
) -> Result<vk::Pipeline, String> {
    build_pipeline_from(
        device,
        cache,
        layout,
        key,
        topology,
        vertex,
        pixel,
        depth_clamp,
        eds3,
        vk::PipelineCreateFlags::empty(),
        vk::Pipeline::null(),
        pixel_spec,
        None,
    )
}

/// `build_pipeline` with extra creation flags and a base pipeline (derivatives; measuring)
#[allow(clippy::too_many_arguments)]
pub(super) fn build_pipeline_from(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    key: PipelineKey,
    topology: vk::PrimitiveTopology,
    vertex: vk::ShaderModule,
    pixel: vk::ShaderModule,
    depth_clamp: bool,
    eds3: crate::dynamic_state::Eds3Caps,
    extra: vk::PipelineCreateFlags,
    base: vk::Pipeline,
    pixel_spec: Option<[u32; 3]>,
    tessellation: Option<crate::tessellation::PatchStages>,
) -> Result<vk::Pipeline, String> {
    let mut spec_entries = [vk::SpecializationMapEntry::default(); 3];
    let mut spec_data = [0u8; 12];
    let spec_len = if let Some(ps) = pixel_spec {
        for (i, &val) in ps.iter().enumerate() {
            spec_entries[i] = vk::SpecializationMapEntry::default()
                .constant_id(i as u32)
                .offset(4 * i as u32)
                .size(4);
            spec_data[4 * i..4 * (i + 1)].copy_from_slice(&val.to_le_bytes());
        }
        ps.len()
    } else {
        0
    };
    let spec_info = vk::SpecializationInfo::default()
        .map_entries(&spec_entries[..spec_len])
        .data(&spec_data[..spec_len * 4]);
    let stage = |stage, module| {
        vk::PipelineShaderStageCreateInfo::default()
            .stage(stage)
            .module(module)
            .name(c"main")
    };
    let pixel_stage = stage(vk::ShaderStageFlags::FRAGMENT, pixel).specialization_info(&spec_info);
    // Tessellated patches: the fixed vertex and control stages, the title's vertex shader as
    // the evaluation stage (`crate::tessellation`)
    let (stage_buf, stage_count) = match tessellation {
        Some(fixed) => (
            [
                stage(vk::ShaderStageFlags::VERTEX, fixed.vertex),
                stage(vk::ShaderStageFlags::TESSELLATION_CONTROL, fixed.control),
                stage(vk::ShaderStageFlags::TESSELLATION_EVALUATION, vertex),
                pixel_stage,
            ],
            4,
        ),
        None => (
            [
                stage(vk::ShaderStageFlags::VERTEX, vertex),
                pixel_stage,
                vk::PipelineShaderStageCreateInfo::default(),
                vk::PipelineShaderStageCreateInfo::default(),
            ],
            2,
        ),
    };
    let stages = &stage_buf[..stage_count];
    let tessellation_state = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(crate::tessellation::CONTROL_POINTS);
    let formats = color_formats(&key, eds3.color_slots(key.targets));
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(formats)
        .depth_attachment_format(DEPTH_FORMAT)
        .stencil_attachment_format(DEPTH_FORMAT);
    let depth_enabled = key.depth & DEPTH_ENABLE != 0;
    let (front_stencil, back_stencil) = stencil_states(key.depth);
    let depth_state = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth_enabled)
        .depth_write_enable(depth_enabled && key.depth & DEPTH_WRITE != 0)
        .depth_compare_op(vk::CompareOp::from_raw(((key.depth >> 4) & 7) as i32))
        .stencil_test_enable(key.depth & STENCIL_ENABLE != 0)
        .front(front_stencil)
        .back(back_stencil);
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
        .depth_clamp_enable(key.clip_disabled && depth_clamp)
        .depth_bias_enable(true)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::from_raw(key.samples.max(1)))
        .alpha_to_coverage_enable(key.alpha_to_coverage);
    let attachments = color_attachments(&key, eds3.color_slots(key.targets))?;
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
    let mut dynamic_states = vec![
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::STENCIL_REFERENCE,
        vk::DynamicState::STENCIL_COMPARE_MASK,
        vk::DynamicState::STENCIL_WRITE_MASK,
        vk::DynamicState::DEPTH_BIAS,
        // RB_BLEND_RED..ALPHA, set at the draw (`DrawOp::blend_constants`)
        vk::DynamicState::BLEND_CONSTANTS,
    ];
    if crate::dynamic_state::enabled() {
        dynamic_states.extend(crate::dynamic_state::STATES);
    }
    if eds3.blend {
        dynamic_states.extend(crate::dynamic_state::BLEND_STATES);
    }
    if eds3.alpha_to_coverage {
        dynamic_states.push(vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT);
    }
    if eds3.depth_clamp {
        dynamic_states.push(vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT);
    }
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    // Measuring (env FREY_PIPELINE_NO_OPT=1): pipelines without driver optimization, to see
    // what a quick first tier would cost
    let flags = if no_optimization() {
        vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
    } else {
        vk::PipelineCreateFlags::empty()
    };
    let statistics = EXECUTABLE_STATISTICS.get();
    let flags = if statistics.is_some() {
        flags | vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
    } else {
        flags
    };
    let info = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags | extra)
        .base_pipeline_handle(base)
        .base_pipeline_index(-1)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .depth_stencil_state(&depth_state)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    let info = if tessellation.is_some() {
        info.tessellation_state(&tessellation_state)
    } else {
        info
    };
    // SAFETY: a pipeline from validated modules and our layout; the cache synchronizes
    // itself (no EXTERNALLY_SYNCHRONIZED flag)
    let made = unsafe { crate::pipeline_pool::create_graphics_pipeline(device, cache, info) };
    if let (Some(loader), Ok(pipeline)) = (statistics, &made) {
        log_executables(loader, *pipeline, &key);
    }
    made
}

/// Measuring (env FREY_EXECUTABLE_STATISTICS=1): the driver's executables of every whole
/// pipeline (its programs: vertex, pixel and any it adds, such as a binning pass) with their
/// statistics, to see what the driver compiles for one pipeline. Set once by the renderer.
pub(crate) static EXECUTABLE_STATISTICS: std::sync::OnceLock<
    ash::khr::pipeline_executable_properties::Device,
> = std::sync::OnceLock::new();

fn log_executables(
    loader: &ash::khr::pipeline_executable_properties::Device,
    pipeline: vk::Pipeline,
    key: &PipelineKey,
) {
    // SAFETY: the pipeline was just made with CAPTURE_STATISTICS and is not destroyed
    let properties = unsafe {
        loader
            .get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(pipeline))
    }
    .unwrap_or_default();
    let mut line = format!(
        "pipeline executables {:016x}/{:016x}: {}",
        key.vertex,
        key.pixel,
        properties.len()
    );
    for (index, executable) in properties.iter().enumerate() {
        let info = vk::PipelineExecutableInfoKHR::default()
            .pipeline(pipeline)
            .executable_index(index as u32);
        // SAFETY: as above, `index` below the executable count
        let statistics =
            unsafe { loader.get_pipeline_executable_statistics(&info) }.unwrap_or_default();
        let name = executable
            .name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        line.push_str(&format!(" | {name} [{:?}]", executable.stages));
        for statistic in &statistics {
            let statistic_name = statistic
                .name_as_c_str()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            line.push_str(&format!(
                " {statistic_name}={}",
                crate::pipeline_library::statistic_value(statistic)
            ));
        }
    }
    eprintln!("{line}");
}

/// Measuring (env FREY_PIPELINE_NO_OPT=1): `build_pipeline` asks the driver not to optimize
fn no_optimization() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_once!("FREY_PIPELINE_NO_OPT").is_some())
}
