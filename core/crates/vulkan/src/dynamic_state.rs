// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Rasterizer state set by commands at each draw instead of being part of the pipeline:
//! culling, front face, the exact topology (the pipeline keeps its class), depth test / write /
//! compare and stencil test / operations (Vulkan 1.3 core dynamic state), plus dynamic color
//! blend enable, blend equations, and color write masks when `VK_EXT_extended_dynamic_state3`
//! is supported (`Device::dynamic_blend`).
//!
//! Pipelines that differed only by these were each made again by the driver: two variants of
//! one shader pair queued together compiled in parallel at almost full cost (161 and 192 ms on
//! Adreno 830, GoW start.rec), the shared pipeline cache helping only a later one. Now one
//! pipeline serves them all. Env FREY_STATIC_RASTER=1 keeps the state in the pipeline, to
//! compare.

use ash::vk;

use crate::renderer::{
    blend_factor, blend_operation, stencil_states, DEPTH_ENABLE, DEPTH_WRITE, MAX_TARGETS,
    STENCIL_ENABLE,
};

/// The state of one draw, as the pipeline key held it: PA_SU_SC_MODE_CNTL bits 0-2 (cull,
/// face), RB_DEPTHCONTROL's depth and stencil fields, the Vulkan topology
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Raster {
    pub cull: u32,
    pub depth: u32,
    pub topology: i32,
}

/// Which `VK_EXT_extended_dynamic_state3` dynamic states are enabled on this device.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Eds3Caps {
    /// Dynamic color blend enable, blend equations, and color write masks.
    pub blend: bool,
    /// Dynamic `alphaToCoverageEnable` (avoids duplicate fragment shaders and pipelines).
    pub alpha_to_coverage: bool,
    /// Dynamic `depthClampEnable` (avoids duplicate vertex shaders and pipelines).
    pub depth_clamp: bool,
    /// `VK_EXT_dynamic_rendering_unused_attachments` (a rendering capability, carried with
    /// these because the same code makes pipelines and records their state): every pipeline
    /// and pass has `MAX_TARGETS` colour slots, a pipeline's slots past its own targets
    /// `VK_FORMAT_UNDEFINED` (writes to them discarded), so a draw writing some of an open
    /// pass's targets stays in that pass instead of ending it (`color_slots`)
    pub unused_attachments: bool,
}

impl Eds3Caps {
    pub(crate) fn any(self) -> bool {
        self.blend || self.alpha_to_coverage || self.depth_clamp
    }

    /// Colour attachment slots of a pipeline or pass with `targets` targets: all
    /// `MAX_TARGETS` with unused attachments, else exactly its targets
    pub(crate) fn color_slots(self, targets: u32) -> usize {
        if self.unused_attachments {
            MAX_TARGETS
        } else {
            targets as usize
        }
    }
}

/// Per-draw color blend and write-mask state set dynamically via
/// `VK_EXT_extended_dynamic_state3` when supported (`Device::eds3.blend`).
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Blend {
    pub blend: [u32; MAX_TARGETS],
    pub color_mask: u32,
    pub targets: u32,
}

/// Whether the state is set dynamically (default) or kept in the pipeline (FREY_STATIC_RASTER=1)
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_STATIC_RASTER").is_none_or(|v| v != "1"))
}

/// The topology a pipeline is made with: one per class (dynamic topology stays in its class
/// without VK_EXT_extended_dynamic_state3's unrestricted property)
pub(crate) fn topology_class(topology: vk::PrimitiveTopology) -> vk::PrimitiveTopology {
    match topology {
        vk::PrimitiveTopology::POINT_LIST => vk::PrimitiveTopology::POINT_LIST,
        vk::PrimitiveTopology::LINE_LIST | vk::PrimitiveTopology::LINE_STRIP => {
            vk::PrimitiveTopology::LINE_LIST
        }
        vk::PrimitiveTopology::TRIANGLE_LIST
        | vk::PrimitiveTopology::TRIANGLE_STRIP
        | vk::PrimitiveTopology::TRIANGLE_FAN => vk::PrimitiveTopology::TRIANGLE_LIST,
        other => other,
    }
}

/// The dynamic states pipelines are made with
pub(crate) const STATES: [vk::DynamicState; 8] = [
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
];

/// Additional dynamic states enabled when `VK_EXT_extended_dynamic_state3` supports dynamic
/// color blend enable, blend equations, and color write masks (`Device::dynamic_blend`).
pub(crate) const BLEND_STATES: [vk::DynamicState; 3] = [
    vk::DynamicState::COLOR_BLEND_ENABLE_EXT,
    vk::DynamicState::COLOR_BLEND_EQUATION_EXT,
    vk::DynamicState::COLOR_WRITE_MASK_EXT,
];

pub(crate) fn cull_mode(cull: u32) -> vk::CullModeFlags {
    match cull & 3 {
        1 => vk::CullModeFlags::FRONT,
        2 => vk::CullModeFlags::BACK,
        3 => vk::CullModeFlags::FRONT_AND_BACK,
        _ => vk::CullModeFlags::NONE,
    }
}

/// PA_SU_SC_MODE_CNTL.FACE: 1 = clockwise front (D3D) — y flips with the viewport
pub(crate) fn front_face(cull: u32) -> vk::FrontFace {
    if cull & 4 != 0 {
        vk::FrontFace::CLOCKWISE
    } else {
        vk::FrontFace::COUNTER_CLOCKWISE
    }
}

/// Records the draw's state into `command` (a pipeline made with `STATES` is bound)
pub(crate) fn record(device: &ash::Device, command: vk::CommandBuffer, raster: &Raster) {
    let depth_enabled = raster.depth & DEPTH_ENABLE != 0;
    let (front, back) = stencil_states(raster.depth);
    // SAFETY: core Vulkan 1.3 dynamic state on a command buffer being recorded
    unsafe {
        device.cmd_set_cull_mode(command, cull_mode(raster.cull));
        device.cmd_set_front_face(command, front_face(raster.cull));
        device
            .cmd_set_primitive_topology(command, vk::PrimitiveTopology::from_raw(raster.topology));
        device.cmd_set_depth_test_enable(command, depth_enabled);
        device
            .cmd_set_depth_write_enable(command, depth_enabled && raster.depth & DEPTH_WRITE != 0);
        device.cmd_set_depth_compare_op(
            command,
            vk::CompareOp::from_raw(((raster.depth >> 4) & 7) as i32),
        );
        device.cmd_set_stencil_test_enable(command, raster.depth & STENCIL_ENABLE != 0);
        for (faces, state) in [
            (vk::StencilFaceFlags::FRONT, front),
            (vk::StencilFaceFlags::BACK, back),
        ] {
            device.cmd_set_stencil_op(
                command,
                faces,
                state.fail_op,
                state.pass_op,
                state.depth_fail_op,
                state.compare_op,
            );
        }
    }
}

/// Decodes one Xenos `RB_BLENDCONTROL` register into a Vulkan `ColorBlendEquationEXT`.
fn decode_blend_equation(blend: u32) -> Result<vk::ColorBlendEquationEXT, String> {
    if blend == 0 {
        return Ok(vk::ColorBlendEquationEXT::default()
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ZERO)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
            .alpha_blend_op(vk::BlendOp::ADD));
    }
    Ok(vk::ColorBlendEquationEXT::default()
        .src_color_blend_factor(blend_factor(blend & 0x1F)?)
        .color_blend_op(blend_operation((blend >> 5) & 0x7)?)
        .dst_color_blend_factor(blend_factor((blend >> 8) & 0x1F)?)
        .src_alpha_blend_factor(blend_factor((blend >> 16) & 0x1F)?)
        .alpha_blend_op(blend_operation((blend >> 21) & 0x7)?)
        .dst_alpha_blend_factor(blend_factor((blend >> 24) & 0x1F)?))
}

/// Records dynamic color blend enable, blend equations, and color write masks via
/// `VK_EXT_extended_dynamic_state3` (a pipeline made with `BLEND_STATES` is bound).
pub(crate) fn record_blend(
    eds3: &ash::ext::extended_dynamic_state3::Device,
    command: vk::CommandBuffer,
    state: &Blend,
) {
    let count = (state.targets as usize).min(MAX_TARGETS);
    if count == 0 {
        return;
    }
    let mut enables = [vk::FALSE; MAX_TARGETS];
    let mut equations = [vk::ColorBlendEquationEXT::default(); MAX_TARGETS];
    let mut masks = [vk::ColorComponentFlags::empty(); MAX_TARGETS];
    for target in 0..count {
        let blend = state.blend[target];
        masks[target] = vk::ColorComponentFlags::from_raw((state.color_mask >> (4 * target)) & 0xF);
        if blend != 0 {
            match decode_blend_equation(blend) {
                Ok(eq) => {
                    enables[target] = vk::TRUE;
                    equations[target] = eq;
                }
                Err(_) => {
                    enables[target] = vk::FALSE;
                    equations[target] = decode_blend_equation(0).expect("identity blend");
                }
            }
        } else {
            enables[target] = vk::FALSE;
            equations[target] = decode_blend_equation(0).expect("identity blend");
        }
    }
    // SAFETY: VK_EXT_extended_dynamic_state3 commands on a command buffer being recorded;
    // the bound pipeline was created with BLEND_STATES enabled.
    unsafe {
        eds3.cmd_set_color_blend_enable(command, 0, &enables[..count]);
        eds3.cmd_set_color_blend_equation(command, 0, &equations[..count]);
        eds3.cmd_set_color_write_mask(command, 0, &masks[..count]);
    }
}

/// Records dynamic `alphaToCoverageEnable` via `VK_EXT_extended_dynamic_state3`.
pub(crate) fn record_alpha_to_coverage(
    eds3: &ash::ext::extended_dynamic_state3::Device,
    command: vk::CommandBuffer,
    enabled: bool,
) {
    // SAFETY: VK_EXT_extended_dynamic_state3 command on a command buffer being recorded;
    // the bound pipeline was created with ALPHA_TO_COVERAGE_ENABLE_EXT dynamic.
    unsafe {
        eds3.cmd_set_alpha_to_coverage_enable(command, enabled);
    }
}

/// Records dynamic `depthClampEnable` via `VK_EXT_extended_dynamic_state3`.
pub(crate) fn record_depth_clamp(
    eds3: &ash::ext::extended_dynamic_state3::Device,
    command: vk::CommandBuffer,
    enabled: bool,
) {
    // SAFETY: VK_EXT_extended_dynamic_state3 command on a command buffer being recorded;
    // the bound pipeline was created with DEPTH_CLAMP_ENABLE_EXT dynamic.
    unsafe {
        eds3.cmd_set_depth_clamp_enable(command, enabled);
    }
}
