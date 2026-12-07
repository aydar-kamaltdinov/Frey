// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Register and primitive encodings shared by geometry preparation and draw recording.
//!
//! Sources: the existing Frey encodings, with the AMD R6xx register and a2xx field references
//! retained beside their constants. Invariant: these are guest encodings, independent of
//! Vulkan objects and renderer lifetime; geometry can decode them without a renderer.

/// Registers (freedreno rnndb numbers)
pub(crate) mod reg {
    pub const RB_SURFACE_INFO: u32 = 0x2000;
    pub const RB_COLOR_INFO: u32 = 0x2001;
    pub const PA_SC_SCREEN_SCISSOR_TL: u32 = 0x200E;
    pub const PA_SC_SCREEN_SCISSOR_BR: u32 = 0x200F;
    pub const PA_SC_WINDOW_SCISSOR_TL: u32 = 0x2081;
    pub const PA_SC_WINDOW_SCISSOR_BR: u32 = 0x2082;
    pub const RB_COLOR_MASK: u32 = 0x2104;
    pub const PA_CL_VPORT_XSCALE: u32 = 0x210F;
    /// Added to every vertex index of a draw (DrawPrimitive's start vertex)
    pub const VGT_INDX_OFFSET: u32 = 0x2102;
    pub const RB_DEPTHCONTROL: u32 = 0x2200;
    pub const RB_DEPTH_INFO: u32 = 0x2002;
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

/// Primitive types (pc_di_primtype; 13 = quad list on Xenos)
pub(crate) mod primitive {
    pub const POINT_LIST: u32 = 1;
    pub const LINE_LIST: u32 = 2;
    pub const LINE_STRIP: u32 = 3;
    pub const TRIANGLE_LIST: u32 = 4;
    pub const TRIANGLE_FAN: u32 = 5;
    pub const TRIANGLE_STRIP: u32 = 6;
    pub const RECTANGLE_LIST: u32 = 8;
    pub const QUAD_LIST: u32 = 13;
    /// Quad patches (tessellation, `shader::PATCH_QUAD`; Fable II's terrain shader turns
    /// R0.x into a grid cell and mirrors R0.yz by the corner in R1.x)
    pub const QUAD_PATCH: u32 = 18;
}

/// Tessellator registers, laid out as R600's VGT_OUTPUT_PATH_CNTL, VGT_HOS_CNTL,
/// VGT_HOS_MAX_TESS_LEVEL and VGT_HOS_MIN_TESS_LEVEL (AMD R6xx register reference; Fable II
/// sets 1, 2, 15.0, 1.0 for its terrain)
pub(crate) const VGT_HOS_CNTL: u32 = 0x2285;
pub(crate) const TESS_MODE_MASK: u32 = 3;
/// Adaptive tessellation: the index data are per-edge factors (four a quad patch)
pub(crate) const TESS_MODE_ADAPTIVE: u32 = 2;
pub(crate) const QUAD_PATCH_EDGES: u32 = 4;
pub(crate) const VGT_HOS_MAX_TESS_LEVEL: u32 = 0x2286;

pub(crate) const VGT_HOS_MIN_TESS_LEVEL: u32 = 0x2287;
/// Segments a side at most: level 15.0 (the largest the R6xx reference allows outside
/// discrete mode) is 16, as Fable II's terrain masks hold 16 texels a patch
pub(crate) const MAX_PATCH_SEGMENTS: u32 = 16;
/// PA_SU_SC_MODE_CNTL MULTI_PRIM_IB_ENA and VGT_MULTI_PRIM_IB_RESET_INDX (a2xx rnndb)
pub(crate) const MULTI_PRIM_IB_ENABLE: u32 = 1 << 21;
pub(crate) const VGT_MULTI_PRIM_IB_RESET_INDEX: u32 = 0x2103;
/// Index source selects
pub(crate) const SOURCE_DMA: u32 = 0;
pub(crate) const SOURCE_IMMEDIATE: u32 = 1;
pub(crate) const SOURCE_AUTO: u32 = 2;
