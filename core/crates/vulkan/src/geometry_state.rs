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
    pub const VGT_MAX_VTX_INDX: u32 = 0x2100;
    pub const VGT_MIN_VTX_INDX: u32 = 0x2101;
    /// RB_COLOR_INFO of render targets 1-3 (Xenos; a2xx has only A225_RB_COLOR_INFO3 at 0x2005)
    pub const RB_COLOR1_INFO: u32 = 0x2003;
    pub const RB_COLOR2_INFO: u32 = 0x2004;
    pub const RB_COLOR3_INFO: u32 = 0x2005;
    /// RB_BLEND_CONTROL of render targets 1-3 (Xenos; not in the a2xx rnndb, which has other
    /// registers there)
    pub const RB_BLEND1_CONTROL: u32 = 0x2209;
    pub const RB_BLEND2_CONTROL: u32 = 0x220A;
    pub const RB_BLEND3_CONTROL: u32 = 0x220B;
    /// SQ_VS_CONST / SQ_PS_CONST (BASE 0-8, SIZE 12-20): the stages' windows into the constants
    pub const SQ_VS_CONST: u32 = 0x2307;
    pub const SQ_PS_CONST: u32 = 0x2308;
    /// RB_COLOR_INFO of render targets 0-3
    pub const COLOR_INFO_REGISTERS: [u32; 4] = [
        RB_COLOR_INFO,
        RB_COLOR1_INFO,
        RB_COLOR2_INFO,
        RB_COLOR3_INFO,
    ];
    /// RB_BLEND_CONTROL of render targets 0-3
    pub const BLEND_REGISTERS: [u32; 4] = [
        RB_BLEND_CONTROL,
        RB_BLEND1_CONTROL,
        RB_BLEND2_CONTROL,
        RB_BLEND3_CONTROL,
    ];
    /// PA_CL_CLIP_CNTL (a2xx rnndb)
    pub const PA_CL_CLIP_CNTL: u32 = 0x2204;
    pub const PA_SU_POLY_OFFSET_FRONT_SCALE: u32 = 0x2380;
    pub const PA_SU_POLY_OFFSET_FRONT_OFFSET: u32 = 0x2381;
    pub const PA_SU_POLY_OFFSET_BACK_SCALE: u32 = 0x2382;
    pub const PA_SU_POLY_OFFSET_BACK_OFFSET: u32 = 0x2383;
    /// PA_SU_POINT_SIZE (a2xx rnndb)
    pub const PA_SU_POINT_SIZE: u32 = 0x2280;
    /// PA_SU_POINT_MINMAX: smallest (bits 0-15) and largest (16-31) point radius, 12.4 fixed
    pub const PA_SU_POINT_MINMAX: u32 = 0x2281;
    /// PA_SU_VTX_CNTL (a2xx rnndb; AMD Radeon R6xx 3D Register Reference Guide, p. 51):
    /// PIX_CENTER bit 0 (1: OpenGL +0.5 pixel centres), ROUND_MODE bits 2:1 (0: truncate,
    /// 1: round, 2: round to even, 3: round to odd), QUANT_MODE bits 5:3 (0: 1/16, 1: 1/8,
    /// 2: 1/4, 3: 1/2, 4: 1, 5: 1/256).
    pub const PA_SU_VTX_CNTL: u32 = 0x2302;
    pub const SQ_CONTEXT_MISC: u32 = 0x2181;
    /// Tiling registers (a2xx): copy destination offset, window offset and scissor
    pub const RB_COPY_DEST_OFFSET: u32 = 0x231C;
    pub const PA_SC_WINDOW_OFFSET: u32 = 0x2080;
    /// RB_STENCILREFMASK and its back-face form: reference 0-7, compare mask 8-15, write mask 16-23
    pub const RB_STENCILREFMASK: u32 = 0x210D;
    pub const RB_STENCILREFMASK_BF: u32 = 0x210C;
    pub const RB_ALPHA_REF: u32 = 0x210E;
    pub const RB_DEPTH_CLEAR: u32 = 0x231D;
    /// RB_BLEND_RED; GREEN, BLUE and ALPHA follow: the constant of the CONSTANT_* blend factors
    /// (Adreno a2xx register database). Fable II fades its shadow-receiving variant of an object
    /// in with CONSTANT_COLOR / ONE_MINUS_CONSTANT_COLOR; with the constant left at 0 only the
    /// depth of near objects was drawn (a brazier's outline without its colour).
    pub const RB_BLEND_RED: u32 = 0x2105;
    /// Tessellator registers, laid out as R600's VGT_OUTPUT_PATH_CNTL, VGT_HOS_CNTL,
    /// VGT_HOS_MAX_TESS_LEVEL and VGT_HOS_MIN_TESS_LEVEL (AMD R6xx register reference; Fable II
    /// sets 1, 2, 15.0, 1.0 for its terrain)
    pub const VGT_HOS_CNTL: u32 = 0x2285;
    pub const VGT_HOS_MAX_TESS_LEVEL: u32 = 0x2286;
    pub const VGT_HOS_MIN_TESS_LEVEL: u32 = 0x2287;
    pub const VGT_MULTI_PRIM_IB_RESET_INDEX: u32 = 0x2103;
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
    /// Triangle patches (`shader::PATCH_TRIANGLE`; Halo: Reach's terrain)
    pub const TRIANGLE_PATCH: u32 = 17;

    /// Whether the draw is tessellated: its indices are patch numbers or edge factors
    pub const fn is_patch(primitive: u32) -> bool {
        matches!(primitive, TRIANGLE_PATCH | QUAD_PATCH)
    }

    /// Edges of a patch: the factors adaptive tessellation reads for each
    pub const fn patch_edges(primitive: u32) -> usize {
        if primitive == TRIANGLE_PATCH {
            3
        } else {
            4
        }
    }
}

pub(crate) const TESS_MODE_MASK: u32 = 3;
/// Adaptive tessellation: the index data are per-edge factors (`primitive::patch_edges`)
pub(crate) const TESS_MODE_ADAPTIVE: u32 = 2;

/// Segments a side at most: level 15.0 (the largest the R6xx reference allows outside
/// discrete mode) is 16, as Fable II's terrain masks hold 16 texels a patch
pub(crate) const MAX_PATCH_SEGMENTS: u32 = 16;
/// PA_SU_SC_MODE_CNTL MULTI_PRIM_IB_ENA and VGT_MULTI_PRIM_IB_RESET_INDX (a2xx rnndb)
pub(crate) const MULTI_PRIM_IB_ENABLE: u32 = 1 << 21;
/// Index source selects
pub(crate) const SOURCE_DMA: u32 = 0;
pub(crate) const SOURCE_IMMEDIATE: u32 = 1;
pub(crate) const SOURCE_AUTO: u32 = 2;
