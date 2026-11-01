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

/// The renderer's maps use the fast hasher (looked up on every draw)
type HashMap<K, V> = frey_gpu::fast_hash::FastMap<K, V>;
use std::hash::{Hash, Hasher};

use ash::vk;
use frey_gpu::bus::GpuBus;
use frey_gpu::renderer::{Draw, Renderer};
use frey_gpu::shader::disasm::Stage;
use frey_gpu::texture::FetchConstant;

use crate::context::{barrier, image_barrier, layers, Buffer, Context, Image};
use crate::shader::{self, Translated};
use crate::vertex_cache;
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

/// Render targets a draw can write (pixel shader exports 0-3)
const MAX_TARGETS: usize = 4;
/// RB_COLOR_INFO of render targets 0-3 (1-3 follow RB_DEPTH_INFO: NFS MW's bloom writes its
/// second target at the EDRAM tile there while RB_COLOR_MASK enables it)
/// SQ_VS_CONST / SQ_PS_CONST (BASE 0-8, SIZE 12-20): the stages' windows into the constants
const SQ_VS_CONST: u32 = 0x2307;
const SQ_PS_CONST: u32 = 0x2308;
const COLOR_INFO_REGISTERS: [u32; MAX_TARGETS] = [0x2001, 0x2003, 0x2004, 0x2005];
/// RB_BLENDCONTROL of render targets 0-3
const BLEND_REGISTERS: [u32; MAX_TARGETS] = [0x2201, 0x2209, 0x220A, 0x220B];

/// The image format of an RB_COLOR_INFO colour format: 8:8:8:8 (1, its gamma variant, is
/// treated as it) and 16:16:16:16 float (7)
/// Render target formats (RB_COLOR_INFO): 8:8:8:8 (0, 1 gamma), 2:10:10:10 (2, 10),
/// 2:10:10:10 float (3, 12: Gears of War's HDR scene; 10-bit floats kept as 16-bit ones),
/// 16:16 and 16:16:16:16 fixed (4, 5: kept as 16-bit floats, their -32..32 range fits),
/// 16:16 and 16:16:16:16 float (6, 7), 32 and 32:32 float (14, 15)
fn color_format(format: u32) -> Option<vk::Format> {
    match format {
        0 | 1 => Some(vk::Format::R8G8B8A8_UNORM),
        // 2:10:10:10 in all its views (one image, `format_class`); the integer views clamp
        // their outputs to 0..1 (`ControlConstants::unorm_targets`)
        2 | 3 | 5 | 7 | 10 | 12 => Some(vk::Format::R16G16B16A16_SFLOAT),
        4 | 6 => Some(vk::Format::R16G16_SFLOAT),
        14 => Some(vk::Format::R32_SFLOAT),
        15 => Some(vk::Format::R32G32_SFLOAT),
        _ => None,
    }
}

/// One image for the formats that are views of the same EDRAM data: 2:10:10:10 (2), its float
/// form (3), and the views 10 and 12. Gears of War draws its scene as 3 and resolves the same
/// place as 10 and 12; Fable II draws its title background as 2, the letters over it as 10 and
/// resolves 2. Apart, the resolves read never-drawn images. Likewise 8:8:8:8 (0) and its gamma
/// variant (1, kept as the same image format): Forza Horizon 2 draws its intro movie as 1 and
/// resolves the place as 0.
fn format_class(format: u32) -> u32 {
    match format {
        1 => 0,
        2 | 10 | 12 => 3,
        other => other,
    }
}

/// RB_SURFACE_INFO MSAA field of 2x surfaces, and where the console's resolved depth sample
/// lies from the pixel centre there (`folded_transform`)
const MSAA_2X_SAMPLES: u32 = 1;
const MSAA_2X_SAMPLE: (f32, f32) = (-0.25, 0.25);
const MSAA_4X_SAMPLES: u32 = 2;

/// The stencil state of front and back faces from RB_DEPTHCONTROL (`STENCIL_FIELDS`):
/// without BACKFACE_ENABLE the back faces take the front's; reference and masks are dynamic
fn stencil_states(control: u32) -> (vk::StencilOpState, vk::StencilOpState) {
    let state = |shift: u32| {
        let field = |offset: u32| ((control >> (shift + offset)) & 7) as i32;
        vk::StencilOpState::default()
            .compare_op(vk::CompareOp::from_raw(field(0)))
            .fail_op(vk::StencilOp::from_raw(field(3)))
            .pass_op(vk::StencilOp::from_raw(field(6)))
            .depth_fail_op(vk::StencilOp::from_raw(field(9)))
    };
    let front = state(8);
    let back = if control & STENCIL_BACKFACE != 0 { state(20) } else { front };
    (front, back)
}

/// A resolve's colour scale: RB_COPY_DEST_INFO bits 16-21 are a signed exponent bias, the
/// colour times 2^bias. Gears of War resolves its HDR scene with -3 and multiplies by 8 when
/// drawing it back (unscaled, its scene came out 8 times as bright as on the reference
/// emulator); it leaves alpha as it is, so the bias is taken to scale RGB only
fn resolve_scale(info: u32) -> f32 {
    let bias = (((info >> 16) & 0x3F) as i32) << 26 >> 26;
    2f32.powi(bias)
}

/// Linear volume slices start on a 32-row boundary, independently of their logical height.
/// Measured in the title's linear 16³ colour LUT: pitch 64 texels, slice starts 0x2000 bytes
/// apart, with 16 rows of texels followed by 16 padding rows. The 32³ LUT is unchanged.
const LINEAR_VOLUME_SLICE_ROWS: u32 = 32;

fn texture_slice_rows(height: u32, depth: u32) -> u32 {
    if depth > 1 { height.next_multiple_of(LINEAR_VOLUME_SLICE_ROWS) } else { height }
}

/// Source bytes through the last logical row of the final slice; its trailing padding is
/// not read. `texture_volume` bounds the result before allocating or reading guest memory.
fn linear_volume_bytes(pitch: u32, height: u32, depth: u32) -> u64 {
    let rows = u64::from(texture_slice_rows(height, depth)) * u64::from(depth.saturating_sub(1))
        + u64::from(height);
    rows * u64::from(pitch) * 4
}

/// Endian-converted RGBA8 volume memory, compacted for the host's tightly packed image.
fn linear_volume_texels(source: &[u8], size: [u32; 3], pitch: u32, select: [u32; 4]) -> Vec<u8> {
    let [width, height, depth] = size;
    let slice_rows = texture_slice_rows(height, depth);
    let mut texels = Vec::with_capacity((width * height * depth * 4) as usize);
    for z in 0..depth {
        for y in 0..height {
            for x in 0..width {
                let at = (((z * slice_rows + y) * pitch + x) * 4) as usize;
                let data = &source[at..at + 4];
                // X is the least significant byte after endian conversion, as for 2D RGBA8.
                for &which in &select {
                    texels.push(match which {
                        0..=3 => data[which as usize],
                        4 => 0,
                        _ => 0xFF,
                    });
                }
            }
        }
    }
    texels
}

#[cfg(test)]
mod linear_volume_tests {
    use super::*;

    #[test]
    fn a_small_volume_skips_slice_padding_and_reads_its_last_slice() {
        let mut source = vec![0xEE; linear_volume_bytes(64, 16, 16) as usize];
        // A synthetic identity LUT: padding cannot masquerade as any valid sample.
        for z in 0..16usize {
            for y in 0..16usize {
                for x in 0..16usize {
                    let at = ((z * 32 + y) * 64 + x) * 4;
                    source[at..at + 4].copy_from_slice(&[2, (x * 17) as u8, (y * 17) as u8, (z * 17) as u8]);
                }
            }
        }
        let texels = linear_volume_texels(&source, [16, 16, 16], 64, [1, 2, 3, 0]);
        for z in 0..16usize {
            for y in 0..16usize {
                for x in 0..16usize {
                    let at = ((z * 16 + y) * 16 + x) * 4;
                    assert_eq!(&texels[at..at + 4], &[(x * 17) as u8, (y * 17) as u8, (z * 17) as u8, 2]);
                }
            }
        }
        assert_eq!(&texels[texels.len() - 4..], &[255, 255, 255, 2]);
    }

    #[test]
    fn full_height_and_single_slice_volumes_keep_their_layout() {
        assert_eq!(texture_slice_rows(32, 32), 32);
        assert_eq!(linear_volume_bytes(32, 32, 32), 32 * 32 * 32 * 4);
        assert_eq!(texture_slice_rows(1, 1), 1);
        assert_eq!(linear_volume_bytes(1, 1, 1), 4);
        assert_eq!(linear_volume_texels(&[1, 2, 3, 4], [1, 1, 1], 1, [0, 1, 2, 3]), [1, 2, 3, 4]);
    }
}

/// The output image format of a resolve's RB_COPY_DEST_INFO format: 8:8:8:8 (6) and
/// 16:16:16:16 float (32, sampled later as that texture format)
fn resolve_format(format: u32) -> Option<vk::Format> {
    match format {
        FORMAT_8_8_8_8 => Some(vk::Format::R8G8B8A8_UNORM),
        FORMAT_16_16_16_16_FLOAT => Some(vk::Format::R16G16B16A16_SFLOAT),
        // 16:16:16:16 fixed kept as 16-bit floats like the render targets of the format (their
        // -32..32 range fits); sampled as they are
        FORMAT_16_16_16_16 => Some(vk::Format::R16G16B16A16_SFLOAT),
        // 2:10:10:10 (Gears of War); 16:16 kept as floats, sampled as they are
        FORMAT_2_10_10_10 => Some(vk::Format::A2B10G10R10_UNORM_PACK32),
        FORMAT_16_16 => Some(vk::Format::R16G16_SFLOAT),
        // 32-bit float (Fable II's luminance chain), sampled as that texture format
        FORMAT_32_FLOAT => Some(vk::Format::R32_SFLOAT),
        // 8-bit (Fable II's loading screen): sampled as (r, 0, 0, 1), not yet with the value
        // in every component as memory textures of the format are
        FORMAT_8 => Some(vk::Format::R8_UNORM),
        // 1:5:5:5 (Fable II's 256×256 mip chain), kept as 8:8:8:8: sampled from the image
        FORMAT_1_5_5_5 => Some(vk::Format::R8G8B8A8_UNORM),
        _ => None,
    }
}

/// Bytes of a texel of resolve destination format `format` in memory (the output image may
/// hold it wider: 1:5:5:5 is kept as 8:8:8:8)
fn resolve_texel_bytes(format: u32) -> u32 {
    match format {
        FORMAT_16_16_16_16_FLOAT | FORMAT_16_16_16_16 => 8,
        FORMAT_8 => 1,
        FORMAT_1_5_5_5 => 2,
        _ => 4,
    }
}

/// Fetch constant sign field (2 bits a channel, X lowest): 3 = gamma on X, Y and Z
const GAMMA_RGB_MASK: u32 = 0x3F;
const GAMMA_RGB: u32 = 0x3F;

/// Shader bool and loop constant registers
const BOOL_CONSTANTS: u32 = 0x4900;
const LOOP_CONSTANTS: u32 = 0x4908;

/// Texture format 16:16:16:16 float
const FORMAT_16_16_16_16_FLOAT: u32 = 32;
/// Texture formats 2:10:10:10 and 16:16
const FORMAT_2_10_10_10: u32 = 7;
const FORMAT_16_16: u32 = 25;
/// 16:16:16:16 fixed: Forza Horizon 2 resolves its 320×180 float bloom targets into it
const FORMAT_16_16_16_16: u32 = 26;
/// Texture format 32 float
const FORMAT_32_FLOAT: u32 = 36;
/// 32:32 and 32:32:32:32 float (memory export elements)
const FORMAT_32_32_FLOAT_EXPORT: u32 = 37;
const FORMAT_32_32_32_32_FLOAT_EXPORT: u32 = 38;
/// Texture format 16 (one 16-bit channel: Fable II's terrain heights)
const FORMAT_16: u32 = 24;
/// Texture format 8:8 (two channels)
const FORMAT_8_8: u32 = 10;
/// Texture format 1:5:5:5 (Fable II's in-level textures)
const FORMAT_1_5_5_5: u32 = 3;
/// Texture format 16:16:16:16 "expand": taken as four half floats (assumption; Fable II's
/// 64×1 tables)
const FORMAT_16_16_16_16_EXPAND: u32 = 29;

/// PA_CL_CLIP_CNTL and its CLIP_DISABLE bit (a2xx rnndb)
const PA_CL_CLIP_CNTL: u32 = 0x2204;
const CLIP_DISABLE: u32 = 1 << 16;

/// PA_SU_SC_MODE_CNTL POLY_OFFSET_FRONT_ENABLE / BACK_ENABLE and PA_SU_POLY_OFFSET_FRONT_SCALE,
/// FRONT_OFFSET, BACK_SCALE, BACK_OFFSET (a2xx rnndb)
const POLY_OFFSET_FRONT_ENABLE: u32 = 1 << 11;
const POLY_OFFSET_BACK_ENABLE: u32 = 1 << 12;
const PA_SU_POLY_OFFSET_FRONT_SCALE: u32 = 0x2380;
const PA_SU_POLY_OFFSET_FRONT_OFFSET: u32 = 0x2381;
const PA_SU_POLY_OFFSET_BACK_SCALE: u32 = 0x2382;
const PA_SU_POLY_OFFSET_BACK_OFFSET: u32 = 0x2383;
/// PA_SU_POINT_SIZE (a2xx rnndb)
const PA_SU_POINT_SIZE: u32 = 0x2280;

/// PA_SU_VTX_CNTL (a2xx rnndb) and its PIX_CENTER bit (1: OpenGL's half-pixel centres)
const PA_SU_VTX_CNTL: u32 = 0x2302;
const PIX_CENTER_OPENGL: u32 = 1;

/// RB_MODECONTROL EDRAM modes
const MODE_COLOR_DEPTH: u32 = 4;
/// Depth (and stencil) only: color writes off (NFS MW lays down the car's depth this way
/// before drawing it without depth writes)
const MODE_DEPTH_ONLY: u32 = 5;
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
    /// Quad patches (tessellation, `shader::PATCH_QUAD`; Fable II's terrain shader turns
    /// R0.x into a grid cell and mirrors R0.yz by the corner in R1.x)
    pub const QUAD_PATCH: u32 = 18;
}
/// Tessellator registers, laid out as R600's VGT_OUTPUT_PATH_CNTL, VGT_HOS_CNTL,
/// VGT_HOS_MAX_TESS_LEVEL and VGT_HOS_MIN_TESS_LEVEL (AMD R6xx register reference; Fable II
/// sets 1, 2, 15.0, 1.0 for its terrain)
const VGT_HOS_CNTL: u32 = 0x2285;
const TESS_MODE_MASK: u32 = 3;
/// Adaptive tessellation: the index data are per-edge factors (four a quad patch)
const TESS_MODE_ADAPTIVE: u32 = 2;
const QUAD_PATCH_EDGES: u32 = 4;
const VGT_HOS_MAX_TESS_LEVEL: u32 = 0x2286;
/// EDRAM: 2048 tiles of 5120 bytes, 80 × 16 samples of 32 bits (40 × 16 of 64 bits); with
/// 2x MSAA a tile is 8 pixel rows tall, with 4x also half as wide (Xenos EDRAM layout, the
/// bases in RB_COLOR_INFO / RB_DEPTH_INFO counting tiles)
const EDRAM_TILES: u32 = 2048;
const EDRAM_TILE_SAMPLES_WIDE: u32 = 80;
const EDRAM_TILE_SAMPLES_TALL: u32 = 16;
const VGT_HOS_MIN_TESS_LEVEL: u32 = 0x2287;
/// Segments a side at most: level 15.0 (the largest the R6xx reference allows outside
/// discrete mode) is 16, as Fable II's terrain masks hold 16 texels a patch
const MAX_PATCH_SEGMENTS: u32 = 16;
/// PA_SU_SC_MODE_CNTL MULTI_PRIM_IB_ENA and VGT_MULTI_PRIM_IB_RESET_INDX (a2xx rnndb)
const MULTI_PRIM_IB_ENABLE: u32 = 1 << 21;
const VGT_MULTI_PRIM_IB_RESET_INDEX: u32 = 0x2103;
/// Index source selects
const SOURCE_DMA: u32 = 0;
const SOURCE_IMMEDIATE: u32 = 1;
const SOURCE_AUTO: u32 = 2;
/// Endian swap modes of fetch constants and copies
const ENDIAN_NONE: u32 = 0;
const ENDIAN_8_IN_16: u32 = 1;
const ENDIAN_8_IN_32: u32 = 2;
use frey_gpu::texture::{FORMAT_8, FORMAT_8_8_8_8};
/// FMT_24_8 (a2xx_sq_surfaceformat): depth 24, stencil 8
const FORMAT_24_8: u32 = 22;
/// Tiling registers (a2xx): copy destination offset, window offset and scissor
const RB_COPY_DEST_OFFSET: u32 = 0x231C;
const PA_SC_WINDOW_OFFSET: u32 = 0x2080;
const PA_SC_WINDOW_SCISSOR_TL: u32 = 0x2081;
const PA_SC_WINDOW_SCISSOR_BR: u32 = 0x2082;
/// Depth buffers: 24-bit depth and 8-bit stencil on the console (D32 holds the depth exactly)
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
/// The depth buffers' aspects (views, barriers, clears); copies take the depth alone
const DEPTH_STENCIL: vk::ImageAspectFlags =
    vk::ImageAspectFlags::from_raw(vk::ImageAspectFlags::DEPTH.as_raw() | vk::ImageAspectFlags::STENCIL.as_raw());
/// Depth buffers as attachments (and for clears)
const DEPTH_LAYOUT: vk::ImageLayout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
/// RB_DEPTHCONTROL stencil fields (a2xx rnndb): STENCIL_ENABLE bit 0, BACKFACE_ENABLE bit 7,
/// then 3-bit fields STENCILFUNC 8, STENCILFAIL 11, STENCILZPASS 14, STENCILZFAIL 17 and their
/// back-face forms 20, 23, 26, 29. Functions and operations are in Vulkan's order
const STENCIL_ENABLE: u32 = 1 << 0;
const STENCIL_BACKFACE: u32 = 1 << 7;
const STENCIL_FIELDS: u32 = STENCIL_ENABLE | 0xFFFF_FF80;
/// RB_STENCILREFMASK and its back-face form: reference 0-7, compare mask 8-15, write mask 16-23
const RB_STENCILREFMASK: u32 = 0x210D;
const RB_STENCILREFMASK_BF: u32 = 0x210C;
/// RB_DEPTHCONTROL: Z_ENABLE, Z_WRITE_ENABLE (ZFUNC in bits 4-6, Vulkan's CompareOp order)
const DEPTH_ENABLE: u32 = 1 << 1;
const DEPTH_WRITE: u32 = 1 << 2;
/// RB_DEPTH_INFO format 1: E4M20 floating-point depth, rather than UNORM24.
const DEPTH_FLOAT: u32 = 1 << 16;
/// RB_COPY_CONTROL bit 9 clears depth (inferred from NFS MW: set with the colour clear, bit
/// 8, on the 3D scene's band resolves only); RB_DEPTH_CLEAR holds the value
const COPY_CONTROL_DEPTH_CLEAR: u32 = 1 << 9;
/// RB_COLORCONTROL alpha test: function (adreno_compare_func) and enable; RB_ALPHA_REF
const ALPHA_FUNCTION_MASK: u32 = 0x7;
const ALPHA_FUNCTION_ALWAYS: u32 = 7;
const ALPHA_TEST_ENABLE: u32 = 1 << 3;
const RB_ALPHA_REF: u32 = 0x210E;
/// RB_COPY_CONTROL source 4: the depth buffer
const COPY_SOURCE_DEPTH: u32 = 4;
const RB_DEPTH_CLEAR: u32 = 0x231D;
/// PA_SC_WINDOW_SCISSOR_TL bit 31: the scissor ignores the window offset
const SCISSOR_WINDOW_OFFSET_DISABLE: u32 = 1 << 31;
/// PA_SU_SC_MODE_CNTL: the window offset applies to vertices
const VTX_WINDOW_OFFSET_ENABLE: u32 = 1 << 16;

/// 32-bit words in one 32×32 tile of a tiled surface
const TILE_WORDS: u32 = frey_gpu::tiling::TILE * frey_gpu::tiling::TILE;

/// PA_SC_WINDOW_OFFSET: x (bits 0-14) and y (bits 16-30), signed 15-bit
fn window_offset(value: u32) -> (i32, i32) {
    let field = |v: u32| ((v & 0x7FFF) << 17) as i32 >> 17;
    (field(value), field(value >> 16))
}

/// PA_SC_WINDOW_SCISSOR_TL/BR: x (bits 0-14), y (bits 16-30)
fn scissor_point(value: u32) -> (u32, u32) {
    (value & 0x7FFF, (value >> 16) & 0x7FFF)
}

/// A copy-mode rectangle is rasterized against the window scissor, like other draws.
/// In a tiled pass the other bands' rectangles lie outside that scissor: neither their
/// copy nor their clear executes. The destination moves by the amount clipped off its left
/// and top, so clipping does not stretch or relocate a partial copy.
fn clipped_resolve_rect(
    bounds: [i32; 4],
    scissor: [u32; 2],
    window: u32,
    mode: u32,
    pitch: u32,
) -> (vk::Rect2D, [u32; 2]) {
    let window = window_offset(window);
    let vertex_window = if mode & VTX_WINDOW_OFFSET_ENABLE != 0 {
        window
    } else {
        (0, 0)
    };
    let scissor_window = if scissor[0] & SCISSOR_WINDOW_OFFSET_DISABLE == 0 {
        window
    } else {
        (0, 0)
    };
    let (tl, br) = (scissor_point(scissor[0]), scissor_point(scissor[1]));
    let left = (tl.0 as i32 + scissor_window.0).clamp(0, pitch as i32);
    let top = (tl.1 as i32 + scissor_window.1).clamp(0, TARGET_HEIGHT as i32);
    let right = (br.0 as i32 + scissor_window.0).clamp(0, pitch as i32);
    let bottom = (br.1 as i32 + scissor_window.1).clamp(0, TARGET_HEIGHT as i32);
    let x = (bounds[0] + vertex_window.0)
        .max(left)
        .clamp(0, pitch as i32);
    let y = (bounds[1] + vertex_window.1)
        .max(top)
        .clamp(0, TARGET_HEIGHT as i32);
    let end_x = (bounds[2] + vertex_window.0).min(right).max(x);
    let end_y = (bounds[3] + vertex_window.1).min(bottom).max(y);
    (
        vk::Rect2D {
            offset: vk::Offset2D { x, y },
            extent: vk::Extent2D {
                width: (end_x - x) as u32,
                height: (end_y - y) as u32,
            },
        },
        [(x - left) as u32, (y - top) as u32],
    )
}

/// Uploads of at least this many texels are listed in the report
const LARGE_TEXTURE_TEXELS: u32 = 512 * 512;
/// A cube fetch constant whose faces are square (sampled as a cube; others as 2D)
fn is_square_cube(words: &[u32; 6]) -> bool {
    let fetch = FetchConstant::decode(words);
    fetch.width == fetch.height
}

/// Cube faces start at this alignment in memory (assumed)
const CUBE_FACE_ALIGNMENT: u32 = 4096;
/// SQ_TEX_5 DIMENSION: 1D, 3D, cube
const TEXTURE_DIMENSION_1D: u32 = 0;
const TEXTURE_DIMENSION_3D: u32 = 2;
const TEXTURE_DIMENSION_CUBE: u32 = 3;
/// Render targets are this tall at most (EDRAM holds 1280×720 at 32 bpp with MSAA 2x)
const TARGET_HEIGHT: u32 = 2048;
const TEXTURE_SLOTS: u32 = 16;
/// Upload memory per submission
const UPLOAD_BYTES: u64 = 64 << 20;
/// Vertex buffers up to this many words are cached whole (`upload_vertex_words`)
const CACHE_WHOLE_WORDS: u32 = 1 << 20;


#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    vertex: u64,
    pixel: u64,
    /// Per render target (`MAX_TARGETS`): RB_BLENDCONTROL0-3, 0 = no blending
    blend: [u32; MAX_TARGETS],
    /// RB_COLOR_MASK: 4 bits per render target
    color_mask: u32,
    /// Render targets bound (1-4)
    targets: u32,
    cull: u32,
    topology: i32,
    /// RB_DEPTHCONTROL Z_ENABLE, Z_WRITE_ENABLE and ZFUNC (bits 1-2, 4-6)
    depth: u32,
    /// The bound targets' RB_COLOR_INFO formats (`color_format`)
    formats: [u32; MAX_TARGETS],
    /// PA_CL_CLIP_CNTL CLIP_DISABLE: no clipping, depth clamped instead (screen-space clears
    /// at a depth just below 0 were clipped away whole)
    clip_disabled: bool,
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
    /// Changes with every write of its contents (`VulkanRenderer::resolved_writes`): what was
    /// copied from it is current while this is
    version: u64,
}

/// A resolve output's top-left part at a texture's size (`cropped_texture`)
struct Cropped {
    image: Image,
    layout: vk::ImageLayout,
    /// The source's version (`Resolved::version`) when it was last copied (the resolve count
    /// before: any resolve anywhere made every crop copy again at its next use)
    copied: u64,
}

/// A cube image whose faces are copied from resolve outputs (`resolved_cube`)
struct ResolvedCube {
    image: Image,
    /// One 2D view per face: the faces are drawn into (`copy`)
    faces: [vk::ImageView; crate::context::CUBE_FACES as usize],
    /// The faces' versions (`Resolved::version`) when they were last copied in
    copied: [u64; crate::context::CUBE_FACES as usize],
}

/// What a draw wrote into the constant block (`VulkanRenderer::last_constants`)
struct LastConstants {
    submission: u64,
    offset: u64,
    test: [u32; 4],
    vertex: Vec<u32>,
    pixel: Vec<u32>,
}

/// A texture uploaded from guest memory
struct Texture {
    image: Image,
    /// The fetch constant words it was made from (address, size, format)
    words: [u32; 3],
    bytes: u32,
    /// Its memory's write count when copied (`GpuBus::range_version`); None: the bus has
    /// none, `take_dirty` says
    version: Option<u32>,
}

/// Per-submission resources freed after the GPU is done
/// A resolve output being copied back to guest memory: the game's CPU reads small ones (NFS
/// MW's 64×64 luminance image sets its exposure)
struct Writeback {
    buffer: crate::context::Buffer,
    address: u32,
    width: u32,
    height: u32,
    /// RB_COPY_DEST_INFO endian swap (as fetch constants: 0-3)
    endian: u32,
    tiled: bool,
    /// Bytes a texel: 4 (8:8:8:8) or 8 (16:16:16:16 float)
    texel_bytes: u32,
}

/// Debugging switches from the environment, read once (they were read on every draw)
struct DebugEnv {
    log_draw_state: bool,
    skip_t0_width: Option<String>,
    log_three_texture_draw: bool,
    raster: Option<String>,
    dump_draw: Option<String>,
    skip_texture: Option<String>,
    no_pass_batch: bool,
    log_resolves: bool,
    /// FREY_LOG_SAMPLES: occlusion counts written (stderr)
    log_samples: bool,
    /// The old way, for comparison (env FREY_SAMPLE_WAIT): an empty ring waits for the GPU
    /// whenever sample counts are pending
    sample_wait: bool,
    /// FREY_LOG_PATCHES (Some("all"): every factor), FREY_PATCH bits, FREY_NO_MEMEXPORT,
    /// FREY_LOG_MEMEXPORT_RANGES, FREY_LOG_MEMEXPORT, FREY_LOG_UNKNOWN_PRIMITIVES,
    /// FREY_WRITEBACK_MAX: read once (each draw or resolve read the environment before)
    log_patches: Option<String>,
    patch: Option<u32>,
    no_memexport: bool,
    log_memexport_ranges: bool,
    log_memexport: bool,
    log_unknown_primitives: bool,
    writeback_max: Option<u32>,
    /// FREY_LOG_FRAME_DRAWS: the frame whose draws are listed (stderr)
    frame_draws: Option<u64>,
    /// FREY_PIXEL_HISTORY=x,y[,frame]: every draw that changes that pixel of its colour target
    /// 0 (target coordinates, frame of the replay or run; all frames without it)
    pixel_history: Option<(u32, u32, Option<u64>)>,
    /// FREY_DUMP_AFTER_DRAW=<draw>[+<draw>...],<dir>: the colour and depth targets right after
    /// those draws (numbers as the pixel history prints them) as PPM images
    dump_after_draw: Option<(Vec<u64>, String)>,
    /// FREY_OUTPUT_STATS=<frame>[+<frame>...]: at the end of those frames, each resolve output's
    /// per-channel range, mean and NaN/infinity counts (stderr)
    output_stats: Vec<u64>,
}

/// `FREY_DUMP_TEXTURES=<dir>[,<hex address>|,f<format>]`: whether a texture at `address` of
/// `format` is dumped (texture addresses differ between runs; a format catches them anyway)
fn dump_wanted(spec: &str, address: u32, format: u32) -> bool {
    match spec.split_once(',') {
        None => true,
        Some((_, filter)) => match filter.strip_prefix('f') {
            Some(wanted) => wanted.parse() == Ok(format),
            None => u32::from_str_radix(filter, 16) == Ok(address),
        },
    }
}

/// Texture dumps written so far (`FREY_DUMP_TEXTURES` file numbers)
static DUMPED_TEXTURES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn debug() -> &'static DebugEnv {
    static DEBUG: std::sync::OnceLock<DebugEnv> = std::sync::OnceLock::new();
    DEBUG.get_or_init(|| {
        let text = |name: &str| std::env::var(name).ok();
        DebugEnv {
            log_draw_state: text("FREY_LOG_DRAW_STATE").is_some(),
            skip_t0_width: text("FREY_SKIP_T0_WIDTH"),
            log_three_texture_draw: text("FREY_LOG_THREE_TEXTURE_DRAW").is_some(),
            raster: text("FREY_DEBUG_RASTER"),
            dump_draw: text("FREY_DUMP_DRAW"),
            skip_texture: text("FREY_SKIP_TEXTURE"),
            no_pass_batch: text("FREY_NO_PASS_BATCH").is_some(),
            log_resolves: text("FREY_LOG_RESOLVES").is_some(),
            log_samples: text("FREY_LOG_SAMPLES").is_some(),
            sample_wait: text("FREY_SAMPLE_WAIT").is_some(),
            log_patches: text("FREY_LOG_PATCHES"),
            patch: text("FREY_PATCH").and_then(|t| t.parse().ok()),
            no_memexport: text("FREY_NO_MEMEXPORT").is_some(),
            log_memexport_ranges: text("FREY_LOG_MEMEXPORT_RANGES").is_some(),
            log_memexport: text("FREY_LOG_MEMEXPORT").is_some(),
            log_unknown_primitives: text("FREY_LOG_UNKNOWN_PRIMITIVES").is_some(),
            writeback_max: text("FREY_WRITEBACK_MAX").and_then(|t| t.parse().ok()),
            frame_draws: text("FREY_LOG_FRAME_DRAWS").and_then(|t| t.parse().ok()),
            dump_after_draw: text("FREY_DUMP_AFTER_DRAW").and_then(|t| {
                let (draws, dir) = t.split_once(',')?;
                Some((draws.split('+').filter_map(|d| d.trim().parse().ok()).collect(), dir.to_string()))
            }),
            output_stats: text("FREY_OUTPUT_STATS")
                .map(|t| t.split('+').filter_map(|f| f.trim().parse().ok()).collect())
                .unwrap_or_default(),
            pixel_history: text("FREY_PIXEL_HISTORY").and_then(|t| {
                let mut parts = t.split(',').map(|p| p.trim().parse::<u64>().ok());
                let (x, y) = (parts.next()??, parts.next()??);
                Some((x as u32, y as u32, parts.next().flatten()))
            }),
        }
    })
}

/// Mip levels to make for a 2D texture: SQ_TEX_4 MIP_MAX_LEVEL + 1 when SQ_TEX_3 MIP_FILTER
/// samples them (not 2, base map), at most down to 1×1
fn mip_levels(words: &[u32; 6], width: u32, height: u32) -> u32 {
    let filter = (words[3] >> 23) & 3;
    let last = (words[4] >> 6) & 0xF;
    let possible = 32 - width.max(height).max(1).leading_zeros();
    if filter == 2 {
        1
    } else {
        (last + 1).min(possible).max(1)
    }
}

/// SQ_TEX_5 PACKED_MIPS: levels of 16 texels and less share one tile (the mip tail)
const PACKED_MIPS: u32 = 1 << 11;

/// Where a tiled texture's base level lies in its tile when it is part of the packed mip tail
/// (texels): square bases of 16 and less with more levels stored (SQ_TEX_4 MIP_MAX_LEVEL)
/// start the tail, at (16, 0); the smaller levels follow at (8, 0), (4, 0)... Seen on real
/// data: Gears of War's 8×8 DXT1 mask that shows its Lancer's parts (read at the tile's
/// corner, half the rifle was killed: see-through when aiming) and Beyond Good & Evil HD's
/// 8×8 and 16×16 8:8:8:8 textures. Non-square bases are not known yet (`packed_tail_unknown`)
fn packed_base_offset(words: &[u32; 6], width: u32, height: u32) -> Option<(u32, u32)> {
    const TAIL_BASE: (u32, u32) = (16, 0);
    (in_packed_tail(words, width, height) && width == height && width > 1).then_some(TAIL_BASE)
}

/// Whether a tiled texture's base level is part of its packed mip tail
fn in_packed_tail(words: &[u32; 6], width: u32, height: u32) -> bool {
    let tiled = words[0] >> 31 != 0;
    let stored_levels = (words[4] >> 6) & 0xF;
    tiled && words[5] & PACKED_MIPS != 0 && stored_levels > 0 && width.max(height) <= 16
}

/// A base level in the packed mip tail whose place `packed_base_offset` does not know
fn packed_tail_unknown(words: &[u32; 6], width: u32, height: u32) -> bool {
    in_packed_tail(words, width, height) && packed_base_offset(words, width, height).is_none()
}

/// Transfer buffers kept for reuse at most
const BUFFER_POOL_LIMIT: usize = 32;

/// Occlusion queries per submission (ZPASS_DONE events between them; more flush)
const SAMPLE_QUERIES: u32 = 1024;

/// Submissions in flight at most: recording the next one waits for the oldest beyond this
const FRAMES_IN_FLIGHT: usize = 3;

/// What a submission needs while it is recorded and executed; reused once it finished
struct Slot {
    upload: Buffer,
    /// Its own command pool and command buffer, reset as a whole when the slot is reused:
    /// Adreno's driver keeps a pool's memory over vkResetCommandPool, while freeing, or
    /// resetting single command buffers, unmaps it (and vkCmdCopyImage maps it again)
    command_pool: vk::CommandPool,
    command: vk::CommandBuffer,
    descriptor_pool: vk::DescriptorPool,
    /// Descriptor sets made from the pool, by the texture views they hold (the buffers are
    /// the slot's upload buffer: constants at a dynamic offset, vertices whole)
    sets: HashMap<[(vk::ImageView, vk::Sampler); TEXTURE_SLOTS as usize], vk::DescriptorSet>,
    /// Descriptor sets of copies by drawing (`copy`), by the source view
    copy_sets: HashMap<vk::ImageView, vk::DescriptorSet>,
    /// Set 0 (`VulkanRenderer::buffer_set`), once made in this use of the slot
    buffer_set: Option<vk::DescriptorSet>,
    /// Host-visible copy of the front buffer when the submission ends a frame
    present: Option<Buffer>,
    /// Occlusion queries of ZPASS_DONE events (`sample_count`): one between each two events,
    /// how many ended in this recording, whether one is open, and the events with the number
    /// of queries ended before each (address, ended)
    query_pool: vk::QueryPool,
    queries_ended: u32,
    query_open: bool,
    sample_events: Vec<(u32, u32)>,
    /// Each ended query's samples per pixel on the console (the EDRAM surface's MSAA mode
    /// when it ended): our targets have one sample a pixel
    query_scales: Vec<u32>,
}

/// A submitted command buffer and what it holds until its fence signals
struct Flight {
    fence: vk::Fence,
    slot: Slot,
    garbage: Garbage,
    writebacks: Vec<Writeback>,
    /// The front buffer copied into `slot.present` (width, height, image format)
    presenting: Option<(u32, u32, vk::Format)>,
    /// The swapchain acquire semaphore its blit waited on (`present`), reusable once retired
    acquired: Option<vk::Semaphore>,
}

/// What a translated shader was made for (`VulkanRenderer::shader`)
struct ShaderIdentity {
    words_hash: u64,
    /// Stage and interpolants
    variant: u64,
    /// Volume and cube texture masks
    kinds: (u32, u32),
    /// Patch mode, float10 and unorm targets
    flags: [u32; 3],
    /// The values of the bool and loop constants the control flow reads, in their order
    control: Vec<u32>,
}

/// `reserve`'s error while a draw is prepared and the upload buffer was submitted
const RESTART_DRAW: &str = "upload buffer submitted while the draw was prepared: prepared again";

/// Resolves up to this many texels are written back to guest memory
const WRITEBACK_MAX_TEXELS: u32 = 64 * 64;

#[derive(Default)]
struct Garbage {
    images: Vec<Image>,
    buffers: Vec<crate::context::Buffer>,
}

/// A RenderDoc capture in progress (`request_capture`): asked for, then the frame after the
/// next frame end is captured whole.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Capture {
    Idle,
    Asked,
    Capturing,
}

pub struct VulkanRenderer {
    context: Context,
    renderdoc: Option<crate::renderdoc::RenderDoc>,
    capture: Capture,
    /// Set 1: the textures (`shader::TEXTURE_SET`)
    set_layout: vk::DescriptorSetLayout,
    /// Set 0: the constant block (dynamic offset) and the vertices: bound at almost every draw,
    /// so kept small — Adreno copies a whole set into the command stream at each bind
    buffer_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    sampler: vk::Sampler,
    /// Copies between images by drawing (`copy`)
    copier: crate::copy::CopyPipeline,
    /// The display gamma pass before the window blit (`gamma`), its ramp image (the change count
    /// and table kind it holds) and output image
    gamma_pass: crate::gamma::GammaPipeline,
    ramp_image: Option<(Image, u64, frey_gpu::display::LutKind)>,
    graded: Option<Image>,
    /// Depth and stencil written over an 8:8:8:8 colour target, read as its colour
    depth_color: crate::depth_color::DepthColorPipeline,
    /// Per depth target: views of its depth and of its stencil alone (sampled by `depth_color`)
    depth_views: HashMap<(u32, u32), [vk::ImageView; 2]>,
    shaders: HashMap<u64, Result<Shader, String>>,
    /// The full state each `shaders` key was translated for: a key whose state differs is a
    /// collision of the folded hash and probes on (loop constants once folded to one key)
    shader_identity: HashMap<u64, ShaderIdentity>,
    /// Frames into the window through a swapchain (`present`), the window change count seen,
    /// and the swapchain image the next submission blits into
    presenter: Option<crate::present::Presenter>,
    window_changes: u64,
    present_pending: Option<crate::present::Pending>,
    /// The driver's pipeline cache, kept on disk between runs (`pipeline_cache`)
    pipeline_cache: crate::pipeline_cache::PipelineCache,
    /// What a GPU wait is for (report: wait time by reason; "slot reuse" outside `finish_for`)
    wait_reason: &'static str,
    wait_by_reason: HashMap<&'static str, u64>,
    /// Host time creating pipelines: total and longest, nanoseconds (report)
    pipeline_nanos: (u64, u64),
    /// Host time translating shaders and making their modules: total and longest (report)
    shader_nanos: (u64, u64),
    /// A draw's uploads are being made (`reserve` asks for a restart rather than flush
    /// under them), and whether it asked
    preparing_draw: bool,
    restart_draw: bool,
    /// Draws prepared again after the upload buffer filled (report)
    draws_restarted: u64,
    /// Scratch: the control constant values of the shader being looked up
    shader_control_values: Vec<u32>,
    /// Per shader (its words' hash): the bool constants and loop ids its control flow reads
    control_used: HashMap<u64, (Vec<u32>, Vec<u32>)>,
    /// This draw's bool and loop constants (`control_constants`)
    control: shader::ControlConstants,
    pipelines: HashMap<PipelineKey, vk::Pipeline>,
    targets: HashMap<TargetKey, Target>,
    resolved: HashMap<u32, Resolved>,
    /// Packed depth/stencil bits alongside numeric R32 depth resolves. Titles may sample the
    /// same memory as D24/FS8 (numeric depth) or RGBA8 (bytes decoded by their own shader).
    packed_depth: HashMap<u32, Resolved>,
    /// Resolve outputs sampled as smaller textures: (address, width, height) → the copy
    cropped: HashMap<(u32, u32, u32, bool), Cropped>,
    /// Resolve outputs of the other kind (colour 8:8:8:8 / depth R32F) last made at an
    /// address the current one replaced: games alternate colour and depth resolves into the
    /// same memory, and making the image again each time allocated memory every frame
    parked: HashMap<(u32, vk::Format), Resolved>,
    /// Per resolve output address: the bytes watched there and their memory's write count
    /// (`GpuBus::range_version`) after the resolve and its own writeback. A different count
    /// later means the CPU wrote the memory (a title reusing it for a streamed texture once a
    /// level loaded): the output is stale and the texture comes from memory (`resolve_overwritten`)
    resolve_memory: HashMap<u32, (u32, Option<u32>)>,
    /// Cube maps whose six faces were resolved (an environment map rendered each frame):
    /// the cube image at the first face's address and the resolve count when its faces were
    /// last copied in
    resolved_cubes: HashMap<u32, ResolvedCube>,
    /// The rendering pass left open across draws to the same colour and depth targets
    /// (target, depth base): tiled GPUs load and store attachments per pass
    /// The open rendering pass: render targets (the first always bound) and depth base
    pass: Option<([Option<TargetKey>; MAX_TARGETS], u32)>,
    /// The open pass's render area height
    pass_height: u32,
    /// Per pass (targets and depth base): the lowest row its draws' scissors have reached,
    /// the render area's height (rows below are never drawn: Fable II's scene fills 576 of
    /// the 2048 an EDRAM target spans, and a tiled GPU loads and stores every row of the area)
    pass_heights: HashMap<([Option<TargetKey>; MAX_TARGETS], u32), u32>,
    /// Passes begun by render area height (report)
    area_heights: std::collections::BTreeMap<u32, u64>,
    /// The size and format of the front buffer copied in the current submission (into
    /// `slot.present`)
    presenting: Option<(u32, u32, vk::Format)>,
    /// The newest front buffer whose submission finished: buffer, width, height, format
    shown: Option<(Buffer, u32, u32, vk::Format)>,
    /// Whether the display gamma ramp changes the picture (`ramp_changes_picture`), for its
    /// change count and table kind
    ramp_cache: Option<(u64, frey_gpu::display::LutKind, bool)>,
    /// Submissions the GPU may still be executing, oldest first
    in_flight: std::collections::VecDeque<Flight>,
    /// Resources of finished submissions, and fences, ready for reuse
    spare_slots: Vec<Slot>,
    spare_fences: Vec<vk::Fence>,
    /// Host-visible transfer buffers of finished submissions (depth resolves, write-backs)
    buffer_pool: Vec<Buffer>,
    /// Samplers by fetch constant addressing, filters and border (`sampler`)
    samplers: HashMap<u32, vk::Sampler>,
    /// Debugging (env FREY_SKIP_SHADER, comma-separated hash prefixes as in shader dump
    /// names): draws using one of these vertex or pixel shaders are skipped
    skip_shaders: Vec<String>,
    /// The draw being made is EDRAM depth-only (`MODE_DEPTH_ONLY`)
    depth_only: bool,
    /// Time waiting for the GPU at submissions: total and longest (µs)
    gpu_wait_micros: (u64, u64),
    /// Depth buffers in EDRAM by (base tile, pitch); every draw renders with one
    depth_targets: HashMap<(u32, u32), Target>,
    /// Uploaded textures by (address, fetch swizzle, fetch words 0-2): the swizzle is applied
    /// at upload; views of one address with other sizes or formats stay side by side
    textures: HashMap<(u32, u32, [u32; 3]), Texture>,
    /// The write count of the texture memory being copied (`watch_texture`), for a texture
    /// made from it now
    watched_version: Option<u32>,
    /// Texture uploads by reason (new, constant changed, memory written) for the report
    upload_reasons: [u64; 3],
    /// Open command buffer of the current submission
    command: vk::CommandBuffer,
    /// Resources of the submission being recorded
    slot: Slot,
    upload_used: u64,
    garbage: Garbage,
    /// Write-backs recorded in the current command buffer, and ones whose copy has finished
    writebacks_recorded: Vec<Writeback>,
    writebacks_ready: Vec<Writeback>,
    /// Memory-export record regions drawn but not yet read (`collect_exports`)
    exports_pending: Vec<(usize, usize)>,
    /// Records read, to be written into memory (`settle_exports`)
    exports_ready: Vec<Vec<u8>>,
    /// GPU waits for memory exports (report)
    export_waits: u64,
    /// The last value `pixel_history_sample` printed per target
    pixel_history_last: HashMap<TargetKey, String>,
    /// ZPASS_DONE events seen: queries run from then on (`sample_count`)
    counting_samples: bool,
    /// Frames ended
    frames: u64,
    /// Vertex shaders whose positions `check_positions` looked at
    positions_checked: frey_gpu::fast_hash::FastMap<u64, ()>,
    /// Samples a pixel of the surface when the open query ends (`Slot::query_scales`)
    query_scale: u32,
    /// Samples counted by finished submissions, and counts waiting to be written to memory
    samples_total: u64,
    sample_writes: Vec<(u32, u32)>,
    /// Debugging (env FREY_SAMPLE_DELAY=<frames>): counts held back that many frames (latency
    /// test), with the frame they became ready in
    delayed_samples: std::collections::VecDeque<(u64, u32, u32)>,
    /// A placeholder texture for unbound slots
    blank: Image,
    /// A 1x1 black cube: what a cube fetch samples when its address holds a resolve output
    /// but not six faces of one (a 2D view there breaks the shader's cube image type)
    blank_cube: Image,
    pub draws: u64,
    /// The constant block the last draw uploaded (submission, offset, contents): a draw with
    /// the same constants uses it again, and with the same descriptor set too it needs no
    /// new binding (Adreno copies the whole set into the command stream at every bind)
    last_constants: Option<LastConstants>,
    /// The descriptor set and constants offset bound last in the open command buffer
    last_binding: Option<(u64, vk::DescriptorSet, u32)>,
    /// The texture set bound last in the open command buffer
    last_textures: Option<(u64, vk::DescriptorSet)>,
    /// Draws that reused the previous constants, and that skipped binding
    constants_reused: u64,
    binds_skipped: u64,
    /// Vertex buffer words copied for draws
    vertex_words_copied: u64,
    /// Draws that bound a vertex buffer copy made earlier (`vertex_cache`)
    vertex_copies_reused: u64,
    /// Copies of guest vertex buffers kept across submissions (Fable II's meshes share big
    /// buffers: every draw copied one from index 0 again, ~140 MB a frame), and their buffer
    vertex_cache: vertex_cache::VertexCache,
    vertex_cache_buffer: Buffer,
    /// Debugging (`FREY_PS_TRACE`): the pixel shader trace (`shader::BINDING_TRACE`), printed
    /// when the renderer is dropped
    trace_buffer: Buffer,
    /// Submissions retired (in order): those numbered below are done
    retired: u64,
    /// Index lists reused by `draw_color` (the indices; raw words read for them)
    index_list: Vec<u32>,
    index_words: Vec<u32>,
    /// Resolve output images made (colour, depth): a steady count shows outputs made again
    /// every frame
    outputs_made: [u64; 2],
    pub resolves: u64,
    /// Writes of resolve outputs, numbering their versions (`Resolved::version`)
    resolved_writes: u64,
    /// Resolve outputs dropped because the CPU wrote their memory (`resolve_overwritten`)
    overwritten_outputs: u64,
    /// Rendering passes begun for draws and for copies by drawing, ZPASS_DONE events (report)
    passes_begun: [u64; 2],
    sample_events: u64,
    /// Submissions by the source line that asked for them
    flush_sites: HashMap<u32, u64>,
    /// `FREY_DUMP_TEXTURES`: uploaded textures written as raw RGBA (`write_dump`)
    texture_dump: Option<String>,
    /// Draw descriptions for `FREY_RENDER_LOG` (count left, lines)
    log_left: usize,
    pub log: Vec<String>,
    pub submissions: u64,
    /// Things not applied or only approximated (texture fields, skipped draws, ...), by
    /// description: how many times
    ignored_fetch: std::collections::BTreeMap<String, u64>,
    /// Draws by render target format (`ignored_fetch` in the report: 1 is treated as 0)
    target_formats: [u64; 16],
}

impl VulkanRenderer {
    pub fn new() -> Result<Self, String> {
        let context = Context::new().map_err(|e| format!("vulkan: {e:?}"))?;
        let device = context.vk();
        let copier = crate::copy::CopyPipeline::new(device)
            .map_err(|e| format!("copy pipeline: {e:?}"))?;
        let gamma_pass = crate::gamma::GammaPipeline::new(device)
            .map_err(|e| format!("gamma pipeline: {e:?}"))?;
        let depth_color = crate::depth_color::DepthColorPipeline::new(device)
            .map_err(|e| format!("depth colour pipeline: {e:?}"))?;
        // SAFETY: object creation with valid infos; destroyed in Drop
        unsafe {
            let mut bindings = vec![
                vk::DescriptorSetLayoutBinding::default()
                    .binding(shader::BINDING_CONSTANTS)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(shader::BINDING_VERTICES)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(shader::BINDING_VERTEX_CACHE)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(shader::BINDING_TRACE)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX),
            ];
            let buffer_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| e.to_string())?;
            bindings.clear();
            for slot in 0..TEXTURE_SLOTS {
                bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(shader::BINDING_FIRST_TEXTURE + slot)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        // Vertex shaders fetch textures too (`shader::VERTEX_TEXTURE_FIRST`)
                        .stage_flags(
                            vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX,
                        ),
                );
            }
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let set_layouts = [buffer_layout, set_layout];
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
            let slot = Self::make_slot(&context)?;
            let blank = context
                .image(
                    1,
                    1,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageAspectFlags::COLOR,
                )
                .map_err(|e| e.to_string())?;
            let blank_cube = context
                .image_cube(
                    1,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                )
                .map_err(|e| e.to_string())?;
            let renderdoc = crate::renderdoc::RenderDoc::find(context.device.instance.handle());
            let pipeline_cache = crate::pipeline_cache::PipelineCache::new(&context.device);
            let vertex_cache_buffer = context
                .buffer(u64::from(vertex_cache::WORDS) * 4, vk::BufferUsageFlags::STORAGE_BUFFER, true)
                .map_err(|e| e.to_string())?;
            // Host-visible, zeroed: word 0 counts the records' words
            let trace_bytes = if std::env::var("FREY_PS_TRACE").is_ok() || std::env::var("FREY_VS_TRACE").is_ok() { shader::TRACE_WORDS * 4 } else { 64 };
            let trace_buffer = context
                .readback_buffer(u64::from(trace_bytes), vk::BufferUsageFlags::STORAGE_BUFFER)
                .map_err(|e| e.to_string())?;
            if let Some(mapped) = trace_buffer.mapped {
                // The mapping covers the buffer
                std::ptr::write_bytes(mapped, 0, trace_bytes as usize);
            }
            let mut renderer = Self {
                pipeline_cache,
                presenter: None,
                window_changes: u64::MAX,
                present_pending: None,
                pipeline_nanos: (0, 0),
                wait_reason: "slot reuse",
                wait_by_reason: HashMap::default(),
                shader_nanos: (0, 0),
                context,
                renderdoc,
                capture: Capture::Idle,
                set_layout,
                buffer_layout,
                pipeline_layout,
                sampler,
                copier,
                gamma_pass,
                ramp_image: None,
                graded: None,
                depth_color,
                depth_views: HashMap::default(),
                shaders: HashMap::default(),
                shader_identity: HashMap::default(),
                preparing_draw: false,
                restart_draw: false,
                draws_restarted: 0,
                shader_control_values: Vec::new(),
                control_used: HashMap::default(),
                control: Default::default(),
                pipelines: HashMap::default(),
                targets: HashMap::default(),
                resolved: HashMap::default(),
                packed_depth: HashMap::default(),
                cropped: HashMap::default(),
                parked: HashMap::default(),
                resolve_memory: HashMap::default(),
                resolved_cubes: HashMap::default(),
                textures: HashMap::default(),
                watched_version: None,
                depth_targets: HashMap::default(),
                pass: None,
            pass_height: 0,
            pass_heights: HashMap::default(),
            area_heights: std::collections::BTreeMap::new(),
                gpu_wait_micros: (0, 0),
                depth_only: false,
                skip_shaders: std::env::var("FREY_SKIP_SHADER")
                    .map(|text| text.split(',').map(str::to_string).collect())
                    .unwrap_or_default(),
                presenting: None,
                shown: None,
                ramp_cache: None,
                in_flight: Default::default(),
                spare_slots: Vec::new(),
                spare_fences: Vec::new(),
                buffer_pool: Vec::new(),
                samplers: HashMap::default(),
                upload_reasons: [0; 3],
                command: vk::CommandBuffer::null(),
                slot,
                upload_used: 0,
                garbage: Garbage::default(),
                writebacks_recorded: Vec::new(),
                writebacks_ready: Vec::new(),
                exports_pending: Vec::new(),
                exports_ready: Vec::new(),
                export_waits: 0,
                pixel_history_last: HashMap::default(),
                counting_samples: false,
                frames: 0,
                positions_checked: Default::default(),
                query_scale: 1,
                samples_total: 0,
                sample_writes: Vec::new(),
                delayed_samples: Default::default(),
                blank,
                draws: 0,
                last_constants: None,
                last_binding: None,
                last_textures: None,
                constants_reused: 0,
                binds_skipped: 0,
                vertex_words_copied: 0,
                vertex_copies_reused: 0,
                vertex_cache: vertex_cache::VertexCache::new(),
                vertex_cache_buffer,
                trace_buffer,
                retired: 0,
                index_list: Vec::new(),
                index_words: Vec::new(),
                outputs_made: [0; 2],
                resolves: 0,
                resolved_writes: 0,
                overwritten_outputs: 0,
                passes_begun: [0; 2],
                sample_events: 0,
                flush_sites: HashMap::default(),
                log_left: std::env::var("FREY_RENDER_LOG")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0),
                log: Vec::new(),
                ignored_fetch: Default::default(),
                target_formats: [0; 16],
                texture_dump: std::env::var("FREY_DUMP_TEXTURES").ok(),
                submissions: 0,
                blank_cube,
            };
            renderer.begin()?;
            let command = renderer.command;
            let color = vk::ImageAspectFlags::COLOR;
            for blank in [renderer.blank.image, renderer.blank_cube.image] {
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
            }
            Ok(renderer)
        }
    }

    pub fn device_name(&self) -> &str {
        &self.context.device.name
    }

    fn begin(&mut self) -> Result<(), String> {
        let device = self.context.vk();
        // SAFETY: the slot's command buffer, initial (new, or its pool reset at retire)
        unsafe {
            self.command = self.slot.command;
            device
                .begin_command_buffer(
                    self.command,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| e.to_string())?;
            device.cmd_reset_query_pool(self.command, self.slot.query_pool, 0, SAMPLE_QUERIES);
        }
        self.slot.queries_ended = 0;
        self.slot.sample_events.clear();
        self.slot.query_scales.clear();
        Ok(())
    }

    /// Opens the next occlusion query, inside the open rendering pass: a query lives within
    /// one pass (Vulkan: one begun in a pass ends in it), so each pass while samples are
    /// counted has its own and `end_pass` closes it. Counts between two ZPASS_DONE events sum
    /// their queries. (Queries spanned passes before, so every event ended the pass: a pass
    /// begun again per event, 8 % of the GPU thread in vkCmdBeginRendering in an NFS race.)
    fn open_query(&mut self) {
        let flags = if self.context.device.precise_occlusion {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        // SAFETY: a reset query of this recording's pool, none open
        unsafe {
            self.context.vk().cmd_begin_query(
                self.command,
                self.slot.query_pool,
                self.slot.queries_ended,
                flags,
            )
        };
        self.slot.query_open = true;
    }

    /// Closes the open occlusion query, if any (in the pass it was opened in)
    fn close_query(&mut self) {
        if self.slot.query_open {
            // SAFETY: the query opened by `open_query`
            unsafe {
                self.context.vk().cmd_end_query(
                    self.command,
                    self.slot.query_pool,
                    self.slot.queries_ended,
                )
            };
            self.slot.queries_ended += 1;
            self.slot.query_open = false;
            self.slot.query_scales.push(self.query_scale);
        }
    }

    /// Ends the open rendering pass, if any: before transfers, barriers and submissions.
    fn end_pass(&mut self) {
        self.close_query();
        if self.pass.take().is_some() {
            // SAFETY: a pass begun by draw_color on this command buffer
            unsafe { self.context.vk().cmd_end_rendering(self.command) };
        }
    }

    /// Resources for one submission: the upload buffer and a descriptor pool
    fn make_slot(context: &Context) -> Result<Slot, String> {
        let device = context.vk();
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .descriptor_count(4096),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(3 * 4096),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(4096 * TEXTURE_SLOTS),
        ];
        // SAFETY: object creation with valid infos
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(4096)
                    .pool_sizes(&sizes),
                None,
            )
        }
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
        // SAFETY: object creation with a valid info
        let query_pool = unsafe {
            device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::OCCLUSION)
                    .query_count(SAMPLE_QUERIES),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        // SAFETY: object creation with valid infos
        let (command_pool, command) = unsafe {
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(context.device.queue_family),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let command = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| e.to_string())?[0];
            (pool, command)
        };
        Ok(Slot {
            upload,
            command_pool,
            command,
            descriptor_pool,
            sets: HashMap::default(),
            copy_sets: HashMap::default(),
            buffer_set: None,
            present: None,
            query_pool,
            queries_ended: 0,
            query_open: false,
            sample_events: Vec::new(),
            query_scales: Vec::new(),
        })
    }

    /// Submits the recorded work with a fence and opens a new command buffer on free
    /// resources: the GPU executes while the next submission is recorded. Waits only when
    /// `FRAMES_IN_FLIGHT` submissions are out.
    #[track_caller]
    fn flush(&mut self) -> Result<(), String> {
        self.end_pass();
        self.close_query();
        *self
            .flush_sites
            .entry(std::panic::Location::caller().line())
            .or_default() += 1;
        let device = self.context.vk();
        let fence = match self.spare_fences.pop() {
            Some(fence) => fence,
            // SAFETY: object creation with a valid info
            None => unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                .map_err(|e| e.to_string())?,
        };
        // SAFETY: the command buffer was recorded by us; its resources stay alive in the
        // flight until the fence signals
        unsafe {
            device
                .end_command_buffer(self.command)
                .map_err(|e| e.to_string())?;
            let commands = [self.command];
            let pending = self.present_pending.as_ref();
            let waits: Vec<vk::Semaphore> = pending.map(|p| p.acquired).into_iter().collect();
            let stages = [vk::PipelineStageFlags::TRANSFER];
            let signals: Vec<vk::Semaphore> = pending.map(|p| p.rendered).into_iter().collect();
            device
                .queue_submit(
                    self.context.device.queue,
                    &[vk::SubmitInfo::default()
                        .command_buffers(&commands)
                        .wait_semaphores(&waits)
                        .wait_dst_stage_mask(&stages[..waits.len()])
                        .signal_semaphores(&signals)],
                    fence,
                )
                .map_err(|e| e.to_string())?;
        }
        let pending = self.present_pending.take();
        if let (Some(pending), Some(presenter)) = (&pending, self.presenter.as_mut()) {
            presenter.present(&self.context.device, pending);
        }
        let next = match self.spare_slots.pop() {
            Some(slot) => slot,
            None if self.in_flight.len() + 1 < FRAMES_IN_FLIGHT => Self::make_slot(&self.context)?,
            None => {
                let oldest = self.in_flight.pop_front().expect("in flight");
                self.retire(oldest)?;
                self.spare_slots.pop().expect("retired")
            }
        };
        let flight = Flight {
            fence,
            slot: std::mem::replace(&mut self.slot, next),
            garbage: std::mem::take(&mut self.garbage),
            writebacks: std::mem::take(&mut self.writebacks_recorded),
            presenting: self.presenting.take(),
            acquired: pending.map(|pending| pending.acquired),
        };
        self.in_flight.push_back(flight);
        self.upload_used = 0;
        self.submissions += 1;
        self.begin()
    }

    /// Waits for a submission and releases what it held: its resources become spare, its
    /// write-backs ready, its front buffer copy the shown frame.
    fn retire(&mut self, flight: Flight) -> Result<(), String> {
        self.retired += 1;
        let device = self.context.vk();
        let waited = std::time::Instant::now();
        // SAFETY: our fence and command buffer; after the wait the GPU no longer uses them
        unsafe {
            device
                .wait_for_fences(&[flight.fence], true, u64::MAX)
                .map_err(|e| e.to_string())?;
            device.reset_fences(&[flight.fence]).map_err(|e| e.to_string())?;
            // The whole pool, its memory kept for the next recording (`Slot::command_pool`)
            device
                .reset_command_pool(flight.slot.command_pool, vk::CommandPoolResetFlags::empty())
                .map_err(|e| e.to_string())?;
            device
                .reset_descriptor_pool(flight.slot.descriptor_pool, vk::DescriptorPoolResetFlags::empty())
                .map_err(|e| e.to_string())?;
        }
        if let Some(acquired) = flight.acquired {
            match self.presenter.as_mut() {
                Some(presenter) => presenter.give_back(acquired),
                // SAFETY: its submission finished; the presenter that made it is gone
                None => unsafe { device.destroy_semaphore(acquired, None) },
            }
        }
        let waited = waited.elapsed().as_micros() as u64;
        *self.wait_by_reason.entry(self.wait_reason).or_default() += waited;
        self.gpu_wait_micros.0 += waited;
        self.gpu_wait_micros.1 = self.gpu_wait_micros.1.max(waited);
        self.spare_fences.push(flight.fence);
        for image in flight.garbage.images {
            self.context.destroy_image(&image);
        }
        for buffer in flight.garbage.buffers {
            if self.buffer_pool.len() < BUFFER_POOL_LIMIT && buffer.mapped.is_some() {
                self.buffer_pool.push(buffer);
            } else {
                self.context.destroy_buffer(&buffer);
            }
        }
        self.writebacks_ready.extend(flight.writebacks);
        let mut slot = flight.slot;
        if slot.queries_ended > 0 {
            let mut results = vec![0u64; slot.queries_ended as usize];
            // SAFETY: the queries of a finished submission
            unsafe {
                device.get_query_pool_results(
                    slot.query_pool,
                    0,
                    &mut results,
                    vk::QueryResultFlags::TYPE_64,
                )
            }
            .map_err(|e| e.to_string())?;
            let mut prefix = Vec::with_capacity(results.len() + 1);
            prefix.push(0u64);
            // Debugging (env FREY_SAMPLE_SCALE=<n>): every count n times larger (units test)
            let extra: u64 = std::env::var("FREY_SAMPLE_SCALE").ok().and_then(|t| t.parse().ok()).unwrap_or(1);
            for (index, result) in results.iter().enumerate() {
                let scale = slot.query_scales.get(index).copied().unwrap_or(1) as u64 * extra;
                prefix.push(prefix.last().copied().unwrap_or(0) + result * scale);
            }
            for (event, &(address, ended)) in slot.sample_events.iter().enumerate() {
                let count = self.samples_total + prefix[ended as usize];
                self.sample_writes.push((address, count as u32));
                // Debugging (env FREY_LOG_SAMPLES): each count and the samples since the
                // previous event
                if debug().log_samples {
                    let since = prefix[ended as usize]
                        - if event > 0 { prefix[slot.sample_events[event - 1].1 as usize] } else { 0 };
                    eprintln!("sample count frame {} {address:08X} = {count} (+{since})", self.frames);
                }
            }
            self.samples_total += prefix[results.len()];
        }
        slot.sets.clear();
        slot.copy_sets.clear();
        slot.buffer_set = None;
        if let Some((width, height, format)) = flight.presenting {
            // The slot gets the previously shown buffer back for its next copy
            let buffer = slot.present.take().expect("copied");
            slot.present = self.shown.take().map(|(old, ..)| old);
            self.shown = Some((buffer, width, height, format));
        }
        self.spare_slots.push(slot);
        Ok(())
    }

    /// The current slot's buffer set (set 0): its upload buffer as the constant block (dynamic
    /// offset) and as the vertices; made once per slot use.
    fn buffer_set(&mut self) -> Result<vk::DescriptorSet, String> {
        if let Some(set) = self.slot.buffer_set {
            return Ok(set);
        }
        let device = self.context.vk();
        let set_layouts = [self.buffer_layout];
        // SAFETY: allocation from our pool (reset when the slot is reused), then valid writes
        let set = unsafe {
            let set = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.slot.descriptor_pool)
                        .set_layouts(&set_layouts),
                )
                .map_err(|e| e.to_string())?[0];
            let constant_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.slot.upload.buffer)
                .offset(0)
                .range(u64::from(shader::UNIFORM_VECTORS) * 16)];
            let vertex_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.slot.upload.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let cache_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.vertex_cache_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let trace_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.trace_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_TRACE)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&trace_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_VERTEX_CACHE)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&cache_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_CONSTANTS)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .buffer_info(&constant_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_VERTICES)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&vertex_info),
            ];
            device.update_descriptor_sets(&writes, &[]);
            set
        };
        self.slot.buffer_set = Some(set);
        Ok(set)
    }

    /// A texture set (set 1) of the current slot's pool: `views` with their samplers.
    fn make_set(
        &mut self,
        views: &[(vk::ImageView, vk::Sampler); TEXTURE_SLOTS as usize],
    ) -> Result<vk::DescriptorSet, String> {
        let device = self.context.vk();
        let set_layouts = [self.set_layout];
        // SAFETY: allocation from our pool (reset when the slot is reused)
        let set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.slot.descriptor_pool)
                    .set_layouts(&set_layouts),
            )
        }
        .map_err(|e| e.to_string())?[0];
        let image_infos: Vec<[vk::DescriptorImageInfo; 1]> = views
            .iter()
            .map(|&(view, sampler)| {
                [vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
            })
            .collect();
        let mut writes = Vec::with_capacity(image_infos.len());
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
        Ok(set)
    }

    /// A host-visible transfer buffer of at least `size` bytes, reused when one is spare; it
    /// goes back through the garbage of the submission that used it.
    fn pooled_buffer(&mut self, size: u64) -> Result<Buffer, String> {
        if let Some(index) = self.buffer_pool.iter().position(|buffer| buffer.size >= size) {
            return Ok(self.buffer_pool.swap_remove(index));
        }
        // Write-backs read GPU results on the CPU
        self.context
            .readback_buffer(
                size,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .map_err(|e| e.to_string())
    }

    /// Retires the submissions that finished already, oldest first, without waiting.
    fn poll(&mut self) {
        while let Some(front) = self.in_flight.front() {
            // SAFETY: querying our fence
            let done = unsafe { self.context.vk().get_fence_status(front.fence) }.unwrap_or(false);
            if !done {
                break;
            }
            let flight = self.in_flight.pop_front().expect("front");
            let _ = self.retire(flight);
        }
    }

    /// Submits and waits for everything: for reading GPU results on the CPU now.
    fn finish(&mut self) -> Result<(), String> {
        self.finish_for("other")
    }

    /// `finish`, its wait counted under `reason` in the report
    fn finish_for(&mut self, reason: &'static str) -> Result<(), String> {
        let before = std::mem::replace(&mut self.wait_reason, reason);
        let result = (|| {
            self.flush()?;
            while let Some(flight) = self.in_flight.pop_front() {
                self.retire(flight)?;
            }
            Ok(())
        })();
        self.wait_reason = before;
        result
    }

    /// Space in the upload buffer (aligned to 256); flushes when full.
    fn upload(&mut self, bytes: &[u8]) -> Result<u64, String> {
        let offset = self.reserve(bytes.len() as u64)?;
        self.write_upload(offset, bytes);
        Ok(offset)
    }

    /// Space in the upload buffer (aligned to 256) without writing it; flushes when full.
    fn reserve(&mut self, size: u64) -> Result<u64, String> {
        if self.upload_used + size > UPLOAD_BYTES {
            // Export records are read out before their buffer can be reused
            self.collect_exports()?;
            self.flush()?;
            if size > UPLOAD_BYTES {
                return Err("upload larger than the upload buffer".into());
            }
            // A draw being prepared holds offsets into the buffer just submitted: it starts
            // over in the new one (`draw_color`) instead of binding them to it
            if self.preparing_draw {
                self.restart_draw = true;
                return Err(RESTART_DRAW.into());
            }
        }
        let offset = self.upload_used;
        self.upload_used = (offset + size).next_multiple_of(256);
        Ok(offset)
    }

    /// Writes `bytes` at `offset` of reserved upload space.
    fn write_upload(&mut self, offset: u64, bytes: &[u8]) {
        debug_assert!(offset + bytes.len() as u64 <= UPLOAD_BYTES);
        // SAFETY: inside the mapped buffer; the GPU reads it only after submission
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.slot.upload.mapped.expect("mapped").add(offset as usize),
                bytes.len(),
            );
        }
    }

    fn shader(
        &mut self,
        words: &[u32],
        words_hash: u64,
        stage: Stage,
        interpolants: u32,
        (volumes, cubes): (u32, u32),
    ) -> Result<u64, String> {
        let variant = (stage == Stage::Pixel) as u64 | (interpolants as u64) << 1;
        // The bool and loop constants the control flow reads are baked in: they key it too
        let (bools, loops) = self
            .control_used
            .entry(words_hash)
            .or_insert_with(|| shader::control_constants_used(words))
            .clone();
        let mut control = self.control;
        let mut control_key = 0u64;
        for index in &bools {
            control_key = control_key.rotate_left(5)
                ^ (*index as u64) << 1
                ^ (control.bools[(*index / 32) as usize % 8] >> (index % 32) & 1) as u64;
        }
        for id in &loops {
            control_key = control_key.rotate_left(7) ^ (*id as u64) << 32 ^ control.loops[*id as usize % 32] as u64;
        }
        if stage == Stage::Pixel {
            control_key ^= (control.float10_targets as u64) << 56;
            control_key ^= (control.unorm_targets as u64) << 48;
            control.patch = 0;
        } else {
            control_key ^= (control.patch as u64) << 40;
            control.float10_targets = 0;
            control.unorm_targets = 0;
        }
        let mut key = words_hash
            ^ variant.wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ (volumes as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (cubes as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ control_key.wrapping_mul(0x1656_67B1_9E37_79F9);
        // The folded key only finds the entry; the state decides it is this one
        let mut values = std::mem::take(&mut self.shader_control_values);
        values.clear();
        values.extend(bools.iter().map(|index| control.bools[(*index / 32) as usize % 8] >> (index % 32) & 1));
        values.extend(loops.iter().map(|id| control.loops[*id as usize % 32]));
        let flags = [control.patch, control.float10_targets, control.unorm_targets];
        loop {
            match self.shader_identity.get(&key) {
                Some(identity)
                    if identity.words_hash == words_hash
                        && identity.variant == variant
                        && identity.kinds == (volumes, cubes)
                        && identity.flags == flags
                        && identity.control == values =>
                {
                    break
                }
                Some(_) => {
                    self.ignored_note("shader cache key collision (resolved by probing)");
                    key = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
                }
                None => {
                    self.shader_identity.insert(
                        key,
                        ShaderIdentity {
                            words_hash,
                            variant,
                            kinds: (volumes, cubes),
                            flags,
                            control: values.clone(),
                        },
                    );
                    break;
                }
            }
        }
        self.shader_control_values = values;
        if !self.shaders.contains_key(&key) {
            let show = std::env::var("FREY_PS_SHOW_HASH")
                .is_ok_and(|prefix| format!("{words_hash:016x}").starts_with(&prefix));
            shader::SHOW_THIS.with(|this| this.set(show));
            // FREY_VS_CAPTURE=<hash prefix>[,<prefix>...]
            let capture = std::env::var("FREY_VS_CAPTURE").is_ok_and(|prefixes| {
                prefixes.split(',').any(|prefix| format!("{words_hash:016x}").starts_with(prefix))
            });
            shader::CAPTURE_THIS.with(|this| this.set(capture && stage == Stage::Vertex));
            let began = std::time::Instant::now();
            let result = shader::translate(words, stage, interpolants, volumes, cubes, &control).and_then(|translated| {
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
            // What the translation left out, per shader translated
            let notes = result.as_ref().map(|shader| shader.translated.notes.clone()).unwrap_or_default();
            for what in notes {
                self.ignored_note(&format!("shader: {what}"));
            }
            let nanos = began.elapsed().as_nanos() as u64;
            self.shader_nanos = (self.shader_nanos.0 + nanos, self.shader_nanos.1.max(nanos));
            self.shaders.insert(key, result);
        }
        match &self.shaders[&key] {
            Ok(_) => Ok(key),
            Err(reason) => Err(format!("{stage:?} shader: {reason}")),
        }
    }

    /// Clears a new colour image to zero and leaves it in TRANSFER_DST layout. New images hold
    /// whatever the memory held: zeros under MoltenVK, old frames' bytes on Adreno, which a read
    /// before the first write shows as noise (Fable II's title, a band right of centre, only on
    /// the phone)
    fn clear_new_image(&mut self, image: vk::Image) {
        self.end_pass();
        let (device, command) = (self.context.vk(), self.command);
        image_barrier(
            device,
            command,
            image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        // SAFETY: the image is in TRANSFER_DST layout
        unsafe {
            device.cmd_clear_color_image(
                command,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue { float32: [0.0; 4] },
                &[crate::context::range(vk::ImageAspectFlags::COLOR)],
            )
        };
    }

    fn target(&mut self, key: TargetKey) -> Result<&mut Target, String> {
        if !self.targets.contains_key(&key) {
            let image = self
                .context
                .image(
                    key.pitch.max(1),
                    TARGET_HEIGHT,
                    color_format(key.format).expect("checked by color_target_at"),
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::SAMPLED,
                    vk::ImageAspectFlags::COLOR,
                )
                .map_err(|e| e.to_string())?;
            self.clear_new_image(image.image);
            self.targets.insert(
                key,
                Target {
                    image,
                    layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                },
            );
        }
        Ok(self.targets.get_mut(&key).expect("inserted"))
    }

    /// The depth buffer at RB_DEPTH_INFO's base for a target `pitch` wide, in `layout`.
    fn depth_target(
        &mut self,
        bus: &mut dyn GpuBus,
        pitch: u32,
        layout: vk::ImageLayout,
    ) -> Result<vk::ImageView, String> {
        let base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
        let key = (base, pitch);
        if !self.depth_targets.contains_key(&key) {
            let image = self
                .context
                .image(
                    pitch.max(1),
                    TARGET_HEIGHT,
                    DEPTH_FORMAT,
                    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::SAMPLED,
                    DEPTH_STENCIL,
                )
                .map_err(|e| e.to_string())?;
            self.depth_targets.insert(
                key,
                Target {
                    image,
                    layout: vk::ImageLayout::UNDEFINED,
                },
            );
        }
        if self.depth_targets[&key].layout != layout {
            self.end_pass();
        }
        let command = self.command;
        let target = self.depth_targets.get_mut(&key).expect("inserted");
        if target.layout != layout {
            let from = target.layout;
            target.layout = layout;
            image_barrier(
                self.context.vk(),
                command,
                target.image.image,
                DEPTH_STENCIL,
                from,
                layout,
            );
        }
        Ok(target.image.view)
    }

    fn transition(&mut self, key: TargetKey, layout: vk::ImageLayout) -> Result<(), String> {
        if self.target(key)?.layout != layout {
            self.end_pass();
        }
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

    /// Notes (in the report) a draw whose first vertices' float positions are not finite or
    /// beyond 1e6 in magnitude
    #[allow(clippy::too_many_arguments)]
    fn check_positions(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        constant: u32,
        stride: u32,
        offset: u32,
        format: u32,
        vertices: u32,
    ) -> Result<(), String> {
        const CHECKED_VERTICES: u32 = 64;
        const FAR: f32 = 1.0e6;
        let components = match format {
            shader::format::K_32_FLOAT => 1,
            shader::format::K_32_32_FLOAT => 2,
            shader::format::K_32_32_32_FLOAT => 3,
            shader::format::K_32_32_32_32_FLOAT => 4,
            _ => return Ok(()),
        };
        let count = vertices.min(CHECKED_VERTICES);
        let stride = stride.max(offset + components);
        let words = Self::vertex_words(bus, constant, count * stride)?;
        for vertex in 0..count {
            let at = (vertex * stride + offset) as usize;
            let Some(values) = words.get(at..at + components as usize) else {
                break;
            };
            let floats: Vec<f32> = values.iter().map(|&w| f32::from_bits(w)).collect();
            if floats.iter().any(|v| !v.is_finite() || v.abs() > FAR) {
                let note = format!(
                    "suspicious vertex positions: vs {:08x} format {format} stride {stride} vertex {vertex} {floats:?}",
                    draw.vertex_hash >> 32
                );
                self.ignored_note(&note);
                break;
            }
        }
        Ok(())
    }

    /// Clears the colour target to 0, whole, and the target without MSAA twice as wide at the
    /// same EDRAM place if there is one (a 4x MSAA surface covers the same memory: Beyond Good
    /// & Evil HD clears its 320×180 glow buffer as a 160-wide 4x surface)
    fn clear_color_target(&mut self, bus: &mut dyn GpuBus) -> Result<(), String> {
        let key = Self::color_target(bus)?;
        let wide = TargetKey {
            pitch: key.pitch * 2,
            ..key
        };
        self.clear_whole(key)?;
        if self.targets.contains_key(&wide) {
            self.clear_whole(wide)?;
        }
        Ok(())
    }

    /// After a depth-only draw at the place of the colour target: the depth and stencil it
    /// left there as the colour target's pixels (`depth_color`), when that target is 8:8:8:8;
    /// false otherwise (nothing done). Float depth is packed as E4M20, not as UNORM24:
    /// post-processing shaders reconstruct depth from the exponent and mantissa bytes.
    fn depth_as_color(&mut self, bus: &mut dyn GpuBus) -> Result<bool, String> {
        let target = Self::color_target(bus)?;
        let (key, scale) = self.edram_alias(bus, target);
        let depth_info = bus.registers().get(reg::RB_DEPTH_INFO);
        let depth_key = (depth_info & 0xFFF, key.pitch);
        let writable = self
            .targets
            .get(&key)
            .is_some_and(|target| crate::depth_color::DepthColorPipeline::writes(target.image.format));
        // Debugging (env FREY_NO_DEPTH_COLOR): the colour cleared instead, as before
        if !writable || !self.depth_targets.contains_key(&depth_key) || std::env::var("FREY_NO_DEPTH_COLOR").is_ok() {
            return Ok(false);
        }
        self.ignored_note(if depth_info & DEPTH_FLOAT != 0 {
            "depth-only draw over its colour target: E4M20 depth and stencil packed into colour"
        } else {
            "depth-only draw over its colour target: depth and stencil packed into colour"
        });
        self.end_pass();
        self.depth_target(bus, key.pitch, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        let [depth, stencil] = self.depth_views(depth_key)?;
        self.transition(key, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
        let set = match self.slot.copy_sets.get(&depth) {
            Some(&set) => set,
            None => {
                let set = self
                    .depth_color
                    .set(self.context.vk(), self.slot.descriptor_pool, depth, stencil)
                    .map_err(|e| e.to_string())?;
                self.slot.copy_sets.insert(depth, set);
                set
            }
        };
        // The rectangle the draw covered: the window scissor moved by the window offset, at the
        // target's scale (rows below it keep their colour: Beyond Good & Evil HD's glow buffer)
        let (top_left, bottom_right) = (
            scissor_point(bus.registers().get(PA_SC_WINDOW_SCISSOR_TL)),
            scissor_point(bus.registers().get(PA_SC_WINDOW_SCISSOR_BR)),
        );
        let (wx, wy) = window_offset(bus.registers().get(PA_SC_WINDOW_OFFSET));
        let image = &self.targets[&key].image;
        let edge = |value: u32, offset: i32, limit: u32| ((value as i32 + offset).max(0) as u32 * scale).min(limit);
        let (left, top) = (edge(top_left.0, wx, image.width), edge(top_left.1, wy, image.height));
        let (right, bottom) = (edge(bottom_right.0, wx, image.width), edge(bottom_right.1, wy, image.height));
        if right <= left || bottom <= top {
            return Ok(true);
        }
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: left as i32, y: top as i32 },
            extent: vk::Extent2D { width: right - left, height: bottom - top },
        };
        let stencil = Self::written_stencil(bus);
        self.depth_color.record(self.context.vk(), self.command, set, image.view, area, stencil, depth_info & DEPTH_FLOAT != 0, [0, 0]);
        // Its own pipeline layout and set were bound: draws bind theirs again
        self.last_binding = None;
        self.last_textures = None;
        Ok(true)
    }

    /// What the draw left in the stencil byte (the colour's low byte at that place): nothing
    /// when it writes no stencil (the colour's byte stays; the stencil image holds another
    /// use's values), its reference when it replaces every pixel's, else the stencil image
    fn written_stencil(bus: &mut dyn GpuBus) -> crate::depth_color::Stencil {
        use crate::depth_color::Stencil;
        const FUNC_ALWAYS: u32 = 7;
        const OP_REPLACE: u32 = 2;
        let control = bus.registers().get(reg::RB_DEPTHCONTROL);
        let refmask = bus.registers().get(RB_STENCILREFMASK);
        if control & STENCIL_ENABLE == 0 || (refmask >> 16) & 0xFF == 0 {
            return Stencil::Kept;
        }
        let (func, zpass) = ((control >> 8) & 7, (control >> 14) & 7);
        if func == FUNC_ALWAYS && zpass == OP_REPLACE && (refmask >> 16) & 0xFF == 0xFF {
            return Stencil::Constant(refmask & 0xFF);
        }
        Stencil::Image
    }

    /// Views of the depth target `key`'s depth and of its stencil, made once
    fn depth_views(&mut self, key: (u32, u32)) -> Result<[vk::ImageView; 2], String> {
        if let Some(&views) = self.depth_views.get(&key) {
            return Ok(views);
        }
        let image = self.depth_targets[&key].image.image;
        let view = |aspect: vk::ImageAspectFlags| {
            // SAFETY: a view of a live image; destroyed in Drop
            unsafe {
                self.context.vk().create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(DEPTH_FORMAT)
                        .subresource_range(crate::context::range(aspect)),
                    None,
                )
            }
            .map_err(|e| e.to_string())
        };
        let views = [view(vk::ImageAspectFlags::DEPTH)?, view(vk::ImageAspectFlags::STENCIL)?];
        self.depth_views.insert(key, views);
        Ok(views)
    }

    fn clear_whole(&mut self, key: TargetKey) -> Result<(), String> {
        self.end_pass();
        self.transition(key, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;
        let image = self.targets[&key].image.image;
        // SAFETY: the image is in TRANSFER_DST layout
        unsafe {
            self.context.vk().cmd_clear_color_image(
                self.command,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue { float32: [0.0; 4] },
                &[crate::context::range(vk::ImageAspectFlags::COLOR)],
            )
        };
        Ok(())
    }

    /// Debugging (`FREY_PS_TRACE`, `FREY_VS_TRACE`): the traced register writes, in the order the
    /// GPU made them (stderr; the GPU is idle), by invocation: a vertex, or for the pixel a new
    /// one where the address goes back (another draw or triangle). `eN` is export N (62:
    /// position)
    fn print_trace(&self) {
        let traced = std::env::var("FREY_PS_TRACE").or_else(|_| std::env::var("FREY_VS_TRACE"));
        let (Ok(what), Some(mapped)) = (traced, self.trace_buffer.mapped) else {
            return;
        };
        // SAFETY: the mapping covers the buffer, the GPU wrote it and is idle
        let words = unsafe { std::slice::from_raw_parts(mapped as *const u32, (self.trace_buffer.size / 4) as usize) };
        let used = (words[0] as usize).min(words.len() - 1);
        eprintln!("shader trace {what}: {} words", words[0]);
        let (mut last, mut invocation, mut count) = (u32::MAX, u32::MAX, 0);
        for record in words[1..=used].chunks_exact(shader::TRACE_RECORD_WORDS as usize) {
            let (address, register, vertex) = (record[0] >> 8, record[0] & 0xFF, record[1]);
            if vertex != invocation || (last != u32::MAX && address < last) {
                count += 1;
                eprintln!("shader trace invocation {count} (vertex {vertex}):");
                invocation = vertex;
            }
            last = address;
            let name = if register >= shader::TRACE_EXPORT {
                format!("e{}", register - shader::TRACE_EXPORT)
            } else {
                format!("r{register}")
            };
            let values: Vec<String> = record[2..].iter().map(|&bits| format!("{:.6}", f32::from_bits(bits))).collect();
            eprintln!("  {address:02x} {name} = {}", values.join(" "));
        }
    }

    fn ignored_note(&mut self, what: &str) {
        if let Some(count) = self.ignored_fetch.get_mut(what) {
            *count += 1;
        } else {
            self.ignored_fetch.insert(what.to_string(), 1);
        }
    }

    /// `key`, or the target without MSAA twice as wide at the same EDRAM place when `key` is a
    /// 4x MSAA surface and that place already has a wide colour or depth image; with the scale
    /// from the draw's pixels to that target's (`draw_color`)
    fn edram_alias(&self, bus: &mut dyn GpuBus, key: TargetKey) -> (TargetKey, u32) {
        const MSAA_4X: u32 = 2;
        let msaa = (bus.registers().get(reg::RB_SURFACE_INFO) >> 16) & 3;
        if msaa != MSAA_4X {
            return (key, 1);
        }
        let wide = TargetKey {
            pitch: key.pitch * 2,
            ..key
        };
        let depth_base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
        if self.targets.contains_key(&wide) || self.depth_targets.contains_key(&(depth_base, wide.pitch)) {
            (wide, 2)
        } else {
            (key, 1)
        }
    }

    /// Pixel rows the pass's surfaces hold in EDRAM: each runs until the next base of the pass
    /// (colour or depth) above its own, or the end of EDRAM; the fewest of them (Fable II's
    /// 1120-wide 2x MSAA scene before its depth at tile 1008: 576, its band height)
    fn edram_rows(
        bus: &mut dyn GpuBus,
        bound: &[Option<TargetKey>; MAX_TARGETS],
        depth_base: u32,
        scale: u32,
    ) -> u32 {
        let r = bus.registers();
        let surface = r.get(reg::RB_SURFACE_INFO);
        let msaa = (surface >> 16) & 3;
        let pitch = surface & 0x3FFF;
        let rows_per_tile = if msaa == 0 { EDRAM_TILE_SAMPLES_TALL } else { EDRAM_TILE_SAMPLES_TALL / 2 };
        let depth_enabled = r.get(reg::RB_DEPTHCONTROL) & 6 != 0;
        let mut bases: Vec<(u32, u32)> = bound
            .iter()
            .flatten()
            .map(|target| {
                // 16:16:16:16, its float form and 32:32 float take 64 bits a sample
                let bits = if matches!(target.format, 5 | 7 | 15) { 64 } else { 32 };
                (target.base, bits)
            })
            .collect();
        if depth_enabled {
            bases.push((depth_base, 32));
        }
        let mut rows = TARGET_HEIGHT;
        for &(base, bits) in &bases {
            let next = bases.iter().map(|&(b, _)| b).filter(|&b| b > base).min().unwrap_or(EDRAM_TILES);
            let tile_width = EDRAM_TILE_SAMPLES_WIDE * 32 / bits / if msaa == 2 { 2 } else { 1 };
            let tiles_per_row = pitch.div_ceil(tile_width).max(1);
            rows = rows.min((next - base) / tiles_per_row * rows_per_tile * scale);
        }
        rows.clamp(1, TARGET_HEIGHT)
    }

    /// The depth offset of polygon offset (PA_SU_SC_MODE_CNTL POLY_OFFSET_FRONT/BACK_ENABLE,
    /// PA_SU_POLY_OFFSET_FRONT/BACK_OFFSET, a2xx rnndb; the title sets it, e.g. 0.0001 on Fable
    /// II's occlusion boxes and points).
    /// The offset is in depth units added to the depth, as D3D9's depth bias: Fable II writes
    /// its own constants to the register unchanged (type-0 packets: 0.0001 for the occlusion
    /// boxes, -0.001 / -0.005 for shadows, the floats in its .rdata). Still TEMPORARY: back
    /// faces take the front offset when both are enabled and the slope scale is not applied
    /// (noted in the report). The aim: Vulkan's depth bias (dynamic state) with the slope
    fn polygon_offset(&mut self, bus: &mut dyn GpuBus) -> f32 {
        let r = bus.registers();
        let mode = r.get(reg::PA_SU_SC_MODE_CNTL);
        let (front, back) = (mode & POLY_OFFSET_FRONT_ENABLE != 0, mode & POLY_OFFSET_BACK_ENABLE != 0);
        let (scale, offset) = match (front, back) {
            (true, _) => (r.get(PA_SU_POLY_OFFSET_FRONT_SCALE), r.get(PA_SU_POLY_OFFSET_FRONT_OFFSET)),
            (false, true) => (r.get(PA_SU_POLY_OFFSET_BACK_SCALE), r.get(PA_SU_POLY_OFFSET_BACK_OFFSET)),
            (false, false) => return 0.0,
        };
        let back_differs = front
            && back
            && (r.get(PA_SU_POLY_OFFSET_BACK_OFFSET), r.get(PA_SU_POLY_OFFSET_BACK_SCALE)) != (offset, scale);
        if back_differs {
            self.ignored_note("polygon offset: back faces take the front offset");
        }
        if f32::from_bits(scale) != 0.0 {
            self.ignored_note("polygon offset: slope scale not applied");
        }
        // Debugging (env FREY_POLY_OFFSET_SCALE=<x>): offsets x times larger (units test)
        let factor: f32 = std::env::var("FREY_POLY_OFFSET_SCALE").ok().and_then(|t| t.parse().ok()).unwrap_or(1.0);
        f32::from_bits(offset) * factor
    }

    fn color_target(bus: &mut dyn GpuBus) -> Result<TargetKey, String> {
        Self::color_target_at(bus, 0)
    }

    /// Render target `index` (0-3)
    fn color_target_at(bus: &mut dyn GpuBus, index: usize) -> Result<TargetKey, String> {
        let info = bus.registers().get(COLOR_INFO_REGISTERS[index]);
        let format = (info >> 16) & 0xF;
        if color_format(format).is_none() {
            return Err(format!("render target format {format}"));
        }
        let pitch = bus.registers().get(reg::RB_SURFACE_INFO) & 0x3FFF;
        Ok(TargetKey {
            base: info & 0xFFF,
            format: format_class(format),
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
        let formats: Vec<vk::Format> = key.formats[..key.targets as usize]
            .iter()
            .map(|&format| color_format(format).unwrap_or(vk::Format::R8G8B8A8_UNORM))
            .collect();
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&formats)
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
            .depth_clamp_enable(key.clip_disabled && self.context.device.depth_clamp)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let mut attachments = Vec::with_capacity(key.targets as usize);
        for target in 0..key.targets as usize {
            let mut attachment = vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::from_raw(
                    (key.color_mask >> (4 * target)) & 0xF,
                ));
            let blend = key.blend[target];
            if blend != 0 {
                let factor = |bits: u32| blend_factor(bits & 0x1F);
                let operation = |bits: u32| blend_operation(bits & 0x7);
                attachment = attachment
                    .blend_enable(true)
                    .src_color_blend_factor(factor(blend)?)
                    .color_blend_op(operation(blend >> 5)?)
                    .dst_color_blend_factor(factor(blend >> 8)?)
                    .src_alpha_blend_factor(factor(blend >> 16)?)
                    .alpha_blend_op(operation(blend >> 21)?)
                    .dst_alpha_blend_factor(factor(blend >> 24)?);
            }
            attachments.push(attachment);
        }
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let dynamic_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
        ];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .depth_stencil_state(&depth_state)
            .dynamic_state(&dynamic)
            .layout(self.pipeline_layout)
            .push_next(&mut rendering);
        let began = std::time::Instant::now();
        // SAFETY: a pipeline from validated modules and our layout
        let pipeline = unsafe {
            self.context
                .vk()
                .create_graphics_pipelines(self.pipeline_cache.cache, &[info], None)
        }
        .map_err(|(_, e)| e.to_string())?[0];
        let nanos = began.elapsed().as_nanos() as u64;
        self.pipeline_nanos = (self.pipeline_nanos.0 + nanos, self.pipeline_nanos.1.max(nanos));
        self.pipeline_cache.note_created();
        self.pipelines.insert(key, pipeline);
        Ok(pipeline)
    }

    /// The vertex indices of a draw as a triangle/line/point list for Vulkan.
    /// The draw's vertex indices into `source` (`words`: scratch), both reused from draw to
    /// draw so no index list is allocated; the topology to draw them with.
    /// Segments a side of a quad patch tessellated at `level`: the level + 1 (Fable II's
    /// terrain: level 15.0, and its per-layer vertex masks have 33 texels a grid cell of two
    /// patches, 16 segments each, plus the edge). Approximation: a fractional level (adaptive
    /// mode) rounds up, and a patch takes one count for all four edges.
    fn patch_segments(level: f32) -> u32 {
        (level.max(0.0).ceil() as u32 + 1).clamp(1, MAX_PATCH_SEGMENTS)
    }

    fn indices(
        bus: &mut dyn GpuBus,
        draw: &Draw,
        words: &mut Vec<u32>,
        source: &mut Vec<u32>,
    ) -> Result<vk::PrimitiveTopology, String> {
        let count = draw.count();
        source.clear();
        match draw.source_select() {
            SOURCE_AUTO => source.extend(0..count),
            SOURCE_IMMEDIATE => {
                if draw.index_32() {
                    source.extend(draw.payload.iter().take(count as usize).copied())
                } else {
                    // Two 16-bit indices per word, the first in the low half
                    source.extend(
                        draw.payload
                            .iter()
                            .flat_map(|&word| [word & 0xFFFF, word >> 16])
                            .take(count as usize),
                    )
                }
            }
            SOURCE_DMA => {
                // A byte address: 16-bit index buffers may start at a 2-byte boundary (NFS MW's
                // car parts), so only the bits below the index size are dropped
                let size = if draw.index_32() { 4 } else { 2 };
                let base = draw.payload.first().copied().unwrap_or(0) & !(size - 1);
                let swap = draw.payload.get(1).copied().unwrap_or(0) >> 30;
                // Whole words read from the word boundary, the endian swap applied to each as
                // for vertex buffers (a byte address XOR, R600 ISA "ENDIAN_SWAP"), then the
                // indices from `base`, little-endian: 8-in-32 on 16-bit indices also exchanges
                // the two indices of a word
                let skip = (base & 3) as usize;
                let length = (count * size) as usize;
                read_swapped_words_into(bus, base & !3, (skip + length).div_ceil(4), swap, words);
                if size == 4 {
                    source.extend(words.iter().take(count as usize).copied());
                } else {
                    // Two indices per word, the lower address in the low half: on the
                    // little-endian host the words are the indices as u16 in order
                    // SAFETY: u32 words viewed as twice as many u16 (no padding, aligned)
                    let halves = unsafe {
                        std::slice::from_raw_parts(words.as_ptr().cast::<u16>(), words.len() * 2)
                    };
                    let first = skip / 2;
                    source.extend(halves[first..first + count as usize].iter().map(|&index| index as u32));
                }
            }
            other => return Err(format!("index source {other}")),
        }
        if debug().log_draw_state {
            let r = bus.registers();
            eprintln!(
                "draw prim {} count {} ffff {} max {} mode {:08X} reset {:08X} offset {}",
                draw.primitive(),
                count,
                source.iter().filter(|&&i| i == 0xFFFF || i == 0xFFFF_FFFF).count(),
                source.iter().filter(|&&i| i != 0xFFFF && i != 0xFFFF_FFFF).max().unwrap_or(&0),
                r.get(reg::PA_SU_SC_MODE_CNTL),
                r.get(0x2103),
                r.get(reg::VGT_INDX_OFFSET)
            );
        }
        use primitive::*;
        // Primitive restart (PA_SU_SC_MODE_CNTL MULTI_PRIM_IB_ENA, reset index
        // VGT_MULTI_PRIM_IB_RESET_INDX): strips and fans broken at the reset index become lists.
        // Kept as indices, the reset vertex stretched Fable II's buildings across its screen
        let restart = bus.registers().get(reg::PA_SU_SC_MODE_CNTL) & MULTI_PRIM_IB_ENABLE != 0;
        let reset = bus.registers().get(VGT_MULTI_PRIM_IB_RESET_INDEX);
        let restarted = restart
            && matches!(draw.primitive(), TRIANGLE_STRIP | TRIANGLE_FAN | LINE_STRIP)
            && source.contains(&reset);
        if restarted {
            words.clear();
            for run in source.split(|&index| index == reset) {
                match draw.primitive() {
                    TRIANGLE_STRIP => {
                        for i in 0..run.len().saturating_sub(2) {
                            // Every other triangle swaps two corners to keep the winding
                            if i % 2 == 0 {
                                words.extend([run[i], run[i + 1], run[i + 2]]);
                            } else {
                                words.extend([run[i + 1], run[i], run[i + 2]]);
                            }
                        }
                    }
                    TRIANGLE_FAN => {
                        for i in 1..run.len().saturating_sub(1) {
                            words.extend([run[0], run[i], run[i + 1]]);
                        }
                    }
                    _ => {
                        for pair in run.windows(2) {
                            words.extend([pair[0], pair[1]]);
                        }
                    }
                }
            }
            std::mem::swap(words, source);
        }
        let offset = bus.registers().get(reg::VGT_INDX_OFFSET);
        if offset != 0 {
            for index in source.iter_mut() {
                *index = index.wrapping_add(offset);
            }
        }
        if restarted {
            return Ok(if draw.primitive() == LINE_STRIP {
                vk::PrimitiveTopology::LINE_LIST
            } else {
                vk::PrimitiveTopology::TRIANGLE_LIST
            });
        }
        Ok(match draw.primitive() {
            POINT_LIST => vk::PrimitiveTopology::POINT_LIST,
            LINE_LIST => vk::PrimitiveTopology::LINE_LIST,
            LINE_STRIP => vk::PrimitiveTopology::LINE_STRIP,
            TRIANGLE_LIST => vk::PrimitiveTopology::TRIANGLE_LIST,
            TRIANGLE_STRIP => vk::PrimitiveTopology::TRIANGLE_STRIP,
            TRIANGLE_FAN => vk::PrimitiveTopology::TRIANGLE_FAN,
            QUAD_LIST => {
                words.clear();
                words.extend(
                    source
                        .chunks_exact(4)
                        .flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]]),
                );
                std::mem::swap(words, source);
                vk::PrimitiveTopology::TRIANGLE_LIST
            }
            // Expanded to quads with the vertex data (`expand_rectangles`)
            RECTANGLE_LIST => vk::PrimitiveTopology::PATCH_LIST,
            // Quad patches tessellated into grids (`shader::quad_patch_vertex`; the vertex
            // shader makes each vertex's (u, v), `shader::ControlConstants::patch`)
            QUAD_PATCH => {
                // Debugging (env FREY_LOG_PATCHES): each patch draw's factors (distinct values)
                if let Some(mode) = &debug().log_patches {
                    let mut factors: Vec<u32> = source.clone();
                    factors.sort_unstable();
                    factors.dedup();
                    let shown: Vec<f32> = factors.iter().take(8).map(|&f| f32::from_bits(f)).collect();
                    if mode == "all" {
                        let all: Vec<f32> = source.iter().map(|&f| f32::from_bits(f)).collect();
                        eprintln!(
                            "patch factors ib {:08X}: {all:?}",
                            draw.payload.first().copied().unwrap_or(0)
                        );
                    }
                    eprintln!(
                        "patch draw: {} values, mode {:08X}, factors {:?} vs {:016x} ps {:016x}",
                        source.len(),
                        bus.registers().get(VGT_HOS_CNTL),
                        shown,
                        draw.vertex_hash,
                        draw.pixel_hash
                    );
                }
                // Adaptive mode reads a factor per edge (not applied: each patch is one quad),
                // the other modes take the level from VGT_HOS_MAX_TESS_LEVEL
                let r = bus.registers();
                let adaptive = r.get(VGT_HOS_CNTL) & TESS_MODE_MASK == TESS_MODE_ADAPTIVE;
                let (min_level, max_level) = (
                    f32::from_bits(r.get(VGT_HOS_MIN_TESS_LEVEL)),
                    f32::from_bits(r.get(VGT_HOS_MAX_TESS_LEVEL)),
                );
                let patches = if adaptive {
                    source.len() as u32 / QUAD_PATCH_EDGES
                } else {
                    source.len() as u32
                };
                let quad = debug().patch.unwrap_or(shader::PATCH_QUAD)
                    & shader::PATCH_QUAD
                    != 0;
                // The patch number is the index with VGT_INDX_OFFSET (Xenos' grouper reads it
                // as VGT_GRP_INDEX_32, "with index offset and clamp": Fable II's colour terrain
                // sets VGT_GROUP_VECT_0_FMT_CNTL so, a patch a draw, the offset choosing the
                // quarter of the cell; rebuilt from 0, every draw took the first quarter).
                // Adaptive draws' values are factors: their patches count from 0
                // Per patch: its number and segments a side. Adaptive mode: the largest of its
                // edges' factors, clamped to VGT_HOS_MIN/MAX_TESS_LEVEL (R6xx reference)
                let patches: Vec<(u32, u32)> = if adaptive {
                    source
                        .chunks_exact(QUAD_PATCH_EDGES as usize)
                        .enumerate()
                        .map(|(p, edges)| {
                            let level = edges
                                .iter()
                                .map(|&f| f32::from_bits(f))
                                .fold(min_level, f32::max)
                                .min(max_level);
                            (p as u32, Self::patch_segments(level))
                        })
                        .collect()
                } else {
                    let segments = Self::patch_segments(max_level);
                    source[..patches as usize].iter().map(|&p| (p, segments)).collect()
                };
                source.clear();
                if quad {
                    // Each grid square as two triangles: (0,0) (1,0) (1,1) and (0,0) (1,1)
                    // (0,1), the corner order of an untessellated patch
                    for &(p, segments) in &patches {
                        let vertex = |j, i| shader::quad_patch_vertex(p, segments, j, i);
                        for j in 0..segments {
                            for i in 0..segments {
                                let (a, b) = (vertex(j, i), vertex(j, i + 1));
                                let (c, d) = (vertex(j + 1, i + 1), vertex(j + 1, i));
                                source.extend([a, b, c, a, c, d]);
                            }
                        }
                    }
                } else {
                    let numbers: Vec<u32> = patches.iter().map(|&(p, _)| p).collect();
                    source.extend(numbers.iter().flat_map(|&p| (0..3).map(move |k| p.wrapping_mul(3).wrapping_add(k))));
                }
                vk::PrimitiveTopology::TRIANGLE_LIST
            }
            other => {
                // Debugging aid: the first few draws of an unknown type, with their indices
                static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if debug().log_unknown_primitives
                    && SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8
                {
                    let r = bus.registers();
                    eprintln!(
                        "primitive {other}: vs {:016x} count {count} indices {:?} mode {:08X} vgt {:08X?}",
                        {
                            use std::hash::{Hash, Hasher};
                            let mut hasher = std::collections::hash_map::DefaultHasher::new();
                            draw.vertex_shader.to_vec().hash(&mut hasher);
                            hasher.finish()
                        },
                        &source[..source.len().min(6)],
                        r.get(reg::PA_SU_SC_MODE_CNTL),
                        (0x2100..0x2108).map(|i| r.get(i)).collect::<Vec<_>>()
                    );
                    for constant in [8u32, 11, 46, 47, 72, 113, 114, 115, 254, 255] {
                        let base = reg::FLOAT_CONSTANTS + 4 * constant;
                        let value: Vec<f32> =
                            (0..4).map(|i| f32::from_bits(r.get(base + i))).collect();
                        eprintln!("  C{constant} = {value:?}");
                    }
                }
                return Err(format!("primitive type {other}"));
            }
        })
    }

    /// Rectangle lists: three corners per rectangle, the hardware completes the fourth. The
    /// corner with the right angle is found from decoded positions. The position attribute
    /// is completed per component in its own format: treating packed 16-bit positions as
    /// float words can duplicate a corner and discard one fullscreen triangle. Other words
    /// retain the existing float interpolation (identical packed attributes are copied).
    fn expand_rectangles(
        indices: &[u32],
        data: &mut [Vec<u32>],
        strides: &[u32],
        position: Option<(usize, u32)>,
        position_format: u32,
        position_signed: bool,
    ) -> Result<Vec<u32>, String> {
        let (position_slot, position_offset) = position.ok_or("rectangle list without positions")?;
        if position_slot >= data.len() || position_slot >= strides.len() {
            return Err("rectangle position slot outside its vertex buffers".into());
        }
        let packed = shader::packed_layout(position_format);
        let integer = |raw: u32, bits: u32| -> i64 {
            if position_signed {
                ((raw << (32 - bits)) as i32 >> (32 - bits)) as i64
            } else {
                raw as i64
            }
        };
        let mut expanded: Vec<Vec<u32>> = vec![Vec::new(); data.len()];
        let mut out = Vec::with_capacity(indices.len() * 2);
        for (rectangle, corners) in indices.chunks_exact(3).enumerate() {
            let stride = strides[position_slot] as usize;
            let point = |v: u32| -> Result<(f32, f32), String> {
                let at = v as usize * stride + position_offset as usize;
                let word = |i: usize| {
                    data[position_slot]
                        .get(i)
                        .copied()
                        .ok_or_else(|| "rectangle position outside its vertex buffer".to_string())
                };
                let component = |axis: usize| -> Result<f32, String> {
                    if let Some((fields, half)) = &packed {
                        let &(index, shift, bits) = fields
                            .get(axis)
                            .ok_or("rectangle position needs two components")?;
                        let mask = u32::MAX >> (32 - bits);
                        let raw = (word(at + index as usize)? >> shift) & mask;
                        Ok(if *half {
                            half_to_f32(raw as u16)
                        } else {
                            integer(raw, bits) as f32
                        })
                    } else {
                        Ok(f32::from_bits(word(at + axis)?))
                    }
                };
                let p = (component(0)?, component(1)?);
                if !p.0.is_finite() || !p.1.is_finite() {
                    return Err("rectangle position is not finite".into());
                }
                Ok(p)
            };
            let p: Vec<(f32, f32)> = corners
                .iter()
                .map(|&v| point(v))
                .collect::<Result<_, _>>()?;
            // The corner whose two edges are most nearly perpendicular
            let right = (0..3)
                .min_by(|&a, &b| {
                    let cosine = |k: usize| {
                        let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                        let (u, w) = (
                            (p[i].0 - p[k].0, p[i].1 - p[k].1),
                            (p[j].0 - p[k].0, p[j].1 - p[k].1),
                        );
                        (u.0 * w.0 + u.1 * w.1).abs() / ((u.0.hypot(u.1) * w.0.hypot(w.1)).max(1e-9))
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
                let mut fourth: Vec<u32> = (0..stride)
                    .map(|w| {
                        if vk_[w] == vi[w] && vi[w] == vj[w] {
                            vk_[w]
                        } else {
                            let value =
                                f32::from_bits(vi[w]) + f32::from_bits(vj[w]) - f32::from_bits(vk_[w]);
                            value.to_bits()
                        }
                    })
                    .collect();
                if slot == position_slot {
                    if let Some((fields, half)) = &packed {
                        for &(word, shift, bits) in fields {
                            let at = position_offset as usize + word as usize;
                            if at >= stride {
                                return Err("rectangle position attribute outside its stride".into());
                            }
                            let mask = u32::MAX >> (32 - bits);
                            let field = |v: &[u32]| (v[at] >> shift) & mask;
                            let raw = if *half {
                                let value = half_to_f32(field(&vi) as u16)
                                    + half_to_f32(field(&vj) as u16)
                                    - half_to_f32(field(&vk_) as u16);
                                float_to_half(value.to_bits()) as u32
                            } else {
                                let value = integer(field(&vi), bits) + integer(field(&vj), bits)
                                    - integer(field(&vk_), bits);
                                let (low, high) = if position_signed {
                                    (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
                                } else {
                                    (0, mask as i64)
                                };
                                value.clamp(low, high) as u32 & mask
                            };
                            fourth[at] = (fourth[at] & !(mask << shift)) | ((raw & mask) << shift);
                        }
                    }
                }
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

    /// Clip-space transform for the vertex shader's push constants (shader.rs) and the viewport
    /// for a target `width`×`height` drawn at `scale`.
    ///
    /// The Xenos viewport (`PA_CL_VPORT_*`, the window offset, the pixel centre) becomes the
    /// Vulkan viewport: the shader leaves the title's clip space as it is (x mirrored when the
    /// x scale is negative: Vulkan viewports have no negative width; y by a negative height),
    /// so captures show meshes in the title's own space. It was folded into the position for
    /// the whole EDRAM-sized target instead, and RenderDoc's mesh view showed every mesh tiny
    /// and on its side in a 1120×2048 viewport. A viewport the core limits do not guarantee
    /// (degenerate or far out) keeps the folded form over the whole target.
    fn transform(
        bus: &mut dyn GpuBus,
        width: f32,
        height: f32,
        scale: f32,
    ) -> ([f32; 8], vk::Viewport) {
        let folded = Self::folded_transform(bus, width / scale, height / scale);
        let whole = vk::Viewport::default().width(width).height(height).max_depth(1.0);
        // Only projected positions with the x and y viewport scale and offset on, clipping on:
        // window-space positions (VTX_XY_FMT) or a disabled viewport have no window to map, and
        // with clipping off the title draws past the viewport (Xenos clips against its guard
        // band, not the viewport; the whole target is closer to that)
        let r = bus.registers();
        let vte = r.get(reg::PA_CL_VTE_CNTL);
        const XY_VIEWPORT: u32 = 0xF;
        if vte & XY_VIEWPORT != XY_VIEWPORT
            || (vte >> 8) & 1 != 0
            || r.get(PA_CL_CLIP_CNTL) & CLIP_DISABLE != 0
        {
            return (folded.0, whole);
        }
        let (sx, ox, sy, oy) = (folded.1, folded.2, folded.3, folded.4);
        let mut transform = folded.0;
        // Vulkan's guaranteed limits: viewport dimensions 4096, bounds [-8192, 8191]
        const MAX_DIMENSION: f32 = 4096.0;
        const BOUNDS: (f32, f32) = (-8192.0, 8191.0);
        let (vw, vh) = (2.0 * sx.abs() * scale, 2.0 * sy * scale);
        let (vx, vy) = ((ox - sx.abs()) * scale, (oy - sy) * scale);
        let fits = vw >= 1.0
            && vw <= MAX_DIMENSION
            && vh.abs() >= 1.0
            && vh.abs() <= MAX_DIMENSION
            && vx >= BOUNDS.0
            && vx + vw <= BOUNDS.1
            && vy.min(vy + vh) >= BOUNDS.0
            && vy.max(vy + vh) <= BOUNDS.1;
        if !fits {
            return (transform, whole);
        }
        transform[0] = sx.signum();
        transform[1] = 0.0;
        transform[2] = 1.0;
        transform[3] = 0.0;
        let viewport = vk::Viewport::default()
            .x(vx)
            .y(vy)
            .width(vw)
            .height(vh)
            .max_depth(1.0);
        (transform, viewport)
    }

    /// The transform with the Xenos viewport folded in for a whole target of `width`×`height`
    /// (unscaled), and the window-space scale and offset it folded: (sx, ox, sy, oy), offsets
    /// with the window offset and pixel centre.
    fn folded_transform(bus: &mut dyn GpuBus, width: f32, height: f32) -> ([f32; 8], f32, f32, f32, f32) {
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
        // The window offset moves geometry in window space when VTX_WINDOW_OFFSET_ENABLE is
        // set: titles render a frame that does not fit EDRAM in bands (NFS MW: 4x MSAA in
        // 256-row bands at offsets 0, -256, -512)
        let (wx, wy) = if r.get(reg::PA_SU_SC_MODE_CNTL) & VTX_WINDOW_OFFSET_ENABLE != 0 {
            window_offset(r.get(PA_SC_WINDOW_OFFSET))
        } else {
            (0, 0)
        };
        // PA_SU_VTX_CNTL PIX_CENTER 0: Direct3D's pixel centres at whole window coordinates,
        // Vulkan's at +0.5; geometry moves half a pixel to land on the same pixels (without
        // it a full-screen copy of the last frame shifted the picture half a pixel up-left
        // each frame: Beyond Good & Evil HD's loading spinner left a trail)
        let center = if r.get(PA_SU_VTX_CNTL) & PIX_CENTER_OPENGL == 0 { 0.5 } else { 0.0 };
        // A 2x MSAA surface is drawn with one sample a pixel, at its centre. The console
        // resolves depth from a sample a quarter pixel left of and below the centre: Gears of
        // War moves its 2x scene by (-1/4, +1/4) (viewport offsets 639.75, 360.25) so that
        // depth lands on the 1x pixel centres its light passes test against (GEQUAL, 1e-6 to
        // spare). Drawn at the centre, the scene's depth was a quarter pixel off and steep
        // triangles failed the light pass whole (blocks of light on Marcus)
        let msaa = (r.get(reg::RB_SURFACE_INFO) >> 16) & 3;
        let (sample_x, sample_y) = match msaa {
            MSAA_2X_SAMPLES => MSAA_2X_SAMPLE,
            _ => (0.0, 0.0),
        };
        // 4x stays at the centre until a title shows where its sample lies: a viewport offset
        // off whole pixels there (as Gears of War's 2x one) is that sign, said once
        if msaa == MSAA_4X_SAMPLES && (ox.fract() != 0.0 || oy.fract() != 0.0) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                eprintln!("warning: 4x MSAA viewport offset ({ox}, {oy}) off whole pixels: its depth sample may not lie at the centre (MSAA_2X_SAMPLE)")
            });
        }
        let (x_offset, y_offset) = (ox + wx as f32 + center - sample_x, oy + wy as f32 + center - sample_y);
        (
            [
                2.0 * sx / width,
                2.0 * x_offset / width - 1.0,
                2.0 * sy / height,
                2.0 * y_offset / height - 1.0,
                sz,
                oz,
                xy_as_is as f32,
                z_as_is as f32,
            ],
            sx,
            x_offset,
            sy,
            y_offset,
        )
    }

    /// A texture dump (`FREY_DUMP_TEXTURES`) written now: kept until the renderer was dropped,
    /// none were written when a run ended by its time limit
    fn write_dump((path, texels): (String, Vec<u8>)) {
        if let Some(directory) = std::path::Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(directory);
        }
        let _ = std::fs::write(&path, texels);
    }

    /// Whether the cached texture `key` was written since its copy: by its memory's write
    /// count when the bus keeps one (no lock), else `take_dirty`.
    fn texture_dirty(
        &self,
        bus: &mut dyn GpuBus,
        key: &(u32, u32, [u32; 3]),
        address: u32,
        bytes: u32,
    ) -> bool {
        match bus.range_version(address, bytes) {
            Some(version) => self.textures[key].version != Some(version),
            None => bus.take_dirty(address, bytes),
        }
    }

    /// Before a texture's memory is copied: writes from now on count (`GpuBus::watch`), and its
    /// write count now is the copy's (a write during the copy shows up at the next check).
    fn watch_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        key: &(u32, u32, [u32; 3]),
        address: u32,
        bytes: u32,
    ) {
        bus.watch(address, bytes);
        let version = bus.range_version(address, bytes);
        self.watched_version = version;
        if let Some(texture) = self.textures.get_mut(key) {
            texture.version = version;
        }
    }

    /// Copies the words of vertex fetch constant `constant`'s buffer the draw's vertices reach
    /// (`needed`, bounded by its size) into the upload buffer with their endianness applied,
    /// swapped while copying from guest memory when the bus lends it (no intermediate vector,
    /// no read of the mapped memory); returns their word offset in the upload buffer.
    /// Vertex fetch constant `constant`'s buffer, as far as `needed` words, for a draw: the
    /// push-constant slot base. From the vertex cache (`vertex_cache`) when the bus keeps page
    /// versions: copied there once and bound again while the memory is unchanged; else into
    /// the slot's upload buffer.
    fn upload_vertex_words(
        &mut self,
        bus: &mut dyn GpuBus,
        constant: u32,
        needed: u32,
    ) -> Result<u32, String> {
        let base = reg::FETCH_CONSTANTS + 2 * constant;
        let (first, second) = (bus.registers().get(base), bus.registers().get(base + 1));
        let (address, endian) = (first & !3, second & 3);
        let total = (second >> 2) & 0xFF_FFFF;
        let count = total.min(needed);
        let key = (address, endian);
        if let Some(entry) = self.vertex_cache.get(key) {
            if entry.words >= count && bus.range_version(address, entry.words * 4) == Some(entry.version) {
                self.vertex_cache.touch(key, self.submissions);
                self.vertex_copies_reused += 1;
                return Ok(shader::SLOT_IN_CACHE | entry.offset);
            }
        }
        // A whole buffer up to CACHE_WHOLE_WORDS (later draws of it fit), a larger one as far
        // as the next power of two of what this draw reads
        let words = if total <= CACHE_WHOLE_WORDS { total } else { count.next_power_of_two().min(total) };
        let cached = count > 0 && bus.range_version(address, words * 4).is_some();
        if cached {
            self.vertex_cache.release(self.retired);
            if let Some(offset) = self.vertex_cache.allocate(words, self.retired) {
                // Watched before the copy: a write during or after it changes the version
                bus.watch(address, words * 4);
                let version = bus.range_version(address, words * 4).unwrap_or(0);
                // SAFETY: the place lies inside the mapped cache buffer; no submission reads it
                // (new places only)
                let out = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.vertex_cache_buffer.mapped.expect("mapped").cast::<u32>().add(offset as usize),
                        words as usize,
                    )
                };
                match bus.physical_bytes(address, words as usize * 4) {
                    Some(source) => copy_swapped_words(source, out, endian),
                    None => out.copy_from_slice(&read_swapped_words(bus, address, words as usize, endian)),
                }
                self.vertex_words_copied += u64::from(words);
                let last_used = self.submissions;
                self.vertex_cache
                    .insert(key, vertex_cache::Entry { offset, words, version, last_used });
                return Ok(shader::SLOT_IN_CACHE | offset);
            }
        }
        self.vertex_words_copied += u64::from(count);
        let count = count as usize;
        let Some(source) = bus.physical_bytes(address, count * 4) else {
            let words = read_swapped_words(bus, address, count, endian);
            return Ok((self.upload(word_bytes(&words))? / 4) as u32);
        };
        let offset = self.reserve(count as u64 * 4)?;
        // SAFETY: reserved space inside the mapped buffer, 256-byte aligned; written only
        let out = unsafe {
            std::slice::from_raw_parts_mut(
                self.slot.upload.mapped.expect("mapped").add(offset as usize).cast::<u32>(),
                count,
            )
        };
        copy_swapped_words(source, out, endian);
        Ok((offset / 4) as u32)
    }

    fn vertex_words(bus: &mut dyn GpuBus, constant: u32, needed: u32) -> Result<Vec<u32>, String> {
        let base = reg::FETCH_CONSTANTS + 2 * constant;
        let (first, second) = (bus.registers().get(base), bus.registers().get(base + 1));
        let address = first & !3;
        let words = ((second >> 2) & 0xFF_FFFF).min(needed);
        let endian = second & 3;
        Ok(read_swapped_words(bus, address, words as usize, endian))
    }

    /// The image to sample for fetch constant `constant`: a resolve's output at its address, or
    /// the texture uploaded from guest memory (again when its pages were written).
    /// A 3D texture (SQ_TEX_2 for 3D: width - 1 in bits 0-10, height - 1 in 11-21, depth - 1
    /// in 22-31). Linear 8:8:8:8 only so far (NFS MW's 32x32x32 colour grading table); slices
    /// follow each other at the row pitch and their padded slice height.
    fn texture_volume(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        words: &[u32; 6],
        fetch: &FetchConstant,
    ) -> Result<vk::ImageView, String> {
        if fetch.format != FORMAT_8_8_8_8 || fetch.tiled {
            return Err(format!(
                "3D texture format {} tiled {}",
                fetch.format, fetch.tiled
            ));
        }
        let (width, height, depth) = (
            (words[2] & 0x7FF) + 1,
            ((words[2] >> 11) & 0x7FF) + 1,
            ((words[2] >> 22) & 0x3FF) + 1,
        );
        let pitch = fetch.pitch.max(width);
        // In u64 before the limit: 2048x2048x1024 wrapped to 0 in u32 and passed it
        let bytes = linear_volume_bytes(pitch, height, depth);
        if bytes > UPLOAD_BYTES / 2 {
            return Err(format!("3D texture {width}x{height}x{depth} too large"));
        }
        let bytes = bytes as u32;
        let swizzle_key = (words[3] >> 1) & 0xFFF;
        let key_words = [words[0], words[1], words[2]];
        // The dimension (words[5] bits 9-10) keys it too: a 1x1 2D and 1x1x1 3D texture at one
        // address otherwise shared an image view of the wrong type
        let key = (address, swizzle_key | ((words[5] >> 9) & 3) << 12, key_words);
        let cached = self
            .textures
            .get(&key)
            .is_some_and(|texture| texture.words == key_words && texture.bytes == bytes);
        if cached && !self.texture_dirty(bus, &key, address, bytes) {
            return Ok(self.textures[&key].image.view);
        }
        // Watched before the copy: a write during or after it shows up at the next check
        self.watch_texture(bus, &key, address, bytes);
        let mut source = vec![0u8; bytes as usize];
        bus.read_bytes(address, &mut source);
        frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
        let select: [u32; 4] = std::array::from_fn(|i| (swizzle_key >> (3 * i)) & 7);
        let texels = linear_volume_texels(&source, [width, height, depth], pitch, select);
        // Uploading records copies and barriers: outside any pass
        self.end_pass();
        let offset = self.upload(&texels)?;
        if !cached {
            if let Some(old) = self.textures.remove(&key) {
                self.garbage.images.push(old.image);
            }
            let image = self
                .context
                .image_3d(
                    width,
                    height,
                    depth,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                )
                .map_err(|e| e.to_string())?;
            barrier(
                self.context.vk(),
                self.command,
                &image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            self.textures.insert(
                key,
                Texture {
                    image,
                    words: key_words,
                    bytes,
                    version: self.watched_version,
                },
            );
        }
        let (device, command) = (self.context.vk(), self.command);
        let texture = &self.textures[&key];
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
                depth,
            });
        // SAFETY: recording a copy from our upload buffer into the texture
        unsafe {
            device.cmd_copy_buffer_to_image(
                command,
                self.slot.upload.buffer,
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

    /// A linear one-channel (FMT_8) texture uploaded as R8: rows copied, the fetch swizzle
    /// applied by the view (X is the channel; Y and Z read 0 and W 1, as R8 samples).
    #[allow(clippy::too_many_arguments)]
    /// A texture uploaded as its own texels (`texels`, row-major, `format`), not decoded to
    /// 8:8:8:8: 8-bit linear textures and 32-bit float tables. The fetch swizzle goes into the
    /// view.
    fn texture_single_channel(
        &mut self,
        texels: &[u8],
        format: vk::Format,
        replicate: bool,
        key: (u32, u32, [u32; 3]),
        key_words: [u32; 3],
        bytes: u32,
        cached: bool,
        fetch: &FetchConstant,
        swizzle: u32,
    ) -> Result<vk::ImageView, String> {
        let (width, height) = (fetch.width, fetch.height);
        if let Some(spec) = &self.texture_dump {
            if dump_wanted(spec, key.0, fetch.format) {
                let directory = spec.split(',').next().unwrap_or(spec);
                Self::write_dump((
                    format!(
                        "{directory}/texture-{:08x}-{width}x{height}-fmt{}-{}.raw",
                        key.0,
                        fetch.format,
                        DUMPED_TEXTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    ),
                    texels.to_vec(),
                ));
            }
        }
        self.end_pass();
        let offset = self.upload(texels)?;
        if !cached {
            if let Some(old) = self.textures.remove(&key) {
                self.garbage.images.push(old.image);
            }
            // One channel: every component reads it (as the 8-bit path above)
            let component = |select: u32| match select {
                0..=3 if replicate => vk::ComponentSwizzle::R,
                0 => vk::ComponentSwizzle::R,
                1 => vk::ComponentSwizzle::G,
                2 => vk::ComponentSwizzle::B,
                3 => vk::ComponentSwizzle::A,
                4 => vk::ComponentSwizzle::ZERO,
                _ => vk::ComponentSwizzle::ONE,
            };
            let components = vk::ComponentMapping {
                r: component(swizzle & 7),
                g: component((swizzle >> 3) & 7),
                b: component((swizzle >> 6) & 7),
                a: component((swizzle >> 9) & 7),
            };
            let image = self
                .context
                .image_mapped(
                    width,
                    height,
                    format,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    components,
                )
                .map_err(|e| e.to_string())?;
            barrier(
                self.context.vk(),
                self.command,
                &image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            self.textures.insert(
                key,
                Texture {
                    image,
                    words: key_words,
                    bytes,
                    version: self.watched_version,
                },
            );
        }
        let (device, command) = (self.context.vk(), self.command);
        let texture = &self.textures[&key];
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
                self.slot.upload.buffer,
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

    /// Copies from `source` (a view in SHADER_READ_ONLY_OPTIMAL) into the resolve output at
    /// `address` (`layer`: a view of one face of a cube instead) by drawing (`copy`): `area`
    /// of the destination from `area`'s origin moved by `delta` in the source.
    fn copy_by_drawing(
        &mut self,
        source: vk::ImageView,
        address: u32,
        layer: Option<vk::ImageView>,
        area: vk::Rect2D,
        delta: [i32; 2],
        scale: f32,
    ) -> Result<(), String> {
        if area.extent.width == 0 || area.extent.height == 0 {
            return Ok(());
        }
        self.end_pass();
        self.passes_begun[1] += 1;
        let set = match self.slot.copy_sets.get(&source) {
            Some(&set) => set,
            None => {
                let set = self
                    .copier
                    .set(self.context.vk(), self.slot.descriptor_pool, source, self.sampler)
                    .map_err(|e| e.to_string())?;
                self.slot.copy_sets.insert(source, set);
                set
            }
        };
        let (device, command) = (self.context.vk(), self.command);
        let (target, format) = match layer {
            // Cube faces: 8:8:8:8
            Some(view) => (view, vk::Format::R8G8B8A8_UNORM),
            None => {
                self.resolved_writes += 1;
                let resolved = self.resolved.get_mut(&address).expect("made");
                resolved.version = self.resolved_writes;
                // Only colour outputs are drawn into (`resolve` makes them so)
                if !crate::copy::FORMATS.contains(&resolved.image.format) {
                    return Err(format!(
                        "copy into a {:?} resolve output at {address:08X}",
                        resolved.image.format
                    ));
                }
                if resolved.layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                    image_barrier(
                        device,
                        command,
                        resolved.image.image,
                        resolved.image.aspect,
                        resolved.layout,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    );
                    resolved.layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                }
                (resolved.image.view, resolved.image.format)
            }
        };
        self.copier.record(device, command, set, target, format, area, delta, scale);
        // Its own pipeline layout and set were bound: draws bind theirs again
        self.last_binding = None;
        self.last_textures = None;
        Ok(())
    }

    /// The top-left `width` × `height` of the resolve output at `address` (in shader-read
    /// layout) as an image of its own, copied again after any resolve since the last copy
    fn cropped_texture(&mut self, address: u32, width: u32, height: u32, packed: bool) -> Result<vk::ImageView, String> {
        let key = (address, width, height, packed);
        let output = if packed { &self.packed_depth[&address] } else { &self.resolved[&address] };
        let resolves = output.version;
        let format = output.image.format;
        let source = output.image.view;
        if let Some(cropped) = self.cropped.get(&key) {
            if cropped.copied == resolves && cropped.image.format == format {
                return Ok(cropped.image.view);
            }
        }
        if !crate::copy::FORMATS.contains(&format) {
            return Ok(source);
        }
        self.end_pass();
        if self.cropped.get(&key).is_some_and(|c| c.image.format != format) {
            let old = self.cropped.remove(&key).expect("checked");
            self.garbage.images.push(old.image);
        }
        if !self.cropped.contains_key(&key) {
            let image = self
                .context
                .image(
                    width,
                    height,
                    format,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageAspectFlags::COLOR,
                )
                .map_err(|e| e.to_string())?;
            self.cropped.insert(key, Cropped { image, layout: vk::ImageLayout::UNDEFINED, copied: 0 });
        }
        let set = match self.slot.copy_sets.get(&source) {
            Some(&set) => set,
            None => {
                let set = self
                    .copier
                    .set(self.context.vk(), self.slot.descriptor_pool, source, self.sampler)
                    .map_err(|e| e.to_string())?;
                self.slot.copy_sets.insert(source, set);
                set
            }
        };
        let (device, command) = (self.context.vk(), self.command);
        let cropped = self.cropped.get_mut(&key).expect("made");
        image_barrier(
            device,
            command,
            cropped.image.image,
            cropped.image.aspect,
            cropped.layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        };
        self.copier.record(device, command, set, cropped.image.view, format, area, [0, 0], 1.0);
        image_barrier(
            device,
            command,
            cropped.image.image,
            cropped.image.aspect,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        cropped.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        cropped.copied = resolves;
        self.last_binding = None;
        self.last_textures = None;
        Ok(cropped.image.view)
    }

    /// Moves the resolve output at `address` aside (`parked`), by its format; one parked
    /// image of the same format there before goes away.
    fn park(&mut self, address: u32) {
        if let Some(old) = self.resolved.remove(&address) {
            if let Some(replaced) = self.parked.insert((address, old.image.format), old) {
                self.garbage.images.push(replaced.image);
            }
        }
    }

    /// After a resolve into `address`: its memory's write count from now on is the output's
    /// (`resolve_memory`). The bytes watched are the output's at 4 a texel (a 64-bit output
    /// is watched in its first half: a texture streamed over it writes from its start).
    fn note_resolve_memory(&mut self, bus: &mut dyn GpuBus, address: u32) {
        let Some(resolved) = self.resolved.get(&address) else {
            return;
        };
        let bytes = resolved.image.width.saturating_mul(resolved.image.height).saturating_mul(4).max(1);
        bus.watch(address, bytes);
        let version = bus.range_version(address, bytes);
        self.resolve_memory.insert(address, (bytes, version));
    }

    /// Whether the CPU wrote the memory of the resolve output at `address` since the resolve;
    /// if so the output (and one parked there) is dropped, so the texture there is read from
    /// memory again. Forza Horizon 2: after its level loads, textures streamed into memory that
    /// loading-screen resolves had used were drawn as those black outputs (live run black,
    /// a replay of the same frame, starting without outputs, fine).
    fn resolve_overwritten(&mut self, bus: &mut dyn GpuBus, address: u32) -> bool {
        let Some(&(bytes, version)) = self.resolve_memory.get(&address) else {
            return false;
        };
        let written = match version {
            Some(version) => bus.range_version(address, bytes) != Some(version),
            None => bus.take_dirty(address, bytes),
        };
        if !written {
            return false;
        }
        self.resolve_memory.remove(&address);
        if let Some(old) = self.resolved.remove(&address) {
            self.garbage.images.push(old.image);
        }
        if let Some(old) = self.packed_depth.remove(&address) {
            self.garbage.images.push(old.image);
        }
        let parked: Vec<_> = self.parked.keys().filter(|(at, _)| *at == address).copied().collect();
        for key in parked {
            if let Some(old) = self.parked.remove(&key) {
                self.garbage.images.push(old.image);
            }
        }
        self.overwritten_outputs += 1;
        self.last_binding = None;
        self.last_textures = None;
        true
    }

    /// Puts back the parked output at `address` of `format` if it has this size (the current
    /// one there is parked in its place); false if there is none to reuse.
    fn unpark(&mut self, address: u32, format: vk::Format, width: u32, height: u32) -> bool {
        let fits = self
            .parked
            .get(&(address, format))
            .is_some_and(|r| r.image.width == width && r.image.height == height);
        if !fits {
            return false;
        }
        let mut output = self.parked.remove(&(address, format)).expect("checked");
        self.park(address);
        self.resolved_writes += 1;
        output.version = self.resolved_writes;
        self.resolved.insert(address, output);
        true
    }

    /// A cube map whose six faces are resolve outputs (`size`² 32-bit texels each, one after
    /// another from 4 KB boundaries like uploaded cube maps): the faces copied into a cube
    /// image on the GPU, again whenever a resolve happened since. None when a face is missing.
    fn resolved_cube(&mut self, address: u32, size: u32) -> Result<Option<vk::ImageView>, String> {
        let stride = tiling::tiled_size_32(size, size).next_multiple_of(CUBE_FACE_ALIGNMENT);
        let faces: Vec<u32> = (0..crate::context::CUBE_FACES).map(|face| address + face * stride).collect();
        if !faces.iter().all(|face| {
            self.resolved
                .get(face)
                .is_some_and(|r| r.image.width == size && r.image.height == size)
        }) {
            return Ok(None);
        }
        // Copied again only when a face was written since (any resolve anywhere did it: the
        // six faces were drawn again for every draw sampling it after one)
        let versions: [u64; crate::context::CUBE_FACES as usize] =
            std::array::from_fn(|face| self.resolved[&faces[face]].version);
        if let Some(cube) = self.resolved_cubes.get(&address) {
            if cube.copied == versions {
                return Ok(Some(cube.image.view));
            }
        }
        // Draws and barriers: outside any pass
        self.end_pass();
        let old_layout = if self.resolved_cubes.contains_key(&address) {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT;
            let image = self
                .context
                .image_cube(size, vk::Format::R8G8B8A8_UNORM, usage)
                .map_err(|e| e.to_string())?;
            let mut faces = [vk::ImageView::null(); crate::context::CUBE_FACES as usize];
            for (layer, face) in faces.iter_mut().enumerate() {
                // SAFETY: a view of one layer of our image
                *face = unsafe {
                    self.context.vk().create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image.image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(vk::Format::R8G8B8A8_UNORM)
                            .subresource_range(
                                vk::ImageSubresourceRange::default()
                                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                                    .level_count(1)
                                    .base_array_layer(layer as u32)
                                    .layer_count(1),
                            ),
                        None,
                    )
                }
                .map_err(|e| e.to_string())?;
            }
            self.resolved_cubes.insert(
                address,
                ResolvedCube {
                    image,
                    faces,
                    copied: [0; crate::context::CUBE_FACES as usize],
                },
            );
            vk::ImageLayout::UNDEFINED
        };
        let (device, command) = (self.context.vk().clone(), self.command);
        barrier(
            &device,
            command,
            &self.resolved_cubes[&address].image,
            old_layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
        for (layer, face) in faces.iter().enumerate() {
            let resolved = self.resolved.get_mut(face).expect("checked");
            if resolved.layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                image_barrier(
                    &device,
                    command,
                    resolved.image.image,
                    resolved.image.aspect,
                    resolved.layout,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
                resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }
            let source = resolved.image.view;
            let target = self.resolved_cubes[&address].faces[layer];
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: size,
                    height: size,
                },
            };
            self.copy_by_drawing(source, address, Some(target), area, [0, 0], 1.0)?;
        }
        let cube = self.resolved_cubes.get_mut(&address).expect("made");
        barrier(
            &device,
            command,
            &cube.image,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        cube.copied = versions;
        let view = cube.image.view;
        Ok(Some(view))
    }

    fn texture(&mut self, bus: &mut dyn GpuBus, constant: u32) -> Result<vk::ImageView, String> {
        let base = reg::FETCH_CONSTANTS + 6 * constant;
        let words: [u32; 6] = std::array::from_fn(|i| bus.registers().get(base + i as u32));
        let fetch = FetchConstant::decode(&words);
        let address = frey_gpu::bus::physical_address(fetch.base);
        if (words[5] >> 9) & 3 == TEXTURE_DIMENSION_CUBE && is_square_cube(&words) {
            if let Some(view) = self.resolved_cube(address, fetch.width)? {
                return Ok(view);
            }
            if self.resolved.contains_key(&address) {
                self.ignored_note("cube texture over a resolve output not square-faced: blank cube");
                return Ok(self.blank_cube.view);
            }
        }
        self.resolve_overwritten(bus, address);
        let packed = fetch.format == FORMAT_8_8_8_8
            && self.resolved.get(&address).is_some_and(|r| {
                r.image.format == vk::Format::R32_SFLOAT
                    && self.packed_depth.get(&address).is_some_and(|p| p.version == r.version)
            });
        if packed {
            let image = &self.packed_depth[&address].image;
            if fetch.width < image.width || fetch.height < image.height {
                return self.cropped_texture(address, fetch.width, fetch.height, true);
            }
            return Ok(image.view);
        }
        if self
            .resolved
            .get(&address)
            .is_some_and(|r| r.layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        {
            self.end_pass();
        }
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
            let (width, height) = (resolved.image.width, resolved.image.height);
            // A texture smaller than the output (its pitch padded: Gears of War's 322-wide
            // bloom in a 352-wide output) samples its top-left part, not the whole image
            if fetch.width < width || fetch.height < height {
                return self.cropped_texture(address, fetch.width, fetch.height, false);
            }
            return Ok(self.resolved[&address].image.view);
        }
        // A texture inside a resolve output but not at its start is read from memory, which
        // may not hold that output (tiles of bands and float outputs are kept on the GPU):
        // named in the report (black "photo" effects)
        if let Some((&base, resolved)) = self.resolved.iter().find(|(&base, r)| {
            address > base && address < base + r.image.width * r.image.height * 4
        }) {
            let note = format!(
                "texture {address:08X} ({}x{} format {}) inside resolve output {base:08X} ({}x{})",
                fetch.width, fetch.height, fetch.format, resolved.image.width, resolved.image.height
            );
            self.ignored_note(&note);
        }
        // Elements: 8:8:8:8 texels, or 4×4 blocks of a compressed format
        let (block, element) = match fetch.format {
            FORMAT_8_8_8_8 => (1, 4),
            FORMAT_8 => (1, 1),
            FORMAT_24_8 => (1, 4),
            FORMAT_32_FLOAT => (1, 4),
            FORMAT_1_5_5_5 => (1, 2),
            FORMAT_2_10_10_10 => (1, 4),
            FORMAT_16 => (1, 2),
            FORMAT_8_8 => (1, 2),
            FORMAT_16_16_16_16_EXPAND => (1, 8),
            format => match frey_gpu::compressed::block_bytes(format) {
                Some(bytes) => (4, bytes),
                None => {
                    return Err(format!(
                        "texture format {format} ({}x{} at {address:08X})",
                        fetch.width, fetch.height
                    ))
                }
            },
        };
        // 1D and 3D textures lay out their size differently and need other image types:
        // dropped (with their draw) before any decoding
        let dimension = (words[5] >> 9) & 3;
        if dimension == TEXTURE_DIMENSION_3D {
            return self.texture_volume(bus, address, &words, &fetch);
        }
        // 1D: a row, sampled as a 2D texture one texel high (Fable II's 512×1 float tables;
        // the second coordinate cannot leave the row). Longer than the 2D size field: not yet
        if dimension == TEXTURE_DIMENSION_1D && fetch.height != 1 {
            return Err(format!("texture dimension 1D, {}x{}", fetch.width, fetch.height));
        }
        let (width, height) = (fetch.width, fetch.height);
        if width as u64 * height as u64 * 4 > UPLOAD_BYTES as u64 / 2 {
            return Err(format!("texture {width}x{height} larger than the upload buffer"));
        }
        let pitch = fetch.pitch.max(width);
        let (blocks_x, blocks_y) = (width.div_ceil(block), height.div_ceil(block));
        let pitch_blocks = pitch.div_ceil(block);
        // In u64 with the cube's faces before the limit: a wide pitch times six faces
        // wrapped in u32
        let face_bytes = if fetch.tiled {
            u64::from(tiling::tiled_size(pitch_blocks, blocks_y, element))
        } else {
            u64::from(pitch_blocks) * u64::from(blocks_y) * u64::from(element)
        };
        // Cube maps: six square faces one after another, each from a 4 KB boundary
        // (assumed; NFS MW's environment map)
        let cube = dimension == TEXTURE_DIMENSION_CUBE && width == height;
        let (faces, face_stride) = if cube {
            (crate::context::CUBE_FACES, face_bytes.next_multiple_of(u64::from(CUBE_FACE_ALIGNMENT)))
        } else {
            (1, face_bytes)
        };
        let bytes = face_stride * u64::from(faces - 1) + face_bytes;
        if bytes > UPLOAD_BYTES / 2 {
            return Err(format!("texture {width}x{height} ({bytes} bytes) larger than the upload buffer"));
        }
        let (bytes, face_stride) = (bytes as u32, face_stride as u32);
        let key_words = [words[0], words[1], words[2]];
        let swizzle_key = (words[3] >> 1) & 0xFFF;
        // The dimension (words[5] bits 9-10) keys it too: a 1x1 2D and 1x1x1 3D texture at one
        // address otherwise shared an image view of the wrong type
        let key = (address, swizzle_key | ((words[5] >> 9) & 3) << 12, key_words);
        let existing = self.textures.get(&key);
        let cached = existing
            .is_some_and(|texture| texture.words == key_words && texture.bytes == bytes);
        let reason = if existing.is_none() {
            0
        } else if !cached {
            1
        } else if self.texture_dirty(bus, &key, address, bytes) {
            2
        } else {
            return Ok(self.textures[&key].image.view);
        };
        self.upload_reasons[reason] += 1;
        // Large uploads by size and format, for the report (decoding is CPU work per upload)
        if width * height >= LARGE_TEXTURE_TEXELS {
            *self
                .ignored_fetch
                .entry(format!(
                    "large texture upload {width}x{height} format {} (reason {reason}) words {:08X?}",
                    fetch.format, words
                ))
                .or_default() += 1;
        }
        // Fields of the fetch constant (a2xx SQ_TEX_0/3) not applied yet: counted per upload
        let (sign, swizzle) = ((words[0] >> 2) & 0xFF, (words[3] >> 1) & 0xFFF);
        let (number_format, exp_adjust) = (words[3] & 1, ((words[3] >> 13) & 0x3F) as i32);
        const IDENTITY_SWIZZLE: u32 = 0 | 1 << 3 | 2 << 6 | 3 << 9;
        if fetch.format == FORMAT_24_8 {
            *self
                .ignored_fetch
                .entry("format 24_8 (depth) sampled as its top 8 bits".into())
                .or_default() += 1;
        }
        if dimension == TEXTURE_DIMENSION_CUBE && !cube {
            *self
                .ignored_fetch
                .entry("cube texture with non-square faces sampled as 2D".into())
                .or_default() += 1;
        }
        if (sign != 0 && sign & GAMMA_RGB_MASK != GAMMA_RGB) || number_format != 0 || exp_adjust != 0 {
            let exp_adjust = (exp_adjust << 26) >> 26;
            *self
                .ignored_fetch
                .entry(format!(
                    "format {} sign xyzw {:08b} num_format {number_format} exp_adjust {exp_adjust}",
                    fetch.format, sign
                ))
                .or_default() += 1;
        }
        // Watched before the copy: a write during or after it shows up at the next check
        self.watch_texture(bus, &key, address, bytes);
        let mut source = vec![0u8; bytes as usize];
        bus.read_bytes(address, &mut source);
        // FREY_DUMP_TEXTURES: the guest bytes too, as read (`.src`, pitch and tiling as the
        // fetch constant says)
        if let Some(spec) = self.texture_dump.as_ref().filter(|spec| dump_wanted(spec, address, fetch.format)) {
            let directory = spec.split(',').next().unwrap_or(spec);
            Self::write_dump((
                format!(
                    "{directory}/texture-{address:08x}-{width}x{height}-fmt{}-pitch{pitch}-tiled{}.src",
                    fetch.format,
                    fetch.tiled as u8
                ),
                source.clone(),
            ));
        }
        if element == 1 && !fetch.tiled && faces == 1 {
            let pitch = pitch as usize;
            let mut texels = Vec::with_capacity((width * height) as usize);
            for row in source.chunks(pitch).take(height as usize) {
                texels.extend_from_slice(&row[..width as usize]);
            }
            return self.texture_single_channel(
                &texels, vk::Format::R8_UNORM, true, key, key_words, bytes, cached, &fetch, swizzle,
            );
        }
        // 32-bit float: the words themselves, little-endian after the endian swap (Fable II's
        // 512×1 tables the CPU writes)
        if fetch.format == FORMAT_32_FLOAT && faces == 1 {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
            let mut texels = Vec::with_capacity((width * height * 4) as usize);
            for y in 0..height {
                for x in 0..width {
                    let index = if fetch.tiled {
                        tiling::tiled_offset(x, y, pitch, 4)
                    } else {
                        y * pitch + x
                    } as usize;
                    texels.extend_from_slice(&source[index * 4..index * 4 + 4]);
                }
            }
            return self.texture_single_channel(
                &texels, vk::Format::R32_SFLOAT, true, key, key_words, bytes, cached, &fetch, swizzle,
            );
        }
        // One 16-bit channel, in every component (as the 8-bit format)
        if fetch.format == FORMAT_16 && faces == 1 {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
            let mut texels = Vec::with_capacity((width * height * 2) as usize);
            for y in 0..height {
                for x in 0..width {
                    let index = if fetch.tiled {
                        tiling::tiled_offset(x, y, pitch, 2)
                    } else {
                        y * pitch + x
                    } as usize;
                    texels.extend_from_slice(&source[index * 2..index * 2 + 2]);
                }
            }
            return self.texture_single_channel(
                &texels,
                vk::Format::R16_UNORM,
                true,
                key,
                key_words,
                bytes,
                cached,
                &fetch,
                swizzle,
            );
        }
        // Four half floats: the texels themselves, in 16-bit order after the endian swap
        if fetch.format == FORMAT_16_16_16_16_EXPAND && faces == 1 {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
            let mut texels = Vec::with_capacity((width * height * 8) as usize);
            for y in 0..height {
                for x in 0..width {
                    let index = if fetch.tiled {
                        tiling::tiled_offset(x, y, pitch, 8)
                    } else {
                        y * pitch + x
                    } as usize;
                    texels.extend_from_slice(&source[index * 8..index * 8 + 8]);
                }
            }
            return self.texture_single_channel(
                &texels,
                vk::Format::R16G16B16A16_SFLOAT,
                false,
                key,
                key_words,
                bytes,
                cached,
                &fetch,
                swizzle,
            );
        }
        let face_texels = (width * height * 4) as usize;
        let mut texels = vec![0u8; face_texels * faces as usize];
        if fetch.format != FORMAT_24_8 {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
        }
        let (tail_x, tail_y) = match packed_base_offset(&words, width, height) {
            Some((x, y)) => {
                let block = if frey_gpu::compressed::block_bytes(fetch.format).is_some() { 4 } else { 1 };
                (x / block, y / block)
            }
            None => (0, 0),
        };
        if fetch.tiled && packed_tail_unknown(&words, width, height) {
            *self
                .ignored_fetch
                .entry(format!("base level {width}x{height} in a packed mip tail read at the tile's corner"))
                .or_default() += 1;
        }
        for face in 0..faces as usize {
        let source = &source[face * face_stride as usize..];
        let texels = &mut texels[face * face_texels..(face + 1) * face_texels];
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                let index = if fetch.tiled {
                    tiling::tiled_offset(bx + tail_x, by + tail_y, pitch_blocks, element)
                } else {
                    by * pitch_blocks + bx
                } as usize;
                let data = &source[index * element as usize..(index + 1) * element as usize];
                if element == 1 {
                    // 8: its one channel in every component, before the fetch swizzle. Fable
                    // II's font (identity swizzle) is white with the glyphs in alpha this way,
                    // red on black boxes with the value in X alone; NFS MW's movie planes
                    // (XXX1) read the same either way
                    let at = ((by * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[data[0]; 4]);
                    continue;
                }
                if fetch.format == FORMAT_8_8 {
                    // X in the low byte after the endian swap (component 0 lowest)
                    let at = ((by * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[data[0], data[1], 0, 0xFF]);
                    continue;
                }
                if fetch.format == FORMAT_1_5_5_5 {
                    // X in the low five bits, as packed vertex formats; W the top bit
                    let value = u16::from_le_bytes([data[0], data[1]]) as u32;
                    let five = |shift: u32| (((value >> shift) & 31) * 255 / 31) as u8;
                    let at = ((by * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[
                        five(0),
                        five(5),
                        five(10),
                        if value & 0x8000 != 0 { 255 } else { 0 },
                    ]);
                    continue;
                }
                if fetch.format == FORMAT_2_10_10_10 {
                    // X in the low ten bits (component 0 lowest, as the vertex format), W the
                    // top two; kept to 8 bits a channel like every memory texture here
                    let value = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
                    let ten = |shift: u32| (((value >> shift) & 0x3FF) * 255 / 0x3FF) as u8;
                    let at = ((by * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[ten(0), ten(10), ten(20), ((value >> 30) * 255 / 3) as u8]);
                    continue;
                }
                if fetch.format == FORMAT_24_8 {
                    // Depth 24 (high bits) and stencil 8: depth is not emulated yet, so its top
                    // 8 bits stand for it in every channel (counted in the report)
                    let at = ((by * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[data[0], data[0], data[0], 0xFF]);
                    continue;
                }
                if block == 1 {
                    // 8:8:8:8 after the endian swap: X in the least significant byte, as packed
                    // vertex formats (component 0 lowest); D3D's ARGB textures read it through
                    // a ZYXW fetch swizzle. NFS MW's car livery template is blue this way.
                    let at = ((by * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[data[0], data[1], data[2], data[3]]);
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
        }
        // The fetch swizzle (SQ_TEX_3 SWIZ_X..W: 0-3 a component, 4 zero, 5 one) over the
        // decoded X, Y, Z, W
        if swizzle != IDENTITY_SWIZZLE {
            let select: [u32; 4] = std::array::from_fn(|i| (swizzle >> (3 * i)) & 7);
            for texel in texels.chunks_exact_mut(4) {
                let base = [texel[0], texel[1], texel[2], texel[3]];
                for (out, &which) in texel.iter_mut().zip(&select) {
                    *out = match which {
                        0..=3 => base[which as usize],
                        4 => 0,
                        _ => 0xFF,
                    };
                }
            }
        }
        if let Some(spec) = &self.texture_dump {
            // `<dir>[,<hex address>]`: only that texture's uploads when an address is given
            if dump_wanted(spec, address, fetch.format) {
                let directory = spec.split(',').next().unwrap_or(spec);
                Self::write_dump((
                    format!(
                        "{directory}/texture-{address:08x}-{width}x{height}-fmt{}-{}.rgba",
                        fetch.format,
                        DUMPED_TEXTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    ),
                    texels.clone(),
                ));
            }
        }
        // Uploading records copies and barriers: outside any pass
        self.end_pass();
        let offset = self.upload(&texels)?;
        if !cached {
            if let Some(old) = self.textures.remove(&key) {
                self.garbage.images.push(old.image);
            }
            let usage = vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC;
            // Gamma channels (sign 3 on X, Y and Z: Gears of War's DXT colour textures) are
            // decoded to linear when sampled: an sRGB image (its alpha stays linear)
            let format = if sign & GAMMA_RGB_MASK == GAMMA_RGB {
                vk::Format::R8G8B8A8_SRGB
            } else {
                vk::Format::R8G8B8A8_UNORM
            };
            let image = if cube {
                self.context.image_cube(width, format, usage)
            } else {
                self.context.image_levels(
                    width,
                    height,
                    format,
                    usage,
                    vk::ImageAspectFlags::COLOR,
                    mip_levels(&words, width, height),
                )
            }
            .map_err(|e| e.to_string())?;
            barrier(
                self.context.vk(),
                command,
                &image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            self.textures.insert(
                key,
                Texture {
                    image,
                    words: key_words,
                    bytes,
                    version: self.watched_version,
                },
            );
        }
        let device = self.context.vk();
        let texture = &self.textures[&key];
        barrier(
            device,
            command,
            &texture.image,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(layers(vk::ImageAspectFlags::COLOR).layer_count(faces))
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        // SAFETY: recording a copy from our upload buffer into the texture
        unsafe {
            device.cmd_copy_buffer_to_image(
                command,
                self.slot.upload.buffer,
                texture.image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            )
        };
        if texture.image.levels > 1 {
            // Levels made from the base level on the GPU (Xenos's own mip chain, packed tail
            // included, is not read yet)
            crate::context::generate_mips(device, command, &texture.image);
        } else {
            barrier(
                device,
                command,
                &texture.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
        Ok(texture.image.view)
    }

    /// The sampler of fetch constant `words`: addressing (SQ_TEX_0 CLAMP_X/Y/Z), filters
    /// (SQ_TEX_3 XY_MAG/MIN, MIP), border color (SQ_TEX_5); made once per combination.
    fn sampler(&mut self, words: &[u32; 6]) -> Result<vk::Sampler, String> {
        let key = (words[0] >> 10) & 0x1FF
            | ((words[3] >> 19) & 0x3F) << 9
            | (words[5] & 3) << 15;
        if let Some(&sampler) = self.samplers.get(&key) {
            return Ok(sampler);
        }
        let address = |clamp: u32| match clamp {
            0 => vk::SamplerAddressMode::REPEAT,
            1 => vk::SamplerAddressMode::MIRRORED_REPEAT,
            // Mirror once: mirrored then clamped (MIRROR_CLAMP_TO_EDGE needs an extension)
            3 | 5 | 7 => vk::SamplerAddressMode::MIRRORED_REPEAT,
            6 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        };
        let filter = |bits: u32| match bits {
            0 => vk::Filter::NEAREST,
            _ => vk::Filter::LINEAR,
        };
        let (mag, min, mip) = ((words[3] >> 19) & 3, (words[3] >> 21) & 3, (words[3] >> 23) & 3);
        let border = match words[5] & 3 {
            1 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        };
        // SAMPLER: mip 0 point, 1 linear, 2 base map only
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(filter(mag))
            .min_filter(filter(min))
            .mipmap_mode(if mip == 0 {
                vk::SamplerMipmapMode::NEAREST
            } else {
                vk::SamplerMipmapMode::LINEAR
            })
            .address_mode_u(address((words[0] >> 10) & 7))
            .address_mode_v(address((words[0] >> 13) & 7))
            .address_mode_w(address((words[0] >> 16) & 7))
            .border_color(border)
            .max_lod(if mip == 2 { 0.0 } else { vk::LOD_CLAMP_NONE });
        // SAFETY: object creation with a valid info; destroyed in Drop
        let sampler = unsafe { self.context.vk().create_sampler(&info, None) }
            .map_err(|e| e.to_string())?;
        self.samplers.insert(key, sampler);
        Ok(sampler)
    }

    fn draw_color(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        // Index lists reused from draw to draw (no allocation per draw)
        let (mut indices, mut words) =
            (std::mem::take(&mut self.index_list), std::mem::take(&mut self.index_words));
        // Prepared again from the start when the upload buffer filled midway (`reserve`):
        // the second try begins in an empty buffer
        let mut result = Ok(());
        for _ in 0..2 {
            self.preparing_draw = true;
            result = self.draw_color_with(bus, draw, &mut indices, &mut words);
            self.preparing_draw = false;
            if !std::mem::take(&mut self.restart_draw) {
                break;
            }
            self.draws_restarted += 1;
        }
        (self.index_list, self.index_words) = (indices, words);
        result
    }

    fn draw_color_with(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        index_list: &mut Vec<u32>,
        index_words: &mut Vec<u32>,
    ) -> Result<(), String> {
        if !self.skip_shaders.is_empty() {
            let (vertex, pixel) = (
                format!("{:016x}", draw.vertex_hash),
                format!("{:016x}", draw.pixel_hash),
            );
            if self
                .skip_shaders
                .iter()
                .any(|prefix| vertex.starts_with(prefix) || pixel.starts_with(prefix))
            {
                return Ok(());
            }
        }
        // Debugging (env FREY_SKIP_T0_WIDTH=<w>): skip draws whose texture 0 has this width
        if let Some(width) = &debug().skip_t0_width {
            let words: [u32; 6] =
                std::array::from_fn(|i| bus.registers().get(reg::FETCH_CONSTANTS + i as u32));
            if FetchConstant::decode(&words).width.to_string() == *width {
                return Ok(());
            }
        }
        // A draw's uploads must land in one submission (their offsets are recorded); so must
        // the query its pass may open
        if self.upload_used > UPLOAD_BYTES / 2
            || (self.counting_samples && self.slot.queries_ended + 1 >= SAMPLE_QUERIES)
        {
            self.flush()?;
        }
        // The samples of this draw's pass are counted at its surface's MSAA (close_query)
        self.query_scale = 1 << ((bus.registers().get(reg::RB_SURFACE_INFO) >> 16) & 3).min(2);
        let depth = bus.registers().get(reg::RB_DEPTHCONTROL);
        let target_key = Self::color_target(bus)?;
        // EDRAM is one memory: a 4x MSAA surface (2×2 samples a pixel) covers the same tiles as
        // a surface without MSAA twice as wide and tall. When the wider one has an image
        // (colour or depth), the draw goes there at twice the scale. Beyond Good & Evil HD
        // clears its shadow maps this way: a 16-pixel strip as 1x, the rest as a 4x surface of
        // half the pitch, colour and depth (between casters); its 320×180 glow buffer too
        let (target_key, scale) = self.edram_alias(bus, target_key);
        // Counted here, listed in the report (a string per draw cost an allocation each)
        self.target_formats[(target_key.format & 0xF) as usize] += 1;
        // Bool constants 0x4900.. (8 words), loop constants 0x4908.. (32 words)
        let r = bus.registers();
        let targets_of = |formats: &[u32]| {
            (0..MAX_TARGETS)
                .filter(|&i| formats.contains(&((r.get(COLOR_INFO_REGISTERS[i]) >> 16) & 0xF)))
                .fold(0, |mask, i| mask | 1 << i)
        };
        let (float10_targets, unorm_targets) = (targets_of(&[3, 12]), targets_of(&[2, 10]));
        self.control = shader::ControlConstants {
            bools: std::array::from_fn(|i| r.get(BOOL_CONSTANTS + i as u32)),
            loops: std::array::from_fn(|i| r.get(LOOP_CONSTANTS + i as u32)),
            float10_targets,
            unorm_targets,
            // Debugging (env FREY_PATCH=<bits>, `shader::PATCH_*`) while the convention is settled
            patch: if draw.primitive() == primitive::QUAD_PATCH {
                // Quad patches by default (Fable II's terrain shader takes a whole grid cell
                // from each patch index, its two triangles from R1.x: 0 and 2 mirror (u, v);
                // drawn as triangles the cells came out half missing)
                shader::PATCH_ON
                    | debug().patch.unwrap_or(shader::PATCH_QUAD)
            } else {
                0
            },
        };
        let vertex = match self.shader(draw.vertex_shader, draw.vertex_hash, Stage::Vertex, 0, (0, 0)) {
            Ok(vertex) => vertex,
            Err(reason) => {
                // Debugging (env FREY_LOG_MEMEXPORT): the raw float constants of memory-export
                // vertex shaders' first draws
                static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if reason.contains("export 32")
                    && debug().log_memexport
                    && SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6
                {
                    let r = bus.registers();
                    let raw = |c: u32| -> Vec<u32> {
                        (0..4).map(|i| r.get(reg::FLOAT_CONSTANTS + 4 * c + i)).collect()
                    };
                    eprintln!(
                        "memexport vs {:016x} count {} C8 {:08X?} C9 {:08X?} C47 {:08X?}",
                        draw.vertex_hash,
                        draw.count(),
                        raw(8),
                        raw(9),
                        raw(47)
                    );
                }
                return Err(reason);
            }
        };
        // Exported memory is written before a draw that is not exporting reads anything:
        // records still on the GPU and those collected already (a flush in `reserve` collects
        // them without writing; they were skipped when nothing was pending). An exporting
        // draw gets the collected ones, which costs no wait (consecutive exporting draws
        // still wait for the GPU once)
        let exporting = self.shaders[&vertex]
            .as_ref()
            .is_ok_and(|shader| shader.translated.memexport);
        if !exporting && !(self.exports_pending.is_empty() && self.exports_ready.is_empty()) {
            self.settle_exports(bus)?;
        } else if exporting {
            for region in std::mem::take(&mut self.exports_ready) {
                self.apply_memory_exports(bus, &region);
            }
        }
        let interpolants = self.shaders[&vertex]
            .as_ref()
            .expect("ok")
            .translated
            .interpolants;
        let mut pixel = self.shader(draw.pixel_shader, draw.pixel_hash, Stage::Pixel, interpolants, (0, 0))?;
        // 3D and cube textures need their own translation (the constants say which they are)
        let mut kinds = (0u32, 0u32);
        let textures: &[u32] = match &self.shaders[&pixel] {
            Ok(shader) => &shader.translated.textures,
            Err(_) => &[],
        };
        for &constant in textures {
            let words: [u32; 6] = std::array::from_fn(|i| {
                bus.registers().get(reg::FETCH_CONSTANTS + 6 * constant + i as u32)
            });
            match (words[5] >> 9) & 3 {
                TEXTURE_DIMENSION_3D => kinds.0 |= 1 << constant,
                TEXTURE_DIMENSION_CUBE if is_square_cube(&words) => kinds.1 |= 1 << constant,
                _ => {}
            }
        }
        if kinds != (0, 0) {
            pixel = self.shader(draw.pixel_shader, draw.pixel_hash, Stage::Pixel, interpolants, kinds)?;
        }
        // Debugging (env FREY_LOG_DRAW_STATE): each distinct raster/depth state with its shaders
        if debug().log_draw_state {
            // As the shader dump names
            let dump_hash = |words: &[u32]| {
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                words.to_vec().hash(&mut hasher);
                hasher.finish()
            };
            let r = bus.registers();
            let line = format!(
                "draw state: vs {:016x} ps {:016x} const vs {:08X} ps {:08X} colorcontrol {:08X} alpharef {} blend {:08X} color {:08X} rt-regs {:08X?} mask {:08X} mode {:08X} depth {:08X} offset front {} {} back {} {}",
                dump_hash(draw.vertex_shader),
                dump_hash(draw.pixel_shader),
                r.get(SQ_VS_CONST),
                r.get(SQ_PS_CONST),
                r.get(reg::RB_COLORCONTROL),
                f32::from_bits(r.get(RB_ALPHA_REF)),
                r.get(reg::RB_BLEND_CONTROL),
                r.get(reg::RB_COLOR_INFO),
                (0x2000..0x2010).map(|i| r.get(i)).collect::<Vec<_>>(),
                r.get(reg::RB_COLOR_MASK),
                r.get(reg::PA_SU_SC_MODE_CNTL),
                r.get(reg::RB_DEPTHCONTROL),
                f32::from_bits(r.get(0x2380)),
                f32::from_bits(r.get(0x2381)),
                f32::from_bits(r.get(0x2382)),
                f32::from_bits(r.get(0x2383)),
            );
            let mut line = line;
            if let Some(Ok(shader)) = self.shaders.get(&pixel) {
                for &texture in &shader.translated.textures {
                    let words: [u32; 6] = std::array::from_fn(|i| {
                        r.get(reg::FETCH_CONSTANTS + 6 * texture + i as u32)
                    });
                    let f = FetchConstant::decode(&words);
                    line += &format!(
                        " | t{texture} fmt {} {}x{} dim {} {:08X?}",
                        f.format,
                        f.width,
                        f.height,
                        (words[5] >> 9) & 3,
                        words
                    );
                }
            }
            if !self.log.contains(&line) {
                self.log.push(line);
            }
        }
        // Debugging (env FREY_LOG_THREE_TEXTURE_DRAW): the pixel constants C240-C255 and the
        // fetch constants of the first draw whose pixel shader samples three textures
        if debug().log_three_texture_draw
            && !self.log.iter().any(|line| line.starts_with("three-texture"))
        {
            let textures = self.shaders[&pixel]
                .as_ref()
                .map(|shader| shader.translated.textures.clone())
                .unwrap_or_default();
            if textures.len() == 3 {
                let mut line = format!(
                    "three-texture draw, textures {textures:?}, blend {:08X} colorcontrol {:08X} mask {:X}",
                    bus.registers().get(reg::RB_BLEND_CONTROL),
                    bus.registers().get(reg::RB_COLORCONTROL),
                    bus.registers().get(reg::RB_COLOR_MASK)
                );
                for constant in (0..4u32).chain(240..256) {
                    let base = reg::FLOAT_CONSTANTS + 4 * (256 + constant);
                    let value: Vec<f32> = (0..4)
                        .map(|i| f32::from_bits(bus.registers().get(base + i)))
                        .collect();
                    line += &format!("\n  C{constant} = {value:?}");
                }
                for &texture in &textures {
                    let base = reg::FETCH_CONSTANTS + 6 * texture;
                    let words: Vec<String> = (0..6)
                        .map(|i| format!("{:08X}", bus.registers().get(base + i)))
                        .collect();
                    line += &format!("\n  t{texture} {}", words.join(" "));
                }
                self.log.push(line);
            }
        }
        let topology = Self::indices(bus, draw, index_words, index_list)?;
        let indices: &Vec<u32> = index_list;
        if indices.is_empty() {
            self.ignored_note(&format!("draw without indices skipped (primitive {})", draw.primitive()));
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
        let blend: [u32; MAX_TARGETS] = std::array::from_fn(|target| {
            if colorcontrol & (1 << 5) != 0 {
                return 0;
            }
            let control = bus.registers().get(BLEND_REGISTERS[target]) & 0x1FFF_1FFF;
            // ONE, ADD, ZERO for color and alpha = no blending
            if control == 0x0000_0001 | (0x0000_0001 << 16) {
                0
            } else {
                control
            }
        });
        // Targets 1-3 are bound up to the last one RB_COLOR_MASK enables
        let color_mask = if self.depth_only {
            0
        } else {
            bus.registers().get(reg::RB_COLOR_MASK) & 0xFFFF
        };
        let mut targets = (1..MAX_TARGETS as u32)
            .rev()
            .find(|&target| (color_mask >> (4 * target)) & 0xF != 0)
            .map_or(1, |target| target + 1);
        // A target at the same EDRAM place as an earlier one is that one: bound once (the same
        // image as two attachments of a pass is undefined; Beyond Good & Evil HD's clear
        // rectangle enables all four masks with every RB_COLOR_INFO 0, and cleared nothing)
        let mut keys = [None; MAX_TARGETS];
        for index in 0..targets as usize {
            // The pass has one sample layout: a 4x surface aliased as 1x expands every
            // attachment, not just RT0. A narrow MRT otherwise clips the entire render
            // area to half its width (Forza's screen-wide lighting mask clear).
            let mut key = Self::color_target_at(bus, index)?;
            key.pitch *= scale;
            if keys[..index].contains(&Some(key)) {
                targets = index as u32;
                break;
            }
            keys[index] = Some(key);
        }
        let color_mask = color_mask & ((1u32 << (4 * targets)) - 1);
        let mut formats = [0u32; MAX_TARGETS];
        for (format, key) in formats.iter_mut().zip(keys.iter()).take(targets as usize) {
            *format = key.map_or(0, |key| key.format);
        }
        let key = PipelineKey {
            formats,
            clip_disabled: bus.registers().get(PA_CL_CLIP_CNTL) & CLIP_DISABLE != 0,
            vertex,
            pixel,
            blend,
            targets,
            color_mask,
            // Rectangles have no facing to cull
            cull: if rectangles {
                0
            } else {
                bus.registers().get(reg::PA_SU_SC_MODE_CNTL) & 0x7
            },
            topology: topology.as_raw(),
            depth: bus.registers().get(reg::RB_DEPTHCONTROL) & (DEPTH_ENABLE | DEPTH_WRITE | 0x70 | STENCIL_FIELDS),
        };
        // Debugging (env FREY_DEBUG_RASTER): "nocull" draws both faces, "always" passes
        // every depth test
        let mut key = key;
        // FREY_DEBUG_RASTER_VS=<hash prefix>: only that vertex shader's draws
        if let Some(debug) = debug().raster.as_ref().filter(|_| {
            std::env::var("FREY_DEBUG_RASTER_VS")
                .ok()
                .is_none_or(|prefix| format!("{:016x}", draw.vertex_hash).starts_with(&prefix))
        }) {
            if debug.contains("nocull") {
                key.cull &= !3;
            }
            // "always" for every draw, "always4" / "always5" for colour / depth-only ones
            let always = if debug.contains("always4") {
                !self.depth_only
            } else if debug.contains("always5") {
                self.depth_only
            } else {
                debug.contains("always")
            };
            if always {
                key.depth = (key.depth & !0x70) | (7 << 4);
            }
        }
        // Debugging: a shown register (FREY_PS_SHOW) is written as it is, not blended
        if std::env::var("FREY_PS_SHOW_HASH").is_ok_and(|prefix| format!("{:016x}", draw.pixel_hash).starts_with(&prefix)) {
            key.blend = [0; MAX_TARGETS];
        }
        let pipeline = self.pipeline(key, topology)?;
        // Uploads: constants, vertex buffers, indices, textures
        // The whole constant block is reserved (the binding covers it), only the constants
        // the two shaders read are written: vertex from 0, pixel from STAGE_CONSTANTS
        let constants_offset = {
            let read = |key: u64| {
                self.shaders[&key]
                    .as_ref()
                    .map_or(0, |shader| shader.translated.constants)
            };
            let (vertex_read, pixel_read) = (read(vertex), read(pixel));
            let registers = bus.registers();
            // The alpha test (shader::ALPHA_TEST_VECTOR)
            let control = registers.get(reg::RB_COLORCONTROL);
            let function = if control & ALPHA_TEST_ENABLE != 0 {
                control & ALPHA_FUNCTION_MASK
            } else {
                ALPHA_FUNCTION_ALWAYS
            };
            let reference = f32::from_bits(registers.get(RB_ALPHA_REF));
            let test = [function as f32, reference, 0.0, 0.0].map(f32::to_bits);
            let vertex_constants = registers.range(reg::FLOAT_CONSTANTS, vertex_read * 4);
            let pixel_constants =
                registers.range(reg::FLOAT_CONSTANTS + shader::STAGE_CONSTANTS * 4, pixel_read * 4);
            match &self.last_constants {
                Some(last)
                    if last.submission == self.submissions
                        && last.test == test
                        && last.vertex[..] == *vertex_constants
                        && last.pixel[..] == *pixel_constants =>
                {
                    self.constants_reused += 1;
                    last.offset
                }
                _ => {
                    // The previous block's vectors refilled (no allocation per draw)
                    let (mut vertex_copy, mut pixel_copy) = match self.last_constants.take() {
                        Some(last) => (last.vertex, last.pixel),
                        None => (Vec::new(), Vec::new()),
                    };
                    vertex_copy.clear();
                    vertex_copy.extend_from_slice(vertex_constants);
                    pixel_copy.clear();
                    pixel_copy.extend_from_slice(pixel_constants);
                    let (vertex_constants, pixel_constants) = (vertex_copy, pixel_copy);
                    let offset = self.reserve(u64::from(shader::UNIFORM_VECTORS) * 16)?;
                    self.write_upload(
                        offset + u64::from(shader::ALPHA_TEST_VECTOR) * 16,
                        word_bytes(&test),
                    );
                    self.write_upload(offset, word_bytes(&vertex_constants));
                    self.write_upload(
                        offset + u64::from(shader::STAGE_CONSTANTS) * 16,
                        word_bytes(&pixel_constants),
                    );
                    self.last_constants = Some(LastConstants {
                        submission: self.submissions,
                        offset,
                        test,
                        vertex: vertex_constants,
                        pixel: pixel_constants,
                    });
                    offset
                }
            }
        };
        // The vertex layout in arrays (the shader map is borrowed again below)
        let translated = &self.shaders[&vertex].as_ref().expect("ok").translated;
        let slot_count = translated.vertex_slots.len().min(shader::VERTEX_SLOTS);
        let copy = |from: &[u32]| {
            let mut array = [0u32; shader::VERTEX_SLOTS];
            array[..slot_count].copy_from_slice(&from[..slot_count]);
            array
        };
        let (vertex_slots_array, vertex_words, strides_array, position) = (
            copy(&translated.vertex_slots),
            copy(&translated.vertex_words),
            copy(&translated.vertex_strides),
            translated.position_fetch,
        );
        let (vertex_slots, strides) = (&vertex_slots_array[..slot_count], &strides_array[..slot_count]);
        let position_format = translated.position_format;
        let position_signed = translated.position_signed;
        let vertices = indices.iter().max().map_or(0, |&max| max + 1);
        let needed = |slot: usize| vertices.saturating_mul(vertex_words[slot].max(strides[slot]));
        // Vertex words go straight from guest memory into the upload buffer, swapped on the
        // way (one copy); rectangle lists change them and draw dumps print them first
        let direct = !rectangles && debug().dump_draw.is_none();
        // Broken meshes show as positions that are not finite or far out: each vertex shader's
        // first draw is checked (its first vertices) and suspicious ones named in the report
        if let Some((slot, offset)) = position {
            if slot < vertex_slots.len() && self.positions_checked.insert(draw.vertex_hash, ()).is_none() {
                self.check_positions(bus, draw, vertex_slots[slot], strides[slot], offset, position_format, vertices)?;
            }
        }
        let mut data = Vec::with_capacity(vertex_slots.len());
        if !direct {
            for (slot, &constant) in vertex_slots.iter().enumerate() {
                data.push(Self::vertex_words(bus, constant, needed(slot))?);
            }
        }
        // Debugging (env FREY_DUMP_DRAW=<pixel shader hash prefix>,<path>[,<first>-<last>]):
        // such draws' indices, vertex words per slot and vertex constants C0-C31 as text (only
        // draws numbered first..=last when given, as the frame draw log numbers them)
        if let Some(spec) = &debug().dump_draw {
            let mut parts = spec.splitn(3, ',');
            let (prefix, path) = (parts.next().unwrap_or(""), parts.next());
            let in_range = parts.next().and_then(|r| r.split_once('-')).is_none_or(|(a, b)| {
                (a.parse().unwrap_or(0)..=b.parse().unwrap_or(u64::MAX)).contains(&self.draws)
            });
            if let Some(path) = path.filter(|_| in_range) {
                // Every such draw numbered in a ring of 400 files (`path` is a directory): the
                // last ones made are left
                static DUMPED: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(0);
                // The renderer's pixel shader hash (as FREY_SKIP_SHADER and the draw log)
                if format!("{:016x}", draw.pixel_hash).starts_with(prefix)
                    || format!("{:016x}", draw.vertex_hash).starts_with(prefix)
                {
                    let number = DUMPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 400;
                    let path = format!("{path}/draw-{number:04}.txt");
                    let path = path.as_str();
                    let mut text = format!(
                        "indices {:?}\nvs {:016x} t0 {:08X} window {:08X} frame {}\nviewport {:?} vte {:08X} surface {:08X} scissor {:08X} {:08X}\n",
                        indices,
                        draw.vertex_hash,
                        bus.registers().get(reg::FETCH_CONSTANTS + 1),
                        bus.registers().get(0x2080),
                        self.draws,
                        (0x210F..0x2115).map(|r| f32::from_bits(bus.registers().get(r))).collect::<Vec<_>>(),
                        bus.registers().get(0x2206),
                        bus.registers().get(reg::RB_SURFACE_INFO),
                        bus.registers().get(PA_SC_WINDOW_SCISSOR_TL),
                        bus.registers().get(PA_SC_WINDOW_SCISSOR_BR),
                    );
                    for (slot, words) in data.iter().enumerate() {
                        let constant = vertex_slots[slot];
                        let base = reg::FETCH_CONSTANTS + (constant / 3) * 6 + (constant % 3) * 2;
                        text += &format!(
                            "slot {slot} fetch {constant} [{:08X} {:08X}] stride {} words {:?}\n",
                            bus.registers().get(base),
                            bus.registers().get(base + 1),
                            strides[slot],
                            words
                        );
                    }
                    text += &format!("index offset {:08X}\n", bus.registers().get(reg::VGT_INDX_OFFSET));
                    // Every texture fetch constant the two shaders read
                    for (stage, key) in [("vs", vertex), ("ps", pixel)] {
                        if let Some(Ok(shader)) = self.shaders.get(&key) {
                            for &constant in &shader.translated.textures {
                                let base = reg::FETCH_CONSTANTS + 6 * constant;
                                let words: [u32; 6] =
                                    std::array::from_fn(|i| bus.registers().get(base + i as u32));
                                let f = FetchConstant::decode(&words);
                                text += &format!(
                                    "{stage} t{constant} fmt {} {}x{} at {:08X} words {:08X?}\n",
                                    f.format,
                                    f.width,
                                    f.height,
                                    frey_gpu::bus::physical_address(f.base),
                                    words
                                );
                            }
                        }
                    }
                    for constant in 0..512u32 {
                        let base = reg::FLOAT_CONSTANTS + 4 * constant;
                        let value: Vec<f32> = (0..4)
                            .map(|i| f32::from_bits(bus.registers().get(base + i)))
                            .collect();
                        text += &format!("c{constant} {value:?}\n");
                    }
                    let _ = std::fs::write(path, text);
                }
            }
        }
        let indices: std::borrow::Cow<[u32]> = if rectangles {
            std::borrow::Cow::Owned(Self::expand_rectangles(indices, &mut data, strides, position, position_format, position_signed)?)
        } else {
            std::borrow::Cow::Borrowed(indices.as_slice())
        };
        let mut slots = [0u32; shader::VERTEX_SLOTS];
        // Word offsets in the whole upload buffer (the vertex binding covers all of it)
        if direct {
            // From index 0, as far as the highest index needs: copying from the draw's lowest
            // index only (38 % fewer words in a Fable II level) broke Fable's characters, whose
            // shaders fetch below it (11334c3, reverted)
            for (slot, &constant) in vertex_slots.iter().enumerate() {
                slots[slot] = self.upload_vertex_words(bus, constant, needed(slot))?;
            }
        }
        for (slot, words) in data.iter().enumerate() {
            let offset = self.upload(word_bytes(words))?;
            slots[slot] = (offset / 4) as u32;
        }
        let index_offset = self.upload(word_bytes(&indices))?;
        // Memory export: room for every vertex's records, zeroed (eA 0: not written)
        let memexport = self.shaders[&vertex]
            .as_ref()
            .is_ok_and(|shader| shader.translated.memexport);
        let memexport_region = if memexport {
            let vertices = indices.iter().copied().max().map_or(0, |m| u64::from(m) + 1);
            let bytes = vertices
                * u64::from(shader::MEMEXPORT_DATA * shader::MEMEXPORT_RECORD_WORDS * 4);
            if bytes > UPLOAD_BYTES / 4 {
                return Err(format!("memory export of {vertices} vertices too large"));
            }
            let bytes = bytes as usize;
            let offset = self.upload(&vec![0u8; bytes])?;
            slots[shader::MEMEXPORT_SLOT] = (offset / 4) as u32;
            Some((offset, bytes))
        } else {
            None
        };
        // The pixel shader's texture constants, in an array (the shader map is used below)
        let (texture_list, texture_count) = {
            let translated = &self.shaders[&pixel].as_ref().expect("ok").translated.textures;
            let count = translated.len().min(TEXTURE_SLOTS as usize);
            let mut list = [0u32; TEXTURE_SLOTS as usize];
            list[..count].copy_from_slice(&translated[..count]);
            (list, count)
        };
        let textures = &texture_list[..texture_count];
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
                key.blend[0],
                described.join(", ")
            ));
        }
        // Debugging: FREY_SKIP_TEXTURE=<physical hex> drops draws sampling that address
        if let Some(skip) = &debug().skip_texture {
            let skip = u32::from_str_radix(&skip, 16).unwrap_or(0);
            for &constant in textures {
                let base = bus.registers().get(reg::FETCH_CONSTANTS + 6 * constant + 1) & !0xFFF;
                if frey_gpu::bus::physical_address(base) == skip {
                    return Ok(());
                }
            }
        }
        let mut views = [(vk::ImageView::null(), vk::Sampler::null()); TEXTURE_SLOTS as usize];
        for (slot, &constant) in textures.iter().enumerate() {
            let base = reg::FETCH_CONSTANTS + 6 * constant;
            let words: [u32; 6] = std::array::from_fn(|i| bus.registers().get(base + i as u32));
            let view = self.texture(bus, constant)?;
            views[slot] = (view, self.sampler(&words)?);
        }
        // The vertex shader's textures from their own slots
        let vertex_textures = self.shaders[&vertex]
            .as_ref()
            .map(|shader| shader.translated.textures.clone())
            .unwrap_or_default();
        for (index, &constant) in vertex_textures.iter().enumerate() {
            let slot = (shader::VERTEX_TEXTURE_FIRST as usize + index).min(TEXTURE_SLOTS as usize - 1);
            let base = reg::FETCH_CONSTANTS + 6 * constant;
            let words: [u32; 6] = std::array::from_fn(|i| bus.registers().get(base + i as u32));
            let view = self.texture(bus, constant)?;
            views[slot] = (view, self.sampler(&words)?);
        }
        let (width, height) = (target_key.pitch as f32, TARGET_HEIGHT as f32);
        let (transform, viewport) = Self::transform(bus, width, height, scale as f32);
        let scissor = {
            let r = bus.registers();
            let (tl, br) = (
                r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
                r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
            );
            // The window scissor moves with the window offset unless TL bit 31 disables it
            let (wx, wy) = if tl & SCISSOR_WINDOW_OFFSET_DISABLE == 0 {
                window_offset(r.get(PA_SC_WINDOW_OFFSET))
            } else {
                (0, 0)
            };
            let shift = |v: u32, by: i32| (v as i32 + by).max(0) as u32;
            let (x0, y0) = (shift(tl & 0x7FFF, wx) * scale, shift((tl >> 16) & 0x7FFF, wy) * scale);
            let (x1, y1) = (shift(br & 0x7FFF, wx) * scale, shift((br >> 16) & 0x7FFF, wy) * scale);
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
            let r = bus.registers();
            let note = format!(
                "draw with an empty scissor skipped: vs {:08x}{} ps {:08x} tl {:08X} br {:08X} window {:08X} surface {:08X}",
                draw.vertex_hash >> 32,
                if exporting { " (memory export)" } else { "" },
                draw.pixel_hash >> 32,
                r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
                r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
                r.get(PA_SC_WINDOW_OFFSET),
                r.get(reg::RB_SURFACE_INFO),
            );
            self.ignored_note(&note);
            return Ok(());
        }
        // Descriptor set: one per set of texture views in this submission
        let texture_views: [(vk::ImageView, vk::Sampler); TEXTURE_SLOTS as usize] =
            std::array::from_fn(|slot| match views[slot] {
                (view, sampler) if view != vk::ImageView::null() => (view, sampler),
                _ => (self.blank.view, self.sampler),
            });
        let set = match self.slot.sets.get(&texture_views) {
            Some(&set) => set,
            None => {
                let set = self.make_set(&texture_views)?;
                self.slot.sets.insert(texture_views, set);
                set
            }
        };
        let buffer_set = self.buffer_set()?;
        let depth_view = self.depth_target(bus, target_key.pitch, DEPTH_LAYOUT)?;
        let stencil = [RB_STENCILREFMASK, RB_STENCILREFMASK_BF].map(|register| bus.registers().get(register));
        // Reuse the same scaled and deduplicated keys used to build the pipeline.
        let bound = keys;
        for target in bound.iter().flatten() {
            self.transition(*target, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
        }
        // Colour attachments in an array (at most MAX_TARGETS), only read when a pass begins
        let mut attachments = [vk::RenderingAttachmentInfo::default(); MAX_TARGETS];
        let mut attachment_count = 0;
        for target in bound.iter().flatten() {
            attachments[attachment_count] = vk::RenderingAttachmentInfo::default()
                .image_view(self.targets[target].image.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            attachment_count += 1;
        }
        let attachments = &attachments[..attachment_count];
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(depth_view)
            .image_layout(DEPTH_LAYOUT)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let area_width = bound.iter().flatten().map(|target| target.pitch).min().unwrap_or(target_key.pitch);
        let pass_key = (bound, bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF);
        // Rows the pass covers: down to the lowest row its draws' scissors have reached, no
        // further than its surfaces hold in EDRAM before the next surface of the pass begins
        // (a pass of one surface is bounded by the scissors alone), and never above the draw's
        // own scissor (a title writing past the next base)
        let bottom = (scissor.offset.y.max(0) as u32 + scissor.extent.height).min(TARGET_HEIGHT);
        let layout = Self::edram_rows(bus, &bound, pass_key.1, scale);
        let area_height = {
            let reached = self.pass_heights.entry(pass_key).or_insert(0);
            *reached = (*reached).max(bottom);
            (*reached).min(layout).max(bottom)
        };
        if self.pass != Some(pass_key) || area_height > self.pass_height {
            // Closes the pass's query too
            self.end_pass();
        }
        let depth_offset = self.polygon_offset(bus);
        let device = self.context.vk();
        let command = self.command;
        // PA_SU_POINT_SIZE: half the point's height (bits 0-15) and width (16-31), 12.4 fixed
        // point (a2xx rnndb); points are drawn square, as wide as the register says
        let point_size = ((bus.registers().get(PA_SU_POINT_SIZE) >> 16) as f32 / 16.0 * 2.0).max(1.0);

        let mut push = [0u8; shader::PUSH_BYTES as usize];
        for (chunk, value) in push.chunks_exact_mut(4).zip(
            transform
                .iter()
                .map(|v| v.to_le_bytes())
                .chain(slots.iter().map(|v| v.to_le_bytes()))
                .chain([point_size, depth_offset, 0.0, 0.0].map(f32::to_le_bytes)),
        ) {
            chunk.copy_from_slice(&value);
        }
        // SAFETY: recording a draw with resources that live until the submission ends
        unsafe {
            if self.pass != Some(pass_key) {
                if self.pass.take().is_some() {
                    device.cmd_end_rendering(command);
                }
                device.cmd_begin_rendering(
                    command,
                    &vk::RenderingInfo::default()
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D::default(),
                            extent: vk::Extent2D {
                                // Within every attachment: a second target of half the pitch
                                // (Fable II, 640 beside 1280) made the area larger than it
                                width: area_width,
                                height: area_height,
                            },
                        })
                        .layer_count(1)
                        .color_attachments(attachments)
                        .depth_attachment(&depth_attachment)
                        .stencil_attachment(&depth_attachment),
                );
                self.pass = Some(pass_key);
                self.pass_height = area_height;
                *self.area_heights.entry(area_height).or_default() += 1;
                self.passes_begun[0] += 1;
            }
            if self.counting_samples && !self.slot.query_open {
                let flags = if self.context.device.precise_occlusion {
                    vk::QueryControlFlags::PRECISE
                } else {
                    vk::QueryControlFlags::empty()
                };
                device.cmd_begin_query(command, self.slot.query_pool, self.slot.queries_ended, flags);
                self.slot.query_open = true;
            }
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
            // Set 0 (two buffers) when the constant block moved; set 1 (the textures) only
            // when they changed: binding set 0 leaves set 1 bound (one pipeline layout)
            let binding = (self.submissions, buffer_set, constants_offset as u32);
            if self.last_binding == Some(binding) {
                self.binds_skipped += 1;
            } else {
                device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipeline_layout,
                    0,
                    &[buffer_set],
                    &[constants_offset as u32],
                );
                self.last_binding = Some(binding);
            }
            if self.last_textures != Some((self.submissions, set)) {
                device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipeline_layout,
                    shader::TEXTURE_SET,
                    &[set],
                    &[],
                );
                self.last_textures = Some((self.submissions, set));
            }
            device.cmd_push_constants(
                command,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                &push,
            );
            device.cmd_set_viewport(command, 0, &[viewport]);
            device.cmd_set_scissor(command, 0, &[scissor]);
            // Without BACKFACE_ENABLE back faces take the front face's state (`stencil_states`)
            let back = if key.depth & STENCIL_BACKFACE != 0 { stencil[1] } else { stencil[0] };
            for (faces, value) in [(vk::StencilFaceFlags::FRONT, stencil[0]), (vk::StencilFaceFlags::BACK, back)] {
                device.cmd_set_stencil_reference(command, faces, value & 0xFF);
                device.cmd_set_stencil_compare_mask(command, faces, (value >> 8) & 0xFF);
                device.cmd_set_stencil_write_mask(command, faces, (value >> 16) & 0xFF);
            }
            device.cmd_bind_index_buffer(
                command,
                self.slot.upload.buffer,
                index_offset,
                vk::IndexType::UINT32,
            );
            device.cmd_draw_indexed(command, indices.len() as u32, 1, 0, 0, 0);
            // Debugging (env FREY_LOG_SAMPLES): the occlusion query each counted draw lands in
            if debug().log_samples && self.slot.query_open {
                eprintln!(
                    "sample draw {} query {} first index {}",
                    self.draws,
                    self.slot.queries_ended,
                    indices.first().copied().unwrap_or(0)
                );
            }
            if debug().no_pass_batch {
                self.end_pass();
            }
        }
        self.draws += 1;
        if let Some((draws, dir)) = &debug().dump_after_draw {
            if draws.contains(&(self.draws - 1)) {
                let depth_base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
                self.dump_targets(target_key, (depth_base, target_key.pitch), &format!("{dir}/draw-{}", self.draws - 1))?;
            }
        }
        if let Some((x, y, frame)) = debug().pixel_history {
            if frame.is_none_or(|frame| frame == self.frames) {
                let what = format!(
                    "draw {} vs {:08x} ps {:08x} mode {:X} target {:03X}/{} fmt {} depth {:08X} blend {:08X} mask {:X} surface {:08X} depthinfo {:08X} colorinfo {:08X?}",
                    self.draws - 1,
                    draw.vertex_hash >> 32,
                    draw.pixel_hash >> 32,
                    bus.registers().get(reg::RB_MODECONTROL) & 7,
                    target_key.base,
                    target_key.pitch,
                    target_key.format,
                    bus.registers().get(reg::RB_DEPTHCONTROL),
                    bus.registers().get(0x2201),
                    bus.registers().get(reg::RB_COLOR_MASK),
                    bus.registers().get(reg::RB_SURFACE_INFO),
                    bus.registers().get(reg::RB_DEPTH_INFO),
                    COLOR_INFO_REGISTERS.map(|r| bus.registers().get(r)),
                );
                let depth_base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
                let depth = self.pixel_history_depth(bus, (depth_base, target_key.pitch), x, y)?;
                self.pixel_history_sample(target_key, x, y, &what, &depth)?;
            }
        }
        // Memory export: the records go into memory before a later draw or resolve reads it
        // (`settle_exports`; consecutive exporting draws wait for the GPU once: Fable II
        // simulates its fire particles in runs of them)
        if let Some((offset, bytes)) = memexport_region {
            if let Some(mapped) = self.slot.upload.mapped {
                // SAFETY: the region stays in this upload buffer until it is collected
                self.exports_pending
                    .push((unsafe { mapped.add(offset as usize) } as usize, bytes));
            }
        }
        Ok(())
    }

    /// Debugging (`FREY_PIXEL_HISTORY`): reads pixel (x, y) of target `key` now (the GPU
    /// waited for) and prints `what` with the value when it changed since the last sample of
    /// that target (with the depth `depth`)
    fn pixel_history_sample(
        &mut self,
        key: TargetKey,
        x: u32,
        y: u32,
        what: &str,
        depth: &str,
    ) -> Result<(), String> {
        let Some(target) = self.targets.get(&key) else { return Ok(()) };
        if x >= target.image.width || y >= target.image.height {
            return Ok(());
        }
        let format = target.image.format;
        self.end_pass();
        self.transition(key, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let buffer = self
            .context
            .readback_buffer(16, vk::BufferUsageFlags::TRANSFER_DST)
            .map_err(|e| e.to_string())?;
        let image = self.targets[&key].image.image;
        let copy = vk::BufferImageCopy::default()
            .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: 0 })
            .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
            .image_subresource(layers(vk::ImageAspectFlags::COLOR));
        // SAFETY: the image is in TRANSFER_SRC layout; the buffer is read after the wait
        unsafe {
            self.context.vk().cmd_copy_image_to_buffer(
                self.command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer.buffer,
                &[copy],
            )
        };
        self.finish()?;
        let Some(mapped) = buffer.mapped else { return Ok(()) };
        // SAFETY: the finished copy wrote 16 bytes at most
        let bytes = unsafe { std::slice::from_raw_parts(mapped, 16) }.to_vec();
        self.garbage.buffers.push(buffer);
        let half = |b: &[u8]| {
            let bits = u16::from_le_bytes([b[0], b[1]]);
            let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
            let e = ((bits >> 10) & 0x1F) as i32;
            let m = (bits & 0x3FF) as f32;
            sign * match e {
                0 => m * 2f32.powi(-24),
                31 => f32::INFINITY,
                _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
            }
        };
        let value: Vec<f32> = match format {
            vk::Format::R16G16B16A16_SFLOAT => bytes[..8].chunks(2).map(half).collect(),
            vk::Format::R16G16_SFLOAT => bytes[..4].chunks(2).map(half).collect(),
            vk::Format::R32_SFLOAT => vec![f32::from_le_bytes(bytes[..4].try_into().unwrap())],
            vk::Format::R32G32_SFLOAT => bytes[..8].chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            vk::Format::A2B10G10R10_UNORM_PACK32 => {
                let w = u32::from_le_bytes(bytes[..4].try_into().unwrap());
                vec![(w & 1023) as f32 / 1023.0, ((w >> 10) & 1023) as f32 / 1023.0, ((w >> 20) & 1023) as f32 / 1023.0, (w >> 30) as f32 / 3.0]
            }
            _ => bytes[..4].iter().map(|&b| b as f32 / 255.0).collect(),
        };
        let text: Vec<String> = value.iter().map(|v| format!("{v:.4}")).collect();
        let text = format!("{} z {depth}", text.join(" "));
        let changed = self.pixel_history_last.get(&key) != Some(&text);
        if changed {
            eprintln!("pixel {what}: {text}");
            self.pixel_history_last.insert(key, text);
        }
        Ok(())
    }

    /// Debugging (`FREY_DUMP_AFTER_DRAW`): colour target `key` and depth target `depth` now,
    /// as `<path>-color.ppm` and `<path>-depth.ppm` (the GPU waited for)
    fn dump_targets(&mut self, key: TargetKey, depth: (u32, u32), path: &str) -> Result<(), String> {
        self.end_pass();
        self.finish()?;
        let mut images = Vec::new();
        if let Some(target) = self.targets.get(&key) {
            images.push(("color", &target.image, target.layout));
        }
        if let Some(target) = self.depth_targets.get(&depth) {
            images.push(("depth", &target.image, target.layout));
        }
        for (name, image, layout) in images {
            let pixels = self.context.read_image(image, layout).map_err(|e| e.to_string())?;
            let format = if image.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                vk::Format::R32_SFLOAT
            } else {
                image.format
            };
            // Depth also as its raw 32-bit floats (`.f32`, row by row): 8 bits hide reversed-Z
            // values near 0
            if format == vk::Format::R32_SFLOAT {
                let _ = std::fs::write(format!("{path}-{name}.f32"), &pixels);
            }
            let rgba = dump_rgba8(format, pixels);
            let mut ppm = format!("P6\n{} {}\n255\n", image.width, image.height).into_bytes();
            ppm.extend(rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(format!("{path}-{name}.ppm"), ppm).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Debugging (`FREY_PIXEL_HISTORY`): the depth at (x, y) of depth target `key` now
    fn pixel_history_depth(
        &mut self,
        bus: &mut dyn GpuBus,
        key: (u32, u32),
        x: u32,
        y: u32,
    ) -> Result<String, String> {
        if !self.depth_targets.contains_key(&key) {
            return Ok("-".into());
        }
        self.end_pass();
        self.depth_target(bus, key.1, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let target = &self.depth_targets[&key];
        if x >= target.image.width || y >= target.image.height {
            return Ok("-".into());
        }
        let image = target.image.image;
        let buffer = self
            .context
            .readback_buffer(16, vk::BufferUsageFlags::TRANSFER_DST)
            .map_err(|e| e.to_string())?;
        let copy = vk::BufferImageCopy::default()
            .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: 0 })
            .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
            .image_subresource(layers(vk::ImageAspectFlags::DEPTH));
        // SAFETY: the depth image is in TRANSFER_SRC layout; read after the wait
        unsafe {
            self.context.vk().cmd_copy_image_to_buffer(
                self.command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer.buffer,
                &[copy],
            )
        };
        self.finish()?;
        let value = buffer.mapped.map(|mapped| {
            // SAFETY: the finished copy wrote 4 bytes
            f32::from_le_bytes(unsafe { std::slice::from_raw_parts(mapped, 4) }.try_into().unwrap())
        });
        self.garbage.buffers.push(buffer);
        Ok(value.map_or("-".into(), |v| format!("{v:.5}")))
    }

    /// Waits for the GPU and copies the pending export records out (no memory written yet)
    fn collect_exports(&mut self) -> Result<(), String> {
        if self.exports_pending.is_empty() {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.exports_pending);
        self.export_waits += 1;
        self.end_pass();
        self.finish_for("memory exports")?;
        for (pointer, bytes) in pending {
            // SAFETY: the finished submissions wrote these regions of upload buffers not
            // reused since (collected before any reuse: `reserve`, `settle_exports`)
            self.exports_ready
                .push(unsafe { std::slice::from_raw_parts(pointer as *const u8, bytes) }.to_vec());
        }
        Ok(())
    }

    /// Writes every exported record into memory (before a draw or resolve that may read it)
    fn settle_exports(&mut self, bus: &mut dyn GpuBus) -> Result<(), String> {
        self.collect_exports()?;
        for region in std::mem::take(&mut self.exports_ready) {
            self.apply_memory_exports(bus, &region);
        }
        Ok(())
    }

    /// Writes memory-export records (`shader::MEMEXPORT_SLOT`) into memory. eA as a stream
    /// constant (Fable II's C8): x the dword address (bits 0-29), y 2^23 + the element index (a float, the
    /// index added to it), z 2^23 + bits: endian swap 0-1, format 8-13; w 2^23 + the count.
    /// The data (eMn) is the element, in that format.
    fn apply_memory_exports(&mut self, bus: &mut dyn GpuBus, region: &[u8]) {
        // Debugging (env FREY_NO_MEMEXPORT): the records are dropped, memory left as it was
        if debug().no_memexport {
            return;
        }
        const TWO_23: f32 = 8_388_608.0;
        // Debugging (env FREY_LOG_MEMEXPORT_RANGES): the memory each batch of records wrote
        let debug_ranges = debug().log_memexport_ranges;
        let mut ranges: std::collections::BTreeMap<(u32, u32), (u32, u32, u32)> = Default::default();
        let word = |at: usize| u32::from_le_bytes(region[at..at + 4].try_into().unwrap());
        let record_bytes = shader::MEMEXPORT_RECORD_WORDS as usize * 4;
        for record in (0..region.len() / record_bytes).map(|r| r * record_bytes) {
            let (ea_x, ea_y, ea_z) = (word(record), word(record + 4), word(record + 8));
            // Debugging (env FREY_VS_CAPTURE): records of positions, printed
            if ea_x == shader::VS_CAPTURE_MARKER {
                let data: [f32; 4] = std::array::from_fn(|k| f32::from_bits(word(record + 16 + 4 * k)));
                eprintln!("vs capture draw {} vertex {} {data:?}", self.draws, f32::from_bits(ea_y));
                continue;
            }
            if ea_x == 0 {
                continue;
            }
            let data: [u32; 4] = std::array::from_fn(|k| word(record + 16 + 4 * k));
            let index = (f32::from_bits(ea_y) - TWO_23).round() as i64;
            let info = (f32::from_bits(ea_z) - TWO_23) as u32;
            let (endian, format) = (info & 3, (info >> 8) & 0x3F);
            let half = |bits: u32| -> u32 { float_to_half(bits) as u32 };
            let unorm8 = |bits: u32| -> u32 {
                (f32::from_bits(bits).clamp(0.0, 1.0) * 255.0).round() as u32
            };
            let words: Vec<u32> = match format {
                FORMAT_32_32_32_32_FLOAT_EXPORT => data.to_vec(),
                FORMAT_32_32_FLOAT_EXPORT => data[..2].to_vec(),
                FORMAT_32_FLOAT => data[..1].to_vec(),
                FORMAT_16_16_16_16_FLOAT => vec![
                    half(data[0]) << 16 | half(data[1]),
                    half(data[2]) << 16 | half(data[3]),
                ],
                FORMAT_8_8_8_8 => vec![
                    unorm8(data[3]) << 24 | unorm8(data[2]) << 16 | unorm8(data[1]) << 8 | unorm8(data[0]),
                ],
                other => {
                    self.ignored_note(&format!("memory export format {other}"));
                    continue;
                }
            };
            let element = words.len() as i64 * 4;
            // x: the base in dwords (bits 0-29) under 01 in the top bits (Fable II's
            // 0x41450810; taken as a byte address it overwrote CPU data)
            let base = (ea_x & 0x3FFF_FFFF) << 2;
            let address = frey_gpu::bus::physical_address(base) as i64 + index * element;
            if index < 0 || address < 0 {
                self.ignored_note("memory export record with a negative address skipped");
                continue;
            }
            let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            frey_gpu::compressed::swap_endian(&mut bytes, endian);
            bus.write_bytes(address as u32, &bytes);
            // Debugging (env FREY_LOG_MEMEXPORT): every record written
            if debug().log_memexport {
                eprintln!(
                    "memexport frame {} {address:08X} format {format} index {index} data {:08X?}",
                    self.frames, words
                );
            }
            if debug_ranges {
                let range = ranges.entry((base, format)).or_insert((u32::MAX, 0, 0));
                range.0 = range.0.min(address as u32);
                range.1 = range.1.max(address as u32 + bytes.len() as u32);
                range.2 += 1;
            }
        }
        for ((base, format), (low, high, count)) in ranges {
            eprintln!(
                "memexport frame {} base {base:08X} format {format}: {count} records {low:08X}..{high:08X}",
                self.frames
            );
        }
    }

    /// EDRAM → memory copy and clears (RB_MODECONTROL = 6).
    fn resolve(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        self.settle_exports(bus)?;
        if debug().frame_draws == Some(self.frames) {
            let r = bus.registers();
            eprintln!(
                "frame resolve control {:08X} dest {:08X} info {:08X} surface {:08X} color {:08X} window {:08X}",
                r.get(reg::RB_COPY_CONTROL),
                r.get(reg::RB_COPY_DEST_BASE),
                r.get(reg::RB_COPY_DEST_INFO),
                r.get(reg::RB_SURFACE_INFO),
                r.get(0x2001),
                r.get(PA_SC_WINDOW_OFFSET),
            );
        }
        let control = bus.registers().get(reg::RB_COPY_CONTROL);
        let source = control & 7;
        // Clears below go to render target 0 when depth is the copy source
        let color_source = if source < MAX_TARGETS as u32 { source as usize } else { 0 };
        let target_key = Self::color_target_at(bus, color_source)?;
        // gpu-005 Xe_ResolveInto submits a RECTLIST with a float2 vertex buffer. D3D also
        // submits several such rectangles in every tiled pass; the scissor alone is not the
        // copy area. Reading through the bus records these changing vertices for replays.
        let bounds = crate::resolve_rect::rectangle(bus, draw)?;
        let r = bus.registers();
        let (copy_rect, crop) = clipped_resolve_rect(
            bounds,
            [r.get(PA_SC_WINDOW_SCISSOR_TL), r.get(PA_SC_WINDOW_SCISSOR_BR)],
            r.get(PA_SC_WINDOW_OFFSET),
            r.get(reg::PA_SU_SC_MODE_CNTL),
            target_key.pitch,
        );
        if copy_rect.extent.width == 0 || copy_rect.extent.height == 0 {
            return Ok(());
        }
        self.end_pass();
        if source == COPY_SOURCE_DEPTH {
            self.resolve_depth(bus, copy_rect, crop)?;
        }
        let dest_base = bus.registers().get(reg::RB_COPY_DEST_BASE) & !0xFFF;
        let pitch_register = bus.registers().get(reg::RB_COPY_DEST_PITCH);
        let (dest_width, dest_height) = (pitch_register & 0x3FFF, (pitch_register >> 16) & 0x3FFF);
        let info = bus.registers().get(reg::RB_COPY_DEST_INFO);
        let dest_format = (info >> 7) & 0x3F;
        let clear_color = control & (1 << 8) != 0;
        let copy = control & (1 << 20) != 0;
        if debug().log_resolves && self.log.len() < 4000 {
            let mut r = |register: u32| bus.registers().get(register);
            self.log.push(format!(
                "resolve control {control:08X} dest {dest_base:08X} {dest_width}x{dest_height} fmt {dest_format} \
                 dest_offset {:08X} window_offset {:08X} scissor {:08X}-{:08X} color_info {:08X} surface {:08X} mode_cntl {:08X} clear {:08X} depth_clear {:08X} depth_info {:08X}",
                r(RB_COPY_DEST_OFFSET),
                r(PA_SC_WINDOW_OFFSET),
                r(PA_SC_WINDOW_SCISSOR_TL),
                r(PA_SC_WINDOW_SCISSOR_BR),
                r(reg::RB_COLOR_INFO),
                r(reg::RB_SURFACE_INFO),
                r(reg::PA_SU_SC_MODE_CNTL),
                r(reg::RB_COLOR_CLEAR),
                r(RB_DEPTH_CLEAR),
                r(reg::RB_DEPTH_INFO),
            ));
        }
        if copy && source != COPY_SOURCE_DEPTH && dest_base != 0 && dest_width > 0 && dest_height > 0 {
            let Some(output_format) = resolve_format(dest_format) else {
                return Err(format!("resolve format {dest_format}"));
            };
            let address = frey_gpu::bus::physical_address(dest_base);
            let source_x = copy_rect.offset.x as u32;
            let source_y = copy_rect.offset.y as u32;
            // The destination's own size: a tile of it may come from a narrower EDRAM surface
            // (predicated tiling renders the screen in tiles side by side or stacked)
            let (width, height) = (dest_width, dest_height.min(TARGET_HEIGHT));
            let copy_height = height.saturating_sub(crop[1]).min(copy_rect.extent.height);
            let copy_width = width.saturating_sub(crop[0]).min(copy_rect.extent.width);
            if copy_width == 0 || copy_height == 0 {
                return Err("resolve rectangle outside its destination".into());
            }
            // A tile of a larger image resolved earlier (same width): its base is 4 KiB aligned,
            // so it starts at a whole 32×32 tile of the destination's tiled layout
            // (`tiling::tiled_offset_32`: tile rows of width / 32 tiles, 1024 words each)
            // Texels of 8 bytes (16:16:16:16 float) make 8 KiB tiles: Fable II's loading
            // screen resolves its lower band 1280 × 512 × 8 bytes after the upper one.
            // The size in memory, not the image's: Fable II's second 256×256 1:5:5:5 terrain
            // map follows the first 128 KiB on and was taken for a band of it (black ground)
            let texel_bytes = resolve_texel_bytes(dest_format);
            let band = self.resolved.iter().find_map(|(&base, r)| {
                let size = frey_gpu::tiling::tiled_size_32(r.image.width, r.image.height) / 4
                    * texel_bytes;
                let units = (address.wrapping_sub(base)) / texel_bytes;
                if address <= base
                    || address >= base + size
                    || r.image.width != dest_width
                    || r.image.format != output_format
                    || units % TILE_WORDS != 0
                {
                    return None;
                }
                let tile = units / TILE_WORDS;
                let tiles_per_row = dest_width.div_ceil(frey_gpu::tiling::TILE);
                let tile_size = frey_gpu::tiling::TILE;
                let band_y = (tile / tiles_per_row) * tile_size;
                // A band lies within its image: a whole image that merely starts inside an old
                // output of its size is its own (Forza Horizon 2's scene at 15C98000 went into
                // a leftover loading output at y 480, and the level stayed black)
                band_fits(band_y, crop[1] + copy_height, r.image.height)
                    .then_some((base, (tile % tiles_per_row) * tile_size, band_y))
            });
            if debug().log_resolves && self.log.len() < 4000 {
                self.log.push(format!(
                    "  tile {band:X?} source ({source_x},{source_y}) copy {copy_width}x{copy_height}"
                ));
            }
            let (address, dest_x, dest_y) = band.unwrap_or((address, 0, 0));
            let (dest_x, dest_y) = (dest_x + crop[0], dest_y + crop[1]);
            // A colour output only: a depth resolve (R32F, not drawable) at the same place is
            // made again (copies draw into it: `copy`)
            let fits = band.is_some()
                || self.resolved.get(&address).is_some_and(|r| {
                    r.image.width == width
                        && r.image.height == height
                        && r.image.format == output_format
                });
            if !fits && self.unpark(address, output_format, width, height) {
                // The colour output made here before, kept while depth was resolved here
            } else if !fits {
                self.park(address);
                let image = self
                    .context
                    .image(
                        width,
                        height,
                        output_format,
                        // Created like the render targets it is copied from (COLOR_ATTACHMENT
                        // too): Adreno compresses both alike, so the copy needs no
                        // decompression through memory the driver allocates per copy
                        vk::ImageUsageFlags::SAMPLED
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                        vk::ImageAspectFlags::COLOR,
                    )
                    .map_err(|e| e.to_string())?;
                self.outputs_made[0] += 1;
                self.clear_new_image(image.image);
                self.resolved_writes += 1;
                self.resolved.insert(
                    address,
                    Resolved {
                        image,
                        layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        version: self.resolved_writes,
                    },
                );
            }
            self.transition(target_key, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
            let source = self.targets[&target_key].image.view;
            let (dest_width_left, dest_height_left) = {
                let resolved = &self.resolved[&address];
                (
                    resolved.image.width.saturating_sub(dest_x),
                    resolved.image.height.saturating_sub(dest_y),
                )
            };
            let area = vk::Rect2D {
                offset: vk::Offset2D {
                    x: dest_x as i32,
                    y: dest_y as i32,
                },
                extent: vk::Extent2D {
                    width: copy_width.min(dest_width_left),
                    height: copy_height.min(dest_height_left),
                },
            };
            if area.extent.width == 0 || area.extent.height == 0 {
                return Err("resolve rectangle outside its output image".into());
            }
            let delta = [
                source_x as i32 - dest_x as i32,
                source_y as i32 - dest_y as i32,
            ];
            self.copy_by_drawing(source, address, None, area, delta, resolve_scale(info))?;
            self.resolves += 1;
            self.note_resolve_memory(bus, address);
            // Debugging (env FREY_WRITEBACK_MAX=<texels>): a larger limit, to see whether the
            // CPU reads a resolve kept on the GPU
            let limit = debug().writeback_max.unwrap_or(WRITEBACK_MAX_TEXELS);
            if band.is_none() && width * height <= limit {
                self.record_writeback(address, width, height, info)?;
            } else {
                self.ignored_note(&format!(
                    "colour resolve {width}x{height} kept on the GPU (guest memory not written)"
                ));
            }
        }
        // Copy and clear rasterize the same rectangle. In particular a copy clipped away
        // by the current band's scissor must not clear its EDRAM either.
        let clear_depth = control & COPY_CONTROL_DEPTH_CLEAR != 0;
        if !clear_color && !clear_depth {
            return Ok(());
        }
        let rect = {
            // A 2x MSAA surface holds two samples a pixel one above the other: its rows cover
            // twice as many rows of the same EDRAM seen without MSAA. The images keep its pixels
            // at their own rows, so the clear reaches the rows below too (Gears of War clears
            // the depth of its 2x 1280×512 bands while resolving them and then lights the 1x
            // 1280×720 view of that depth: rows 512-719 kept the old depth, light stopped at 512)
            const MSAA_2X: u32 = 1;
            let rows = if (bus.registers().get(reg::RB_SURFACE_INFO) >> 16) & 3 == MSAA_2X { 2 } else { 1 };
            let x = copy_rect.offset.x as u32;
            let y = (copy_rect.offset.y as u32 * rows).min(TARGET_HEIGHT);
            let right = x + copy_rect.extent.width;
            let bottom = ((copy_rect.offset.y as u32 + copy_rect.extent.height) * rows).min(TARGET_HEIGHT);
            vk::Rect2D {
                offset: vk::Offset2D { x: x as i32, y: y as i32 },
                extent: vk::Extent2D {
                    width: right.saturating_sub(x),
                    height: bottom.saturating_sub(y),
                },
            }
        };
        if rect.extent.width == 0 || rect.extent.height == 0 {
            return Ok(());
        }
        self.clear_rect(bus, target_key, rect, clear_color, clear_depth)?;
        // A 4x MSAA surface holds 2×2 samples a pixel: its EDRAM seen without MSAA is twice as
        // wide and tall. Draws go to that wide image when it exists (`edram_alias`), so the
        // clear reaches it too, its rectangle twice as large
        const MSAA_4X: u32 = 2;
        if (bus.registers().get(reg::RB_SURFACE_INFO) >> 16) & 3 == MSAA_4X {
            let wide = TargetKey { pitch: target_key.pitch * 2, ..target_key };
            let depth_base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
            let doubled = vk::Rect2D {
                offset: vk::Offset2D { x: rect.offset.x * 2, y: rect.offset.y * 2 },
                extent: vk::Extent2D {
                    width: (rect.extent.width * 2).min(wide.pitch.saturating_sub(rect.offset.x as u32 * 2)),
                    height: (rect.extent.height * 2).min(TARGET_HEIGHT.saturating_sub(rect.offset.y as u32 * 2)),
                },
            };
            let color = clear_color && self.targets.contains_key(&wide);
            let depth = clear_depth && self.depth_targets.contains_key(&(depth_base, wide.pitch));
            if color || depth {
                self.clear_rect(bus, wide, doubled, color, depth)?;
            }
        }
        Ok(())
    }

    /// A resolve's clears over `rect` of colour target `target_key` and of the depth target
    /// at RB_DEPTH_INFO's base as wide (`clear_color`, `clear_depth`; RB_COLOR_CLEAR,
    /// RB_DEPTH_CLEAR)
    fn clear_rect(
        &mut self,
        bus: &mut dyn GpuBus,
        target_key: TargetKey,
        rect: vk::Rect2D,
        clear_color: bool,
        clear_depth: bool,
    ) -> Result<(), String> {
        let clear_rect = [vk::ClearRect { rect, base_array_layer: 0, layer_count: 1 }];
        if clear_depth {
            // D24S8 clear value: depth in the top 24 bits
            let value = bus.registers().get(RB_DEPTH_CLEAR);
            let floating = bus.registers().get(reg::RB_DEPTH_INFO) & DEPTH_FLOAT != 0;
            let depth = crate::depth_color::clear_depth(value, floating);
            if debug().log_resolves && self.log.len() < 4000 {
                let base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
                self.log.push(format!(
                    "  depth clear {depth} ({value:08X}) of ({base:03X}, {}) rect {:?}",
                    target_key.pitch, rect
                ));
            }
            let view = self.depth_target(bus, target_key.pitch, DEPTH_LAYOUT)?;
            let attachment = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(DEPTH_LAYOUT)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            // Stencil in the low 8 bits
            let clear = [vk::ClearAttachment {
                aspect_mask: DEPTH_STENCIL,
                color_attachment: 0,
                clear_value: vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue { depth, stencil: value & 0xFF },
                },
            }];
            let device = self.context.vk();
            // SAFETY: a rendering pass of its own around the clear, the image in that layout
            unsafe {
                device.cmd_begin_rendering(
                    self.command,
                    &vk::RenderingInfo::default()
                        .render_area(rect)
                        .layer_count(1)
                        .depth_attachment(&attachment)
                        .stencil_attachment(&attachment),
                );
                device.cmd_clear_attachments(self.command, &clear, &clear_rect);
                device.cmd_end_rendering(self.command);
            }
        }
        if clear_color {
            let value = bus.registers().get(reg::RB_COLOR_CLEAR);
            let [a, r, g, b] = value.to_be_bytes();
            let color = [r, g, b, a].map(|c| c as f32 / 255.0);
            self.transition(target_key, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(self.targets[&target_key].image.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let clear = [vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: 0,
                clear_value: vk::ClearValue {
                    color: vk::ClearColorValue { float32: color },
                },
            }];
            let device = self.context.vk();
            // SAFETY: a rendering pass of its own around the clear, the image in that layout
            unsafe {
                device.cmd_begin_rendering(
                    self.command,
                    &vk::RenderingInfo::default()
                        .render_area(rect)
                        .layer_count(1)
                        .color_attachments(&attachments),
                );
                device.cmd_clear_attachments(self.command, &clear, &clear_rect);
                device.cmd_end_rendering(self.command);
            }
        }
        Ok(())
    }

    /// Copies the resolve output at `address` into a host buffer; `write_back` puts it into
    /// guest memory once the submission finished. RB_COPY_DEST_INFO: endian bits 0-2, bit 3
    /// linear (a2xx `RB_COPY_DEST_INFO`), else tiled as textures.
    fn record_writeback(
        &mut self,
        address: u32,
        width: u32,
        height: u32,
        info: u32,
    ) -> Result<(), String> {
        let texel_bytes = match self.resolved[&address].image.format {
            vk::Format::R16G16B16A16_SFLOAT => 8,
            _ => 4,
        };
        let buffer = self.pooled_buffer((width * height * texel_bytes) as u64)?;
        let command = self.command;
        let device = self.context.vk();
        let resolved = self.resolved.get_mut(&address).expect("resolved");
        image_barrier(
            device,
            command,
            resolved.image.image,
            resolved.image.aspect,
            resolved.layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        resolved.layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        let copy = vk::BufferImageCopy::default()
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .image_subresource(layers(vk::ImageAspectFlags::COLOR));
        // SAFETY: the image is in TRANSFER_SRC layout; the buffer lives until written back
        unsafe {
            device.cmd_copy_image_to_buffer(
                command,
                resolved.image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer.buffer,
                &[copy],
            );
        }
        self.writebacks_recorded.push(Writeback {
            buffer,
            address,
            width,
            height,
            endian: info & 3,
            tiled: info & (1 << 3) == 0,
            texel_bytes,
        });
        Ok(())
    }

    /// Writes finished write-backs into guest memory: RGBA8 texels as 8:8:8:8 (X in the least
    /// significant byte), the endian swap applied, tiled unless linear.
    fn write_back(&mut self, bus: &mut dyn GpuBus) {
        // ZPASS_DONE counts: each entry two little-endian words, the count in the first
        // (the command processor's layout, `SAMPLE_COUNT_ENTRIES`)
        let delay: u64 = std::env::var("FREY_SAMPLE_DELAY").ok().and_then(|t| t.parse().ok()).unwrap_or(0);
        let frames = self.frames;
        self.delayed_samples.extend(std::mem::take(&mut self.sample_writes).into_iter().map(|(a, c)| (frames, a, c)));
        let mut ready = Vec::new();
        while self.delayed_samples.front().is_some_and(|&(frame, _, _)| frame + delay <= frames) {
            let (_, address, count) = self.delayed_samples.pop_front().expect("checked");
            ready.push((address, count));
        }
        for (address, count) in ready {
            for entry in 0..frey_gpu::command_processor::SAMPLE_COUNT_ENTRIES {
                bus.write_physical(address + 8 * entry, count.swap_bytes());
                bus.write_physical(address + 8 * entry + 4, 0);
            }
        }
        for writeback in std::mem::take(&mut self.writebacks_ready) {
            let Some(mapped) = writeback.buffer.mapped else {
                continue;
            };
            let (width, height) = (writeback.width, writeback.height);
            let size = writeback.texel_bytes as usize;
            // SAFETY: the mapped buffer holds width × height texels the GPU finished
            let texels =
                unsafe { std::slice::from_raw_parts(mapped, (width * height) as usize * size) };
            let pitch = width.next_multiple_of(frey_gpu::tiling::TILE);
            let rows = height.next_multiple_of(frey_gpu::tiling::TILE);
            let mut memory = vec![0u8; (pitch * rows) as usize * size];
            for y in 0..height {
                for x in 0..width {
                    let element = if writeback.tiled {
                        frey_gpu::tiling::tiled_offset(x, y, width, size as u32)
                    } else {
                        y * width + x
                    } as usize;
                    let at = (y * width + x) as usize * size;
                    memory[element * size..element * size + size]
                        .copy_from_slice(&texels[at..at + size]);
                }
            }
            frey_gpu::compressed::swap_endian(&mut memory, writeback.endian);
            let length = if writeback.tiled {
                memory.len()
            } else {
                (width * height) as usize * size
            };
            bus.write_bytes(writeback.address, &memory[..length]);
            // Its own write is not the CPU's: the output stays current
            if let Some((bytes, version)) = self.resolve_memory.get_mut(&writeback.address) {
                *version = bus.range_version(writeback.address, *bytes);
                bus.take_dirty(writeback.address, *bytes);
            }
            self.garbage.buffers.push(writeback.buffer);
        }
    }

    /// A depth resolve (RB_COPY_CONTROL source 4): the depth target's scissored region goes to
    /// an R32 float image at the destination, sampled as the 24_8 texture there (NFS MW's
    /// 1600×1600 shadow map). The depth is copied through a buffer (depth and color images
    /// cannot be copied into each other); the bits in memory are not written.
    fn resolve_depth(&mut self, bus: &mut dyn GpuBus, rect: vk::Rect2D, crop: [u32; 2]) -> Result<(), String> {
        let dest_base = bus.registers().get(reg::RB_COPY_DEST_BASE) & !0xFFF;
        let pitch_register = bus.registers().get(reg::RB_COPY_DEST_PITCH);
        let (dest_width, dest_height) = (pitch_register & 0x3FFF, (pitch_register >> 16) & 0x3FFF);
        let pitch = bus.registers().get(reg::RB_SURFACE_INFO) & 0x3FFF;
        let base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
        if dest_base == 0 || dest_width == 0 || dest_height == 0 {
            return Ok(());
        }
        if !self.depth_targets.contains_key(&(base, pitch)) {
            self.ignored_note("depth resolve of a depth target never drawn skipped");
            return Ok(());
        }
        let (width, height) = (dest_width.min(pitch), dest_height.min(TARGET_HEIGHT));
        let (top_left, bottom_right) = (
            scissor_point(bus.registers().get(PA_SC_WINDOW_SCISSOR_TL)),
            scissor_point(bus.registers().get(PA_SC_WINDOW_SCISSOR_BR)),
        );
        let (wx, wy) = window_offset(bus.registers().get(PA_SC_WINDOW_OFFSET));
        let source_x = rect.offset.x as u32;
        let source_y = rect.offset.y as u32;
        // The image is the whole destination; the copy is this band of it
        let (image_width, image_height) = (width, height);
        let (width, height) = (
            width.saturating_sub(crop[0]).min(rect.extent.width),
            height.saturating_sub(crop[1]).min(rect.extent.height),
        );
        if width == 0 || height == 0 {
            self.ignored_note("depth resolve of an empty area skipped");
            return Ok(());
        }
        let address = frey_gpu::bus::physical_address(dest_base);
        self.end_pass();
        self.depth_target(bus, pitch, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let depth_image = self.depth_targets[&(base, pitch)].image.image;
        // A band of a larger depth image resolved earlier (same row pitch): copied into it at
        // its row, as color bands are
        let row_bytes = dest_width * 4;
        let band = self.resolved.iter().find_map(|(&start, r)| {
            let size = r.image.width * 4 * r.image.height;
            (address > start
                && address < start + size
                && r.image.width == dest_width
                && r.image.format == vk::Format::R32_SFLOAT
                && (address - start) % row_bytes == 0
                && band_fits((address - start) / row_bytes, crop[1] + height, r.image.height))
                .then(|| (start, (address - start) / row_bytes))
        });
        if debug().log_resolves && self.log.len() < 4000 {
            self.log.push(format!(
                "depth resolve dest {address:08X} {dest_width}x{dest_height} band {band:X?} source ({source_x},{source_y}) copy {width}x{height} scissor {top_left:?}-{bottom_right:?} window ({wx},{wy}) depth base {base:03X} pitch {pitch}"
            ));
        }
        let (address, dest_y) = band.unwrap_or((address, 0));
        let dest_y = dest_y + crop[1];
        let (width, height) = match band {
            Some(_) => {
                let image = &self.resolved[&address].image;
                (width.min(image.width.saturating_sub(crop[0])), height.min(image.height.saturating_sub(dest_y)))
            }
            None => (width, height),
        };
        if width == 0 || height == 0 {
            return Err("depth resolve rectangle outside its output image".into());
        }
        let fits = band.is_some()
            || self.resolved.get(&address).is_some_and(|r| {
                r.image.width == image_width
                    && r.image.height == image_height
                    && r.image.format == vk::Format::R32_SFLOAT
            });
        if !fits && self.unpark(address, vk::Format::R32_SFLOAT, image_width, image_height) {
            // The depth output made here before, kept while colour was resolved here
        } else if !fits {
            self.park(address);
            let image = self
                .context
                .image(
                    image_width,
                    image_height,
                    vk::Format::R32_SFLOAT,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
                    vk::ImageAspectFlags::COLOR,
                )
                .map_err(|e| e.to_string())?;
            self.outputs_made[1] += 1;
            self.clear_new_image(image.image);
            self.resolved_writes += 1;
            self.resolved.insert(
                address,
                Resolved {
                    image,
                    layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    version: self.resolved_writes,
                },
            );
        }
        self.note_resolve_memory(bus, address);
        let size = width as u64 * height as u64 * 4;
        let staging = self.pooled_buffer(size)?;
        let command = self.command;
        let device = self.context.vk();
        self.resolved_writes += 1;
        let resolved = self.resolved.get_mut(&address).expect("inserted");
        resolved.version = self.resolved_writes;
        let copy = vk::BufferImageCopy::default()
            .image_offset(vk::Offset3D {
                x: source_x as i32,
                y: source_y as i32,
                z: 0,
            })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .image_subresource(layers(vk::ImageAspectFlags::DEPTH));
        // SAFETY: images in the layouts named; the buffer lives until the submission ends
        unsafe {
            device.cmd_copy_image_to_buffer(
                command,
                depth_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                staging.buffer,
                &[copy],
            );
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        image_barrier(
            device,
            command,
            resolved.image.image,
            resolved.image.aspect,
            resolved.layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        resolved.layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let copy = copy
            .image_offset(vk::Offset3D {
                x: crop[0] as i32,
                y: dest_y as i32,
                z: 0,
            })
            .image_subresource(layers(vk::ImageAspectFlags::COLOR));
        // SAFETY: as above
        unsafe {
            device.cmd_copy_buffer_to_image(
                command,
                staging.buffer,
                resolved.image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
        }
        self.garbage.buffers.push(staging);
        // An RGBA8 fetch of the same memory needs the stored depth/stencil bits, rather than
        // (z,0,0,1) from the numeric R32 view. Preserve them now, before EDRAM is reused.
        let output_version = self.resolved[&address].version;
        // Later bands may name only the remaining rows in their destination height. The
        // companion belongs to the complete numeric output, including all earlier bands.
        let (packed_width, packed_height) = {
            let image = &self.resolved[&address].image;
            (image.width, image.height)
        };
        let fits = self.packed_depth.get(&address).is_some_and(|r| {
            r.image.width == packed_width && r.image.height == packed_height
        });
        if !fits {
            if let Some(old) = self.packed_depth.remove(&address) {
                self.garbage.images.push(old.image);
            }
            let image = self.context.image(
                packed_width,
                packed_height,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
                vk::ImageAspectFlags::COLOR,
            ).map_err(|e| e.to_string())?;
            self.clear_new_image(image.image);
            self.packed_depth.insert(address, Resolved {
                image, layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL, version: output_version,
            });
        }
        self.depth_target(bus, pitch, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        let [depth, stencil] = self.depth_views((base, pitch))?;
        let set = match self.slot.copy_sets.get(&depth) {
            Some(&set) => set,
            None => {
                let set = self.depth_color.set(self.context.vk(), self.slot.descriptor_pool, depth, stencil)
                    .map_err(|e| e.to_string())?;
                self.slot.copy_sets.insert(depth, set);
                set
            }
        };
        let packed = self.packed_depth.get_mut(&address).expect("made");
        image_barrier(self.context.vk(), self.command, packed.image.image, packed.image.aspect,
            packed.layout, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: crop[0] as i32, y: dest_y as i32 },
            extent: vk::Extent2D { width, height },
        };
        let delta = [source_x as i32 - area.offset.x, source_y as i32 - area.offset.y];
        let floating = bus.registers().get(reg::RB_DEPTH_INFO) & DEPTH_FLOAT != 0;
        self.depth_color.record(self.context.vk(), self.command, set, packed.image.view, area,
            crate::depth_color::Stencil::Image, floating, delta);
        image_barrier(self.context.vk(), self.command, packed.image.image, packed.image.aspect,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        packed.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        packed.version = output_version;
        self.last_binding = None;
        self.last_textures = None;
        self.resolves += 1;
        Ok(())
    }

    /// Records a copy of the front buffer (the resolve at `base`) into
    /// the host-visible present buffer, so the frame is readable after this submission.
    /// Follows the host's window (`present::window`): a new or gone window makes or drops
    /// the presenter; a stale swapchain (resize, rotation) is made again.
    fn update_presenter(&mut self, front_buffer: u32) {
        let (changes, window) = crate::present::window();
        if changes != self.window_changes {
            self.window_changes = changes;
            self.end_pass();
            if let Some(mut presenter) = self.presenter.take() {
                presenter.destroy(&self.context.device);
            }
            self.presenter =
                window.and_then(|window| crate::present::Presenter::new(&self.context.device, window));
            crate::present::set_active(changes, self.presenter.is_some());
            if let Some(presenter) = &self.presenter {
                self.log.push(format!(
                    "presenting through a swapchain of {} images, {}x{}",
                    presenter.images.len(),
                    presenter.extent.width,
                    presenter.extent.height
                ));
            }
        }
        let size = self
            .resolved
            .get(&frey_gpu::bus::physical_address(front_buffer))
            .map(|r| vk::Extent2D { width: r.image.width, height: r.image.height });
        if let Some(presenter) = self.presenter.as_mut().filter(|p| p.stale) {
            let fallback = size.unwrap_or(vk::Extent2D { width: 1280, height: 720 });
            presenter.remake(&self.context.device, fallback);
        }
    }

    /// Blits the front buffer into the next swapchain image; the next submission presents it.
    /// False when there is no presenter or nothing to show (the frame is not presented).
    fn present_front_buffer(&mut self, bus: &mut dyn GpuBus, base: u32) -> bool {
        if base == 0 || self.present_pending.is_some() {
            return false;
        }
        let address = frey_gpu::bus::physical_address(base);
        let Some(resolved) = self.resolved.get(&address) else {
            return false;
        };
        if resolved.layout == vk::ImageLayout::UNDEFINED {
            return false;
        }
        let Some(presenter) = self.presenter.as_mut().filter(|p| !p.stale) else {
            return false;
        };
        let Some(pending) = presenter.acquire(&self.context.device) else {
            return false;
        };
        let (target, extent) = (presenter.images[pending.index as usize], presenter.extent);
        self.end_pass();
        let graded = match self.ramp_changes_picture(bus) {
            true => self.grade(bus, address),
            false => None,
        };
        let (device, command) = (self.context.vk(), self.command);
        let resolved = self.resolved.get_mut(&address).expect("found");
        let (width, height) = (resolved.image.width, resolved.image.height);
        let source = match graded {
            Some(image) => image,
            None => {
                image_barrier(
                    device,
                    command,
                    resolved.image.image,
                    resolved.image.aspect,
                    resolved.layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                resolved.layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                resolved.image.image
            }
        };
        image_barrier(
            device,
            command,
            target,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let corner = |x: u32, y: u32| vk::Offset3D { x: x as i32, y: y as i32, z: 1 };
        let blit = vk::ImageBlit::default()
            .src_subresource(layers(vk::ImageAspectFlags::COLOR))
            .src_offsets([vk::Offset3D::default(), corner(width, height)])
            .dst_subresource(layers(vk::ImageAspectFlags::COLOR))
            .dst_offsets([vk::Offset3D::default(), corner(extent.width, extent.height)]);
        // SAFETY: both images in the layouts just set; the swapchain image is ours until the
        // present this submission signals
        unsafe {
            device.cmd_blit_image(
                command,
                source,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::LINEAR,
            )
        };
        image_barrier(
            device,
            command,
            target,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
        );
        self.present_pending = Some(pending);
        true
    }

    /// The front buffer at `address` through the display gamma ramp into `graded` (made or
    /// remade to its size), uploading the ramp when it changed. The graded image, in
    /// TRANSFER_SRC_OPTIMAL, or None when the pass could not be recorded (the plain blit shows).
    fn grade(&mut self, bus: &mut dyn GpuBus, address: u32) -> Option<vk::Image> {
        let generation = bus.registers().gamma_generation();
        let kind = scanout_kind(bus);
        if self.ramp_image.as_ref().is_none_or(|(_, seen, seen_kind)| *seen != generation || *seen_kind != kind) {
            let texels = bus.registers().gamma().rgb16(kind);
            let staging = self.pooled_buffer(crate::gamma::RAMP_BYTES).ok()?;
            let image = crate::gamma::upload_ramp(&self.context, self.command, &texels, &staging);
            self.garbage.buffers.push(staging);
            let image = image.ok()?;
            if let Some((old, ..)) = self.ramp_image.replace((image, generation, kind)) {
                self.garbage.images.push(old);
            }
        }
        let (width, height) = {
            let resolved = self.resolved.get(&address)?;
            (resolved.image.width, resolved.image.height)
        };
        if self.graded.as_ref().is_none_or(|image| image.width != width || image.height != height) {
            let image = self
                .context
                .image(
                    width,
                    height,
                    crate::gamma::OUTPUT_FORMAT,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                    vk::ImageAspectFlags::COLOR,
                )
                .ok()?;
            if let Some(old) = self.graded.replace(image) {
                self.garbage.images.push(old);
            }
        }
        let (device, command) = (self.context.vk(), self.command);
        let resolved = self.resolved.get_mut(&address)?;
        image_barrier(
            device,
            command,
            resolved.image.image,
            resolved.image.aspect,
            resolved.layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let (ramp, graded) = (self.ramp_image.as_ref()?.0.view, self.graded.as_ref()?);
        self.gamma_pass
            .record(device, command, self.slot.descriptor_pool, self.sampler, resolved.image.view, ramp, graded)
            .ok()?;
        Some(graded.image)
    }

    /// Whether the display gamma ramp scanout uses now changes the picture (not the identity)
    fn ramp_changes_picture(&mut self, bus: &mut dyn GpuBus) -> bool {
        // Debugging (env FREY_NO_GAMMA): the front buffer shown without the ramp, to compare
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| std::env::var("FREY_NO_GAMMA").is_ok()) {
            return false;
        }
        let generation = bus.registers().gamma_generation();
        let kind = scanout_kind(bus);
        if let Some((seen, seen_kind, changes)) = self.ramp_cache {
            if seen == generation && seen_kind == kind {
                return changes;
            }
        }
        let changes = !bus.registers().gamma().is_identity(kind);
        self.ramp_cache = Some((generation, kind, changes));
        changes
    }

    fn copy_front_buffer(&mut self, bus: &mut dyn GpuBus, base: u32) {
        if base == 0 {
            return;
        }
        let address = frey_gpu::bus::physical_address(base);
        let Some(resolved) = self.resolved.get(&address) else {
            return;
        };
        if resolved.layout == vk::ImageLayout::UNDEFINED {
            return;
        }
        let (width, height, source_format) = (resolved.image.width, resolved.image.height, resolved.image.format);
        self.end_pass();
        // Through the display gamma ramp as on screen, when it is not the identity
        let graded = match self.ramp_changes_picture(bus) {
            true => self.grade(bus, address),
            false => None,
        };
        let format = if graded.is_some() { crate::gamma::OUTPUT_FORMAT } else { source_format };
        let size = (width * height * texel_bytes(format)) as u64;
        if self.slot.present.as_ref().is_none_or(|b| b.size < size) {
            if let Some(old) = self.slot.present.take() {
                self.garbage.buffers.push(old);
            }
            match self.context.readback_buffer(size, vk::BufferUsageFlags::TRANSFER_DST) {
                Ok(buffer) => self.slot.present = Some(buffer),
                Err(_) => return,
            }
        }
        let (device, command) = (self.context.vk(), self.command);
        let region = vk::BufferImageCopy::default()
            .image_subresource(layers(vk::ImageAspectFlags::COLOR))
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        let buffer = self.slot.present.as_ref().expect("made").buffer;
        if let Some(image) = graded {
            // SAFETY: the graded image is in TRANSFER_SRC layout and the buffer holds `size` bytes
            unsafe {
                device.cmd_copy_image_to_buffer(command, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[region])
            };
            self.presenting = Some((width, height, format));
            return;
        }
        let resolved = self.resolved.get_mut(&address).expect("found");
        let layout = resolved.layout;
        image_barrier(
            device,
            command,
            resolved.image.image,
            resolved.image.aspect,
            layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        // SAFETY: the image is in TRANSFER_SRC layout and the buffer holds `size` bytes
        unsafe {
            device.cmd_copy_image_to_buffer(
                command,
                resolved.image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[region],
            )
        };
        image_barrier(
            device,
            command,
            resolved.image.image,
            resolved.image.aspect,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            layout,
        );
        self.presenting = Some((width, height, format));
    }

    /// Debugging (env FREY_OUTPUT_STATS): every resolve output's texels summarised, GPU-only
    /// ones included (waits for the GPU).
    fn log_output_stats(&mut self) {
        if self.finish().is_err() {
            return;
        }
        let mut addresses: Vec<u32> = self.resolved.keys().copied().collect();
        addresses.sort_unstable();
        for address in addresses {
            let Some(resolved) = self.resolved.get(&address) else { continue };
            let image = &resolved.image;
            let (width, height, format) = (image.width, image.height, image.format);
            let Ok(pixels) = self.context.read_image(image, resolved.layout) else { continue };
            let texels = (width * height) as usize;
            let channels: Vec<Vec<f32>> = match format {
                vk::Format::R16G16B16A16_SFLOAT if pixels.len() >= texels * 8 => (0..4)
                    .map(|channel| {
                        (0..texels)
                            .map(|texel| half_to_f32(u16::from_le_bytes([pixels[texel * 8 + channel * 2], pixels[texel * 8 + channel * 2 + 1]])))
                            .collect()
                    })
                    .collect(),
                _ if texel_bytes(format) == 4 && pixels.len() >= texels * 4 => (0..4)
                    .map(|channel| (0..texels).map(|texel| pixels[texel * 4 + channel] as f32 / 255.0).collect())
                    .collect(),
                _ => continue,
            };
            let summary: Vec<String> = channels
                .iter()
                .map(|values| {
                    let finite = || values.iter().copied().filter(|v| v.is_finite());
                    let count = finite().count().max(1) as f32;
                    format!(
                        "[{:.4}..{:.4} mean {:.4} nan {} inf {}]",
                        finite().fold(f32::MAX, f32::min),
                        finite().fold(f32::MIN, f32::max),
                        finite().sum::<f32>() / count,
                        values.iter().filter(|v| v.is_nan()).count(),
                        values.iter().filter(|v| v.is_infinite()).count()
                    )
                })
                .collect();
            eprintln!("output {address:08X} {width}x{height} {format:?} frame {}: {}", self.frames, summary.join(" "));
        }
    }

    /// A resolve's output as RGBA8 (debug captures only: waits for the GPU).
    fn read_resolved(&mut self, address: u32) -> Option<(u32, u32, Vec<u8>)> {
        self.finish().ok()?;
        let resolved = self.resolved.get_mut(&address)?;
        let layout = resolved.layout;
        let image = &resolved.image;
        let (width, height, format) = (image.width, image.height, image.format);
        let pixels = self.context.read_image(image, layout).ok()?;
        Some((width, height, dump_rgba8(format, pixels)))
    }
}

/// An image's texels as RGBA8 for dumps (`rgba8`; FREY_DUMP_FLOAT_SCALE: float texels
/// multiplied first, depths and distances above 1)
fn dump_rgba8(format: vk::Format, pixels: Vec<u8>) -> Vec<u8> {
    let scale: f32 = std::env::var("FREY_DUMP_FLOAT_SCALE")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(1.0);
    rgba8(format, pixels, scale)
}

/// Whether `height` rows from row `y` lie in an image `image_height` high, rounded up to whole
/// tiles (a band's scissor may end on a tile boundary past the image's last row)
fn band_fits(y: u32, height: u32, image_height: u32) -> bool {
    y + height <= image_height.next_multiple_of(frey_gpu::tiling::TILE)
}

/// A 16-bit float's value
fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 10) & 0x1F) as i32;
    let mantissa = (bits & 0x3FF) as f32;
    sign * match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

/// Bytes of a texel of an output or front buffer image format
fn texel_bytes(format: vk::Format) -> u32 {
    match format {
        vk::Format::R16G16B16A16_SFLOAT => 8,
        vk::Format::R8_UNORM => 1,
        _ => 4,
    }
}

/// An image's texels as RGBA8: float texels times `scale`, clamped to [0, 1], depth (R32F) as
/// grey; 2:10:10:10 (a front buffer: Forza Horizon 2) to 8 bits a channel
/// The display table scanout uses (`GammaLut::scanout_kind`). Debugging (env
/// FREY_GAMMA_KIND=pwl|table): that table whatever the display controller says, to test which
/// one the title means
fn scanout_kind(bus: &mut dyn GpuBus) -> frey_gpu::display::LutKind {
    use frey_gpu::display::{GammaLut, LutKind};
    static FORCED: std::sync::OnceLock<Option<LutKind>> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| match std::env::var("FREY_GAMMA_KIND").as_deref() {
        Ok("pwl") => Some(LutKind::Pwl),
        Ok("table") => Some(LutKind::Table),
        _ => None,
    });
    forced.unwrap_or_else(|| GammaLut::scanout_kind(bus.registers().get(frey_gpu::display::D1GRPH_CONTROL)))
}

fn rgba8(format: vk::Format, pixels: Vec<u8>, scale: f32) -> Vec<u8> {
    let half = |bits: u16| {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = ((bits >> 10) & 0x1F) as i32;
        let mantissa = (bits & 0x3FF) as f32;
        sign * match exponent {
            0 => mantissa * 2f32.powi(-24),
            31 => f32::INFINITY,
            _ => (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
        }
    };
    let byte = |value: f32| ((value * scale).clamp(0.0, 1.0) * 255.0).round() as u8;
    let pixels = match format {
        vk::Format::R16G16B16A16_SFLOAT => pixels
            .chunks_exact(2)
            .map(|c| byte(half(u16::from_le_bytes([c[0], c[1]]))))
            .collect(),
        vk::Format::R32_SFLOAT => pixels
            .chunks_exact(4)
            .flat_map(|c| {
                let v = byte(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                [v, v, v, 0xFF]
            })
            .collect(),
        vk::Format::R8_UNORM => pixels.iter().flat_map(|&v| [v, v, v, 0xFF]).collect(),
        vk::Format::A2B10G10R10_UNORM_PACK32 => pixels
            .chunks_exact(4)
            .flat_map(|c| {
                let word = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let channel = |shift: u32| (((word >> shift) & 0x3FF) * 255 / 0x3FF) as u8;
                [channel(0), channel(10), channel(20), ((word >> 30) * 255 / 3) as u8]
            })
            .collect(),
        vk::Format::R16G16_SFLOAT => pixels
            .chunks_exact(4)
            .flat_map(|c| {
                let x = byte(half(u16::from_le_bytes([c[0], c[1]])));
                let y = byte(half(u16::from_le_bytes([c[2], c[3]])));
                [x, y, 0, 0xFF]
            })
            .collect(),
        _ => pixels,
    };
    pixels
}

/// `count` words of guest memory from `address` (word aligned), read straight into the
/// vector and swapped in place (`swap_words`): one copy instead of bytes, then words.
/// `read_swapped_words` into `words` (its capacity reused)
fn read_swapped_words_into(
    bus: &mut dyn GpuBus,
    address: u32,
    count: usize,
    endian: u32,
    words: &mut Vec<u32>,
) {
    words.clear();
    match bus.physical_bytes(address, count * 4) {
        Some(bytes) => {
            words.resize(count, 0);
            copy_swapped_words(bytes, words, endian);
        }
        None => *words = read_swapped_words(bus, address, count, endian),
    }
}

fn read_swapped_words(bus: &mut dyn GpuBus, address: u32, count: usize, endian: u32) -> Vec<u32> {
    let mut words = vec![0u32; count];
    // SAFETY: u32 has no padding and any byte pattern is a valid u32
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), count * 4)
    };
    bus.read_bytes(address, bytes);
    swap_words(&mut words, endian);
    words
}

/// Guest bytes to words as `read_swapped_words` makes them (little-endian loads, then the
/// endian swap `endian`), written into `out` in one pass
fn copy_swapped_words(bytes: &[u8], out: &mut [u32], endian: u32) {
    let words = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("4 bytes")));
    match endian {
        ENDIAN_NONE => out.iter_mut().zip(words).for_each(|(o, v)| *o = v),
        ENDIAN_8_IN_16 => out
            .iter_mut()
            .zip(words)
            .for_each(|(o, v)| *o = ((v & 0x00FF_00FF) << 8) | ((v >> 8) & 0x00FF_00FF)),
        ENDIAN_8_IN_32 => out.iter_mut().zip(words).for_each(|(o, v)| *o = v.swap_bytes()),
        _ => out.iter_mut().zip(words).for_each(|(o, v)| *o = v.rotate_left(16)),
    }
}

/// Words read as little-endian from guest bytes, after the endian swap `endian`
/// (sq_tex_endian: none, 8-in-16, 8-in-32, 16-in-32) for the whole buffer
fn swap_words(words: &mut [u32], endian: u32) {
    match endian {
        ENDIAN_NONE => {}
        ENDIAN_8_IN_16 => {
            for v in words {
                *v = ((*v & 0x00FF_00FF) << 8) | ((*v >> 8) & 0x00FF_00FF);
            }
        }
        ENDIAN_8_IN_32 => {
            for v in words {
                *v = v.swap_bytes();
            }
        }
        _ => {
            for v in words {
                *v = v.rotate_left(16);
            }
        }
    }
}

/// The bytes of `words` as stored on the (little-endian) host
fn word_bytes(words: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding and any byte pattern is a valid u8
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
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
    fn idle(&mut self, bus: &mut dyn GpuBus) {
        // Exported memory is published before the title sees the command processor idle
        if !(self.exports_pending.is_empty() && self.exports_ready.is_empty()) {
            if let Err(error) = self.settle_exports(bus) {
                self.log.push(format!("memory export at idle: {error}"));
            }
        }
        if !self.slot.sample_events.is_empty() {
            // The title may poll memory for these counts and send nothing until they arrive:
            // their work goes to the GPU now
            if debug().sample_wait {
                if let Err(error) = self.finish_for("sample counts") {
                    self.log.push(format!("sample count finish: {error}"));
                }
            } else if let Err(error) = self.flush() {
                self.log.push(format!("sample count flush: {error}"));
            }
        }
        // Not waited for: the thread looks again while they are pending (`results_pending`)
        // and handles new packets meanwhile (waiting here held up every empty ring, 12 % of
        // the NFS race's GPU thread)
        self.poll();
        if !self.sample_writes.is_empty() || !self.delayed_samples.is_empty() {
            self.write_back(bus);
        }
    }

    fn results_pending(&self) -> bool {
        !self.slot.sample_events.is_empty()
            || self.in_flight.iter().any(|flight| !flight.slot.sample_events.is_empty())
    }

    fn sample_count(&mut self, bus: &mut dyn GpuBus, address: u32) -> bool {
        // RB_SURFACE_INFO MSAA_SAMPLES (bits 16-17): 1, 2 or 4 samples a pixel
        self.query_scale = 1 << ((bus.registers().get(reg::RB_SURFACE_INFO) >> 16) & 3).min(2);
        self.close_query();
        self.sample_events += 1;
        self.slot.sample_events.push((address, self.slot.queries_ended));
        if debug().log_samples {
            eprintln!(
                "sample event frame {} {address:08X} window {:08X} scissor {:08X}-{:08X} draws {} closed {}",
                self.frames,
                bus.registers().get(PA_SC_WINDOW_OFFSET),
                bus.registers().get(PA_SC_WINDOW_SCISSOR_TL),
                bus.registers().get(PA_SC_WINDOW_SCISSOR_BR),
                self.draws,
                self.slot.queries_ended
            );
        }
        self.counting_samples = true;
        if self.slot.queries_ended + 1 >= SAMPLE_QUERIES {
            // The pool is full: the next recording opens a query of its own
            if let Err(error) = self.flush() {
                self.log.push(format!("sample count flush: {error}"));
            }
        } else if self.pass.is_some() {
            self.open_query();
        }
        true
    }

    fn draw(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        // Debugging (env FREY_LOG_FRAME_DRAWS=<frame>): every draw of that frame in order
        if debug().frame_draws == Some(self.frames) {
            let r = bus.registers();
            eprintln!(
                "frame draw {} vs {:08x} ps {:08x} prim {} count {} source {} major {} vgt {:08X?} ib {:08X} surface {:08X} color {:08X} depth {:08X} blend {:08X} mode {:08X} depthcontrol {:08X} mask {:08X} window {:08X} t0 {:08X} vport {:?} vte {:08X} clip {:08X} sc_mode {:08X} poly_offset {:?} stencil {:08X} {:08X} depth_clear {:08X} fetch {:08X?} const windows {:08X} {:08X} ps c0-5 {:?} window scissor {:08X}-{:08X} screen scissor {:08X}-{:08X}",
                self.draws,
                draw.vertex_hash >> 32,
                draw.pixel_hash >> 32,
                draw.primitive(),
                draw.count(),
                draw.source_select(),
                // VGT_DRAW_INITIATOR major mode (bits 2-3), and VGT 0x2284-0x228F: output path,
                // tessellation, the grouper's prim type and vector 0/1 layout (R600's order)
                (draw.initiator >> 2) & 3,
                (0x2284..0x2290).map(|i| r.get(i)).collect::<Vec<_>>(),
                if draw.source_select() == SOURCE_DMA { draw.payload.first().copied().unwrap_or(0) } else { 0 },
                r.get(reg::RB_SURFACE_INFO),
                r.get(0x2001),
                r.get(reg::RB_DEPTH_INFO),
                r.get(0x2201),
                r.get(reg::RB_MODECONTROL),
                r.get(0x2200),
                r.get(0x2104),
                r.get(PA_SC_WINDOW_OFFSET),
                r.get(reg::FETCH_CONSTANTS + 1),
                (0x210F..0x2115).map(|i| f32::from_bits(r.get(i))).collect::<Vec<_>>(),
                r.get(reg::PA_CL_VTE_CNTL),
                r.get(PA_CL_CLIP_CNTL),
                // PA_SU_SC_MODE_CNTL and PA_SU_POLY_OFFSET_FRONT/BACK_SCALE/OFFSET (a2xx rnndb)
                r.get(reg::PA_SU_SC_MODE_CNTL),
                (0x2380..0x2384).map(|i| f32::from_bits(r.get(i))).collect::<Vec<_>>(),
                r.get(RB_STENCILREFMASK),
                r.get(RB_STENCILREFMASK_BF),
                r.get(RB_DEPTH_CLEAR),
                (0..42).map(|i| r.get(reg::FETCH_CONSTANTS + i)).collect::<Vec<_>>(),
                r.get(SQ_VS_CONST),
                r.get(SQ_PS_CONST),
                (0..24).map(|i| f32::from_bits(r.get(reg::FLOAT_CONSTANTS + shader::STAGE_CONSTANTS * 4 + i))).collect::<Vec<_>>(),
                r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
                r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
                r.get(0x200E),
                r.get(0x200F),
            );
        }
        match bus.registers().get(reg::RB_MODECONTROL) & 7 {
            MODE_COLOR_DEPTH => self.draw_color(bus, draw),
            MODE_DEPTH_ONLY => {
                self.depth_only = true;
                let result = self.draw_color(bus, draw);
                self.depth_only = false;
                // Depth and colour at the same EDRAM place are one memory: writing that depth
                // overwrites the colour too (Beyond Good & Evil HD clears its glow buffer with
                // a depth-only draw there). Approximation: the colour target is cleared to 0
                // whole (the depth bits of that clear read as colour 0)
                // Only a clear: a screen-space rectangle with clipping off (a depth pass over a
                // target that happens to share the place keeps its colour)
                let shared = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF
                    == bus.registers().get(COLOR_INFO_REGISTERS[0]) & 0xFFF;
                let clear_like = draw.primitive() == primitive::RECTANGLE_LIST
                    && bus.registers().get(PA_CL_CLIP_CNTL) & CLIP_DISABLE != 0;
                if shared && clear_like && result.is_ok() {
                    if self.depth_as_color(bus)? {
                        return Ok(());
                    }
                    self.ignored_note("depth-only draw over its colour target: colour cleared");
                    return self.clear_color_target(bus);
                }
                result
            }
            MODE_COPY => self.resolve(bus, draw),
            0 => {
                self.ignored_note("draw with EDRAM mode 0 (nothing written) skipped");
                Ok(())
            }
            other => Err(format!("EDRAM mode {other}")),
        }
    }

    fn frame_end(&mut self, bus: &mut dyn GpuBus, front_buffer: u32) {
        self.frames += 1;
        self.pipeline_cache.save(&self.context.device, false);
        self.update_presenter(front_buffer);
        if !self.present_front_buffer(bus, front_buffer) && !crate::present::active() {
            self.copy_front_buffer(bus, front_buffer);
        }
        // The title may read exported memory once the frame's commands are done
        if let Err(error) = self.settle_exports(bus) {
            self.log.push(format!("memory export at frame end: {error}"));
        }
        let _ = self.flush();
        self.poll();
        self.write_back(bus);
        if debug().output_stats.contains(&self.frames) {
            self.log_output_stats();
        }
        if let Some(renderdoc) = &self.renderdoc {
            match self.capture {
                Capture::Asked => {
                    renderdoc.start();
                    self.capture = Capture::Capturing;
                }
                Capture::Capturing => {
                    renderdoc.end();
                    self.capture = Capture::Idle;
                }
                Capture::Idle => {}
            }
        }
    }

    fn request_capture(&mut self) -> bool {
        if self.renderdoc.is_none() {
            return false;
        }
        if self.capture == Capture::Idle {
            self.capture = Capture::Asked;
        }
        true
    }

    fn finish(&mut self) {
        let _ = self.finish();
    }

    fn latest_frame_into(&mut self, rgba: &mut Vec<u8>) -> Option<(u32, u32)> {
        self.poll();
        let (buffer, width, height, format) = self.shown.as_ref()?;
        let (width, height, format) = (*width, *height, *format);
        let mapped = buffer.mapped?;
        let size = (width * height * texel_bytes(format)) as usize;
        // SAFETY: the buffer holds the frame a finished submission copied there
        let texels = unsafe { std::slice::from_raw_parts(mapped, size) };
        rgba.clear();
        match format {
            vk::Format::R8G8B8A8_UNORM => rgba.extend_from_slice(texels),
            other => rgba.extend(rgba8(other, texels.to_vec(), 1.0)),
        }
        Some((width, height))
    }

    fn latest_frame(&mut self) -> Option<(u32, u32, Vec<u8>)> {
        self.poll();
        let mut rgba = Vec::new();
        let (width, height) = self.latest_frame_into(&mut rgba)?;
        Some((width, height, rgba))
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
        ) + &self.presenter.as_ref().map_or(String::new(), |presenter| {
            format!(
                "\n  swapchain: {} frames presented, {} dropped (no free image), made {} times",
                presenter.presented, presenter.dropped, presenter.remakes
            )
        }) + &format!(
            "\n  rendering passes begun: {} for draws, {} for copies by drawing; {} sample count events; render area heights {:?}",
            self.passes_begun[0], self.passes_begun[1], self.sample_events, self.area_heights
        ) + &format!(
            "\n  pipelines created in {:.1} ms (longest {:.2} ms); pipeline cache loaded {} KiB; shaders translated in {:.1} ms (longest {:.2} ms)",
            self.pipeline_nanos.0 as f64 / 1e6,
            self.pipeline_nanos.1 as f64 / 1e6,
            self.pipeline_cache.loaded_bytes / 1024,
            self.shader_nanos.0 as f64 / 1e6,
            self.shader_nanos.1 as f64 / 1e6
        ) + &format!(
            "\n  GPU wait at submissions: {:.1} ms total, {:.1} ms longest; waits for memory exports: {}; by reason: {}",
            self.gpu_wait_micros.0 as f64 / 1e3,
            self.gpu_wait_micros.1 as f64 / 1e3,
            self.export_waits,
            {
                let mut reasons: Vec<_> = self.wait_by_reason.iter().collect();
                reasons.sort_by_key(|(_, micros)| std::cmp::Reverse(**micros));
                reasons
                    .iter()
                    .map(|(reason, micros)| format!("{reason} {:.1} ms", **micros as f64 / 1e3))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        ) + &format!(
            "\n  draws with the previous constants: {}, without a new descriptor binding: {}; resolve outputs made: {} colour, {} depth, {} dropped (memory written by the CPU); draws prepared again: {}",
            self.constants_reused, self.binds_skipped, self.outputs_made[0], self.outputs_made[1], self.overwritten_outputs, self.draws_restarted
        ) + &format!(
            "\n  vertex buffers: {} words copied, {} copies bound again\n  texture uploads: {} new, {} constant changed, {} memory written",
            self.vertex_words_copied, self.vertex_copies_reused,
            self.upload_reasons[0], self.upload_reasons[1], self.upload_reasons[2]
        ) + &self
            .ignored_fetch
            .iter()
            .map(|(what, count)| format!("\n  not applied or approximated, {count} times: {what}"))
            .collect::<String>()
            + &self
                .target_formats
                .iter()
                .enumerate()
                .filter(|(_, &count)| count > 0)
                .map(|(format, count)| {
                    format!(
                        "\n  render target format {format}: {count} draws (1 is treated as 0)"
                    )
                })
                .collect::<String>()
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        let _ = self.finish();
        for slot in std::mem::take(&mut self.spare_slots)
            .into_iter()
            .chain(std::iter::once(std::mem::replace(
                &mut self.slot,
                Slot {
                    upload: Buffer::default(),
                    command_pool: vk::CommandPool::null(),
                    command: vk::CommandBuffer::null(),
                    descriptor_pool: vk::DescriptorPool::null(),
                    sets: HashMap::default(),
                    copy_sets: HashMap::default(),
                    buffer_set: None,
                    present: None,
                    query_pool: vk::QueryPool::null(),
                    queries_ended: 0,
                    query_open: false,
                    sample_events: Vec::new(),
                    query_scales: Vec::new(),
                },
            )))
        {
            self.context.destroy_buffer(&slot.upload);
            if let Some(present) = &slot.present {
                self.context.destroy_buffer(present);
            }
            // SAFETY: the GPU is idle (finish waited)
            unsafe {
                self.context.vk().destroy_descriptor_pool(slot.descriptor_pool, None);
                self.context.vk().destroy_command_pool(slot.command_pool, None);
                self.context.vk().destroy_query_pool(slot.query_pool, None);
            }
        }
        self.print_trace();
        self.context.destroy_buffer(&self.vertex_cache_buffer);
        self.context.destroy_buffer(&self.trace_buffer);
        if let Some((buffer, ..)) = self.shown.take() {
            self.context.destroy_buffer(&buffer);
        }
        for buffer in std::mem::take(&mut self.buffer_pool) {
            self.context.destroy_buffer(&buffer);
        }
        for fence in std::mem::take(&mut self.spare_fences) {
            // SAFETY: as above
            unsafe { self.context.vk().destroy_fence(fence, None) };
        }
        self.pipeline_cache.destroy(&self.context.device);
        if let Some(mut presenter) = self.presenter.take() {
            presenter.destroy(&self.context.device);
            crate::present::set_active(self.window_changes, false);
        }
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
            for sampler in self.samplers.values() {
                device.destroy_sampler(*sampler, None);
            }
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_descriptor_set_layout(self.buffer_layout, None);
        }
        for target in self.targets.values() {
            self.context.destroy_image(&target.image);
        }
        for resolved in self.resolved.values().chain(self.parked.values()).chain(self.packed_depth.values()) {
            self.context.destroy_image(&resolved.image);
        }
        for cropped in self.cropped.values() {
            self.context.destroy_image(&cropped.image);
        }
        for cube in self.resolved_cubes.values() {
            for face in cube.faces {
                // SAFETY: the GPU is idle
                unsafe { self.context.vk().destroy_image_view(face, None) };
            }
            self.context.destroy_image(&cube.image);
        }
        self.copier.destroy(self.context.vk());
        self.gamma_pass.destroy(self.context.vk());
        if let Some((image, ..)) = self.ramp_image.take() {
            self.context.destroy_image(&image);
        }
        if let Some(image) = self.graded.take() {
            self.context.destroy_image(&image);
        }
        self.depth_color.destroy(self.context.vk());
        for views in self.depth_views.values() {
            for &view in views {
                // SAFETY: the GPU is idle
                unsafe { self.context.vk().destroy_image_view(view, None) };
            }
        }
        for texture in self.textures.values() {
            self.context.destroy_image(&texture.image);
        }
        self.context.destroy_image(&self.blank);
        self.context.destroy_image(&self.blank_cube);
    }
}

/// IEEE single to IEEE half, rounding to nearest even (memory exports of half floats).
fn float_to_half(bits: u32) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x7F_FFFF;
    if exponent == 0xFF {
        return sign | 0x7C00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let round = |value: u32, shift: u32| {
        let (kept, rest, halfway) = (value >> shift, value & ((1 << shift) - 1), 1 << (shift - 1));
        kept + (rest > halfway || (rest == halfway && kept & 1 == 1)) as u32
    };
    let biased = exponent - 127 + 15;
    if biased >= 0x1F {
        return sign | 0x7C00;
    }
    if biased <= 0 {
        if biased < -10 {
            return sign;
        }
        return sign | round(mantissa | 0x80_0000, (14 - biased) as u32) as u16;
    }
    sign | round((biased as u32) << 23 | mantissa, 13) as u16
}


#[cfg(test)]
mod audit_deep {
    use super::*;

    // Generated from VulkanRenderer::shader's exact key calculation on 211d370.
    #[allow(unused_assignments)]
    fn extracted_key(words_hash: u64, words: &[u32], control: shader::ControlConstants) -> u64 {
        let stage = Stage::Vertex;
        let variant = 0u64;
        let (volumes, cubes) = (0u32, 0u32);
        let (bools, loops) = shader::control_constants_used(words);
        let mut control = control;
        let mut control_key = 0u64;
        for index in &bools {
            control_key = control_key.rotate_left(5)
                ^ (*index as u64) << 1
                ^ (control.bools[(*index / 32) as usize % 8] >> (index % 32) & 1) as u64;
        }
        for id in &loops {
            control_key = control_key.rotate_left(7) ^ (*id as u64) << 32 ^ control.loops[*id as usize % 32] as u64;
        }
        if stage == Stage::Pixel {
            control_key ^= (control.float10_targets as u64) << 56;
            control_key ^= (control.unorm_targets as u64) << 48;
            control.patch = 0;
        } else {
            control_key ^= (control.patch as u64) << 40;
            control.float10_targets = 0;
            control.unorm_targets = 0;
        }
        let key = words_hash
            ^ variant.wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ (volumes as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (cubes as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ control_key.wrapping_mul(0x1656_67B1_9E37_79F9);

        key
    }

    fn pack_cf(clauses: &[u64]) -> Vec<u32> {
        clauses.chunks(2).flat_map(|pair| {
            let slot = pair[0] as u128 | ((pair.get(1).copied().unwrap_or(0) as u128) << 48);
            [slot as u32, (slot >> 32) as u32, (slot >> 64) as u32]
        }).collect()
    }

    fn synthetic_loops(depth: usize, sequential: bool) -> Vec<u32> {
        let start = |id: usize| (7u64 << 44) | ((id as u64) << 16);
        let end = 8u64 << 44;
        let mut clauses = Vec::new();
        if sequential {
            for id in 0..depth { clauses.extend([start(id), 0, end]); }
        } else {
            for id in 0..depth { clauses.push(start(id)); }
            clauses.push(0);
            for _ in 0..depth { clauses.push(end); }
        }
        clauses.push(2u64 << 44); // Final EXEC_END exports the loop result
        let alu_address = clauses.len().div_ceil(2) as u64;
        for clause in &mut clauses {
            if *clause == 0 { *clause = (1u64 << 44) | (1 << 12) | alu_address; }
        }
        *clauses.last_mut().unwrap() = (2u64 << 44) | (1 << 12) | (alu_address + 1);
        let mut words = pack_cf(&clauses);
        // ADDv r0 = r0 + c0, then export position = r0 + r0. With c0 != 0,
        // changing the number of iterations changes the exported position.
        let alu = (0xfu128 << 16) | (63u128 << 26) | (1u128 << 95);
        let export = alu | 62 | (1u128 << 15) | (1u128 << 94);
        for slot in [alu, export] {
            words.extend([slot as u32, (slot >> 32) as u32, (slot >> 64) as u32]);
        }
        words
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn audit_deep_shader_control_key_collision() {
        let words = synthetic_loops(2, true);
        assert_eq!(shader::control_constants_used(&words).1, [0, 1]);
        let mut a = shader::ControlConstants::default();
        a.loops[0] = 0x10001;
        a.loops[1] = 0x10001;
        let mut b = a;
        b.loops[0] = 0x10003;
        b.loops[1] = 0x10101;
        // The old folded key of both states is the same
        assert_eq!(extracted_key(0x12345678, &words, a), extracted_key(0x12345678, &words, b));
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut key = |renderer: &mut VulkanRenderer, control| {
            renderer.control = control;
            renderer.shader(&words, 0x12345678, Stage::Vertex, 0, (0, 0)).unwrap()
        };
        let (ka, kb) = (key(&mut renderer, a), key(&mut renderer, b));
        assert_ne!(ka, kb, "different loop constants must get their own cache entries");
        assert_eq!(key(&mut renderer, a), ka, "the first state finds its own entry again");
        let spirv = |key| renderer.shaders[&key].as_ref().unwrap().translated.spirv.clone();
        assert_ne!(spirv(ka), spirv(kb));
    }

    #[test]
    fn audit_deep_empty_shader_returns_error() {
        let result = std::panic::catch_unwind(|| shader::translate(&[], Stage::Vertex, 0, 0, 0, &Default::default()));
        assert!(matches!(result, Ok(Err(_))), "Empty shader must be a recoverable error, not a host panic");
    }

    #[test]
    #[ignore = "Microbenchmark: run explicitly in release mode with one test thread"]
    fn audit_deep_bench_shader_nested_loops() {
        for count in [1u32, 4, 8, 16, 32] {
            let words = synthetic_loops(3, false);
            let mut control = shader::ControlConstants::default();
            control.loops[..3].fill(count);
            let mut samples = Vec::new();
            let mut length = 0;
            for _ in 0..5 {
                let started = std::time::Instant::now();
                let translated = shader::translate(&words, Stage::Vertex, 0, 0, 0, &control);
                samples.push(started.elapsed().as_nanos());
                // Past the unroll budget the translation is refused (a draw error), early
                length = translated.as_ref().map_or(0, |t| t.spirv.len());
                std::hint::black_box(&translated);
            }
            samples.sort();
            eprintln!("shader depth=3 count={count} input_words={} body_copies={} spirv_words={length} median_ms={:.3}", words.len(), count.pow(3), samples[2] as f64/1e6);
        }
    }
}


#[cfg(test)]
mod resolve_rectangle_tests {
    use super::*;

    #[test]
    fn each_tiled_pass_resolves_only_its_own_rectangle() {
        let bands = [[0, 0, 1280, 256], [0, 256, 1280, 512], [0, 512, 1280, 720]];
        for (pass, active) in bands.iter().enumerate() {
            let window_y = -(active[1] as i32);
            let window = (window_y as u32 & 0x7FFF) << 16;
            let scissor = [(active[1] as u32) << 16, 1280 | (active[3] as u32) << 16];
            for (index, &rectangle) in bands.iter().enumerate() {
                let (area, crop) = clipped_resolve_rect(
                    rectangle,
                    scissor,
                    window,
                    VTX_WINDOW_OFFSET_ENABLE,
                    1280,
                );
                if index == pass {
                    assert_eq!(area.offset, vk::Offset2D { x: 0, y: 0 });
                    assert_eq!(
                        area.extent,
                        vk::Extent2D {
                            width: 1280,
                            height: (active[3] - active[1]) as u32
                        }
                    );
                    assert_eq!(crop, [0, 0]);
                } else {
                    assert_eq!(
                        area.extent.height, 0,
                        "rectangle {index} ran in pass {pass}"
                    );
                }
            }
        }
    }

    #[test]
    fn resolve_subrectangle_keeps_its_destination_offset() {
        let (area, crop) = clipped_resolve_rect([20, 30, 80, 90], [0, 100 | 100 << 16], 0, 0, 100);
        assert_eq!(area.offset, vk::Offset2D { x: 20, y: 30 });
        assert_eq!(
            area.extent,
            vk::Extent2D {
                width: 60,
                height: 60
            }
        );
        assert_eq!(crop, [20, 30]);
    }

    #[test]
    fn resolve_respects_separate_vertex_and_scissor_window_enables() {
        let window = ((-256i32 as u32) & 0x7FFF) << 16;
        let (area, _) = clipped_resolve_rect(
            [0, 256, 1280, 512],
            [SCISSOR_WINDOW_OFFSET_DISABLE, 1280 | 256 << 16],
            window,
            VTX_WINDOW_OFFSET_ENABLE,
            1280,
        );
        assert_eq!(area.offset, vk::Offset2D { x: 0, y: 0 });
        assert_eq!(
            area.extent,
            vk::Extent2D {
                width: 1280,
                height: 256
            }
        );
        let (area, _) = clipped_resolve_rect(
            [0, 0, 1280, 256],
            [256 << 16, 1280 | 512 << 16],
            window,
            0,
            1280,
        );
        assert_eq!(
            area.extent,
            vk::Extent2D {
                width: 1280,
                height: 256
            }
        );
    }
}

#[cfg(test)]
mod rectangle_expansion_tests {
    use super::*;

    fn assert_full_rectangle(indices: &[u32], points: &[[f64; 2]], expected_area: f64) {
        assert_eq!(indices.len(), 6);
        assert_eq!(points.len(), 4);
        let mut doubled_area = 0.0;
        for triangle in indices.chunks_exact(3) {
            let [a, b, c] = [
                points[triangle[0] as usize],
                points[triangle[1] as usize],
                points[triangle[2] as usize],
            ];
            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            assert!(
                cross.is_finite() && cross != 0.0,
                "degenerate triangle {triangle:?}: {points:?}"
            );
            doubled_area += cross.abs();
        }
        assert_eq!(
            doubled_area,
            2.0 * expected_area,
            "both triangles cover the rectangle"
        );
    }

    fn pair(x: u16, y: u16) -> u32 {
        x as u32 | (y as u32) << 16
    }

    #[test]
    fn signed_short4_rectangles_complete_components_and_uv_for_every_corner_order() {
        let orders = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for extent in [100i16, 32767] {
            for order in orders {
                // Position starts after an invariant packed attribute; UV remains float2.
                let vertex = |x: i16, y: i16, u: f32, v: f32| {
                    [
                        0xDEAD_BEEF,
                        pair(x as u16, y as u16),
                        pair(0, 32767),
                        u.to_bits(),
                        v.to_bits(),
                    ]
                };
                let mut data = [[
                    vertex(-extent, -extent, 0.0, 0.0),
                    vertex(extent, -extent, 1.0, 0.0),
                    vertex(extent, extent, 1.0, 1.0),
                ]
                .concat()];
                let indices = VulkanRenderer::expand_rectangles(
                    &order,
                    &mut data,
                    &[5],
                    Some((0, 1)),
                    26,
                    true,
                )
                .unwrap();
                assert_eq!(data[0].len(), 20);
                assert_eq!(
                    &data[0][15..],
                    &vertex(-extent, extent, 0.0, 1.0),
                    "extent {extent}, order {order:?}"
                );
                assert!(data[0]
                    .chunks_exact(5)
                    .all(|vertex| vertex[0] == 0xDEAD_BEEF));
                let points: Vec<_> = data[0]
                    .chunks_exact(5)
                    .map(|vertex| {
                        [
                            (vertex[1] as u16 as i16) as f64,
                            ((vertex[1] >> 16) as u16 as i16) as f64,
                        ]
                    })
                    .collect();
                assert_full_rectangle(&indices, &points, 4.0 * (extent as f64).powi(2));
            }
        }
    }

    #[test]
    fn unsigned_short4_rectangles_keep_values_above_the_signed_range() {
        let vertex = |x: u16, y: u16, u: f32, v: f32| {
            [pair(x, y), pair(0, u16::MAX), u.to_bits(), v.to_bits()]
        };
        let mut data = [[
            vertex(100, 200, 0.0, 0.0),
            vertex(50000, 200, 1.0, 0.0),
            vertex(50000, 60000, 1.0, 1.0),
        ]
        .concat()];
        let indices =
            VulkanRenderer::expand_rectangles(&[0, 1, 2], &mut data, &[4], Some((0, 0)), 26, false)
                .unwrap();
        assert_eq!(&data[0][12..], &vertex(100, 60000, 0.0, 1.0));
        let points: Vec<_> = data[0]
            .chunks_exact(4)
            .map(|vertex| [(vertex[0] as u16) as f64, (vertex[0] >> 16) as f64])
            .collect();
        assert_full_rectangle(&indices, &points, (50000.0 - 100.0) * (60000.0 - 200.0));
    }

    #[test]
    fn float2_rectangles_keep_float_positions_and_uv() {
        let vertex =
            |x: f32, y: f32, u: f32, v: f32| [x.to_bits(), y.to_bits(), u.to_bits(), v.to_bits()];
        let mut data = [[
            vertex(-100.0, -50.0, 0.0, 0.0),
            vertex(100.0, -50.0, 1.0, 0.0),
            vertex(100.0, 50.0, 1.0, 1.0),
        ]
        .concat()];
        let indices =
            VulkanRenderer::expand_rectangles(&[0, 1, 2], &mut data, &[4], Some((0, 0)), 37, false)
                .unwrap();
        assert_eq!(&data[0][12..], &vertex(-100.0, 50.0, 0.0, 1.0));
        let points: Vec<_> = data[0]
            .chunks_exact(4)
            .map(|vertex| {
                [
                    f32::from_bits(vertex[0]) as f64,
                    f32::from_bits(vertex[1]) as f64,
                ]
            })
            .collect();
        assert_full_rectangle(&indices, &points, 200.0 * 100.0);
    }

    #[test]
    fn half2_rectangles_complete_half_components_and_float_uv() {
        let vertex = |x: f32, y: f32, u: f32, v: f32| {
            [
                pair(float_to_half(x.to_bits()), float_to_half(y.to_bits())),
                u.to_bits(),
                v.to_bits(),
            ]
        };
        let mut data = [[
            vertex(-2.0, -4.0, 0.0, 0.0),
            vertex(2.0, -4.0, 1.0, 0.0),
            vertex(2.0, 4.0, 1.0, 1.0),
        ]
        .concat()];
        let indices =
            VulkanRenderer::expand_rectangles(&[0, 1, 2], &mut data, &[3], Some((0, 0)), 31, false)
                .unwrap();
        assert_eq!(&data[0][9..], &vertex(-2.0, 4.0, 0.0, 1.0));
        let points: Vec<_> = data[0]
            .chunks_exact(3)
            .map(|vertex| {
                [
                    half_to_f32(vertex[0] as u16) as f64,
                    half_to_f32((vertex[0] >> 16) as u16) as f64,
                ]
            })
            .collect();
        assert_full_rectangle(&indices, &points, 4.0 * 8.0);
    }
}

#[cfg(test)]
mod audit_frey_vulkan {
    use super::*;

    #[test]
    fn band_fits_within_its_image() {
        // A lower band of a 720-high image, whose scissor may end on a tile boundary
        assert!(band_fits(512, 208, 720));
        assert!(band_fits(512, 224, 720));
        // A whole 720-high image starting inside an old output of its size is not a band
        assert!(!band_fits(480, 720, 720));
    }
    struct Bus {
        registers: frey_gpu::registers::Registers,
    }
    impl GpuBus for Bus {
        fn read_physical(&mut self, _: u32) -> u32 {
            0
        }
        fn write_physical(&mut self, _: u32, _: u32) {}
        fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
            &mut self.registers
        }
    }

    /// A resolved depth image has two views of one guest allocation: numeric depth for
    /// depth-format fetches, and stored D24FS8 bytes for an RGBA8 reinterpretation.
    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn depth_resolve_selects_packed_bits_and_preserves_numeric_depth_across_bands() {
        struct DepthBus {
            registers: frey_gpu::registers::Registers,
        }
        impl GpuBus for DepthBus {
            fn read_physical(&mut self, _: u32) -> u32 {
                0
            }
            fn write_physical(&mut self, _: u32, _: u32) {}
            fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
                &mut self.registers
            }
            fn range_version(&self, _: u32, _: u32) -> Option<u32> {
                Some(0)
            }
        }
        const WIDTH: u32 = 32;
        const ROWS: u32 = 32;
        const DESTINATION: u32 = 0x4000;
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = DepthBus {
            registers: Default::default(),
        };
        for (register, value) in [
            (reg::RB_SURFACE_INFO, WIDTH),
            (reg::RB_COLOR_INFO, 0),
            (reg::RB_DEPTH_INFO, DEPTH_FLOAT | 1),
            (reg::RB_COPY_CONTROL, (1 << 20) | 4),
            (reg::RB_COPY_DEST_BASE, DESTINATION),
            (reg::RB_COPY_DEST_PITCH, WIDTH | ((2 * ROWS) << 16)),
        ] {
            bus.registers.set(register, value);
        }
        let target = VulkanRenderer::color_target(&mut bus).unwrap();
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: WIDTH,
                height: ROWS,
            },
        };
        bus.registers.set(RB_DEPTH_CLEAR, 0xE000_00A5); // E4M20 .5, stencil A5.
        renderer
            .clear_rect(&mut bus, target, area, false, true)
            .unwrap();
        renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
        // The next packet describes only the remaining 32 rows of the same 64-row image.
        // Its source starts at y=0 while its destination starts at y=32.
        bus.registers.set(RB_DEPTH_CLEAR, 0xD000_005A); // E4M20 .25, stencil 5A.
        renderer
            .clear_rect(&mut bus, target, area, false, true)
            .unwrap();
        bus.registers
            .set(reg::RB_COPY_DEST_BASE, DESTINATION + WIDTH * ROWS * 4);
        bus.registers
            .set(reg::RB_COPY_DEST_PITCH, WIDTH | (ROWS << 16));
        renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
        assert_eq!(renderer.resolved[&DESTINATION].image.height, 2 * ROWS);
        assert_eq!(renderer.packed_depth[&DESTINATION].image.height, 2 * ROWS);
        let numeric_view = renderer.resolved[&DESTINATION].image.view;
        let packed_view = renderer.packed_depth[&DESTINATION].image.view;
        assert_ne!(packed_view, numeric_view);
        assert_eq!(
            renderer.resolved[&DESTINATION].version,
            renderer.packed_depth[&DESTINATION].version
        );
        let fetch = |bus: &mut DepthBus, format| {
            let words = [
                1 << 22,
                DESTINATION | format,
                (WIDTH - 1) | ((2 * ROWS - 1) << 13),
                (1 << 3 | 2 << 6 | 3 << 9) << 1,
                0,
                1 << 9,
            ];
            for (index, word) in words.into_iter().enumerate() {
                bus.registers.set(reg::FETCH_CONSTANTS + index as u32, word);
            }
        };
        fetch(&mut bus, FORMAT_8_8_8_8);
        assert_eq!(renderer.texture(&mut bus, 0).unwrap(), packed_view);
        for format in [22, 23] {
            fetch(&mut bus, format);
            assert_eq!(
                renderer.texture(&mut bus, 0).unwrap(),
                numeric_view,
                "format {format}"
            );
        }
        renderer.finish().unwrap();
        let numeric = &renderer.resolved[&DESTINATION];
        let numeric_bytes = renderer
            .context
            .read_image(&numeric.image, numeric.layout)
            .unwrap();
        let packed = &renderer.packed_depth[&DESTINATION];
        let packed_bytes = renderer
            .context
            .read_image(&packed.image, packed.layout)
            .unwrap();
        for (band, (depth, rgba)) in [(0.5f32, [0, 0, 0xA5, 0xE0]), (0.25, [0, 0, 0x5A, 0xD0])]
            .into_iter()
            .enumerate()
        {
            let start = band * (WIDTH * ROWS * 4) as usize;
            let end = start + (WIDTH * ROWS * 4) as usize;
            assert!(
                numeric_bytes[start..end]
                    .chunks_exact(4)
                    .all(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()) == depth),
                "numeric band {band}"
            );
            assert!(
                packed_bytes[start..end]
                    .chunks_exact(4)
                    .all(|pixel| pixel == rgba),
                "packed band {band}"
            );
        }
        // Reusing the same allocation for colour must not resurrect the older companion.
        renderer.park(DESTINATION);
        let color = renderer
            .context
            .image(
                WIDTH,
                2 * ROWS,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        renderer.clear_new_image(color.image);
        let color_view = color.view;
        renderer.resolved_writes += 1;
        renderer.resolved.insert(
            DESTINATION,
            Resolved {
                image: color,
                layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                version: renderer.resolved_writes,
            },
        );
        fetch(&mut bus, FORMAT_8_8_8_8);
        assert_eq!(renderer.texture(&mut bus, 0).unwrap(), color_view);
        assert_ne!(color_view, packed_view);
    }

    /// Every MRT in an aliased 4x pass shares its expanded sample layout. A narrow RT1
    /// must not cut RT0's render area in half while clearing a fullscreen lighting mask.
    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn aliased_msaa_draw_scales_all_mrts_before_binding() {
        struct VertexBus {
            registers: frey_gpu::registers::Registers,
            vertices: [u8; 24],
        }
        impl GpuBus for VertexBus {
            fn read_physical(&mut self, address: u32) -> u32 {
                address
                    .checked_sub(0x1000)
                    .and_then(|at| self.vertices.get(at as usize..at as usize + 4))
                    .map(|bytes| u32::from_be_bytes(bytes.try_into().unwrap()))
                    .unwrap_or(0)
            }
            fn write_physical(&mut self, _: u32, _: u32) {}
            fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
                &mut self.registers
            }
        }
        // gpu-005's homebrew float2 position shader. The pixel program below is synthetic:
        // one EXEC_END clause, two ADDv exports (C0 + C0 to RT0 and RT1).
        const VERTEX: [u32; 15] = [
            0x10011002, 0x00001200, 0xc4000000, 0, 0x1003c200, 0x22000000, 0x00080000, 0x00253b48,
            2, 0xc80f803e, 0, 0xc2000000, 0, 0, 0,
        ];
        let clause = (2u64 << 44) | (2 << 12) | 1;
        let mut pixel = vec![clause as u32, (clause >> 32) as u32, 0];
        for target in [0u128, 1] {
            let alu = target | (1 << 15) | (0xF << 16) | (63 << 26);
            pixel.extend([alu as u32, (alu >> 32) as u32, (alu >> 64) as u32]);
        }
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = VertexBus {
            registers: Default::default(),
            vertices: [0; 24],
        };
        let wide = TargetKey {
            base: 16,
            pitch: 64,
            format: 0,
        };
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: 64,
                height: 32,
            },
        };
        bus.registers.set(reg::RB_COLOR_CLEAR, 0xFF00_0000);
        renderer
            .clear_rect(&mut bus, wide, area, true, false)
            .unwrap();
        for (register, value) in [
            (reg::RB_SURFACE_INFO, 32 | (2 << 16)),
            (reg::RB_COLOR_INFO, 16),
            (COLOR_INFO_REGISTERS[1], 0),
            (COLOR_INFO_REGISTERS[2], 0),
            (COLOR_INFO_REGISTERS[3], 0),
            (reg::RB_COLOR_MASK, 0xFFFF),
            (reg::RB_COLORCONTROL, 1 << 5), // Disable blending.
            (reg::RB_MODECONTROL, 4),
            (reg::PA_CL_VTE_CNTL, 0x300),
            (reg::PA_SC_WINDOW_SCISSOR_BR, 32 | (16 << 16)),
            (reg::FETCH_CONSTANTS, 0x1003),
            (reg::FETCH_CONSTANTS + 1, (6 << 2) | 2),
        ] {
            bus.registers.set(register, value);
        }
        for component in 0..4 {
            bus.registers.set(
                reg::FLOAT_CONSTANTS + shader::STAGE_CONSTANTS * 4 + component,
                0.5f32.to_bits(),
            );
        }
        for (out, value) in bus
            .vertices
            .chunks_exact_mut(4)
            .zip([-0.5f32, -0.5, 31.5, -0.5, 31.5, 15.5])
        {
            out.copy_from_slice(&value.to_be_bytes());
        }
        let draw = Draw {
            opcode: 0,
            initiator: (3 << 16) | (SOURCE_AUTO << 6) | primitive::RECTANGLE_LIST,
            payload: &[],
            vertex_shader: &VERTEX,
            pixel_shader: &pixel,
            vertex_hash: frey_gpu::renderer::shader_hash(&VERTEX),
            pixel_hash: frey_gpu::renderer::shader_hash(&pixel),
        };
        renderer.draw(&mut bus, &draw).unwrap();
        renderer.finish().unwrap();
        let target = &renderer.targets[&wide];
        let pixels = renderer
            .context
            .read_image(&target.image, target.layout)
            .unwrap();
        for y in 0..32usize {
            for x in 0..64usize {
                let at = (y * 64 + x) * 4;
                assert_eq!(&pixels[at..at + 4], &[255; 4], "RT0 pixel ({x},{y})");
            }
        }
        assert!(renderer.targets.contains_key(&TargetKey {
            base: 0,
            pitch: 64,
            format: 0
        }));
        assert!(
            !renderer.targets.contains_key(&TargetKey {
                base: 0,
                pitch: 32,
                format: 0
            }),
            "the secondary target uses the same sample expansion as RT0"
        );
    }

    /// Three copy rectangles are submitted during every tiled pass. The two rectangles
    /// outside its scissor must not copy the colour that the active rectangle just cleared.
    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn tiled_resolve_keeps_scene_when_other_rectangles_are_scissored_out() {
        struct CopyBus {
            registers: frey_gpu::registers::Registers,
            vertices: [u8; 24],
        }
        impl GpuBus for CopyBus {
            fn read_physical(&mut self, address: u32) -> u32 {
                address
                    .checked_sub(0x1000)
                    .and_then(|at| self.vertices.get(at as usize..at as usize + 4))
                    .map(|bytes| u32::from_be_bytes(bytes.try_into().unwrap()))
                    .unwrap_or(0)
            }
            fn write_physical(&mut self, _: u32, _: u32) {}
            fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
                &mut self.registers
            }
        }
        // gpu-005's homebrew float2 pass-through shader, not game-derived microcode.
        const VERTEX_SHADER: [u32; 15] = [
            0x10011002, 0x00001200, 0xc4000000, 0, 0x1003c200, 0x22000000, 0x00080000, 0x00253b48, 2,
            0xc80f803e, 0, 0xc2000000, 0, 0, 0,
        ];
        const WIDTH: u32 = 32;
        const ROWS: u32 = 32;
        const DESTINATION: u32 = 0x4000;
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = CopyBus {
            registers: Default::default(),
            vertices: [0; 24],
        };
        for (register, value) in [
            (reg::RB_SURFACE_INFO, WIDTH),
            (reg::RB_COLOR_INFO, 0),
            (reg::RB_MODECONTROL, MODE_COPY),
            (reg::PA_SU_SC_MODE_CNTL, VTX_WINDOW_OFFSET_ENABLE),
            (reg::PA_CL_VTE_CNTL, 0x300),
            (reg::FETCH_CONSTANTS, 0x1003),
            (reg::FETCH_CONSTANTS + 1, (6 << 2) | 2),
            (reg::RB_COPY_CONTROL, (1 << 20) | (1 << 8)),
            (reg::RB_COPY_DEST_PITCH, WIDTH | ((3 * ROWS) << 16)),
            (reg::RB_COPY_DEST_INFO, FORMAT_8_8_8_8 << 7),
        ] {
            bus.registers.set(register, value);
        }
        let draw = Draw {
            opcode: 0,
            initiator: (3 << 16) | (SOURCE_AUTO << 6) | primitive::RECTANGLE_LIST,
            payload: &[],
            vertex_shader: &VERTEX_SHADER,
            pixel_shader: &[],
            vertex_hash: 0,
            pixel_hash: 0,
        };
        let target = VulkanRenderer::color_target(&mut bus).unwrap();
        let source_rect = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: WIDTH,
                height: ROWS,
            },
        };
        let colors = [0xFFFF0000, 0xFF00FF00, 0xFF0000FF];
        for (pass, color) in colors.into_iter().enumerate() {
            bus.registers.set(reg::RB_COLOR_CLEAR, color);
            renderer
                .clear_rect(&mut bus, target, source_rect, true, false)
                .unwrap();
            bus.registers.set(reg::RB_COLOR_CLEAR, 0xFF000000);
            bus.registers
                .set(PA_SC_WINDOW_SCISSOR_TL, (pass as u32 * ROWS) << 16);
            bus.registers.set(
                PA_SC_WINDOW_SCISSOR_BR,
                (((pass + 1) as u32 * ROWS) << 16) | WIDTH,
            );
            bus.registers.set(
                PA_SC_WINDOW_OFFSET,
                ((-(pass as i32 * ROWS as i32)) as u32 & 0x7FFF) << 16,
            );
            bus.registers.set(
                reg::RB_COPY_DEST_BASE,
                DESTINATION + pass as u32 * WIDTH * ROWS * 4,
            );
            for rectangle in 0..3 {
                let top = (rectangle * ROWS) as f32 - 0.5;
                let bottom = ((rectangle + 1) * ROWS) as f32 - 0.5;
                let coordinates = [
                    -0.5,
                    top,
                    WIDTH as f32 - 0.5,
                    top,
                    WIDTH as f32 - 0.5,
                    bottom,
                ];
                for (bytes, value) in bus.vertices.chunks_exact_mut(4).zip(coordinates) {
                    bytes.copy_from_slice(&value.to_be_bytes());
                }
                renderer.draw(&mut bus, &draw).unwrap();
            }
            assert_eq!(
                renderer.resolves,
                pass as u64 + 1,
                "only this pass's rectangle resolves"
            );
        }
        let (width, height, pixels) = renderer.read_resolved(DESTINATION).unwrap();
        assert_eq!((width, height), (WIDTH, 3 * ROWS));
        for (pass, rgba) in [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]]
            .into_iter()
            .enumerate()
        {
            let start = pass * WIDTH as usize * ROWS as usize * 4;
            let end = start + WIDTH as usize * ROWS as usize * 4;
            assert!(
                pixels[start..end]
                    .chunks_exact(4)
                    .all(|pixel| pixel == rgba),
                "band {pass} keeps its scene colour"
            );
        }
    }
    /// The game's non-adaptive colour terrain draws one patch at a time and selects its
    /// quarter using VGT_INDX_OFFSET. Rebuilding every draw from zero repeats quarter zero.
    #[test]
    fn quad_patch_expansion_keeps_the_draw_index_offset() {
        let mut bus = Bus { registers: Default::default() };
        bus.registers.set(VGT_HOS_CNTL, 1);
        let draw = Draw {
            opcode: 0,
            initiator: (1 << 16) | (SOURCE_AUTO << 6) | primitive::QUAD_PATCH,
            payload: &[], vertex_shader: &[], pixel_shader: &[], vertex_hash: 0, pixel_hash: 0,
        };
        for patch in 0..4 {
            bus.registers.set(reg::VGT_INDX_OFFSET, patch);
            let (mut scratch, mut source) = (Vec::new(), Vec::new());
            let topology = VulkanRenderer::indices(&mut bus, &draw, &mut scratch, &mut source).unwrap();
            assert_eq!(topology, vk::PrimitiveTopology::TRIANGLE_LIST);
            let v = |j, i| shader::quad_patch_vertex(patch, 1, j, i);
            assert_eq!(source, [v(0, 0), v(0, 1), v(1, 1), v(0, 0), v(1, 1), v(1, 0)]);
        }
    }

    /// Level 15.0 in continuous mode: 16 segments a side, (S + 1)² vertices a patch.
    #[test]
    fn continuous_quad_patches_are_tessellated_by_the_level() {
        let mut bus = Bus { registers: Default::default() };
        bus.registers.set(VGT_HOS_CNTL, 1);
        bus.registers.set(VGT_HOS_MAX_TESS_LEVEL, 15.0f32.to_bits());
        bus.registers.set(reg::VGT_INDX_OFFSET, 2);
        let draw = Draw {
            opcode: 0,
            initiator: (1 << 16) | (SOURCE_AUTO << 6) | primitive::QUAD_PATCH,
            payload: &[], vertex_shader: &[], pixel_shader: &[], vertex_hash: 0, pixel_hash: 0,
        };
        let (mut scratch, mut source) = (Vec::new(), Vec::new());
        VulkanRenderer::indices(&mut bus, &draw, &mut scratch, &mut source).unwrap();
        assert_eq!(source.len(), 16 * 16 * 6);
        let v = |j, i| shader::quad_patch_vertex(2, 16, j, i);
        assert_eq!(source[..6], [v(0, 0), v(0, 1), v(1, 1), v(0, 0), v(1, 1), v(1, 0)]);
        assert_eq!(*source.iter().max().unwrap(), v(16, 16));
    }

    /// Adaptive input supplies four edge factors per quad, not patch numbers.
    #[test]
    fn adaptive_quad_patch_expansion_counts_four_factors_per_patch() {
        let mut bus = Bus { registers: Default::default() };
        bus.registers.set(VGT_HOS_CNTL, TESS_MODE_ADAPTIVE);
        let draw = Draw {
            opcode: 0,
            initiator: (8 << 16) | (SOURCE_AUTO << 6) | primitive::QUAD_PATCH,
            payload: &[], vertex_shader: &[], pixel_shader: &[], vertex_hash: 0, pixel_hash: 0,
        };
        let (mut scratch, mut source) = (Vec::new(), Vec::new());
        VulkanRenderer::indices(&mut bus, &draw, &mut scratch, &mut source).unwrap();
        // Factors 0 clamp to the minimum level 0: one segment a side
        let v = |p, j, i| shader::quad_patch_vertex(p, 1, j, i);
        assert_eq!(source, [v(0, 0, 0), v(0, 0, 1), v(0, 1, 1), v(0, 0, 0), v(0, 1, 1), v(0, 1, 0),
            v(1, 0, 0), v(1, 0, 1), v(1, 1, 1), v(1, 0, 0), v(1, 1, 1), v(1, 1, 0)]);
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn audit_frey_texture_dimension_is_part_of_cache_identity() {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = Bus {
            registers: Default::default(),
        };
        let words = [
            0,
            0x1000 | FORMAT_8_8_8_8,
            0,
            (1 << 3 | 2 << 6 | 3 << 9) << 1,
            0,
            1 << 9,
        ];
        for (index, word) in words.into_iter().enumerate() {
            bus.registers.set(reg::FETCH_CONSTANTS + index as u32, word);
        }
        let flat = renderer.texture(&mut bus, 0).unwrap();
        bus.registers
            .set(reg::FETCH_CONSTANTS + 5, TEXTURE_DIMENSION_3D << 9);
        let volume = renderer.texture(&mut bus, 0).unwrap();
        assert_ne!(
            flat, volume,
            "a 3D binding must not reuse the cached 2D image view"
        );
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn audit_frey_one_draw_uploads_cannot_switch_slots() {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        // The draw's guard flushes only above half capacity, so this starting point is valid.
        renderer.upload_used = UPLOAD_BYTES / 2;
        let submission = renderer.submissions;
        let constants = renderer
            .reserve(u64::from(shader::UNIFORM_VECTORS) * 16)
            .unwrap();
        renderer.write_upload(constants, &[1, 2, 3, 4]);
        // A texture of half capacity is accepted by texture(); constants already have an offset.
        renderer.preparing_draw = true;
        let result = renderer.reserve(UPLOAD_BYTES / 2);
        // The buffer may be submitted, but the draw holding the earlier offsets is told to
        // start over instead of binding them to the new buffer
        assert!(
            renderer.submissions == submission || (result.is_err() && renderer.restart_draw),
            "later upload switched buffers while earlier offsets still describe the same draw"
        );
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn audit_frey_large_volume_returns_error_without_integer_overflow() {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = Bus {
            registers: Default::default(),
        };
        let words = [
            0,
            0x1000 | FORMAT_8_8_8_8,
            2047 | (2047 << 11) | (1023 << 22),
            0,
            0,
            TEXTURE_DIMENSION_3D << 9,
        ];
        let fetch = FetchConstant::decode(&words);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            renderer.texture_volume(&mut bus, 0x1000, &words, &fetch)
        }));
        assert!(
            matches!(result, Ok(Err(_))),
            "oversized guest texture must be rejected, not panic"
        );
    }
}
