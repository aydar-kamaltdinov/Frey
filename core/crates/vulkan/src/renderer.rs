// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The Vulkan renderer of Xenos draws (Obsidian "Frey/10 GPU Xenos").
//!
//! Everything stays on the GPU: a resolve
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
/// An environment variable read once (debugging switches checked on hot paths: a getenv a
/// draw was 2.8 % of the GPU thread on the phone)
macro_rules! env_once {
    ($name:literal) => {{
        static VALUE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        VALUE.get_or_init(|| std::env::var($name).ok()).as_deref()
    }};
}

type HashMap<K, V> = frey_gpu::fast_hash::FastMap<K, V>;
use std::hash::{Hash, Hasher};

use ash::vk;
use frey_gpu::bus::GpuBus;
use frey_gpu::renderer::{Draw, FrameInfo, Renderer, RendererWork};
use frey_gpu::shader::disasm::Stage;
use frey_gpu::texture::FetchConstant;

use crate::context::{image_barrier, layers, Buffer, Context, Image};
#[cfg(test)]
use crate::geometry_state::SOURCE_IMMEDIATE;
use crate::geometry_state::{
    primitive, reg, MULTI_PRIM_IB_ENABLE, SOURCE_AUTO, SOURCE_DMA, TESS_MODE_ADAPTIVE,
    TESS_MODE_MASK,
};
use crate::guest_data::{
    copy_swapped_words, float_to_half, read_swapped_words, swapped_words_equal,
};
use crate::index_cache;
use crate::resolve_memory::{overlap, stale_after, Layout, Ranges};
use crate::sampler_cache::{self, SamplerOverride, TextureBinding};
use crate::shader::{self, Translated};
use crate::slot_descriptors::ImageBindings;
use crate::submission_slot::{Slot, SAMPLE_QUERIES};
use crate::upload::UPLOAD_BYTES;
use crate::vertex_cache;
pub(crate) use crate::xenos_formats::*;
use frey_gpu::tiling;

mod attachment_clear;
mod attachment_sync;
mod depth_resolve;
mod diagnostics;
mod display;
mod early_writes;
mod edram_claims;
mod memexport;
mod pipeline_build;
mod readback_debug;
mod submission;

use attachment_clear::{has_pending_attachment_clear, PendingClear, PendingDepthClear};
use pipeline_build::{build_pipeline, build_pipeline_from, build_pipeline_spec};
use submission::{Flight, Garbage};

/// RB_SURFACE_INFO MSAA field of 2x surfaces, and where the console's resolved depth sample
/// lies from the pixel centre there (`folded_transform`)
const MSAA_2X_SAMPLES: u32 = 1;
const MSAA_2X_SAMPLE: (f32, f32) = (-0.25, 0.25);
const MSAA_4X_SAMPLES: u32 = 2;

/// How occlusion query results (ZPASS_DONE sample counts) reach the title (env FREY_OCCLUSION)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OcclusionResults {
    /// The GPU's count, written to memory once its submission finished (default). A title
    /// that waits for it in the same frame (Fable II's query loop at 8220BE14 spins until the
    /// 0xFFFFFEED markers go) waits for the GPU; results are batched, as yuzu writes them when
    /// the title waits for the GPU
    Exact,
    /// `previous`: the count the same address got the last time, written at the event, as
    /// titles are advised to read a query a frame later (GPU Gems, "Efficient Occlusion
    /// Culling"); an address without one reads as visible. Never waits; an object coming out
    /// from behind another may show a frame late
    Previous,
}

fn occlusion_results() -> OcclusionResults {
    static MODE: std::sync::OnceLock<OcclusionResults> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("FREY_OCCLUSION").as_deref() {
        Ok("previous") => OcclusionResults::Previous,
        _ => OcclusionResults::Exact,
    })
}

/// `OcclusionResults::Previous`: the step of the count written for an address without one;
/// the title takes end minus begin, so a growing count makes a first query visible
const UNKNOWN_SAMPLES_STEP: u32 = 1 << 16;

/// `VulkanRenderer::texture_memo` entries at most (cleared when full)
const TEXTURE_MEMO_ENTRIES: usize = 4096;

/// Fetch constant sign field (2 bits a channel, X lowest): 3 = gamma on X, Y and Z
const GAMMA_RGB_MASK: u32 = 0x3F;
const GAMMA_RGB: u32 = 0x3F;
/// Fixed-point formats whose texels are always converted by `texture_sign` (one face), signed
/// or not: no image format here holds their 16-bit components as they are. 16:16:16:16 (Gears
/// of War 3's menu reads a 1×1 texture of it), 16:16 (Far Cry 3's 64×64 ones: their draws were
/// dropped before)
fn always_converted(format: u32) -> bool {
    matches!(format, FORMAT_16_16 | FORMAT_16_16_16_16)
}

/// The components a fetch's texels are converted from by `texture_sign` (their stored bits,
/// and whether they are a compressed format's decoded bytes), or
/// None when nothing in its sign field changes the texels or signed BC images apply. Signed
/// components of other compressed formats stay unconverted (their blocks interpolate before
/// a conversion could): named in the report.
fn sign_conversion(format: u32, sign: u32, native: bool) -> Option<([u32; 4], bool)> {
    use crate::texture_sign::{element, needs_conversion, signs, Sign};
    use frey_gpu::compressed::{FORMAT_DXN, FORMAT_DXT3A, FORMAT_DXT5A};
    if let Some(element) = element(format) {
        // Fixed 16-bit components have no image format of their own here: converted unsigned
        // too (`always_converted`)
        let always = always_converted(format);
        return (always || needs_conversion(element.bits, element.replicated, sign))
            .then_some((element.bits, false));
    }
    frey_gpu::compressed::block_bytes(format)?;
    if native && compressed_signed(format, sign) {
        return None;
    }
    // Decoded blocks: 8-bit components, DXN's X and Y, DXT5A's and DXT3A's one replicated
    let (bits, replicated) = match format {
        FORMAT_DXN => ([8, 8, 0, 0], false),
        FORMAT_DXT5A | FORMAT_DXT3A => ([8, 0, 0, 0], true),
        _ => ([8; 4], false),
    };
    let signed = signs(sign)
        .iter()
        .zip(bits)
        .any(|(&s, b)| (b > 0 || replicated) && s == Sign::Signed);
    (!signed && needs_conversion(bits, replicated, sign)).then_some((bits, true))
}

/// Whether a compressed format's channels are read signed: DXT5A its X, DXN its X and Y (the
/// endpoints two's complement, interpolated as such: Alone in the Dark's normal maps, all
/// signed, have two thirds of their blocks' endpoints on both sides of zero, which an unsigned
/// interpolation would turn into -1 halfway)
fn compressed_signed(format: u32, sign: u32) -> bool {
    use crate::texture_sign::{signs, Sign};
    use frey_gpu::compressed::{FORMAT_DXN, FORMAT_DXT5A};
    let signs = signs(sign);
    match format {
        FORMAT_DXT5A => signs[0] == Sign::Signed,
        FORMAT_DXN => signs[0] == Sign::Signed && signs[1] == Sign::Signed,
        _ => false,
    }
}

/// Normalizes SQ_TEX_0 (`words[0]`) for texture cache keys by retaining only bits
/// that affect the cached VkImage data or format: `tiled` (bit 31), `pitch` (bits 22..=30),
/// fetch type (bits 0..=1), and whether RGB gamma (sRGB) is active (bits 2..=7 == 0x3F).
/// Sampler-only fields (clamp_x/y/z in bits 10..=18, clamp_policy/request_size in
/// bits 19..=21, alpha sign in bits 8..=9) are stripped so identical textures sampled
/// with different addressing modes share a single cached VkImage.
fn texture_key_word0(word0: u32) -> u32 {
    let layout = word0 & 0xFFC0_0003;
    let srgb = if ((word0 >> 2) & GAMMA_RGB_MASK) == GAMMA_RGB {
        GAMMA_RGB << 2
    } else {
        // Signed and biased components make other images (signed BC images, texels converted
        // by `texture_sign`): the whole sign field
        word0 & (0xFF << 2)
    };
    layout | srgb
}

/// Keys the sampled view by image content and interpretation, including stacked layout,
/// whether mipmaps are required, swizzle, dimension and mip address/flags.
fn texture_memo_key(words: [u32; 6]) -> [u32; 6] {
    [
        texture_key_word0(words[0]),
        words[1] & !(0x0F00 & !TEXTURE_STACKED),
        words[2],
        sampler_cache::texture_filter_key(words[3]),
        words[4],
        words[5] & !0x3,
    ]
}

/// Computes the effective mip level count and mip chain physical address for a native
/// compressed texture (`texture_native`), stopping before the packed mip tail (smaller
/// side <= 16) when `PACKED_MIPS` is set.
fn native_mip_levels(words: &[u32; 6], width: u32, height: u32) -> (u32, u32) {
    let mip_address = frey_gpu::bus::physical_address(words[5] & !0xFFF);
    let wanted = mip_levels(words, width, height);
    let packed = words[5] & PACKED_MIPS != 0;
    let mut levels = 1u32;
    if mip_address != 0 && !in_packed_tail(words, width, height) {
        for level in 1..wanted {
            let (lw, lh) = ((width >> level).max(1), (height >> level).max(1));
            if packed && lw.min(lh) <= 16 {
                break;
            }
            levels += 1;
        }
    }
    (levels, if levels > 1 { mip_address } else { 0 })
}

/// Encodes the mip configuration that affects a cached VkImage into a single u32:
/// bits 12..=31 hold the 4 KB-aligned `mip_address` (when `levels > 1` on the native path),
/// bits 4..=7 hold the effective mip level count (1..=15), and bit 0 marks a base level
/// inside the packed mip tail (`packed_base_offset`).
fn texture_mip_key(words: &[u32; 6], width: u32, height: u32, native: bool, has_mips: bool) -> u32 {
    if !has_mips {
        return 1 << 4;
    }
    let tail = u32::from(packed_base_offset(words, width, height).is_some());
    let (levels, mip_address) = if native {
        native_mip_levels(words, width, height)
    } else {
        (mip_levels(words, width, height), 0)
    };
    debug_assert_eq!(mip_address & 0xFFF, 0);
    mip_address | ((levels & 0xF) << 4) | tail
}

/// Shader bool and loop constant registers
const BOOL_CONSTANTS: u32 = 0x4900;
const LOOP_CONSTANTS: u32 = 0x4908;

const CLIP_DISABLE: u32 = 1 << 16;

/// PA_SU_SC_MODE_CNTL POLY_OFFSET_FRONT_ENABLE / BACK_ENABLE and PA_SU_POLY_OFFSET_FRONT_SCALE,
/// FRONT_OFFSET, BACK_SCALE, BACK_OFFSET (a2xx rnndb)
const POLY_OFFSET_FRONT_ENABLE: u32 = 1 << 11;
const POLY_OFFSET_BACK_ENABLE: u32 = 1 << 12;
/// SQ_PROGRAM_CNTL VS_EXPORT_MODE values whose second position vector holds the point size
/// (a2xx rnndb a2xx_sq_ps_vtx_mode POSITION_2_VECTORS_SPRITE, _SPRITE_KILL)
const VS_EXPORT_SPRITE: u32 = 2;
const VS_EXPORT_SPRITE_KILL: u32 = 5;

const PIX_CENTER_OPENGL: u32 = 1;
const SU_VTX_ROUND_SHIFT: u32 = 1;
const SU_VTX_ROUND_MASK: u32 = 0x3;
const SU_VTX_QUANT_SHIFT: u32 = 3;
const SU_VTX_QUANT_MASK: u32 = 0x7;

/// Vertex span for upload sizing. Fetch descriptors cap it well below u32::MAX.
fn vertex_upload_count(maximum_index: Option<u32>) -> u32 {
    maximum_index.map_or(0, |index| index.saturating_add(1))
}

fn vertex_round_mode(su_vtx_cntl: u32) -> u32 {
    (su_vtx_cntl >> SU_VTX_ROUND_SHIFT) & SU_VTX_ROUND_MASK
}

/// Subpixel steps per console pixel for `PA_SU_VTX_CNTL.QUANT_MODE` (AMD R6xx p. 51).
fn su_vtx_quant_steps(su_vtx_cntl: u32) -> f32 {
    match (su_vtx_cntl >> SU_VTX_QUANT_SHIFT) & SU_VTX_QUANT_MASK {
        0 => 16.0,
        1 => 8.0,
        2 => 4.0,
        3 => 2.0,
        4 => 1.0,
        5 => 256.0,
        _ => 16.0,
    }
}

/// Quantizes a pre-window-offset coordinate `win` (in host pixels at `scale`) according to
/// `PA_SU_VTX_CNTL` (`ROUND_MODE` bits 2:1, `QUANT_MODE` bits 5:3), matching `shader.rs`.
#[cfg(test)]
fn quantize_su_vtx_coord(win: f32, su_vtx_cntl: u32, scale: f32) -> f32 {
    let quant_scale = su_vtx_quant_steps(su_vtx_cntl) / scale;
    let inv_quant = 1.0 / quant_scale;
    let sub = win * quant_scale;
    let q = match vertex_round_mode(su_vtx_cntl) {
        0 => sub.floor(),
        1 => (sub + 0.5).floor(),
        2 => sub.round_ties_even(),
        _ => {
            let even = sub.round_ties_even();
            let diff = sub - even;
            if diff.abs() == 0.5 {
                sub + diff
            } else {
                even
            }
        }
    };
    q * inv_quant
}
/// SQ_PROGRAM_CNTL PS_EXPORT_MODE (bits 27-30): 0 disables the pixel shader
/// (`SetPixelShader(NULL)`), 2 exports color, 3 exports color and depth.
const PS_EXPORT_MODE_MASK: u32 = 0xF << 27;
/// SQ_PROGRAM_CNTL PS_EXPORT_MODE bit 0 (bit 27): the pixel shader exports depth (inferred)
const PS_EXPORT_DEPTH: u32 = 1 << 27;
/// SQ_PROGRAM_CNTL PARAM_GEN and SQ_CONTEXT_MISC (its PARAM_GEN_POS, bits 8-15) (a2xx rnndb)
const PARAM_GEN: u32 = 1 << 18;

/// RB_MODECONTROL EDRAM modes
const MODE_COLOR_DEPTH: u32 = 4;
/// Depth (and stencil) only: color writes off (NFS MW lays down the car's depth this way
/// before drawing it without depth writes)
const MODE_DEPTH_ONLY: u32 = 5;
const MODE_COPY: u32 = 6;
/// EDRAM: 2048 tiles of 5120 bytes, 80 × 16 samples of 32 bits (40 × 16 of 64 bits); with
/// 2x MSAA a tile is 8 pixel rows tall, with 4x also half as wide (Xenos EDRAM layout, the
/// bases in RB_COLOR_INFO / RB_DEPTH_INFO counting tiles)
const EDRAM_TILES: u32 = 2048;
const EDRAM_TILE_SAMPLES_WIDE: u32 = 80;
const EDRAM_TILE_SAMPLES_TALL: u32 = 16;
/// Vertex fetch constants (three in each of the 32 six-word fetch constant places)
const VERTEX_FETCH_CONSTANTS: usize = 96;

thread_local! {
    /// Vertex fetch constants answered from their last cache answer (`upload_vertex_words`);
    /// off with FREY_NO_VERTEX_SLOT_MEMO=1
    static VERTEX_SLOT_MEMO: bool = std::env::var("FREY_NO_VERTEX_SLOT_MEMO").is_err();
    /// Volatile vertex copies serve later draws of the submission while their bytes are current
    /// (`upload_vertex_words_looked_up`); off with FREY_VOLATILE_REUSE=0
    static VOLATILE_REUSE: bool = std::env::var("FREY_VOLATILE_REUSE").as_deref() != Ok("0");
    /// Stage times of every draw (`DrawStages`, report "draw stages"); FREY_DRAW_STAGES=1
    static DRAW_STAGES: bool = std::env::var("FREY_DRAW_STAGES").is_ok_and(|v| v == "1");
    /// Index lists found unchanged at the current memory epoch skip their version check
    /// (`IndexCache::lookup_unchanged`); off with FREY_NO_INDEX_EPOCH_CHECK=1
    static INDEX_EPOCH_CHECK: bool = std::env::var("FREY_NO_INDEX_EPOCH_CHECK").is_err();
    /// Early submissions while the GPU idles (`draw_color`); off with FREY_NO_EARLY_SUBMIT=1
    static EARLY_SUBMISSIONS: bool = std::env::var("FREY_NO_EARLY_SUBMIT").is_err();
    /// Draws take the previous draw's textures when nothing they depend on changed
    /// (`LastTextures`); off with FREY_NO_DRAW_TEXTURE_MEMO=1
    static DRAW_TEXTURE_MEMO: bool = std::env::var("FREY_NO_DRAW_TEXTURE_MEMO").is_err();
    /// Auto index lists kept in the index cache (`prepared_indices`); off with
    /// FREY_NO_AUTO_INDEX_LISTS=1
    static AUTO_INDEX_LISTS: bool = std::env::var("FREY_NO_AUTO_INDEX_LISTS").is_err();
}
/// Draws recorded since the last submission before an idle GPU gets them early (`draw_color`).
/// Xenos runs commands as the title writes them, and Fable II's render thread waits for
/// occlusion results inside the frame: the host GPU must get the frame's work in portions,
/// each worth its submission's cost. Phone, Fable II merchant scene (GPU 20 ms, renderer 16 ms
/// a frame): 128 draws gave 0.03-0.05 freezes over 45 ms a second, 512 draws plus no early
/// submission after depth-as-colour passes or texture uploads 0.16-0.21, none at all 1-1.5
const EARLY_SUBMIT_DRAWS: u64 = 128;
use frey_gpu::texture::{FORMAT_8, FORMAT_8_8_8_8};
/// RB_DEPTH_INFO format 1: E4M20 floating-point depth, rather than UNORM24.
const DEPTH_FLOAT: u32 = 1 << 16;
/// RB_COPY_CONTROL bit 9 clears depth (inferred from NFS MW: set with the colour clear, bit
/// 8, on the 3D scene's band resolves only); RB_DEPTH_CLEAR holds the value
const COPY_CONTROL_DEPTH_CLEAR: u32 = 1 << 9;
/// RB_COLORCONTROL alpha test: function (adreno_compare_func) and enable; RB_ALPHA_REF
const ALPHA_FUNCTION_MASK: u32 = 0x7;
const ALPHA_FUNCTION_ALWAYS: u32 = 7;
const ALPHA_TEST_ENABLE: u32 = 1 << 3;
/// RB_COLORCONTROL (Mesa rnndb adreno-a2xx.xml): shader color 0 alpha masks sample
/// coverage independently of alpha testing and blending.
const ALPHA_TO_MASK_ENABLE: u32 = 1 << 4;
/// RB_COPY_CONTROL source 4: the depth buffer
const COPY_SOURCE_DEPTH: u32 = 4;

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
const TEXTURE_DIMENSION_2D: u32 = 1;
const TEXTURE_DIMENSION_3D: u32 = 2;
/// Fetch constant word 0 bits 0-1: its type (2 a texture, 3 a vertex buffer)
const FETCH_TYPE_MASK: u32 = 3;
/// The type of a fetch constant that describes nothing (R6xx: SQ_TEX_VTX_INVALID_TEXTURE)
const FETCH_TYPE_INVALID_TEXTURE: u32 = 0;
/// The type of a texture's fetch constant (tests make textures with it)
#[cfg(test)]
const FETCH_TYPE_TEXTURE: u32 = 2;
/// SQ_TEX_1 STACKED (a2xx rnndb): a 2D texture of `depth` slices one under another (rows
/// rounded to whole tiles when tiled), sampled with three coordinates like a volume
const TEXTURE_STACKED: u32 = 1 << 10;
const TEXTURE_DIMENSION_CUBE: u32 = 3;
pub(crate) const TEXTURE_SLOTS: u32 = shader::TEXTURE_BINDINGS;
/// Legacy fragments can use the vertex range. Preserve their raw words as well as
/// the vertex declarations when comparing the combined draw's memo key.
const DRAW_TEXTURE_WORDS: usize = (TEXTURE_SLOTS + shader::VERTEX_TEXTURES) as usize;

/// Vertex cache events listed in the report (`FREY_LOG_VERTICES=1` prints all)
const VERTEX_JOURNAL_EVENTS: usize = 300;

/// Distinct vertex buffer addresses counted for the report (`vertex_addresses`)
const VERTEX_ADDRESSES_TRACKED: usize = 1 << 16;

/// What a vertex buffer request found (`upload_vertex_words`), counted for the report
#[derive(Clone, Copy)]
enum VertexRequest {
    /// The cached copy bound again
    Hit,
    /// No copy of this address
    NoEntry,
    /// A copy with fewer words than the draw reads
    Short,
    /// A copy whose memory the guest wrote since
    Rewritten,
    /// Copied into the cache
    Cached,
    /// Not cacheable: the bus keeps no version of that memory (copied for this draw only)
    NoVersion,
    /// The cache had no room left (every place read by a submission in flight)
    NoRoom,
    /// Rewritten before every reuse (`VERTEX_VOLATILE_REWRITES`): uploaded for this submission
    Volatile,
    /// The cached copy was written over: the words this draw reads uploaded for it, a new
    /// copy left for later (`RewriteHistory::rents`)
    Part,
}
const VERTEX_REQUEST_KINDS: usize = 9;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PipelineKey {
    pub(crate) vertex: u64,
    pub(crate) pixel: u64,
    /// Per render target (`MAX_TARGETS`): RB_BLENDCONTROL0-3, 0 = no blending
    pub(crate) blend: [u32; MAX_TARGETS],
    /// RB_COLOR_MASK: 4 bits per render target
    pub(crate) color_mask: u32,
    /// RB_COLORCONTROL ALPHA_TO_MASK_ENABLE; independent of the color write mask.
    pub(crate) alpha_to_coverage: bool,
    /// Render targets bound (1-4)
    pub(crate) targets: u32,
    pub(crate) cull: u32,
    pub(crate) topology: i32,
    /// RB_DEPTHCONTROL Z_ENABLE, Z_WRITE_ENABLE and ZFUNC (bits 1-2, 4-6)
    pub(crate) depth: u32,
    /// Vulkan attachment formats. Guest formats sharing a host format use one pipeline.
    pub(crate) formats: [vk::Format; MAX_TARGETS],
    /// PA_CL_CLIP_CNTL CLIP_DISABLE: no clipping, depth clamped instead (screen-space clears
    /// at a depth just below 0 were clipped away whole)
    pub(crate) clip_disabled: bool,
    /// Hardware MSAA sample count (1, 2, or 4)
    pub(crate) samples: u32,
}

struct Shader {
    translated: Translated,
    module: std::sync::Arc<crate::shader_module::LazyShaderModule>,
    /// Its program for the interpreter: first entry in `programs`, exports depth; or why it
    /// cannot run there (`interpreter::lower`)
    program: Result<(u32, bool), String>,
}

/// When draws use the interpreter (env FREY_INTERPRETER: "hybrid" draws with it while a draw's
/// own pipeline is being made, "only" every draw it can run; off by default)
#[derive(Clone, Copy, PartialEq, Eq)]
enum InterpreterMode {
    Off,
    Hybrid,
    Only,
}

fn select_draw_pipeline(
    translated: crate::pipeline_pool::PipelineRef,
    interpreted: Option<(crate::pipeline_pool::PipelineRef, [u32; 2])>,
) -> (crate::pipeline_pool::PipelineRef, Option<[u32; 2]>) {
    match interpreted {
        Some((pipeline, programs)) => (pipeline, Some(programs)),
        None => (translated, None),
    }
}

#[cfg(test)]
mod draw_pipeline_selection_tests {
    use super::select_draw_pipeline;

    #[test]
    fn a_refused_interpreter_keeps_the_translated_pipeline() {
        use crate::pipeline_pool::PipelineRef;
        use ash::vk::{self, Handle};

        let translated = vk::Pipeline::from_raw(1);
        let interpreted = vk::Pipeline::from_raw(2);
        let (selected, programs) = select_draw_pipeline(PipelineRef::Ready(translated), None);
        assert!(matches!(selected, PipelineRef::Ready(pipeline) if pipeline == translated));
        assert_eq!(programs, None);

        let (selected, programs) = select_draw_pipeline(
            PipelineRef::Ready(translated),
            Some((PipelineRef::Ready(interpreted), [0, 1])),
        );
        assert!(matches!(selected, PipelineRef::Ready(pipeline) if pipeline == interpreted));
        assert_eq!(programs, Some([0, 1]));
    }
}

/// Debugging (env FREY_INTERPRETER_DRAWS=a-b): the interpreter draws only draws a..b (the
/// renderer's draw count), to find a draw it gets wrong
fn interpreter_draw_range() -> Option<std::ops::Range<u64>> {
    static RANGE: std::sync::OnceLock<Option<std::ops::Range<u64>>> = std::sync::OnceLock::new();
    RANGE
        .get_or_init(|| {
            let text = std::env::var("FREY_INTERPRETER_DRAWS").ok()?;
            let (a, b) = text.split_once('-')?;
            Some(a.parse().ok()?..b.parse().ok()?)
        })
        .clone()
}

/// Debugging (env FREY_INTERPRETER_SHADERS=prefix,...): the interpreter draws only draws whose
/// vertex or pixel shader hash starts with one of them
fn interpreter_shader_filter() -> Option<Vec<String>> {
    static FILTER: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    FILTER
        .get_or_init(|| {
            Some(
                std::env::var("FREY_INTERPRETER_SHADERS")
                    .ok()?
                    .split(',')
                    .map(str::to_string)
                    .collect(),
            )
        })
        .clone()
}

fn interpreter_stages() -> &'static str {
    static STAGES: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    STAGES.get_or_init(|| std::env::var("FREY_INTERPRETER_STAGES").unwrap_or_default())
}

/// The interpreter's FREY_PS_SHOW constants for a pixel shader (`InterpreterState::show`)
fn show_for(pixel_hash: u64) -> [i32; 3] {
    let none = crate::interpreter::SHOW_DISABLED;
    static ENV: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((what, prefix)) = ENV
        .get_or_init(|| {
            Some((
                std::env::var("FREY_PS_SHOW").ok()?,
                std::env::var("FREY_PS_SHOW_HASH").ok()?,
            ))
        })
        .clone()
    else {
        return none;
    };
    if !format!("{pixel_hash:016x}").starts_with(&prefix) {
        return none;
    }
    let scale: f32 = env_once!("FREY_PS_SHOW_SCALE")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0 / 16.0);
    crate::interpreter::show_constants(&what, scale).unwrap_or(none)
}

fn interpreter_mode() -> InterpreterMode {
    static MODE: std::sync::OnceLock<InterpreterMode> = std::sync::OnceLock::new();
    // Off by default: on Adreno 830 the interpreter's pixel shader runs ~100x slower than a
    // translated one (GoW: 1.3 s of GPU a frame), too slow to stand in even for a few frames
    *MODE.get_or_init(|| match std::env::var("FREY_INTERPRETER").as_deref() {
        Ok("hybrid") => InterpreterMode::Hybrid,
        Ok("only") => InterpreterMode::Only,
        _ => InterpreterMode::Off,
    })
}

/// Words of the interpreter's program buffer (`programs`): 4 MiB
const PROGRAM_WORDS: usize = 1 << 20;

/// An interpreter pipeline's fixed state: the pipeline key without its shaders, the pixel
/// program's depth export and the targets the pixel shader clamps (specialization constants)
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct InterpreterState {
    key: PipelineKey,
    writes_depth: bool,
    /// Debugging (FREY_PS_SHOW with FREY_PS_SHOW_HASH): shown register, component, scale bits
    show: [i32; 3],
}

/// Passes taller than this many rows are logged by FREY_TALL_PASS_LOG
const TALL_PASS_ROWS: u32 = 1440;

/// A render target in EDRAM: (base tile, format, pitch, hardware MSAA samples)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TargetKey {
    base: u32,
    format: u32,
    pitch: u32,
    samples: u32,
    /// RB_SURFACE_INFO MSAA_SAMPLES of the surface (0: 1x, 1: 2x, 2: 4x). Images hold one
    /// value a pixel unless `samples` says otherwise, but where a pixel's samples lie in EDRAM
    /// follows this: surfaces of different sample counts are different readings of EDRAM
    msaa: u32,
}

/// A depth buffer in EDRAM: (base tile, pitch, hardware MSAA samples, RB_SURFACE_INFO
/// MSAA_SAMPLES as `TargetKey::msaa`)
type DepthKey = (u32, u32, u32, u32);

struct Target {
    image: Image,
    layout: vk::ImageLayout,
    attachment_store: attachment_sync::AttachmentStore,
    /// Lowest row written since the target was created or cleared (rows below are already 0)
    drawn_height: u32,
    /// True when this EDRAM target currently holds 2:10:10:10_FLOAT (7e3) HDR values
    /// (written via RB_COLOR_INFO format 3/12 or restored from a float10-aliased resolve).
    has_float10: bool,
    /// A depth target: whether its depth is EDRAM's 20e4 float (RB_DEPTH_INFO DEPTH_FORMAT)
    float_depth: bool,
}

impl Target {
    fn rendering_access(&mut self, loads: bool) -> Option<attachment_sync::Dependency> {
        self.attachment_store
            .rendering(self.image.image, self.image.aspect, self.layout, loads)
    }
}

/// A resolve's output, by destination (physical) address
struct Resolved {
    image: Image,
    layout: vk::ImageLayout,
    /// Changes with every write of its contents (`VulkanRenderer::resolved_writes`): what was
    /// copied from it is current while this is
    version: u64,
    /// True when a 7e3 float EDRAM target was resolved via FORMAT_2_10_10_10 as a bit-exact
    /// 32-bit save (kept in R16G16B16A16_SFLOAT so HDR values > 1.0 survive save/restore).
    float10_alias: bool,
    /// The guest memory the image stands for (`resolve_memory`)
    memory: Layout,
    /// Bytes of `memory` this image does not hold as they are now: never written into it, or
    /// written since by another output (`mark_written`). A read takes those from the output
    /// that holds them (`texture_parts`)
    stale: Ranges,
    /// Last guest byte the image can write, exclusive of padding.
    write_end: u32,
    /// Bytes of guest memory watched across the bands written to this image.
    watched_bytes: u32,
}

impl Resolved {
    /// A new image for `memory`, none of it written yet
    fn new(image: Image, layout: vk::ImageLayout, version: u64, memory: Layout) -> Self {
        let mut stale = Ranges::default();
        stale.add(memory.line());
        Self {
            image,
            layout,
            version,
            float10_alias: false,
            memory,
            stale,
            write_end: memory.write_end(),
            watched_bytes: 0,
        }
    }
}

/// A texture made of resolve outputs (`cropped_texture`): an output's top-left part at the
/// texture's size, or the rows of several outputs that hold its memory (`texture_parts`)
struct Cropped {
    image: Image,
    layout: vk::ImageLayout,
    /// The parts and their sources' versions (`Resolved::version`) when last copied (the
    /// resolve count before: any resolve anywhere made every crop copy again at its next use)
    copied: Vec<(Part, u64)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SampledView {
    handle: vk::ImageView,
    format: vk::Format,
}

impl SampledView {
    fn of(image: &Image) -> Self {
        Self {
            handle: image.view,
            format: image.format,
        }
    }
}

/// The views of a resolve output or crop, as stored and optionally as sRGB.
#[derive(Clone, Copy)]
struct Views {
    view: SampledView,
    srgb_view: Option<SampledView>,
}

impl Views {
    fn of(image: &Image) -> Self {
        Self {
            view: SampledView::of(image),
            srgb_view: image.srgb_view.map(|handle| SampledView {
                handle,
                format: vk::Format::R8G8B8A8_SRGB,
            }),
        }
    }
}

/// Rows `from_y..from_y + rows` of the resolve output at `source` as rows `to_y..` of a
/// texture (`cropped_texture`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Part {
    source: Source,
    from_y: u32,
    to_y: u32,
    rows: u32,
}

/// A resolve output a texture part is read from: one at its address, or one moved aside
/// (`VulkanRenderer::park`) that still holds rows of memory nothing wrote since
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Live(u32),
    Parked(ParkedKey),
}

/// Where a texture's memory is held among the resolve outputs (`texture_parts`)
enum TextureParts {
    /// In none: read from memory
    Memory,
    /// In these rows of outputs, in order (one part: one output)
    Outputs(Vec<Part>),
}

/// A cube image whose faces are copied from resolve outputs (`resolved_cube`)
struct ResolvedCube {
    image: Image,
    /// One 2D view per face: the faces are drawn into (`copy`)
    faces: [vk::ImageView; crate::context::CUBE_FACES as usize],
    /// The faces' versions (`Resolved::version`) when they were last copied in
    copied: Option<[u64; crate::context::CUBE_FACES as usize]>,
}

impl ResolvedCube {
    fn new(context: &Context, size: u32) -> Result<ResolvedCube, String> {
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        let image = context
            .image_cube(size, vk::Format::R8G8B8A8_UNORM, usage)
            .map_err(|error| error.to_string())?;
        let mut cube = ResolvedCube {
            image,
            faces: [vk::ImageView::null(); crate::context::CUBE_FACES as usize],
            copied: None,
        };
        for layer in 0..crate::context::CUBE_FACES {
            // SAFETY: an attachment view of one layer of the live cube image.
            let face = unsafe {
                context.vk().create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(cube.image.image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(vk::Format::R8G8B8A8_UNORM)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .level_count(1)
                                .base_array_layer(layer)
                                .layer_count(1),
                        ),
                    None,
                )
            };
            match face {
                Ok(face) => cube.faces[layer as usize] = face,
                Err(error) => {
                    cube.destroy(context);
                    return Err(error.to_string());
                }
            }
        }
        Ok(cube)
    }

    /// The cube was never recorded, or all queue work that used it has ended.
    fn destroy(self, context: &Context) {
        for face in self.faces {
            // SAFETY: the face is unused or null. Destroy it before the image.
            unsafe { context.vk().destroy_image_view(face, None) };
        }
        context.destroy_image(&self.image);
    }
}

/// Stages of `draw_color_with` timed (env FREY_DRAW_STAGES=1; off: no clock read)
const DRAW_STAGE_NAMES: [&str; 18] = [
    "targets and control",
    "vertex shader",
    "exporting draw's exports",
    "pixel shader",
    "export overlap check",
    "export wait (reader)",
    "exports sent ahead",
    "exports applied",
    "rest before indices",
    "indices",
    "pipeline key",
    "pipeline lookup",
    "constants",
    "vertex buffers",
    "textures",
    "viewport, scissor, sets",
    "pass and targets",
    "recording",
];

/// Clock of one draw's stages (`DRAW_STAGE_NAMES`)
struct DrawStages {
    last: Option<std::time::Instant>,
    nanos: [u64; DRAW_STAGE_NAMES.len()],
}

impl DrawStages {
    fn start() -> Self {
        Self {
            last: DRAW_STAGES.with(|on| *on).then(std::time::Instant::now),
            nanos: [0; DRAW_STAGE_NAMES.len()],
        }
    }

    /// Time since the previous mark goes to stage `index`
    fn mark(&mut self, index: usize) {
        if let Some(last) = self.last {
            let now = std::time::Instant::now();
            self.nanos[index] += (now - last).as_nanos() as u64;
            self.last = Some(now);
        }
    }

    fn add_to(&self, totals: &mut [u64; DRAW_STAGE_NAMES.len()], draws: &mut u64) {
        if self.last.is_some() {
            for (total, nanos) in totals.iter_mut().zip(self.nanos) {
                *total += nanos;
            }
            *draws += 1;
        }
    }
}

/// The previous draw's textures (`VulkanRenderer::previous_draw_textures`): its shaders, what its
/// lookups depended on, the fetch words in slot order, the views and descriptor set
#[derive(Clone, Copy)]
struct SlotTexture {
    words: [u32; 6],
    sampler: SamplerOverride,
    binding: (vk::ImageView, vk::Sampler),
}

struct LastTextures {
    shaders: (u64, u64),
    stamp: (TextureStamp, u64),
    fetch_words: [[u32; 6]; DRAW_TEXTURE_WORDS],
    views: [(vk::ImageView, vk::Sampler); TEXTURE_SLOTS as usize],
    set: crate::recorder::DrawTextures,
}

/// What a texture lookup's answer depends on: the memory epoch of texture writes (watched
/// texture and resolve output memory), texture images made or replaced, image views destroyed,
/// resolve outputs made or dropped, written, and moved out of the shader-read layout, and
/// whether a draw restoring 7e3 EDRAM reads the resolve as numeric values.
type TextureStamp = (Option<u64>, u64, u64, u64, u64, u64, bool);

/// Where a vertex slot's buffer is bound from (`VulkanRenderer::upload_vertex_words`): a word
/// offset in the vertex cache or in the upload buffer, taken modulo 2^32 (a copy that leaves
/// out the buffer's first words has its base that many words before it)
#[derive(Clone, Copy, Debug, PartialEq)]
struct SlotBase {
    base: u32,
    /// In the vertex cache (`shader::SLOTS_IN_CACHE_SHIFT`), else in the upload buffer
    in_cache: bool,
}

/// A volatile vertex buffer's copy in this submission's upload buffer: words
/// `first_word..end_word` of the buffer, at word `base + first_word` of the upload buffer.
/// A later draw reuses it while the guest bytes still equal it (`swapped_words_equal`): the
/// CPU rewrites these buffers every frame, and a page watch on them cost a protection change
/// and a fault for each rewrite.
#[derive(Clone, Copy)]
struct VolatileCopy {
    base: u32,
    first_word: u32,
    end_word: u32,
}

/// A draw's index list ready for drawing (`VulkanRenderer::prepared_indices`)
struct PreparedList {
    topology: vk::PrimitiveTopology,
    /// The highest and the lowest vertex index of the list (`lowest` 0 for an empty one):
    /// what vertex uploads must cover (`vertex_index_reach::slot_words`)
    maximum: Option<u32>,
    lowest: u32,
    /// Its place in the index cache when kept there; else the list is in the caller's buffer
    range: Option<index_cache::Range>,
}

impl PreparedList {
    fn new(
        topology: vk::PrimitiveTopology,
        maximum: Option<u32>,
        list: &[u32],
        range: Option<index_cache::Range>,
    ) -> Self {
        Self {
            topology,
            maximum,
            lowest: lowest_index(list),
            range,
        }
    }

    /// A list left in the caller's buffer
    fn unkept(topology: vk::PrimitiveTopology, maximum: Option<u32>, list: &[u32]) -> Self {
        Self::new(topology, maximum, list, None)
    }

    /// A list found in the index cache
    fn kept(entry: vertex_cache::Entry<index_cache::Prepared>) -> Self {
        Self {
            topology: entry.data.topology,
            maximum: entry.data.maximum,
            lowest: entry.data.minimum,
            range: Some(entry.data.range(entry.offset, entry.words)),
        }
    }
}

/// The lowest vertex index of a list (0 for an empty one)
fn lowest_index(list: &[u32]) -> u32 {
    list.iter().copied().min().unwrap_or(0)
}

/// Time in `GpuBus::watch` for index buffers and for vertex buffers (report)
static WATCH_NANOS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// The constant blocks of the latest draw: the vertex stage's (binding 0) and the pixel
/// stage's (binding 5), which also holds the alpha test and the colour bias
/// (`constant_blocks`)
struct LastConstants {
    vertex: crate::constant_blocks::StageBlock,
    pixel: crate::constant_blocks::StageBlock,
    test: [u32; 4],
    color_bias: [u32; 4],
}

/// A texture uploaded from guest memory
struct Texture {
    image: Image,
    /// The fetch constant words and mip key it was made from (address, size, format, mips)
    words: [u32; 4],
    bytes: u32,
    /// Its memory's write count when copied (`GpuBus::range_version`); None: the bus has
    /// none, `take_dirty` says
    version: Option<u32>,
    /// Native compressed textures (`texture_native`): the guest's mip levels read too, their
    /// range (address, bytes) and its write count when copied
    mips: Option<(u32, u32, Option<u32>)>,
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
    /// Bytes a texel in guest memory (`resolve_texel_bytes`): 2 for 1:5:5:5 and 1 for 8, kept
    /// as 8:8:8:8 images and packed back when written
    guest_bytes: u32,
    /// RB_COPY_DEST_INFO's red/blue swap: 8:8:8:8 texels reach memory with bytes 0 and 2
    /// traded
    swap: bool,
}

/// Debugging switches from the environment, read once (they were read on every draw)
struct DebugEnv {
    /// FREY_DUMP_SPIRV: directory the translated modules are written to
    dump_spirv: Option<String>,
    log_draw_state: bool,
    skip_t0_width: Option<String>,
    log_three_texture_draw: bool,
    raster: Option<String>,
    dump_draw: Option<String>,
    skip_texture: Option<String>,
    no_pass_batch: bool,
    log_resolves: bool,
    /// The frame whose EDRAM loads are logged (stderr)
    log_edram: Option<u64>,
    /// Bounded texture failures with draw, shader and descriptor context (stderr).
    log_dropped_draws: bool,
    /// FREY_LOG_SAMPLES: occlusion counts written (stderr); `=<first>-<last>` only in those frames
    log_samples: bool,
    log_samples_frames: Option<(u64, u64)>,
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
            dump_spirv: text("FREY_DUMP_SPIRV"),
            log_draw_state: text("FREY_LOG_DRAW_STATE").is_some(),
            skip_t0_width: text("FREY_SKIP_T0_WIDTH"),
            log_three_texture_draw: text("FREY_LOG_THREE_TEXTURE_DRAW").is_some(),
            raster: text("FREY_DEBUG_RASTER"),
            dump_draw: text("FREY_DUMP_DRAW"),
            skip_texture: text("FREY_SKIP_TEXTURE"),
            no_pass_batch: text("FREY_NO_PASS_BATCH").is_some(),
            log_resolves: text("FREY_LOG_RESOLVES").is_some(),
            log_edram: text("FREY_LOG_EDRAM").and_then(|t| t.parse().ok()),
            log_dropped_draws: text("FREY_LOG_DROPPED_DRAWS").is_some(),
            log_samples: text("FREY_LOG_SAMPLES").is_some(),
            log_samples_frames: text("FREY_LOG_SAMPLES").and_then(|t| {
                let (a, b) = t.split_once('-')?;
                Some((a.parse().ok()?, b.parse().ok()?))
            }),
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
                Some((
                    draws
                        .split('+')
                        .filter_map(|d| d.trim().parse().ok())
                        .collect(),
                    dir.to_string(),
                ))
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
    let filter = sampler_cache::mip_filter(words[3]);
    let last = (words[4] >> 6) & 0xF;
    let possible = 32 - width.max(height).max(1).leading_zeros();
    if filter == sampler_cache::BASE_MIP_ONLY {
        1
    } else {
        (last + 1).min(possible).max(1)
    }
}

/// Whether DXT textures are sampled as native BC images with the guest's own mip levels
/// (`texture_native`); env FREY_DECODED_TEXTURES=1 decodes them to RGBA with mip levels made
/// from the base level, as before
fn native_compressed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_DECODED_TEXTURES").is_none_or(|v| v != "1"))
}

/// The Vulkan format of a compressed fetch format as a native BC image, by its SQ_TEX_0 sign
/// field: sRGB when its colour channels are gamma (sign 3 on X, Y and Z), signed BC4/BC5 when
/// read signed (`compressed_signed`). BC4/BC5 have no sRGB variants in Vulkan, so gamma
/// DXN/DXT5A fall back to decoded RGBA8 sRGB.
fn native_compressed_format(format: u32, sign: u32) -> Option<vk::Format> {
    use frey_gpu::compressed::{
        FORMAT_DXN, FORMAT_DXT1, FORMAT_DXT2_3, FORMAT_DXT4_5, FORMAT_DXT5A,
    };
    let gamma = sign & GAMMA_RGB_MASK == GAMMA_RGB;
    let signed = compressed_signed(format, sign);
    Some(match (format, gamma, signed) {
        (FORMAT_DXT1, false, _) => vk::Format::BC1_RGBA_UNORM_BLOCK,
        (FORMAT_DXT1, true, _) => vk::Format::BC1_RGBA_SRGB_BLOCK,
        (FORMAT_DXT2_3, false, _) => vk::Format::BC2_UNORM_BLOCK,
        (FORMAT_DXT2_3, true, _) => vk::Format::BC2_SRGB_BLOCK,
        (FORMAT_DXT4_5, false, _) => vk::Format::BC3_UNORM_BLOCK,
        (FORMAT_DXT4_5, true, _) => vk::Format::BC3_SRGB_BLOCK,
        (FORMAT_DXT5A, false, false) => vk::Format::BC4_UNORM_BLOCK,
        (FORMAT_DXT5A, false, true) => vk::Format::BC4_SNORM_BLOCK,
        (FORMAT_DXN, false, false) => vk::Format::BC5_UNORM_BLOCK,
        (FORMAT_DXN, false, true) => vk::Format::BC5_SNORM_BLOCK,
        _ => return None,
    })
}

/// The fetch swizzle (SQ_TEX_3 SWIZ_X..W: 0-3 a component, 4 zero, else one) as an image view's
/// component mapping. When `replicate` is true (single-channel formats such as BC4/DXT5A),
/// source channels 0..=3 all read from R.

fn swizzle_mapping(swizzle: u32, replicate: bool) -> vk::ComponentMapping {
    let pick = |i: u32| match (swizzle >> (3 * i)) & 7 {
        0..=3 if replicate => vk::ComponentSwizzle::R,
        0 => vk::ComponentSwizzle::R,
        1 => vk::ComponentSwizzle::G,
        2 => vk::ComponentSwizzle::B,
        3 => vk::ComponentSwizzle::A,
        4 => vk::ComponentSwizzle::ZERO,
        _ => vk::ComponentSwizzle::ONE,
    };
    vk::ComponentMapping {
        r: pick(0),
        g: pick(1),
        b: pick(2),
        a: pick(3),
    }
}

/// Texture formats whose texels are floats as they are, read without decoding: (bytes a
/// texel, image format, whether its one component is every component's). The expand formats
/// are taken as half floats (assumption, `FORMAT_16_16_16_16_EXPAND`)
fn float_texels(format: u32) -> Option<(u32, vk::Format, bool)> {
    match format {
        FORMAT_16_16_16_16_EXPAND => Some((8, vk::Format::R16G16B16A16_SFLOAT, false)),
        FORMAT_16_16_FLOAT | FORMAT_16_16_EXPAND => Some((4, vk::Format::R16G16_SFLOAT, false)),
        FORMAT_16_FLOAT | FORMAT_16_EXPAND => Some((2, vk::Format::R16_SFLOAT, true)),
        FORMAT_32_32_FLOAT_EXPORT => Some((8, vk::Format::R32G32_SFLOAT, false)),
        FORMAT_32_32_32_32_FLOAT => Some((16, vk::Format::R32G32B32A32_SFLOAT, false)),
        _ => None,
    }
}

/// SQ_TEX_5 PACKED_MIPS: levels of 16 texels and less share one tile (the mip tail)
const PACKED_MIPS: u32 = 1 << 11;

/// Where a tiled texture's base level lies in its tile when it is part of the packed mip tail
/// (texels): 16 along the long side, (16, 0) for a square or tall base and (0, 16) for a wide
/// one; the smaller levels follow nearer the corner. Seen on real data: Gears of War's 8×8 DXT1
/// mask that shows its Lancer's parts (read at the tile's corner, half the rifle was killed:
/// see-through when aiming), Beyond Good & Evil HD's 8×8 and 16×16 8:8:8:8 textures, and
/// Fallout: New Vegas's HUD (DXT2/3): the 8×32 meter tick at (16, 0) with no levels stored
/// (read at the corner, the HP/AP bars had no ticks), a 16×128 at (16, 0) and a 128×4 at
/// (0, 16) with its levels 64×2, 32×1... above it, and DOOM 3 BFG's 256×16 DXT5/DXT1 floor
/// trims at (0, 16), wider than the tile. A base whose short side would not fit its tile
/// from there is not known (`packed_tail_unknown`)
fn packed_base_offset(words: &[u32; 6], width: u32, height: u32) -> Option<(u32, u32)> {
    const TAIL_OFFSET: u32 = 16;
    if !in_packed_tail(words, width, height) || width.max(height) <= 1 {
        return None;
    }
    let (x, y) = if width > height {
        (0, TAIL_OFFSET)
    } else {
        (TAIL_OFFSET, 0)
    };
    // The tile in elements: 32×32 texels, or 32×32 blocks of 4×4 texels
    let tile = if frey_gpu::compressed::block_bytes(words[1] & 0x3F).is_some() {
        32 * 4
    } else {
        32
    };
    // Only the offset side must fit the tile: along the long side the base runs on through
    // the surface's pitch (DOOM 3 BFG's 256×16 DXT floor trims lie at (0, 16), read at the
    // corner their strips were garbage blocks)
    let fits = if width > height {
        y + height <= tile
    } else {
        x + width <= tile
    };
    fits.then_some((x, y))
}

/// Whether a tiled texture's base level is part of its packed mip tail: PACKED_MIPS set and
/// its smaller side 16 texels or less, as for the levels after it (`native_mip_levels`),
/// whether or not levels are stored (New Vegas's 8×32 tick stores none)
fn in_packed_tail(words: &[u32; 6], width: u32, height: u32) -> bool {
    let tiled = words[0] >> 31 != 0;
    tiled && words[5] & PACKED_MIPS != 0 && width.min(height) <= 16
}

/// A base level in the packed mip tail whose place `packed_base_offset` does not know
fn packed_tail_unknown(words: &[u32; 6], width: u32, height: u32) -> bool {
    in_packed_tail(words, width, height)
        && width.max(height) > 1
        && packed_base_offset(words, width, height).is_none()
}

/// Smallest transfer buffer made: resolve sizes vary, and on Adreno each vkAllocateMemory plus
/// vkFreeMemory is a pair of kernel calls (9 % of the GPU thread in Forza Horizon 2's level)
const BUFFER_POOL_MIN_BYTES: u64 = 64 << 10;

/// Shared texture descriptor set pool capacity (Set 1, reused across all submissions/slots
/// until an image view is destroyed or the pool fills).
const TEXTURE_SET_POOL_SIZE: usize = 16384;

/// Frames between stall-fallback publications of the renderer's report (`stall::publish_report`).
/// Only read when the GPU thread is hung inside the renderer, so formatting the full report
/// every ~30-60 s avoids periodic multi-millisecond spikes on the GPU thread.
const REPORT_PUBLISH_FRAMES: u64 = 1800;

/// A resolve output set aside: its address, format, width and height. Forza Horizon 2 resolves
/// two sizes to one address in turn every frame (a downsampling chain's scratch memory); keyed
/// without the size each resolve made a new image, three a frame
type ParkedKey = (u32, vk::Format, u32, u32);

/// Resolve outputs set aside at most
const PARKED_LIMIT: usize = 64;

/// How new shaders were translated (`VulkanRenderer::shader`), for the report
#[derive(Default)]
struct ShaderPaths {
    /// Interface inspected on the GPU thread, translated on a pipeline thread
    deferred: u64,
    /// Translated on the GPU thread: inspection does not cover the shader
    not_inspectable: u64,
    /// Translated on the GPU thread: inspection failed (noted with its reason)
    inspection_failed: u64,
    /// Translated on the GPU thread: a debugging switch wants the GPU thread's translation
    debugging: u64,
}

/// What a translated shader was made for (`VulkanRenderer::shader`)
struct ShaderIdentity {
    words_hash: u64,
    /// Stage and interpolants
    variant: u64,
    /// Volume and cube texture masks
    kinds: (u32, u32),
    /// Stage-specific translation settings in the order used by `shader_variant_key`
    flags: [u32; 6],
    /// The values of the bool and loop constants the control flow reads, in their order
    control: Vec<u32>,
}

/// `reserve`'s error while a draw is prepared and the upload buffer was submitted
const RESTART_DRAW: &str = "upload buffer submitted while the draw was prepared: prepared again";

/// Resolves up to this many texels are written back to guest memory
const WRITEBACK_MAX_TEXELS: u32 = 64 * 64;

/// A RenderDoc capture in progress (`request_capture`): asked for, then the frame after the
/// next frame end is captured whole.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Capture {
    Idle,
    Asked,
    Capturing,
}

/// Why an open rendering pass was ended (`end_pass`, report): on a tiler each end writes the
/// pass's tiles out to memory and the next pass loads them again
#[derive(Clone, Copy, Debug)]
enum PassEnd {
    /// The submission was flushed
    Submission,
    /// A new image cleared before its first use
    NewImageCleared,
    /// A depth target moved to another layout (sampled or copied)
    DepthLayout,
    /// A colour target moved to another layout (sampled, copied or resolved)
    TargetLayout,
    /// Tiles of EDRAM another image holds drawn into the image about to use them
    EdramLoad,
    /// A texture uploaded (copies and barriers outside any pass)
    TextureUpload,
    /// A copy between images by drawing
    CopyByDrawing,
    /// A resolve output's top-left part copied at a texture's size
    CroppedTexture,
    /// A cube made of resolve outputs copied
    ResolvedCube,
    /// A resolve output moved back to the shader-read layout to be sampled
    ResolveOutputSampled,
    /// A draw into other targets (or a taller area) than the open pass's
    OtherTargets,
    /// Debugging switches (no pass batching, pixel history, target dumps)
    Debugging,
    /// Memory exports collected
    MemoryExports,
    /// A colour resolve
    Resolve,
    /// A depth resolve
    ResolveDepth,
    /// A pending colour clear in a pass of its own
    ClearColor,
    /// A pending depth clear in a pass of its own
    ClearDepth,
    /// The front buffer presented or copied for the window
    Present,
    /// The next draw's tessellation differs from the open pass's (`FREY_TESS_PASS=1`).
    ///
    /// Turnip renders a pass in system memory once any draw in it uses tessellation shaders
    /// (`tu_cmd_buffer.cc` `use_sysmem_rendering`, "Uses tessellation shaders"). Splitting
    /// keeps ordinary draws in GMEM only when patches come in a run. Fable II's merchant
    /// scene (app-0.0.115-5920491) interleaved them: 29677 breaks, 24035 resumed on the same
    /// targets, about 7 a frame, and own GPU work stayed ~20 ms. Off unless `FREY_TESS_PASS=1`.
    Tessellation,
}

/// `PassEnd` names in its order, for the report
const PASS_END_NAMES: [&str; 19] = [
    "submission",
    "new image cleared",
    "depth target layout",
    "colour target layout",
    "EDRAM load",
    "texture upload",
    "copy by drawing",
    "cropped resolve output",
    "cube of resolve outputs",
    "resolve output sampled",
    "other targets",
    "debugging",
    "memory exports",
    "resolve",
    "depth resolve",
    "colour clear",
    "depth clear",
    "present",
    "tessellation",
];

/// `PASS_END_NAMES` is indexed by `PassEnd`'s discriminant
const _: () = assert!(PASS_END_NAMES.len() == PassEnd::Tessellation as usize + 1);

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
    graded: Option<display::GradedImage>,
    /// Depth resolves: values and packed bits in one pass (`resolve_depth`)
    depth_color: crate::depth_color::DepthColorPipeline,
    /// Which image holds each EDRAM tile's bits (`edram_claims`)
    edram: Box<frey_gpu::edram::tiles::Tiles<edram_claims::Holder>>,
    edram_transfer: crate::edram_transfer::EdramTransfer,
    /// What the open pass has claimed of EDRAM; None: claim before the next draw
    pass_claim: Option<edram_claims::ClaimedPass>,
    depth_planes_memo: edram_claims::DepthPlanesMemo,
    edram_counts: edram_claims::Counts,
    /// Per depth target: views of its depth and of its stencil alone (sampled by `depth_color`)
    depth_views: HashMap<DepthKey, [vk::ImageView; 2]>,
    /// Single-sampled resolve scratch images for MSAA color targets (`resolve_msaa_color`)
    msaa_color_resolved: HashMap<TargetKey, Target>,
    /// Single-sampled resolve scratch images for MSAA depth targets (`resolve_msaa_depth`)
    msaa_depth_resolved: HashMap<DepthKey, Target>,
    /// Hardware MSAA sample count of the current draw (used for GPL fragment part pre-building)
    current_samples: u32,
    shaders: HashMap<u64, Result<Shader, String>>,
    /// The full state each `shaders` key was translated for: a key whose state differs is a
    /// collision of the folded hash and probes on (loop constants once folded to one key)
    shader_identity: HashMap<u64, ShaderIdentity>,
    /// Frames into the window through a swapchain (`present`), the window change count seen,
    /// and the swapchain image the next submission blits into
    window_changes: u64,
    /// The driver's pipeline cache, kept on disk between runs (`pipeline_cache`)
    pipeline_cache: crate::pipeline_cache::PipelineCache,
    /// What a GPU wait is for (report: wait time by reason; "slot reuse" outside `finish_for`)
    wait_reason: &'static str,
    /// The last submission of the previous frame: the GPU finishes it before the next frame's
    /// commands are taken (one frame ahead of the screen at most, `end_frame`)
    previous_frame_submission: Option<u64>,
    wait_by_reason: HashMap<&'static str, u64>,
    /// Host time translating shaders and making their modules: total and longest (report)
    shader_nanos: (u64, u64),
    shader_compile_stats: std::sync::Arc<crate::shader_module::ShaderCompileStats>,
    /// How new shaders were translated (`shader`)
    shader_paths: ShaderPaths,
    /// Translations by why they were new: (words never translated, same words with other state
    /// baked in: control constants, interpolants, 3D/cube textures), and the words seen
    shader_translations: (u64, u64),
    shader_words_seen: frey_gpu::fast_hash::FastSet<u64>,
    /// Host time uploading textures, host time inside the renderer's calls (nanoseconds), and
    /// where long frames' time went (`frame_costs`)
    texture_upload_nanos: u64,
    /// Texture uploads by phase (ns): decoding, the fetch swizzle, copying into the upload
    /// buffer, making the image; the rest of `texture_upload_nanos` is reading and the checks
    texture_phases: [u64; 4],
    texture_rgba_bytes: u64,
    /// Textures uploaded as native BC images (`texture_native`)
    native_textures: u64,
    /// FREY_CHECK_MIPS (`mip_check`): levels checked by level number: (count, close), worst ones
    mip_checks: std::collections::BTreeMap<u32, (u32, u32)>,
    mip_worst: Vec<(f64, String)>,
    /// Decodes DXT textures on the GPU (`texture_decode`; None: on the CPU)
    texture_decoder: Option<crate::texture_decode::TextureDecoder>,
    /// Per fetch format: uploads, of them with mip levels, source bytes, RGBA bytes, decode ns
    texture_formats: HashMap<u32, [u64; 5]>,
    busy_nanos: u64,
    frame_costs: crate::frame_costs::FrameCosts,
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
    /// Per pixel shader (its words' hash): texture fetch constants referenced by its microcode
    textures_used: HashMap<u64, Vec<(u32, Option<(u32, bool)>)>>,
    /// This draw's bool and loop constants (`control_constants`)
    control: shader::ControlConstants,
    pipelines: HashMap<PipelineKey, crate::pipeline_pool::PipelineRef>,
    /// The shader interpreter (`interpreter`): modules, programs, pipelines per fixed state
    interpreter: Option<crate::interpreter::Interpreter>,
    programs: Buffer,
    programs_used: usize,
    /// Decoded texels of the texture being uploaded, kept across uploads (`texture`)
    texel_scratch: Vec<u8>,
    source_scratch: Vec<u8>,
    interpreter_pipelines: HashMap<InterpreterState, crate::pipeline_pool::PipelineRef>,
    /// Report: draws drawn by the interpreter, draws that waited for their pipeline although
    /// it could not run them (why, counted)
    interpreter_draws: u64,
    interpreter_refusals: HashMap<String, u64>,
    /// Makes pipelines on threads of their own (`pipeline_pool`)
    pipeline_pool: crate::pipeline_pool::PipelinePool,
    /// Graphics pipeline libraries (`pipeline_library`), where the device has them (Turnip)
    libraries: Option<std::sync::Arc<crate::pipeline_library::Libraries>>,
    /// Screen extents for EVENT_WRITE_EXT from captured positions (`extents`); None without
    /// `VK_EXT_transform_feedback` (the whole surface is reported)
    extents: Option<crate::extents::Extents>,
    /// Hardware tessellation's fixed stages (`crate::tessellation`), when the device has it on
    patch_stages: Option<crate::tessellation::PatchStages>,
    /// Pipelines made as the pool counted at the last frame end (the disk cache's count)
    pipelines_seen: u64,
    targets: HashMap<TargetKey, Target>,
    resolved: HashMap<u32, Resolved>,
    /// Packed depth/stencil bits alongside numeric R32 depth resolves. Titles may sample the
    /// same memory as D24/FS8 (numeric depth) or RGBA8 (bytes decoded by their own shader).
    packed_depth: HashMap<u32, Resolved>,
    /// Packed depth passes recorded and texture requests that use their results, by address.
    packed_depth_uses: HashMap<u32, [u64; 2]>,
    /// Resolve outputs sampled as smaller textures: (address, width, height) → the copy
    /// By (texture address, width, height, packed depth, format)
    cropped: HashMap<(u32, u32, u32, bool, i32), Cropped>,
    /// Stacked textures (SQ_TEX_1 STACKED, a 2D texture of slices one under another) made
    /// of a resolve output, by address: the 3D image and the output's version it was copied
    /// at (`texture_stacked`)
    stacked: HashMap<u32, (Image, u64, [u32; 3])>,
    /// Resolve outputs of the other kind (colour 8:8:8:8 / depth R32F) last made at an
    /// address the current one replaced: games alternate colour and depth resolves into the
    /// same memory, and making the image again each time allocated memory every frame
    parked: HashMap<ParkedKey, Resolved>,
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
    /// (targets, depth base): tiled GPUs load and store attachments per pass. A depth-only
    /// pass has no targets
    pass: Option<([Option<TargetKey>; MAX_TARGETS], u32)>,
    /// The open pass's depth image (base, pitch, samples): a pass without colour targets is
    /// told apart from another at the same depth base by it (`open_pass_is`)
    pass_depth: DepthKey,
    /// The open pass's draws use hardware tessellation shaders (`PassEnd::Tessellation`)
    pass_tessellated: bool,
    /// The open pass's render area height
    pass_height: u32,
    /// The open pass's window offset and its first draw's scissor bottom: the key its draws'
    /// reach is kept under in `pass_heights` while the window offset stays
    pass_seed: Option<(u32, u32)>,
    /// Per pass (targets and depth base, window offset, the first draw's scissor bottom): the
    /// lowest row its draws' scissors have reached, the render area's height (rows below are
    /// never drawn: Fable II's scene fills 576 of the 2048 an EDRAM target spans, and a tiled
    /// GPU loads and stores every row of the area)
    pass_heights: HashMap<(([Option<TargetKey>; MAX_TARGETS], u32), u32, u32), u32>,

    /// Passes begun by render area height (report)
    area_heights: std::collections::BTreeMap<u32, u64>,
    /// The size and format of the front buffer copied in the current submission (into
    /// `slot.present`)
    presenting: Option<display::Readback>,
    /// The newest front buffer whose submission finished: buffer, width, height, format
    shown: Option<(Buffer, display::Readback)>,
    /// Whether the display gamma ramp changes the picture (`ramp_changes_picture`), for its
    /// change count and table kind
    ramp_cache: Option<(u64, frey_gpu::display::LutKind, bool)>,
    /// `shader::shader_hash` of `shader::NULL_PIXEL_SHADER`, its name in the shader caches
    null_pixel_hash: u64,
    /// Submissions the GPU may still be executing, oldest first
    in_flight: std::collections::VecDeque<Flight>,
    /// Resources of finished submissions, and fences, ready for reuse
    spare_slots: Vec<Slot>,
    pool_resetter: crate::pool_reset::PoolResetter,
    /// Records, submits and presents on a thread of its own (`recorder`): every Vulkan
    /// command goes through it
    rec: crate::recorder::Recorder,
    /// Colour clears of resolves, recorded inside the next pass on their target: each in a
    /// pass of its own cost a vkCmdBeginRendering, 78 a frame in Forza Horizon 2's level.
    /// Anything else using the target clears them first (`transition`, `flush_clears`)
    /// Counts the times images were destroyed: descriptor sets made before may hold their
    /// views (`SlotDescriptors`, `texture_sets_generation`)
    view_generation: u64,
    /// Shared descriptor pool and cache for Set 1 texture sets across all submissions
    texture_set_pool: vk::DescriptorPool,
    texture_sets:
        HashMap<[(vk::ImageView, vk::Sampler); TEXTURE_SLOTS as usize], vk::DescriptorSet>,
    texture_sets_generation: u64,
    pending_clears: Vec<PendingClear>,
    /// Depth clears of resolves likewise (20 passes a frame of their own in Forza Horizon 2's
    /// level). Any other use of the depth target clears first (`depth_target`,
    /// `flush_depth_clears`)
    pending_depth_clears: Vec<PendingDepthClear>,
    spare_fences: Vec<vk::Fence>,
    /// Host-visible transfer buffers of finished submissions (depth resolves, write-backs)
    buffer_pool: Vec<Buffer>,
    /// Total bytes currently held in `buffer_pool` (maintained incrementally)
    buffer_pool_bytes: u64,
    /// Transfer buffers reused from the pool and made new
    buffer_pool_uses: [u64; 2],
    /// The same by size class in bytes (report)
    buffer_class_uses: std::collections::BTreeMap<u64, [u64; 2]>,
    /// Samplers by fetch constant addressing, filters and border (`sampler`)
    samplers: crate::sampler_cache::SamplerCache,
    /// Debugging (env FREY_SKIP_SHADER, comma-separated hash prefixes as in shader dump
    /// names): draws using one of these vertex or pixel shaders are skipped
    skip_shaders: Vec<String>,
    /// The draw being made is EDRAM depth-only (`MODE_DEPTH_ONLY`)
    depth_only: bool,
    /// Time waiting to retire submissions, including queueing and fences: total and longest (µs).
    retire_wait_micros: (u64, u64),
    /// Time spent waiting for fences after submission.
    fence_wait_nanos: u64,
    /// Device elapsed intervals, separate from the host's fence wait time.
    gpu_timing: crate::gpu_timing::Statistics,
    /// Device time by pass over the run (FREY_PASS_TIMING)
    pass_totals: crate::pass_timing::Totals,
    /// Depth buffers in EDRAM by (base tile, pitch, hardware MSAA samples)
    depth_targets: HashMap<DepthKey, Target>,
    /// Uploaded textures by (address, fetch swizzle | dim, [fetch words 0-2, mip key]): the
    /// swizzle and mip chain are baked into the VkImage, so differing ones keep separate entries
    textures: HashMap<crate::texture_cache_log::Key, Texture>,
    /// The write count of the texture memory being copied (`watch_texture`), for a texture
    /// made from it now
    watched_version: Option<u32>,
    /// Texture uploads by reason (new, constant changed, memory written) for the report
    upload_reasons: [u64; 3],
    /// Vertex buffer requests by what they found (`VertexRequest`)
    vertex_requests: [u64; VERTEX_REQUEST_KINDS],
    /// Vertex words copied in the current stats window, by (why the cache missed, where the
    /// copy went: `VertexRequest` Cached / NoVersion / NoRoom / Volatile / NoEntry for small
    /// one-shot buffers)
    vertex_words_window: [[u64; VERTEX_REQUEST_KINDS]; VERTEX_REQUEST_KINDS],
    /// The latest upload of each volatile buffer by (address, endian). A later draw of
    /// the same submission can reuse it while the watched guest range is unchanged.
    volatile_copies: HashMap<(u32, u32), VolatileCopy>,
    /// Words of this window's volatile requests an earlier copy served
    volatile_reused_words: u64,
    /// Words of guest memory compared with a copy of the same submission instead of
    /// watching their pages, and those found equal (report)
    vertex_words_compared: [u64; 2],
    /// Requests per vertex buffer address (the first `VERTEX_ADDRESSES_TRACKED` addresses)
    vertex_addresses: HashMap<u32, u32>,
    /// Rewrites and reuse observed for each vertex buffer.
    vertex_rewrites: HashMap<(u32, u32), vertex_cache::RewriteHistory>,
    /// The vertex cache's first events (`vertex_event`): requests and what they found, copies
    /// put, entries evicted or replaced
    vertex_journal: Vec<String>,

    /// What the texture cache took in and let go (`texture_cache_log`)
    texture_cache_log: crate::texture_cache_log::TextureCacheLog,
    /// Resources of the submission being recorded
    slot: Slot,
    garbage: Garbage,
    /// Write-backs recorded in the current command buffer, and ones whose copy has finished
    writebacks_recorded: Vec<Writeback>,
    writebacks_ready: Vec<Writeback>,
    /// Upload regions in ascending submission order, copied when their fence signals.
    exports_pending: Vec<memexport::Pending>,
    /// Owned copies of retired records not published to guest memory yet.
    exports_ready: Vec<Vec<u8>>,
    /// Addresses observed when export records were published. The compatibility scheduling
    /// path uses them to recognise a previously observed input dependency.
    export_ranges: std::collections::BTreeMap<u32, u32>,
    export_bounds: (u32, u32),
    /// Draws that went on while records were on the GPU (report)
    export_waits_skipped: u64,
    /// Descriptor sets made, and slots' lists of them forgotten: [images destroyed, list
    /// too long, slot used too often] (report)
    sets_made: u64,
    sets_forgotten: [u64; 4],
    /// Descriptor pools added to slots whose pool filled up
    slot_pools_added: u64,
    /// Images discarded, by caller line (`discard_image`, report)
    discard_sites: HashMap<u32, u64>,
    /// `texture`: fetch constant words -> the stamp (`TextureStamp`) and the view answered then
    texture_memo: HashMap<[u32; 6], (TextureStamp, SampledView)>,
    /// Changes whenever a texture image is made or replaced (`texture_memo`)
    texture_generation: u64,
    /// Textures answered from `texture_memo` (report)
    texture_memo_hits: u64,
    /// `draws` at the last submission, and submissions made early (`gpu_idle`)
    draws_at_submit: u64,
    early_submissions: u64,
    /// GPU waits for memory exports (report)
    export_waits: u64,
    /// The last value `pixel_history_sample` printed per target
    pixel_history_last: HashMap<TargetKey, String>,
    #[cfg(test)]
    pixel_history_for_test: Option<(u32, u32, Option<u64>)>,
    /// ZPASS_DONE events seen: queries run from then on (`sample_count`)
    counting_samples: bool,
    /// Frames ended
    frames: u64,
    /// The front buffers the last two swaps showed with their outputs' versions then, newest
    /// first: a title flipping between two images is logged once (`log_front_buffer`)
    shown_front_buffers: [(u32, u64); 2],
    /// The last swap showed an image not written since it was shown before
    front_buffer_unchanged: bool,
    /// Front buffer changes logged so far (at most `FRONT_BUFFER_CHANGES_LOGGED`)
    front_buffer_changes: u32,
    /// Vertex shaders whose positions `check_positions` looked at
    positions_checked: frey_gpu::fast_hash::FastMap<u64, ()>,
    /// Samples counted by finished submissions, and counts waiting to be written to memory
    samples_total: u64,
    /// Samples that failed the depth test in measured draws (`measure_depth_fails`), by
    /// finished submissions
    fails_total: u64,
    /// (address, samples passed, samples failed the depth test)
    sample_writes: Vec<(u32, u32, u32)>,
    /// The frame of each address's latest ZPASS_DONE event, and how many frames after its
    /// event each count reached memory: 0, 1, 2, 3 or more (report: a title reading its
    /// queries a frame later finds a late one not ready)
    sample_event_frames: HashMap<u32, u64>,
    sample_lateness: [u64; 4],
    /// `OcclusionResults::Previous`: each sample-count address's last count from the GPU
    previous_samples: HashMap<u32, (u32, u32)>,
    /// `OcclusionResults::Previous`: the count written for an address with none yet, growing
    /// by `UNKNOWN_SAMPLES_STEP` an event so every first query reads as visible
    unknown_samples: u32,
    /// Debugging (env FREY_SAMPLE_DELAY=<frames>): counts held back that many frames (latency
    /// test), with the frame they became ready in
    delayed_samples: std::collections::VecDeque<(u64, u32, u32, u32)>,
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
    /// `LastTextures`, and the draws that took theirs from it
    previous_draw_textures: Option<LastTextures>,
    /// Per shader pair: the key of its first pipeline; and how often each key field differed
    /// in a later variant of the pair (report)
    pipeline_pair_first: HashMap<(u64, u64), PipelineKey>,
    pipeline_variant_fields: HashMap<&'static str, u64>,
    draw_textures_reused: u64,
    /// Nanoseconds per stage of the draws timed whole, and their number (`DrawStages`)
    draw_stage_nanos: [u64; DRAW_STAGE_NAMES.len()],
    draws_staged: u64,
    /// Single-sampled EDRAM targets grown when a later pass reached lower rows (`[colour, depth]`)
    target_grows: [u64; 2],
    /// Per texture slot: the fetch words and view of the last lookup there (memory textures
    /// only), good while `slot_textures_stamp` holds; slot lookups answered so
    slot_textures: [Option<SlotTexture>; TEXTURE_SLOTS as usize],
    slot_textures_stamp: (TextureStamp, u64),
    /// Changes of `resolved` (an address that was memory may be a resolve output now): part
    /// of the stamps of `previous_draw_textures` and `slot_textures`
    resolved_generation: u64,
    slot_textures_reused: u64,
    /// Per vertex fetch constant: its words, the words its cache entry covers, the answer and
    /// the stamp (memory epoch, submission, cache evictions) of its last answer from the
    /// vertex cache; answers taken from there (`upload_vertex_words`)
    vertex_slot_memo:
        [Option<((u32, u32), u32, SlotBase, (Option<u64>, u64, u64))>; VERTEX_FETCH_CONSTANTS],
    vertex_slots_reused: u64,
    /// Ranges of the vertex fields fetch indices are made from (bone indices), by mesh
    field_ranges: crate::vertex_index_reach::FieldRanges,
    /// Those of the draw being prepared (kept for its allocation)
    field_bounds: Vec<(crate::vertex_index_reach::FetchedField, (f32, f32))>,
    /// The descriptor set and constants offset bound last in the open command buffer
    last_binding: Option<(u64, vk::DescriptorSet, u32)>,
    /// The texture set bound last in the open command buffer
    last_textures: Option<(u64, vk::DescriptorSet)>,
    /// Draws that reused the previous constants, and that skipped binding
    constants_reused: u64,
    /// Of those, found by equal values after constant writes (a compare of every word); and
    /// constant blocks written, their words (`draw_color_with`)
    constants_reused_by_values: u64,
    /// Texture lookups past the memo: cube over resolve outputs, cube/3D (unused), memory
    /// written since (epoch), cache changed since (generations), not memoized
    texture_memo_misses: [u64; 5],
    /// Draws whose index list was made for them alone, by source select (`prepared_indices`)
    index_lists_unkept: [u64; 4],
    /// Draws of auto indices answered from the index cache
    auto_lists_reused: u64,
    constant_blocks: u64,
    /// Blocks written after compared writes, by stages changed (1 vertex, 2 pixel, 3 both),
    /// and their vertex / pixel words
    constant_stage_changes: [u64; 4],
    constant_stage_words: [u64; 2],
    constant_words: u64,
    /// Vertex buffer words copied for draws
    vertex_words_copied: u64,
    /// Draws that bound a vertex buffer copy made earlier (`vertex_cache`)
    vertex_copies_reused: u64,
    /// Copies of guest vertex buffers kept across submissions (Fable II's meshes share big
    /// buffers: every draw copied one from index 0 again, ~140 MB a frame), and their buffer
    vertex_cache: vertex_cache::VertexCache,
    vertex_cache_buffer: Buffer,
    /// Index lists prepared for drawing, kept across frames (`index_cache`)
    index_cache: index_cache::IndexCache,
    position_bounds: crate::position_bounds::Cache,
    position_culled: [[u64; 2]; 2],
    position_early_blocked: [u64; 6],
    index_cache_buffer: Buffer,
    /// Debugging (`FREY_PS_TRACE`): the pixel shader trace (`shader::BINDING_TRACE`), printed
    /// when the renderer is dropped
    trace_buffer: Buffer,
    /// Submissions retired (in order): those numbered below are done
    retired: u64,
    /// The draw being prepared draws a 7e3 surface's 2:10:10:10 output back into EDRAM
    /// (`restoring_float10`): its textures of such outputs keep their values
    float10_restoring: bool,
    /// Index lists reused by `draw_color` (the indices; raw words read for them)
    index_list: Vec<u32>,
    index_words: Vec<u32>,
    /// Resolve output images made (colour, depth): a steady count shows outputs made again
    /// every frame
    outputs_made: [u64; 2],
    pub resolves: u64,
    /// Resolves copied with `vkCmdCopyImage` (scale 1, same format). The rest are draws.
    transfer_copies: u64,
    /// Writes of resolve outputs, numbering their versions (`Resolved::version`)
    resolved_writes: u64,
    /// Changes when a resolve output leaves the shader-read layout (drawn into, copied from
    /// or to, presented) or its packed depth image is made or rewritten: with `resolved_writes`
    /// and `resolved_generation` in the texture stamps, an output's view found once stays good
    /// to sample without its layout check (`texture`, `slot_textures`, `previous_draw_textures`)
    resolved_states: u64,
    /// Resolve outputs dropped because the CPU wrote their memory (`resolve_overwritten`)
    overwritten_outputs: u64,
    /// Rendering passes begun for draws and for copies by drawing, ZPASS_DONE events (report)
    passes_begun: [u64; 2],
    /// Rendering passes ended, by reason (`PassEnd`, report)
    passes_ended: [u64; PASS_END_NAMES.len()],
    /// The draw pass ended last and why; draw passes begun again on the same targets right
    /// after an end, by its reason (the tiles written out only to be loaded back, report)
    last_pass_end: Option<(([Option<TargetKey>; MAX_TARGETS], u32), PassEnd)>,
    passes_resumed: [u64; PASS_END_NAMES.len()],
    /// Whole colour targets cleared later as pending clears while a pass was open on other
    /// targets (`clear_whole`)
    whole_clears_deferred: u64,
    /// Whole colour targets cleared inside the open pass they are attached to (`clear_whole`)
    whole_clears_in_pass: u64,
    /// Whole clears of targets nothing was written to since they were made or cleared
    whole_clears_skipped: u64,
    /// Draws writing some of the open pass's targets that stayed in it (unused attachments)
    passes_kept_for_fewer_targets: u64,
    /// Texture uploads recorded in the early command buffer, the open pass going on
    early_uploads: u64,
    /// Raw `VkImageView` handles sampled by a draw, and those of images an upload wrote, in
    /// the open submission (`early_writes`)
    sampled_views_in_submission: frey_gpu::fast_hash::FastSet<u64>,
    written_views_in_submission: frey_gpu::fast_hash::FastSet<u64>,
    /// Passes begun for depth and colour clears (each of their own)
    clear_passes: [u64; 2],
    /// Draw passes begun on the same attachments as the draw pass before
    passes_reopened: u64,
    /// Clears done inside an open draw pass (`clear_inside_open_pass`)
    clears_inside_open_pass: u64,
    /// The last draw pass begun
    last_pass: Option<([Option<TargetKey>; MAX_TARGETS], u32)>,
    sample_events: u64,
    /// Submissions by the source line that asked for them
    flush_sites: HashMap<u32, u64>,
    /// `FREY_DUMP_TEXTURES`: uploaded textures written as raw RGBA (`write_dump`)
    texture_dump: Option<String>,
    /// Draw descriptions for `FREY_RENDER_LOG` (count left, lines)
    log_left: usize,
    pub log: Vec<String>,
    /// Host allocator settings the system refused (`host_allocator::tune`), for the report
    allocator_refusals: Vec<String>,
    pub submissions: u64,
    /// Things not applied or only approximated (texture fields, skipped draws, ...), by
    /// description: how many times
    ignored_fetch: std::collections::BTreeMap<String, u64>,
    /// Draws by render target format (`ignored_fetch` in the report: 1 is treated as 0)
    target_formats: [u64; 16],
}

impl VulkanRenderer {
    pub fn new() -> Result<Self, String> {
        let allocator_notes = crate::host_allocator::tune();
        let context = Context::new().map_err(|e| format!("vulkan: {e:?}"))?;
        let pool_resetter = crate::pool_reset::PoolResetter::new(context.vk().clone());
        let rec = crate::recorder::Recorder::new(context.device.clone());
        let device = context.vk();
        let copier =
            crate::copy::CopyPipeline::new(device).map_err(|e| format!("copy pipeline: {e:?}"))?;
        let gamma_pass = crate::gamma::GammaPipeline::new(device)
            .map_err(|e| format!("gamma pipeline: {e:?}"))?;
        let edram_transfer = crate::edram_transfer::EdramTransfer::new(
            device,
            DEPTH_FORMAT,
            context.device.stencil_export,
        )
        .map_err(|e| format!("EDRAM transfer pipelines: {e:?}"))?;
        let depth_color = crate::depth_color::DepthColorPipeline::new(device)
            .map_err(|e| format!("depth colour pipeline: {e:?}"))?;
        let patch_stages = if context.device.tessellation {
            Some(
                crate::tessellation::PatchStages::new(device)
                    .map_err(|e| format!("tessellation stages: {e:?}"))?,
            )
        } else {
            None
        };
        // SAFETY: object creation with valid infos; destroyed in Drop
        unsafe {
            // The title's vertex shaders also run as tessellation evaluation stages
            // (`crate::tessellation`) when the device tessellates
            let stages = crate::recorder::shader_stages(&context.device);
            let mut bindings = vec![
                vk::DescriptorSetLayoutBinding::default()
                    .binding(shader::BINDING_CONSTANTS)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(1)
                    .stage_flags(stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(shader::BINDING_PIXEL_CONSTANTS)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(1)
                    .stage_flags(stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(shader::BINDING_VERTICES)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(shader::BINDING_VERTEX_CACHE)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(crate::interpreter::BINDING_PROGRAMS)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(shader::BINDING_TRACE)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(stages),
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
                        .stage_flags(stages),
                );
            }
            // Pushed at the draws with push descriptors (`recorder::DrawTextures::Push`)
            let set_flags = if context.device.push_descriptor.is_some() {
                vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR
            } else {
                vk::DescriptorSetLayoutCreateFlags::empty()
            };
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .flags(set_flags)
                        .bindings(&bindings),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let set_layouts = [buffer_layout, set_layout];
            // Both stages: the interpreter's pixel shader reads its program entry there
            let push = [vk::PushConstantRange::default()
                .stage_flags(stages)
                .size(crate::interpreter::PUSH_BYTES)];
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
            let gpu_timing = crate::gpu_timing::Statistics::from_env();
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
                .buffer(
                    u64::from(vertex_cache::WORDS) * 4,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    true,
                )
                .map_err(|e| e.to_string())?;
            let index_cache_buffer = context
                .buffer(
                    u64::from(index_cache::WORDS) * 4,
                    vk::BufferUsageFlags::INDEX_BUFFER,
                    true,
                )
                .map_err(|e| e.to_string())?;
            // Host-visible, zeroed: word 0 counts the records' words
            let trace_bytes = if std::env::var("FREY_PS_TRACE").is_ok()
                || std::env::var("FREY_VS_TRACE").is_ok()
            {
                shader::TRACE_WORDS * 4
            } else {
                64
            };
            let trace_buffer = context
                .buffer(
                    u64::from(trace_bytes),
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    true,
                )
                .map_err(|e| e.to_string())?;
            let programs = context
                .buffer(
                    (PROGRAM_WORDS * 4) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    true,
                )
                .map_err(|e| e.to_string())?;
            let interpreter = if interpreter_mode() == InterpreterMode::Off {
                None
            } else {
                Some(crate::interpreter::Interpreter::new(device)?)
            };
            if let Some(mapped) = trace_buffer.mapped {
                // The mapping covers the buffer
                std::ptr::write_bytes(mapped, 0, trace_bytes as usize);
            }
            let texture_set_pool = Self::make_texture_set_pool(device)?;
            let slot = Slot::new(&context, gpu_timing.enabled())?;
            let mut renderer = Self {
                pipeline_cache,
                window_changes: u64::MAX,
                wait_reason: "slot reuse",
                previous_frame_submission: None,
                wait_by_reason: HashMap::default(),
                shader_nanos: (0, 0),
                shader_compile_stats: Default::default(),
                shader_paths: ShaderPaths::default(),
                shader_translations: (0, 0),
                shader_words_seen: Default::default(),
                texture_upload_nanos: 0,
                texture_phases: [0; 4],
                texture_rgba_bytes: 0,
                native_textures: 0,
                mip_checks: Default::default(),
                mip_worst: Vec::new(),
                texture_decoder: None,
                texture_formats: HashMap::default(),
                busy_nanos: 0,
                frame_costs: Default::default(),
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
                edram: Box::default(),
                edram_transfer,
                pass_claim: None,
                depth_planes_memo: Default::default(),
                edram_counts: Default::default(),
                depth_views: HashMap::default(),
                msaa_color_resolved: HashMap::default(),
                msaa_depth_resolved: HashMap::default(),
                current_samples: 1,
                shaders: HashMap::default(),
                shader_identity: HashMap::default(),
                preparing_draw: false,
                restart_draw: false,
                draws_restarted: 0,
                shader_control_values: Vec::new(),
                control_used: HashMap::default(),
                textures_used: HashMap::default(),
                control: Default::default(),
                pipelines: HashMap::default(),
                interpreter,
                programs,
                programs_used: 0,
                texel_scratch: Vec::new(),
                source_scratch: Vec::new(),
                interpreter_pipelines: HashMap::default(),
                interpreter_draws: 0,
                interpreter_refusals: HashMap::default(),
                pipeline_pool: crate::pipeline_pool::PipelinePool::new(),
                extents: None,
                libraries: None,
                patch_stages,
                pipelines_seen: 0,
                targets: HashMap::default(),
                resolved: HashMap::default(),
                packed_depth: HashMap::default(),
                packed_depth_uses: HashMap::default(),
                cropped: HashMap::default(),
                stacked: HashMap::default(),
                parked: HashMap::default(),
                resolve_memory: HashMap::default(),
                resolved_cubes: HashMap::default(),
                textures: HashMap::default(),
                watched_version: None,
                depth_targets: HashMap::default(),
                pass: None,
                pass_depth: (0, 0, 0, 0),
                pass_tessellated: false,
                pass_height: 0,
                pass_seed: None,
                pass_heights: HashMap::default(),
                area_heights: std::collections::BTreeMap::new(),
                retire_wait_micros: (0, 0),
                fence_wait_nanos: 0,
                gpu_timing,
                pass_totals: Default::default(),
                depth_only: false,
                skip_shaders: std::env::var("FREY_SKIP_SHADER")
                    .map(|text| text.split(',').map(str::to_string).collect())
                    .unwrap_or_default(),
                presenting: None,
                shown: None,
                ramp_cache: None,
                null_pixel_hash: frey_gpu::renderer::shader_hash(&shader::NULL_PIXEL_SHADER),
                in_flight: Default::default(),
                spare_slots: Vec::new(),
                pool_resetter,
                rec,
                view_generation: 0,
                texture_set_pool,
                texture_sets: HashMap::default(),
                texture_sets_generation: 0,
                pending_clears: Vec::new(),
                pending_depth_clears: Vec::new(),
                spare_fences: Vec::new(),
                buffer_pool: Vec::new(),
                buffer_pool_bytes: 0,
                buffer_pool_uses: [0; 2],
                buffer_class_uses: Default::default(),
                samplers: Default::default(),
                upload_reasons: [0; 3],
                texture_cache_log: Default::default(),
                vertex_requests: [0; VERTEX_REQUEST_KINDS],
                vertex_words_window: [[0; VERTEX_REQUEST_KINDS]; VERTEX_REQUEST_KINDS],
                volatile_copies: HashMap::default(),
                volatile_reused_words: 0,
                vertex_words_compared: [0; 2],
                vertex_addresses: HashMap::default(),
                vertex_journal: Vec::new(),
                vertex_rewrites: HashMap::default(),
                slot,
                garbage: Garbage::default(),
                writebacks_recorded: Vec::new(),
                writebacks_ready: Vec::new(),
                exports_pending: Vec::new(),
                exports_ready: Vec::new(),
                export_ranges: Default::default(),
                export_bounds: (u32::MAX, 0),
                export_waits_skipped: 0,
                sets_made: 0,
                sets_forgotten: [0; 4],
                slot_pools_added: 0,
                discard_sites: HashMap::default(),
                texture_memo: HashMap::default(),
                texture_generation: 0,
                texture_memo_hits: 0,
                draws_at_submit: 0,
                early_submissions: 0,
                export_waits: 0,
                pixel_history_last: HashMap::default(),
                #[cfg(test)]
                pixel_history_for_test: None,
                counting_samples: false,
                frames: 0,
                shown_front_buffers: [(0, 0); 2],
                front_buffer_unchanged: false,
                front_buffer_changes: 0,
                positions_checked: Default::default(),
                samples_total: 0,
                fails_total: 0,
                sample_writes: Vec::new(),
                sample_event_frames: HashMap::default(),
                sample_lateness: [0; 4],
                previous_samples: HashMap::default(),
                unknown_samples: 0,
                delayed_samples: Default::default(),
                blank,
                draws: 0,
                last_constants: None,
                last_binding: None,
                last_textures: None,
                constants_reused: 0,
                constants_reused_by_values: 0,
                previous_draw_textures: None,
                pipeline_pair_first: HashMap::default(),
                pipeline_variant_fields: HashMap::default(),
                draw_textures_reused: 0,
                draw_stage_nanos: [0; DRAW_STAGE_NAMES.len()],
                draws_staged: 0,
                target_grows: [0; 2],
                slot_textures: [None; TEXTURE_SLOTS as usize],
                slot_textures_stamp: ((None, 0, 0, 0, 0, 0, false), 0),
                resolved_generation: 0,
                slot_textures_reused: 0,
                vertex_slot_memo: [None; VERTEX_FETCH_CONSTANTS],
                field_ranges: Default::default(),
                field_bounds: Vec::new(),
                vertex_slots_reused: 0,
                texture_memo_misses: [0; 5],
                index_lists_unkept: [0; 4],
                auto_lists_reused: 0,
                constant_blocks: 0,
                constant_stage_changes: [0; 4],
                constant_stage_words: [0; 2],
                constant_words: 0,
                vertex_words_copied: 0,
                vertex_copies_reused: 0,
                vertex_cache: vertex_cache::VertexCache::new(),
                vertex_cache_buffer,
                index_cache: index_cache::IndexCache::new(),
                position_bounds: Default::default(),
                position_culled: [[0; 2]; 2],
                position_early_blocked: [0; 6],
                index_cache_buffer,
                trace_buffer,
                retired: 0,
                float10_restoring: false,
                index_list: Vec::new(),
                index_words: Vec::new(),
                outputs_made: [0; 2],
                resolves: 0,
                transfer_copies: 0,
                resolved_writes: 0,
                resolved_states: 0,
                overwritten_outputs: 0,
                passes_begun: [0; 2],
                passes_ended: [0; PASS_END_NAMES.len()],
                last_pass_end: None,
                passes_resumed: [0; PASS_END_NAMES.len()],
                whole_clears_deferred: 0,
                whole_clears_in_pass: 0,
                whole_clears_skipped: 0,
                passes_kept_for_fewer_targets: 0,
                early_uploads: 0,
                sampled_views_in_submission: Default::default(),
                written_views_in_submission: Default::default(),
                clear_passes: [0; 2],
                passes_reopened: 0,
                clears_inside_open_pass: 0,
                last_pass: None,
                sample_events: 0,
                flush_sites: HashMap::default(),
                log_left: std::env::var("FREY_RENDER_LOG")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0),
                log: allocator_notes.clone(),
                allocator_refusals: allocator_notes,
                ignored_fetch: Default::default(),
                target_formats: [0; 16],
                texture_dump: std::env::var("FREY_DUMP_TEXTURES").ok(),
                submissions: 0,
                blank_cube,
            };
            renderer.texture_decoder = crate::texture_decode::TextureDecoder::new(
                renderer.context.vk(),
                renderer.pipeline_cache.cache,
            );
            // Pipeline libraries need the dynamic raster state: a shader's part is then the
            // shader's alone
            if renderer.context.device.pipeline_library && crate::dynamic_state::enabled() {
                renderer.libraries = Some(std::sync::Arc::new(
                    crate::pipeline_library::Libraries::new(
                        renderer.context.vk().clone(),
                        renderer.pipeline_layout,
                        renderer.pipeline_cache.cache,
                        renderer.context.device.depth_clamp,
                        renderer.context.device.eds3,
                        renderer.context.device.executable_statistics.clone(),
                        renderer.patch_stages,
                    ),
                ));
            }
            if renderer.context.device.transform_feedback {
                renderer.extents = crate::extents::Extents::new(&renderer.context).ok();
            }
            renderer.begin();
            for blank in [renderer.blank.image, renderer.blank_cube.image] {
                renderer.rec.commands(move |device, command| {
                    let color = vk::ImageAspectFlags::COLOR;
                    image_barrier(
                        device,
                        command,
                        blank,
                        color,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    );
                    // SAFETY (the constructor's unsafe block): the image in TRANSFER_DST layout
                    device.cmd_clear_color_image(
                        command,
                        blank,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue { float32: [0.0; 4] },
                        &[crate::context::range(color)],
                    );
                    image_barrier(
                        device,
                        command,
                        blank,
                        color,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    );
                });
            }
            Ok(renderer)
        }
    }

    pub fn device_name(&self) -> &str {
        &self.context.device.name
    }

    /// Opens the next occlusion query, inside the open rendering pass: a query lives within
    /// one pass (Vulkan: one begun in a pass ends in it), so each pass while samples are
    /// counted has its own and `end_pass` closes it. Begin at the first draw after an event or
    /// a change of the guest-to-host sample scale. Counts between two ZPASS_DONE events sum
    /// their queries. (Queries spanned passes before, so every event ended the pass: a pass
    /// begun again per event, 8 % of the GPU thread in vkCmdBeginRendering in an NFS race.)
    fn begin_sample_query(&mut self, scale: u32) {
        if self.slot.open_query_scale == Some(scale) {
            return;
        }
        self.close_query();
        // Debugging (env FREY_OCCLUSION_IMPRECISE=1): queries without PRECISE (any non-zero
        // count for a visible object), to measure what exact counting costs the GPU
        let precise = self.context.device.precise_occlusion
            && env_once!("FREY_OCCLUSION_IMPRECISE").is_none();
        let flags = if precise {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        let (pool, query) = (self.slot.query_pool, self.slot.queries_ended);
        // SAFETY: a reset query of this recording's pool, none open
        self.rec.preserve_graphics(move |device, command| unsafe {
            device.cmd_begin_query(command, pool, query, flags)
        });
        self.slot.open_query_scale = Some(scale);
    }

    /// Counts the samples of the draw just recorded that fail its depth test, for the
    /// console's depth-fail and all-samples counters (`write_sample_counters`): Fable II
    /// divides one by the other (8220BE44) and treats a partly hidden object (10-90 %) apart
    /// (822166C8). Only for draws that write nothing (no colour, depth or stencil writes), so
    /// drawing them again changes no picture: the same draw with the opposite depth function
    /// (Xenos and Vulkan number them alike, 7 - f is the opposite) into a query of its own.
    /// Two occlusion queries cannot be active at once (Vulkan), so the counting query is
    /// closed before the fail draw and restarted at the next counted draw.
    fn measure_depth_fails(
        &mut self,
        depth_control: u32,
        indices: crate::recorder::IndexedDraw,
        scale: u32,
    ) {
        let function = ((depth_control >> 4) & 7) as i32;
        let passing = vk::CompareOp::from_raw(function);
        if passing == vk::CompareOp::ALWAYS {
            return;
        }
        let failing = vk::CompareOp::from_raw(7 - function);
        let flags = if self.context.device.precise_occlusion
            && env_once!("FREY_OCCLUSION_IMPRECISE").is_none()
        {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        self.close_query();
        let (pool, query) = (self.slot.fail_pool, self.slot.fails_ended);
        // SAFETY: a reset query of this recording's fail pool, no occlusion query active; the
        // draw's pipeline, buffers and index buffer are still bound; the depth function is
        // put back to what the recording thread last set (`dynamic_state::record`), so the
        // bound graphics state stays valid for the next draw
        self.rec.preserve_graphics(move |device, command| unsafe {
            device.cmd_begin_query(command, pool, query, flags);
            device.cmd_set_depth_compare_op(command, failing);
            indices.emit(device, command);
            device.cmd_set_depth_compare_op(command, passing);
            device.cmd_end_query(command, pool, query);
        });
        self.slot.fails_ended += 1;
        self.slot.fail_scales.push(scale);
    }

    /// Closes the open occlusion query, if any (in the pass it was opened in)
    fn close_query(&mut self) {
        if let Some(scale) = self.slot.open_query_scale.take() {
            let (pool, query) = (self.slot.query_pool, self.slot.queries_ended);
            // SAFETY: the query opened by `begin_sample_query`
            self.rec.preserve_graphics(move |device, command| unsafe {
                device.cmd_end_query(command, pool, query)
            });
            self.slot.queries_ended += 1;
            self.slot.query_scales.push(scale);
        }
    }

    /// Ends the open rendering pass, if any: before transfers, barriers and submissions.
    fn end_pass(&mut self, reason: PassEnd) {
        self.close_query();
        self.pass_seed = None;
        self.pass_claim = None;
        if let Some(key) = self.pass.take() {
            self.passes_ended[reason as usize] += 1;
            self.last_pass_end = Some((key, reason));
            // SAFETY: a pass begun by draw_color on this command buffer
            self.rec
                .preserve_graphics(|device, command| unsafe { device.cmd_end_rendering(command) });
            // The work after it until the next pass, by why the pass ended (FREY_PASS_TIMING)
            self.mark(|| format!("{} after {reason:?}", crate::pass_timing::BETWEEN_PASSES));
            // A pass recorded whole goes to the recording thread (`recorder`: batches end at
            // passes and submissions)
            self.rec.hand_over();
        }
    }

    /// A device timestamp between passes labelled `label` (FREY_PASS_TIMING; nothing otherwise)
    fn mark(&mut self, label: impl FnOnce() -> String) {
        if let Some((pool, index)) = self.slot.pass_marks.next(label) {
            // SAFETY: outside any pass; the query was reset at this recording's begin
            self.rec.preserve_graphics(move |device, command| unsafe {
                device.cmd_write_timestamp2(
                    command,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    pool,
                    index,
                )
            });
        }
    }

    /// The current slot's buffer set (set 0): its upload buffer as the constant block (dynamic
    /// offset) and as the vertices; made once per slot use.
    fn buffer_set(&mut self) -> Result<vk::DescriptorSet, String> {
        if let Some(set) = self.slot.descriptors.buffer_set {
            return Ok(set);
        }
        let set_layouts = [self.buffer_layout];
        // SAFETY: allocation from our pool (reset when the slot is reused)
        let set = self.slot.descriptors.allocate(
            self.context.vk(),
            &mut self.slot_pools_added,
            |device, pool| unsafe {
                device
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(pool)
                            .set_layouts(&set_layouts),
                    )
                    .map(|sets| sets[0])
            },
        )?;
        let device = self.context.vk();
        // SAFETY: valid writes into the new set
        let set = unsafe {
            let constant_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.slot.upload.handle())
                .offset(0)
                .range(u64::from(shader::UNIFORM_VECTORS) * 16)];
            let pixel_constant_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.slot.upload.handle())
                .offset(0)
                .range(u64::from(shader::PIXEL_UNIFORM_VECTORS) * 16)];
            let vertex_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.slot.upload.handle())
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
            let program_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.programs.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(crate::interpreter::BINDING_PROGRAMS)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&program_info),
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
                    .dst_binding(shader::BINDING_PIXEL_CONSTANTS)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .buffer_info(&pixel_constant_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_VERTICES)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&vertex_info),
            ];
            device.update_descriptor_sets(&writes, &[]);
            set
        };
        self.slot.descriptors.buffer_set = Some(set);
        Ok(set)
    }

    /// Creates a shared descriptor pool for Set 1 texture sets.
    fn make_texture_set_pool(device: &ash::Device) -> Result<vk::DescriptorPool, String> {
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(TEXTURE_SET_POOL_SIZE as u32 * TEXTURE_SLOTS)];
        // SAFETY: object creation with valid info
        unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(TEXTURE_SET_POOL_SIZE as u32)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| e.to_string())
    }

    /// A texture set (set 1) from the shared persistent pool: `views` with their samplers.
    fn make_set(
        &mut self,
        views: &[(vk::ImageView, vk::Sampler); TEXTURE_SLOTS as usize],
    ) -> Result<vk::DescriptorSet, String> {
        if self.texture_sets.len() >= TEXTURE_SET_POOL_SIZE
            || self.texture_sets_generation != self.view_generation
        {
            let reason = if self.texture_sets_generation != self.view_generation {
                0
            } else {
                1
            };
            self.sets_forgotten[reason] += 1;
            let new_pool = Self::make_texture_set_pool(self.context.vk())?;
            let old_pool = std::mem::replace(&mut self.texture_set_pool, new_pool);
            self.garbage.descriptor_pools.push(old_pool);
            self.texture_sets.clear();
            self.texture_sets_generation = self.view_generation;
        }
        self.sets_made += 1;
        let device = self.context.vk();
        let set_layouts = [self.set_layout];
        // SAFETY: allocation from the shared texture set pool (retired via garbage when replaced)
        let set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.texture_set_pool)
                    .set_layouts(&set_layouts),
            )
        }
        .map_err(|e| e.to_string())?[0];
        let image_infos: [vk::DescriptorImageInfo; TEXTURE_SLOTS as usize] =
            std::array::from_fn(|slot| {
                let (view, sampler) = views[slot];
                vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            });
        let writes: [vk::WriteDescriptorSet; TEXTURE_SLOTS as usize] =
            std::array::from_fn(|slot| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_FIRST_TEXTURE + slot as u32)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&image_infos[slot]))
            });
        // SAFETY: valid writes into a fresh set
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }

    /// A host-visible transfer buffer of at least `size` bytes, reused when one is spare; it
    /// goes back through the garbage of the submission that used it.
    fn pooled_buffer(&mut self, size: u64) -> Result<Buffer, String> {
        let size = pooled_size(size);
        // One of its own size class only: a big buffer taken for a small copy would miss the
        // next big one
        let spare = self
            .buffer_pool
            .iter()
            .position(|buffer| buffer.size == size);
        let uses = self.buffer_class_uses.entry(size).or_default();
        if let Some(index) = spare {
            self.buffer_pool_uses[0] += 1;
            uses[0] += 1;
            let buffer = self.buffer_pool.swap_remove(index);
            self.buffer_pool_bytes = self.buffer_pool_bytes.saturating_sub(buffer.size);
            return Ok(buffer);
        }
        self.buffer_pool_uses[1] += 1;
        uses[1] += 1;
        // Write-backs read GPU results on the CPU
        self.context
            .buffer(
                size,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )
            .map_err(|e| e.to_string())
    }

    /// The constant vectors shader `key` reads (`Translated::constant_runs`) of a stage's
    /// constants `words` (from vector 0), at their places from upload offset `block`; the
    /// other places of the block stay as they were (the shader reads none of them)
    /// The words written go into `mirror` at the same places too (`StageBlock::data`, what
    /// the block holds); returns their count.
    fn write_constant_runs(
        &mut self,
        block: u64,
        key: u64,
        words: &[u32],
        mirror: &mut [u32],
    ) -> u64 {
        let Some(Ok(shader)) = self.shaders.get(&key) else {
            self.slot.upload.write(block, word_bytes(words));
            let mirrored = words.len().min(mirror.len());
            mirror[..mirrored].copy_from_slice(&words[..mirrored]);
            return words.len() as u64;
        };
        let vectors = words.len() / 4;
        let mut written = 0;
        for &(first, count) in &shader.translated.constant_runs {
            let (first, end) = (
                first as usize,
                (first as usize + count as usize).min(vectors),
            );
            if first >= end {
                continue;
            }
            let run = &words[first * 4..end * 4];
            let at = block + first as u64 * 16;
            self.slot.upload.write(at, word_bytes(run));
            if let Some(place) = mirror.get_mut(first * 4..end * 4) {
                place.copy_from_slice(run);
            }
            written += run.len() as u64;
        }
        written
    }

    /// Space in the upload buffer (aligned for the host device); flushes when full.
    fn upload(&mut self, bytes: &[u8]) -> Result<u64, String> {
        let offset = self.reserve(bytes.len() as u64)?;
        self.slot.upload.write(offset, bytes);
        Ok(offset)
    }

    /// Zero a fresh upload reservation directly, without a temporary host allocation.
    /// Uses the same flush/restart path as `upload`; no live GPU region is overwritten.
    fn upload_zeroed(&mut self, size: usize) -> Result<u64, String> {
        let offset = self.reserve(size as u64)?;
        self.slot.upload.zero(offset, size);
        Ok(offset)
    }

    /// Space in the upload buffer (aligned for the host device) without writing it; flushes when full.
    fn reserve(&mut self, size: u64) -> Result<u64, String> {
        self.reserve_with_tail(size, size)
    }

    /// Reserves `advance` bytes in the upload buffer while guaranteeing `tail` bytes remain
    /// before `UPLOAD_BYTES` (for dynamic UBO bindings whose declared range exceeds the
    /// vectors actually written for the current shader).
    fn reserve_with_tail(&mut self, advance: u64, tail: u64) -> Result<u64, String> {
        if let Some(offset) = self.slot.upload.try_reserve(advance, tail) {
            return Ok(offset);
        }

        self.flush()?;
        if advance.max(tail) > UPLOAD_BYTES {
            return Err("upload larger than the upload buffer".into());
        }
        // Earlier offsets from this draw belong to the slot just submitted. Retry the entire
        // draw so its bindings all refer to one slot.
        if self.preparing_draw {
            self.restart_draw = true;
            return Err(RESTART_DRAW.into());
        }
        self.slot
            .upload
            .try_reserve(advance, tail)
            .ok_or_else(|| "upload does not fit in a fresh slot".into())
    }

    /// `stage_state`: `clip_disabled` for `Stage::Vertex`, `alpha_to_coverage` for `Stage::Pixel`.
    fn shader(
        &mut self,
        words: &[u32],
        words_hash: u64,
        stage: Stage,
        interpolants: u32,
        (volumes, cubes): (u32, u32),
        stage_state: bool,
        control: shader::ControlConstants,
    ) -> Result<u64, String> {
        let (key, control) = self.shader_variant_key(
            words,
            words_hash,
            stage,
            interpolants,
            (volumes, cubes),
            control,
        );
        if !self.shaders.contains_key(&key) {
            let show = env_once!("FREY_PS_SHOW_HASH")
                .is_some_and(|prefix| format!("{words_hash:016x}").starts_with(prefix));
            // FREY_VS_CAPTURE=<hash prefix>[,<prefix>...]
            let capture = env_once!("FREY_VS_CAPTURE").is_some_and(|prefixes| {
                prefixes
                    .split(',')
                    .any(|prefix| format!("{words_hash:016x}").starts_with(prefix))
            });
            let can_defer = interpreter_mode() == InterpreterMode::Off
                && !show
                && !(capture && stage == Stage::Vertex)
                && env_once!("FREY_SPIRV_REPLACE").is_none();
            let keep_vertex_spirv = stage == Stage::Vertex && self.libraries.is_some();
            let began = std::time::Instant::now();
            let deferred = if can_defer {
                Some(shader::inspect_interface(
                    words, stage, &control, volumes, cubes,
                ))
            } else {
                None
            };
            match &deferred {
                Some(Ok(Some(_))) => self.shader_paths.deferred += 1,
                Some(Ok(None)) => self.shader_paths.not_inspectable += 1,
                Some(Err(reason)) => {
                    self.shader_paths.inspection_failed += 1;
                    self.ignored_note(&format!(
                        "shader interface inspection failed, translated on the GPU thread: {reason}"
                    ));
                }
                None => self.shader_paths.debugging += 1,
            }
            let result = match deferred {
                Some(Ok(Some(translated))) => {
                    let module = crate::shader_module::LazyShaderModule::deferred(
                        self.context.vk().clone(),
                        crate::shader_module::ModuleRecipe {
                            key,
                            words: std::sync::Arc::from(words),
                            stage,
                            interpolants,
                            volumes,
                            cubes,
                            control,
                            sampler_lod_bias_limit: self.context.device.sampler_lod_bias_in_shader,
                            dump_spirv: debug().dump_spirv.clone(),
                            keep_vertex_spirv,
                            interface: translated.clone(),
                        },
                        self.shader_compile_stats.clone(),
                    );
                    Ok(Shader {
                        translated,
                        module,
                        program: Err("not prepared".to_string()),
                    })
                }
                Some(Err(_)) | Some(Ok(None)) | None => {
                    shader::SHOW_THIS.with(|this| this.set(show));
                    shader::CAPTURE_THIS.with(|this| this.set(capture && stage == Stage::Vertex));
                    shader::translate_with_sampler_lod_bias(
                        words,
                        stage,
                        interpolants,
                        volumes,
                        cubes,
                        &control,
                        self.context.device.sampler_lod_bias_in_shader,
                    )
                    .and_then(|mut translated| {
                        // Measurement (env FREY_SPIRV_REPLACE=<dir>): a module from <key>-<stage>.spv
                        // there (made by spirv-opt from a FREY_DUMP_SPIRV dump) instead of ours
                        if let Some(directory) = env_once!("FREY_SPIRV_REPLACE") {
                            let name = if stage == Stage::Pixel { "ps" } else { "vs" };
                            let path = std::path::Path::new(directory)
                                .join(format!("{key:016x}-{name}.spv"));
                            if let Ok(bytes) = std::fs::read(path) {
                                translated.spirv = bytes
                                    .chunks_exact(4)
                                    .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                                    .collect();
                            }
                        }
                        // Debugging (env FREY_DUMP_SPIRV=<dir>): every module as <key>-<stage>.spv
                        if let Some(directory) = &debug().dump_spirv {
                            let bytes: Vec<u8> = translated
                                .spirv
                                .iter()
                                .flat_map(|word| word.to_le_bytes())
                                .collect();
                            let name = if stage == Stage::Pixel { "ps" } else { "vs" };
                            let _ =
                                std::fs::write(format!("{directory}/{key:016x}-{name}.spv"), bytes);
                        }
                        // SAFETY: valid SPIR-V (the translator's output)
                        let raw_module = unsafe {
                            self.context.vk().create_shader_module(
                                &vk::ShaderModuleCreateInfo::default().code(&translated.spirv),
                                None,
                            )
                        }
                        .map_err(|e| e.to_string())?;
                        let module = crate::shader_module::LazyShaderModule::ready(
                            self.context.vk().clone(),
                            raw_module,
                            Some(&translated.spirv),
                            keep_vertex_spirv,
                        );
                        translated.spirv = Vec::new();
                        let mut shader = Shader {
                            translated,
                            module,
                            program: Err("not prepared".to_string()),
                        };
                        let wanted = interpreter_mode() != InterpreterMode::Off;
                        if self.interpreter.is_some() && wanted {
                            shader.program = self.prepare_program(
                                words,
                                stage,
                                &shader.translated,
                                (volumes, cubes),
                                &control,
                            );
                        }
                        Ok(shader)
                    })
                }
            };
            // What the translation left out, per shader translated
            let notes = result
                .as_ref()
                .map(|shader| shader.translated.notes.clone())
                .unwrap_or_default();
            for what in notes {
                self.ignored_note(&format!("shader: {what}"));
            }
            let nanos = began.elapsed().as_nanos() as u64;
            self.shader_nanos = (self.shader_nanos.0 + nanos, self.shader_nanos.1.max(nanos));
            if self.shader_words_seen.insert(words_hash) {
                self.shader_translations.0 += 1;
            } else {
                self.shader_translations.1 += 1;
            }
            // With pipeline libraries the shader's part is built now, on a pipeline thread, long
            // before a draw pairs it (`pipeline_library`)
            if let (Some(libraries), Ok(shader)) = (&self.libraries, &result) {
                let (module, tessellated) = (shader.module.clone(), shader.translated.tessellated);
                if stage == Stage::Pixel {
                    let samples = self.current_samples.max(1);
                    let _ = libraries.prebuild_fragment_shader(
                        &self.pipeline_pool,
                        key,
                        module,
                        stage_state,
                        samples,
                    );
                } else {
                    let _ = libraries.prebuild_vertex_shader(
                        &self.pipeline_pool,
                        key,
                        module,
                        stage_state,
                        tessellated,
                    );
                }
            }
            self.shaders.insert(key, result);
        }
        match &self.shaders[&key] {
            Ok(_) => Ok(key),
            Err(reason) => Err(format!("{stage:?} shader: {reason}")),
        }
    }

    fn shader_variant_key(
        &mut self,
        words: &[u32],
        words_hash: u64,
        stage: Stage,
        interpolants: u32,
        (volumes, cubes): (u32, u32),
        mut control: shader::ControlConstants,
    ) -> (u64, shader::ControlConstants) {
        let variant = (stage == Stage::Pixel) as u64 | (interpolants as u64) << 1;
        // The bool and loop constants the control flow reads are baked in: they key it too
        let (bools, loops) = self
            .control_used
            .entry(words_hash)
            .or_insert_with(|| shader::control_constants_used(words));
        let mut control_key = 0u64;
        for index in bools.iter() {
            control_key = control_key.rotate_left(5)
                ^ (*index as u64) << 1
                ^ (control.bools[(*index / 32) as usize % 8] >> (index % 32) & 1) as u64;
        }
        for id in loops.iter() {
            control_key = control_key.rotate_left(7)
                ^ (*id as u64) << 32
                ^ control.loops[*id as usize % 32] as u64;
        }
        // float10_targets / unorm_targets are applied dynamically from PIXEL_ALPHA_TEST_VECTOR.zw
        // so pixel shaders share one SPIR-V / GPL part across all render target formats.
        control.float10_targets = 0;
        control.unorm_targets = 0;
        if stage == Stage::Pixel {
            control_key ^= (control.param_gen as u64) << 20;
            control_key ^= (control.depth_export as u64) << 61;
            control_key ^= (control.skip_fixed_alpha_test as u64) << 63;
            control.patch = 0;
            control.capture_position = false;
            control.clip_unbiased_depth = false;
        } else {
            control_key ^= (control.patch as u64) << 40;
            // The captured variant is its own shader (and pipeline): a position written to
            // transform feedback costs every draw of it Turnip's position-only binning shader
            // (the whole shader runs in the binning pass), so only captured draws have it
            control_key ^= (control.capture_position as u64) << 62;
            control_key ^= (control.clip_unbiased_depth as u64) << 60;
            control.param_gen = 0;
            control.depth_export = false;
            control.skip_fixed_alpha_test = false;
        }
        let mut key = words_hash
            ^ variant.wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ (volumes as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (cubes as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ control_key.wrapping_mul(0x1656_67B1_9E37_79F9);
        // The folded key only finds the entry; the state decides it is this one
        let mut values = std::mem::take(&mut self.shader_control_values);
        values.clear();
        values.extend(
            bools
                .iter()
                .map(|index| control.bools[(*index / 32) as usize % 8] >> (index % 32) & 1),
        );
        values.extend(loops.iter().map(|id| control.loops[*id as usize % 32]));
        let flags = [
            control.patch,
            control.capture_position as u32,
            control.depth_export as u32,
            control.param_gen,
            control.skip_fixed_alpha_test as u32,
            control.clip_unbiased_depth as u32,
        ];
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
                    if frey_gpu::renderer::pipeline_trace_enabled() {
                        let at_s = frey_gpu::freeze_journal::seconds();
                        let label = if stage == Stage::Pixel { "ps" } else { "vs" };
                        eprintln!(
                            "pipeline trace shader variant at_s={at_s:.6} renderer_frame={} stage={label} raw={words_hash:016x} key={key:016x}",
                            self.frames,
                        );
                    }
                    // Debugging (env FREY_LOG_SHADER_KEYS=1): what each new shader variant differs by
                    if env_once!("FREY_LOG_SHADER_KEYS").is_some() {
                        eprintln!(
                            "shader key {words_hash:016x} {} interpolants {interpolants} volumes {volumes:x} cubes {cubes:x} flags {flags:?} control {values:?}",
                            if stage == Stage::Pixel { "ps" } else { "vs" }
                        );
                    }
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
        (key, control)
    }

    /// Clears a new colour image to zero and leaves it in TRANSFER_DST layout. New images hold
    /// whatever the memory held: zeros under MoltenVK, old frames' bytes on Adreno, which a read
    /// before the first write shows as noise (Fable II's title, a band right of centre, only on
    /// the phone)
    fn clear_new_image(&mut self, image: vk::Image) {
        self.end_pass(PassEnd::NewImageCleared);
        // Debugging (env FREY_NEW_IMAGE_VALUE=<float>): new images cleared to that value instead
        // of zero, to show regions a frame reads without writing them (stale in a long run)
        static VALUE: std::sync::OnceLock<[f32; 4]> = std::sync::OnceLock::new();
        let value = *VALUE.get_or_init(|| {
            let text = std::env::var("FREY_NEW_IMAGE_VALUE").unwrap_or_default();
            let parts: Vec<f32> = text.split(',').filter_map(|v| v.parse().ok()).collect();
            match parts.len() {
                1 => [parts[0]; 4],
                4 => [parts[0], parts[1], parts[2], parts[3]],
                _ => [0.0; 4],
            }
        });
        self.rec.commands(move |device, command| {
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
                    &vk::ClearColorValue { float32: value },
                    &[crate::context::range(vk::ImageAspectFlags::COLOR)],
                )
            };
        });
    }

    /// Clears a newly allocated MSAA color attachment via dynamic rendering `LOAD_OP_CLEAR`
    /// (`vkCmdClearColorImage` is forbidden on multisampled images by the Vulkan spec).
    fn clear_new_msaa_image(
        &mut self,
        image: vk::Image,
        view: vk::ImageView,
        width: u32,
        height: u32,
    ) {
        self.end_pass(PassEnd::NewImageCleared);
        let rect = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D { width, height },
        };
        self.rec.commands(move |device, command| {
            image_barrier(
                device,
                command,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
            let attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0; 4] },
                })
                .store_op(vk::AttachmentStoreOp::STORE)];
            // SAFETY: fresh MSAA attachment in COLOR_ATTACHMENT_OPTIMAL layout
            unsafe {
                device.cmd_begin_rendering(
                    command,
                    &vk::RenderingInfo::default()
                        .render_area(rect)
                        .layer_count(1)
                        .color_attachments(&attachments),
                );
                device.cmd_end_rendering(command);
            }
        });
    }

    fn attachment_image(
        &self,
        pitch: u32,
        rows: u32,
        format: vk::Format,
        attachment: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        samples: u32,
    ) -> Result<Image, String> {
        let samples = samples.max(1);
        let mut usage =
            attachment | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        // MSAA attachments are resolved to single-sampled images (`msaa_*_resolved`) before
        // any shader reads them; keeping `SAMPLED` off MSAA attachments preserves UBWC.
        if !is_multisampled(samples) {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        self.context
            .image_msaa(
                pitch.max(1),
                rows,
                format,
                usage,
                aspect,
                vk::SampleCountFlags::from_raw(samples),
            )
            .map_err(|e| e.to_string())
    }

    fn color_target_image(&self, key: TargetKey, rows: u32) -> Result<Image, String> {
        let format = color_format(key.format).expect("checked by color_target_at");
        self.attachment_image(
            key.pitch,
            rows,
            format,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            vk::ImageAspectFlags::COLOR,
            key.samples,
        )
    }

    fn depth_target_image(&self, pitch: u32, samples: u32, rows: u32) -> Result<Image, String> {
        self.attachment_image(
            pitch,
            rows,
            DEPTH_FORMAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            DEPTH_STENCIL,
            samples,
        )
    }

    /// Clears a grown single-sampled depth image via `LOAD_OP_CLEAR` and leaves it in
    /// `TRANSFER_DST_OPTIMAL` so `copy_target_prefix` can copy the earlier top rows over it.
    fn clear_new_depth_image(&mut self, image: &Image, depth: f32, stencil: u32) {
        self.end_pass(PassEnd::NewImageCleared);
        let (handle, view, width, height) = (image.image, image.view, image.width, image.height);
        let rect = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D { width, height },
        };
        self.rec.commands(move |device, command| {
            image_barrier(
                device,
                command,
                handle,
                DEPTH_STENCIL,
                vk::ImageLayout::UNDEFINED,
                DEPTH_LAYOUT,
            );
            let attachment = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(DEPTH_LAYOUT)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue { depth, stencil },
                })
                .store_op(vk::AttachmentStoreOp::STORE);
            // SAFETY: fresh single-sampled depth image in DEPTH_LAYOUT.
            unsafe {
                device.cmd_begin_rendering(
                    command,
                    &vk::RenderingInfo::default()
                        .render_area(rect)
                        .layer_count(1)
                        .depth_attachment(&attachment)
                        .stencil_attachment(&attachment),
                );
                device.cmd_end_rendering(command);
            }
            image_barrier(
                device,
                command,
                handle,
                DEPTH_STENCIL,
                DEPTH_LAYOUT,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
        });
    }

    /// Copies `0..extent.height` of `src` into `dst` (already cleared in `TRANSFER_DST_OPTIMAL`).
    fn copy_target_prefix(
        &mut self,
        src: vk::Image,
        aspect: vk::ImageAspectFlags,
        from: vk::ImageLayout,
        extent: vk::Extent2D,
        dst: vk::Image,
    ) {
        self.rec.commands(move |device, command| {
            image_barrier(
                device,
                command,
                src,
                aspect,
                from,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            image_barrier(
                device,
                command,
                dst,
                aspect,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            let subresource = layers(aspect);
            let region = vk::ImageCopy::default()
                .src_subresource(subresource)
                .dst_subresource(subresource)
                .extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                });
            // SAFETY: `src` and `dst` are single-sampled in transfer layouts and `extent` fits both.
            unsafe {
                device.cmd_copy_image(
                    command,
                    src,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
        });
    }

    fn target(&mut self, key: TargetKey) -> Result<&mut Target, String> {
        self.target_rows(key, 1)
    }

    fn target_rows(&mut self, key: TargetKey, rows: u32) -> Result<&mut Target, String> {
        let samples = key.samples.max(1);
        let wanted = wanted_target_rows(rows, samples);
        if !self.targets.contains_key(&key) {
            let image = self.color_target_image(key, wanted)?;
            let layout = if samples > 1 {
                self.clear_new_msaa_image(image.image, image.view, image.width, image.height);
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            } else {
                self.clear_new_image(image.image);
                vk::ImageLayout::TRANSFER_DST_OPTIMAL
            };
            self.targets.insert(
                key,
                Target {
                    image,
                    layout,
                    attachment_store: attachment_sync::AttachmentStore::pending(samples > 1),
                    drawn_height: 0,
                    has_float10: false,
                    float_depth: false,
                },
            );
        } else if self.targets[&key].image.height < wanted {
            self.grow_color_target(key, wanted)?;
        }
        Ok(self.targets.get_mut(&key).expect("present"))
    }

    fn grow_color_target(&mut self, key: TargetKey, wanted: u32) -> Result<(), String> {
        let old = &self.targets[&key];
        if old.image.height >= wanted {
            return Ok(());
        }
        let (src, aspect, from) = (old.image.image, old.image.aspect, old.layout);
        let extent = vk::Extent2D {
            width: old.image.width,
            height: old.image.height,
        };
        let image = self.color_target_image(key, wanted)?;
        self.clear_new_image(image.image);
        self.copy_target_prefix(src, aspect, from, extent, image.image);
        for clear in &mut self.pending_clears {
            if clear.key == key
                && clear.rect.offset == vk::Offset2D::default()
                && clear.rect.extent.width >= extent.width
                && clear.rect.extent.height >= extent.height
                && clear.color == [0.0; 4]
            {
                clear.rect.extent.height = wanted;
            }
        }
        let entry = self.targets.get_mut(&key).expect("present");
        entry.layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        entry.attachment_store = attachment_sync::AttachmentStore::pending(false);
        let old_image = std::mem::replace(&mut entry.image, image);
        self.discard_image(old_image);
        self.previous_draw_textures = None;
        self.last_textures = None;
        self.target_grows[0] += 1;
        Ok(())
    }

    fn depth_rows(&mut self, key: DepthKey, rows: u32) -> Result<(), String> {
        let (pitch, samples) = (key.1, key.2.max(1));
        let key = (key.0, pitch, samples, key.3);
        let wanted = wanted_target_rows(rows, samples);
        if !self.depth_targets.contains_key(&key) {
            let (depth, stencil) = initial_depth_value();
            let image = self.depth_target_image(pitch, samples, wanted)?;
            self.depth_targets.insert(
                key,
                Target {
                    image,
                    layout: vk::ImageLayout::UNDEFINED,
                    attachment_store: Default::default(),
                    drawn_height: 0,
                    has_float10: false,
                    float_depth: false,
                },
            );
            self.pending_depth_clears.insert(
                0,
                PendingDepthClear {
                    key,
                    rect: vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent: vk::Extent2D {
                            width: pitch.max(1),
                            height: wanted,
                        },
                    },
                    depth,
                    stencil,
                    aspects: DEPTH_STENCIL,
                },
            );
        } else if self.depth_targets[&key].image.height < wanted {
            self.grow_depth_target(key, wanted)?;
        }
        Ok(())
    }

    fn grow_depth_target(&mut self, key: DepthKey, wanted: u32) -> Result<(), String> {
        if self.depth_targets[&key].image.height >= wanted {
            return Ok(());
        }
        self.end_pass(PassEnd::DepthLayout);
        let (_, pitch, samples, _) = key;
        let image = self.depth_target_image(pitch, samples, wanted)?;
        if let Some(views) = self.depth_views.remove(&key) {
            self.garbage.attachment_views.extend(views);
        }
        let old = &self.depth_targets[&key];
        let (src, aspect, from) = (old.image.image, old.image.aspect, old.layout);
        let extent = vk::Extent2D {
            width: old.image.width,
            height: old.image.height,
        };
        for clear in &mut self.pending_depth_clears {
            if clear.key == key
                && clear.rect.offset == vk::Offset2D::default()
                && clear.rect.extent.width >= extent.width
                && clear.rect.extent.height >= extent.height
            {
                clear.rect.extent.height = wanted;
            }
        }
        if from != vk::ImageLayout::UNDEFINED {
            let (depth, stencil) = initial_depth_value();
            self.clear_new_depth_image(&image, depth, stencil);
            self.copy_target_prefix(src, aspect, from, extent, image.image);
            let entry = self.depth_targets.get_mut(&key).expect("present");
            entry.layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            entry.attachment_store = Default::default();
            self.last_textures = None;
        }
        let old_image = std::mem::replace(
            &mut self.depth_targets.get_mut(&key).expect("present").image,
            image,
        );
        self.discard_image(old_image);
        self.target_grows[1] += 1;
        Ok(())
    }

    /// The depth buffer at RB_DEPTH_INFO's base for a target `pitch` wide with `samples`, in `layout`.
    fn depth_target(
        &mut self,
        bus: &mut dyn GpuBus,
        pitch: u32,
        samples: u32,
        layout: vk::ImageLayout,
    ) -> Result<vk::ImageView, String> {
        let key = Self::depth_key_now(bus, pitch, samples);
        // Whatever reads or writes it next sees the clears asked for before
        self.flush_depth_clears(Some(key))?;
        self.depth_target_with_pending_clears(bus, pitch, samples, layout)
    }

    /// `depth_target` without recording its pending clears first: for the draw pass that
    /// records them inside itself and for the clears' own passes
    fn depth_target_with_pending_clears(
        &mut self,
        bus: &mut dyn GpuBus,
        pitch: u32,
        samples: u32,
        layout: vk::ImageLayout,
    ) -> Result<vk::ImageView, String> {
        self.depth_layout_rows(Self::depth_key_now(bus, pitch, samples), 1, layout)
    }

    /// The depth buffer the registers name now (RB_DEPTH_INFO's base, RB_SURFACE_INFO's
    /// sample count), `pitch` wide in an image of `samples` hardware samples
    fn depth_key_now(bus: &mut dyn GpuBus, pitch: u32, samples: u32) -> DepthKey {
        let r = bus.registers();
        (
            r.get(reg::RB_DEPTH_INFO) & 0xFFF,
            pitch,
            samples.max(1),
            (r.get(reg::RB_SURFACE_INFO) >> 16) & 3,
        )
    }

    fn depth_layout_rows(
        &mut self,
        key: DepthKey,
        rows: u32,
        layout: vk::ImageLayout,
    ) -> Result<vk::ImageView, String> {
        let key = (key.0, key.1, key.2.max(1), key.3);
        self.depth_rows(key, rows)?;
        Ok(self.depth_layout(key, layout))
    }

    /// The existing depth target `key` put into `layout`; its view
    fn depth_layout(&mut self, key: DepthKey, layout: vk::ImageLayout) -> vk::ImageView {
        if self.depth_targets[&key].layout != layout {
            self.end_pass(PassEnd::DepthLayout);
        }
        let target = self.depth_targets.get_mut(&key).expect("made");
        if target.layout != layout {
            let from = target.layout;
            target.layout = layout;
            target.attachment_store.layout_changed();
            self.rec
                .barrier(target.image.image, DEPTH_STENCIL, from, layout);
        }
        target.image.view
    }

    fn transition(&mut self, key: TargetKey, layout: vk::ImageLayout) -> Result<(), String> {
        self.transition_rows(key, 1, layout)
    }

    fn transition_rows(
        &mut self,
        key: TargetKey,
        rows: u32,
        layout: vk::ImageLayout,
    ) -> Result<(), String> {
        if layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
            self.flush_clears(Some(key))?;
        }
        if self.target_rows(key, rows)?.layout != layout {
            self.end_pass(PassEnd::TargetLayout);
        }
        let target = self.target_rows(key, rows)?;
        // A whole transfer clear can follow the storage initialization in the same layout.
        // The second write still needs its own dependency.
        if target.layout != layout || layout == vk::ImageLayout::TRANSFER_DST_OPTIMAL {
            let from = target.layout;
            target.layout = layout;
            target.attachment_store.layout_changed();
            let (image, aspect) = (target.image.image, target.image.aspect);
            self.rec.barrier(image, aspect, from, layout);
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
                // Debugging (env FREY_LOG_SUSPICIOUS_VERTICES=1): where the buffer is and the
                // words of the vertices around the first bad one (stderr)
                if env_once!("FREY_LOG_SUSPICIOUS_VERTICES").is_some() {
                    let base = reg::FETCH_CONSTANTS + 2 * constant;
                    let (first, second) =
                        (bus.registers().get(base), bus.registers().get(base + 1));
                    eprintln!(
                        "{note}: buffer {:08X}, {} words, fetch words {first:08X} {second:08X}",
                        first & !3,
                        (second >> 2) & 0xFF_FFFF
                    );
                    for near in vertex.saturating_sub(2)..(vertex + 3).min(count) {
                        let at = (near * stride) as usize;
                        let row: Vec<String> = words
                            .get(at..at + stride as usize)
                            .unwrap_or(&[])
                            .iter()
                            .map(|w| format!("{w:08X}"))
                            .collect();
                        eprintln!("  vertex {near}: {}", row.join(" "));
                    }
                }
                break;
            }
        }
        Ok(())
    }

    /// Views of the depth target `key`'s depth and of its stencil, made once.
    /// For MSAA depth targets (`key.2 > 1`), views are created on its single-sampled resolve image.
    fn depth_views(&mut self, key: DepthKey) -> Result<[vk::ImageView; 2], String> {
        if let Some(&views) = self.depth_views.get(&key) {
            return Ok(views);
        }
        let image = if key.2 > 1 {
            self.msaa_depth_resolved[&key].image.image
        } else {
            self.depth_targets[&key].image.image
        };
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
        let views = [
            view(vk::ImageAspectFlags::DEPTH)?,
            view(vk::ImageAspectFlags::STENCIL)?,
        ];
        self.depth_views.insert(key, views);
        Ok(views)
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
        let words = unsafe {
            std::slice::from_raw_parts(mapped as *const u32, (self.trace_buffer.size / 4) as usize)
        };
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
            let values: Vec<String> = record[2..]
                .iter()
                .map(|&bits| format!("{:.6}", f32::from_bits(bits)))
                .collect();
            eprintln!("  {address:02x} {name} = {}", values.join(" "));
        }
    }

    /// The view a texture reads a resolve output through: `srgb_view` when its channels are
    /// gamma (`gamma`), so they decode to linear. Either way the report says what was done: the
    /// sRGB curve stands in for the Xenos piecewise gamma curve, and an output without an sRGB
    /// view is read undecoded
    fn gamma_view(&mut self, views: Views, gamma: bool) -> SampledView {
        if !gamma {
            return views.view;
        }
        match views.srgb_view {
            Some(srgb) => {
                self.ignored_note(
                    "resolve output sampled with GAMMA_RGB: decoded by the sRGB curve (the Xenos piecewise gamma curve approximated)",
                );
                srgb
            }
            None => {
                self.ignored_note(
                    "resolve output sampled with GAMMA_RGB: read undecoded (no sRGB view of its format)",
                );
                views.view
            }
        }
    }

    fn ignored_note(&mut self, what: &str) {
        if let Some(count) = self.ignored_fetch.get_mut(what) {
            *count += 1;
        } else {
            self.ignored_fetch.insert(what.to_string(), 1);
        }
    }

    fn note_empty_scissor(
        &mut self,
        r: &frey_gpu::registers::Registers,
        draw: &Draw,
        exporting: bool,
    ) {
        let note = format!(
            "draw with an empty scissor skipped{}: vs {:08x}{} ps {:08x} tl {:08X} br {:08X} window {:08X} surface {:08X}",
            if self.counting_samples { " while samples are counted" } else { "" },
            draw.vertex_hash >> 32,
            if exporting { " (memory export)" } else { "" },
            draw.pixel_hash >> 32,
            r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
            r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
            r.get(reg::PA_SC_WINDOW_OFFSET),
            r.get(reg::RB_SURFACE_INFO),
        );
        self.ignored_note(&note);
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
        let rows_per_tile = if msaa == 0 {
            EDRAM_TILE_SAMPLES_TALL
        } else {
            EDRAM_TILE_SAMPLES_TALL / 2
        };
        let depth_enabled = r.get(reg::RB_DEPTHCONTROL) & 6 != 0;
        // Surfaces of the pass and the depth: at most MAX_TARGETS + 1, on the stack (a vector a
        // draw was an allocation on every draw)
        let mut bases = [(0u32, 0u32); MAX_TARGETS + 1];
        let mut count = 0;
        for target in bound.iter().flatten() {
            // 16:16:16:16, its float form and 32:32 float take 64 bits a sample
            let bits = if crate::xenos_formats::is_64bit_color_format(target.format) {
                64
            } else {
                32
            };
            bases[count] = (target.base, bits);
            count += 1;
        }
        if depth_enabled {
            bases[count] = (depth_base, 32);
            count += 1;
        }
        let bases = &bases[..count];
        let mut rows = TARGET_HEIGHT;
        for &(base, bits) in bases {
            let next = bases
                .iter()
                .map(|&(b, _)| b)
                .filter(|&b| b > base)
                .min()
                .unwrap_or(EDRAM_TILES);
            let tile_width = EDRAM_TILE_SAMPLES_WIDE * 32 / bits / if msaa == 2 { 2 } else { 1 };
            let tiles_per_row = pitch.div_ceil(tile_width).max(1);
            rows = rows.min((next - base) / tiles_per_row * rows_per_tile * scale);
        }
        rows.clamp(1, TARGET_HEIGHT)
    }

    /// The depth offset of polygon offset (PA_SU_SC_MODE_CNTL POLY_OFFSET_FRONT/BACK_ENABLE,
    /// PA_SU_POLY_OFFSET_FRONT/BACK_OFFSET, a2xx rnndb; the title sets it, e.g. 0.0001 on Fable
    /// II's occlusion boxes and points).
    /// Returns `(constant_depth_offset, slope_scale)`. The constant offset is in D3D9 depth
    /// units (added in the vertex shader), while `PA_SU_POLY_OFFSET_*_SCALE` is stored in 1/16
    /// subpixel units (16x D3D9 `SLOPESCALEDEPTHBIAS`) and divided by 16 before being passed
    /// to Vulkan's dynamic `vkCmdSetDepthBias` (`depthBiasSlopeFactor`).
    fn polygon_offset(&mut self, bus: &mut dyn GpuBus) -> (f32, f32) {
        let r = bus.registers();
        let mode = r.get(reg::PA_SU_SC_MODE_CNTL);
        let (front, back) = (
            mode & POLY_OFFSET_FRONT_ENABLE != 0,
            mode & POLY_OFFSET_BACK_ENABLE != 0,
        );
        let (scale, offset) = match (front, back) {
            (true, _) => (
                r.get(reg::PA_SU_POLY_OFFSET_FRONT_SCALE),
                r.get(reg::PA_SU_POLY_OFFSET_FRONT_OFFSET),
            ),
            (false, true) => (
                r.get(reg::PA_SU_POLY_OFFSET_BACK_SCALE),
                r.get(reg::PA_SU_POLY_OFFSET_BACK_OFFSET),
            ),
            (false, false) => return (0.0, 0.0),
        };
        let back_differs = front
            && back
            && (
                r.get(reg::PA_SU_POLY_OFFSET_BACK_OFFSET),
                r.get(reg::PA_SU_POLY_OFFSET_BACK_SCALE),
            ) != (offset, scale);
        if back_differs {
            self.ignored_note("polygon offset: back faces take the front offset");
        }
        // Debugging (env FREY_POLY_OFFSET_SCALE=<x>): offsets x times larger (units test)
        static FACTOR: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let factor = *FACTOR.get_or_init(|| {
            std::env::var("FREY_POLY_OFFSET_SCALE")
                .ok()
                .and_then(|t| t.parse().ok())
                .unwrap_or(1.0)
        });
        (
            f32::from_bits(offset) * factor,
            (f32::from_bits(scale) / 16.0) * factor,
        )
    }

    /// The surface a depth-only draw (`MODE_DEPTH_ONLY`) covers: its depth place with the pitch
    /// and samples of RB_SURFACE_INFO. It has no colour target, so the format is not used
    fn depth_surface(&self, bus: &mut dyn GpuBus) -> TargetKey {
        let r = bus.registers();
        let surface = r.get(reg::RB_SURFACE_INFO);
        TargetKey {
            base: r.get(reg::RB_DEPTH_INFO) & 0xFFF,
            format: 0,
            pitch: surface & 0x3FFF,
            samples: self.context.device.sample_count((surface >> 16) & 3),
            msaa: (surface >> 16) & 3,
        }
    }

    /// Whether the open pass has the targets and depth base `key` and the depth image
    /// `depth_key` (two passes without colour targets differ only by it)
    fn open_pass_is(
        &self,
        key: ([Option<TargetKey>; MAX_TARGETS], u32),
        depth_key: DepthKey,
    ) -> bool {
        self.pass == Some(key) && self.pass_depth == depth_key
    }

    fn surface_samples(&self, bus: &mut dyn GpuBus) -> u32 {
        let msaa = (bus.registers().get(reg::RB_SURFACE_INFO) >> 16) & 3;
        self.context.device.sample_count(msaa)
    }

    fn color_target(&self, bus: &mut dyn GpuBus) -> Result<TargetKey, String> {
        self.color_target_at(bus, 0)
    }

    /// Render target `index` (0-3)
    fn color_target_at(&self, bus: &mut dyn GpuBus, index: usize) -> Result<TargetKey, String> {
        let info = bus.registers().get(reg::COLOR_INFO_REGISTERS[index]);
        let format = (info >> 16) & 0xF;
        if color_format(format).is_none() {
            return Err(format!("render target format {format}"));
        }
        let surface = bus.registers().get(reg::RB_SURFACE_INFO);
        let pitch = surface & 0x3FFF;
        let samples = self.context.device.sample_count((surface >> 16) & 3);
        Ok(TargetKey {
            base: info & 0xFFF,
            format: format_class(format),
            pitch,
            samples,
            msaa: (surface >> 16) & 3,
        })
    }

    /// Resolves `rect` of an MSAA color target (`key.samples > 1`) into a cached single-sampled
    /// image via `vkCmdResolveImage`, leaving the resolved image in `SHADER_READ_ONLY_OPTIMAL`.
    fn resolve_msaa_color(
        &mut self,
        key: TargetKey,
        rect: vk::Rect2D,
    ) -> Result<vk::ImageView, String> {
        self.transition(key, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let src_image = self.targets[&key].image.image;
        let (width, height, format) = {
            let img = &self.targets[&key].image;
            (img.width, img.height, img.format)
        };
        if !self.msaa_color_resolved.contains_key(&key) {
            let image = self
                .context
                .image(
                    width,
                    height,
                    format,
                    vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
                    vk::ImageAspectFlags::COLOR,
                )
                .map_err(|e| e.to_string())?;
            self.msaa_color_resolved.insert(
                key,
                Target {
                    image,
                    layout: vk::ImageLayout::UNDEFINED,
                    attachment_store: Default::default(),
                    drawn_height: 0,
                    has_float10: false,
                    float_depth: false,
                },
            );
        }
        let dst = self.msaa_color_resolved.get_mut(&key).expect("inserted");
        let old_layout = dst.layout;
        dst.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let (dst_image, dst_view) = (dst.image.image, dst.image.view);
        let region = vk::ImageResolve::default()
            .src_subresource(layers(vk::ImageAspectFlags::COLOR))
            .src_offset(vk::Offset3D {
                x: rect.offset.x,
                y: rect.offset.y,
                z: 0,
            })
            .dst_subresource(layers(vk::ImageAspectFlags::COLOR))
            .dst_offset(vk::Offset3D {
                x: rect.offset.x,
                y: rect.offset.y,
                z: 0,
            })
            .extent(vk::Extent3D {
                width: rect.extent.width,
                height: rect.extent.height,
                depth: 1,
            });
        self.rec.commands(move |device, command| {
            image_barrier(
                device,
                command,
                dst_image,
                vk::ImageAspectFlags::COLOR,
                old_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            // SAFETY: src is MSAA in TRANSFER_SRC, dst is TYPE_1 in TRANSFER_DST, identical format
            unsafe {
                device.cmd_resolve_image(
                    command,
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            image_barrier(
                device,
                command,
                dst_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        });
        Ok(dst_view)
    }

    /// Resolves `rect` of an MSAA depth/stencil target (`key.2 > 1`) into a cached single-sampled
    /// `DEPTH_FORMAT` image using dynamic rendering `SAMPLE_ZERO` resolve, transitioning the
    /// resolved image to `final_layout`.
    fn resolve_msaa_depth(
        &mut self,
        key: DepthKey,
        rect: vk::Rect2D,
        final_layout: vk::ImageLayout,
    ) -> Result<(), String> {
        self.flush_depth_clears(Some(key))?;
        let (width, height) = {
            let img = &self.depth_targets[&key].image;
            (img.width, img.height)
        };
        if !self.msaa_depth_resolved.contains_key(&key) {
            let image = self
                .context
                .image(
                    width,
                    height,
                    DEPTH_FORMAT,
                    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::SAMPLED,
                    DEPTH_STENCIL,
                )
                .map_err(|e| e.to_string())?;
            self.msaa_depth_resolved.insert(
                key,
                Target {
                    image,
                    layout: vk::ImageLayout::UNDEFINED,
                    attachment_store: Default::default(),
                    drawn_height: 0,
                    has_float10: false,
                    float_depth: false,
                },
            );
        }
        let previous_layout = self.depth_targets[&key].layout;
        if previous_layout != DEPTH_LAYOUT {
            self.end_pass(PassEnd::DepthLayout);
        }
        let source = self.depth_targets.get_mut(&key).expect("made");
        if previous_layout != DEPTH_LAYOUT {
            source.layout = DEPTH_LAYOUT;
            source.attachment_store.layout_changed();
        }
        let src_view = source.image.view;
        let src_access = attachment_sync::DepthResolveSource {
            image: source.image.image,
            previous_layout,
            store: source.rendering_access(true),
        };
        let dst = self.msaa_depth_resolved.get_mut(&key).expect("inserted");
        let old_layout = dst.layout;
        dst.layout = final_layout;
        let (dst_image, dst_view) = (dst.image.image, dst.image.view);
        self.rec.commands(move |device, command| {
            attachment_sync::begin_depth_resolve(
                device, command, src_access, dst_image, old_layout,
            );
            let attachment = vk::RenderingAttachmentInfo::default()
                .image_view(src_view)
                .image_layout(DEPTH_LAYOUT)
                .resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
                .resolve_image_view(dst_view)
                .resolve_image_layout(DEPTH_LAYOUT)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            // SAFETY: dynamic rendering depth/stencil resolve with mandatory SAMPLE_ZERO mode
            unsafe {
                device.cmd_begin_rendering(
                    command,
                    &vk::RenderingInfo::default()
                        .render_area(rect)
                        .layer_count(1)
                        .depth_attachment(&attachment)
                        .stencil_attachment(&attachment),
                );
                device.cmd_end_rendering(command);
            }
            attachment_sync::end_depth_resolve(device, command, dst_image, final_layout);
        });
        Ok(())
    }

    /// FREY_LOG_SAMPLES in its frame window
    fn logging_samples(&self) -> bool {
        debug().log_samples
            && debug()
                .log_samples_frames
                .is_none_or(|(first, last)| (first..=last).contains(&self.frames))
    }

    /// The pipeline for `key`: made, or being made on the pipeline threads (`pipeline_pool`;
    /// the recording thread waits for it at the draw that uses it)
    fn pipeline(
        &mut self,
        key: PipelineKey,
        topology: vk::PrimitiveTopology,
    ) -> Result<crate::pipeline_pool::PipelineRef, String> {
        use crate::pipeline_pool::PipelineRef;
        match self.pipelines.get(&key) {
            Some(PipelineRef::Ready(pipeline)) => return Ok(PipelineRef::Ready(*pipeline)),
            Some(PipelineRef::Pending(pending)) => match pending.try_get() {
                None => return Ok(PipelineRef::Pending(pending.clone())),
                Some(Ok(pipeline)) => {
                    self.pipelines.insert(key, PipelineRef::Ready(pipeline));
                    return Ok(PipelineRef::Ready(pipeline));
                }
                // Failed: asked for again by the next draw, as a failed creation was before;
                // a shader whose module could not be made fails as a shader from now on
                // (`shader`), not one pipeline job a draw
                Some(Err(reason)) => {
                    self.pipelines.remove(&key);
                    for shader in [key.vertex, key.pixel] {
                        let failed = self.shaders.get(&shader).and_then(|entry| {
                            entry.as_ref().ok()?.module.error().map(str::to_string)
                        });
                        if let Some(failed) = failed {
                            self.shaders.insert(shader, Err(failed));
                        }
                    }
                    return Err(reason);
                }
            },
            None => {}
        }
        // A new variant of a shader pair: which key fields differ from its first pipeline
        // (report: state that makes the driver compile the pair again)
        match self.pipeline_pair_first.get(&(key.vertex, key.pixel)) {
            None => {
                self.pipeline_pair_first
                    .insert((key.vertex, key.pixel), key);
            }
            Some(first) => {
                let first = *first;
                let differs = [
                    ("blend", first.blend != key.blend),
                    ("color mask", first.color_mask != key.color_mask),
                    (
                        "alpha to coverage",
                        first.alpha_to_coverage != key.alpha_to_coverage,
                    ),
                    ("targets", first.targets != key.targets),
                    ("formats", first.formats != key.formats),
                    ("clip", first.clip_disabled != key.clip_disabled),
                    ("topology", first.topology != key.topology),
                    ("cull", first.cull != key.cull),
                    ("depth", first.depth != key.depth),
                ];
                for (name, changed) in differs {
                    if changed {
                        *self.pipeline_variant_fields.entry(name).or_default() += 1;
                    }
                }
            }
        }
        let module = |key: u64| {
            self.shaders[&key]
                .as_ref()
                .map(|shader| shader.module.clone())
                .map_err(Clone::clone)
        };
        let (vertex, pixel) = (module(key.vertex)?, module(key.pixel)?);
        let fmt_words = |m: &crate::shader_module::LazyShaderModule| {
            m.spirv_words()
                .map_or_else(|| "?".to_string(), |n| n.to_string())
        };
        let (vertex_words, pixel_words) = (fmt_words(&vertex), fmt_words(&pixel));
        let (device, cache, layout) = (
            self.context.vk().clone(),
            self.pipeline_cache.cache,
            self.pipeline_layout,
        );
        let depth_clamp = self.context.device.depth_clamp;
        let eds3 = self.context.device.eds3;
        let mut describe = format!(
            "{vertex_words}/{pixel_words} words {:016x}/{:016x}",
            key.vertex, key.pixel
        );
        if frey_gpu::renderer::pipeline_trace_enabled() {
            use std::fmt::Write as _;
            let _ = write!(
                describe,
                " targets={} slots={} formats={:?} samples={} blend={:08x?} color_mask={:04x} a2c={} topology={:?} cull={:x} depth={:08x} clip_disabled={}",
                key.targets,
                eds3.color_slots(key.targets),
                key.formats,
                key.samples,
                key.blend,
                key.color_mask,
                key.alpha_to_coverage,
                vk::PrimitiveTopology::from_raw(key.topology),
                key.cull,
                key.depth,
                key.clip_disabled,
            );
        }
        // Tessellated patches (`crate::tessellation`): linked with a pre-rasterization part
        // holding the fixed stages, else compiled whole with them
        let tessellated = self.shaders[&key.vertex]
            .as_ref()
            .is_ok_and(|shader| shader.translated.tessellated);
        if let Some(patch_stages) = self
            .patch_stages
            .filter(|_| tessellated && self.libraries.is_none())
        {
            let make = move || {
                let v = vertex.get_or_build()?.module;
                let p = pixel.get_or_build()?.module;
                build_pipeline_from(
                    &device,
                    cache,
                    layout,
                    key,
                    topology,
                    v,
                    p,
                    depth_clamp,
                    eds3,
                    vk::PipelineCreateFlags::empty(),
                    vk::Pipeline::null(),
                    None,
                    Some(patch_stages),
                )
            };
            let pending = self
                .pipeline_pool
                .make(make, format!("tessellated {describe}"));
            self.pipelines
                .insert(key, PipelineRef::Pending(pending.clone()));
            return Ok(PipelineRef::Pending(pending));
        }
        // Linked from the shaders' parts with pipeline libraries, else compiled whole
        let pending = match &self.libraries {
            Some(libraries) => libraries.link_async(
                &self.pipeline_pool,
                key,
                topology,
                vertex,
                pixel,
                tessellated,
                format!("link {describe}"),
            ),
            None => {
                let make = move || {
                    let v = vertex.get_or_build()?.module;
                    let p = pixel.get_or_build()?.module;
                    build_pipeline(
                        &device,
                        cache,
                        layout,
                        key,
                        topology,
                        v,
                        p,
                        depth_clamp,
                        eds3,
                    )
                };
                self.pipeline_pool.make(make, describe)
            }
        };
        if let Some(Ok(pipeline)) = pending.try_get() {
            self.pipelines.insert(key, PipelineRef::Ready(pipeline));
            return Ok(PipelineRef::Ready(pipeline));
        }
        self.pipelines
            .insert(key, PipelineRef::Pending(pending.clone()));
        Ok(PipelineRef::Pending(pending))
    }

    /// The vertex indices of a draw as a triangle/line/point list for Vulkan.
    /// The draw's vertex indices into `source` (`words`: scratch), both reused from draw to
    /// draw so no index list is allocated; the topology to draw them with.
    /// Writes the final index list and returns its topology and largest emitted index
    /// (`crate::geometry::indices`).
    fn indices(
        bus: &mut dyn GpuBus,
        draw: &Draw,
        words: &mut Vec<u32>,
        source: &mut Vec<u32>,
    ) -> Result<(vk::PrimitiveTopology, Option<u32>), String> {
        let d = debug();
        crate::geometry::indices(
            bus,
            draw,
            words,
            source,
            crate::geometry::IndexDebug {
                log_draw_state: d.log_draw_state,
                log_patches: d.log_patches.as_deref(),
                patch: d.patch,
                log_unknown_primitives: d.log_unknown_primitives,
            },
        )
    }

    /// The draw's index list ready for drawing (`PreparedList`): its topology, the highest and
    /// the lowest vertex index, and its range in the index cache when it is kept there. Otherwise the list is in
    /// `source` (`indices`). Index buffers in guest memory are kept
    /// (`index_cache`) unless the draw changes its vertices (rectangles, patches), exports
    /// memory or is being dumped.
    fn prepared_indices(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        exporting: bool,
        tessellated: bool,
        words: &mut Vec<u32>,
        source: &mut Vec<u32>,
    ) -> Result<PreparedList, String> {
        use primitive::*;
        // Auto indices (0..count, no buffer) are kept too: their list depends on the count,
        // primitive, offset and restart index only (never rewritten). Made and copied for
        // every such draw, they were part of the 40 % of Fable II's draws that missed the cache
        let auto = draw.source_select() == SOURCE_AUTO;
        let kept = (draw.source_select() == SOURCE_DMA
            || (auto && AUTO_INDEX_LISTS.with(|on| *on)))
            && draw.count() > 0
            && !exporting
            && draw.primitive() != RECTANGLE_LIST
            && (draw.primitive() != QUAD_PATCH
                || (debug().patch.is_none() && debug().log_patches.is_none()))
            && debug().dump_draw.is_none()
            && !debug().log_draw_state;
        // A quad patch list is a grid per patch, shaped by the tessellation mode and levels:
        // kept under them (each list was made again for every draw, 1.3-1.6 ms of Fable II's
        // GPU thread a frame for 700 small patch draws)
        let tessellation = if draw.primitive() == QUAD_PATCH {
            let r = bus.registers();
            [
                r.get(reg::VGT_HOS_CNTL) & TESS_MODE_MASK,
                r.get(reg::VGT_HOS_MIN_TESS_LEVEL),
                r.get(reg::VGT_HOS_MAX_TESS_LEVEL),
            ]
        } else {
            [0; 3]
        };
        if tessellated || (kept && draw.primitive() == QUAD_PATCH) {
            return self.prepared_patch_list(bus, draw, words, source, tessellation, tessellated);
        }
        if !kept {
            self.index_lists_unkept[(draw.source_select() & 3) as usize] += 1;
            let (topology, maximum) = Self::indices(bus, draw, words, source)?;
            return Ok(PreparedList::unkept(topology, maximum, source));
        }
        if auto {
            let restart = bus.registers().get(reg::PA_SU_SC_MODE_CNTL) & MULTI_PRIM_IB_ENABLE != 0
                && matches!(draw.primitive(), TRIANGLE_STRIP | TRIANGLE_FAN | LINE_STRIP);
            let key = index_cache::Key {
                // No guest address is u32::MAX: apart from every buffer's key
                base: u32::MAX,
                count: draw.count(),
                state: index_cache::Key::state(false, 0, draw.primitive()),
                offset: bus.registers().get(reg::VGT_INDX_OFFSET),
                reset: restart.then(|| bus.registers().get(reg::VGT_MULTI_PRIM_IB_RESET_INDEX)),
                tessellation,
                grid: 0,
            };
            if let Some(entry) = self.index_cache.lookup(key, 0, self.submissions) {
                source.clear();
                self.auto_lists_reused += 1;
                return Ok(PreparedList::kept(entry));
            }
            let (topology, maximum) = Self::indices(bus, draw, words, source)?;
            let range = self.keep_index_list(key, 0, None, topology, maximum, source);
            return Ok(PreparedList::new(topology, maximum, source, range));
        }
        // The bytes `indices` reads: whole words from the word boundary
        let size = if draw.index_32() { 4 } else { 2 };
        let base = draw.payload.first().copied().unwrap_or(0) & !(size - 1);
        let swap = draw.payload.get(1).copied().unwrap_or(0) >> 30;
        let (start, bytes) = (
            base & !3,
            ((base & 3) + draw.count() * size).next_multiple_of(4),
        );
        let restart = bus.registers().get(reg::PA_SU_SC_MODE_CNTL) & MULTI_PRIM_IB_ENABLE != 0
            && matches!(draw.primitive(), TRIANGLE_STRIP | TRIANGLE_FAN | LINE_STRIP);
        let key = index_cache::Key {
            base,
            count: draw.count(),
            state: index_cache::Key::state(draw.index_32(), swap, draw.primitive()),
            offset: bus.registers().get(reg::VGT_INDX_OFFSET),
            reset: restart.then(|| bus.registers().get(reg::VGT_MULTI_PRIM_IB_RESET_INDEX)),
            tessellation,
            grid: 0,
        };
        // A checked epoch can reuse the list without querying the byte range.
        let epoch = bus.gpu_epoch();
        let check_epoch = epoch.is_some_and(|_| INDEX_EPOCH_CHECK.with(|on| *on));
        let version = match self
            .index_cache
            .find(key, epoch, check_epoch, self.submissions, || {
                bus.range_version(start, bytes)
            }) {
            index_cache::Found::Hit(entry) => {
                source.clear();
                return Ok(PreparedList::kept(entry));
            }
            index_cache::Found::Unkept => {
                let (topology, maximum) = Self::indices(bus, draw, words, source)?;
                return Ok(PreparedList::unkept(topology, maximum, source));
            }
            index_cache::Found::Miss(version) => version,
        };
        // The version, then the watch, then the read (`version_then_watch`)
        let version = bus.range_version(start, bytes).unwrap_or(version);
        let began = crate::frame_costs::now_nanos();
        bus.watch_as(frey_gpu::bus::Watched::Indices, start, bytes);
        WATCH_NANOS[0].fetch_add(
            crate::frame_costs::now_nanos().saturating_sub(began),
            std::sync::atomic::Ordering::Relaxed,
        );
        let (topology, maximum) = Self::indices(bus, draw, words, source)?;
        let range = self.keep_index_list(key, version, epoch, topology, maximum, source);
        Ok(PreparedList::new(topology, maximum, source, range))
    }

    /// A quad patch draw's list from guest memory, kept by its grid: the list depends only on
    /// each patch's number and segments (`geometry::patch_cells`), so the few raw values are
    /// read for every draw and the grid is made only for a new shape. Fable II's adaptive
    /// terrain factors come from memory exports written every frame, yet round to the same
    /// segments: made for every draw, their grids were ~1 ms of the GPU thread a frame
    fn prepared_patch_list(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        words: &mut Vec<u32>,
        source: &mut Vec<u32>,
        tessellation: [u32; 3],
        tessellated: bool,
    ) -> Result<PreparedList, String> {
        crate::geometry::read_indices(bus, draw, words, source)?;
        let offset = bus.registers().get(reg::VGT_INDX_OFFSET);
        // Adaptive draws' values are edge factors: no offset (`geometry::indices`)
        if tessellation[0] != TESS_MODE_ADAPTIVE && offset != 0 {
            for index in source.iter_mut() {
                *index = index.wrapping_add(offset);
            }
        }
        let template = match source.as_slice() {
            &[patch] if !tessellated && tessellation[0] != TESS_MODE_ADAPTIVE => {
                let level = f32::from_bits(bus.registers().get(reg::VGT_HOS_MAX_TESS_LEVEL));
                let segments = crate::geometry::patch_segments(level);
                crate::geometry::patch_grid_vertex_offset(patch, segments)
                    .map(|(offset, maximum)| (patch, segments, offset, maximum))
            }
            _ => None,
        };
        if let Some((patch, segments, vertex_offset, maximum)) = template {
            let range = self.index_cache.quad_grid_template(
                segments,
                vertex_offset,
                self.submissions,
                self.retired,
                |offset| {
                    let mapped = self.index_cache_buffer.mapped.expect("mapped");
                    // SAFETY: the allocation has three words per square. Each write is
                    // six halfwords, at a word-aligned offset and outside all live allocations.
                    unsafe {
                        let out = mapped.cast::<u32>().add(offset as usize).cast::<[u16; 6]>();
                        for (position, cell) in
                            crate::geometry::quad_grid_template(segments).enumerate()
                        {
                            out.add(position).write(cell);
                        }
                    }
                },
            );
            if range.is_some() {
                source.clear();
            } else {
                crate::geometry::patch_grid(&[(patch, segments)], true, source);
            }
            let topology = vk::PrimitiveTopology::TRIANGLE_LIST;
            return Ok(PreparedList::new(topology, Some(maximum), source, range));
        }
        let cells = crate::geometry::patch_cells(bus, source);
        // FNV-1a over the cells
        let grid = cells
            .iter()
            .fold(0xCBF2_9CE4_8422_2325u64, |hash, &(p, segments)| {
                let hash = (hash ^ u64::from(p)).wrapping_mul(0x0100_0000_01B3);
                (hash ^ u64::from(segments)).wrapping_mul(0x0100_0000_01B3)
            });
        let key = index_cache::Key {
            base: u32::MAX,
            count: draw.count(),
            // Hardware tessellated lists (one cell a patch) apart from grids
            state: index_cache::Key::state(false, 0, primitive::QUAD_PATCH)
                | (tessellated as u32) << 31,
            offset: 0,
            reset: None,
            tessellation,
            grid,
        };
        if let Some(entry) = self.index_cache.lookup(key, 0, self.submissions) {
            source.clear();
            return Ok(PreparedList::kept(entry));
        }
        // Tessellated: a cell a patch for the tessellator (`crate::tessellation`); else the
        // grid's triangles
        let topology = if tessellated {
            source.clear();
            source.extend(
                cells
                    .iter()
                    .map(|&(patch, segments)| crate::tessellation::cell(patch, segments)),
            );
            vk::PrimitiveTopology::PATCH_LIST
        } else {
            crate::geometry::patch_grid(&cells, true, source);
            vk::PrimitiveTopology::TRIANGLE_LIST
        };
        let maximum = source.iter().copied().max();
        let range = self.keep_index_list(key, 0, None, topology, maximum, source);
        Ok(PreparedList::new(topology, maximum, source, range))
    }

    /// `source` copied into the index cache under `key` at `version`: its range, or
    /// None (empty, or no room)
    fn keep_index_list(
        &mut self,
        key: index_cache::Key,
        version: u32,
        checked: Option<u64>,
        topology: vk::PrimitiveTopology,
        maximum: Option<u32>,
        source: &[u32],
    ) -> Option<index_cache::Range> {
        if source.is_empty() {
            return None;
        }
        let words = source.len() as u32;
        let offset = self.index_cache.place(key, words, self.retired)?;
        // SAFETY: the place lies inside the mapped cache buffer; no submission reads it (new
        // places only)
        let out = unsafe {
            std::slice::from_raw_parts_mut(
                self.index_cache_buffer
                    .mapped
                    .expect("mapped")
                    .cast::<u32>()
                    .add(offset as usize),
                words as usize,
            )
        };
        out.copy_from_slice(source);
        let data = index_cache::Prepared {
            topology,
            maximum,
            minimum: lowest_index(source),
            checked,
            packed_count: None,
        };
        let last_used = self.submissions;
        self.index_cache.insert(
            key,
            vertex_cache::Entry {
                offset,
                words,
                version,
                last_used,
                data,
            },
        );
        Some(data.range(offset, words))
    }

    /// Rectangle list expansion (`crate::geometry::expand_rectangles`).
    fn expand_rectangles(
        indices: &[u32],
        data: &mut [Vec<u32>],
        strides: &[u32],
        position: Option<(usize, u32)>,
        position_format: u32,
        position_signed: bool,
    ) -> Result<Vec<u32>, String> {
        crate::geometry::expand_rectangles(
            indices,
            data,
            strides,
            position,
            position_format,
            position_signed,
        )
    }

    fn draw_scissor(r: &frey_gpu::registers::Registers, pitch: u32, scale: u32) -> vk::Rect2D {
        let (tl, br) = (
            r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
            r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
        );
        // The window scissor moves with the window offset unless TL bit 31 disables it
        let (wx, wy) = if tl & SCISSOR_WINDOW_OFFSET_DISABLE == 0 {
            window_offset(r.get(reg::PA_SC_WINDOW_OFFSET))
        } else {
            (0, 0)
        };
        let shift = |v: u32, by: i32| (v as i32 + by).max(0) as u32;
        let (mut x0, mut y0) = (
            shift(tl & 0x7FFF, wx) * scale,
            shift((tl >> 16) & 0x7FFF, wy) * scale,
        );
        let (mut x1, mut y1) = (
            shift(br & 0x7FFF, wx) * scale,
            shift((br >> 16) & 0x7FFF, wy) * scale,
        );
        // Xenos always intersects window scissor with screen scissor (in EDRAM coordinates,
        // without PA_SC_WINDOW_OFFSET). D3D9 often leaves PA_SC_WINDOW_SCISSOR_BR wide open
        // (0x7FFF -> TARGET_HEIGHT = 2048) while setting PA_SC_SCREEN_SCISSOR_BR to the real
        // render target dimensions.
        let (screen_tl, screen_br) = (
            r.get(reg::PA_SC_SCREEN_SCISSOR_TL),
            r.get(reg::PA_SC_SCREEN_SCISSOR_BR),
        );
        if screen_br != 0 {
            x0 = x0.max((screen_tl & 0x7FFF) * scale);
            y0 = y0.max(((screen_tl >> 16) & 0x7FFF) * scale);
            x1 = x1.min((screen_br & 0x7FFF) * scale);
            y1 = y1.min(((screen_br >> 16) & 0x7FFF) * scale);
        }
        let (x1, y1) = (x1.min(pitch), y1.min(TARGET_HEIGHT));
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
        hardware_samples: u32,
    ) -> ([f32; 8], vk::Viewport, [f32; 8], u32) {
        let folded = Self::folded_transform(bus, width / scale, height / scale, hardware_samples);
        let whole = vk::Viewport::default()
            .width(width)
            .height(height)
            .max_depth(1.0);
        let r = bus.registers();
        let su_vtx_cntl = r.get(reg::PA_SU_VTX_CNTL);
        let round_mode = vertex_round_mode(su_vtx_cntl);
        // Only projected positions with the x and y viewport scale and offset on, clipping on:
        // window-space positions (VTX_XY_FMT) or a disabled viewport have no window to map, and
        // with clipping off the title draws past the viewport (Xenos clips against its guard
        // band, not the viewport; the whole target is closer to that)
        let vte = r.get(reg::PA_CL_VTE_CNTL);
        const XY_VIEWPORT: u32 = 0xF;
        if vte & XY_VIEWPORT != XY_VIEWPORT
            || (vte >> 8) & 1 != 0
            || r.get(reg::PA_CL_CLIP_CNTL) & CLIP_DISABLE != 0
        {
            return (folded.0, whole, [0.0; 8], round_mode);
        }
        let (sx, ox, sy, oy, ox_unshifted, oy_unshifted) =
            (folded.1, folded.2, folded.3, folded.4, folded.5, folded.6);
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
            return (transform, whole, [0.0; 8], round_mode);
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
        let (sx_full, ox_full, sy_full, oy_full) = (
            sx * scale,
            ox_unshifted * scale,
            sy * scale,
            oy_unshifted * scale,
        );
        let quant_scale = su_vtx_quant_steps(su_vtx_cntl) / scale;
        let vport_snap = [
            sx_full,
            ox_full,
            sy_full,
            oy_full,
            quant_scale,
            1.0 / quant_scale,
            1.0 / sx_full.abs(),
            1.0 / sy_full,
        ];
        (transform, viewport, vport_snap, round_mode)
    }

    /// The transform with the Xenos viewport folded in for a whole target of `width`×`height`
    /// (unscaled), the window-space scale and offset with window offset (`sx, ox, sy, oy`), and
    /// the pre-window-offset viewport centres (`ox_unshifted, oy_unshifted`).
    fn folded_transform(
        bus: &mut dyn GpuBus,
        width: f32,
        height: f32,
        hardware_samples: u32,
    ) -> ([f32; 8], f32, f32, f32, f32, f32, f32) {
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
            window_offset(r.get(reg::PA_SC_WINDOW_OFFSET))
        } else {
            (0, 0)
        };
        // PA_SU_VTX_CNTL PIX_CENTER 0: Direct3D's pixel centres at whole window coordinates,
        // Vulkan's at +0.5; geometry moves half a pixel to land on the same pixels (without
        // it a full-screen copy of the last frame shifted the picture half a pixel up-left
        // each frame: Beyond Good & Evil HD's loading spinner left a trail)
        let center = if r.get(reg::PA_SU_VTX_CNTL) & PIX_CENTER_OPENGL == 0 {
            0.5
        } else {
            0.0
        };
        // When falling back to 1x MSAA on a 2x MSAA surface, shift by the console's quarter-
        // pixel sample offset; with real hardware MSAA (>= 2 samples), samples cover the pixel.
        let msaa = (r.get(reg::RB_SURFACE_INFO) >> 16) & 3;
        let (sample_x, sample_y) = match (msaa, hardware_samples) {
            (MSAA_2X_SAMPLES, 1) => MSAA_2X_SAMPLE,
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
        let (ox_unshifted, oy_unshifted) = (ox + center - sample_x, oy + center - sample_y);
        let (x_offset, y_offset) = (ox_unshifted + wx as f32, oy_unshifted + wy as f32);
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
            ox_unshifted,
            oy_unshifted,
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
        key: &crate::texture_cache_log::Key,
        address: u32,
        bytes: u32,
    ) -> bool {
        let dirty = |bus: &mut dyn GpuBus, address: u32, bytes: u32, known: Option<u32>| match bus
            .range_version(address, bytes)
        {
            Some(version) => known != Some(version),
            None => bus.take_dirty(address, bytes),
        };
        let texture = &self.textures[key];
        // The guest's mip levels (`texture_native`) are part of it: streamed in after the base
        // level (Forza), they make it upload again
        dirty(bus, address, bytes, texture.version)
            | texture
                .mips
                .is_some_and(|(mip_address, mip_bytes, version)| {
                    dirty(bus, mip_address, mip_bytes, version)
                })
    }

    /// The order every copy of guest memory is made in: its version is read, then its pages
    /// are watched, then its bytes are read. A store counts only on a watched page and stops
    /// the watch: with the version read after the watch, a store landing between the two
    /// was already in the version kept for the copy and left the page unwatched, so no later
    /// store changed the version again and the copy passed for current for good. Fable II
    /// rewrites a 2048-byte table every frame; once caught so it was never uploaded again
    /// and the level was dark and blurred from then on (two phone runs of three).
    /// With the version read first, such a store makes the copy look written at its next
    /// use: copied once more than needed, never kept when stale.
    fn version_then_watch(bus: &mut dyn GpuBus, address: u32, bytes: u32) -> Option<u32> {
        let version = bus.range_version(address, bytes);
        bus.watch_for_textures(address, bytes);
        version
    }

    /// Before a texture's memory is copied: writes from now on count (`GpuBus::watch`), and its
    /// write count before is the copy's (`version_then_watch`).
    fn watch_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        key: &crate::texture_cache_log::Key,
        address: u32,
        bytes: u32,
    ) {
        let version = Self::version_then_watch(bus, address, bytes);
        self.watched_version = version;
        if let Some(texture) = self.textures.get_mut(key) {
            texture.version = version;
        }
    }

    /// A vertex cache event: printed with `FREY_LOG_VERTICES=1`, the first ones kept for the
    /// report
    fn vertex_event(&mut self, text: impl FnOnce() -> String) {
        static EVERY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let every =
            *EVERY.get_or_init(|| std::env::var("FREY_LOG_VERTICES").is_ok_and(|v| v == "1"));
        if !every && self.vertex_journal.len() >= VERTEX_JOURNAL_EVENTS {
            return;
        }
        let line = format!("frame {} draw {}: {}", self.frames, self.draws, text());
        if every {
            eprintln!("vertex cache: {line}");
        }
        if self.vertex_journal.len() < VERTEX_JOURNAL_EVENTS {
            self.vertex_journal.push(line);
        }
    }

    /// Copies the words of vertex fetch constant `constant`'s buffer the draw's vertices reach
    /// (`needed`, bounded by its size) into the upload buffer with their endianness applied,
    /// swapped while copying from guest memory when the bus lends it (no intermediate vector,
    /// no read of the mapped memory); returns their word offset in the upload buffer.
    /// Vertex fetch constant `constant`'s buffer, as far as `needed` words, for a draw: the
    /// push-constant slot base. From the vertex cache (`vertex_cache`) when the bus keeps page
    /// versions: copied there once and bound again while the memory is unchanged; else into
    /// the slot's upload buffer, leaving out the first `unread` words the draw does not read
    /// (`vertex_index_reach::slot_words`): the base then lies that many words before the copy.
    fn upload_vertex_words(
        &mut self,
        bus: &mut dyn GpuBus,
        constant: u32,
        needed: u32,
        unread: u32,
    ) -> Result<SlotBase, String> {
        let base = reg::FETCH_CONSTANTS + 2 * constant;
        let (first, second) = (bus.registers().get(base), bus.registers().get(base + 1));
        let (address, endian) = (first & !3, second & 3);
        let total = (second >> 2) & 0xFF_FFFF;
        let count = total.min(needed);
        let key = (address, endian);
        // The same fetch words as this constant's last answer from the cache, nothing written
        // or evicted since, the same submission: that answer (the cache's lookup, the
        // memory's version check and the touch are what they were then)
        let stamp = (bus.gpu_epoch(), self.submissions, self.vertex_cache.evicted);
        let slot = constant as usize;
        if stamp.0.is_some() && VERTEX_SLOT_MEMO.with(|on| *on) {
            if let Some(&Some((kept, covers, answer, at))) = self.vertex_slot_memo.get(slot) {
                if kept == (first, second) && at == stamp && count <= covers {
                    self.vertex_slots_reused += 1;
                    return Ok(answer);
                }
            }
        }
        let (answer, covers) =
            self.upload_vertex_words_looked_up(bus, address, endian, total, count, unread, key)?;
        if let (Some(memo), Some(covers)) = (self.vertex_slot_memo.get_mut(slot), covers) {
            // A copy's watch keeps this stamp current until the memory is written.
            *memo = Some(((first, second), covers, answer, stamp));
        }
        Ok(answer)
    }

    /// The shader's slot base and, for a persistent cache entry, its covered words.
    #[allow(clippy::too_many_arguments)]
    fn upload_vertex_words_looked_up(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        endian: u32,
        total: u32,
        count: u32,
        unread: u32,
        key: (u32, u32),
    ) -> Result<(SlotBase, Option<u32>), String> {
        // Made only when the journal is on (`vertex_event`): a format a draw was 3.6 % of the GPU thread
        let request = || format!("asked {address:08X} endian {endian}: {count} of {total} words");
        let entry = self.vertex_cache.entry_mut(key);
        let present = entry.as_deref().copied();
        let lookup = match entry {
            None => VertexRequest::NoEntry,
            Some(entry) if entry.words < count => VertexRequest::Short,
            Some(entry) => {
                if bus.range_version(address, entry.words * 4) == Some(entry.version) {
                    let previous_submission = entry.last_used;
                    entry.touch(self.submissions);
                    let frame = self.frames as u32;
                    let previous_frame = entry.data;
                    entry.data = frame;
                    let entry = *entry;
                    self.vertex_copies_reused += 1;
                    self.vertex_requests[VertexRequest::Hit as usize] += 1;
                    // A submission-local upload would have to be made again in a
                    // later submission, even when both draws belong to one frame.
                    if let Some(history) = self.vertex_rewrites.get_mut(&key) {
                        history.reused(
                            self.frames,
                            previous_frame != frame,
                            previous_submission < self.submissions,
                        );
                    }

                    self.vertex_event(|| {
                        format!(
                            "{} -> in the cache, bound again (place {}, {} words, version {})",
                            request(),
                            entry.offset,
                            entry.words,
                            entry.version
                        )
                    });
                    let answer = SlotBase {
                        base: entry.offset,
                        in_cache: true,
                    };
                    return Ok((answer, Some(entry.words)));
                }
                VertexRequest::Rewritten
            }
        };
        let requests = if self.vertex_addresses.len() < VERTEX_ADDRESSES_TRACKED {
            Some(self.vertex_addresses.entry(address).or_default())
        } else {
            self.vertex_addresses.get_mut(&address)
        };
        let address_requests = requests.map(|seen| {
            *seen += 1;
            *seen
        });
        self.vertex_requests[lookup as usize] += 1;
        match (lookup, present) {
            (VertexRequest::Rewritten, Some(entry)) => self.vertex_event(|| {
                format!("{} -> in the cache but its memory was written since (place {}, {} words, version {})", request(), entry.offset, entry.words, entry.version)
            }),
            (VertexRequest::Short, Some(entry)) => {
                self.vertex_event(|| format!("{} -> in the cache with {} words only", request(), entry.words));
            }
            _ => self.vertex_event(|| format!("{} -> not in the cache", request())),
        }
        let history = self.vertex_rewrites.entry(key).or_default();
        // A copy whose parts are being uploaded stays as it was found: one rewrite
        let rewritten = matches!(lookup, VertexRequest::Rewritten) && !history.renting();
        let volatile = history.is_volatile(self.frames, rewritten);
        // As far as the next power of two of what this draw reads (its highest index): a draw
        // reading further copies again, twice as much; only the copied range is watched, so
        // writes to the rest of the buffer leave the copy valid. Buffers were copied whole up to
        // 4 MiB: in Fable II's crowd the CPU rewrites parts of large buffers every frame and
        // each was copied again whole, 12.8 MB a frame
        // Small buffers (<= 1024 words = 4 KiB) grow by powers of two so incremental draws inside
        // one page do not recopy. Larger buffers round up to 4 KiB page boundaries instead of
        // next_power_of_two(), avoiding up to 2x over-copying, vertex-cache pressure, and
        // false-sharing page watches on adjacent data.
        let words = if count <= 1024 {
            count.next_power_of_two()
        } else {
            count.div_ceil(1024) * 1024
        }
        .min(total);
        if volatile {
            self.vertex_requests[VertexRequest::Volatile as usize] += 1;
        }

        // Small one-shot buffers (<= 64 words = 256 B, e.g. per-frame dynamic ring-buffer
        // draws) go straight to the upload buffer on first sight instead of thrashing the
        // vertex cache and placing PAGE_GPU watches on ring-buffer pages. If the same address
        // is requested again, it enters the cache normally.
        let one_shot_small = count <= 64 && address_requests.is_some_and(|seen| seen <= 1);
        let stale = matches!(lookup, VertexRequest::Rewritten | VertexRequest::Short);
        let part = stale
            && !volatile
            && count > unread
            && self
                .vertex_rewrites
                .get_mut(&key)
                .is_some_and(|history| history.rents(count - unread, words));
        if part {
            self.vertex_requests[VertexRequest::Part as usize] += 1;
        }
        let cached = !volatile
            && !one_shot_small
            && !part
            && count > 0
            && bus.range_version(address, words * 4).is_some();
        if !cached && !volatile && !one_shot_small && !part {
            self.vertex_requests[VertexRequest::NoVersion as usize] += 1;
        }
        if cached {
            self.vertex_cache.release(self.retired);
            let place = self.vertex_cache.allocate(words, self.retired);
            for evicted in self.vertex_cache.take_evicted() {
                self.vertex_event(|| {
                    format!("evicted {:08X} endian {} for room", evicted.0, evicted.1)
                });
            }
            if place.is_none() {
                self.vertex_requests[VertexRequest::NoRoom as usize] += 1;
                self.vertex_event(|| format!("no room for {words} words of {address:08X} (all in flight): copied for the draw only"));
            }
            if let Some(offset) = place {
                self.vertex_requests[VertexRequest::Cached as usize] += 1;
                // The version, then the watch, then the copy (`version_then_watch`)
                let version = bus.range_version(address, words * 4).unwrap_or(0);
                let began = crate::frame_costs::now_nanos();
                bus.watch_as(frey_gpu::bus::Watched::Vertices, address, words * 4);
                WATCH_NANOS[1].fetch_add(
                    crate::frame_costs::now_nanos().saturating_sub(began),
                    std::sync::atomic::Ordering::Relaxed,
                );
                // SAFETY: the place lies inside the mapped cache buffer; no submission reads it
                // (new places only)
                let out = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.vertex_cache_buffer
                            .mapped
                            .expect("mapped")
                            .cast::<u32>()
                            .add(offset as usize),
                        words as usize,
                    )
                };
                match bus.read_physical_bytes(address, words as usize * 4) {
                    Some(source) => copy_swapped_words(source, out, endian),
                    None => out.copy_from_slice(&read_swapped_words(
                        bus,
                        address,
                        words as usize,
                        endian,
                    )),
                }
                self.vertex_words_copied += u64::from(words);
                self.vertex_rewrites.entry(key).or_default().copied();
                self.vertex_words_window[lookup as usize][VertexRequest::Cached as usize] +=
                    u64::from(words);
                if let Some(old) = present {
                    self.vertex_event(|| {
                        format!(
                            "replaced {address:08X}: place {}, {} words, version {}",
                            old.offset, old.words, old.version
                        )
                    });
                }
                self.vertex_event(|| {
                    format!(
                        "put {address:08X}: place {offset}, {words} words, version {version} (pages {:05X}..{:05X})",
                        address >> 12,
                        (address + words * 4 - 1) >> 12
                    )
                });
                let last_used = self.submissions;
                self.vertex_cache.insert(
                    key,
                    vertex_cache::Entry {
                        offset,
                        words,
                        version,
                        last_used,
                        // No hit yet (the frame of the last hit, `upload_vertex_words_looked_up`)
                        data: u32::MAX,
                    },
                );
                let answer = SlotBase {
                    base: offset,
                    in_cache: true,
                };
                return Ok((answer, Some(words)));
            }
        }
        // Words `first_word..count` of the buffer: the draw reads none before
        let first_word = unread.min(count);
        let copied = count - first_word;
        let source_address = address.wrapping_add(4 * first_word);
        let reuse_upload = volatile && copied != 0 && VOLATILE_REUSE.with(|on| *on);
        if reuse_upload {
            if let Some(&copy) = self.volatile_copies.get(&key) {
                let covers = copy.first_word <= first_word && count <= copy.end_word;
                if covers {
                    self.vertex_words_compared[0] += u64::from(copied);
                }
                if covers
                    && self.volatile_copy_current(
                        bus,
                        copy,
                        source_address,
                        first_word,
                        copied,
                        endian,
                    )
                {
                    self.vertex_words_compared[1] += u64::from(copied);
                    self.volatile_reused_words += u64::from(copied);
                    let answer = SlotBase {
                        base: copy.base,
                        in_cache: false,
                    };
                    return Ok((answer, None));
                }
            }
        }
        self.vertex_words_copied += u64::from(copied);
        let went = if volatile {
            VertexRequest::Volatile
        } else if part {
            VertexRequest::Part
        } else if one_shot_small {
            VertexRequest::NoEntry
        } else if cached {
            VertexRequest::NoRoom
        } else {
            VertexRequest::NoVersion
        };
        self.vertex_words_window[lookup as usize][went as usize] += u64::from(copied);
        let bytes = copied * 4;
        let offset = self.reserve(u64::from(bytes))?;
        // SAFETY: reserved space inside the mapped buffer, 256-byte aligned; written only.
        let out = unsafe {
            std::slice::from_raw_parts_mut(
                self.slot
                    .upload
                    .mapped()
                    .expect("mapped")
                    .add(offset as usize)
                    .cast::<u32>(),
                copied as usize,
            )
        };
        match bus.read_physical_bytes(source_address, bytes as usize) {
            Some(source) => copy_swapped_words(source, out, endian),
            None => out.copy_from_slice(&read_swapped_words(
                bus,
                source_address,
                copied as usize,
                endian,
            )),
        }
        // The shader adds the element's word offset in the whole buffer
        let base = ((offset / 4) as u32).wrapping_sub(first_word);
        if reuse_upload {
            self.volatile_copies.insert(
                key,
                VolatileCopy {
                    base,
                    first_word,
                    end_word: count,
                },
            );
        }
        let answer = SlotBase {
            base,
            in_cache: false,
        };
        Ok((answer, None))
    }

    /// Whether `copied` words from `first_word` of a volatile buffer (guest bytes at
    /// `source_address`) still equal their part of `copy` in this submission's upload buffer.
    /// Reads the upload buffer back: host buffers are in cached memory (`Context::buffer`).
    fn volatile_copy_current(
        &self,
        bus: &mut dyn GpuBus,
        copy: VolatileCopy,
        source_address: u32,
        first_word: u32,
        copied: u32,
        endian: u32,
    ) -> bool {
        let Some(mapped) = self.slot.upload.mapped() else {
            return false;
        };
        let word = copy.base.wrapping_add(first_word) as usize;
        // SAFETY: `volatile_copies` holds copies of this submission only (cleared when it is
        // submitted), so the upload buffer still holds `copy.first_word..copy.end_word` at
        // word `copy.base + copy.first_word`, which contains `first_word..first_word + copied`.
        let uploaded =
            unsafe { std::slice::from_raw_parts(mapped.cast::<u32>().add(word), copied as usize) };
        match bus.read_physical_bytes(source_address, copied as usize * 4) {
            Some(source) => swapped_words_equal(source, uploaded, endian),
            // A bus that lends no memory (a replay) copies it out
            None => read_swapped_words(bus, source_address, copied as usize, endian) == uploaded,
        }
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
    /// A stacked 2D texture (`TEXTURE_STACKED`) as the 3D image of its slices: slice k at rows
    /// k × (its height, rounded to 32 when tiled). From a resolve output kept on the GPU only:
    /// Gears of War 3 renders its 16³ colour-grading table into a 32-wide output every frame
    /// and samples it so; read as a 2D texture its first slice (no blue) graded every pixel
    /// and the screen came out yellow-green
    fn texture_stacked(
        &mut self,
        address: u32,
        words: &[u32; 6],
        fetch: &FetchConstant,
    ) -> Result<SampledView, String> {
        let (width, height, depth) = (fetch.width, fetch.height, ((words[2] >> 26) & 0x3F) + 1);
        let slice_rows = if fetch.tiled {
            height.next_multiple_of(32)
        } else {
            height
        };
        let Some(output) = self.resolved.get(&address) else {
            return Err(format!(
                "stacked texture {width}x{height}x{depth} at {address:08X} not a resolve output"
            ));
        };
        if output.image.width < width || output.image.height < slice_rows * (depth - 1) + height {
            return Err(format!(
                "stacked texture {width}x{height}x{depth} larger than its output ({}x{})",
                output.image.width, output.image.height
            ));
        }
        let (version, format) = (output.version, output.image.format);
        let dims = [width, height, depth];
        if let Some((image, made_at, made_dims)) = self.stacked.get(&address) {
            if *made_at == version && *made_dims == dims && image.format == format {
                return Ok(SampledView::of(image));
            }
        }
        self.end_pass(PassEnd::CroppedTexture);
        let reuse = self
            .stacked
            .get(&address)
            .is_some_and(|(image, _, made)| *made == dims && image.format == format);
        if !reuse {
            let image = self
                .context
                .image_3d(
                    width,
                    height,
                    depth,
                    format,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                )
                .map_err(|e| e.to_string())?;
            if let Some((old, _, _)) = self.stacked.insert(address, (image, version, dims)) {
                self.discard_image(old);
            }
        }
        let output = self.resolved.get_mut(&address).expect("found");
        let (source, source_aspect, source_layout) =
            (output.image.image, output.image.aspect, output.layout);
        self.rec.barrier(
            source,
            source_aspect,
            source_layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        output.layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        self.resolved_states += 1;
        let (target, target_aspect) = {
            let entry = self.stacked.get_mut(&address).expect("made");
            entry.1 = version;
            (entry.0.image, entry.0.aspect)
        };
        let from = if reuse {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };
        self.rec.barrier(
            target,
            target_aspect,
            from,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let regions: Vec<vk::ImageCopy> = (0..depth)
            .map(|slice| {
                vk::ImageCopy::default()
                    .src_subresource(layers(vk::ImageAspectFlags::COLOR))
                    .src_offset(vk::Offset3D {
                        x: 0,
                        y: (slice * slice_rows) as i32,
                        z: 0,
                    })
                    .dst_subresource(layers(vk::ImageAspectFlags::COLOR))
                    .dst_offset(vk::Offset3D {
                        x: 0,
                        y: 0,
                        z: slice as i32,
                    })
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
            })
            .collect();
        // SAFETY: both images in their transfer layouts; the regions lie inside them
        self.rec.commands(move |device, command| unsafe {
            device.cmd_copy_image(
                command,
                source,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            )
        });
        self.rec.barrier(
            target,
            target_aspect,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        // The output back to the layout draws sample it in (no pass-ending barrier for a
        // draw sampling it next, `PassEnd::ResolveOutputSampled`)
        self.rec.barrier(
            source,
            source_aspect,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        if let Some(output) = self.resolved.get_mut(&address) {
            output.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        }
        Ok(SampledView::of(&self.stacked[&address].0))
    }

    fn texture_volume(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        words: &[u32; 6],
        fetch: &FetchConstant,
    ) -> Result<SampledView, String> {
        if fetch.format != FORMAT_8_8_8_8 {
            return Err(format!("3D texture format {}", fetch.format));
        }
        let (width, height, depth) = (
            (words[2] & 0x7FF) + 1,
            ((words[2] >> 11) & 0x7FF) + 1,
            ((words[2] >> 22) & 0x3FF) + 1,
        );
        let pitch = fetch.pitch.max(width);
        // In u64 before the limit: 2048x2048x1024 wrapped to 0 in u32 and passed it
        let bytes = match fetch.tiled {
            true => tiled_volume_bytes(width, height, depth).ok_or_else(|| {
                format!("tiled 3D texture {width}x{height}x{depth} wider or taller than a block")
            })?,
            false => linear_volume_bytes(pitch, height, depth),
        };
        if bytes > UPLOAD_BYTES / 2 {
            return Err(format!("3D texture {width}x{height}x{depth} too large"));
        }
        let bytes = bytes as u32;
        let swizzle_key = (words[3] >> 1) & 0xFFF;
        let key_words = [
            texture_key_word0(words[0]),
            words[1] & !0x0F00,
            words[2],
            1 << 4,
        ];
        // The dimension (words[5] bits 9-10) keys it too: a 1x1 2D and 1x1x1 3D texture at one
        // address otherwise shared an image view of the wrong type
        let key = (
            address,
            swizzle_key | ((words[5] >> 9) & 3) << 12,
            key_words,
        );
        let cached = self
            .textures
            .get(&key)
            .is_some_and(|texture| texture.words == key_words && texture.bytes == bytes);
        if cached && !self.texture_dirty(bus, &key, address, bytes) {
            return Ok(SampledView::of(&self.textures[&key].image));
        }
        // Watched before the copy: a write during or after it shows up at the next check
        self.watch_texture(bus, &key, address, bytes);
        let mut source = std::mem::take(&mut self.source_scratch);
        source.resize(bytes as usize, 0);
        bus.read_bytes(address, &mut source);
        frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
        let select: [u32; 4] = std::array::from_fn(|i| (swizzle_key >> (3 * i)) & 7);
        let texels = match fetch.tiled {
            true => tiled_volume_texels(&source, [width, height, depth], select),
            false => linear_volume_texels(&source, [width, height, depth], pitch, select),
        };
        self.source_scratch = source;
        let fresh = !cached;
        let early = fresh || self.texture_writable_early(&key);
        if early {
            self.early_uploads += 1;
        } else {
            // Uploading records copies and barriers: outside any pass
            self.end_pass(PassEnd::TextureUpload);
        }
        let offset = self.upload(&texels)?;
        if fresh {
            self.texture_generation += 1;
            let replaced = self.textures.remove(&key).map(|old| {
                let bytes = old.bytes;
                self.discard_image(old.image);
                bytes
            });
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
            self.texture_generation += 1;
            self.textures.insert(
                key,
                Texture {
                    image,
                    words: key_words,
                    bytes,
                    version: self.watched_version,
                    mips: None,
                },
            );
            let content = bus.physical_bytes(key.0, bytes as usize).map(bytes_hash);
            self.texture_cache_log.put(
                key,
                bytes,
                replaced.map(|old| (crate::texture_cache_log::Replaced::Changed, old)),
                content,
            );
        }
        let texture = &self.textures[&key];
        let (buffer, image, aspect, view) = (
            self.slot.upload.handle(),
            texture.image.image,
            texture.image.aspect,
            SampledView::of(&texture.image),
        );
        let initial_layout = if fresh {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(layers(vk::ImageAspectFlags::COLOR))
            .image_extent(vk::Extent3D {
                width,
                height,
                depth,
            });
        // SAFETY: recording a copy from our upload buffer into the texture
        let upload = move |device: &ash::Device, command: vk::CommandBuffer| unsafe {
            image_barrier(
                device,
                command,
                image,
                aspect,
                initial_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            device.cmd_copy_buffer_to_image(
                command,
                buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            image_barrier(
                device,
                command,
                image,
                aspect,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        };
        self.note_texture_written(&key);
        if early {
            self.rec.early_commands(upload);
        } else {
            self.rec.commands(upload);
        }
        Ok(view)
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
        key: crate::texture_cache_log::Key,
        key_words: [u32; 4],
        bytes: u32,
        cached: bool,
        fetch: &FetchConstant,
        swizzle: u32,
    ) -> Result<SampledView, String> {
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
        let fresh = !cached;
        let early = fresh || self.texture_writable_early(&key);
        if early {
            self.early_uploads += 1;
        } else {
            // Uploading records copies and barriers: outside any pass
            self.end_pass(PassEnd::TextureUpload);
        }
        let offset = self.upload(texels)?;
        if fresh {
            self.texture_generation += 1;
            let replaced = self.textures.remove(&key).map(|old| {
                let bytes = old.bytes;
                self.discard_image(old.image);
                bytes
            });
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
            self.texture_generation += 1;
            self.textures.insert(
                key,
                Texture {
                    image,
                    words: key_words,
                    bytes,
                    version: self.watched_version,
                    mips: None,
                },
            );
            let content = Some(bytes_hash(texels));
            self.texture_cache_log.put(
                key,
                bytes,
                replaced.map(|old| (crate::texture_cache_log::Replaced::Changed, old)),
                content,
            );
        }
        let texture = &self.textures[&key];
        let (buffer, image, aspect, view) = (
            self.slot.upload.handle(),
            texture.image.image,
            texture.image.aspect,
            SampledView::of(&texture.image),
        );
        // A new image's contents are undefined until the copy
        let initial_layout = if fresh {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(layers(vk::ImageAspectFlags::COLOR))
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        // SAFETY: recording a copy from our upload buffer into the texture, with the barriers
        // around it, in one piece for either command buffer
        let upload = move |device: &ash::Device, command: vk::CommandBuffer| unsafe {
            image_barrier(
                device,
                command,
                image,
                aspect,
                initial_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            device.cmd_copy_buffer_to_image(
                command,
                buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            image_barrier(
                device,
                command,
                image,
                aspect,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        };
        self.note_texture_written(&key);
        if early {
            self.rec.early_commands(upload);
        } else {
            self.rec.commands(upload);
        }
        Ok(view)
    }

    /// Copies `area` of the colour target into the resolve output at `address` with
    /// `vkCmdCopyImage` when that is the same texels the draw would write. False leaves the
    /// draw path to do it. Not on the proprietary Adreno driver: it mapped fresh GPU memory
    /// for every such copy. `FREY_NO_COPY_IMAGE=1` keeps the draw path for comparisons.
    fn transfer_copy(
        &mut self,
        source_key: TargetKey,
        address: u32,
        area: vk::Rect2D,
        delta: [i32; 2],
        scale: f32,
    ) -> Result<bool, String> {
        if self.context.device.driver_id == vk::DriverId::QUALCOMM_PROPRIETARY
            || scale != 1.0
            || source_key.samples > 1
            || env_once!("FREY_NO_COPY_IMAGE").is_some()
        {
            return Ok(false);
        }
        let source = self.target(source_key)?;
        let (src_image, src_format, src_width, src_height) = (
            source.image.image,
            source.image.format,
            source.image.width,
            source.image.height,
        );
        let src_x = area.offset.x + delta[0];
        let src_y = area.offset.y + delta[1];
        if src_x < 0
            || src_y < 0
            || src_x as u32 + area.extent.width > src_width
            || src_y as u32 + area.extent.height > src_height
        {
            return Ok(false);
        }
        let Some(dest) = self.resolved.get(&address) else {
            return Ok(false);
        };
        if dest.image.format != src_format {
            return Ok(false);
        }
        let (dst_image, dst_aspect, dst_layout) =
            (dest.image.image, dest.image.aspect, dest.layout);
        self.transition(source_key, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        // Even when the destination is already in the transfer layout (a new image just
        // cleared, or the previous band): the clear or the earlier copy must finish first.
        self.rec.barrier(
            dst_image,
            dst_aspect,
            dst_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        if dst_layout != vk::ImageLayout::TRANSFER_DST_OPTIMAL {
            self.resolved_states += 1;
        }
        let src_offset = vk::Offset3D {
            x: src_x,
            y: src_y,
            z: 0,
        };
        let dst_offset = vk::Offset3D {
            x: area.offset.x,
            y: area.offset.y,
            z: 0,
        };
        let extent = vk::Extent3D {
            width: area.extent.width,
            height: area.extent.height,
            depth: 1,
        };
        self.rec.commands(move |device, command| {
            let layer = vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(0)
                .base_array_layer(0)
                .layer_count(1);
            let region = vk::ImageCopy::default()
                .src_subresource(layer)
                .src_offset(src_offset)
                .dst_subresource(layer)
                .dst_offset(dst_offset)
                .extent(extent);
            // SAFETY: both images are in the transfer layouts, the region inside each
            unsafe {
                device.cmd_copy_image(
                    command,
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                )
            }
        });
        // The draw path publishes the same two facts (`copy_by_drawing`). A crop and a cube
        // of resolve outputs are copied again only when `version` changes, and a sample
        // reads the output in the shader-read layout. Without this, Fable II kept the
        // previous crop: a light path stayed visible through a house (app-0.0.115-648fb48).
        self.resolved_writes += 1;
        self.mark_written(address, area);
        let resolved = self.resolved.get_mut(&address).expect("made");
        resolved.version = self.resolved_writes;
        self.rec.barrier(
            resolved.image.image,
            resolved.image.aspect,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        self.transfer_copies += 1;
        Ok(true)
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
        gather: crate::copy::Gather,
        clamp: crate::copy::Clamp,
    ) -> Result<(), String> {
        if area.extent.width == 0 || area.extent.height == 0 {
            return Ok(());
        }
        self.end_pass(PassEnd::CopyByDrawing);
        self.passes_begun[1] += 1;
        let set = self.slot.descriptors.image_set(
            self.context.vk(),
            &mut self.slot_pools_added,
            ImageBindings::Copy(source),
            |device, pool| self.copier.set(device, pool, source, self.sampler),
        )?;
        let (target, format) = match layer {
            // Cube faces: 8:8:8:8
            Some(view) => (view, vk::Format::R8G8B8A8_UNORM),
            None => {
                self.resolved_writes += 1;
                self.mark_written(address, area);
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
                    self.rec.barrier(
                        resolved.image.image,
                        resolved.image.aspect,
                        resolved.layout,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    );
                    resolved.layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    self.resolved_states += 1;
                }
                (resolved.image.view, resolved.image.format)
            }
        };
        let copier = self.copier;
        self.rec.commands(move |device, command| {
            copier.record(
                device, command, set, target, format, area, delta, scale, gather, clamp,
            )
        });
        // A resolve output goes back to the shader-read layout now, outside any pass: left
        // as an attachment, the first draw sampling it ended its pass for the barrier, and the
        // pass mostly began again on the same targets (Fable II: 2144 of 2679 such ends)
        if layer.is_none() {
            let resolved = self.resolved.get_mut(&address).expect("made");
            self.rec.barrier(
                resolved.image.image,
                resolved.image.aspect,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        }
        // Its own pipeline layout and set were bound: draws bind theirs again
        self.last_binding = None;
        self.last_textures = None;
        Ok(())
    }

    /// The top-left `width` × `height` of the resolve output at `address` (in shader-read
    /// layout) as an image of its own, copied again after any resolve since the last copy
    /// The texture at `address` (`width` × `height`) made of `parts` of resolve outputs (or
    /// of the packed depth image there): copied again whenever a part's source was written.
    fn cropped_texture(
        &mut self,
        address: u32,
        parts: &[Part],
        width: u32,
        height: u32,
        packed: bool,
    ) -> Result<Views, String> {
        self.cropped_texture_with(
            address,
            parts,
            width,
            height,
            packed,
            crate::copy::Clamp::None,
        )
    }

    /// `cropped_texture`, its texels converted on the way (`crate::copy::Clamp`): 7e3 bits
    /// go into a 2:10:10:10 image of their own
    fn cropped_texture_with(
        &mut self,
        address: u32,
        parts: &[Part],
        width: u32,
        height: u32,
        packed: bool,
        convert: crate::copy::Clamp,
    ) -> Result<Views, String> {
        fn output(renderer: &VulkanRenderer, source: Source, packed: bool) -> &Resolved {
            match source {
                Source::Live(base) if packed => &renderer.packed_depth[&base],
                source => renderer.source(source),
            }
        }
        let format = if convert == crate::copy::Clamp::Float7e3Bits {
            vk::Format::A2B10G10R10_UNORM_PACK32
        } else {
            output(self, parts[0].source, packed).image.format
        };
        let wanted: Vec<(Part, u64)> = parts
            .iter()
            .map(|&part| (part, output(self, part.source, packed).version))
            .collect();
        // By format too: an output whose format changes within a frame (Fable II's 0EC73000,
        // 8:8:8:8 then 16:16:16:16 float) kept one image and made it again each time; every
        // image destroyed makes the slots forget their descriptor sets (189 made a frame)
        let key = (address, width, height, packed, format.as_raw());
        if let Some(cropped) = self.cropped.get(&key) {
            if cropped.copied == wanted && cropped.image.format == format {
                return Ok(Views::of(&cropped.image));
            }
        }
        if !crate::copy::FORMATS.contains(&format) {
            // Not drawable: the first source as it is (a depth output read whole)
            return Ok(Views::of(&output(self, parts[0].source, packed).image));
        }
        self.end_pass(PassEnd::CroppedTexture);
        if !self.cropped.contains_key(&key) {
            let image = self
                .context
                .output_image(
                    width,
                    height,
                    format,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                )
                .map_err(|e| e.to_string())?;
            self.cropped.insert(
                key,
                Cropped {
                    image,
                    layout: vk::ImageLayout::UNDEFINED,
                    copied: Vec::new(),
                },
            );
        }
        let mut sets = Vec::with_capacity(parts.len());
        for part in parts {
            let source = output(self, part.source, packed).image.view;
            let set = self.slot.descriptors.image_set(
                self.context.vk(),
                &mut self.slot_pools_added,
                ImageBindings::Copy(source),
                |device, pool| self.copier.set(device, pool, source, self.sampler),
            )?;
            sets.push(set);
        }
        let cropped = self.cropped.get_mut(&key).expect("made");
        self.rec.barrier(
            cropped.image.image,
            cropped.image.aspect,
            cropped.layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
        let (copier, view) = (self.copier, cropped.image.view);
        let mut store = attachment_sync::AttachmentStore::default();
        for (part, set) in parts.iter().zip(sets) {
            let area = vk::Rect2D {
                offset: vk::Offset2D {
                    x: 0,
                    y: part.to_y as i32,
                },
                extent: vk::Extent2D {
                    width,
                    height: part.rows,
                },
            };
            let delta = [0, part.from_y as i32 - part.to_y as i32];
            let dependency = store.rendering(
                cropped.image.image,
                cropped.image.aspect,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                true,
            );
            self.rec.commands(move |device, command| {
                attachment_sync::record(device, command, &[dependency]);
                copier.record(
                    device,
                    command,
                    set,
                    view,
                    format,
                    area,
                    delta,
                    1.0,
                    crate::copy::Gather::Texel,
                    convert,
                )
            });
        }
        self.rec.barrier(
            cropped.image.image,
            cropped.image.aspect,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        cropped.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        cropped.copied = wanted;
        let views = Views::of(&cropped.image);
        self.last_binding = None;
        self.last_textures = None;
        Ok(views)
    }

    /// The top `height` rows of the output (or packed depth image) at `address`
    fn top_left(address: u32, height: u32) -> [Part; 1] {
        [Part {
            source: Source::Live(address),
            from_y: 0,
            to_y: 0,
            rows: height,
        }]
    }

    /// The output a part is read from
    fn source(&self, source: Source) -> &Resolved {
        match source {
            Source::Live(address) => &self.resolved[&address],
            Source::Parked(key) => &self.parked[&key],
        }
    }

    fn source_mut(&mut self, source: Source) -> &mut Resolved {
        match source {
            Source::Live(address) => self.resolved.get_mut(&address).expect("live output"),
            Source::Parked(key) => self.parked.get_mut(&key).expect("parked output"),
        }
    }

    /// After `area` of the output at `address` was written: those rows of memory are its own
    /// now and stale in every other output over them, parked ones too (`Resolved::stale`,
    /// `resolve_memory::stale_after`). Whole rows: the columns a resolve leaves are the
    /// pitch's padding past its width.
    fn mark_written(&mut self, address: u32, area: vk::Rect2D) {
        let Some(owner) = self.resolved.get_mut(&address) else {
            return;
        };
        let y = area.offset.y.max(0) as u32;
        let writer = owner.memory;
        let writer_end = owner.write_end;
        let written = writer.rows(y, y + area.extent.height);
        owner.stale.remove(written);
        let others = self
            .resolved
            .iter_mut()
            .filter(|(&base, _)| base != address)
            .map(|(_, r)| r)
            .chain(self.parked.values_mut());
        for other in others {
            if let Some(stale) = stale_after(&writer, written, writer_end, &other.memory) {
                other.stale.add(stale);
            }
        }
    }

    /// Which resolve outputs hold the memory of the texture at `address` as it is now, row by
    /// row (`resolve_memory`). Memory is one: a resolve to an address inside an output as a band
    /// of it writes that output there (`resolve`), so a texture there reads it from that output;
    /// rows another output wrote since are read from that one, parked or not (Alone in the Dark
    /// resolves each band to one address, the last band 152 rows where the others wrote 224:
    /// rows 152-223 are the band before's, in the image parked when the destination grew).
    fn texture_parts(&mut self, fetch: &FetchConstant, address: u32) -> TextureParts {
        let exact = self.resolved.get(&address);
        let Some(format) = exact
            .map(|r| r.image.format)
            .or_else(|| resolve_format(fetch.format))
        else {
            return TextureParts::Memory;
        };
        // A texture at an output's own address takes its layout (Gears of War's 322-wide
        // bloom in its 352-wide output)
        let read = match exact {
            Some(r) => Layout {
                base: address,
                height: fetch.height,
                ..r.memory
            },
            None => Layout {
                base: address,
                pitch: fetch.width.next_multiple_of(tiling::TILE),
                height: fetch.height,
                texel_bytes: resolve_texel_bytes(fetch.format),
            },
        };
        if let Some(r) = exact {
            let whole = fetch.height <= r.image.height;
            // All its rows current there, or a linear texture (no blocks of rows to follow into
            // other outputs): the output itself
            if whole && (!fetch.tiled || !r.stale.intersects(read.line())) {
                return TextureParts::Outputs(Self::top_left(address, fetch.height).to_vec());
            }
        }
        if !fetch.tiled {
            return TextureParts::Memory;
        }
        // No output over its memory: a texture of memory, as most are
        let bytes = read.bytes();
        let covered = exact.is_some()
            || self
                .resolved
                .values()
                .chain(self.parked.values())
                .any(|r| overlap(r.memory.bytes(), bytes).is_some());
        if !covered {
            return TextureParts::Memory;
        }
        let row = read.row();
        let sources = self
            .resolved
            .iter()
            .map(|(&base, r)| (Source::Live(base), r))
            .chain(self.parked.iter().map(|(&key, r)| (Source::Parked(key), r)));
        let candidates: Vec<(Source, Layout, u32, &Ranges)> = sources
            .filter(|(_, r)| r.image.format == format && r.memory.same_rows(&read))
            .map(|(source, r)| (source, r.memory, r.image.height, &r.stale))
            .collect();
        let mut parts: Vec<Part> = Vec::new();
        let mut missing = Vec::new();
        let mut y = 0;
        while y < fetch.height {
            let at = read.base.wrapping_add(y * row);
            // The output holding this row that holds the most rows from here on (live first)
            let mut best: Option<(Source, u32, u32)> = None;
            for &(source, memory, height, stale) in &candidates {
                if at < memory.base {
                    continue;
                }
                let from_y = (at - memory.base) / row;
                if from_y >= height {
                    continue;
                }
                let Some(clear_end) = stale.clear_until(at) else {
                    continue;
                };
                let end = clear_end.min(memory.rows(0, height).1);
                let rows = ((end - at) / row).min(fetch.height - y);
                if best.is_none_or(|(_, _, most)| rows > most) {
                    best = Some((source, from_y, rows));
                }
            }
            let Some((source, from_y, rows)) = best else {
                missing.push(y);
                y += 1;
                continue;
            };
            parts.push(Part {
                source,
                from_y,
                to_y: y,
                rows,
            });
            y += rows;
        }
        if missing.is_empty() {
            return TextureParts::Outputs(parts);
        }
        // Rows no output of this layout holds as they are now: memory was written there in
        // another layout (another pitch, or a surface starting inside a block of rows) or
        // never by the GPU. Outputs are not written to memory, so it cannot be read from there
        // either: the output at the address as it was (or memory) for the texture, named
        let exact = self.resolved.contains_key(&address);
        self.ignored_note(&format!(
            "texture {}x{} format {}: {} of {} rows held by no resolve output of its layout as they are now ({})",
            fetch.width,
            fetch.height,
            fetch.format,
            missing.len(),
            fetch.height,
            if exact {
                "the output at its address as it was"
            } else {
                "read from memory"
            }
        ));
        // In the app's log, first cases: the rows missing and the outputs over them
        static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
        let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
        if seen.len() < 64 && !seen.contains(&address) {
            seen.push(address);
            let (first, last) = (missing[0], missing[missing.len() - 1]);
            let over: Vec<String> = self
                .resolved
                .iter()
                .map(|(&base, r)| (format!("{base:08X}"), r))
                .chain(
                    self.parked
                        .iter()
                        .map(|(key, r)| (format!("parked {:08X}", key.0), r)),
                )
                .filter(|(_, r)| overlap(r.memory.bytes(), bytes).is_some())
                .map(|(name, r)| {
                    format!(
                        "{name} {}x{} {:?} pitch {} bytes {} stale {:?}",
                        r.image.width,
                        r.image.height,
                        r.image.format,
                        r.memory.pitch,
                        r.memory.texel_bytes,
                        r.stale
                    )
                })
                .collect();
            eprintln!(
                "frame {}: texture {address:08X} {}x{} format {} ({format:?} pitch {} bytes {}): {} rows from {first} to {last} held by no output of its layout; outputs over its memory: {over:?}",
                self.frames,
                fetch.width,
                fetch.height,
                fetch.format,
                read.pitch,
                read.texel_bytes,
                missing.len()
            );
        }
        if exact {
            return TextureParts::Outputs(Self::top_left(address, fetch.height).to_vec());
        }
        TextureParts::Memory
    }

    /// Moves the resolve output at `address` aside (`parked`), by its format; one parked
    /// image of the same format there before goes away.
    fn park(&mut self, address: u32) {
        // A resolve output appeared or went (`resolved_generation`)
        self.resolved_generation += 1;
        if let Some(old) = self.resolved.remove(&address) {
            let key = (address, old.image.format, old.image.width, old.image.height);
            if let Some(replaced) = self.parked.insert(key, old) {
                self.discard_image(replaced.image);
            }
        }
        // The least recently written goes when too many wait
        while self.parked.len() > PARKED_LIMIT {
            let oldest = self
                .parked
                .iter()
                .min_by_key(|(_, parked)| parked.version)
                .map(|(key, _)| *key);
            let Some(old) = oldest.and_then(|key| self.parked.remove(&key)) else {
                break;
            };
            self.discard_image(old.image);
        }
    }

    /// After a resolve into `address`, watch through the last guest page written by the
    /// copy. Earlier bands of the same image stay watched.
    fn note_resolve_memory(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        guest_bytes: u32,
        copied_end: u32,
    ) {
        let Some(resolved) = self.resolved.get_mut(&address) else {
            return;
        };
        // A 1:5:5:5 or 8-bit output takes 2 or 1 bytes a texel: watched at 4 it covered the
        // memory after it (Fable II's 256×256 1:5:5:5 map, its 64×64 and 32×32 mips written
        // back there: the map was dropped and read from memory every frame)
        let bytes = resolved
            .image
            .width
            .saturating_mul(resolved.image.height)
            .saturating_mul(guest_bytes.min(4))
            .max(copied_end.saturating_sub(address))
            .max(resolved.watched_bytes)
            .min(frey_gpu::bus::PHYSICAL_MASK + 1 - address);
        resolved.watched_bytes = bytes;
        // For textures: a CPU write changes the texture epoch, so memoized views of the output
        // (`texture`) are looked up again and find it overwritten
        let version = Self::version_then_watch(bus, address, bytes);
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
        // Debugging (env FREY_DROP_OUTPUT=<hex address>): that output taken as written by the CPU
        static DROP: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        let forced = *DROP.get_or_init(|| {
            std::env::var("FREY_DROP_OUTPUT")
                .ok()
                .and_then(|v| u32::from_str_radix(&v, 16).ok())
        }) == Some(address);
        if !written && !forced {
            return false;
        }
        self.resolve_memory.remove(&address);
        // A resolve output appeared or went (`resolved_generation`)
        self.resolved_generation += 1;
        if let Some(old) = self.resolved.remove(&address) {
            self.discard_image(old.image);
        }
        if let Some(old) = self.packed_depth.remove(&address) {
            self.discard_image(old.image);
        }
        let parked: Vec<_> = self
            .parked
            .keys()
            .filter(|key| key.0 == address)
            .copied()
            .collect();
        for key in parked {
            if let Some(old) = self.parked.remove(&key) {
                self.discard_image(old.image);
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
        let Some(mut output) = self.parked.remove(&(address, format, width, height)) else {
            return false;
        };
        self.park(address);
        self.resolved_writes += 1;
        output.version = self.resolved_writes;
        // A resolve output appeared or went (`resolved_generation`)
        self.resolved_generation += 1;
        self.resolved.insert(address, output);
        true
    }

    /// A cube map whose six faces are resolve outputs (`size`² 32-bit texels each, one after
    /// another from 4 KB boundaries like uploaded cube maps): the faces copied into a cube
    /// image on the GPU when a face or the cube's size changes. None when a face is missing.
    fn resolved_cube(&mut self, address: u32, size: u32) -> Result<Option<SampledView>, String> {
        let stride = tiling::tiled_size_32(size, size).next_multiple_of(CUBE_FACE_ALIGNMENT);
        let faces: [u32; crate::context::CUBE_FACES as usize] =
            std::array::from_fn(|face| address + face as u32 * stride);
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
        let cached = self
            .resolved_cubes
            .get(&address)
            .filter(|cube| cube.image.width == size);
        if let Some(cube) = cached {
            if cube.copied == Some(versions) {
                return Ok(Some(SampledView::of(&cube.image)));
            }
        }
        let replacement = if cached.is_some() {
            None
        } else {
            Some(ResolvedCube::new(&self.context, size)?)
        };
        let cube = replacement
            .as_ref()
            .unwrap_or_else(|| &self.resolved_cubes[&address]);
        let (image, aspect) = (cube.image.image, cube.image.aspect);
        let targets = cube.faces;
        let old_layout = if replacement.is_some() {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        // Draws and barriers: outside any pass
        self.end_pass(PassEnd::ResolvedCube);
        self.rec.barrier(
            image,
            aspect,
            old_layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
        let copy = self.copy_resolved_cube_faces(address, size, faces, targets);
        self.rec.barrier(
            image,
            aspect,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        if let Err(error) = copy {
            if let Some(cube) = replacement {
                self.discard_resolved_cube(cube);
            } else {
                self.resolved_cubes
                    .get_mut(&address)
                    .expect("cached")
                    .copied = None;
            }
            return Err(error);
        }
        if let Some(cube) = replacement {
            if let Some(old) = self.resolved_cubes.insert(address, cube) {
                self.discard_resolved_cube(old);
            }
        }
        let cube = self.resolved_cubes.get_mut(&address).expect("made");
        cube.copied = Some(versions);
        Ok(Some(SampledView::of(&cube.image)))
    }

    fn discard_resolved_cube(&mut self, cube: ResolvedCube) {
        self.garbage.attachment_views.extend(
            cube.faces
                .into_iter()
                .filter(|&face| face != vk::ImageView::null()),
        );
        self.discard_image(cube.image);
    }

    fn copy_resolved_cube_faces(
        &mut self,
        address: u32,
        size: u32,
        faces: [u32; crate::context::CUBE_FACES as usize],
        targets: [vk::ImageView; crate::context::CUBE_FACES as usize],
    ) -> Result<(), String> {
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: size,
                height: size,
            },
        };
        for (face, target) in faces.into_iter().zip(targets) {
            let resolved = self.resolved.get_mut(&face).expect("checked");
            if resolved.layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                self.rec.barrier(
                    resolved.image.image,
                    resolved.image.aspect,
                    resolved.layout,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
                resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }
            let source = resolved.image.view;
            self.copy_by_drawing(
                source,
                address,
                Some(target),
                area,
                [0, 0],
                1.0,
                crate::copy::Gather::Texel,
                crate::copy::Clamp::None,
            )?;
        }
        Ok(())
    }

    fn draw_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        texture: TextureBinding,
        words: [u32; 6],
        draw: &Draw,
        stage: &str,
    ) -> Result<(vk::ImageView, vk::Sampler), String> {
        let constant = texture.constant;
        let mut image = words;
        image[3] = texture.sampler.image_word(words[3]);
        // Uploads timed for the frame costs (`frame_costs`)
        let (began, uploads) = (
            crate::frame_costs::now_nanos(),
            self.upload_reasons.iter().sum::<u64>(),
        );
        let view = self.texture_words(bus, image);
        if self.upload_reasons.iter().sum::<u64>() != uploads {
            self.texture_upload_nanos += crate::frame_costs::now_nanos() - began;
        }
        let view = view.inspect_err(|reason| {
            if debug().log_dropped_draws {
                static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                    eprintln!(
                        "dropped draw {} frame {} {stage} t{constant} vs {:016x} ps {:016x} descriptor {:08X?}: {reason}",
                        self.draws, self.frames, draw.vertex_hash, draw.pixel_hash, words
                    );
                }
            }
        })?;
        let mut sampler = words;
        sampler[3] = self.samplers.compatible_filter_word(
            &self.context.device,
            view.format,
            words[3],
            texture.sampler.effective_word(words[3]),
        );
        Ok((
            view.handle,
            self.samplers.get(&self.context.device, &sampler)?,
        ))
    }

    /// `texture_uncached`, answered from `texture_memo` when the same fetch constant was asked
    /// since nothing it depends on changed: no watched memory written (the bus's write epoch),
    /// no texture image made or replaced, no image destroyed. Memory textures only (resolve
    /// outputs, cubes and volumes always go the long way). The long way checked the texture's
    /// memory and looked up several maps for every texture of every draw (12 % of the GPU
    /// thread in Fable II, the same few textures drawn with thousands of times a frame)
    /// `TextureStamp` now
    fn texture_stamp(&self, bus: &dyn GpuBus) -> TextureStamp {
        (
            bus.texture_epoch(),
            self.texture_generation,
            self.view_generation,
            self.resolved_generation,
            self.resolved_writes,
            self.resolved_states,
            self.float10_restoring,
        )
    }

    /// Whether the texture of these fetch words is answered from the memos: all but a cube
    /// over resolve outputs (its faces copied again when one changes, which no stamp follows)
    fn texture_memoizable(&self, words: &[u32; 6]) -> bool {
        let address = frey_gpu::bus::physical_address(words[1] & 0xFFFF_F000);
        let cube = (words[5] >> 9) & 3 == TEXTURE_DIMENSION_CUBE;
        !self.resolved_cubes.contains_key(&address)
            && !(cube && self.resolved.contains_key(&address))
    }

    #[cfg(test)]
    fn texture(&mut self, bus: &mut dyn GpuBus, constant: u32) -> Result<vk::ImageView, String> {
        let base = reg::FETCH_CONSTANTS + 6 * constant;
        let words = std::array::from_fn(|i| bus.registers().get(base + i as u32));
        self.texture_words(bus, words).map(|view| view.handle)
    }

    fn texture_words(
        &mut self,
        bus: &mut dyn GpuBus,
        words: [u32; 6],
    ) -> Result<SampledView, String> {
        let Some(epoch) = bus.texture_epoch() else {
            return self.texture_uncached(bus, words);
        };
        // Cubes made of resolve outputs go the long way (copied again when a face's version
        // changed, which no stamp here follows). Resolve outputs are memoized: the stamp
        // changes when one is written, leaves the shader-read layout or its memory is written
        // by the CPU (watched for textures, `note_resolve_memory`), when the long way would
        // do more than answer the same view. Memory cubes and volumes are memoized as 2D
        // textures are: their copies depend on memory alone (`watch_texture`); the resolve
        // generation in the stamp catches a face becoming a resolve output
        // (a draw restoring a 7e3 surface reads its outputs' values, every other draw their
        // 7e3 bits: the memo holds the latter)
        if !self.texture_memoizable(&words) || self.float10_restoring {
            self.texture_memo_misses[0] += 1;
            return self.texture_uncached(bus, words);
        }
        let memo_key = texture_memo_key(words);
        let stamp = self.texture_stamp(bus);
        if let Some(&(at, view)) = self.texture_memo.get(&memo_key) {
            if at == stamp {
                self.texture_memo_hits += 1;
                return Ok(view);
            }
            self.texture_memo_misses[if at.0 != Some(epoch) { 2 } else { 3 }] += 1;
        } else {
            self.texture_memo_misses[4] += 1;
        }
        let view = self.texture_uncached(bus, words)?;
        // Stored with the stamp from before the call: a write during it leaves it stale
        if self.texture_memoizable(&words) {
            if self.texture_memo.len() >= TEXTURE_MEMO_ENTRIES {
                self.texture_memo.clear();
            }
            self.texture_memo.insert(memo_key, (stamp, view));
        }
        Ok(view)
    }

    fn texture_uncached(
        &mut self,
        bus: &mut dyn GpuBus,
        words: [u32; 6],
    ) -> Result<SampledView, String> {
        let fetch = FetchConstant::decode(&words);
        let address = frey_gpu::bus::physical_address(fetch.base);
        if (words[5] >> 9) & 3 == TEXTURE_DIMENSION_2D
            && words[1] & TEXTURE_STACKED != 0
            && self.resolved.contains_key(&address)
        {
            return self.texture_stacked(address, &words, &fetch);
        }
        // A fetch constant of the invalid type (R6xx names type 0 SQ_TEX_VTX_INVALID_TEXTURE):
        // what the GPU returns for it is not documented; zero is our choice and is reported.
        // Fight Night Round 3 samples an unset one weighted by a zero constant in the pass
        // that puts its menu on screen, so failing the draw left the screen black.
        if words[0] & FETCH_TYPE_MASK == FETCH_TYPE_INVALID_TEXTURE
            && (words[5] >> 9) & 3 != TEXTURE_DIMENSION_3D
        {
            self.ignored_note(
                "texture fetch constant of the invalid type (0) sampled as zero (undocumented)",
            );
            return Ok(
                if (words[5] >> 9) & 3 == TEXTURE_DIMENSION_CUBE && is_square_cube(&words) {
                    SampledView::of(&self.blank_cube)
                } else {
                    SampledView::of(&self.blank)
                },
            );
        }
        if (words[5] >> 9) & 3 == TEXTURE_DIMENSION_CUBE && is_square_cube(&words) {
            if let Some(view) = self.resolved_cube(address, fetch.width)? {
                return Ok(view);
            }
            if self.resolved.contains_key(&address) {
                self.ignored_note(
                    "cube texture over a resolve output not square-faced: blank cube",
                );
                return Ok(SampledView::of(&self.blank_cube));
            }
        }
        self.resolve_overwritten(bus, address);
        let packed = fetch.format == FORMAT_8_8_8_8
            && self.resolved.get(&address).is_some_and(|r| {
                r.image.format == vk::Format::R32_SFLOAT
                    && self
                        .packed_depth
                        .get(&address)
                        .is_some_and(|p| p.version == r.version)
            });
        if packed {
            self.packed_depth_uses.entry(address).or_default()[1] += 1;
            let image = &self.packed_depth[&address].image;
            if fetch.width < image.width || fetch.height < image.height {
                return self
                    .cropped_texture(
                        address,
                        &Self::top_left(address, fetch.height),
                        fetch.width,
                        fetch.height,
                        true,
                    )
                    .map(|views| views.view);
            }
            return Ok(SampledView::of(image));
        }
        let mut parts = self.texture_parts(&fetch, address);
        // A CPU write over another output read here drops it (`resolve_overwritten`): looked
        // up again without it
        if let TextureParts::Outputs(list) = &parts {
            let sources: Vec<u32> = list
                .iter()
                .filter_map(|part| match part.source {
                    Source::Live(source) if source != address => Some(source),
                    _ => None,
                })
                .collect();
            let mut dropped = false;
            for source in sources {
                dropped |= self.resolve_overwritten(bus, source);
            }
            if dropped {
                parts = self.texture_parts(&fetch, address);
            }
        }
        if let TextureParts::Outputs(parts) = parts {
            for part in &parts {
                let output = self.source(part.source);
                let (image, aspect, layout) =
                    (output.image.image, output.image.aspect, output.layout);
                if layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                    self.end_pass(PassEnd::ResolveOutputSampled);
                    self.rec.barrier(
                        image,
                        aspect,
                        layout,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    );
                    self.source_mut(part.source).layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                }
            }
            let first = self.source(parts[0].source);
            // The whole output at the address: itself. A texture smaller than the output (its
            // pitch padded: Gears of War's 322-wide bloom in a 352-wide output) or made of
            // rows of outputs: copied together at its size
            // A 7e3 surface resolved as 2:10:10:10 is kept as its values (`float10_alias`); in
            // memory it is its 7e3 bits, and a 2:10:10:10 texture of it reads those (Gears of
            // War 3's final pass decodes the scene's exponent and mantissa itself: given the
            // values its menu came out bright, flat and cyan). Only a draw restoring the surface
            // reads the values (`float10_restoring`)
            let bits = first.float10_alias
                && !self.float10_restoring
                && matches!(
                    fetch.format,
                    FORMAT_2_10_10_10 | FORMAT_2_10_10_10_AS_16_16_16_16
                );
            if bits {
                return self
                    .cropped_texture_with(
                        address,
                        &parts,
                        fetch.width,
                        fetch.height,
                        false,
                        crate::copy::Clamp::Float7e3Bits,
                    )
                    .map(|views| views.view);
            }
            // Gamma channels (sign 3 on X, Y and Z) decode to linear as with textures in memory:
            // Gears of War 3's menu draws a picture into an 8:8:8:8 surface in gamma space and
            // reads its output so (read undecoded the menu came out white)
            let gamma = ((words[0] >> 2) & GAMMA_RGB_MASK) == GAMMA_RGB;
            let whole = parts.len() == 1
                && parts[0].source == Source::Live(address)
                && fetch.width == first.image.width
                && fetch.height == first.image.height;
            let views = if whole {
                Views::of(&first.image)
            } else {
                self.cropped_texture(address, &parts, fetch.width, fetch.height, false)?
            };
            return Ok(self.gamma_view(views, gamma));
        }
        // Elements: 8:8:8:8 texels, or 4×4 blocks of a compressed format
        let (block, element) = texture_source_element(fetch.format).ok_or_else(|| {
            format!(
                "texture format {} ({}x{} at {address:08X})",
                fetch.format, fetch.width, fetch.height
            )
        })?;
        // 1D and 3D textures lay out their size differently and need other image types:
        // dropped (with their draw) before any decoding
        let dimension = (words[5] >> 9) & 3;
        if dimension == TEXTURE_DIMENSION_3D {
            return self.texture_volume(bus, address, &words, &fetch);
        }
        // 1D: a row, sampled as a 2D texture one texel high (Fable II's 512×1 float tables;
        // the second coordinate cannot leave the row). Longer than the 2D size field: not yet
        if dimension == TEXTURE_DIMENSION_1D && fetch.height != 1 {
            return Err(format!(
                "texture dimension 1D, {}x{}",
                fetch.width, fetch.height
            ));
        }
        let (width, height) = (fetch.width, fetch.height);
        if width as u64 * height as u64 * 4 > UPLOAD_BYTES as u64 / 2 {
            return Err(format!(
                "texture {width}x{height} larger than the upload buffer"
            ));
        }
        let pitch = fetch.pitch.max(width);
        let (blocks_x, blocks_y) = (width.div_ceil(block), height.div_ceil(block));
        let pitch_blocks = pitch.div_ceil(block);
        // In u64 with the cube's faces before the limit: a wide pitch times six faces
        // wrapped in u32
        let face_bytes = texture_source_face_bytes(&fetch, block, element);
        // Cube maps: six square faces one after another, each from a 4 KB boundary
        // (assumed; NFS MW's environment map)
        let cube = dimension == TEXTURE_DIMENSION_CUBE && width == height;
        let (faces, face_stride) = if cube {
            (
                crate::context::CUBE_FACES,
                face_bytes.next_multiple_of(u64::from(CUBE_FACE_ALIGNMENT)),
            )
        } else {
            (1, face_bytes)
        };
        let bytes = face_stride * u64::from(faces - 1) + face_bytes;
        if bytes > UPLOAD_BYTES / 2 {
            return Err(format!(
                "texture {width}x{height} ({bytes} bytes) larger than the upload buffer"
            ));
        }
        let (bytes, face_stride) = (bytes as u32, face_stride as u32);
        let (sign, swizzle) = ((words[0] >> 2) & 0xFF, (words[3] >> 1) & 0xFFF);
        let native = faces == 1
            && native_compressed()
            && self.texture_decoder.is_some()
            && native_compressed_format(fetch.format, sign).is_some()
            && self.texture_dump.is_none();
        let single_channel = faces == 1
            && ((element == 1 && !fetch.tiled)
                || fetch.format == FORMAT_32_FLOAT
                || fetch.format == FORMAT_24_8_FLOAT
                || fetch.format == FORMAT_16
                || float_texels(fetch.format).is_some());
        let mip_key = texture_mip_key(&words, width, height, native, !cube && !single_channel);
        let key_words = [
            texture_key_word0(words[0]),
            words[1] & !0x0F00,
            words[2],
            mip_key,
        ];
        let swizzle_key = (words[3] >> 1) & 0xFFF;
        // The dimension (words[5] bits 9-10) keys it too: a 1x1 2D and 1x1x1 3D texture at one
        // address otherwise shared an image view of the wrong type
        let key = (
            address,
            swizzle_key | ((words[5] >> 9) & 3) << 12,
            key_words,
        );
        let existing = self.textures.get(&key);
        let cached =
            existing.is_some_and(|texture| texture.words == key_words && texture.bytes == bytes);
        let reason = if existing.is_none() {
            0
        } else if !cached {
            1
        } else if self.texture_dirty(bus, &key, address, bytes) {
            2
        } else {
            return Ok(SampledView::of(&self.textures[&key].image));
        };
        self.upload_reasons[reason] += 1;
        if reason == 2 {
            self.texture_cache_log.rewritten(key, bytes);
        }
        // A texture inside a resolve output but not at its start is read from memory, which
        // may not hold that output (tiles of bands and float outputs are kept on the GPU):
        // named in the report (black "photo" effects). Looked for when the texture is read,
        // not at each draw of it (every output compared for every texture of every draw)
        if let Some((&base, resolved)) = self.resolved.iter().find(|(&base, r)| {
            address > base && address < base + r.image.width * r.image.height * 4
        }) {
            let note =
                format!(
                "texture {address:08X} ({}x{} format {}) inside resolve output {base:08X} ({}x{})",
                fetch.width, fetch.height, fetch.format, resolved.image.width, resolved.image.height
            );
            self.ignored_note(&note);
        }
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
        let number_format = words[3] & 1;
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
        // Signed BC4/BC5 are applied as signed images (`native_compressed_format`, native path
        // only), other signed or biased components by converting the texels (`texture_sign`);
        // float formats have no use for the field
        let converted = faces == 1 && sign_conversion(fetch.format, sign, native).is_some();
        let applied = (native && compressed_signed(fetch.format, sign)) || converted;
        let fixed_point = crate::texture_sign::element(fetch.format).is_some()
            || frey_gpu::compressed::block_bytes(fetch.format).is_some();
        let sign_ignored =
            fixed_point && sign != 0 && sign & GAMMA_RGB_MASK != GAMMA_RGB && !applied;
        if sign_ignored || (fixed_point && number_format != 0) {
            *self
                .ignored_fetch
                .entry(format!(
                    "format {} sign xyzw {:08b} num_format {number_format}",
                    fetch.format, sign
                ))
                .or_default() += 1;
        }
        // Watched before the copy: a write during or after it shows up at the next check
        self.watch_texture(bus, &key, address, bytes);
        // DXT as native BC images: the guest's bytes read straight into the upload buffer
        if native {
            return self.texture_native(
                bus,
                address,
                &fetch,
                &words,
                key,
                cached,
                (pitch_blocks, blocks_x, blocks_y, element),
                (width, height, swizzle, sign),
                bytes,
            );
        }
        // Kept across uploads too (`texel_scratch`)
        let mut source = std::mem::take(&mut self.source_scratch);
        source.clear();
        source.resize(bytes as usize, 0);
        bus.read_bytes(address, &mut source);
        // FREY_DUMP_TEXTURES: the guest bytes too, as read (`.src`, pitch and tiling as the
        // fetch constant says)
        if let Some(spec) = self
            .texture_dump
            .as_ref()
            .filter(|spec| dump_wanted(spec, address, fetch.format))
        {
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
        // Signed or biased components (`texture_sign`): each texel converted from its stored
        // bits, before any filtering
        if let (Some((bits, compressed)), 1) = (sign_conversion(fetch.format, sign, native), faces)
        {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
            let format = crate::texture_sign::converted_format(bits);
            let signs = crate::texture_sign::signs(sign);
            let (tail_x, tail_y) = packed_base_offset(&words, width, height).unwrap_or((0, 0));
            let mut raw = vec![[0u32; 4]; (width * height) as usize];
            if compressed {
                let (tail_x, tail_y) = (tail_x / 4, tail_y / 4);
                for by in 0..height.div_ceil(4) {
                    for bx in 0..width.div_ceil(4) {
                        let index = if fetch.tiled {
                            tiling::tiled_offset(bx + tail_x, by + tail_y, pitch_blocks, element)
                        } else {
                            by * pitch_blocks + bx
                        } as usize;
                        let data =
                            &source[index * element as usize..(index + 1) * element as usize];
                        let decoded = frey_gpu::compressed::decode_block(fetch.format, data);
                        for (i, texel) in decoded.iter().enumerate() {
                            let (x, y) = (bx * 4 + i as u32 % 4, by * 4 + i as u32 / 4);
                            if x < width && y < height {
                                raw[(y * width + x) as usize] = texel.map(u32::from);
                            }
                        }
                    }
                }
            } else {
                let layout = crate::texture_sign::element(fetch.format).expect("fixed point");
                let bytes = layout.bytes as usize;
                for y in 0..height {
                    for x in 0..width {
                        let index = if fetch.tiled {
                            tiling::tiled_offset(x + tail_x, y + tail_y, pitch, layout.bytes)
                        } else {
                            y * pitch + x
                        } as usize;
                        let mut value = [0u8; 8];
                        value[..bytes].copy_from_slice(&source[index * bytes..(index + 1) * bytes]);
                        raw[(y * width + x) as usize] =
                            crate::texture_sign::raw_components(u64::from_le_bytes(value), &layout);
                    }
                }
            }
            let mut texels = Vec::with_capacity(
                (width * height * crate::texture_sign::converted_bytes(format)) as usize,
            );
            for components in raw {
                crate::texture_sign::push_texel(&mut texels, components, bits, &signs, format);
            }
            // Its own texels: one level, as the other textures uploaded as they are
            self.ignored_note(&format!(
                "texture format {} with signed or biased components or no image format (sign {sign:08b}): converted, base level only",
                fetch.format
            ));
            return self.texture_single_channel(
                &texels, format, false, key, key_words, bytes, cached, &fetch, swizzle,
            );
        }
        // Read as 8:8:8:8 by the paths below: not these
        if always_converted(fetch.format) {
            return Err(format!(
                "texture format {} with {faces} faces (converted as one face only)",
                fetch.format
            ));
        }
        if element == 1 && !fetch.tiled && faces == 1 {
            let pitch = pitch as usize;
            let mut texels = Vec::with_capacity((width * height) as usize);
            for row in source.chunks(pitch).take(height as usize) {
                texels.extend_from_slice(&row[..width as usize]);
            }
            return self.texture_single_channel(
                &texels,
                vk::Format::R8_UNORM,
                true,
                key,
                key_words,
                bytes,
                cached,
                &fetch,
                swizzle,
            );
        }
        // 32-bit float: the words themselves, little-endian after the endian swap (Fable II's
        // 512×1 tables the CPU writes). 24_8 float: each word's depth as a 32-bit float, as the
        // depth resolve outputs it is sampled from on the GPU hold it (`depth_resolve`)
        if matches!(fetch.format, FORMAT_32_FLOAT | FORMAT_24_8_FLOAT) && faces == 1 {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
            let texels = float_word_texels(
                &source,
                (width, height, pitch),
                fetch.tiled,
                fetch.format == FORMAT_24_8_FLOAT,
            );
            return self.texture_single_channel(
                &texels,
                vk::Format::R32_SFLOAT,
                true,
                key,
                key_words,
                bytes,
                cached,
                &fetch,
                swizzle,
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
        // Four (EXPAND) or two (16:16 float) half floats: the texels themselves, in 16-bit
        // order after the endian swap
        if let (Some((texel_bytes, format, replicate)), 1) = (float_texels(fetch.format), faces) {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
            let texel_bytes = texel_bytes as usize;
            let mut texels = Vec::with_capacity(width as usize * height as usize * texel_bytes);
            for y in 0..height {
                for x in 0..width {
                    let index = if fetch.tiled {
                        tiling::tiled_offset(x, y, pitch, texel_bytes as u32)
                    } else {
                        y * pitch + x
                    } as usize;
                    texels
                        .extend_from_slice(&source[index * texel_bytes..(index + 1) * texel_bytes]);
                }
            }
            return self.texture_single_channel(
                &texels, format, replicate, key, key_words, bytes, cached, &fetch, swizzle,
            );
        }
        // DXT on the GPU (`texture_decode`): the bytes as the guest holds them, swapped, untiled
        // and decoded by a compute pass
        let on_gpu = self.texture_decoder.is_some()
            && crate::texture_decode::TextureDecoder::decodes(fetch.format)
            && self.texture_dump.is_none()
            && face_stride % 4 == 0;
        if fetch.format != FORMAT_24_8 && !on_gpu {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
        }
        let (tail_x, tail_y) = match packed_base_offset(&words, width, height) {
            Some((x, y)) => {
                let block = if frey_gpu::compressed::block_bytes(fetch.format).is_some() {
                    4
                } else {
                    1
                };
                (x / block, y / block)
            }
            None => (0, 0),
        };
        if fetch.tiled && packed_tail_unknown(&words, width, height) {
            *self
                .ignored_fetch
                .entry(format!(
                    "base level {width}x{height} in a packed mip tail read at the tile's corner"
                ))
                .or_default() += 1;
        }
        let fresh = !cached;
        let early = fresh || self.texture_writable_early(&key);
        if early {
            self.early_uploads += 1;
        }
        let offset = if on_gpu {
            self.decode_on_gpu(
                source,
                &fetch,
                (tail_x, tail_y),
                (pitch_blocks, blocks_x, blocks_y),
                (face_stride, faces),
                (width, height, swizzle),
                &words,
                early,
            )?
        } else {
            let face_texels = (width * height * 4) as usize;
            // One buffer kept across uploads: a new one each texture went back to the system when
            // freed (scudo released it, 25% of the GPU thread's upload time on Adreno 830) and
            // faulted in again for the next
            let mut texels = std::mem::take(&mut self.texel_scratch);
            texels.clear();
            texels.resize(face_texels * faces as usize, 0);
            let decode_began = crate::frame_costs::now_nanos();
            crate::texture_cpu::Level {
                tiled: fetch.tiled,
                format: fetch.format,
                tail: (tail_x, tail_y),
                pitch_blocks,
                element,
                block,
                width,
                height,
                blocks_x,
                blocks_y,
            }
            .decode_faces(&source, face_stride as usize, &mut texels);
            let swizzle_began = crate::frame_costs::now_nanos();
            self.texture_phases[0] += swizzle_began - decode_began;
            if faces == 1 && env_once!("FREY_CHECK_MIPS").is_some() {
                /// A level this close to the one before it shrunk is taken as found
                const CLOSE: f64 = 12.0;
                let checks = crate::mip_check::check(
                    bus,
                    &words,
                    fetch.format,
                    fetch.endian,
                    fetch.tiled,
                    &texels,
                    width,
                    height,
                );
                for (level, lw, lh, difference) in checks {
                    let entry = self.mip_checks.entry(level).or_default();
                    entry.0 += 1;
                    entry.1 += u32::from(difference < CLOSE);
                    self.mip_worst.push((difference, format!("{address:08x} fmt {} {width}x{height} tiled {} level {level} {lw}x{lh}: {difference:.1}", fetch.format, fetch.tiled)));
                    self.mip_worst.sort_by(|a, b| b.0.total_cmp(&a.0));
                    self.mip_worst.truncate(8);
                }
            }
            {
                let entry = self.texture_formats.entry(fetch.format).or_default();
                entry[0] += 1;
                entry[1] += u64::from(mip_levels(&words, width, height) > 1);
                entry[2] += source.len() as u64;
                entry[3] += texels.len() as u64;
                entry[4] += swizzle_began - decode_began;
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
            if !early {
                // Uploading records copies and barriers: outside any pass
                self.end_pass(PassEnd::TextureUpload);
            }
            let upload_began = crate::frame_costs::now_nanos();
            self.texture_phases[1] += upload_began - swizzle_began;
            self.texture_rgba_bytes += texels.len() as u64;
            let uploaded = self.upload(&texels);
            let image_began = crate::frame_costs::now_nanos();
            self.texture_phases[2] += image_began - upload_began;
            self.texel_scratch = texels;
            self.source_scratch = source;
            let offset = uploaded?;
            offset
        };
        let image_began = crate::frame_costs::now_nanos();
        if !cached {
            self.texture_generation += 1;
            let replaced = self.textures.remove(&key).map(|old| {
                let bytes = old.bytes;
                self.discard_image(old.image);
                bytes
            });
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
            self.texture_generation += 1;
            self.textures.insert(
                key,
                Texture {
                    image,
                    words: key_words,
                    bytes,
                    version: self.watched_version,
                    mips: None,
                },
            );
            let content = bus.physical_bytes(key.0, bytes as usize).map(bytes_hash);
            self.texture_cache_log.put(
                key,
                bytes,
                replaced.map(|old| (crate::texture_cache_log::Replaced::Changed, old)),
                content,
            );
        }
        let texture = &self.textures[&key];
        let (buffer, image, aspect, view, levels) = (
            self.slot.upload.handle(),
            texture.image.image,
            texture.image.aspect,
            SampledView::of(&texture.image),
            texture.image.levels,
        );
        let chain = (levels > 1).then(|| crate::context::MipChain::of(&texture.image));
        self.texture_phases[3] += crate::frame_costs::now_nanos() - image_began;
        let initial_layout = if fresh {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(layers(vk::ImageAspectFlags::COLOR).layer_count(faces))
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        // SAFETY: recording a copy from our upload buffer into the texture
        let upload = move |device: &ash::Device, command: vk::CommandBuffer| unsafe {
            image_barrier(
                device,
                command,
                image,
                aspect,
                initial_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            device.cmd_copy_buffer_to_image(
                command,
                buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            if let Some(chain) = chain {
                crate::context::generate_mips_of(device, command, chain);
            } else {
                image_barrier(
                    device,
                    command,
                    image,
                    aspect,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            }
        };
        self.note_texture_written(&key);
        if early {
            self.rec.early_commands(upload);
        } else {
            self.rec.commands(upload);
        }
        Ok(view)
    }

    /// A DXT texture's level decoded on the GPU (`texture_decode`): its bytes copied as they are
    /// into the upload buffer with room for the texels after them, the compute pass recorded;
    /// the texels' offset, as `upload` gives it
    #[allow(clippy::too_many_arguments)]
    fn decode_on_gpu(
        &mut self,
        source: Vec<u8>,
        fetch: &FetchConstant,
        tail: (u32, u32),
        (pitch_blocks, blocks_x, blocks_y): (u32, u32, u32),
        (face_stride, faces): (u32, u32),
        (width, height, swizzle): (u32, u32, u32),
        words: &[u32; 6],
        early: bool,
    ) -> Result<u64, String> {
        let began = crate::frame_costs::now_nanos();
        let face_texels = (width * height * 4) as u64;
        {
            let entry = self.texture_formats.entry(fetch.format).or_default();
            entry[0] += 1;
            entry[1] += u64::from(mip_levels(words, width, height) > 1);
            entry[2] += source.len() as u64;
            entry[3] += face_texels * u64::from(faces);
        }
        self.texture_rgba_bytes += face_texels * u64::from(faces);
        if !early {
            // Uploading records copies and barriers: outside any pass
            self.end_pass(PassEnd::TextureUpload);
        }
        // One reservation for both: a flush between them would split them over two buffers
        let source_room = (source.len() as u64).next_multiple_of(256);
        let reserved = self.reserve(source_room + face_texels * u64::from(faces));
        let base = match reserved {
            Ok(base) => base,
            Err(error) => {
                self.source_scratch = source;
                return Err(error);
            }
        };
        self.slot.upload.write(base, &source);
        let target = base + source_room;
        let source_words = (source.len() / 4) as u64;
        self.source_scratch = source;
        let device = self.context.vk().clone();
        let buffer = self.slot.upload.handle();
        for face in 0..u64::from(faces) {
            let first_word = face * u64::from(face_stride) / 4;
            let pass = crate::texture_decode::Pass {
                source_word: (base / 4 + first_word) as u32,
                target_word: ((target + face * face_texels) / 4) as u32,
                blocks_x,
                blocks_y,
                width,
                height,
                format: fetch.format,
                swizzle,
                tiled: fetch.tiled,
                tail,
                pitch_blocks,
                endian: fetch.endian,
                words: source_words.saturating_sub(first_word) as u32,
                blocks_only: false,
            };
            let decoder = self.texture_decoder.as_mut().expect("decoding on the GPU");
            let commands = decoder
                .prepare(&device, buffer, pass)
                .ok_or("texture decode: no descriptor set")?;
            if early {
                self.rec.early_commands(commands);
            } else {
                self.rec.commands(commands);
            }
        }
        self.texture_phases[2] += crate::frame_costs::now_nanos() - began;
        Ok(target)
    }

    /// A DXT texture as a native BC image (`native_compressed`) with the guest's own mip levels:
    /// SQ_TEX_5 MIP_ADDRESS holds level 1, levels follow each in a place of power-of-two block
    /// rows and columns (at least 32) aligned to 4 KiB (`mip_check`, checked on GoW and Forza:
    /// FREY_CHECK_MIPS); levels from the packed tail on (smaller side 16 texels and less) are not
    /// read, the image stops before them. The blocks are swapped and untiled by the compute pass
    /// (`texture_decode`, blocks only) and copied into their levels.
    #[allow(clippy::too_many_arguments)]
    fn texture_native(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        fetch: &FetchConstant,
        words: &[u32; 6],
        key: crate::texture_cache_log::Key,
        cached: bool,
        (pitch_blocks, blocks_x, blocks_y, element): (u32, u32, u32, u32),
        (width, height, swizzle, sign): (u32, u32, u32, u32),
        bytes: u32,
    ) -> Result<SampledView, String> {
        let began = crate::frame_costs::now_nanos();
        let format = native_compressed_format(fetch.format, sign)
            .ok_or("native texture of another format")?;
        // Levels read: the base, then the guest's levels until the packed tail
        let mip_address = frey_gpu::bus::physical_address(words[5] & !0xFFF);
        let wanted = mip_levels(words, width, height);
        let packed = words[5] & PACKED_MIPS != 0;
        // (width, height, offset from MIP_ADDRESS) of levels 1..
        let mut mips = Vec::new();
        let mut mip_bytes = 0u32;
        if mip_address != 0 && !in_packed_tail(words, width, height) {
            for level in 1..wanted {
                let (lw, lh) = ((width >> level).max(1), (height >> level).max(1));
                if packed && lw.min(lh) <= 16 {
                    break;
                }
                mips.push((lw, lh, mip_bytes));
                mip_bytes += crate::mip_check::level_bytes(lw, lh, element);
            }
        }
        let levels = 1 + mips.len() as u32;
        // A base level in the packed mip tail starts at its corner of the tile, in blocks
        let tail = match packed_base_offset(words, width, height) {
            Some((x, y)) => (x / 4, y / 4),
            None => (0, 0),
        };
        // Watched before the copy, as the base level (`watch_texture`, done by `texture`)
        let mips_watch = (mip_bytes > 0).then(|| {
            let version = Self::version_then_watch(bus, mip_address, mip_bytes);
            (mip_address, mip_bytes, version)
        });
        {
            let entry = self.texture_formats.entry(fetch.format).or_default();
            entry[0] += 1;
            entry[1] += u64::from(levels > 1);
            entry[2] += u64::from(bytes + mip_bytes);
        }
        // A new image (none under the key, or one of another format or level count), or one
        // this submission neither sampled nor wrote yet: its decode, copy and barriers go into
        // the early command buffer, before the submission's draws, and the open pass goes on
        // (`early_writes`)
        let fresh = !cached
            || self
                .textures
                .get(&key)
                .is_some_and(|t| t.image.format != format || t.image.levels != levels);
        let early = fresh || self.texture_writable_early(&key);
        if early {
            self.early_uploads += 1;
        } else {
            self.end_pass(PassEnd::TextureUpload);
        }
        // Upload space: the base's bytes, the levels' bytes, then each level's blocks in rows
        let level_blocks = |lw: u32, lh: u32| u64::from(lw.div_ceil(4) * lh.div_ceil(4) * element);
        let source_room = u64::from(bytes).next_multiple_of(256);
        let mips_room = u64::from(mip_bytes).next_multiple_of(256);
        let mut targets = vec![0u64];
        let mut blocks_total = level_blocks(width, height).next_multiple_of(256);
        for &(lw, lh, _) in &mips {
            targets.push(blocks_total);
            blocks_total += level_blocks(lw, lh).next_multiple_of(256);
        }
        let base = self.reserve(source_room + mips_room + blocks_total)?;
        // The guest's bytes straight into the upload buffer (one copy, not two)
        let mapped = self.slot.upload.mapped().expect("mapped");
        // SAFETY: reserved space of the mapped upload buffer; the GPU reads it after submission
        unsafe {
            bus.read_bytes(
                address,
                std::slice::from_raw_parts_mut(mapped.add(base as usize), bytes as usize),
            );
            if mip_bytes > 0 {
                bus.read_bytes(
                    mip_address,
                    std::slice::from_raw_parts_mut(
                        mapped.add((base + source_room) as usize),
                        mip_bytes as usize,
                    ),
                );
            }
        }
        // A base level whose memory is all zero: never written. Named in the report
        {
            // SAFETY: the base level was just copied into the reserved upload space
            let base_read =
                unsafe { std::slice::from_raw_parts(mapped.add(base as usize), bytes as usize) };
            if base_read.iter().all(|&byte| byte == 0) {
                self.ignored_note(&format!(
                    "texture {address:08X} {width}x{height} format {}: its base level ({bytes} bytes) is all zero",
                    fetch.format
                ));
            }
        }
        // Levels whose memory is all zero: never written (a mip chain the title has not filled
        // reads as black, and a normal map's as (-1, -1, -1)). Named in the report
        if mip_bytes > 0 {
            // SAFETY: the levels were just copied into the reserved upload space
            let levels_read = unsafe {
                std::slice::from_raw_parts(
                    mapped.add((base + source_room) as usize),
                    mip_bytes as usize,
                )
            };
            if levels_read.iter().all(|&byte| byte == 0) {
                self.ignored_note(&format!(
                    "texture {address:08X} {width}x{height} format {}: its mip levels at {mip_address:08X} ({mip_bytes} bytes) are all zero",
                    fetch.format
                ));
            }
        }
        let first_target = base + source_room + mips_room;
        let source_words = bytes / 4;
        let device = self.context.vk().clone();
        let buffer = self.slot.upload.handle();
        // The passes: the base (with its packed-tail corner), then each level from its place
        let mut passes = vec![crate::texture_decode::Pass {
            source_word: (base / 4) as u32,
            target_word: (first_target / 4) as u32,
            blocks_x,
            blocks_y,
            width,
            height,
            format: fetch.format,
            swizzle: 0,
            tiled: fetch.tiled,
            tail,
            pitch_blocks,
            endian: fetch.endian,
            words: source_words,
            blocks_only: true,
        }];
        for (n, &(lw, lh, offset)) in mips.iter().enumerate() {
            let pitch = crate::mip_check::place_blocks(lw);
            passes.push(crate::texture_decode::Pass {
                source_word: ((base + source_room + u64::from(offset)) / 4) as u32,
                target_word: ((first_target + targets[n + 1]) / 4) as u32,
                blocks_x: lw.div_ceil(4),
                blocks_y: lh.div_ceil(4),
                width: lw,
                height: lh,
                format: fetch.format,
                swizzle: 0,
                tiled: fetch.tiled,
                tail: (0, 0),
                pitch_blocks: pitch,
                endian: fetch.endian,
                words: (mip_bytes - offset) / 4,
                blocks_only: true,
            });
        }
        if !passes.is_empty() {
            let decoder = self.texture_decoder.as_mut().expect("decoding on the GPU");
            let commands = decoder
                .prepare_batch(&device, buffer, passes)
                .ok_or("texture decode: no descriptor set")?;
            if early {
                self.rec.early_commands(commands);
            } else {
                self.rec.commands(commands);
            }
        }
        let image_began = crate::frame_costs::now_nanos();
        self.texture_phases[2] += image_began - began;
        if fresh {
            self.texture_generation += 1;
            let replaced = self.textures.remove(&key).map(|old| {
                let bytes = old.bytes;
                self.discard_image(old.image);
                bytes
            });
            let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
            let replicate = fetch.format == frey_gpu::compressed::FORMAT_DXT5A;
            let image = self
                .context
                .image_levels_mapped(
                    width,
                    height,
                    format,
                    usage,
                    vk::ImageAspectFlags::COLOR,
                    levels,
                    swizzle_mapping(swizzle, replicate),
                )
                .map_err(|e| e.to_string())?;
            self.texture_generation += 1;
            self.textures.insert(
                key,
                Texture {
                    image,
                    words: key.2,
                    bytes,
                    version: self.watched_version,
                    mips: None,
                },
            );
            let content = bus.physical_bytes(key.0, bytes as usize).map(bytes_hash);
            self.texture_cache_log.put(
                key,
                bytes,
                replaced.map(|old| (crate::texture_cache_log::Replaced::Changed, old)),
                content,
            );
        }
        let texture = self.textures.get_mut(&key).expect("made above");
        texture.mips = mips_watch;
        let image = texture.image.image;
        let aspect = texture.image.aspect;
        let view = SampledView::of(&texture.image);
        self.texture_phases[3] += crate::frame_costs::now_nanos() - image_began;
        let initial_layout = if fresh {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        let to_transfer = move |device: &ash::Device, command: vk::CommandBuffer| {
            image_barrier(
                device,
                command,
                image,
                aspect,
                initial_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )
        };
        let mut regions = vec![vk::BufferImageCopy::default()
            .buffer_offset(first_target)
            .image_subresource(layers(vk::ImageAspectFlags::COLOR))
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })];
        for (n, &(lw, lh, _)) in mips.iter().enumerate() {
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(first_target + targets[n + 1])
                    .image_subresource(layers(vk::ImageAspectFlags::COLOR).mip_level(n as u32 + 1))
                    .image_extent(vk::Extent3D {
                        width: lw,
                        height: lh,
                        depth: 1,
                    }),
            );
        }
        // SAFETY: copies from our upload buffer into the texture's levels
        let upload = move |device: &ash::Device, command: vk::CommandBuffer| unsafe {
            to_transfer(device, command);
            device.cmd_copy_buffer_to_image(
                command,
                buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
            image_barrier(
                device,
                command,
                image,
                aspect,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        };
        self.note_texture_written(&key);
        if early {
            self.rec.early_commands(upload);
        } else {
            self.rec.commands(upload);
        }
        self.native_textures += 1;
        Ok(view)
    }

    fn draw_color(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        // Between passes, with draws recorded since the last submission and the GPU done with
        // everything sent: the commands go now. The GPU works through the frame as it is
        // recorded instead of idling until the frame's end, and a title waiting for a result
        // in the same frame (Fable II's render thread spins on occlusion results) waits for
        // less. A busy GPU gets nothing early: submissions follow the GPU's own pace
        // Between passes, with exports on the GPU: finished submissions retired without
        // waiting (the exports' collects their records), so the draws after it need no
        // export check (one per draw while records were pending, most of a frame)
        if self.pass.is_none()
            && self
                .exports_pending
                .first()
                .is_some_and(|record| record.submission < self.submissions)
        {
            self.poll();
        }
        if EARLY_SUBMISSIONS.with(|on| *on)
            && self.pass.is_none()
            && self.draws.saturating_sub(self.draws_at_submit) >= EARLY_SUBMIT_DRAWS
            && self.gpu_idle()
        {
            self.early_submissions += 1;
            self.flush()?;
        }
        // Index lists reused from draw to draw (no allocation per draw)
        let (mut indices, mut words) = (
            std::mem::take(&mut self.index_list),
            std::mem::take(&mut self.index_words),
        );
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
        let mut stages = DrawStages::start();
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
        if self.slot.upload.used() > UPLOAD_BYTES / 2
            || (self.counting_samples
                && (self.slot.queries_ended + 1 >= SAMPLE_QUERIES
                    || self.slot.fails_ended >= SAMPLE_QUERIES))
        {
            self.flush()?;
        }
        let depth = bus.registers().get(reg::RB_DEPTHCONTROL);
        // RB_MODECONTROL DEPTH_ONLY (a2xx rnndb a2xx_rb_edram_mode: COLOR_DEPTH 4, DEPTH_ONLY 5)
        // writes no colour, so RB_COLOR_INFO is not used: only the surface's pitch and samples
        // (RB_SURFACE_INFO) and the depth place
        let target_key = if self.depth_only {
            self.depth_surface(bus)
        } else {
            self.color_target(bus)?
        };
        // A 4x surface's samples lie in EDRAM as the pixels of a surface without MSAA twice as
        // wide and tall. When that wide surface has an image, the draw goes there at twice the
        // scale, each sample a pixel: nothing is copied between the two readings (Beyond Good &
        // Evil HD clears its shadow maps as a 4x surface of half the pitch; Fable II marks the
        // borders of its passes so). Any other reading of the tiles comes by `claim_pass`
        let (target_key, scale) = self.wide_twin(bus, target_key, !self.depth_only);
        self.current_samples = target_key.samples.max(1);
        // Hardware MSAA occlusion queries already count `target_key.samples` per pixel.
        let requested_samples =
            1u32 << ((bus.registers().get(reg::RB_SURFACE_INFO) >> 16) & 3).min(2);
        let sample_scale = (requested_samples / self.current_samples).max(1);
        // Counted here, listed in the report (a string per draw cost an allocation each)
        if !self.depth_only {
            self.target_formats[(target_key.format & 0xF) as usize] += 1;
        }
        let clip_cntl = bus.registers().get(reg::PA_CL_CLIP_CNTL);
        // Polygon offset moves the depth of what clipping left:
        // a draw with an offset and clipping on clips depth by the clip distances on the
        // depth before the offset, with depth clamping on (the offset depth clamped, as the
        // console does) in place of the built-in depth clipping
        let (depth_offset, depth_bias_slope) = self.polygon_offset(bus);
        let clip_unbiased = depth_offset != 0.0 && clip_cntl & CLIP_DISABLE == 0;
        let clip_unbiased = if clip_unbiased
            && (!self.context.device.clip_distance
                || !self.context.device.depth_clamp
                || interpreter_mode() != InterpreterMode::Off)
        {
            self.ignored_note(
                "polygon offset applied before depth clipping (no clip distances or depth clamp, or the interpreter)",
            );
            false
        } else {
            clip_unbiased
        };
        // Bool constants 0x4900.. (8 words), loop constants 0x4908.. (32 words)
        let r = bus.registers();
        let targets_of = |formats: &[u32]| {
            (0..MAX_TARGETS)
                .filter(|&i| formats.contains(&((r.get(reg::COLOR_INFO_REGISTERS[i]) >> 16) & 0xF)))
                .fold(0, |mask, i| mask | 1 << i)
        };
        let (mut float10_targets, mut unorm_targets) = (
            targets_of(&[
                COLOR_2_10_10_10_FLOAT,
                COLOR_2_10_10_10_FLOAT_AS_16_16_16_16,
            ]),
            targets_of(&[COLOR_2_10_10_10, COLOR_2_10_10_10_AS_16_16_16_16]),
        );
        // Restoring a 7e3 float EDRAM surface saved via FORMAT_2_10_10_10 (UE3 / Gears of War
        // saves 2:10:10:10_FLOAT EDRAM as 2:10:10:10 UNORM and draws it back into format 2): on
        // hardware the raw 10-10-10-2 bits round-trip untouched, so keep the 7e3 float range
        // instead of clamping to [0, 1].
        self.float10_restoring = false;
        if unorm_targets != 0 {
            let restoring_float10 = (0..TEXTURE_SLOTS).any(|slot| {
                let base = reg::FETCH_CONSTANTS + slot * 6;
                let word1 = r.get(base + 1);
                let fmt = word1 & 0x3F;
                if fmt != FORMAT_2_10_10_10 && fmt != FORMAT_2_10_10_10_AS_16_16_16_16 {
                    return false;
                }
                let address = frey_gpu::bus::physical_address(word1 & !0xFFF);
                self.resolved
                    .get(&address)
                    .is_some_and(|res| res.float10_alias)
            });
            self.float10_restoring = restoring_float10;
            if restoring_float10 {
                float10_targets |= unorm_targets;
                unorm_targets = 0;
            }
        }
        let patch = if draw.primitive() == primitive::QUAD_PATCH {
            // Quad patches by default (Fable II's terrain shader takes a whole grid cell
            // from each patch index, its two triangles from R1.x: 0 and 2 mirror (u, v);
            // drawn as triangles the cells came out half missing)
            // Hardware tessellation (`crate::tessellation`): quad patches only, translated
            // shaders only (not the interpreter, not a debugging convention)
            let hardware = if self.patch_stages.is_some()
                && debug().patch.is_none()
                && interpreter_mode() == InterpreterMode::Off
            {
                shader::PATCH_HARDWARE
            } else {
                0
            };
            shader::PATCH_ON | debug().patch.unwrap_or(shader::PATCH_QUAD) | hardware
        } else {
            0
        };
        let color_control = r.get(reg::RB_COLORCONTROL);
        let alpha_to_coverage = draw_alpha_to_coverage(self.depth_only, color_control);
        let alpha_function = if !self.depth_only && color_control & ALPHA_TEST_ENABLE != 0 {
            color_control & ALPHA_FUNCTION_MASK
        } else {
            ALPHA_FUNCTION_ALWAYS
        };
        self.control = shader::ControlConstants {
            clip_unbiased_depth: clip_unbiased,
            skip_fixed_alpha_test: alpha_function == ALPHA_FUNCTION_ALWAYS,
            // Hardware-tessellated patches emit up to 1536 vertices per patch index, which
            // cannot be bounded by `3 * indices`; leave their extents as whole surface.
            capture_position: patch & shader::PATCH_HARDWARE == 0
                && self.extents.as_ref().is_some_and(|extents| extents.armed()),
            bools: std::array::from_fn(|i| r.get(BOOL_CONSTANTS + i as u32)),
            loops: std::array::from_fn(|i| r.get(LOOP_CONSTANTS + i as u32)),
            float10_targets,
            unorm_targets,
            // Debugging (env FREY_PATCH=<bits>, `shader::PATCH_*`) while the convention is settled
            patch,
            // SQ_PROGRAM_CNTL PARAM_GEN (bit 18): the pixel's position loaded into register
            // SQ_CONTEXT_MISC PARAM_GEN_POS (bits 8-15) of the pixel shader (a2xx rnndb)
            param_gen: if r.get(frey_gpu::registers::SQ_PROGRAM_CNTL) & PARAM_GEN != 0 {
                ((r.get(reg::SQ_CONTEXT_MISC) >> 8) & 0xFF) + 1
                    | if r.get(reg::PA_SU_VTX_CNTL) & PIX_CENTER_OPENGL != 0 {
                        shader::PARAM_GEN_OPENGL_CENTER
                    } else {
                        0
                    }
                    | if draw.primitive() == primitive::POINT_LIST {
                        shader::PARAM_GEN_POINT_COORD
                    } else {
                        0
                    }
            } else {
                0
            },
            // SQ_PROGRAM_CNTL PS_EXPORT_MODE (bits 27-30) bit 0: the pixel shader's depth export
            // is the depth (inferred: Gears of War 3 sets mode 3 for its depth downsampling pass
            // and 0 for occlusion boxes drawn with the same shader; freedreno writes 2 for
            // shaders without depth)
            depth_export: r.get(frey_gpu::registers::SQ_PROGRAM_CNTL) & PS_EXPORT_DEPTH != 0,
        };
        // Depth clamping on: clipping disabled, or depth clipped by the clip distances
        let clip_disabled = clip_cntl & CLIP_DISABLE != 0 || clip_unbiased;
        stages.mark(0);
        let vertex = match self.shader(
            draw.vertex_shader,
            draw.vertex_hash,
            Stage::Vertex,
            0,
            (0, 0),
            clip_disabled,
            self.control,
        ) {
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
                        (0..4)
                            .map(|i| r.get(reg::FLOAT_CONSTANTS + 4 * c + i))
                            .collect()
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
        stages.mark(1);
        let translated = |renderer: &Self, vertex: u64| {
            renderer.shaders[&vertex]
                .as_ref()
                .ok()
                .map(|shader| (shader.translated.memexport, shader.translated.tessellated))
        };
        // A tessellated patch shader exporting memory has no vertex index to export by: it
        // is translated as the CPU-grid vertex shader instead
        let vertex = if translated(self, vertex) == Some((true, true)) {
            self.control.patch &= !shader::PATCH_HARDWARE;
            self.shader(
                draw.vertex_shader,
                draw.vertex_hash,
                Stage::Vertex,
                0,
                (0, 0),
                clip_disabled,
                self.control,
            )?
        } else {
            vertex
        };
        let tessellated = translated(self, vertex).is_some_and(|(_, tessellated)| tessellated);
        let exporting = self.shaders[&vertex]
            .as_ref()
            .is_ok_and(|shader| shader.translated.memexport);
        stages.mark(2);
        let interpolants = self.shaders[&vertex]
            .as_ref()
            .expect("ok")
            .translated
            .interpolants;
        // Depth-only draws with PS_EXPORT_MODE == 0 correspond to D3D9 SetPixelShader(NULL):
        // the command stream leaves the previous draw's pixel shader loaded, which may contain
        // alpha-test KILL instructions that would otherwise discard opaque depth/stencil/occlusion
        // fragments (e.g. Gears of War 3 shadow-map, stencil-mask, and Z-prepass draws).
        let null_pixel = self.depth_only
            && bus.registers().get(frey_gpu::registers::SQ_PROGRAM_CNTL) & PS_EXPORT_MODE_MASK == 0;
        let pixel = if null_pixel {
            self.control.param_gen = 0;
            self.shader(
                &shader::NULL_PIXEL_SHADER,
                self.null_pixel_hash,
                Stage::Pixel,
                0,
                (0, 0),
                alpha_to_coverage,
                self.control,
            )?
        } else {
            // Determine 3D and cube texture dimensions from the shader's texture fetch constants
            // before translating and pre-building its pipeline library part, so cube/3D shaders
            // do not trigger a throwaway (0, 0) translation and compilation.
            let mut kinds = (0u32, 0u32);
            let control = self.control;
            let registers = bus.registers();
            let textures_used = self
                .textures_used
                .entry(draw.pixel_hash)
                .or_insert_with(|| shader::texture_constants_used(draw.pixel_shader));
            for &(constant, cond) in textures_used.iter() {
                if let Some((addr, expected)) = cond {
                    if control.bool(addr) != expected {
                        continue;
                    }
                }
                let base = reg::FETCH_CONSTANTS + 6 * constant;
                match (registers.get(base + 5) >> 9) & 3 {
                    TEXTURE_DIMENSION_3D => kinds.0 |= 1 << constant,
                    // A stacked 2D texture of a resolve output is sampled as a volume of its slices
                    // (`texture_stacked`); one in memory stays a 2D texture as before
                    TEXTURE_DIMENSION_2D
                        if registers.get(base + 1) & TEXTURE_STACKED != 0
                            && self.resolved.contains_key(&frey_gpu::bus::physical_address(
                                registers.get(base + 1) & !0xFFF,
                            )) =>
                    {
                        kinds.0 |= 1 << constant
                    }
                    TEXTURE_DIMENSION_CUBE => {
                        let words: [u32; 6] =
                            std::array::from_fn(|i| registers.get(base + i as u32));
                        if is_square_cube(&words) {
                            kinds.1 |= 1 << constant;
                        }
                    }
                    _ => {}
                }
            }
            self.shader(
                draw.pixel_shader,
                draw.pixel_hash,
                Stage::Pixel,
                interpolants,
                kinds,
                alpha_to_coverage,
                self.control,
            )?
        };
        // Debugging (env FREY_LOG_DRAW_TEXTURES=<draw>): each texture that draw binds, its fetch
        // words and where its image comes from (a resolve output kept on the GPU, or memory)
        static LOG_TEXTURES: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        // Debugging (env FREY_LOG_FRAME_TEXTURES=<frame>): the same for every draw of that frame
        static LOG_FRAME: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let log_textures = *LOG_TEXTURES.get_or_init(|| {
            std::env::var("FREY_LOG_DRAW_TEXTURES")
                .ok()
                .and_then(|v| v.parse().ok())
        }) == Some(self.draws)
            || *LOG_FRAME.get_or_init(|| {
                std::env::var("FREY_LOG_FRAME_TEXTURES")
                    .ok()
                    .and_then(|v| v.parse().ok())
            }) == Some(self.frames);
        if log_textures {
            // Vertex fetch constant 0's first words as floats (screen rectangles' corners)
            let (w0, w1) = (
                bus.registers().get(reg::FETCH_CONSTANTS),
                bus.registers().get(reg::FETCH_CONSTANTS + 1),
            );
            let words = ((w1 & 0xFF_FFFC) >> 2).min(64);
            let floats: Vec<f32> = (0..words)
                .map(|i| {
                    f32::from_bits(
                        bus.read_physical(frey_gpu::bus::physical_address(w0 & !3) + 4 * i),
                    )
                })
                .collect();
            eprintln!(
                "draw {} vertex constant 0 {w0:08X} {w1:08X}: {floats:?}",
                self.draws
            );
            eprintln!(
                "draw {} vs {:08x} ps {:08x} surface {:08X} color {:08X}",
                self.draws,
                draw.vertex_hash >> 32,
                draw.pixel_hash >> 32,
                bus.registers().get(reg::RB_SURFACE_INFO),
                bus.registers().get(reg::RB_COLOR_INFO)
            );
            let textures: &[u32] = match &self.shaders[&pixel] {
                Ok(shader) => &shader.translated.textures,
                Err(_) => &[],
            };
            for &constant in textures {
                let words: [u32; 6] = std::array::from_fn(|i| {
                    bus.registers()
                        .get(reg::FETCH_CONSTANTS + 6 * constant + i as u32)
                });
                let address = words[1] & 0xFFFF_F000;
                let width = (words[2] & 0x1FFF) + 1;
                let height = ((words[2] >> 13) & 0x1FFF) + 1;
                let source = match self.resolved.get(&address) {
                    Some(output) => format!(
                        "the resolve output there ({}x{} {:?})",
                        output.image.width, output.image.height, output.image.format
                    ),
                    None => match self.resolved.iter().find(|(&base, r)| {
                        address > base && address < base + r.image.width * r.image.height * 4
                    }) {
                        Some((&base, r)) => format!(
                            "memory, inside the resolve output {base:08X} ({}x{})",
                            r.image.width, r.image.height
                        ),
                        None => "memory (no resolve output there)".to_string(),
                    },
                };
                eprintln!(
                    "draw {} t{constant}: {address:08X} {width}x{height} format {} words {words:08X?}: from {source}",
                    self.draws,
                    words[1] & 0x3F
                );
            }
            let mut constant = |index: u32| -> Vec<f32> {
                (0..4)
                    .map(|component| {
                        f32::from_bits(bus.registers().get(
                            reg::FLOAT_CONSTANTS
                                + shader::STAGE_CONSTANTS * 4
                                + index * 4
                                + component,
                        ))
                    })
                    .collect()
            };
            let (c0, c31, c255) = (constant(0), constant(31), constant(255));
            eprintln!(
                "draw {} pixel constants c0 {c0:?} c31 {c31:?} c255 {c255:?}",
                self.draws
            );
        }
        stages.mark(3);
        self.synchronize_draw_exports(bus, draw, (vertex, pixel), exporting, &mut stages)?;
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
                r.get(reg::SQ_VS_CONST),
                r.get(reg::SQ_PS_CONST),
                r.get(reg::RB_COLORCONTROL),
                f32::from_bits(r.get(reg::RB_ALPHA_REF)),
                r.get(reg::RB_BLEND_CONTROL),
                r.get(reg::RB_COLOR_INFO),
                (0x2000..0x2010).map(|i| r.get(i)).collect::<Vec<_>>(),
                r.get(reg::RB_COLOR_MASK),
                r.get(reg::PA_SU_SC_MODE_CNTL),
                r.get(reg::RB_DEPTHCONTROL),
                f32::from_bits(r.get(reg::PA_SU_POLY_OFFSET_FRONT_SCALE)),
                f32::from_bits(r.get(reg::PA_SU_POLY_OFFSET_FRONT_OFFSET)),
                f32::from_bits(r.get(reg::PA_SU_POLY_OFFSET_BACK_SCALE)),
                f32::from_bits(r.get(reg::PA_SU_POLY_OFFSET_BACK_OFFSET)),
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
            && !self
                .log
                .iter()
                .any(|line| line.starts_with("three-texture"))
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
        stages.mark(8);
        let PreparedList {
            topology,
            maximum: maximum_index,
            lowest: lowest_index,
            range: cached_indices,
        } = self.prepared_indices(bus, draw, exporting, tessellated, index_words, index_list)?;
        stages.mark(9);
        let indices: &Vec<u32> = index_list;
        if indices.is_empty() && cached_indices.is_none() {
            self.ignored_note(&format!(
                "draw without indices skipped (primitive {})",
                draw.primitive()
            ));
            return Ok(());
        }
        // `geometry::indices` marks rectangle lists with the patch topology; tessellated
        // patches have it for real
        let rectangles = topology == vk::PrimitiveTopology::PATCH_LIST && !tessellated;
        let topology = if rectangles {
            vk::PrimitiveTopology::TRIANGLE_LIST
        } else {
            topology
        };
        let _ = depth;
        let colorcontrol = color_control;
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
        // The targets of the pass the draw goes into: its own, or for a depth-only draw those
        // of the open pass on its depth image
        if self.depth_only {
            // No colour targets of its own: it goes into the open pass on the same depth image,
            // its pipeline with that pass's colour formats and attachment count, all masked
            // off (VUID-vkCmdDraw-colorAttachmentCount-06179, -dynamicRenderingUnusedAttachments-08910).
            // Not VK_FORMAT_UNDEFINED for them, which unused attachments allow (08911): Turnip
            // takes a pipeline with every colour format undefined as one without colour
            // attachments (tu_pipeline.cc bakes an empty blend state into it), and with such
            // pipelines among the draws of Fable II's 2x MSAA scene pass half its snowflakes
            // and its hair strands went missing. Without such a pass it opens a pass of the
            // depth alone, its pipeline without colour attachments
            let depth_base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
            let depth_key = (
                depth_base,
                target_key.pitch,
                target_key.samples.max(1),
                target_key.msaa,
            );
            let open = self
                .pass
                .filter(|&open| self.open_pass_is(open, depth_key))
                .map(|(open, _)| open);
            self.passes_kept_for_fewer_targets += open.is_some() as u64;
            (keys, targets) = depth_only_targets(open);
        } else {
            for index in 0..targets as usize {
                // The pass has one sample layout: a 4x surface aliased as 1x expands every
                // attachment, not just RT0. A narrow MRT otherwise clips the entire render
                // area to half its width (Forza's screen-wide lighting mask clear).
                let mut key = self.color_target_at(bus, index)?;
                key.pitch *= scale;
                key.samples = target_key.samples;
                key.msaa = target_key.msaa;
                if keys[..index].contains(&Some(key)) {
                    targets = index as u32;
                    break;
                }
                keys[index] = Some(key);
            }
        }
        let color_mask = color_mask & ((1u32 << (4 * targets)) - 1);
        let blend = if colorcontrol & (1 << 5) != 0 {
            [0; MAX_TARGETS]
        } else {
            let registers = bus.registers();
            std::array::from_fn(|target| {
                let mask = (color_mask >> (4 * target)) & 0xF;
                blend_control_for_mask(registers.get(reg::BLEND_REGISTERS[target]), mask)
            })
        };
        // Debugging (env FREY_LOG_FRAME_DRAWS=<frame>): the images each draw of that frame
        // goes into (after `edram_alias`)
        if debug().frame_draws == Some(self.frames) {
            let images: Vec<String> = keys
                .iter()
                .take(targets as usize)
                .flatten()
                .map(|key| {
                    let size = self
                        .targets
                        .get(key)
                        .map(|t| (t.image.width, t.image.height, t.drawn_height));
                    format!(
                        "{:03X}/{}/{}x{} {size:?}",
                        key.base, key.pitch, key.format, key.samples
                    )
                })
                .collect();
            eprintln!("frame draw targets: scale {scale} mask {color_mask:04X} {images:?}");
        }
        let formats = pipeline_attachment_formats(keys);
        if clip_cntl & 0x3F != 0 {
            self.ignored_note("reg::PA_CL_CLIP_CNTL user clip planes enabled (ignored)");
        }
        if clip_cntl & ((1 << 26) | (1 << 27)) != 0 {
            self.ignored_note("reg::PA_CL_CLIP_CNTL ZCLIP_NEAR/FAR_DISABLE (ignored)");
        }
        if clip_cntl & CLIP_DISABLE == 0 && clip_cntl & (1 << 19) == 0 {
            self.ignored_note(
                "reg::PA_CL_CLIP_CNTL OpenGL [-1,1] clip space (DX_CLIP_SPACE_DEF=0)",
            );
        }
        let vs_const_base = bus.registers().get(reg::SQ_VS_CONST) & 0x1FF;
        let ps_const_base = bus.registers().get(reg::SQ_PS_CONST) & 0x1FF;
        if vs_const_base != 0 || (ps_const_base != 0 && ps_const_base != shader::STAGE_CONSTANTS) {
            self.ignored_note(
                "reg::SQ_VS_CONST / reg::SQ_PS_CONST non-default constant window base",
            );
        }
        if alpha_to_coverage && target_key.samples == 1 {
            self.ignored_note("reg::RB_COLORCONTROL ALPHA_TO_MASK_ENABLE on 1x MSAA fallback");
        }
        let key = PipelineKey {
            formats,
            clip_disabled,
            samples: target_key.samples.max(1),
            vertex,
            pixel,
            blend,
            targets,
            color_mask,
            alpha_to_coverage,
            // Rectangles have no facing to cull
            cull: if rectangles {
                0
            } else {
                bus.registers().get(reg::PA_SU_SC_MODE_CNTL) & 0x7
            },
            topology: topology.as_raw(),
            depth: bus.registers().get(reg::RB_DEPTHCONTROL)
                & (DEPTH_ENABLE | DEPTH_WRITE | 0x70 | STENCIL_FIELDS),
        };
        // Debugging (env FREY_DEBUG_RASTER): "nocull" draws both faces, "always" passes
        // every depth test
        let mut key = key;
        // FREY_DEBUG_RASTER_VS=<hash prefix>[,<prefix>...]: only those vertex shaders' draws
        if let Some(debug) = debug().raster.as_ref().filter(|_| {
            env_once!("FREY_DEBUG_RASTER_VS").is_none_or(|prefixes| {
                let hash = format!("{:016x}", draw.vertex_hash);
                prefixes.split(',').any(|prefix| hash.starts_with(prefix))
            })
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
        static SHOW_HASH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let show_hash = SHOW_HASH.get_or_init(|| std::env::var("FREY_PS_SHOW_HASH").ok());
        if show_hash
            .as_ref()
            .is_some_and(|prefix| format!("{:016x}", draw.pixel_hash).starts_with(prefix.as_str()))
        {
            key.blend = [0; MAX_TARGETS];
        }
        // Culling, depth, stencil and the exact topology are set at the draw (`dynamic_state`):
        // the pipelines leave them out of their key
        let raster = crate::dynamic_state::Raster {
            cull: key.cull,
            depth: key.depth,
            topology: topology.as_raw(),
        };
        // Slots past the targets (unused attachments) neither blend nor write: masks 0
        let own = key.targets as usize;
        let blend_state = crate::dynamic_state::Blend {
            blend: std::array::from_fn(|target| if target < own { key.blend[target] } else { 0 }),
            color_mask: key.color_mask & (((1u64 << (4 * own)) - 1) as u32),
            targets: self.context.device.eds3.color_slots(key.targets) as u32,
        };
        let depth_clamp_draw = key.clip_disabled && self.context.device.depth_clamp;
        let eds3 = self.context.device.eds3;
        let (key, topology) = if crate::dynamic_state::enabled() {
            let class = crate::dynamic_state::topology_class(topology);
            let mut key = PipelineKey {
                cull: 0,
                depth: 0,
                topology: class.as_raw(),
                ..key
            };
            if eds3.blend {
                key.blend = [0; MAX_TARGETS];
                key.color_mask = 0;
            }
            if eds3.alpha_to_coverage {
                key.alpha_to_coverage = false;
            }
            if eds3.depth_clamp {
                key.clip_disabled = false;
            }
            (key, class)
        } else {
            (key, topology)
        };
        let scissor = Self::draw_scissor(bus.registers(), target_key.pitch, scale);
        let empty_scissor = scissor.extent.width == 0 || scissor.extent.height == 0;
        let log_pixel_key = env_once!("FREY_LOG_PIXEL_KEY");
        let log_draw_index = env_once!("FREY_LOG_DRAW_INDEX");
        // No raster work can reach the recorder with this scissor. Shader checks, export
        // synchronization and colour/depth alias bookkeeping have already run.
        if empty_scissor
            && !exporting
            && self.log_left == 0
            && log_pixel_key.is_none()
            && log_draw_index.is_none()
            && self.texture_dump.is_none()
            && !debug().log_dropped_draws
            && debug().dump_draw.is_none()
            && debug().skip_texture.is_none()
        {
            self.note_empty_scissor(bus.registers(), draw, exporting);
            return Ok(());
        }
        let mut position_cull_late = None;
        if !empty_scissor
            && !exporting
            && !tessellated
            && matches!(
                draw.primitive(),
                primitive::TRIANGLE_LIST | primitive::TRIANGLE_STRIP | primitive::TRIANGLE_FAN
            )
            && interpreter_mode() == InterpreterMode::Off
            && self.extents.is_none()
            && self.renderdoc.is_none()
            && self.log_left == 0
            && log_pixel_key.is_none()
            && log_draw_index.is_none()
            && !self.logging_samples()
            && self.texture_dump.is_none()
            && !debug().log_dropped_draws
            && debug().dump_draw.is_none()
            && debug().dump_after_draw.is_none()
            && debug().skip_texture.is_none()
            && env_once!("FREY_SPIRV_REPLACE").is_none()
            && env_once!("FREY_VS_TRACE").is_none()
            && env_once!("FREY_PS_TRACE").is_none()
            && !self.shaders[&pixel]
                .as_ref()
                .is_ok_and(|shader| shader.translated.memexport)
        {
            let (transform, viewport, snap, _) = Self::transform(
                bus,
                target_key.pitch as f32,
                TARGET_HEIGHT as f32,
                scale as f32,
                target_key.samples,
            );
            if snap[0] != 0.0
                && self
                    .position_bounds
                    .misses(bus, draw, viewport, snap, transform[0], scissor)
            {
                // If this draw would initialize a pass, apply clears, or start a query,
                // let the normal path record those operations before dropping its geometry.
                let r = bus.registers();
                let depth_base = r.get(reg::RB_DEPTH_INFO) & 0xFFF;
                let depth_key = (
                depth_base,
                target_key.pitch,
                target_key.samples.max(1),
                target_key.msaa,
            );
                let write_mask = r.get(reg::RB_COLOR_MASK);
                let color_encoding_changes = !self.depth_only
                    && keys.iter().enumerate().any(|(i, target)| {
                        let Some(target) = target else { return false };
                        let bit = 1 << i;
                        let float10 = self.control.float10_targets & bit != 0;
                        let writes = (write_mask >> (4 * i)) & 0xF != 0;
                        writes
                            && (float10 || self.control.unorm_targets & bit != 0)
                            && self
                                .targets
                                .get(target)
                                .is_none_or(|entry| entry.has_float10 != float10)
                    });
                let blocked = [
                    has_pending_attachment_clear(
                        &keys,
                        depth_key,
                        self.pass_height,
                        &self.pending_clears,
                        &self.pending_depth_clears,
                    ),
                    !self.open_pass_is((keys, depth_base), depth_key)
                        || (self.pass_tessellated != tessellated
                            && env_once!("FREY_TESS_PASS").is_some()),
                    scissor.offset.y as u32 + scissor.extent.height > self.pass_height,
                    self.counting_samples && self.slot.open_query_scale != Some(sample_scale),
                    color_encoding_changes,
                ];
                if !blocked.contains(&true) {
                    self.position_culled[0][0] += 1;
                    self.position_culled[0][1] += u64::from(draw.count());
                    return Ok(());
                }
                position_cull_late = Some(blocked);
            }
        }
        stages.mark(10);
        let pipeline = self.pipeline(key, topology)?;
        // A pipeline still being made: drawn by the interpreter meanwhile ("only": always)
        let try_interpreter = match interpreter_mode() {
            InterpreterMode::Off => false,
            InterpreterMode::Only => true,
            InterpreterMode::Hybrid => {
                matches!(pipeline, crate::pipeline_pool::PipelineRef::Pending(_))
            }
        } && interpreter_draw_range()
            .is_none_or(|range| range.contains(&self.draws))
            && interpreter_shader_filter().is_none_or(|prefixes| {
                let (vs, ps) = (
                    format!("{:016x}", draw.vertex_hash),
                    format!("{:016x}", draw.pixel_hash),
                );
                prefixes
                    .iter()
                    .any(|p| vs.starts_with(p.as_str()) || ps.starts_with(p.as_str()))
            });
        // Debugging (env FREY_LOG_PIXEL_KEY=<key prefix>@<frame>): every draw of that frame whose
        // pixel shader part key starts with the prefix, with what makes it costly on the GPU
        if let Some(spec) = log_pixel_key {
            let (prefix, frame) = spec.split_once('@').unwrap_or((&spec[..], "0"));
            if frame.parse() == Ok(self.frames) && format!("{:016x}", key.pixel).starts_with(prefix)
            {
                let r = bus.registers();
                eprintln!(
                    "pixel key draw: frame {} draw {} vs key {:016x} primitive {} count {} source {} point size reg {:08x} minmax {:08x} program cntl {:08x} depth control {:08x} query open {} color mask {:x} targets {} formats {:?} | vte {:08x} window scissor {:08x}/{:08x}",
                    self.frames, self.draws, key.vertex, draw.primitive(), draw.count(), draw.source_select(),
                    r.get(reg::PA_SU_POINT_SIZE), r.get(reg::PA_SU_POINT_MINMAX), r.get(frey_gpu::registers::SQ_PROGRAM_CNTL), r.get(reg::RB_DEPTHCONTROL), self.slot.open_query_scale.is_some(), key.color_mask, key.targets, key.formats,
                    r.get(reg::PA_CL_VTE_CNTL), r.get(reg::PA_SC_WINDOW_SCISSOR_TL), r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
                );
                static LISTED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !LISTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    use frey_gpu::shader::disasm::{disassemble, Stage as DisasmStage};
                    eprintln!(
                        "pixel key draw vertex shader:\n{}",
                        disassemble(draw.vertex_shader, DisasmStage::Vertex)
                    );
                }
            }
        }
        // Debugging (env FREY_LOG_DRAW_INDEX=n,m,...): the shaders of those draws
        if let Some(list) = log_draw_index {
            let listed = list.split(',').any(|n| match n.split_once('-') {
                Some((a, b)) => {
                    a.parse().is_ok_and(|a: u64| a <= self.draws)
                        && b.parse().is_ok_and(|b: u64| self.draws < b)
                }
                None => n.parse() == Ok(self.draws),
            });
            if listed {
                eprintln!(
                    "draw {}: vs {:016x} ps {:016x} (keys {:016x}/{:016x}) blend {:08x?} mask {:x} a2c {} formats {:?} depth {:x} raster depth {:x} targets {} float10 {:x} unorm {:x} memexport vs {:?} ps {:?}",
                    self.draws, draw.vertex_hash, draw.pixel_hash, key.vertex, key.pixel, key.blend, key.color_mask, key.alpha_to_coverage, key.formats, key.depth, raster.depth, key.targets, self.control.float10_targets, self.control.unorm_targets,
                    self.shaders.get(&key.vertex).map(|s| s.as_ref().map(|s| s.translated.memexport).ok()),
                    self.shaders.get(&key.pixel).map(|s| s.as_ref().map(|s| s.translated.memexport).ok())
                );
            }
        }
        let effective_pixel_hash = if null_pixel {
            self.null_pixel_hash
        } else {
            draw.pixel_hash
        };
        let interpreted = try_interpreter
            .then(|| self.interpreter_pipeline(key, topology, effective_pixel_hash))
            .flatten();
        let (pipeline, programs) = select_draw_pipeline(pipeline, interpreted);
        stages.mark(11);
        // Both shader paths use the same vertex and pixel constant bindings. Each binding
        // must cover its full block while only the vectors its stage reads are written.
        let (vertex_constants_offset, pixel_constants_offset) = {
            let info = |key: u64| {
                self.shaders[&key]
                    .as_ref()
                    .map_or((0, [0u64; 4], 0u32), |shader| {
                        (
                            shader.translated.constants,
                            shader.translated.constants_used,
                            shader.translated.texture_mask,
                        )
                    })
            };
            let (vertex_read, vertex_used, vertex_tex_mask) = info(vertex);
            let (pixel_read, pixel_used, pixel_tex_mask) = info(pixel);
            let registers = bus.registers();
            let shader_lod_bias = self.context.device.sampler_lod_bias_in_shader.is_some();
            let fetch_texture_uniform = |constant: usize| {
                let base = reg::FETCH_CONSTANTS + constant as u32 * 6;
                let mut gains = fetch_gain_bits(
                    registers.get(base),
                    registers.get(base + 1),
                    registers.get(base + 3),
                );
                if shader_lod_bias {
                    crate::sampler_cache::pack_sampler_lod_bias(
                        &mut gains,
                        registers.get(base + 4),
                    );
                }
                gains
            };
            // The alpha test and render target format masks share PIXEL_ALPHA_TEST_VECTOR.
            let reference = f32::from_bits(registers.get(reg::RB_ALPHA_REF));
            let test = [
                alpha_function as f32,
                reference,
                self.control.float10_targets as f32,
                self.control.unorm_targets as f32,
            ]
            .map(f32::to_bits);
            let color_bias: [u32; MAX_TARGETS] = std::array::from_fn(|i| {
                if self.depth_only {
                    1.0f32.to_bits()
                } else {
                    color_exp_scale(registers.get(reg::COLOR_INFO_REGISTERS[i])).to_bits()
                }
            });
            let vertex_constants = registers.range(reg::FLOAT_CONSTANTS, vertex_read * 4);
            let pixel_constants = registers.range(
                reg::FLOAT_CONSTANTS + shader::STAGE_CONSTANTS * 4,
                pixel_read * 4,
            );
            let writes = registers.constant_writes();
            let dirty = registers.take_constant_dirty();
            let stage_words = shader::STAGE_CONSTANTS * 4;
            let mut last = self.last_constants.take().unwrap_or_else(|| LastConstants {
                vertex: crate::constant_blocks::StageBlock::new(),
                pixel: crate::constant_blocks::StageBlock::new(),
                test: [u32::MAX; 4],
                color_bias: [u32::MAX; 4],
            });
            let vertex_asked = crate::constant_blocks::Asked {
                submission: self.submissions,
                writes: writes[0],
                written: &dirty[..4],
                constants: registers.range(reg::FLOAT_CONSTANTS, stage_words),
                vectors: &vertex_used,
                textures: vertex_tex_mask,
            };
            let pixel_asked = crate::constant_blocks::Asked {
                submission: self.submissions,
                writes: writes[1],
                written: &dirty[4..8],
                constants: registers.range(reg::FLOAT_CONSTANTS + stage_words, stage_words),
                vectors: &pixel_used,
                textures: pixel_tex_mask,
            };
            // The alpha test and the colour bias lie in the pixel block: another value of
            // them, another block
            if last.test != test || last.color_bias != color_bias {
                last.pixel = crate::constant_blocks::StageBlock::new();
                last.test = test;
                last.color_bias = color_bias;
            }
            let vertex_answer = last.vertex.serves(&vertex_asked, fetch_texture_uniform);
            let pixel_answer = last.pixel.serves(&pixel_asked, fetch_texture_uniform);
            if vertex_answer.serves && pixel_answer.serves {
                self.constants_reused += 1;
                if vertex_answer.by_equal_values || pixel_answer.by_equal_values {
                    self.constants_reused_by_values += 1;
                }
            } else {
                self.constant_stage_changes
                    [(!vertex_answer.serves) as usize + 2 * (!pixel_answer.serves) as usize] += 1;
            }
            if !vertex_answer.serves {
                let vertex_advance = if vertex_tex_mask != 0 {
                    let max_tex = 32 - vertex_tex_mask.leading_zeros();
                    u64::from(shader::TEXTURE_GAIN_FIRST + max_tex) * 16
                } else {
                    u64::from(vertex_read.max(1)) * 16
                };
                let offset = self
                    .reserve_with_tail(vertex_advance, u64::from(shader::UNIFORM_VECTORS) * 16)?;
                self.constant_blocks += 1;
                let mut m = vertex_tex_mask;
                while m != 0 {
                    let c = m.trailing_zeros() as usize;
                    m &= m - 1;
                    self.slot.upload.write(
                        offset + u64::from(shader::TEXTURE_GAIN_FIRST + c as u32) * 16,
                        word_bytes(&last.vertex.texture_gains[c]),
                    );
                }
                let written = self.write_constant_runs(
                    offset,
                    vertex,
                    vertex_constants,
                    &mut last.vertex.data[..],
                );
                self.constant_words += written;
                self.constant_stage_words[0] += written;
                last.vertex.wrote(&vertex_asked, offset);
            }
            if !pixel_answer.serves {
                let pixel_advance = if pixel_read > 0 {
                    u64::from(shader::PIXEL_STAGE_FIRST + pixel_read) * 16
                } else if pixel_tex_mask != 0 {
                    let max_tex = 32 - pixel_tex_mask.leading_zeros();
                    u64::from(shader::PIXEL_TEXTURE_GAIN_FIRST + max_tex) * 16
                } else {
                    u64::from(shader::PIXEL_TEXTURE_GAIN_FIRST) * 16
                };
                let offset = self.reserve_with_tail(
                    pixel_advance,
                    u64::from(shader::PIXEL_UNIFORM_VECTORS) * 16,
                )?;
                self.constant_blocks += 1;
                self.slot.upload.write(
                    offset + u64::from(shader::PIXEL_ALPHA_TEST_VECTOR) * 16,
                    word_bytes(&last.test),
                );
                self.slot.upload.write(
                    offset + u64::from(shader::PIXEL_COLOR_BIAS_VECTOR) * 16,
                    word_bytes(&last.color_bias),
                );
                let mut m = pixel_tex_mask;
                while m != 0 {
                    let c = m.trailing_zeros() as usize;
                    m &= m - 1;
                    self.slot.upload.write(
                        offset + u64::from(shader::PIXEL_TEXTURE_GAIN_FIRST + c as u32) * 16,
                        word_bytes(&last.pixel.texture_gains[c]),
                    );
                }
                let written = self.write_constant_runs(
                    offset + u64::from(shader::PIXEL_STAGE_FIRST) * 16,
                    pixel,
                    pixel_constants,
                    &mut last.pixel.data[..],
                );
                self.constant_words += written;
                self.constant_stage_words[1] += written;
                last.pixel.wrote(&pixel_asked, offset);
            }
            let offsets = (last.vertex.offset, last.pixel.offset);
            self.last_constants = Some(last);
            offsets
        };
        stages.mark(12);
        // The vertex layout in arrays (the shader map is borrowed again below)
        let translated = &self.shaders[&vertex].as_ref().expect("ok").translated;
        let slot_count = translated.vertex_slots.len().min(shader::VERTEX_SLOTS);
        let copy = |from: &[u32]| {
            let mut array = [0u32; shader::VERTEX_SLOTS];
            array[..slot_count].copy_from_slice(&from[..slot_count]);
            array
        };
        let (vertex_slots_array, vertex_words, strides_array, range_strides, position) = (
            copy(&translated.vertex_slots),
            copy(&translated.vertex_words),
            copy(&translated.vertex_strides),
            copy(&translated.vertex_range_strides),
            translated.position_fetch,
        );
        let (vertex_slots, strides) = (
            &vertex_slots_array[..slot_count],
            &strides_array[..slot_count],
        );
        let position_format = translated.position_format;
        let position_signed = translated.position_signed;
        let position_index_computed = translated.position_index_computed;
        let vertices = vertex_upload_count(maximum_index);
        // Per slot: the words of its buffer the draw reads, first and end: from the lowest
        // index's element when every fetch takes the vertex's own index, the bounded elements
        // of a computed index, else from word 0 (`vertex_index_reach::slot_words`)
        let patch_draw = tessellated || draw.primitive() == primitive::QUAD_PATCH;
        let index_range = maximum_index.map(|highest| (lowest_index.min(highest), highest));
        let mut slot_reach = [(0u32, 0u32); shader::VERTEX_SLOTS];
        // An index made from a field of the draw's own vertices (a bone index): the field's
        // range over them bounds the elements read
        let mut field_bounds = std::mem::take(&mut self.field_bounds);
        field_bounds.clear();
        if let (Some((lowest, highest)), false) = (index_range, patch_draw) {
            for computed in translated.vertex_computed.iter().take(slot_count).flatten() {
                for &field in &computed.fields {
                    let Some(&constant) = vertex_slots.get(field.slot) else {
                        continue;
                    };
                    let base = reg::FETCH_CONSTANTS + 2 * constant;
                    let (first, second) = (bus.registers().get(base), bus.registers().get(base + 1));
                    let range = self.field_ranges.range(
                        bus,
                        first & !3,
                        second & 3,
                        (second >> 2) & 0xFF_FFFF,
                        field,
                        lowest,
                        highest,
                    );
                    if let Some(range) = range {
                        field_bounds.push((field, range));
                    }
                }
            }
        }
        {
            let fetched = |asked: &crate::vertex_index_reach::FetchedField| {
                field_bounds
                    .iter()
                    .find(|(field, _)| field == asked)
                    .map(|&(_, range)| range)
            };
            let registers = bus.registers();
            let constant = |vector: u32, component: u32| {
                f32::from_bits(registers.get(reg::FLOAT_CONSTANTS + vector * 4 + component))
            };
            for (slot, reach) in slot_reach.iter_mut().enumerate().take(slot_count) {
                *reach = crate::vertex_index_reach::slot_words_with(
                    translated.vertex_computed[slot].as_ref(),
                    range_strides[slot],
                    vertex_words[slot].max(strides[slot]),
                    index_range,
                    patch_draw,
                    &constant,
                    &fetched,
                );
            }
        }
        self.field_bounds = field_bounds;
        let needed = |slot: usize| slot_reach[slot].1;
        // Vertex words go straight from guest memory into the upload buffer, swapped on the
        // way (one copy); rectangle lists change them and draw dumps print them first
        let direct = !rectangles && debug().dump_draw.is_none();
        // Broken meshes show as positions that are not finite or far out: each vertex shader's
        // first draw is checked (its first vertices) and suspicious ones named in the report
        // (an index the shader computed reads elements the draw's vertex numbers do not name:
        // checking those read past the elements it uses)
        if let Some((slot, offset)) = position.filter(|_| !position_index_computed) {
            if slot < vertex_slots.len()
                && self
                    .positions_checked
                    .insert(draw.vertex_hash, ())
                    .is_none()
            {
                self.check_positions(
                    bus,
                    draw,
                    vertex_slots[slot],
                    strides[slot],
                    offset,
                    position_format,
                    vertices,
                )?;
            }
        }
        let mut data = Vec::new();
        if !direct {
            data.reserve(vertex_slots.len());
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
            let in_range = parts
                .next()
                .and_then(|r| r.split_once('-'))
                .is_none_or(|(a, b)| {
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
                        bus.registers().get(reg::PA_SC_WINDOW_OFFSET),
                        self.draws,
                        (0x210F..0x2115).map(|r| f32::from_bits(bus.registers().get(r))).collect::<Vec<_>>(),
                        bus.registers().get(reg::PA_CL_VTE_CNTL),
                        bus.registers().get(reg::RB_SURFACE_INFO),
                        bus.registers().get(reg::PA_SC_WINDOW_SCISSOR_TL),
                        bus.registers().get(reg::PA_SC_WINDOW_SCISSOR_BR),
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
                    text += &format!(
                        "index offset {:08X}\n",
                        bus.registers().get(reg::VGT_INDX_OFFSET)
                    );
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
            std::borrow::Cow::Owned(Self::expand_rectangles(
                indices,
                &mut data,
                strides,
                position,
                position_format,
                position_signed,
            )?)
        } else {
            std::borrow::Cow::Borrowed(indices.as_slice())
        };
        let mut slots = [0u32; shader::VERTEX_SLOTS];
        // Bit per slot read from the vertex cache (`shader::SLOTS_IN_CACHE_SHIFT`)
        let mut slots_in_cache = 0u32;
        // Word offsets in the whole upload buffer (the vertex binding covers all of it)
        if direct {
            // Words below the first one the draw reads are left out only where the shader is
            // known not to fetch there (`slot_words`): copying from the lowest index for every
            // slot broke Fable II's characters, whose shaders compute indices below it
            for (slot, &constant) in vertex_slots.iter().enumerate() {
                let (unread, needed) = slot_reach[slot];
                let answer = self.upload_vertex_words(bus, constant, needed, unread)?;
                slots[slot] = answer.base;
                slots_in_cache |= u32::from(answer.in_cache) << slot;
            }
        }
        for (slot, words) in data.iter().enumerate() {
            let offset = self.upload(word_bytes(words))?;
            slots[slot] = (offset / 4) as u32;
        }
        let (index_buffer, index_type, first, index_count, vertex_offset) = match cached_indices {
            Some(range) => (
                self.index_cache_buffer.buffer,
                range.index_type,
                range.first_index,
                range.count,
                range.vertex_offset,
            ),
            None => {
                let offset = self.upload(word_bytes(&indices))?;
                debug_assert_eq!(offset % 4, 0, "indices start at a word");
                (
                    self.slot.upload.handle(),
                    vk::IndexType::UINT32,
                    (offset / 4) as u32,
                    indices.len() as u32,
                    0,
                )
            }
        };
        let draw_indices = crate::recorder::IndexedDraw {
            first,
            count: index_count,
            vertex_offset,
        };
        // Memory export: room for every vertex's records, zeroed (eA 0: not written)
        let memexport_records = self.shaders[&vertex]
            .as_ref()
            .ok()
            .filter(|shader| shader.translated.memexport)
            .map(|shader| shader.translated.memexport_records);
        let memexport_region = if let Some(records) = memexport_records {
            let vertices = indices
                .iter()
                .copied()
                .max()
                .map_or(0, |m| u64::from(m) + 1);
            let bytes = vertices * u64::from(records * shader::MEMEXPORT_RECORD_WORDS * 4);
            if bytes > UPLOAD_BYTES / 4 {
                return Err(format!("memory export of {vertices} vertices too large"));
            }
            let bytes = bytes as usize;
            let offset = self.upload_zeroed(bytes)?;
            slots[shader::MEMEXPORT_SLOT] = (offset / 4) as u32;
            // The records lie in the upload buffer
            slots_in_cache &= !(1 << shader::MEMEXPORT_SLOT);
            Some((offset, bytes))
        } else {
            None
        };
        stages.mark(13);
        // Copy the two small binding lists because texture lookup can mutate renderer maps.
        let bindings = |shader| {
            let translated = &self.shaders[&shader]
                .as_ref()
                .expect("ok")
                .translated
                .texture_bindings;
            let mut list = [TextureBinding::default(); TEXTURE_SLOTS as usize];
            list[..translated.len()].copy_from_slice(translated);
            (list, translated.len())
        };
        let (texture_list, texture_count) = bindings(pixel);
        let (vertex_texture_list, vertex_texture_count) = bindings(vertex);
        let textures = &texture_list[..texture_count];
        let vertex_textures = &vertex_texture_list[..vertex_texture_count];
        if self.log_left > 0 {
            self.log_left -= 1;
            let described: Vec<String> = textures
                .iter()
                .map(|texture| {
                    let constant = texture.constant;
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
                r.get(reg::VGT_INDX_OFFSET),
                r.get(reg::VGT_MAX_VTX_INDX),
                r.get(reg::VGT_MIN_VTX_INDX),
                r.get(reg::RB_COLORCONTROL),
                r.get(reg::RB_BLEND_CONTROL),
                r.get(reg::RB_BLEND1_CONTROL),
                r.get(reg::RB_BLEND2_CONTROL),
                r.get(reg::RB_BLEND3_CONTROL),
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
            for texture in textures {
                let constant = texture.constant;
                let base = bus.registers().get(reg::FETCH_CONSTANTS + 6 * constant + 1) & !0xFFF;
                if frey_gpu::bus::physical_address(base) == skip {
                    return Ok(());
                }
            }
        }
        // The fetch words of every texture the two shaders sample, in slot order: the same as
        // the previous draw's (shaders, words, nothing changed since) → its views and set
        let total_textures = texture_count + vertex_texture_count;
        let mut fetch_words = [[0u32; 6]; DRAW_TEXTURE_WORDS];
        for (index, texture) in textures.iter().chain(vertex_textures).enumerate() {
            let base = reg::FETCH_CONSTANTS + 6 * texture.constant;
            fetch_words[index].copy_from_slice(bus.registers().range(base, 6));
        }
        let texture_stamp = (self.texture_stamp(bus), self.submissions);
        let same_textures = DRAW_TEXTURE_MEMO.with(|on| *on)
            && self.previous_draw_textures.as_ref().is_some_and(|last| {
                last.shaders == (vertex, pixel)
                    && last.stamp == texture_stamp
                    && texture_stamp.0 .0.is_some()
                    && last.fetch_words[..total_textures] == fetch_words[..total_textures]
            });
        let mut views = [(vk::ImageView::null(), vk::Sampler::null()); TEXTURE_SLOTS as usize];
        if same_textures {
            views = self.previous_draw_textures.as_ref().expect("checked").views;
            self.draw_textures_reused += 1;
        } else {
            // Slot by slot: a texture with the fetch words it had at the previous draw that
            // looked it up, a memory texture, nothing changed since → that draw's view
            let stamp_holds =
                texture_stamp.0 .0.is_some() && self.slot_textures_stamp == texture_stamp;
            let mut lookup = |renderer: &mut Self,
                              index: usize,
                              slot: usize,
                              texture: TextureBinding,
                              stage: &str|
             -> Result<(), String> {
                let words = fetch_words[index];
                if stamp_holds {
                    if let Some(kept) = renderer.slot_textures[slot] {
                        if kept.words == words && kept.sampler == texture.sampler {
                            views[slot] = kept.binding;
                            renderer.slot_textures_reused += 1;
                            return Ok(());
                        }
                    }
                }
                let binding = renderer.draw_texture(bus, texture, words, draw, stage)?;
                views[slot] = binding;
                let plain = renderer.texture_memoizable(&words);
                renderer.slot_textures[slot] = plain.then_some(SlotTexture {
                    words,
                    sampler: texture.sampler,
                    binding,
                });
                Ok(())
            };
            if !stamp_holds {
                self.slot_textures = [None; TEXTURE_SLOTS as usize];
            }
            for (index, &texture) in textures.iter().enumerate() {
                lookup(self, index, index, texture, "PS")?;
            }
            for (index, &texture) in vertex_textures.iter().enumerate() {
                let slot = shader::VERTEX_TEXTURE_FIRST as usize + index;
                lookup(self, texture_count + index, slot, texture, "VS")?;
            }
            // The stamp from before the lookups: an upload or a new image during them leaves
            // the slots stale (the next draw looks them up again)
            self.slot_textures_stamp = texture_stamp;
        }
        stages.mark(14);
        let (width, height) = (target_key.pitch as f32, TARGET_HEIGHT as f32);
        let (transform, viewport, vport_snap, round_mode) =
            Self::transform(bus, width, height, scale as f32, target_key.samples);
        if empty_scissor {
            self.note_empty_scissor(bus.registers(), draw, exporting);
            return Ok(());
        }
        // Descriptor set: one per set of texture views in this submission
        let texture_views: [(vk::ImageView, vk::Sampler); TEXTURE_SLOTS as usize] =
            std::array::from_fn(|slot| match views[slot] {
                (view, sampler) if view != vk::ImageView::null() => (view, sampler),
                _ => (self.blank.view, self.sampler),
            });
        // Uploads into these views later in the submission go in order after this draw
        // (`early_writes`). The same textures as the previous draw: noted then, in this
        // submission (its stamp holds the submission)
        if !same_textures {
            self.note_sampled_views(&views);
        }
        let push_textures = self.context.device.push_descriptor.is_some();
        let set = match self
            .previous_draw_textures
            .as_ref()
            .filter(|_| same_textures)
        {
            Some(last) => last.set,
            None => {
                let set = if push_textures {
                    // Pushed at the draw: no set made or looked up
                    crate::recorder::DrawTextures::Push(texture_views)
                } else {
                    crate::recorder::DrawTextures::Set(
                        match self.texture_sets.get(&texture_views) {
                            Some(&set) => set,
                            None => {
                                let set = self.make_set(&texture_views)?;
                                self.texture_sets.insert(texture_views, set);
                                set
                            }
                        },
                    )
                };
                // Kept for the next draw when every texture went the memoized way (all but
                // cubes over resolve outputs, whose faces are copied again when one changes)
                let plain = fetch_words
                    .iter()
                    .take(textures.len() + vertex_textures.len())
                    .all(|words| self.texture_memoizable(words));
                // The stamp from before the textures were looked up: an upload or a new
                // image during them leaves it stale (the next draw looks up again)
                self.previous_draw_textures = plain.then_some(LastTextures {
                    shaders: (vertex, pixel),
                    stamp: texture_stamp,
                    fetch_words,
                    views,
                    set,
                });
                set
            }
        };
        let buffer_set = self.buffer_set()?;
        let stencil = [reg::RB_STENCILREFMASK, reg::RB_STENCILREFMASK_BF]
            .map(|register| bus.registers().get(register));
        // Reuse the same scaled and deduplicated keys used to build the pipeline.
        stages.mark(15);
        let mut bound = keys;
        let mut pass_key = (bound, bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF);
        // Before the unused-attachment merge, so a patch pass keeps this draw's own targets
        // (`PassEnd::Tessellation`)
        if self.pass.is_some()
            && self.pass_tessellated != tessellated
            && env_once!("FREY_TESS_PASS").is_some()
        {
            self.end_pass(PassEnd::Tessellation);
        }
        // With unused attachments, a draw writing the first targets of the open pass (the
        // same targets in the same attachment places, the same depth) draws in it: its
        // pipeline leaves the pass's other attachments alone (formats undefined past its own)
        if self.context.device.eds3.unused_attachments {
            if let Some(open) = self
                .pass
                .filter(|open| open.1 == pass_key.1 && open.0 != bound)
            {
                let mut theirs = open.0.iter().flatten();
                let mut mine_count = 0usize;
                let mut prefix_matches = true;
                for mine_target in bound.iter().flatten() {
                    mine_count += 1;
                    if theirs.next() != Some(mine_target) {
                        prefix_matches = false;
                        break;
                    }
                }
                // At least the first target shared: the same pitch and samples, so the same
                // depth buffer (a draw without colour targets keeps its own pass)
                if mine_count > 0 && prefix_matches {
                    bound = open.0;
                    pass_key = open;
                    self.passes_kept_for_fewer_targets += 1;
                }
            }
        }
        let depth_key = (
            pass_key.1,
            target_key.pitch,
            target_key.samples.max(1),
            target_key.msaa,
        );
        let mut bottom =
            (scissor.offset.y.max(0) as u32 + scissor.extent.height).min(TARGET_HEIGHT);
        // When both window and screen scissors are left wide open (e.g. 0x2000 -> TARGET_HEIGHT = 2048)
        // on a screen-space rectangle draw (clear / post-process), bound the pass height by the
        // rectangles' actual pixel bottom instead of loading/storing 2048 rows of EDRAM tiles.
        if bottom >= TARGET_HEIGHT {
            let r = bus.registers();
            let vtx_wy = if r.get(reg::PA_SU_SC_MODE_CNTL) & VTX_WINDOW_OFFSET_ENABLE != 0 {
                window_offset(r.get(reg::PA_SC_WINDOW_OFFSET)).1
            } else {
                0
            };
            if let Ok(rects) = crate::resolve_rect::rectangles(bus, draw) {
                if let Some(rect_bottom) = rects
                    .iter()
                    .map(|rect| ((rect[3] + vtx_wy).max(0) as u32).saturating_mul(scale))
                    .max()
                    .filter(|&b| b > 0 && b < TARGET_HEIGHT)
                {
                    bottom = rect_bottom;
                }
            }
        }
        // Fast path (~95% of draws): the pass is already open on the exact same targets and
        // depth buffer (already in attachment layouts), the draw's scissor fits inside the
        // open pass height, and there are no pending clears to settle.
        let mut depth_view = vk::ImageView::null();
        let mut color_views = [vk::ImageView::null(); MAX_TARGETS];
        let mut attachment_count = 0;
        let mut area_width = 0;
        let mut area_height = self.pass_height;
        // What the colour mask lets through at most. A pass that has claimed that much has all
        // the draw needs; only past it is the pixel shader looked up for what it exports
        // (targets it does not export keep EDRAM's bits)
        let mut edram_need = Self::edram_need(
            &mut self.depth_planes_memo,
            bus,
            &bound,
            color_mask,
            u32::MAX,
            bottom,
        );
        let clear_shaped = self.depth_only && draw.primitive() == primitive::RECTANGLE_LIST;
        if clear_shaped
            || !self
                .pass_claim
                .is_some_and(|claimed| claimed.covers(&edram_need))
        {
            let exported = self.shaders[&pixel]
                .as_ref()
                .map_or(u32::MAX, |shader| shader.translated.colors);
            edram_need = Self::edram_need(
                &mut self.depth_planes_memo,
                bus,
                &bound,
                color_mask,
                exported,
                bottom,
            );
        }
        if self.depth_only
            && edram_need.written == 0
            && draw.primitive() == primitive::RECTANGLE_LIST
            && self.clear_draw_as_fill(bus, draw, depth_key, scissor, scale)
        {
            return Ok(());
        }
        if !(self.open_pass_is(pass_key, depth_key)
            && bottom <= self.pass_height
            && self.pass_claim.is_some_and(|claimed| claimed.covers(&edram_need))
            && !attachment_clear::color_clear_in_pass(
                &self.pending_clears,
                &bound,
                self.pass_height,
            )
            && !attachment_clear::depth_clear_in_pass(
                &self.pending_depth_clears,
                depth_key,
                self.pass_height,
            ))
        {
            area_width = bound
                .iter()
                .flatten()
                .map(|target| target.pitch)
                .min()
                .unwrap_or(target_key.pitch);
            // Rows the pass covers: down to the lowest row its draws' scissors have reached, no
            // further than its surfaces hold in EDRAM before the next surface of the pass begins
            // (a pass of one surface is bounded by the scissors alone), and never above the draw's
            // own scissor (a title writing past the next base)
            let layout = Self::edram_rows(bus, &bound, pass_key.1, scale);
            area_height = {
                // Per window offset and first scissor bottom: a predicated tiling band reaches
                // only its own rows, not those other passes on the same targets reach. Fable
                // II's lower band (offset -576, rows 0-144) opened 576-720 rows and its upper
                // band (rows 0-576) 720, after the depth pass's 720-row scissor. A draw of the
                // open pass at the same window offset counts for the pass's opening bottom: a
                // pass whose scissors grow after its first draw opens at the full height the
                // next time instead of ending and opening again in the middle
                let window = bus.registers().get(reg::PA_SC_WINDOW_OFFSET);
                let seed = match self.pass_seed {
                    Some((seed_window, first_bottom))
                        if self.open_pass_is(pass_key, depth_key) && seed_window == window =>
                    {
                        (seed_window, first_bottom)
                    }
                    _ => (window, bottom),
                };
                let reached = self
                    .pass_heights
                    .entry((pass_key, seed.0, seed.1))
                    .or_insert(0);
                // Never latch an unbounded scissor (TARGET_HEIGHT = 2048) into `pass_heights`:
                // one unbounded draw would permanently inflate every subsequent bounded pass on the
                // same targets to 2048 rows.
                if bottom < TARGET_HEIGHT {
                    *reached = (*reached).max(bottom);
                }
                let effective = if *reached > 0 {
                    (*reached).min(layout)
                } else {
                    layout
                };
                effective.max(bottom).min(TARGET_HEIGHT)
            };
            // Whole rows of EDRAM tiles: a tile is claimed and filled whole, and the part of
            // its clear below the pass would wait for a pass of its own
            area_height = area_height
                .next_multiple_of(edram_claims::depth_surface(depth_key).rows_per_tile())
                .min(TARGET_HEIGHT);
            self.depth_rows(depth_key, area_height)?;
            for target in bound.iter().flatten() {
                self.target_rows(*target, area_height)?;
            }
            // What other images hold of the pass's tiles comes into its own first
            let same_pass = self.open_pass_is(pass_key, depth_key);
            let overwrite = if edram_need.written == 0 {
                Self::rectangles_overwrite(bus, draw, scissor, scale)
            } else {
                None
            };
            self.claim_pass(bus, &bound, depth_key, edram_need, overwrite, same_pass)?;
            let pass_stays_open =
                self.open_pass_is(pass_key, depth_key) && area_height <= self.pass_height;
            if pass_stays_open {
                self.clear_inside_open_pass(&bound, depth_key, (area_width, self.pass_height));
            }
            if !self.pending_clears.is_empty() {
                self.settle_clears_for_pass(&bound, (area_width, area_height), pass_stays_open)?;
            }
            // A depth clear reaching below the pass is cut at its bottom, like the colour ones
            let depth_clears_fit = if pass_stays_open {
                !attachment_clear::depth_clear_in_pass(
                    &self.pending_depth_clears,
                    depth_key,
                    self.pass_height,
                )
            } else {
                attachment_clear::partition_depth_for_pass(
                    &mut self.pending_depth_clears,
                    depth_key,
                    (area_width, area_height),
                )
            };
            if !depth_clears_fit {
                self.flush_depth_clears(Some(depth_key))?;
            }
            depth_view = self.depth_layout_rows(depth_key, area_height, DEPTH_LAYOUT)?;
            for target in bound.iter().flatten() {
                self.transition_rows(
                    *target,
                    area_height,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                )?;
                color_views[attachment_count] = self.targets[target].image.view;
                attachment_count += 1;
            }
            if !self.open_pass_is(pass_key, depth_key) || area_height > self.pass_height {
                // Closes the pass's query too. The claim made above is of the pass that
                // begins now, not of the one ended: its next draw finds it
                let claim = self.pass_claim;
                self.end_pass(PassEnd::OtherTargets);
                self.pass_claim = claim;
            }
        }
        // PA_SU_POINT_SIZE: half the point's height (bits 0-15) and width (16-31), 12.4 fixed
        // point (a2xx rnndb); points are drawn square, as wide as the register says
        let mut point_size =
            ((bus.registers().get(reg::PA_SU_POINT_SIZE) >> 16) as f32 / 16.0 * 2.0).max(1.0);
        // Debugging (env FREY_POINT_SIZE_ONE=1): every register-sized point one pixel, to
        // measure what point sizes cost the GPU
        if env_once!("FREY_POINT_SIZE_ONE").is_some() {
            point_size = 1.0;
        }
        // A sprite export mode (SQ_PROGRAM_CNTL VS_EXPORT_MODE 2 or 5: the second export vector
        // carries the point size): the shader's size, clamped to PA_SU_POINT_MINMAX (radii,
        // 12.4 fixed point, as diameters here); max 0 tells the shader to use the register's
        let (point_min, point_max) = {
            let r = bus.registers();
            let mode = (r.get(frey_gpu::registers::SQ_PROGRAM_CNTL) >> 24) & 7;
            if matches!(mode, VS_EXPORT_SPRITE | VS_EXPORT_SPRITE_KILL) {
                let minmax = r.get(reg::PA_SU_POINT_MINMAX);
                let radius = |v: u32| (v & 0xFFFF) as f32 / 16.0;
                (
                    (radius(minmax) * 2.0).max(1.0),
                    (radius(minmax >> 16) * 2.0).max(1.0),
                )
            } else {
                (0.0, 0.0)
            }
        };

        let mut push = [0u8; crate::interpreter::PUSH_BYTES as usize];
        // The interpreter's program entries and PA_SU_VTX_CNTL.ROUND_MODE after `shader::PUSH_BYTES`
        if let Some([vertex_program, pixel_program]) = programs {
            push[shader::PUSH_BYTES as usize..][..4].copy_from_slice(&vertex_program.to_le_bytes());
            push[shader::PUSH_BYTES as usize + 4..][..4]
                .copy_from_slice(&pixel_program.to_le_bytes());
        }
        push[shader::PUSH_BYTES as usize + 8..][..4].copy_from_slice(&round_mode.to_le_bytes());
        let vertex_flags = slots_in_cache << shader::SLOTS_IN_CACHE_SHIFT;
        push[shader::VERTEX_FLAGS_PUSH_OFFSET..][..4].copy_from_slice(&vertex_flags.to_le_bytes());
        for (chunk, value) in push[shader::VPORT_PUSH_OFFSET..]
            .chunks_exact_mut(4)
            .zip(vport_snap.iter().map(|v| v.to_le_bytes()))
        {
            chunk.copy_from_slice(&value);
        }
        for (chunk, value) in push.chunks_exact_mut(4).zip(
            transform
                .iter()
                .map(|v| v.to_le_bytes())
                .chain(slots.iter().map(|v| v.to_le_bytes()))
                .chain([point_size, depth_offset, point_min, point_max].map(f32::to_le_bytes)),
        ) {
            chunk.copy_from_slice(&value);
        }
        stages.mark(16);
        // Recorded on the recording thread, with resources that live until the submission ends
        if !self.open_pass_is(pass_key, depth_key) {
            if self.pass.take().is_some() {
                self.passes_ended[PassEnd::OtherTargets as usize] += 1;
                // SAFETY: the pass begun before on this command buffer
                self.rec.preserve_graphics(|device, command| unsafe {
                    device.cmd_end_rendering(command)
                });
                self.mark(|| format!("{} after OtherTargets", crate::pass_timing::BETWEEN_PASSES));
            }
            // Debugging (env FREY_TALL_PASS_LOG=<count>): the first passes taller than 1440 rows
            // with what bounded them (scissors, viewport), to see why a pass covers the whole
            // 2048-row target
            if area_height > TALL_PASS_ROWS {
                if let Some(limit) =
                    env_once!("FREY_TALL_PASS_LOG").and_then(|v| v.parse::<u32>().ok())
                {
                    static LOGGED: std::sync::atomic::AtomicU32 =
                        std::sync::atomic::AtomicU32::new(0);
                    if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < limit {
                        let r = bus.registers();
                        eprintln!(
                            "tall pass: frame {} draw {} area {}x{} bottom {} targets {:?} depth base {} | window scissor TL {:08X} BR {:08X} offset {:08X} | screen scissor TL {:08X} BR {:08X} | viewport y {} h {} | VTE {:08X} clip {:08X} surface {:08X}",
                            self.frames, self.draws, area_width, area_height, bottom,
                            bound.iter().flatten().map(|t| (t.base, t.pitch, t.format)).collect::<Vec<_>>(),
                            pass_key.1,
                            r.get(reg::PA_SC_WINDOW_SCISSOR_TL), r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
                            r.get(reg::PA_SC_WINDOW_OFFSET),
                            r.get(reg::PA_SC_SCREEN_SCISSOR_TL), r.get(reg::PA_SC_SCREEN_SCISSOR_BR),
                            viewport.y, viewport.height,
                            r.get(reg::PA_CL_VTE_CNTL), r.get(reg::PA_CL_CLIP_CNTL), r.get(reg::RB_SURFACE_INFO),
                        );
                    }
                }
            }
            // Within every attachment: a second target of half the pitch (Fable II, 640
            // beside 1280) made the area larger than it
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: area_width,
                    height: area_height,
                },
            };
            // Clears waiting for this pass go inside it (their rectangles within its area,
            // checked above)
            let mut clears = Vec::new();
            let mut color_clears = [None; MAX_TARGETS];
            let mut depth_clear = None;
            for (attachment, target) in bound.iter().flatten().enumerate() {
                self.pending_clears.retain(|clear| {
                    let mine = clear.key == *target && clear.inside((area_width, area_height));
                    if mine {
                        if clear.covers(area) {
                            clears.retain(|(c, _): &(vk::ClearAttachment, vk::ClearRect)| {
                                c.aspect_mask != vk::ImageAspectFlags::COLOR
                                    || c.color_attachment != attachment as u32
                            });
                            color_clears[attachment] =
                                Some(clear.attachment(attachment as u32).clear_value);
                        } else {
                            clears.push((clear.attachment(attachment as u32), clear.area()));
                        }
                    }
                    !mine
                });
            }
            self.pending_depth_clears.retain(|clear| {
                let mine = clear.key == depth_key && clear.inside((area_width, area_height));
                if mine {
                    if clear.covers(area) && clear.aspects == DEPTH_STENCIL {
                        clears.retain(|(c, _): &(vk::ClearAttachment, vk::ClearRect)| {
                            c.aspect_mask.intersects(vk::ImageAspectFlags::COLOR)
                        });
                        depth_clear = Some(clear.attachment().clear_value);
                    } else {
                        clears.push((clear.attachment(), clear.area()));
                    }
                }
                !mine
            });
            // All slots with unused attachments (null views past the targets), so every
            // pipeline fits every pass (`Eds3Caps::color_slots`)
            let (colors, count) = (
                color_views,
                self.context
                    .device
                    .eds3
                    .color_slots(attachment_count as u32),
            );
            let mut dependencies = [None; MAX_TARGETS + 1];
            for (index, target) in bound.iter().flatten().enumerate() {
                let target = self.targets.get_mut(target).expect("bound");
                dependencies[index] = target.rendering_access(color_clears[index].is_none());
            }
            if depth_view != vk::ImageView::null() {
                dependencies[MAX_TARGETS] = self
                    .depth_targets
                    .get_mut(&depth_key)
                    .expect("bound")
                    .rendering_access(depth_clear.is_none());
            }
            self.mark(|| {
                format!(
                    "draw pass {}x{} targets {:?} depth {}",
                    area.extent.width,
                    area.extent.height,
                    bound
                        .iter()
                        .flatten()
                        .map(|t| (t.pitch, t.format))
                        .collect::<Vec<_>>(),
                    if depth_view == vk::ImageView::null() {
                        "-".to_string()
                    } else {
                        format!("{}", pass_key.1)
                    }
                )
            });
            self.rec.preserve_graphics(move |device, command| {
                attachment_sync::record(device, command, &dependencies);
                begin_target_pass(
                    device,
                    command,
                    area,
                    &colors[..count],
                    &color_clears[..count],
                    depth_view,
                    depth_clear,
                );
                for (attachment, rectangle) in clears {
                    // SAFETY: inside the pass just begun, the rectangle within its area
                    unsafe { device.cmd_clear_attachments(command, &[attachment], &[rectangle]) };
                }
            });
            self.passes_reopened += (self.last_pass == Some(pass_key)) as u64;
            self.last_pass = Some(pass_key);
            if let Some((key, reason)) = self.last_pass_end.take() {
                if key == pass_key {
                    self.passes_resumed[reason as usize] += 1;
                }
            }
            self.pass = Some(pass_key);
            self.pass_depth = depth_key;
            self.pass_tessellated = tessellated;
            self.pass_height = area_height;
            self.pass_seed = Some((bus.registers().get(reg::PA_SC_WINDOW_OFFSET), bottom));
            *self.area_heights.entry(area_height).or_default() += 1;
            self.passes_begun[0] += 1;
        }
        // The rows a draw can write: down to its scissor's bottom inside the pass, in the
        // targets its colour mask writes. A target's `drawn_height` grows by its draws only
        // (not by the passes it is bound in), so a later whole clear of a target drawn only
        // in its top rows, or never, can still be skipped or done inside the open pass
        // (`clear_whole`) rather than as a clear of its own between passes
        if !self.depth_only {
            let write_mask = bus.registers().get(reg::RB_COLOR_MASK);
            let written_rows = bottom.min(self.pass_height);
            for (i, target) in bound.iter().enumerate() {
                if let Some(target_key) = target {
                    if (write_mask >> (4 * i)) & 0xF != 0 {
                        if let Some(entry) = self.targets.get_mut(target_key) {
                            entry.drawn_height = entry.drawn_height.max(written_rows);
                            if (self.control.float10_targets >> i) & 1 != 0 {
                                entry.has_float10 = true;
                            } else if (self.control.unorm_targets >> i) & 1 != 0 {
                                entry.has_float10 = false;
                            }
                        }
                    }
                }
            }
        }
        if self.counting_samples {
            self.begin_sample_query(sample_scale);
        }
        if let Some(blocked) = position_cull_late {
            self.position_culled[1][0] += 1;
            self.position_culled[1][1] += u64::from(draw.count());
            for (count, reason) in self.position_early_blocked.iter_mut().zip(blocked) {
                *count += u64::from(reason);
            }
            return Ok(());
        }
        // Without BACKFACE_ENABLE back faces take the front face's state (`stencil_states`)
        let back = if raster.depth & STENCIL_BACKFACE != 0 {
            stencil[1]
        } else {
            stencil[0]
        };
        // An EVENT_WRITE_EXT follows: its positions captured for the screen extents
        // (`extents`), with the window the vertex shader moved them by and the target's scale
        let capture = match self.extents.as_mut() {
            Some(extents) if tessellated => {
                extents.mark_whole();
                None
            }
            Some(extents) => {
                let r = bus.registers();
                let window = if r.get(reg::PA_SU_SC_MODE_CNTL) & VTX_WINDOW_OFFSET_ENABLE != 0 {
                    window_offset(r.get(reg::PA_SC_WINDOW_OFFSET))
                } else {
                    (0, 0)
                };
                extents.capture(index_count, viewport, window, scale)
            }
            None => None,
        };
        self.rec.draw(crate::recorder::DrawOp {
            pipeline,
            layout: self.pipeline_layout,
            buffers: (
                buffer_set,
                vertex_constants_offset as u32,
                pixel_constants_offset as u32,
            ),
            textures: set,
            textures_index: shader::TEXTURE_SET,
            push,
            viewport,
            scissor,
            stencil: [stencil[0], back],
            depth_bias_slope,
            blend_constants: std::array::from_fn(|i| {
                f32::from_bits(bus.registers().get(reg::RB_BLEND_RED + i as u32))
            }),
            raster: crate::dynamic_state::enabled().then_some(raster),
            blend: eds3.blend.then_some(blend_state),
            alpha_to_coverage: eds3.alpha_to_coverage.then_some(alpha_to_coverage),
            depth_clamp: eds3.depth_clamp.then_some(depth_clamp_draw),
            has_colour: key.targets > 0,
            index_buffer,
            index_type,
            indices: draw_indices,
            capture,
        });
        // Debugging (env FREY_LOG_SAMPLES): the occlusion query each counted draw lands in
        if self.logging_samples() && self.slot.open_query_scale.is_some() {
            eprintln!(
                "sample draw {} frame {} query {} first index {} count {} vs {:016x} ps {:016x} scissor {:?}",
                self.draws,
                self.frames,
                self.slot.queries_ended,
                indices.first().copied().unwrap_or(0),
                index_count,
                draw.vertex_hash,
                draw.pixel_hash,
                scissor
            );
        }
        if self.counting_samples
            // FREY_OCCLUSION_DEPTH_FAILS=0: no depth-fail draws (the counters as before: all
            // samples passed), to measure what they cost the GPU
            && env_once!("FREY_OCCLUSION_DEPTH_FAILS").is_none_or(|v| v != "0")
            && crate::dynamic_state::enabled()
            && blend_state.color_mask == 0
            && raster.depth & (DEPTH_ENABLE | DEPTH_WRITE | STENCIL_ENABLE) == DEPTH_ENABLE
        {
            self.measure_depth_fails(raster.depth, draw_indices, sample_scale);
        }
        // Register the current slot’s exports before a diagnostic can submit it.
        // The records reach memory before a later draw or resolve reads them
        // (`settle_exports`; consecutive exporting draws wait for the GPU once: Fable II
        // simulates its fire particles in runs of them)
        if let Some((offset, bytes)) = memexport_region {
            self.exports_pending.push(memexport::Pending {
                offset,
                bytes,
                submission: self.submissions,
            });
        }
        if debug().no_pass_batch {
            self.end_pass(PassEnd::Debugging);
        }
        self.draws += 1;
        self.slot.pass_marks.count_draw(key.pixel);
        if let Some((draws, dir)) = &debug().dump_after_draw {
            if draws.contains(&(self.draws - 1)) {
                let depth_base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
                self.dump_targets(
                    target_key,
                    (
                        depth_base,
                        target_key.pitch,
                        target_key.samples,
                        target_key.msaa,
                    ),
                    &format!("{dir}/draw-{}", self.draws - 1),
                )?;
            }
        }
        let pixel_history = debug().pixel_history;
        #[cfg(test)]
        let pixel_history = self.pixel_history_for_test.or(pixel_history);
        if let Some((x, y, frame)) = pixel_history {
            if frame.is_none_or(|frame| frame == self.frames) {
                let what = format!(
                    "draw {} vs {:08x} ps {:08x} mode {:X} target {:03X}/{} fmt {} depth {:08X} stencilref {:08X} blend {:08X} mask {:X} surface {:08X} depthinfo {:08X} colorinfo {:08X?}",
                    self.draws - 1,
                    draw.vertex_hash >> 32,
                    draw.pixel_hash >> 32,
                    bus.registers().get(reg::RB_MODECONTROL) & 7,
                    target_key.base,
                    target_key.pitch,
                    target_key.format,
                    bus.registers().get(reg::RB_DEPTHCONTROL),
                    bus.registers().get(reg::RB_STENCILREFMASK),
                    bus.registers().get(reg::RB_BLEND_CONTROL),
                    bus.registers().get(reg::RB_COLOR_MASK),
                    bus.registers().get(reg::RB_SURFACE_INFO),
                    bus.registers().get(reg::RB_DEPTH_INFO),
                    reg::COLOR_INFO_REGISTERS.map(|r| bus.registers().get(r)),
                );
                let depth_base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
                let depth = self.pixel_history_depth(
                    bus,
                    (
                        depth_base,
                        target_key.pitch,
                        target_key.samples,
                        target_key.msaa,
                    ),
                    x,
                    y,
                )?;
                self.pixel_history_sample(target_key, x, y, &what, &depth)?;
            }
        }
        stages.mark(17);
        stages.add_to(&mut self.draw_stage_nanos, &mut self.draws_staged);
        Ok(())
    }

    /// EDRAM → memory copy and clears (RB_MODECONTROL = 6).
    fn resolve(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        self.publish_exports(bus)?;
        if debug().frame_draws == Some(self.frames) {
            let r = bus.registers();
            eprintln!(
                "frame resolve control {:08X} dest {:08X} info {:08X} surface {:08X} color {:08X} window {:08X}",
                r.get(reg::RB_COPY_CONTROL),
                r.get(reg::RB_COPY_DEST_BASE),
                r.get(reg::RB_COPY_DEST_INFO),
                r.get(reg::RB_SURFACE_INFO),
                r.get(reg::RB_COLOR_INFO),
                r.get(reg::PA_SC_WINDOW_OFFSET),
            );
        }
        let control = bus.registers().get(reg::RB_COPY_CONTROL);
        let source = control & 7;
        // Clears below go to render target 0 when depth is the copy source
        let color_source = if source < MAX_TARGETS as u32 {
            source as usize
        } else {
            0
        };
        let target_key = self.color_target_at(bus, color_source)?;
        // Debugging (env FREY_LOG_FRAME_DRAWS=<frame>): the image a resolve of that frame reads
        if debug().frame_draws == Some(self.frames) {
            let size = self
                .targets
                .get(&target_key)
                .map(|t| (t.image.width, t.image.height, t.drawn_height));
            eprintln!(
                "frame resolve source: {:03X}/{}/{}x{} {size:?}",
                target_key.base, target_key.pitch, target_key.format, target_key.samples
            );
        }
        // gpu-005 Xe_ResolveInto submits a RECTLIST with a float2 vertex buffer. D3D also
        // submits several such rectangles in every tiled pass; the scissor alone is not the
        // copy area. Reading through the bus records these changing vertices for replays.
        let bounds = crate::resolve_rect::rectangle(bus, draw)?;
        let r = bus.registers();
        let (copy_rect, crop) = clipped_resolve_rect(
            bounds,
            [
                r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
                r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
            ],
            r.get(reg::PA_SC_WINDOW_OFFSET),
            r.get(reg::PA_SU_SC_MODE_CNTL),
            target_key.pitch,
        );
        if copy_rect.extent.width == 0 || copy_rect.extent.height == 0 {
            // Nothing to copy: named in the report with where it would have gone
            let r = bus.registers();
            let note = format!(
                "resolve with an empty rectangle skipped: dest {:08X} pitch {:08X} info {:08X} bounds {bounds:?}",
                r.get(reg::RB_COPY_DEST_BASE),
                r.get(reg::RB_COPY_DEST_PITCH),
                r.get(reg::RB_COPY_DEST_INFO)
            );
            self.ignored_note(&note);
            return Ok(());
        }
        let dest_base = bus.registers().get(reg::RB_COPY_DEST_BASE) & !0xFFF;
        let pitch_register = bus.registers().get(reg::RB_COPY_DEST_PITCH);
        let (dest_width, dest_height) = (pitch_register & 0x3FFF, (pitch_register >> 16) & 0x3FFF);
        let info = bus.registers().get(reg::RB_COPY_DEST_INFO);
        let dest_format = (info >> 7) & 0x3F;
        let clear_color = control & (1 << 8) != 0;
        let copy = control & (1 << 20) != 0;
        let will_copy_color = copy
            && source != COPY_SOURCE_DEPTH
            && dest_base != 0
            && dest_width > 0
            && dest_height > 0;
        if source == COPY_SOURCE_DEPTH || will_copy_color {
            self.end_pass(PassEnd::Resolve);
            if source == COPY_SOURCE_DEPTH {
                self.resolve_depth(bus, copy_rect, crop)?;
            }
        }
        if debug().log_resolves && self.log.len() < 4000 {
            let mut r = |register: u32| bus.registers().get(register);
            self.log.push(format!(
                "resolve after draw {} control {control:08X} dest {dest_base:08X} {dest_width}x{dest_height} fmt {dest_format} info {info:08X} \
                 dest_offset {:08X} window_offset {:08X} scissor {:08X}-{:08X} color_info {:08X} surface {:08X} mode_cntl {:08X} clear {:08X} depth_clear {:08X} depth_info {:08X}",
                self.draws,
                r(reg::RB_COPY_DEST_OFFSET),
                r(reg::PA_SC_WINDOW_OFFSET),
                r(reg::PA_SC_WINDOW_SCISSOR_TL),
                r(reg::PA_SC_WINDOW_SCISSOR_BR),
                r(reg::RB_COLOR_INFO),
                r(reg::RB_SURFACE_INFO),
                r(reg::PA_SU_SC_MODE_CNTL),
                r(reg::RB_COLOR_CLEAR),
                r(reg::RB_DEPTH_CLEAR),
                r(reg::RB_DEPTH_INFO),
            ));
        }
        if copy
            && source != COPY_SOURCE_DEPTH
            && dest_base != 0
            && dest_width > 0
            && dest_height > 0
        {
            // A 7e3 surface resolved as 2:10:10:10 with no exponent bias: the formats share their
            // layout and the copy keeps the 7e3 bits (Gears of War 3 decodes its scene's exponent
            // and mantissa from such a copy). The output keeps the values as half floats
            // (`float10_alias`), a 2:10:10:10 texture of it reads the bits again. With a bias the
            // copy scales the values and stores them as 2:10:10:10 unsigned normalized like any
            // other surface (Forza Horizon 2 resolves its 7e3 scene with -2 and -4 and reads it
            // back with the matching texture exponent adjust +2 and +4; read as 7e3 bits its
            // exposure came out far too bright). Inferred from these two games
            let float10_alias = dest_format == FORMAT_2_10_10_10
                && resolve_bias(info) == 0
                && self.targets.get(&target_key).is_some_and(|t| t.has_float10);
            let Some(output_format) = (if float10_alias {
                Some(vk::Format::R16G16B16A16_SFLOAT)
            } else {
                resolve_format(dest_format)
            }) else {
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
            // The memory this resolve writes: rows up to the copy's end of its destination
            let written = Layout {
                base: address,
                pitch: dest_width,
                height: crop[1] + copy_height,
                texel_bytes,
            };
            // A band of an output (`Layout::place`): the destination starts inside an output of
            // its pitch, element size and format at a whole block of rows or, beside another
            // band, at whole tiles within one, and what it writes lies within it. Predicated tiling resolves its bands so (Alone in the Dark:
            // 069CA000 = 068E3000 + 224 rows). Anything else there is a surface of its own; the
            // bytes it writes are stale in that output from then on (`mark_written`): Forza
            // Horizon 2's scene at 15C98000 starts inside a leftover loading output at y 480
            // but is 720 rows high, and Alone in the Dark resolves into the middle of a row of
            // tiles of another surface (memory reused within a frame)
            let band = self.resolved.iter().find_map(|(&base, r)| {
                (r.image.format == output_format)
                    .then(|| r.memory.place(&written, crop[0] + copy_width))
                    .flatten()
                    .map(|(band_x, band_y)| (base, band_x, band_y))
            });
            // In the app's log, first cases: a resolve starting inside an output of its layout
            // that is no band of it
            if band.is_none() {
                let inside = self.resolved.iter().find(|(&base, r)| {
                    let bytes = r.memory.bytes();
                    address > base
                        && address < bytes.1
                        && r.memory.pitch == dest_width
                        && r.memory.texel_bytes == texel_bytes
                });
                if let Some((&base, r)) = inside {
                    static SEEN: std::sync::Mutex<Vec<(u32, u32)>> =
                        std::sync::Mutex::new(Vec::new());
                    let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
                    if seen.len() < 64 && !seen.contains(&(address, base)) {
                        seen.push((address, base));
                        eprintln!(
                            "frame {}: resolve {address:08X} copy {copy_width}x{copy_height} (crop {crop:?}) starts inside the output {base:08X} ({}x{} {:?}) {} bytes on, not as a band of it: its own image, those bytes stale there",
                            self.frames,
                            r.image.width,
                            r.image.height,
                            r.image.format,
                            address - base
                        );
                    }
                }
            }
            if debug().log_resolves && self.log.len() < 4000 {
                self.log.push(format!(
                    "  tile {band:X?} source ({source_x},{source_y}) copy {copy_width}x{copy_height}"
                ));
            }
            // In the app's log (first cases of each pair): a resolve written into an older output
            // as one of its bands, the place the picture lands decided by what earlier scenes
            // left behind
            if let Some((base, band_x, band_y)) = band {
                static SEEN: std::sync::Mutex<Vec<(u32, u32)>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
                if seen.len() < 64 && !seen.contains(&(address, base)) {
                    seen.push((address, base));
                    let (old_width, old_height) = self
                        .resolved
                        .get(&base)
                        .map_or((0, 0), |r| (r.image.width, r.image.height));
                    eprintln!(
                        "frame {}: resolve {address:08X} {width}x{height} written as the band at ({band_x},{band_y}) of the output {base:08X} ({old_width}x{old_height})",
                        self.frames
                    );
                }
            }
            let (address, dest_x, dest_y) = band.unwrap_or((address, 0, 0));
            let (dest_x, dest_y) = (dest_x + crop[0], dest_y + crop[1]);
            // Debugging (env FREY_LOG_FRAME_DRAWS=<frame>): where each resolve of that frame lands
            if debug().frame_draws == Some(self.frames) {
                let r = bus.registers();
                eprintln!(
                    "frame resolve placed: dest {dest_base:08X} {dest_width}x{dest_height} fmt {dest_format} into {address:08X} at ({dest_x},{dest_y}) copy {copy_width}x{copy_height} from ({source_x},{source_y}) rectangle {bounds:?} crop {crop:?} band {band:X?} dest_offset {:08X} window {:08X} scissor {:08X}-{:08X} mode_cntl {:08X}",
                    r.get(reg::RB_COPY_DEST_OFFSET),
                    r.get(reg::PA_SC_WINDOW_OFFSET),
                    r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
                    r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
                    r.get(reg::PA_SU_SC_MODE_CNTL),
                );
            }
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
                    .output_image(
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
                    )
                    .map_err(|e| e.to_string())?;
                self.outputs_made[0] += 1;
                self.clear_new_image(image.image);
                self.resolved_writes += 1;
                // A resolve output appeared or went (`resolved_generation`)
                self.resolved_generation += 1;
                self.resolved.insert(
                    address,
                    Resolved::new(
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        self.resolved_writes,
                        Layout {
                            base: address,
                            pitch: width,
                            height,
                            texel_bytes,
                        },
                    ),
                );
            }
            if let Some(resolved) = self.resolved.get_mut(&address) {
                resolved.float10_alias = float10_alias;
                // The same image written in another destination format of its size (an
                // 8:8:8:8 and a 2:10:10:10 output alike are R8G8B8A8): memory as written now
                if band.is_none() {
                    resolved.memory.texel_bytes = texel_bytes;
                }
            }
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
            let scale = resolve_scale(info);
            // 16:16:16:16 fixed is kept as half floats: a resolve clamps as memory would, to
            // RB_COPY_DEST_INFO's number format (bits 13-15: 0 unsigned, 1 signed normalized;
            // Xenos, not in the a2xx rnndb). Gears of War 3's menu blurs a mask through three
            // such outputs every frame from the last frame's; unclamped it grew without bound
            // and rectangles of runaway values darkened the screen
            // (a 7e3 surface's copy holds what the surface does: blending saturates it at 31.875,
            // half floats do not)
            // Number format 2: unsigned integers (`Clamp::Unsigned16Integer`; inferred, not in a
            // document here: Far Cry 3 resolves its 7e3 scene so with bias +11, which maps the
            // 7e3 range's 31.875 to 65280, and reads it with an integer fetch times 2^-14; kept
            // as the scaled values the fetch's range made them 65535 times too large, the
            // exposure the game adapts to that brightness went to zero and the scene black)
            let number = (info >> RESOLVE_NUMBER_SHIFT) & RESOLVE_NUMBER_MASK;
            let fixed16 = matches!(dest_format, FORMAT_16_16 | FORMAT_16_16_16_16);
            let clamp = match number {
                _ if float10_alias => crate::copy::Clamp::Float7e3Range,
                _ if !fixed16 => crate::copy::Clamp::None,
                RESOLVE_NUMBER_UNSIGNED => crate::copy::Clamp::Unit,
                RESOLVE_NUMBER_SIGNED => crate::copy::Clamp::SignedUnit,
                RESOLVE_NUMBER_UNSIGNED_INTEGER => crate::copy::Clamp::Unsigned16Integer,
                _ => {
                    self.ignored_note(&format!(
                        "resolve into fixed-point format {dest_format} with number format {number}: stored unclamped"
                    ));
                    crate::copy::Clamp::None
                }
            };
            // A 4x surface drawn at its samples (`wide_twin`: the wide image, 2×2 pixels a
            // pixel of the surface): the resolve reads that image, each pixel from its samples
            // as RB_COPY_CONTROL COPY_SAMPLE_SELECT (bits 4-6) asks (Alone in the Dark's
            // tutorial controller is drawn 4x and resolved as the mean of its samples)
            let (drawn, sample_scale) = self.wide_twin(bus, target_key, true);
            // The resolve's parts apart in the pass timing (FREY_PASS_TIMING)
            self.mark(|| "resolve: copy".to_string());
            let source_rows = source_y.saturating_add(area.extent.height);
            if sample_scale == 2 {
                let gather = crate::copy::Gather::from_sample_select((control >> 4) & 7);
                if !matches!(gather, crate::copy::Gather::All) {
                    self.ignored_note(&format!(
                        "4x MSAA resolve of {gather:?}: {}",
                        crate::copy::SAMPLE_PLACES
                    ));
                }
                let wide_rows = source_rows.saturating_mul(2);
                self.target_rows(drawn, wide_rows)?;
                // What another image holds of the source's tiles comes into it first
                self.claim_colour_read(drawn, scaled_rect(copy_rect, 2))?;
                self.transition_rows(drawn, wide_rows, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
                let source = self.targets[&drawn].image.view;
                self.copy_by_drawing(source, address, None, area, delta, scale, gather, clamp)?;
            } else {
                self.target_rows(target_key, source_rows)?;
                // What another image holds of the source's tiles comes into it first
                self.claim_colour_read(target_key, copy_rect)?;
                if clamp != crate::copy::Clamp::None
                    || !self.transfer_copy(target_key, address, area, delta, scale)?
                {
                    let source = if is_multisampled(target_key.samples) {
                        self.resolve_msaa_color(target_key, copy_rect)?
                    } else {
                        self.transition_rows(
                            target_key,
                            source_rows,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )?;
                        self.targets[&target_key].image.view
                    };
                    self.copy_by_drawing(
                        source,
                        address,
                        None,
                        area,
                        delta,
                        scale,
                        crate::copy::Gather::Texel,
                        clamp,
                    )?;
                }
            }
            self.resolves += 1;
            let copied_end = written.copied_watch_end(
                crop,
                [area.extent.width, area.extent.height],
                info & (1 << 3) == 0,
            );
            self.note_resolve_memory(bus, address, texel_bytes, copied_end);
            // Debugging (env FREY_WRITEBACK_MAX=<texels>): a larger limit, to see whether the
            // CPU reads a resolve kept on the GPU
            let limit = debug().writeback_max.unwrap_or(WRITEBACK_MAX_TEXELS);
            self.mark(|| "resolve: memory write-back".to_string());
            if band.is_none() && width * height <= limit {
                self.record_writeback(address, width, height, info, texel_bytes)?;
            } else {
                self.ignored_note(&format!(
                    "colour resolve {width}x{height} kept on the GPU (guest memory not written)"
                ));
            }
        }
        self.mark(|| "resolve: done, until the next pass".to_string());
        // Copy and clear rasterize the same rectangle. In particular a copy clipped away
        // by the current band's scissor must not clear its EDRAM either.
        let clear_depth = control & COPY_CONTROL_DEPTH_CLEAR != 0;
        if !clear_color && !clear_depth {
            return Ok(());
        }
        let rect = copy_rect;
        if rect.extent.width == 0 || rect.extent.height == 0 {
            return Ok(());
        }
        self.clear_rect(bus, target_key, rect, clear_color, clear_depth)?;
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
        guest_bytes: u32,
    ) -> Result<(), String> {
        let texel_bytes = match self.resolved[&address].image.format {
            vk::Format::R16G16B16A16_SFLOAT => 8,
            vk::Format::R8_UNORM => 1,
            _ => 4,
        };
        let buffer = self.pooled_buffer((width * height * texel_bytes) as u64)?;
        let resolved = self.resolved.get_mut(&address).expect("resolved");
        self.rec.barrier(
            resolved.image.image,
            resolved.image.aspect,
            resolved.layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        resolved.layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        self.resolved_states += 1;
        let copy = vk::BufferImageCopy::default()
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .image_subresource(layers(vk::ImageAspectFlags::COLOR));
        // SAFETY: the image is in TRANSFER_SRC layout; the buffer lives until written back
        let (image, aspect, target) = (resolved.image.image, resolved.image.aspect, buffer.buffer);
        self.rec.commands(move |device, command| unsafe {
            device.cmd_copy_image_to_buffer(
                command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                target,
                &[copy],
            )
        });
        // Back to the layout draws sample it in: a draw sampling it then needs no barrier,
        // which would end the open rendering pass (`PassEnd::ResolveOutputSampled`)
        self.rec.barrier(
            image,
            aspect,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        self.writebacks_recorded.push(Writeback {
            buffer,
            address,
            width,
            height,
            endian: info & 3,
            tiled: info & (1 << 3) == 0,
            texel_bytes,
            guest_bytes,
            swap: info & RESOLVE_SWAP_RED_BLUE != 0,
        });
        Ok(())
    }

    /// Writes finished write-backs into guest memory: RGBA8 texels as 8:8:8:8 (X in the least
    /// significant byte), the endian swap applied, tiled unless linear.
    fn write_back(&mut self, bus: &mut dyn GpuBus) {
        // ZPASS_DONE counts: each entry two little-endian words, the count in the first
        // (the command processor's layout, `SAMPLE_COUNT_ENTRIES`)
        static DELAY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let delay = *DELAY.get_or_init(|| {
            std::env::var("FREY_SAMPLE_DELAY")
                .ok()
                .and_then(|t| t.parse().ok())
                .unwrap_or(0)
        });
        let frames = self.frames;
        self.delayed_samples.extend(
            std::mem::take(&mut self.sample_writes)
                .into_iter()
                .map(|(a, c, f)| (frames, a, c, f)),
        );
        let previous = occlusion_results() == OcclusionResults::Previous;
        while self
            .delayed_samples
            .front()
            .is_some_and(|&(frame, _, _, _)| frame + delay <= frames)
        {
            let (_, address, count, fail) = self.delayed_samples.pop_front().expect("checked");
            if previous {
                // Answered at the event already: kept for the address's next query
                self.previous_samples.insert(address, (count, fail));
                continue;
            }
            if let Some(event_frame) = self.sample_event_frames.get(&address) {
                let late = self.frames.saturating_sub(*event_frame).min(3) as usize;
                self.sample_lateness[late] += 1;
            }
            write_sample_counters(bus, address, count, fail);
        }
        for writeback in std::mem::take(&mut self.writebacks_ready) {
            let Some(mapped) = writeback.buffer.mapped else {
                self.context.destroy_buffer(&writeback.buffer);
                continue;
            };
            let (width, height) = (writeback.width, writeback.height);
            let image_size = writeback.texel_bytes as usize;
            let size = writeback.guest_bytes as usize;
            // SAFETY: the mapped buffer holds width × height texels the GPU finished
            let texels = unsafe {
                std::slice::from_raw_parts(mapped, (width * height) as usize * image_size)
            };
            let element_at = |x: u32, y: u32| -> usize {
                let element = if writeback.tiled {
                    frey_gpu::tiling::tiled_offset(x, y, width, size as u32)
                } else {
                    y * width + x
                };
                element as usize
            };
            // Only the bytes its texels land on: 1- and 2-byte tiled texels do not fill whole
            // 32×32 tiles of 4 KiB, and zeros past them overwrote what follows (Fable II's
            // 32×32 1:5:5:5 mip after its 64×64 one)
            let end = (0..height)
                .flat_map(|y| (0..width).map(move |x| (x, y)))
                .map(|(x, y)| (element_at(x, y) + 1) * size)
                .max()
                .unwrap_or(0);
            let mut memory = vec![0u8; end.next_multiple_of(4)];
            for y in 0..height {
                for x in 0..width {
                    let element = element_at(x, y);
                    let at = (y * width + x) as usize * image_size;
                    let texel = &texels[at..at + image_size];
                    let out = &mut memory[element * size..element * size + size];
                    pack_written_back_texel(texel, out);
                    if writeback.swap && size == 4 && image_size == 4 {
                        out.swap(0, 2);
                    }
                }
            }
            frey_gpu::compressed::swap_endian(&mut memory, writeback.endian);
            bus.write_bytes(writeback.address, &memory[..end]);
            // Its own write is not the CPU's: the output stays current
            if let Some((bytes, version)) = self.resolve_memory.get_mut(&writeback.address) {
                *version = bus.range_version(writeback.address, *bytes);
                bus.take_dirty(writeback.address, *bytes);
            }
            self.garbage.buffers.push(writeback.buffer);
        }
    }

    /// Debugging (env FREY_DUMP_RESOLVES_RAW=<dir>, with `resolved_images`): every resolve
    /// output's and packed depth companion's texels as stored, for exact comparisons of two
    /// builds (the PNG dumps round float texels to 8 bits)
    fn dump_resolves_raw(&mut self, directory: &str, addresses: &[u32]) {
        if self.finish().is_err() {
            return;
        }
        let _ = std::fs::create_dir_all(directory);
        for &address in addresses {
            for (kind, images) in [("output", &self.resolved), ("packed", &self.packed_depth)] {
                let Some(resolved) = images.get(&address) else {
                    continue;
                };
                let image = &resolved.image;
                let Ok(texels) = self.context.read_image(image, resolved.layout) else {
                    continue;
                };
                let path = format!(
                    "{directory}/{kind}-{address:08x}-{}x{}-{}.raw",
                    image.width,
                    image.height,
                    image.format.as_raw()
                );
                let _ = std::fs::write(path, texels);
            }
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

/// The size of the pooled transfer buffer for `size` bytes
fn pooled_size(size: u64) -> u64 {
    size.max(BUFFER_POOL_MIN_BYTES).next_power_of_two()
}

/// RB_COLORCONTROL's alpha-to-mask bit affects only draws in colour mode.
fn draw_alpha_to_coverage(depth_only: bool, color_control: u32) -> bool {
    !depth_only && color_control & ALPHA_TO_MASK_ENABLE != 0
}

/// Xenos stores independent RGB and alpha blend equations. A masked channel never
/// writes the equation's result. Give its equation a canonical value so such changes
/// do not create another Vulkan pipeline or dynamic blend state.
fn blend_control_for_mask(control: u32, mask: u32) -> u32 {
    const EQUATION_MASK: u32 = 0x1FFF;
    const COPY_SOURCE: u32 = 1; // ONE, ADD, ZERO.
    let rgb = control & EQUATION_MASK;
    let alpha = (control >> 16) & EQUATION_MASK;
    if mask == 0 || (rgb == 0 && alpha == 0) {
        return 0;
    }
    let rgb = if mask & 7 != 0 { rgb } else { COPY_SOURCE };
    let alpha = if mask & 8 != 0 { alpha } else { COPY_SOURCE };
    if rgb == COPY_SOURCE && alpha == COPY_SOURCE {
        0
    } else {
        rgb | (alpha << 16)
    }
}

/// The colour targets' blending and write masks of `key` (RB_BLENDCONTROL0-3, RB_COLOR_MASK)
/// The pipeline's colour blend attachments: its targets', then (`slots` past them, unused
/// attachments) none written
pub(crate) fn color_attachments(
    key: &PipelineKey,
    slots: usize,
) -> Result<Vec<vk::PipelineColorBlendAttachmentState>, String> {
    let mut attachments = Vec::with_capacity(slots.max(key.targets as usize));
    for target in 0..key.targets as usize {
        let mut attachment = vk::PipelineColorBlendAttachmentState::default().color_write_mask(
            vk::ColorComponentFlags::from_raw((key.color_mask >> (4 * target)) & 0xF),
        );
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
    attachments.resize(
        slots.max(key.targets as usize),
        vk::PipelineColorBlendAttachmentState::default(),
    );
    Ok(attachments)
}

/// Use the format of each bound Vulkan image. The guest format remains in the EDRAM
/// target key and still controls per-draw colour conversion.
fn pipeline_attachment_formats(
    targets: [Option<TargetKey>; MAX_TARGETS],
) -> [vk::Format; MAX_TARGETS] {
    targets.map(|target| {
        target.map_or(vk::Format::UNDEFINED, |target| {
            color_format(target.format).expect("checked by color_target_at")
        })
    })
}

/// A depth-only draw's targets and their count: those of the open pass on its depth image
/// (`open`), so its pipeline has that pass's colour formats (`pipeline_attachment_formats`),
/// or none
fn depth_only_targets(
    open: Option<[Option<TargetKey>; MAX_TARGETS]>,
) -> ([Option<TargetKey>; MAX_TARGETS], u32) {
    let targets = open.unwrap_or([None; MAX_TARGETS]);
    let count = targets.iter().take_while(|key| key.is_some()).count() as u32;
    (targets, count)
}

/// The bound formats followed by `VK_FORMAT_UNDEFINED` for any extra unused slots.
pub(crate) fn color_formats(key: &PipelineKey, slots: usize) -> &[vk::Format] {
    &key.formats[..slots.max(key.targets as usize)]
}

/// Begins a rendering pass over `area` on colour targets `colors` (COLOR_ATTACHMENT_OPTIMAL)
/// and the depth/stencil target `depth` (DEPTH_LAYOUT), their contents kept
fn begin_target_pass(
    device: &ash::Device,
    command: vk::CommandBuffer,
    area: vk::Rect2D,
    colors: &[vk::ImageView],
    color_clears: &[Option<vk::ClearValue>],
    depth: vk::ImageView,
    depth_clear: Option<vk::ClearValue>,
) {
    let attachment = |view, layout, clear: Option<vk::ClearValue>| {
        let mut info = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(layout)
            .store_op(vk::AttachmentStoreOp::STORE);
        if let Some(value) = clear {
            info = info.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(value);
        } else {
            info = info.load_op(vk::AttachmentLoadOp::LOAD);
        }
        info
    };
    let mut attachments = [vk::RenderingAttachmentInfo::default(); MAX_TARGETS];
    for ((slot, &view), &clear) in attachments.iter_mut().zip(colors).zip(color_clears) {
        *slot = attachment(view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, clear);
    }
    let depth_attachment = attachment(depth, DEPTH_LAYOUT, depth_clear);
    // SAFETY: recording into the command buffer being recorded, outside any pass; the images
    // in the layouts named (the GPU thread's barriers before)
    unsafe {
        device.cmd_begin_rendering(
            command,
            &vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(&attachments[..colors.len()])
                .depth_attachment(&depth_attachment)
                .stencil_attachment(&depth_attachment),
        )
    };
}

/// The texels of a texture of 32-bit words (`source`, endian swapped) `size` = (width, height,
/// pitch) in texels, as 32-bit floats: the words themselves, or (`depth`) the depth of each
/// D24FS8 word (24_8 float)
fn float_word_texels(source: &[u8], size: (u32, u32, u32), tiled: bool, depth: bool) -> Vec<u8> {
    let (width, height, pitch) = size;
    let mut texels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let index = if tiled {
                tiling::tiled_offset(x, y, pitch, 4)
            } else {
                y * pitch + x
            } as usize;
            let word: [u8; 4] = source[index * 4..index * 4 + 4]
                .try_into()
                .expect("four bytes");
            if depth {
                let value = crate::depth_color::clear_depth(u32::from_le_bytes(word), true);
                texels.extend_from_slice(&value.to_le_bytes());
            } else {
                texels.extend_from_slice(&word);
            }
        }
    }
    texels
}

/// Guest source block edge and bytes per block for formats we upload from memory.
fn texture_source_element(format: u32) -> Option<(u32, u32)> {
    Some(match format {
        FORMAT_8_8_8_8 => (1, 4),
        FORMAT_8 => (1, 1),
        FORMAT_24_8 | FORMAT_24_8_FLOAT => (1, 4),
        FORMAT_32_FLOAT => (1, 4),
        FORMAT_1_5_5_5 => (1, 2),
        FORMAT_4_4_4_4 => (1, 2),
        FORMAT_5_6_5 => (1, 2),
        FORMAT_2_10_10_10 => (1, 4),
        FORMAT_16 => (1, 2),
        FORMAT_8_8 => (1, 2),
        FORMAT_16_16_16_16_EXPAND | FORMAT_32_32_FLOAT_EXPORT | FORMAT_16_16_16_16 => (1, 8),
        FORMAT_16_16_FLOAT | FORMAT_16_16_EXPAND | FORMAT_16_16 => (1, 4),
        FORMAT_16_EXPAND | FORMAT_16_FLOAT => (1, 2),
        FORMAT_32_32_32_32_FLOAT => (1, 16),
        format => match frey_gpu::compressed::block_bytes(format) {
            Some(bytes) => (4, bytes),
            None => return None,
        },
    })
}

/// The CPU uploads padded faces in full, even when the shader accesses fewer texels.
fn texture_source_face_bytes(fetch: &FetchConstant, block: u32, element: u32) -> u64 {
    let columns = fetch.pitch.max(fetch.width).div_ceil(block);
    let rows = fetch.height.div_ceil(block);
    if fetch.tiled {
        // A base in a packed mip tail can occupy the full padded tile.
        u64::from(tiling::tiled_extent(columns, rows, element))
    } else {
        u64::from(columns) * u64::from(rows) * u64::from(element)
    }
}

/// Bytes of a texel of an output or front buffer image format.
fn texel_bytes(format: vk::Format) -> u32 {
    match format {
        vk::Format::R16G16B16A16_SFLOAT => 8,
        vk::Format::R8_UNORM => 1,
        _ => 4,
    }
}

/// An image's texels as RGBA8: float texels times `scale`, clamped to [0, 1], depth (R32F) as
/// grey; 2:10:10:10 (a front buffer: Forza Horizon 2) to 8 bits a channel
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
                [
                    channel(0),
                    channel(10),
                    channel(20),
                    ((word >> 30) * 255 / 3) as u8,
                ]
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

/// The bytes of `words` as stored on the (little-endian) host
fn word_bytes(words: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding and any byte pattern is a valid u8
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}

/// adreno_rb_blend_factor → Vulkan
pub(crate) fn blend_factor(bits: u32) -> Result<vk::BlendFactor, String> {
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
pub(crate) fn blend_operation(bits: u32) -> Result<vk::BlendOp, String> {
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
    fn captures_extents(&self) -> bool {
        self.extents.is_some()
    }

    fn capture_extents_of_next_draw(&mut self) {
        if let Some(extents) = self.extents.as_mut() {
            extents.capture_next_draw();
        }
    }

    fn extents_event(&mut self, _bus: &mut dyn GpuBus, address: u32) {
        if let Some(extents) = self.extents.as_mut() {
            extents.event(address);
        }
    }

    fn write_extents(&mut self, bus: &mut dyn GpuBus) {
        if !self
            .extents
            .as_ref()
            .is_some_and(|extents| extents.has_events())
        {
            return;
        }
        // The captured positions and counters made visible to the host, then everything
        // submitted finished (the console's GPU waits here too, for the title's handler)
        self.end_pass(PassEnd::Submission);
        self.rec.commands(|device, command| {
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFORM_FEEDBACK_EXT)
                .src_access_mask(
                    vk::AccessFlags2::TRANSFORM_FEEDBACK_WRITE_EXT
                        | vk::AccessFlags2::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT,
                )
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            // SAFETY: outside any rendering pass, recording into the command buffer
            unsafe {
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().memory_barriers(&barrier),
                )
            };
        });
        if let Err(error) = self.finish_for("extents") {
            self.log.push(format!("extents: {error}"));
            if let Some(extents) = self.extents.as_mut() {
                extents.reset();
            }
            return;
        }
        let dump = frey_gpu::renderer::extents_dump(self.frames).then_some(self.frames);
        if let Some(extents) = self.extents.as_mut() {
            extents.write(bus, dump);
        }
    }

    fn idle(&mut self, bus: &mut dyn GpuBus) {
        // Exported memory goes to the GPU and into memory as soon as it is done, without
        // waiting here (`publish_exports`)
        if let Err(error) = self.publish_exports(bus) {
            self.log.push(format!("memory export at idle: {error}"));
        }
        if !self.slot.sample_events.is_empty() && occlusion_results() == OcclusionResults::Exact {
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
        if self.rec.failed() {
            return false;
        }
        // Memory exports sent ahead are read out when their submission retires: the thread
        // keeps looking (`poll`) while one is on the GPU, or a draw reading them waits for it
        // later. With previous occlusion results nothing else kept it looking, and Fable II's
        // export readers waited 10 s in a run (402 waits; 1 with exact results)
        if !self.exports_pending.is_empty() || !self.exports_ready.is_empty() {
            return true;
        }
        // Previous results: the title got its answers at the events, nothing is owed
        if occlusion_results() == OcclusionResults::Previous {
            return false;
        }
        !self.slot.sample_events.is_empty()
            || self
                .in_flight
                .iter()
                .any(|flight| !flight.slot.sample_events.is_empty())
    }

    fn sample_count(&mut self, bus: &mut dyn GpuBus, address: u32) -> bool {
        // An event with no draw since the previous event uses the same query prefix.
        // The next query begins at the next draw, with that draw's sample scale.
        self.close_query();
        self.sample_events += 1;
        self.sample_event_frames.insert(address, self.frames);
        self.slot
            .sample_events
            .push((address, self.slot.queries_ended, self.slot.fails_ended));
        if self.logging_samples() {
            eprintln!(
                "sample event frame {} {address:08X} window {:08X} scissor {:08X}-{:08X} draws {} closed {}",
                self.frames,
                bus.registers().get(reg::PA_SC_WINDOW_OFFSET),
                bus.registers().get(reg::PA_SC_WINDOW_SCISSOR_TL),
                bus.registers().get(reg::PA_SC_WINDOW_SCISSOR_BR),
                self.draws,
                self.slot.queries_ended
            );
        }
        self.counting_samples = true;
        if occlusion_results() == OcclusionResults::Previous {
            // The count this address got the last time, now: the title reads it at once (its
            // query loop never waits); this event's count is kept for the next time
            let (count, fail) = match self.previous_samples.get(&address) {
                Some(&counts) => counts,
                None => {
                    self.unknown_samples = self.unknown_samples.wrapping_add(UNKNOWN_SAMPLES_STEP);
                    (self.unknown_samples, 0)
                }
            };
            write_sample_counters(bus, address, count, fail);
            self.ignored_note(
                "occlusion query answered with its previous result (FREY_OCCLUSION=previous)",
            );
        }
        if self.slot.queries_ended + 1 >= SAMPLE_QUERIES {
            // The pool is full: the next recording opens a query of its own
            if let Err(error) = self.flush() {
                self.log.push(format!("sample count flush: {error}"));
            }
        }
        true
    }

    fn draw(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        let began = crate::frame_costs::now_nanos();
        let result = self.draw_any(bus, draw);
        // A capture asked for belongs to this draw only: one that did not reach it (another
        // path, an error) leaves its event the whole surface, never the next draw captured
        if let Some(extents) = self.extents.as_mut() {
            extents.disarm();
        }
        self.busy_nanos += crate::frame_costs::now_nanos() - began;
        result
    }

    fn frame_end(&mut self, bus: &mut dyn GpuBus, front_buffer: u32) {
        let began = crate::frame_costs::now_nanos();
        // Captures no interrupt read this frame: finish in-flight GPU writes before reusing
        // the single-buffered positions/counters from offset 0 on the next frame.
        if self
            .extents
            .as_ref()
            .is_some_and(|extents| extents.has_captures())
        {
            let _ = self.finish_for("extents");
        }
        if let Some(extents) = self.extents.as_mut() {
            extents.reset();
        }
        self.end_frame(bus, front_buffer);
        self.busy_nanos += crate::frame_costs::now_nanos() - began;
        // Pipelines the threads made since: the disk cache has them to save
        let (pipelines_made, pipeline_nanos) = self.pipeline_pool.counters();
        for _ in self.pipelines_seen..pipelines_made {
            self.pipeline_cache.note_created();
        }
        self.pipelines_seen = pipelines_made;
        let counters = crate::frame_costs::Counters {
            busy: self.busy_nanos,
            shader_nanos: self.shader_nanos.0,
            shaders: self.shaders.len() as u64,
            pipeline_nanos,
            pipelines: pipelines_made,
            texture_nanos: self.texture_upload_nanos,
            textures: self.upload_reasons.iter().sum(),
            outputs: self.outputs_made[0] + self.outputs_made[1],
            submissions: self.submissions,
            draws: self.draws,
            recording: self.rec.busy_nanos(),
            submission_waits: self.rec.submission_wait_nanos(),
            fence_waits: self.fence_wait_nanos,
            pipeline_waits: self.rec.pipeline_wait_nanos(),
            gpu_work: self.gpu_timing.completed().1 as u64,
        };
        self.frame_costs
            .frame_end(counters, self.frames, self.rec.presenting());
        // Published now and then: the session's report reads it without the processor's lock
        if self.frames % REPORT_PUBLISH_FRAMES == 0 {
            let began = std::time::Instant::now();
            crate::stall::publish_report(self.report());
            if env_once!("FREY_LONG_FRAME_LOG").is_some() {
                eprintln!(
                    "report published at frame {}: {:.2} ms",
                    self.frames,
                    began.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        // Screen extents so far, with the pass timing's window (the CLI prints no final report)
        if self.frames % crate::pass_timing::WINDOW_FRAMES == 0 {
            if let Some(e) = self.extents.as_ref() {
                eprintln!(
                    "screen extents at frame {}: draws captured {}, events written {}, of them whole surface {}; draws without room {}, captured without vertices {}",
                    self.frames, e.captured, e.written, e.whole, e.overflows, e.uncaptured
                );
            }
        }
        // FREY_PASS_TIMING: the device time by pass of the last window, then counted afresh
        if self.frames % crate::pass_timing::WINDOW_FRAMES == 0 {
            let window = std::mem::take(&mut self.pass_totals);
            let text = window.report(crate::pass_timing::WINDOW_FRAMES);
            if !text.is_empty() {
                let names = [
                    "hit",
                    "no entry",
                    "short",
                    "rewritten",
                    "cached",
                    "no version",
                    "no room",
                    "volatile",
                    "part",
                ];
                let mut words = String::new();
                for (why, row) in self.vertex_words_window.iter().enumerate() {
                    for (went, &count) in row.iter().enumerate().filter(|(_, c)| **c > 0) {
                        words += &format!(
                            " {}->{} {:.0}k",
                            names[why],
                            names[went],
                            count as f64 / crate::pass_timing::WINDOW_FRAMES as f64 / 1000.0
                        );
                    }
                }
                eprintln!(
                    "frame {}:{text}\n  vertex words copied a frame (why missed -> where):{words}; volatile words an earlier copy served {:.0}k",
                    self.frames,
                    self.volatile_reused_words as f64 / crate::pass_timing::WINDOW_FRAMES as f64 / 1000.0
                );
            }
            self.vertex_words_window = Default::default();
            self.volatile_reused_words = 0;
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
        let info = self.latest_frame_after(None, rgba)?;
        Some((info.width, info.height))
    }

    fn latest_frame_after(&mut self, after: Option<u64>, rgba: &mut Vec<u8>) -> Option<FrameInfo> {
        self.poll();
        let (buffer, readback) = self.shown.as_ref()?;
        let info = readback.info;
        if after.is_some_and(|after| info.sequence <= after) {
            return None;
        }
        let (width, height, format) = (info.width, info.height, readback.format);
        let mapped = buffer.mapped?;
        let size = (width * height * texel_bytes(format)) as usize;
        // SAFETY: the buffer holds the frame a finished submission copied there
        let texels = unsafe { std::slice::from_raw_parts(mapped, size) };
        rgba.clear();
        match format {
            vk::Format::R8G8B8A8_UNORM => rgba.extend_from_slice(texels),
            other => rgba.extend(rgba8(other, texels.to_vec(), 1.0)),
        }
        Some(info)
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
        let mut lines = self.log.clone();
        lines.extend(self.rec.take_notes());
        lines
    }

    fn resolved_images(&mut self) -> Vec<(u32, u32, u32, Vec<u8>)> {
        let mut addresses: Vec<u32> = self.resolved.keys().copied().collect();
        addresses.sort_unstable();
        if let Some(directory) = env_once!("FREY_DUMP_RESOLVES_RAW") {
            self.dump_resolves_raw(directory, &addresses);
        }
        addresses
            .into_iter()
            .filter_map(|address| {
                let (width, height, pixels) = self.read_resolved(address)?;
                Some((address, width, height, pixels))
            })
            .collect()
    }

    fn completed_work(&self) -> Option<RendererWork> {
        let (count, elapsed_ns, ..) = self.gpu_timing.completed();
        Some(RendererWork {
            device_elapsed_ns: (count != 0).then_some(elapsed_ns as u64),
            submission_wait_ns: self.rec.submission_wait_nanos(),
            fence_wait_ns: self.fence_wait_nanos,
        })
    }

    fn report(&self) -> String {
        self.diagnostic_report()
    }
}

impl VulkanRenderer {
    /// `Renderer::draw` without its time accounting
    fn draw_any(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        // Debugging (env FREY_LOG_FRAME_DRAWS=<frame>): every draw of that frame in order
        if debug().frame_draws == Some(self.frames) {
            let r = bus.registers();
            eprintln!(
                "frame draw {} vs {:08x} ps {:08x} prim {} count {} source {} major {} vgt {:08X?} ib {:08X} surface {:08X} color {:08X} depth {:08X} blend {:08X} colorcontrol {:08X} alpharef {} mode {:08X} depthcontrol {:08X} mask {:08X} window {:08X} t0 {:08X} vport {:?} vte {:08X} clip {:08X} sc_mode {:08X} poly_offset {:?} stencil {:08X} {:08X} depth_clear {:08X} fetch {:08X?} const windows {:08X} {:08X} ps c0-5 {:?} window scissor {:08X}-{:08X} screen scissor {:08X}-{:08X} bools {:08X?}",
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
                r.get(reg::RB_COLOR_INFO),
                r.get(reg::RB_DEPTH_INFO),
                r.get(reg::RB_BLEND_CONTROL),
                r.get(reg::RB_COLORCONTROL),
                f32::from_bits(r.get(reg::RB_ALPHA_REF)),
                r.get(reg::RB_MODECONTROL),
                r.get(reg::RB_DEPTHCONTROL),
                r.get(reg::RB_COLOR_MASK),
                r.get(reg::PA_SC_WINDOW_OFFSET),
                r.get(reg::FETCH_CONSTANTS + 1),
                (0x210F..0x2115).map(|i| f32::from_bits(r.get(i))).collect::<Vec<_>>(),
                r.get(reg::PA_CL_VTE_CNTL),
                r.get(reg::PA_CL_CLIP_CNTL),
                // PA_SU_SC_MODE_CNTL and PA_SU_POLY_OFFSET_FRONT/BACK_SCALE/OFFSET (a2xx rnndb)
                r.get(reg::PA_SU_SC_MODE_CNTL),
                (0x2380..0x2384).map(|i| f32::from_bits(r.get(i))).collect::<Vec<_>>(),
                r.get(reg::RB_STENCILREFMASK),
                r.get(reg::RB_STENCILREFMASK_BF),
                r.get(reg::RB_DEPTH_CLEAR),
                (0..42).map(|i| r.get(reg::FETCH_CONSTANTS + i)).collect::<Vec<_>>(),
                r.get(reg::SQ_VS_CONST),
                r.get(reg::SQ_PS_CONST),
                (0..24).map(|i| f32::from_bits(r.get(reg::FLOAT_CONSTANTS + shader::STAGE_CONSTANTS * 4 + i))).collect::<Vec<_>>(),
                r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
                r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
                r.get(reg::PA_SC_SCREEN_SCISSOR_TL),
                r.get(reg::PA_SC_SCREEN_SCISSOR_BR),
                (0..8).map(|i| r.get(BOOL_CONSTANTS + i)).collect::<Vec<_>>(),
            );
        }
        match bus.registers().get(reg::RB_MODECONTROL) & 7 {
            MODE_COLOR_DEPTH => self.draw_color(bus, draw),
            MODE_DEPTH_ONLY => {
                self.depth_only = true;
                let result = self.draw_color(bus, draw);
                self.depth_only = false;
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

    /// `Renderer::frame_end` without its time accounting
    fn end_frame(&mut self, bus: &mut dyn GpuBus, front_buffer: u32) {
        self.frames += 1;
        self.pipeline_cache.save(&self.context.device, false);
        self.update_presenter();
        self.log_front_buffer(front_buffer);
        if !self.present_front_buffer(bus, front_buffer) && !crate::present::active() {
            self.copy_front_buffer(bus, front_buffer);
        }
        // Exported memory into memory once done, without waiting (`publish_exports`)
        if let Err(error) = self.publish_exports(bus) {
            self.log
                .push(format!("memory export at frame end: {error}"));
        }
        if self.flush().is_ok() {
            self.gpu_timing
                .trace_frame_boundary(self.frames, self.submissions);
        }
        // At most one frame queued ahead of the screen: the GPU finishes the previous frame
        // before this thread takes the next one's commands. Frames queued deeper only add
        // latency ("buffer-stuffing", Android frame pacing guide; libretro's Hard GPU Sync
        // limits "how many frames ahead the cpu can calculate"). FREY_FRAMES_AHEAD_UNLIMITED=1
        // turns the limit off (the submission slots alone bound the queue then).
        if env_once!("FREY_FRAMES_AHEAD_UNLIMITED").is_none() {
            if let Some(previous) = self.previous_frame_submission {
                let before = std::mem::replace(
                    &mut self.wait_reason,
                    "previous frame (one frame ahead at most)",
                );
                while self
                    .in_flight
                    .front()
                    .is_some_and(|flight| flight.number <= previous)
                {
                    if let Err(error) = self.retire_oldest() {
                        self.log.push(format!("frame pacing wait: {error}"));
                        break;
                    }
                }
                self.wait_reason = before;
            }
            self.previous_frame_submission = self.submissions.checked_sub(1);
        }
        self.poll();
        self.write_back(bus);
        if debug().output_stats.contains(&self.frames) {
            self.log_output_stats();
        }
        // In order with the recording thread's commands: the capture holds what it records
        if let Some(renderdoc) = self.renderdoc {
            match self.capture {
                Capture::Asked => {
                    self.rec.host(move || renderdoc.start());
                    self.capture = Capture::Capturing;
                }
                Capture::Capturing => {
                    self.rec.host(move || renderdoc.end());
                    self.capture = Capture::Idle;
                }
                Capture::Idle => {}
            }
        }
    }
}

impl VulkanRenderer {
    /// Lowers a shader for the interpreter and appends its program to `programs`: its first
    /// entry and whether it exports depth
    fn prepare_program(
        &mut self,
        words: &[u32],
        stage: Stage,
        translated: &Translated,
        (volumes, cubes): (u32, u32),
        control: &shader::ControlConstants,
    ) -> Result<(u32, bool), String> {
        if translated
            .texture_bindings
            .iter()
            .any(|binding| !binding.sampler.is_empty())
        {
            return Err("instruction sampler overrides".into());
        }
        let layout = crate::interpreter::Layout {
            vertex_slots: &translated.vertex_slots,
            textures: &translated.textures,
            volumes,
            cubes,
        };
        let program = crate::interpreter::lower(words, stage, &layout, control)?;
        let start = self.programs_used;
        if start + program.words.len() > PROGRAM_WORDS {
            return Err("program buffer full".into());
        }
        let Some(mapped) = self.programs.mapped else {
            return Err("program buffer not mapped".into());
        };
        // SAFETY: inside the mapped buffer (checked above); the GPU reads only entries of
        // programs already written (a draw names its program after this returns)
        unsafe {
            std::ptr::copy_nonoverlapping(
                program.words.as_ptr(),
                mapped.cast::<u32>().add(start),
                program.words.len(),
            );
        }
        self.programs_used += program.words.len();
        Ok((
            (start / crate::interpreter::ENTRY_WORDS) as u32,
            program.writes_depth,
        ))
    }

    /// The interpreter pipeline for a draw of `key` (made on the pipeline threads into the
    /// shared cache: after the first, the driver reuses the compiled interpreter and a new
    /// state costs about nothing), with the two programs' entries; None when a shader cannot
    /// run there (counted by reason)
    fn interpreter_pipeline(
        &mut self,
        key: PipelineKey,
        topology: vk::PrimitiveTopology,
        pixel_hash: u64,
    ) -> Option<(crate::pipeline_pool::PipelineRef, [u32; 2])> {
        use crate::pipeline_pool::PipelineRef;
        let interpreter = self.interpreter?;
        let stages = interpreter_stages();
        if self.context.device.sampler_lod_bias_in_shader.is_some() {
            let samples = |key| {
                self.shaders
                    .get(&key)
                    .and_then(|shader| shader.as_ref().ok())
                    .is_some_and(|shader| shader.translated.texture_mask != 0)
            };
            if (stages != "ps" && samples(key.vertex)) || (stages != "vs" && samples(key.pixel)) {
                *self
                    .interpreter_refusals
                    .entry("shader sampler LOD bias".into())
                    .or_default() += 1;
                return None;
            }
        }
        let program = |key: u64| match self.shaders.get(&key) {
            Some(Ok(shader)) => shader.program.clone(),
            _ => Err("shader not translated".into()),
        };
        let (vertex, pixel) = match (program(key.vertex), program(key.pixel)) {
            (Ok(vertex), Ok(pixel)) => (vertex, pixel),
            (Err(reason), _) | (_, Err(reason)) => {
                *self.interpreter_refusals.entry(reason).or_default() += 1;
                return None;
            }
        };
        // Debugging (env FREY_INTERPRETER_STAGES=vs|ps): one stage interpreted, the other the
        // translation (its shader key stays in the state), to tell which stage is wrong
        let state = InterpreterState {
            key: PipelineKey {
                vertex: if stages == "ps" { key.vertex } else { 0 },
                pixel: if stages == "vs" { key.pixel } else { 0 },
                alpha_to_coverage: key.alpha_to_coverage
                    && env_once!("FREY_INTERPRETER_NO_A2C").is_none(),
                ..key
            },
            writes_depth: pixel.1,
            show: show_for(pixel_hash),
        };
        let pipeline = match self.interpreter_pipelines.get(&state) {
            Some(PipelineRef::Pending(pending)) => match pending.try_get() {
                Some(Ok(made)) => {
                    self.interpreter_pipelines
                        .insert(state, PipelineRef::Ready(made));
                    PipelineRef::Ready(made)
                }
                Some(Err(reason)) => {
                    *self
                        .interpreter_refusals
                        .entry(format!("interpreter pipeline: {reason}"))
                        .or_default() += 1;
                    return None;
                }
                None => PipelineRef::Pending(pending.clone()),
            },
            Some(ready) => ready.clone(),
            None => {
                let (device, cache, layout) = (
                    self.context.vk().clone(),
                    self.pipeline_cache.cache,
                    self.pipeline_layout,
                );
                let depth_clamp = self.context.device.depth_clamp;
                let eds3 = self.context.device.eds3;
                let module = |key: u64| {
                    self.shaders
                        .get(&key)
                        .and_then(|s| s.as_ref().ok())
                        .and_then(|s| s.module.get_or_build().ok().map(|c| c.module))
                };
                let pixel_module = if stages == "vs" {
                    module(key.pixel).unwrap_or(interpreter.pixel)
                } else if state.writes_depth {
                    interpreter.pixel_depth
                } else {
                    interpreter.pixel
                };
                let vertex_module = if stages == "ps" {
                    module(key.vertex).unwrap_or(interpreter.vertex)
                } else {
                    interpreter.vertex
                };
                let spec_used = stages != "vs";
                let spec = state.show.map(|value| value as u32);
                let pending = self.pipeline_pool.make(
                    move || {
                        build_pipeline_spec(
                            &device,
                            cache,
                            layout,
                            state.key,
                            topology,
                            vertex_module,
                            pixel_module,
                            depth_clamp,
                            eds3,
                            spec_used.then_some(spec),
                        )
                    },
                    "interpreter".to_string(),
                );
                self.interpreter_pipelines
                    .insert(state, PipelineRef::Pending(pending.clone()));
                PipelineRef::Pending(pending)
            }
        };
        self.interpreter_draws += 1;
        Some((pipeline, [vertex.0, pixel.0]))
    }
}

impl VulkanRenderer {
    /// Measuring (env FREY_INTERPRETER_MEASURE=1): makes one interpreter pipeline per fixed
    /// state of the pipelines made (no pipeline cache: as on a first launch), timed
    fn measure_interpreter(&self) -> String {
        let device = self.context.vk();
        let interpreter = match crate::interpreter::Interpreter::new(device) {
            Ok(interpreter) => interpreter,
            Err(reason) => return format!("\n  interpreter: {reason}"),
        };
        let mut states = HashMap::default();
        for key in self.pipelines.keys() {
            let state = (
                key.blend,
                key.color_mask,
                key.alpha_to_coverage,
                key.targets,
                key.formats,
                key.clip_disabled,
                key.topology,
                key.cull,
                key.depth,
            );
            states.entry(state).or_insert(*key);
        }
        let depth_clamp = self.context.device.depth_clamp;
        let eds3 = self.context.device.eds3;
        let make = |key: &PipelineKey,
                    cache: vk::PipelineCache,
                    extra: vk::PipelineCreateFlags,
                    base: vk::Pipeline| {
            let began = std::time::Instant::now();
            let made = build_pipeline_from(
                device,
                cache,
                self.pipeline_layout,
                *key,
                vk::PrimitiveTopology::from_raw(key.topology),
                interpreter.vertex,
                interpreter.pixel,
                depth_clamp,
                eds3,
                extra,
                base,
                None,
                None,
            );
            (began.elapsed().as_secs_f64() * 1e3, made.ok())
        };
        let destroy = |pipeline: Option<vk::Pipeline>| {
            if let Some(pipeline) = pipeline {
                // SAFETY: never bound
                unsafe { device.destroy_pipeline(pipeline, None) };
            }
        };
        let keys: Vec<PipelineKey> = states.values().copied().collect();
        let summary = |times: &[f64]| {
            let total: f64 = times.iter().sum();
            let mut sorted = times.to_vec();
            sorted.sort_by(|a, b| a.total_cmp(b));
            format!(
                "{} in {total:.0} ms (first {:.0}, median {:.0}, longest {:.0})",
                times.len(),
                times.first().copied().unwrap_or(0.0),
                sorted.get(sorted.len() / 2).copied().unwrap_or(0.0),
                sorted.last().copied().unwrap_or(0.0)
            )
        };
        let mut lines = Vec::new();
        // 1. One shared pipeline cache for all states
        // SAFETY: an empty cache, destroyed below
        let cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .unwrap_or(vk::PipelineCache::null());
        let times: Vec<f64> = keys
            .iter()
            .map(|key| {
                let (ms, p) = make(
                    key,
                    cache,
                    vk::PipelineCreateFlags::empty(),
                    vk::Pipeline::null(),
                );
                destroy(p);
                ms
            })
            .collect();
        lines.push(format!("shared cache: {}", summary(&times)));
        // SAFETY: no pipeline creation uses it any more
        unsafe { device.destroy_pipeline_cache(cache, None) };
        // 2. Derivatives of the first
        let (first_ms, base) = make(
            &keys[0],
            vk::PipelineCache::null(),
            vk::PipelineCreateFlags::ALLOW_DERIVATIVES,
            vk::Pipeline::null(),
        );
        let mut times = vec![first_ms];
        for key in &keys[1..] {
            let (ms, p) = make(
                key,
                vk::PipelineCache::null(),
                vk::PipelineCreateFlags::DERIVATIVE,
                base.unwrap_or(vk::Pipeline::null()),
            );
            destroy(p);
            times.push(ms);
        }
        destroy(base);
        lines.push(format!("derivatives: {}", summary(&times)));
        // 3. One field changed from a base, each against a shared cache holding the base
        // SAFETY: as above
        let cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .unwrap_or(vk::PipelineCache::null());
        let base_key = keys[0];
        let (base_ms, p) = make(
            &base_key,
            cache,
            vk::PipelineCreateFlags::empty(),
            vk::Pipeline::null(),
        );
        destroy(p);
        let (same_ms, p) = make(
            &base_key,
            cache,
            vk::PipelineCreateFlags::empty(),
            vk::Pipeline::null(),
        );
        destroy(p);
        let mut variants = vec![
            format!("base {base_ms:.0}"),
            format!("same again {same_ms:.0}"),
        ];
        let mut changed = |name: &str, key: PipelineKey| {
            let (ms, p) = make(
                &key,
                cache,
                vk::PipelineCreateFlags::empty(),
                vk::Pipeline::null(),
            );
            destroy(p);
            variants.push(format!("{name} {ms:.0}"));
        };
        changed(
            "cull",
            PipelineKey {
                cull: base_key.cull ^ 3,
                ..base_key
            },
        );
        changed(
            "depth",
            PipelineKey {
                depth: base_key.depth ^ 0x6,
                ..base_key
            },
        );
        changed(
            "topology",
            PipelineKey {
                topology: if base_key.topology == vk::PrimitiveTopology::TRIANGLE_LIST.as_raw() {
                    vk::PrimitiveTopology::TRIANGLE_STRIP.as_raw()
                } else {
                    vk::PrimitiveTopology::TRIANGLE_LIST.as_raw()
                },
                ..base_key
            },
        );
        let mut blend = base_key.blend;
        blend[0] = if blend[0] == 0 { 0x0001_0405 } else { 0 };
        changed("blend", PipelineKey { blend, ..base_key });
        changed(
            "color mask",
            PipelineKey {
                color_mask: base_key.color_mask ^ 0x8,
                ..base_key
            },
        );
        let mut formats = base_key.formats;
        formats[0] = if formats[0] == vk::Format::R8G8B8A8_UNORM {
            vk::Format::R16G16_SFLOAT
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        changed(
            "format",
            PipelineKey {
                formats,
                ..base_key
            },
        );
        // SAFETY: as above
        unsafe { device.destroy_pipeline_cache(cache, None) };
        lines.push(format!(
            "one field changed (ms, shared cache): {}",
            variants.join(", ")
        ));
        interpreter.destroy(device);
        format!(
            "\n  interpreter pipelines (one thread):\n    {}",
            lines.join("\n    ")
        )
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        let finished = self.finish().is_ok();
        // Join the recording thread before releasing anything it could have handed to Vulkan.
        self.rec.stop();
        if !finished || self.rec.failed() {
            // SAFETY: the recorder joined, so it can no longer access the queue.
            let _ = unsafe { self.context.vk().device_wait_idle() };
        }
        self.pipeline_pool.finish();
        if let Some(libraries) = &self.libraries {
            libraries.destroy();
        }
        self.pool_resetter.finish();
        self.destroy_submissions();
        // SAFETY: the GPU is idle (finish waited)
        unsafe {
            self.context
                .vk()
                .destroy_descriptor_pool(self.texture_set_pool, None);
        }
        self.print_trace();
        self.context.destroy_buffer(&self.vertex_cache_buffer);
        self.context.destroy_buffer(&self.index_cache_buffer);
        self.context.destroy_buffer(&self.trace_buffer);
        self.context.destroy_buffer(&self.programs);
        if let Some(extents) = self.extents.take() {
            extents.destroy(&self.context);
        }
        if let Some(interpreter) = &self.interpreter {
            interpreter.destroy(self.context.vk());
        }
        if let Some(decoder) = &self.texture_decoder {
            decoder.destroy(self.context.vk());
        }
        if let Some((buffer, ..)) = self.shown.take() {
            self.context.destroy_buffer(&buffer);
        }
        for buffer in std::mem::take(&mut self.buffer_pool) {
            self.context.destroy_buffer(&buffer);
        }
        self.pipeline_cache.destroy(&self.context.device);
        crate::present::set_active(self.window_changes, false);
        let device = self.context.vk();
        // SAFETY: the GPU is idle (flush waited); everything here is ours
        unsafe {
            for pipeline in self
                .pipelines
                .values()
                .chain(self.interpreter_pipelines.values())
            {
                let made = match pipeline {
                    crate::pipeline_pool::PipelineRef::Ready(pipeline) => Some(*pipeline),
                    crate::pipeline_pool::PipelineRef::Pending(pending) => {
                        pending.try_get().and_then(Result::ok)
                    }
                };
                let Some(pipeline) = made else { continue };
                device.destroy_pipeline(pipeline, None);
            }
            for shader in self.shaders.values().flatten() {
                shader.module.destroy();
            }
            device.destroy_sampler(self.sampler, None);
            self.samplers.destroy(device);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            if let Some(stages) = self.patch_stages {
                stages.destroy(device);
            }
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_descriptor_set_layout(self.buffer_layout, None);
        }
        for target in self
            .targets
            .values()
            .chain(self.depth_targets.values())
            .chain(self.msaa_color_resolved.values())
            .chain(self.msaa_depth_resolved.values())
        {
            self.context.destroy_image(&target.image);
        }
        for resolved in self
            .resolved
            .values()
            .chain(self.parked.values())
            .chain(self.packed_depth.values())
        {
            self.context.destroy_image(&resolved.image);
        }
        for cropped in self.cropped.values() {
            self.context.destroy_image(&cropped.image);
        }
        for (image, _, _) in self.stacked.values() {
            self.context.destroy_image(image);
        }
        for (_, cube) in self.resolved_cubes.drain() {
            cube.destroy(&self.context);
        }
        self.copier.destroy(self.context.vk());
        self.gamma_pass.destroy(self.context.vk());
        if let Some((image, ..)) = self.ramp_image.take() {
            self.context.destroy_image(&image);
        }
        if let Some(graded) = self.graded.take() {
            self.context.destroy_image(&graded.image);
        }
        self.depth_color.destroy(self.context.vk());
        self.edram_transfer.destroy(self.context.vk());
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

/// Pack one export record without allocating. This preserves the existing format,
/// rounding and word ordering; endian conversion is performed by the caller.
fn memory_export_words(data: [u32; 4], format: u32, info: u32) -> Option<([u32; 4], usize)> {
    let half = |bits: u32| u32::from(float_to_half(bits));
    // 16:16:16:16 fixed: eA.z bit 16 signed, bit 17 integer (assumption, by analogy with R600's
    // FORMAT_COMP_ALL / NUM_FORMAT_ALL: Gears of War 3's GPU memory copy exports with bit 17
    // the raw 16-bit values its integer fetch read, up to 65535, in floats); else normalized
    // to 0..1 or -1..1
    let (signed, integer) = (info & 1 << 16 != 0, info & 1 << 17 != 0);
    let fixed16 = |bits: u32| -> u32 {
        let value = f32::from_bits(bits);
        let stored = match (integer, signed) {
            (true, false) => value.round().clamp(0.0, 65535.0),
            (true, true) => value.round().clamp(-32768.0, 32767.0),
            (false, false) => (value.clamp(0.0, 1.0) * 65535.0).round(),
            (false, true) => (value.clamp(-1.0, 1.0) * 32767.0).round(),
        };
        stored as i32 as u32 & 0xFFFF
    };
    let unorm8 =
        |bits: u32| -> u32 { (f32::from_bits(bits).clamp(0.0, 1.0) * 255.0).round() as u32 };
    Some(match format {
        FORMAT_32_32_32_32_FLOAT_EXPORT => (data, 4),
        FORMAT_32_32_FLOAT_EXPORT => (data, 2),
        FORMAT_32_FLOAT => (data, 1),
        // Component 0 in the low half of each word, as vertex fetch reads 16-bit pairs
        // (`shader::packed_layout`) and as FMT_8_8_8_8 packs: Gears of War 3 copies memory
        // with a 16_16_16_16 fetch (8in32, swizzle yxwz) and export (8in16) that give the
        // bytes back only so; with component 0 high every word came out with its halves
        // swapped (its DXT mip levels moved on the GPU were noise)
        FORMAT_16_16_16_16_FLOAT => (
            [
                half(data[1]) << 16 | half(data[0]),
                half(data[3]) << 16 | half(data[2]),
                0,
                0,
            ],
            2,
        ),
        FORMAT_16_16_16_16 => (
            [
                fixed16(data[1]) << 16 | fixed16(data[0]),
                fixed16(data[3]) << 16 | fixed16(data[2]),
                0,
                0,
            ],
            2,
        ),
        FORMAT_8_8_8_8 => (
            [
                unorm8(data[3]) << 24
                    | unorm8(data[2]) << 16
                    | unorm8(data[1]) << 8
                    | unorm8(data[0]),
                0,
                0,
                0,
            ],
            1,
        ),
        _ => return None,
    })
}

#[cfg(test)]
#[path = "memexport_allocation_tests.rs"]
mod memexport_allocation_tests;

#[cfg(test)]
#[path = "coverage_tests.rs"]
mod coverage_tests;

#[cfg(test)]
mod attachment_regressions;

#[cfg(test)]
#[path = "texture_gain_tests.rs"]
mod texture_gain_tests;

#[cfg(test)]
#[path = "index_tests.rs"]
mod index_tests;

#[cfg(test)]
#[path = "writeback_tests.rs"]
mod writeback_tests;

#[cfg(test)]
#[path = "gpu_timing_tests.rs"]
mod gpu_timing_tests;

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
            control_key = control_key.rotate_left(7)
                ^ (*id as u64) << 32
                ^ control.loops[*id as usize % 32] as u64;
        }
        if stage == Stage::Pixel {
            control_key ^= (control.float10_targets as u64) << 56;
            control_key ^= (control.unorm_targets as u64) << 48;
            control_key ^= (control.param_gen as u64) << 20;
            control_key ^= (control.depth_export as u64) << 61;
            control.patch = 0;
        } else {
            control_key ^= (control.patch as u64) << 40;
            control.float10_targets = 0;
            control.unorm_targets = 0;
            control.param_gen = 0;
            control.depth_export = false;
        }
        let key = words_hash
            ^ variant.wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ (volumes as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (cubes as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ control_key.wrapping_mul(0x1656_67B1_9E37_79F9);

        key
    }

    fn pack_cf(clauses: &[u64]) -> Vec<u32> {
        clauses
            .chunks(2)
            .flat_map(|pair| {
                let slot = pair[0] as u128 | ((pair.get(1).copied().unwrap_or(0) as u128) << 48);
                [slot as u32, (slot >> 32) as u32, (slot >> 64) as u32]
            })
            .collect()
    }

    fn synthetic_loops(depth: usize, sequential: bool) -> Vec<u32> {
        let start = |id: usize| (7u64 << 44) | ((id as u64) << 16);
        let end = 8u64 << 44;
        let mut clauses = Vec::new();
        if sequential {
            for id in 0..depth {
                clauses.extend([start(id), 0, end]);
            }
        } else {
            for id in 0..depth {
                clauses.push(start(id));
            }
            clauses.push(0);
            for _ in 0..depth {
                clauses.push(end);
            }
        }
        clauses.push(2u64 << 44); // Final EXEC_END exports the loop result
        let alu_address = clauses.len().div_ceil(2) as u64;
        for clause in &mut clauses {
            if *clause == 0 {
                *clause = (1u64 << 44) | (1 << 12) | alu_address;
            }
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
        assert_eq!(
            extracted_key(0x12345678, &words, a),
            extracted_key(0x12345678, &words, b)
        );
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let key = |renderer: &mut VulkanRenderer, control| {
            renderer.control = control;
            renderer
                .shader(
                    &words,
                    0x12345678,
                    Stage::Vertex,
                    0,
                    (0, 0),
                    false,
                    renderer.control,
                )
                .unwrap()
        };
        let (ka, kb) = (key(&mut renderer, a), key(&mut renderer, b));
        assert_ne!(
            ka, kb,
            "different loop constants must get their own cache entries"
        );
        assert_eq!(
            key(&mut renderer, a),
            ka,
            "the first state finds its own entry again"
        );
        let spirv_hash = |key| {
            renderer.shaders[&key]
                .as_ref()
                .unwrap()
                .module
                .get_or_build()
                .unwrap()
                .spirv_hash
        };
        assert_ne!(spirv_hash(ka), spirv_hash(kb));
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn unbiased_clip_only_specializes_vertex_shader_keys() {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let words = synthetic_loops(1, true);
        for stage in [Stage::Vertex, Stage::Pixel] {
            let mut key = |enabled| {
                let control = shader::ControlConstants {
                    clip_unbiased_depth: enabled,
                    ..Default::default()
                };
                renderer
                    .shader_variant_key(&words, 0x12345678, stage, 0, (0, 0), control)
                    .0
            };
            let plain = key(false);
            assert_eq!(plain != key(true), stage == Stage::Vertex);
            assert_eq!(plain, key(false));
        }
    }

    #[test]
    fn audit_deep_empty_shader_returns_error() {
        let result = std::panic::catch_unwind(|| {
            shader::translate(&[], Stage::Vertex, 0, 0, 0, &Default::default())
        });
        assert!(
            matches!(result, Ok(Err(_))),
            "Empty shader must be a recoverable error, not a host panic"
        );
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
mod pipeline_key_tests {
    use super::*;

    #[test]
    fn fragment_prebuild_and_pipeline_use_draw_alpha_to_coverage() {
        assert!(draw_alpha_to_coverage(false, ALPHA_TO_MASK_ENABLE));
        assert!(draw_alpha_to_coverage(
            false,
            ALPHA_TEST_ENABLE | ALPHA_TO_MASK_ENABLE,
        ));
        assert!(!draw_alpha_to_coverage(false, ALPHA_TEST_ENABLE));
        assert!(!draw_alpha_to_coverage(true, ALPHA_TO_MASK_ENABLE));
    }

    #[test]
    fn attachment_formats_reuse_pipelines_for_guest_formats_with_the_same_vk_format() {
        let key = |format| PipelineKey {
            vertex: 1,
            pixel: 2,
            blend: [0; MAX_TARGETS],
            color_mask: 0xF,
            alpha_to_coverage: false,
            targets: 1,
            cull: 0,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST.as_raw(),
            depth: 0,
            formats: pipeline_attachment_formats([
                Some(TargetKey {
                    base: 0,
                    format,
                    pitch: 1280,
                    samples: 1,
                    msaa: 0,
                }),
                None,
                None,
                None,
            ]),
            clip_disabled: false,
            samples: 1,
        };
        let float10 = key(COLOR_2_10_10_10_FLOAT);
        let float16 = key(7);
        assert!(float10 == float16);
        assert!(float10 != key(0));
        assert_eq!(
            color_formats(&float10, 1),
            &[vk::Format::R16G16B16A16_SFLOAT]
        );
        assert_eq!(
            color_formats(&float10, MAX_TARGETS),
            &[
                vk::Format::R16G16B16A16_SFLOAT,
                vk::Format::UNDEFINED,
                vk::Format::UNDEFINED,
                vk::Format::UNDEFINED,
            ],
        );
    }
}

#[cfg(test)]
mod position_clear_tests {
    use super::*;

    #[test]
    fn only_current_attachment_clears_block_early_culling() {
        let current = TargetKey {
            base: 4,
            format: 3,
            pitch: 1120,
            samples: 1,
            msaa: 0,
        };
        let other = TargetKey {
            pitch: 560,
            ..current
        };
        let mut colors = [None; MAX_TARGETS];
        colors[0] = Some(current);
        let depth = (1, 1120, 1, 0);
        let other_depth = (1, 560, 1, 0);
        let color_clear = |key| PendingClear {
            key,
            rect: vk::Rect2D::default(),
            color: [0.0; 4],
        };
        let depth_clear = |key| PendingDepthClear {
            key,
            rect: vk::Rect2D::default(),
            depth: 1.0,
            stencil: 0,
            aspects: DEPTH_STENCIL,
        };

        let mut lower = color_clear(current);
        lower.rect.offset.y = 16;
        lower.rect.extent.height = 8;
        assert!(!has_pending_attachment_clear(
            &colors,
            depth,
            16,
            &[lower],
            &[],
        ));
        assert!(has_pending_attachment_clear(
            &colors,
            depth,
            17,
            &[lower],
            &[],
        ));

        assert!(!has_pending_attachment_clear(
            &colors,
            depth,
            16,
            &[color_clear(other)],
            &[depth_clear(other_depth)],
        ));
        assert!(has_pending_attachment_clear(
            &colors,
            depth,
            16,
            &[color_clear(current)],
            &[],
        ));
        assert!(has_pending_attachment_clear(
            &colors,
            depth,
            16,
            &[],
            &[depth_clear(depth)],
        ));
        // The part of a depth clear below the pass waits for a taller one: culled draws of
        // this pass are skipped early meanwhile
        let mut lower_depth = depth_clear(depth);
        lower_depth.rect.offset.y = 16;
        lower_depth.rect.extent.height = 8;
        assert!(!has_pending_attachment_clear(
            &colors,
            depth,
            16,
            &[],
            std::slice::from_ref(&lower_depth),
        ));
        assert!(has_pending_attachment_clear(
            &colors,
            depth,
            17,
            &[],
            std::slice::from_ref(&lower_depth),
        ));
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
    fn draw_scissor_intersects_screen_and_scaled_window_before_clamping_to_edram() {
        let mut registers = frey_gpu::registers::Registers::default();
        let offset = |x: i32, y: i32| (x as u32 & 0x7FFF) | ((y as u32 & 0x7FFF) << 16);
        registers.set(reg::PA_SC_WINDOW_OFFSET, offset(-16, -12));
        registers.set(reg::PA_SC_WINDOW_SCISSOR_TL, 12 | (30 << 16));
        registers.set(reg::PA_SC_WINDOW_SCISSOR_BR, 74 | (92 << 16));
        registers.set(reg::PA_SC_SCREEN_SCISSOR_TL, 8 | (24 << 16));
        registers.set(reg::PA_SC_SCREEN_SCISSOR_BR, 60 | (70 << 16));

        let area = VulkanRenderer::draw_scissor(&registers, 112, 2);
        assert_eq!(area.offset, vk::Offset2D { x: 16, y: 48 });
        assert_eq!(
            area.extent,
            vk::Extent2D {
                width: 96,
                height: 92
            }
        );

        registers.set(reg::PA_SC_SCREEN_SCISSOR_TL, 56 | (24 << 16));
        let area = VulkanRenderer::draw_scissor(&registers, 112, 2);
        assert_eq!(area.extent.width, 0);
        assert_eq!(area.extent.height, 92);

        registers.set(reg::PA_SC_SCREEN_SCISSOR_BR, 0);
        registers.set(
            reg::PA_SC_WINDOW_SCISSOR_TL,
            SCISSOR_WINDOW_OFFSET_DISABLE | 12 | (30 << 16),
        );
        registers.set(reg::PA_SC_WINDOW_SCISSOR_BR, 74 | (2_000 << 16));
        let area = VulkanRenderer::draw_scissor(&registers, 112, 2);
        assert_eq!(area.offset, vk::Offset2D { x: 24, y: 60 });
        assert_eq!(
            area.extent,
            vk::Extent2D {
                width: 88,
                height: TARGET_HEIGHT - 60
            }
        );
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
    use crate::guest_data::half_to_f32;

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

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn resolved_cube_replaces_an_image_when_its_face_size_changes() {
        const BASE: u32 = 0x200_000;
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let add_faces = |renderer: &mut VulkanRenderer, size| {
            let stride = tiling::tiled_size_32(size, size).next_multiple_of(CUBE_FACE_ALIGNMENT);
            for face in 0..crate::context::CUBE_FACES {
                let base = BASE + face * stride;
                let image = renderer
                    .context
                    .image(
                        size,
                        size,
                        vk::Format::R8G8B8A8_UNORM,
                        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                        vk::ImageAspectFlags::COLOR,
                    )
                    .unwrap();
                renderer.clear_new_image(image.image);
                renderer.resolved_writes += 1;
                let source = Resolved::new(
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    renderer.resolved_writes,
                    Layout {
                        base,
                        pitch: size,
                        height: size,
                        texel_bytes: 4,
                    },
                );
                if let Some(old) = renderer.resolved.insert(base, source) {
                    renderer.discard_image(old.image);
                }
            }
        };

        add_faces(&mut renderer, 16);
        let old_view = renderer.resolved_cube(BASE, 16).unwrap().unwrap();
        let old_image = renderer.resolved_cubes[&BASE].image.image;
        let old_faces = renderer.resolved_cubes[&BASE].faces;
        renderer.flush().unwrap();

        // Shrink first so a regression cannot submit a render area bigger than the
        // cached attachment. The old cube's first copy may still be in flight.
        add_faces(&mut renderer, 8);
        let resized_view = renderer.resolved_cube(BASE, 8).unwrap().unwrap();
        assert_eq!(renderer.resolved_cubes[&BASE].image.width, 8);
        assert_ne!(resized_view, old_view);
        assert_eq!(renderer.resolved_cubes.len(), 1);
        assert_eq!(renderer.garbage.attachment_views, old_faces);
        assert!(
            renderer
                .garbage
                .images
                .iter()
                .any(|image| image.image == old_image),
            "the previous cube must survive until the current submission retires"
        );
        assert_eq!(renderer.resolved_cube(BASE, 8).unwrap(), Some(resized_view));

        add_faces(&mut renderer, 32);
        assert_ne!(
            renderer.resolved_cube(BASE, 32).unwrap(),
            Some(resized_view)
        );
        assert_eq!(renderer.resolved_cubes[&BASE].image.width, 32);
        renderer.finish().unwrap();
    }

    /// A resolved depth image has two views of one guest allocation: numeric depth for
    /// depth-format fetches, and stored D24FS8 bytes for an RGBA8 reinterpretation.
    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn a_texture_takes_each_block_of_rows_from_the_output_that_wrote_it_last() {
        // Output A: 32×96, rows 0-63 written by it. Output B starts 32 rows into A (its own
        // image: it was resolved before A grew over it) and wrote rows 32-63 of A's memory
        // since. A texture of A's 96 rows: A's rows 0-31, B's 0-31, then rows 64-95 that no
        // output wrote (named; A as it was). Then a parked image holding A's rows 0-31 newer
        // than A, written 20 rows deep in A since: rows 0-19 from A, 20-31 from the parked one
        const WIDTH: u32 = 32;
        const A: u32 = 0x10_0000;
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let layout = |base, height| Layout {
            base,
            pitch: WIDTH,
            height,
            texel_bytes: 4,
        };
        let block = layout(A, 0).block_bytes();
        let b = A + block;
        let add = |renderer: &mut VulkanRenderer, base, height, written: (u32, u32)| {
            let image = renderer
                .context
                .image(
                    WIDTH,
                    height,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageAspectFlags::COLOR,
                )
                .unwrap();
            let mut output = Resolved::new(
                image,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                1,
                layout(base, height),
            );
            output.stale.remove(written);
            renderer.resolved.insert(base, output);
        };
        add(&mut renderer, b, 32, (b, b + block));
        add(&mut renderer, A, 96, (A, A + 2 * block));
        // B's write after A's: those bytes stale in A
        renderer
            .resolved
            .get_mut(&A)
            .unwrap()
            .stale
            .add((b, b + block));
        let fetch = |height: u32| {
            FetchConstant::decode(&[
                1 << 31,
                A | FORMAT_8_8_8_8,
                (WIDTH - 1) | ((height - 1) << 13),
                0,
                0,
                0,
            ])
        };
        let parts = |renderer: &mut VulkanRenderer, height| match renderer
            .texture_parts(&fetch(height), A)
        {
            TextureParts::Outputs(parts) => parts,
            TextureParts::Memory => panic!("read from memory"),
        };
        let part = |source, from_y, to_y, rows| Part {
            source: Source::Live(source),
            from_y,
            to_y,
            rows,
        };
        assert_eq!(parts(&mut renderer, 32), vec![part(A, 0, 0, 32)]);
        assert_eq!(
            parts(&mut renderer, 64),
            vec![part(A, 0, 0, 32), part(b, 0, 32, 32)]
        );
        // Rows 64-95 held by no output: A as it was, named in the report
        assert_eq!(parts(&mut renderer, 96), vec![part(A, 0, 0, 96)]);
        assert!(renderer
            .ignored_fetch
            .keys()
            .any(|note| note.contains("32 of 96 rows held by no resolve output")));
        // A parked image of A's first 32 rows wrote them after A; A wrote rows 0-19 again since
        let row = layout(A, 0).row();
        let image = renderer
            .context
            .image(
                WIDTH,
                32,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        let key = (A, vk::Format::R8G8B8A8_UNORM, WIDTH, 32);
        let mut parked = Resolved::new(
            image,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            2,
            layout(A, 32),
        );
        parked.stale.remove((A, A + block));
        parked.stale.add((A, A + 20 * row));
        renderer.parked.insert(key, parked);
        let a = renderer.resolved.get_mut(&A).unwrap();
        a.stale.add((A + 20 * row, A + block));
        assert_eq!(
            parts(&mut renderer, 64),
            vec![
                part(A, 0, 0, 20),
                Part {
                    source: Source::Parked(key),
                    from_y: 20,
                    to_y: 20,
                    rows: 12
                },
                part(b, 0, 32, 32)
            ]
        );
        // B's texture: B itself
        let b_fetch = FetchConstant::decode(&[
            1 << 31,
            b | FORMAT_8_8_8_8,
            (WIDTH - 1) | (31 << 13),
            0,
            0,
            0,
        ]);
        assert!(matches!(
            renderer.texture_parts(&b_fetch, b),
            TextureParts::Outputs(parts) if parts == vec![part(b, 0, 0, 32)]
        ));
    }

    /// A store that lands right after a vertex buffer's pages are watched must make the cached
    /// copy look written at its next use: the copy's version is the one read before the watch
    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn a_store_right_after_the_watch_makes_the_cached_vertex_copy_stale() {
        struct RacingBus {
            registers: frey_gpu::registers::Registers,
            bytes: [u8; 16],
            version: u32,
            watched: bool,
        }
        impl GpuBus for RacingBus {
            fn read_physical(&mut self, _: u32) -> u32 {
                unreachable!("the memory is lent in place")
            }
            fn write_physical(&mut self, _: u32, _: u32) {}
            fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
                &mut self.registers
            }
            fn physical_bytes(&self, _: u32, length: usize) -> Option<&[u8]> {
                self.bytes.get(..length)
            }
            /// The title stores right after the first watch: counted, and the watch ends
            fn watch(&mut self, _: u32, _: u32) {
                if !self.watched {
                    self.watched = true;
                    self.bytes = [0x22; 16];
                    self.version += 1;
                }
            }
            fn range_version(&self, _: u32, _: u32) -> Option<u32> {
                Some(self.version)
            }
        }
        const ADDRESS: u32 = 0x4000;
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = RacingBus {
            registers: Default::default(),
            bytes: [0x11; 16],
            version: 0,
            watched: false,
        };
        let key = (ADDRESS, 2);
        let mut upload = |bus: &mut RacingBus| {
            renderer
                .upload_vertex_words_looked_up(bus, key.0, key.1, 4, 4, 0, key)
                .unwrap()
                .0
        };
        // Twice: a small buffer goes into the cache at its second request
        upload(&mut bus);
        let cached = upload(&mut bus);
        assert!(cached.in_cache);
        let again = upload(&mut bus);
        assert_eq!(
            renderer.vertex_requests[VertexRequest::Rewritten as usize],
            1,
            "the copy made around the store is found written"
        );
        let _ = again;
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn volatile_vertex_upload_observes_writes_within_the_same_submission() {
        struct VertexBus {
            registers: frey_gpu::registers::Registers,
            bytes: [u8; 16],
            version: u32,
        }
        impl GpuBus for VertexBus {
            fn read_physical(&mut self, _: u32) -> u32 {
                unreachable!("the memory is lent in place")
            }
            fn write_physical(&mut self, physical: u32, word: u32) {
                assert_eq!(physical, ADDRESS);
                self.bytes[..4].copy_from_slice(&word.to_be_bytes());
                self.version += 1;
            }
            fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
                &mut self.registers
            }
            fn physical_bytes(&self, physical: u32, length: usize) -> Option<&[u8]> {
                assert_eq!(physical, ADDRESS);
                self.bytes.get(..length)
            }
            fn watch(&mut self, _: u32, _: u32) {
                panic!("volatile uploads compare their bytes instead of watching pages");
            }
            fn range_version(&self, physical: u32, length: u32) -> Option<u32> {
                assert_eq!((physical, length), (ADDRESS, 16));
                Some(self.version)
            }
        }
        const ADDRESS: u32 = 0x4000;
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = VertexBus {
            registers: Default::default(),
            bytes: [0x11; 16],
            version: 0,
        };
        let key = (ADDRESS, 2);
        let history = renderer.vertex_rewrites.entry(key).or_default();
        for frame in 1..=4 {
            history.is_volatile(frame, true);
        }
        renderer.frames = 4;
        let submission = renderer.submissions;
        let mut upload = |bus: &mut VertexBus| {
            renderer
                .upload_vertex_words_looked_up(bus, key.0, key.1, 4, 4, 0, key)
                .unwrap()
                .0
                .base
        };
        let before = upload(&mut bus);
        assert_eq!(upload(&mut bus), before);
        bus.write_physical(ADDRESS, 0x2222_2222);
        let after = upload(&mut bus);
        assert_ne!(after, before);
        assert_eq!(upload(&mut bus), after);
        assert_eq!(renderer.submissions, submission);
        let mapped = renderer.slot.upload.mapped().expect("mapped upload buffer");
        // SAFETY: these words were written by the two uploads in the still-open slot.
        unsafe {
            assert_eq!(
                mapped.cast::<u32>().add(before as usize).read(),
                0x1111_1111
            );
            assert_eq!(mapped.cast::<u32>().add(after as usize).read(), 0x2222_2222);
        }
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn depth_resolve_selects_packed_bits_and_preserves_numeric_depth_across_bands() {
        check_depth_resolve_bands(0);
        check_depth_resolve_bands(2);
    }

    fn check_depth_resolve_bands(msaa_mode: u32) {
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
        if msaa_mode != 0 && renderer.context.device.sample_count(msaa_mode) == 1 {
            eprintln!("multisample depth resolve requires FREY_MSAA=1 and hardware support");
            return;
        }
        let mut bus = DepthBus {
            registers: Default::default(),
        };
        for (register, value) in [
            (reg::RB_SURFACE_INFO, WIDTH | (msaa_mode << 16)),
            (reg::RB_COLOR_INFO, 0),
            (reg::RB_DEPTH_INFO, DEPTH_FLOAT | 1),
            (reg::RB_COPY_CONTROL, (1 << 20) | 4),
            (reg::RB_COPY_DEST_BASE, DESTINATION),
            (reg::RB_COPY_DEST_PITCH, WIDTH | ((2 * ROWS) << 16)),
        ] {
            bus.registers.set(register, value);
        }
        let target = renderer.color_target(&mut bus).unwrap();
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: WIDTH,
                height: ROWS,
            },
        };
        bus.registers.set(reg::RB_DEPTH_CLEAR, 0xE000_00A5); // E4M20 .5, stencil A5.
        renderer
            .clear_rect(&mut bus, target, area, false, true)
            .unwrap();
        renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
        // The next packet describes only the remaining 32 rows of the same 64-row image.
        // Its source starts at y=0 while its destination starts at y=32.
        bus.registers.set(reg::RB_DEPTH_CLEAR, 0xD000_005A); // E4M20 .25, stencil 5A.
        renderer
            .clear_rect(&mut bus, target, area, false, true)
            .unwrap();
        bus.registers
            .set(reg::RB_COPY_DEST_BASE, DESTINATION + WIDTH * ROWS * 4);
        bus.registers
            .set(reg::RB_COPY_DEST_PITCH, WIDTH | (ROWS << 16));
        renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
        assert_eq!(renderer.resolved[&DESTINATION].image.height, 2 * ROWS);
        let numeric_view = renderer.resolved[&DESTINATION].image.view;
        let fetch = |bus: &mut DepthBus, format| {
            let words = [
                1 << 22 | FETCH_TYPE_TEXTURE,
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
        for format in [22, 23] {
            fetch(&mut bus, format);
            assert_eq!(
                renderer.texture(&mut bus, 0).unwrap(),
                numeric_view,
                "format {format}"
            );
        }
        fetch(&mut bus, FORMAT_8_8_8_8);
        let packed_view = renderer.texture(&mut bus, 0).unwrap();
        assert_eq!(renderer.packed_depth[&DESTINATION].image.height, 2 * ROWS);
        assert_eq!(renderer.packed_depth[&DESTINATION].image.view, packed_view);
        assert_ne!(packed_view, numeric_view);
        assert_eq!(
            renderer.resolved[&DESTINATION].version,
            renderer.packed_depth[&DESTINATION].version
        );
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
        // A resolve output appeared or went (`resolved_generation`)
        renderer.resolved_generation += 1;
        let mut output = Resolved::new(
            color,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            renderer.resolved_writes,
            Layout {
                base: DESTINATION,
                pitch: WIDTH,
                height: 2 * ROWS,
                texel_bytes: 4,
            },
        );
        output.stale = Ranges::default();
        renderer.resolved.insert(DESTINATION, output);
        fetch(&mut bus, FORMAT_8_8_8_8);
        assert_eq!(renderer.texture(&mut bus, 0).unwrap(), color_view);
        assert_ne!(color_view, packed_view);
    }

    /// Predicated tiling side by side: two depth tiles of a narrow EDRAM surface resolved into
    /// one destination twice as wide, the second a tile on (Far Cry 3's 1280-wide depth from an
    /// 880-wide surface). Both land in one output, the second at its columns.
    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn depth_tiles_side_by_side_resolve_into_one_wide_output() {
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
        /// The EDRAM surface's width, one tile; the destination is two
        const SURFACE: u32 = 32;
        const DESTINATION_WIDTH: u32 = 2 * SURFACE;
        const ROWS: u32 = 32;
        const DESTINATION: u32 = 0x4000;
        /// One 32×32 tile of 4-byte elements
        const TILE_BYTES: u32 = 32 * 32 * 4;
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = DepthBus {
            registers: Default::default(),
        };
        for (register, value) in [
            (reg::RB_SURFACE_INFO, SURFACE),
            (reg::RB_COLOR_INFO, 0),
            (reg::RB_DEPTH_INFO, DEPTH_FLOAT | 1),
            (reg::RB_COPY_CONTROL, (1 << 20) | 4),
            (reg::RB_COPY_DEST_BASE, DESTINATION),
            (reg::RB_COPY_DEST_PITCH, DESTINATION_WIDTH | (ROWS << 16)),
        ] {
            bus.registers.set(register, value);
        }
        let target = renderer.color_target(&mut bus).unwrap();
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: SURFACE,
                height: ROWS,
            },
        };
        bus.registers.set(reg::RB_DEPTH_CLEAR, 0xE000_00A5); // E4M20 .5
        renderer
            .clear_rect(&mut bus, target, area, false, true)
            .unwrap();
        renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
        bus.registers.set(reg::RB_DEPTH_CLEAR, 0xD000_005A); // E4M20 .25
        renderer
            .clear_rect(&mut bus, target, area, false, true)
            .unwrap();
        bus.registers
            .set(reg::RB_COPY_DEST_BASE, DESTINATION + TILE_BYTES);
        renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
        assert!(!renderer.resolved.contains_key(&(DESTINATION + TILE_BYTES)));
        let output = &renderer.resolved[&DESTINATION];
        assert_eq!(output.image.width, DESTINATION_WIDTH);
        renderer.finish().unwrap();
        let output = &renderer.resolved[&DESTINATION];
        let bytes = renderer
            .context
            .read_image(&output.image, output.layout)
            .unwrap();
        for (index, texel) in bytes.chunks_exact(4).enumerate() {
            let x = index as u32 % DESTINATION_WIDTH;
            let depth = f32::from_le_bytes(texel.try_into().unwrap());
            let expected = if x < SURFACE { 0.5 } else { 0.25 };
            assert_eq!(
                depth,
                expected,
                "texel ({x}, {})",
                index as u32 / DESTINATION_WIDTH
            );
        }
    }

    #[test]
    fn depth_only_draw_takes_the_open_pass_formats() {
        let scene = TargetKey {
            base: 0,
            pitch: 1120,
            format: 7,
            samples: 2,
            msaa: 0,
        };
        let open = [Some(scene), None, None, None];
        let (targets, count) = depth_only_targets(Some(open));
        assert!(targets == open);
        assert_eq!(count, 1);
        // Not VK_FORMAT_UNDEFINED for the pass's attachment (Turnip lost the colour drawn
        // after such a pipeline in Fable II's scene pass)
        assert_eq!(
            pipeline_attachment_formats(targets)[0],
            vk::Format::R16G16B16A16_SFLOAT
        );
        let (targets, count) = depth_only_targets(None);
        assert!(targets == [None; MAX_TARGETS]);
        assert_eq!(count, 0);
    }

    /// RB_MODECONTROL DEPTH_ONLY writes no colour: RB_COLOR_INFO is not used (another place,
    /// a format no target has), the draw goes into the open pass on its depth image, and
    /// without one it opens a pass of depth alone, told apart by the depth's pitch
    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn depth_only_draw_stays_in_the_open_pass_on_its_depth() {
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
        // gpu-005's homebrew float2 position shader; the pixel program (as in
        // `aliased_msaa_draw_scales_all_mrts_before_binding`) exports C0 + C0 to RT0 and RT1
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
        const DEPTH_BASE: u32 = 100;
        // RB_DEPTHCONTROL ZFUNC (bits 4-6) ALWAYS
        const DEPTH_FUNC_ALWAYS: u32 = 7 << 4;
        // RB_COLOR_INFO left at another EDRAM place, with format 8 (no Vulkan image format)
        const UNUSED_COLOR_BASE: u32 = 200;
        const FORMAT_WITHOUT_IMAGE: u32 = 8;
        for (register, value) in [
            (reg::RB_SURFACE_INFO, 32),
            (reg::RB_COLOR_INFO, 0),
            (reg::RB_DEPTH_INFO, DEPTH_BASE),
            (
                reg::RB_DEPTHCONTROL,
                DEPTH_ENABLE | DEPTH_WRITE | DEPTH_FUNC_ALWAYS,
            ),
            (reg::RB_COLOR_MASK, 0xF),
            (reg::RB_COLORCONTROL, 1 << 5),
            (reg::RB_MODECONTROL, MODE_COLOR_DEPTH),
            (reg::PA_CL_VTE_CNTL, 0x300),
            (reg::PA_SC_WINDOW_SCISSOR_BR, 32 | (16 << 16)),
            (reg::FETCH_CONSTANTS, 0x1003),
            (reg::FETCH_CONSTANTS + 1, (6 << 2) | 2),
        ] {
            bus.registers.set(register, value);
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
        let colour_pass = renderer.pass.expect("the colour draw opened a pass");
        let begun = renderer.passes_begun[0];

        // Depth-only, RB_COLOR_INFO at another place with format 8 (no Vulkan format)
        bus.registers.set(reg::RB_MODECONTROL, MODE_DEPTH_ONLY);
        bus.registers.set(
            reg::RB_COLOR_INFO,
            UNUSED_COLOR_BASE | (FORMAT_WITHOUT_IMAGE << 16),
        );
        renderer.draw(&mut bus, &draw).unwrap();
        assert!(
            renderer.pass == Some(colour_pass),
            "stays in the colour pass"
        );
        assert_eq!(renderer.passes_begun[0], begun);
        assert!(renderer
            .targets
            .keys()
            .all(|key| key.base != UNUSED_COLOR_BASE));

        // No open pass: a pass of the depth alone, then another for a depth of another pitch
        renderer.end_pass(PassEnd::Debugging);
        renderer.draw(&mut bus, &draw).unwrap();
        assert!(renderer.pass == Some(([None; MAX_TARGETS], DEPTH_BASE)));
        assert_eq!(renderer.pass_depth, (DEPTH_BASE, 32, 1, 0));
        bus.registers.set(reg::RB_SURFACE_INFO, 64);
        renderer.draw(&mut bus, &draw).unwrap();
        assert_eq!(renderer.pass_depth, (DEPTH_BASE, 64, 1, 0));
        assert_eq!(renderer.passes_begun[0], begun + 2);
        assert!(renderer.depth_targets.contains_key(&(DEPTH_BASE, 64, 1, 0)));

        renderer.finish().unwrap();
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
            0x10011002, 0x00001200, 0xc4000000, 0, 0x1003c200, 0x22000000, 0x00080000, 0x00253b48,
            2, 0xc80f803e, 0, 0xc2000000, 0, 0, 0,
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
        let target = renderer.color_target(&mut bus).unwrap();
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
                .set(reg::PA_SC_WINDOW_SCISSOR_TL, (pass as u32 * ROWS) << 16);
            bus.registers.set(
                reg::PA_SC_WINDOW_SCISSOR_BR,
                (((pass + 1) as u32 * ROWS) << 16) | WIDTH,
            );
            bus.registers.set(
                reg::PA_SC_WINDOW_OFFSET,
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
        let mut bus = Bus {
            registers: Default::default(),
        };
        bus.registers.set(reg::VGT_HOS_CNTL, 1);
        let draw = Draw {
            opcode: 0,
            initiator: (1 << 16) | (SOURCE_AUTO << 6) | primitive::QUAD_PATCH,
            payload: &[],
            vertex_shader: &[],
            pixel_shader: &[],
            vertex_hash: 0,
            pixel_hash: 0,
        };
        for patch in 0..4 {
            bus.registers.set(reg::VGT_INDX_OFFSET, patch);
            let (mut scratch, mut source) = (Vec::new(), Vec::new());
            let (topology, maximum) =
                VulkanRenderer::indices(&mut bus, &draw, &mut scratch, &mut source).unwrap();
            assert_eq!(topology, vk::PrimitiveTopology::TRIANGLE_LIST);
            let v = |j, i| shader::quad_patch_vertex(patch, 1, j, i);
            assert_eq!(
                source,
                [v(0, 0), v(0, 1), v(1, 1), v(0, 0), v(1, 1), v(1, 0)]
            );
            assert_eq!(maximum, Some(v(1, 1)));
        }
    }

    /// Level 15.0 in continuous mode: 16 segments a side, (S + 1)² vertices a patch.
    #[test]
    fn continuous_quad_patches_are_tessellated_by_the_level() {
        let mut bus = Bus {
            registers: Default::default(),
        };
        bus.registers.set(reg::VGT_HOS_CNTL, 1);
        bus.registers
            .set(reg::VGT_HOS_MAX_TESS_LEVEL, 15.0f32.to_bits());
        bus.registers.set(reg::VGT_INDX_OFFSET, 2);
        let draw = Draw {
            opcode: 0,
            initiator: (1 << 16) | (SOURCE_AUTO << 6) | primitive::QUAD_PATCH,
            payload: &[],
            vertex_shader: &[],
            pixel_shader: &[],
            vertex_hash: 0,
            pixel_hash: 0,
        };
        let (mut scratch, mut source) = (Vec::new(), Vec::new());
        VulkanRenderer::indices(&mut bus, &draw, &mut scratch, &mut source).unwrap();
        assert_eq!(source.len(), 16 * 16 * 6);
        let v = |j, i| shader::quad_patch_vertex(2, 16, j, i);
        assert_eq!(
            source[..6],
            [v(0, 0), v(0, 1), v(1, 1), v(0, 0), v(1, 1), v(1, 0)]
        );
        assert_eq!(*source.iter().max().unwrap(), v(16, 16));
    }

    /// Adaptive input supplies four edge factors per quad, not patch numbers.
    #[test]
    fn adaptive_quad_patch_expansion_counts_four_factors_per_patch() {
        let mut bus = Bus {
            registers: Default::default(),
        };
        bus.registers.set(reg::VGT_HOS_CNTL, TESS_MODE_ADAPTIVE);
        let draw = Draw {
            opcode: 0,
            initiator: (8 << 16) | (SOURCE_AUTO << 6) | primitive::QUAD_PATCH,
            payload: &[],
            vertex_shader: &[],
            pixel_shader: &[],
            vertex_hash: 0,
            pixel_hash: 0,
        };
        let (mut scratch, mut source) = (Vec::new(), Vec::new());
        VulkanRenderer::indices(&mut bus, &draw, &mut scratch, &mut source).unwrap();
        // Factors 0 clamp to the minimum level 0: one segment a side
        let v = |p, j, i| shader::quad_patch_vertex(p, 1, j, i);
        assert_eq!(
            source,
            [
                v(0, 0, 0),
                v(0, 0, 1),
                v(0, 1, 1),
                v(0, 0, 0),
                v(0, 1, 1),
                v(0, 1, 0),
                v(1, 0, 0),
                v(1, 0, 1),
                v(1, 1, 1),
                v(1, 0, 0),
                v(1, 1, 1),
                v(1, 1, 0)
            ]
        );
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn audit_frey_texture_dimension_is_part_of_cache_identity() {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = Bus {
            registers: Default::default(),
        };
        let words = [
            FETCH_TYPE_TEXTURE,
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
    fn restore_float10_changes_the_draw_texture_stamp_and_view() {
        const BASE: u32 = 0x400_000;
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = frey_gpu::replay::ReplayBus::default();
        let image = renderer
            .context
            .image(
                8,
                8,
                vk::Format::R16G16B16A16_SFLOAT,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        let numeric = image.view;
        renderer.clear_new_image(image.image);
        let mut output = Resolved::new(
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            renderer.resolved_writes,
            Layout {
                base: BASE,
                pitch: 8,
                height: 8,
                texel_bytes: 4,
            },
        );
        output.float10_alias = true;
        renderer.resolved.insert(BASE, output);
        let words = [
            FETCH_TYPE_TEXTURE,
            BASE | FORMAT_2_10_10_10,
            7 | (7 << 13),
            0,
            0,
            TEXTURE_DIMENSION_2D << 9,
        ];
        for (index, word) in words.into_iter().enumerate() {
            bus.registers()
                .set(reg::FETCH_CONSTANTS + index as u32, word);
        }

        let bits = renderer.texture(&mut bus, 0).unwrap();
        let sampled = renderer.texture_stamp(&bus);
        assert_ne!(bits, numeric);
        renderer.float10_restoring = true;
        assert_ne!(renderer.texture_stamp(&bus), sampled);
        assert_eq!(renderer.texture(&mut bus, 0).unwrap(), numeric);
        renderer.float10_restoring = false;
        assert_eq!(renderer.texture_stamp(&bus), sampled);
        assert_eq!(renderer.texture(&mut bus, 0).unwrap(), bits);
        renderer.finish().unwrap();
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn stacked_resolve_texture_does_not_reuse_a_flat_memoized_view() {
        const BASE: u32 = 0x200_000;
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = frey_gpu::replay::ReplayBus::default();
        let image = renderer
            .context
            .image(
                8,
                4,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        renderer.clear_new_image(image.image);
        renderer.resolved.insert(
            BASE,
            Resolved::new(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                renderer.resolved_writes,
                Layout {
                    base: BASE,
                    pitch: 8,
                    height: 4,
                    texel_bytes: 4,
                },
            ),
        );
        let words = [
            FETCH_TYPE_TEXTURE,
            BASE | FORMAT_8_8_8_8,
            7 | (1 << 13) | (1 << 26), // 8×2 per slice, two stacked slices
            0,
            0,
            TEXTURE_DIMENSION_2D << 9,
        ];
        for (index, word) in words.into_iter().enumerate() {
            bus.registers()
                .set(reg::FETCH_CONSTANTS + index as u32, word);
        }
        let flat = renderer.texture(&mut bus, 0).unwrap();
        assert_eq!(renderer.texture(&mut bus, 0).unwrap(), flat);
        assert_eq!(renderer.texture_memo_hits, 1);
        bus.registers()
            .set(reg::FETCH_CONSTANTS + 1, words[1] | TEXTURE_STACKED);
        let stacked = renderer.texture(&mut bus, 0).unwrap();
        assert_ne!(flat, stacked);
        assert_eq!(stacked, renderer.stacked[&BASE].0.view);
        renderer.finish().unwrap();
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn audit_frey_one_draw_uploads_cannot_switch_slots() {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        // The draw's guard flushes only above half capacity, so this starting point is valid.
        renderer.reserve(UPLOAD_BYTES / 2).unwrap();
        let submission = renderer.submissions;
        let constants = renderer
            .reserve(u64::from(shader::UNIFORM_VECTORS) * 16)
            .unwrap();
        renderer.slot.upload.write(constants, &[1, 2, 3, 4]);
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
            FETCH_TYPE_TEXTURE,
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

#[cfg(test)]
mod texture_key_tests {
    use super::{
        native_compressed_format, packed_base_offset, packed_tail_unknown, swizzle_mapping,
        texture_key_word0, texture_memo_key, texture_mip_key, PACKED_MIPS, TEXTURE_STACKED,
    };

    #[test]
    fn a_24_8_float_texture_is_sampled_as_its_float_depth() {
        // E4M20 0.5 with stencil A5, then 0.25 with stencil 5A; a pitch wider than the texture
        let words = [0xE000_00A5u32, 0xD000_005A, 0xFFFF_FFFF];
        let source: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let texels = super::float_word_texels(&source, (2, 1, 3), false, true);
        let depths: Vec<f32> = texels
            .chunks_exact(4)
            .map(|t| f32::from_le_bytes(t.try_into().unwrap()))
            .collect();
        assert_eq!(depths, [0.5, 0.25]);
        // 32-bit float textures keep their words
        assert_eq!(
            super::float_word_texels(&source, (2, 1, 3), false, false),
            source[..8]
        );
    }

    #[test]
    fn strips_sampler_bits_from_texture_key_word0() {
        // Same tiled/pitch/sRGB texture with different clamp_x/y/z bits (GoW1 pattern)
        assert_eq!(
            texture_key_word0(0x8200_04FE),
            texture_key_word0(0x8200_00FE)
        );
        assert_eq!(
            texture_key_word0(0x8100_4802),
            texture_key_word0(0x8100_0002)
        );
        // sRGB (RGB sign == 0x3F) vs UNORM stays distinct
        assert_ne!(
            texture_key_word0(0x8100_00FE),
            texture_key_word0(0x8100_0002)
        );
        // Pitch and tiled flag stay distinct
        assert_ne!(
            texture_key_word0(0x8200_00FE),
            texture_key_word0(0x8100_00FE)
        );
        assert_ne!(
            texture_key_word0(0x8100_00FE),
            texture_key_word0(0x0100_00FE)
        );
    }

    #[test]
    fn memo_key_strips_sampler_filters_and_border_but_keeps_mip_filter() {
        let base = [
            0x8200_00FE,
            0x1234_5012,
            0x00FF_00FF,
            0x0000_0D10,
            0,
            0x0000_0200,
        ];
        let diff_sampler = [
            0x8200_4CFE, // clamp_x/y/z changed
            0x1234_5B12, // unused bits 8, 9 and 11 changed
            0x00FF_00FF,
            0x0000_0D10 | (0xF << 19), // mag/min filter changed
            0,
            0x0000_0201, // border color changed
        ];
        assert_eq!(texture_memo_key(base), texture_memo_key(diff_sampler));

        // Mip filter (word 3 bits 23..=24) affects mip_levels() and must stay distinct
        let diff_mip = [
            base[0],
            base[1],
            base[2],
            base[3] | (2 << 23),
            base[4],
            base[5],
        ];
        assert_ne!(texture_memo_key(base), texture_memo_key(diff_mip));
    }

    #[test]
    fn memo_key_keeps_stacked_layout() {
        let flat = [0x8040_0002, 0x0010_0006, 0, 0, 0, 1 << 9];
        let mut stacked = flat;
        stacked[1] |= TEXTURE_STACKED;
        assert_ne!(texture_memo_key(flat), texture_memo_key(stacked));
    }

    #[test]
    fn packed_tail_bases_lie_sixteen_texels_along_the_long_side() {
        // Fallout: New Vegas HUD fetches (DXT2/3, tiled, PACKED_MIPS): the 8×32 meter tick
        // with no levels stored, a 16×128 and a 128×4 with levels
        let tick = [
            0x8100_4002,
            0x06CF_E053,
            0x0003_E007,
            0x0128_0D10,
            0x0000_0003,
            0x0000_0A18,
        ];
        assert_eq!(packed_base_offset(&tick, 8, 32), Some((16, 0)));
        assert_eq!(packed_base_offset(&tick, 16, 128), Some((16, 0)));
        assert_eq!(packed_base_offset(&tick, 128, 4), Some((0, 16)));
        assert_eq!(packed_base_offset(&tick, 8, 8), Some((16, 0)));
        // Wider than the tile (DOOM 3 BFG's 256×16 DXT5 trim): 16 rows down all the same
        let trim = [
            0x8200_0002,
            0x0233_B014,
            0x0001_E0FF,
            0x0428_0D10,
            0x0000_0C83,
            0x0000_0A00,
        ];
        assert_eq!(packed_base_offset(&trim, 256, 16), Some((0, 16)));
        // Smaller side over 16: not in the tail; without PACKED_MIPS or untiled: neither
        assert_eq!(packed_base_offset(&tick, 32, 32), None);
        let unpacked = [
            tick[0],
            tick[1],
            tick[2],
            tick[3],
            tick[4],
            tick[5] & !PACKED_MIPS,
        ];
        assert_eq!(packed_base_offset(&unpacked, 8, 32), None);
        let linear = [
            tick[0] & !(1 << 31),
            tick[1],
            tick[2],
            tick[3],
            tick[4],
            tick[5],
        ];
        assert_eq!(packed_base_offset(&linear, 8, 32), None);
        // Longer than its tile: the long side runs on through the pitch (DOOM 3 BFG), so only
        // the short side must fit; an 8:8:8:8 tile is 32 texels
        assert!(!packed_tail_unknown(&tick, 256, 16));
        let colour = [
            tick[0],
            (tick[1] & !0x3F) | 6,
            tick[2],
            tick[3],
            tick[4],
            tick[5],
        ];
        assert_eq!(packed_base_offset(&colour, 16, 16), Some((16, 0)));
        assert_eq!(packed_base_offset(&colour, 8, 64), Some((16, 0)));
        assert_eq!(packed_base_offset(&colour, 64, 16), Some((0, 16)));
    }

    #[test]
    fn mip_key_separates_fable2_single_level_and_mip_chain_fetches() {
        // Fable 2 1024x1024 texture at 0BE49052 sampled both without mips (clamp=0x4800)
        // and with a 6-level / 10-level packed mip chain at 0BEC9000
        let no_mips = [
            0x8800_4802,
            0x0BE4_9052,
            0x007F_E3FF,
            0x00A8_0D10,
            0x0000_0003,
            0x0000_0218,
        ];
        let six_mips = [
            0x8800_0002,
            0x0BE4_9052,
            0x007F_E3FF,
            0x00A8_0D10,
            0x0000_0183,
            0x0BEC_9A18,
        ];
        let ten_mips = [
            0x8800_0002,
            0x0BE4_9052,
            0x007F_E3FF,
            0x04A8_0D10,
            0x0000_0E83,
            0x0BEC_9A18,
        ];

        let k_none = texture_mip_key(&no_mips, 1024, 1024, true, true);
        let k_six = texture_mip_key(&six_mips, 1024, 1024, true, true);
        let k_ten = texture_mip_key(&ten_mips, 1024, 1024, true, true);

        // Single-level fetch and mip-chained fetch must not collide in the cache
        assert_ne!(k_none, k_six);
        // Both 6 and 10 max levels stop before the packed tail (32x32 -> 6 levels) at 0BEC9000
        assert_eq!(k_six, k_ten);
        assert_eq!(k_none, 1 << 4);
        assert_eq!(k_six, 0x0BEC_9000 | (6 << 4));

        // Different mip_address for multi-level native texture must stay distinct
        let other_mip_addr = [
            0x8800_0002,
            0x0BE4_9052,
            0x007F_E3FF,
            0x00A8_0D10,
            0x0000_0183,
            0x0BFD_0A18,
        ];
        assert_ne!(
            k_six,
            texture_mip_key(&other_mip_addr, 1024, 1024, true, true)
        );

        // Base-only mip filter (word 3 bits 23..=24 == 2) ignores mip_address
        let base_only = [
            0x8800_0002,
            0x0BE4_9052,
            0x007F_E3FF,
            0x0100_0D10,
            0x0000_0183,
            0x0BEC_9A18,
        ];
        assert_eq!(texture_mip_key(&base_only, 1024, 1024, true, true), 1 << 4);

        // Packed mip tail base (8x8 tiled with PACKED_MIPS) stays distinct from the same base
        // without PACKED_MIPS (read at the tile's corner)
        let in_tail = [
            0x8040_0002,
            0x0100_0012,
            0x0000_E007,
            0x0000_0D10,
            0x0000_00C0,
            0x0000_0A00,
        ];
        let not_tail = [
            0x8040_0002,
            0x0100_0012,
            0x0000_E007,
            0x0000_0D10,
            0x0000_00C0,
            0x0000_0200,
        ];
        assert_ne!(
            texture_mip_key(&in_tail, 8, 8, true, true),
            texture_mip_key(&not_tail, 8, 8, true, true)
        );

        // Non-native 2D path generates mips on GPU (ignores mip_address) but distinguishes levels
        assert_eq!(
            texture_mip_key(&six_mips, 1024, 1024, false, true),
            texture_mip_key(&other_mip_addr, 1024, 1024, false, true)
        );
        assert_ne!(
            texture_mip_key(&no_mips, 1024, 1024, false, true),
            texture_mip_key(&six_mips, 1024, 1024, false, true)
        );

        // Textures without mips (cube, 3D, single-channel) normalize to 1 level
        assert_eq!(texture_mip_key(&six_mips, 1024, 1024, false, false), 1 << 4);
    }

    #[test]
    fn native_compressed_format_supports_dxn_bc5_and_dxt5a_bc4() {
        use ash::vk;
        use frey_gpu::compressed::{FORMAT_DXN, FORMAT_DXT1, FORMAT_DXT3A, FORMAT_DXT5A};
        const GAMMA: u32 = super::GAMMA_RGB;
        // Every channel signed (Alone in the Dark's normal maps: sign 0x55)
        const SIGNED: u32 = 0x55;
        assert_eq!(
            native_compressed_format(FORMAT_DXT1, 0),
            Some(vk::Format::BC1_RGBA_UNORM_BLOCK)
        );
        assert_eq!(
            native_compressed_format(FORMAT_DXT1, GAMMA),
            Some(vk::Format::BC1_RGBA_SRGB_BLOCK)
        );
        assert_eq!(
            native_compressed_format(FORMAT_DXN, 0),
            Some(vk::Format::BC5_UNORM_BLOCK)
        );
        assert_eq!(native_compressed_format(FORMAT_DXN, GAMMA), None);
        assert_eq!(
            native_compressed_format(FORMAT_DXN, SIGNED),
            Some(vk::Format::BC5_SNORM_BLOCK)
        );
        // X signed, Y not: no BC5 variant
        assert_eq!(
            native_compressed_format(FORMAT_DXN, 0b01),
            Some(vk::Format::BC5_UNORM_BLOCK)
        );
        assert_eq!(
            native_compressed_format(FORMAT_DXT5A, 0),
            Some(vk::Format::BC4_UNORM_BLOCK)
        );
        assert_eq!(
            native_compressed_format(FORMAT_DXT5A, SIGNED),
            Some(vk::Format::BC4_SNORM_BLOCK)
        );
        assert_eq!(native_compressed_format(FORMAT_DXT5A, GAMMA), None);
        assert_eq!(native_compressed_format(FORMAT_DXT3A, 0), None);
        // Signed and unsigned DXN are different images in the cache
        assert_ne!(texture_key_word0(SIGNED << 2), texture_key_word0(0));
        // Biased DXN (Forza Horizon 2: X, Y, Z biased): decoded blocks converted
        const BIASED: u32 = 0b0010_1010;
        assert_eq!(
            super::sign_conversion(FORMAT_DXN, BIASED, true),
            Some(([8, 8, 0, 0], true))
        );
        assert_ne!(
            texture_key_word0(BIASED << 2),
            texture_key_word0(SIGNED << 2)
        );
        // Signed DXN: a signed BC image, nothing converted
        assert_eq!(super::sign_conversion(FORMAT_DXN, SIGNED, true), None);
        // 16:16 converted unsigned too (no 16-bit fixed image format here): X and Y 16 bits
        assert_eq!(
            super::sign_conversion(crate::xenos_formats::FORMAT_16_16, 0, true),
            Some(([16, 16, 0, 0], false))
        );
        // Signed DXT1: its blocks interpolate before a conversion could (named in the report)
        assert_eq!(super::sign_conversion(FORMAT_DXT1, SIGNED, true), None);
        // Signed 8:8:8:8 (D3D9's Q8W8V8U8): converted; float formats: nothing
        assert_eq!(
            super::sign_conversion(frey_gpu::texture::FORMAT_8_8_8_8, SIGNED, true),
            Some(([8; 4], false))
        );
        assert_eq!(
            super::sign_conversion(crate::xenos_formats::FORMAT_16_16_FLOAT, SIGNED, true),
            None
        );
        assert_eq!(
            super::sign_conversion(frey_gpu::texture::FORMAT_8_8_8_8, 0, true),
            None
        );

        // DXT5A (BC4) replicates R across channels 0..=3 while preserving ZERO/ONE
        let swiz = 0 | (1 << 3) | (4 << 6) | (5 << 9); // R, G, ZERO, ONE
        let replicated = swizzle_mapping(swiz, true);
        assert_eq!(replicated.r, vk::ComponentSwizzle::R);
        assert_eq!(replicated.g, vk::ComponentSwizzle::R);
        assert_eq!(replicated.b, vk::ComponentSwizzle::ZERO);
        assert_eq!(replicated.a, vk::ComponentSwizzle::ONE);

        let normal = swizzle_mapping(swiz, false);
        assert_eq!(normal.r, vk::ComponentSwizzle::R);
        assert_eq!(normal.g, vk::ComponentSwizzle::G);
        assert_eq!(normal.b, vk::ComponentSwizzle::ZERO);
        assert_eq!(normal.a, vk::ComponentSwizzle::ONE);
    }
}

#[cfg(test)]
mod su_vtx_quantization_tests {
    use super::{quantize_su_vtx_coord, su_vtx_quant_steps};

    #[test]
    fn su_vtx_cntl_quant_and_round_modes_follow_r6xx_spec() {
        assert_eq!(su_vtx_quant_steps(0 << 3), 16.0);
        assert_eq!(su_vtx_quant_steps(1 << 3), 8.0);
        assert_eq!(su_vtx_quant_steps(2 << 3), 4.0);
        assert_eq!(su_vtx_quant_steps(3 << 3), 2.0);
        assert_eq!(su_vtx_quant_steps(4 << 3), 1.0);
        assert_eq!(su_vtx_quant_steps(5 << 3), 256.0);

        // QUANT_MODE = 4 (1 px step) exercises all four ROUND_MODE ties cleanly:
        // 0 = Truncate (floor), 1 = Round (floor(x + 0.5)), 2 = RoundEven, 3 = RoundOdd
        let mode = |round: u32| (4 << 3) | (round << 1);
        assert_eq!(quantize_su_vtx_coord(2.5, mode(0), 1.0), 2.0);
        assert_eq!(quantize_su_vtx_coord(2.5, mode(1), 1.0), 3.0);
        assert_eq!(quantize_su_vtx_coord(2.5, mode(2), 1.0), 2.0);
        assert_eq!(quantize_su_vtx_coord(3.5, mode(2), 1.0), 4.0);
        assert_eq!(quantize_su_vtx_coord(2.5, mode(3), 1.0), 3.0);
        assert_eq!(quantize_su_vtx_coord(3.5, mode(3), 1.0), 3.0);
        assert_eq!(quantize_su_vtx_coord(-2.5, mode(3), 1.0), -3.0);
    }

    #[test]
    fn pre_window_offset_quantization_keeps_band_subpixels_identical() {
        // Exact Gears of War 1 Band 2 vs Full-Screen subpixel tie (`armor2.rec` frame 44):
        // raw y/w maps to 524.9355469 in unshifted window space (134383.5 / 256).
        // Without pre-window-offset quantization, adding wy = -512 in float32 produces
        // 12.9355164 (3311.4922 / 256 -> 3311), 1/256 px below full-screen (134384 - 512*256 = 3312).
        let sy_full = -360.0f32;
        let oy_full = 360.25f32;
        let inv_sy = 1.0f32 / sy_full;
        let w = 2.660602f32;
        let raw_y = -1.2171186f32;
        let su_vtx_d3d_1_256 = (5 << 3) | (2 << 1); // QUANT_MODE=1/256, ROUND_MODE=RoundEven

        let win_y = (raw_y / w) * sy_full + oy_full;
        let win_y_q = quantize_su_vtx_coord(win_y, su_vtx_d3d_1_256, 1.0);
        let ndc_y_q = (win_y_q - oy_full) * inv_sy;
        let clip_y_q = ndc_y_q * w;

        let raster_subpixel_in_global_space = |wy: i32| -> i32 {
            let vy = (oy_full + wy as f32) - sy_full;
            let vh = 2.0f32 * sy_full;
            let y_target = (clip_y_q / w + 1.0f32) * (0.5f32 * vh) + vy;
            let s14_8 = (y_target * 256.0f32).round_ties_even() as i32;
            s14_8 - wy * 256
        };

        let band0 = raster_subpixel_in_global_space(0);
        let band1 = raster_subpixel_in_global_space(-256);
        let band2 = raster_subpixel_in_global_space(-512);
        assert_eq!(band0, band1);
        assert_eq!(band0, band2);
    }

    #[test]
    fn edram_target_rows_buckets_single_sampled_and_keeps_msaa_full_height() {
        use super::{edram_target_rows, TARGET_HEIGHT};

        for &(rows, expected) in &[
            (0, 256),
            (1, 256),
            (180, 256),
            (256, 256),
            (257, 384),
            (360, 384),
            (512, 512),
            (576, 768),
            (720, 768),
            (768, 768),
            (900, 1024),
            (1080, 1536),
            (1537, TARGET_HEIGHT),
            (4096, TARGET_HEIGHT),
        ] {
            assert_eq!(edram_target_rows(rows, 1), expected, "rows={rows}");
            assert_eq!(edram_target_rows(rows, 2), TARGET_HEIGHT);
            assert_eq!(edram_target_rows(rows, 4), TARGET_HEIGHT);
        }
    }
}

fn is_multisampled(samples: u32) -> bool {
    samples > 1
}

/// Coarse row buckets for non-MSAA EDRAM attachments; 576-row bands and 720p passes
/// share the 768-row bucket (62.5% less VRAM than `TARGET_HEIGHT` without runtime resizing).
const EDRAM_ROW_BUCKETS: [u32; 7] = [256, 384, 512, 768, 1024, 1536, TARGET_HEIGHT];

fn edram_target_rows(rows: u32, samples: u32) -> u32 {
    // Vulkan forbids `vkCmdCopyImage` on multisampled images (VUID-00136), so MSAA
    // attachments allocate `TARGET_HEIGHT` up front instead of growing via copy.
    if is_multisampled(samples) {
        return TARGET_HEIGHT;
    }
    let rows = rows.clamp(1, TARGET_HEIGHT);
    EDRAM_ROW_BUCKETS
        .into_iter()
        .find(|&bucket| bucket >= rows)
        .unwrap_or(TARGET_HEIGHT)
}

fn wanted_target_rows(rows: u32, samples: u32) -> u32 {
    if env_once!("FREY_FULL_EDRAM_TARGETS").is_some() {
        TARGET_HEIGHT
    } else {
        edram_target_rows(rows, samples)
    }
}

fn initial_depth_value() -> (f32, u32) {
    env_once!("FREY_NEW_DEPTH_VALUE")
        .and_then(|v| {
            let (d, s) = v.split_once(',')?;
            Some((d.parse::<f32>().ok()?, s.parse::<u32>().ok()?))
        })
        .unwrap_or((0.0, 0))
}

/// `rect` in an image `scale` times as wide and tall
fn scaled_rect(rect: vk::Rect2D, scale: u32) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D {
            x: rect.offset.x * scale as i32,
            y: rect.offset.y * scale as i32,
        },
        extent: vk::Extent2D {
            width: rect.extent.width * scale,
            height: rect.extent.height * scale,
        },
    }
}

fn rect_bottom(rect: vk::Rect2D) -> u32 {
    (rect.offset.y.max(0) as u32)
        .saturating_add(rect.extent.height)
        .min(TARGET_HEIGHT)
}

/// Writes a ZPASS_DONE event's sample counters at `address`: four running counters of two
/// little-endian words each (halves A and B, summed by the title). The order is the one
/// D3D's query code reads them in (Fable II 8220BE78: the occlusion result is entry 2's
/// halves at +16/+20 minus the begin block's at +48/+52; entry 0 goes to the field it divides
/// entry 1 by): 0 every sample tested, 1 failed the depth test, 2 passed, 3 failed the
/// stencil test. Samples failing the depth test are measured only for draws that write
/// nothing (`measure_depth_fails`); the stencil-fail counter stays 0.
fn write_sample_counters(bus: &mut dyn GpuBus, address: u32, passed: u32, failed: u32) {
    let counters = [passed.wrapping_add(failed), failed, passed, 0];
    for (entry, value) in counters.into_iter().enumerate() {
        bus.write_physical(address + 8 * entry as u32, value.swap_bytes());
        bus.write_physical(address + 8 * entry as u32 + 4, 0);
    }
}
