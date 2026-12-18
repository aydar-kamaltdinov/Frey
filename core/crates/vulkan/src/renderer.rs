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
//! The renderer type and the images it owns live here. Drawing, texture sampling,
//! EDRAM targets, vertex upload, and resolves are submodules.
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
type HashSet<K> = frey_gpu::fast_hash::FastSet<K>;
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
    float_to_half, read_swapped_words, read_vertex_words, swapped_words_equal,
};
use crate::index_cache;
use crate::texture_descriptors::{DrawTextures, TextureViews};
use crate::resolve_memory::{find_band, overlap, stale_after, BandCandidate, Layout, Ranges};
use crate::sampler_cache::{self, SamplerOverride, TextureBinding};
use crate::shader::{self, Translated};
use crate::slot_descriptors::ImageBindings;
use crate::submission_slot::{Slot, SAMPLE_QUERIES};
use crate::upload::UPLOAD_BYTES;
use crate::vertex_cache;
use crate::context::texel_bytes;
pub(crate) use crate::xenos_formats::*;
use frey_gpu::tiling;

mod attachment_clear;
mod attachment_sync;
mod depth_resolve;
mod diagnostics;
mod display;
mod draw_color;
mod draw_constants;
mod draw_control;
mod draw_textures;
mod draw_record;
mod draw_setup;
mod early_writes;
mod edram_claims;
mod frame;
mod memexport;
mod pass;
mod pipeline_build;
mod readback_debug;
mod resolve_pass;
mod resolved_cube;
mod resources;
mod shader_variants;
mod shaders;
mod stacked_texture;
mod submission;
mod targets;
mod texture_bind;
mod texture_memo;
mod texture_upload;
mod vertex_upload;
mod visibility;
mod writeback;

use attachment_clear::{has_pending_attachment_clear, PendingClear, PendingDepthClear};
use draw_textures::LastTextures;
use texture_memo::{TextureFootprint, TextureMemoEntry, TextureMemoKind, MAX_MEMO_RESOLVE_PARTS};
use pipeline_build::{build_pipeline, build_pipeline_from, build_pipeline_spec};
use resolved_cube::ResolvedCube;
use submission::{Flight, Garbage};
use writeback::{ReadbackSource, ResolveWriteback, Writeback};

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

/// GPU regression tests read back single-level typed and stitched textures via
/// Context::read_image. Production only samples these images.
const TEST_READBACK: vk::ImageUsageFlags = if cfg!(test) {
    vk::ImageUsageFlags::TRANSFER_SRC
} else {
    vk::ImageUsageFlags::empty()
};

/// Fetch constant sign field (2 bits a channel, X lowest): 3 = gamma on X, Y and Z
const GAMMA_RGB_MASK: u32 = 0x3F;
const GAMMA_RGB: u32 = 0x3F;
/// Fixed-point formats whose texels are always converted by `texture_sign` (one face), signed
/// or not: no image format here holds their components as they are. 16:16:16:16 (Gears of War
/// 3's menu reads a 1×1 texture of it), 16:16 (Far Cry 3's 64×64 ones: their draws were
/// dropped before), the packed 6:5:5, 5:5:5:1, 10:10:10:2 and the 32-bit fixed-point formats
fn always_converted(format: u32) -> bool {
    matches!(
        format,
        FORMAT_16_16
            | FORMAT_16_16_16_16
            | FORMAT_6_5_5
            | FORMAT_5_5_5_1
            | FORMAT_10_10_10_2
            | FORMAT_32
            | FORMAT_32_32
            | FORMAT_32_32_32_32
    )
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
        // A replicated component (8, 16, 32) is every component's: converted in each
        let bits = if element.replicated {
            [element.bits[0]; 4]
        } else {
            element.bits
        };
        return (always || needs_conversion(element.bits, element.replicated, sign))
            .then_some((bits, false));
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
use frey_gpu::texture::FORMAT_8_8_8_8;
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

/// Whether a texture constant was never filled in: type 0 and no address. The type alone does
/// not say so: D3D's SetTexture(NULL) clears only the type bits (UFC Undisputed 3, 8236EAE4),
/// and that game then draws its finished frame with the two constants it unset this way. The
/// console shows that frame, so the GPU samples such a constant as the texture it still holds.
fn never_set(words: &[u32; 6]) -> bool {
    words[0] & FETCH_TYPE_MASK == FETCH_TYPE_INVALID_TEXTURE
        && FetchConstant::decode(words).base == 0
}

#[test]
fn a_texture_constant_unset_by_its_type_only_is_still_sampled() {
    // UFC Undisputed 3's scene in the pass that shows it
    let unset = [0x8A00_4800, 0x131F_D086, 0x0059_E4FF, 0x0000_0C14, 0, 0x200];
    assert!(!never_set(&unset));
    assert!(never_set(&[0; 6]));
}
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

/// Values already fixed when a draw's pipeline key is chosen.
struct DrawKeyInputs {
    topology: vk::PrimitiveTopology,
    color_control: u32,
    target_key: TargetKey,
    scale: u32,
    sample_scale: u32,
    clip_cntl: u32,
    clip_disabled: bool,
    vertex: u64,
    pixel: u64,
    alpha_to_coverage: bool,
    tessellated: bool,
    exporting: bool,
}

/// Why a draw whose triangles miss the scissor still opens the pass before its geometry
/// is dropped: a clear, a different pass, a taller scissor, a new occlusion query, or a
/// change between 7e3 and unorm on a target the draw writes.
#[derive(Clone, Copy, Default)]
struct EarlyCullBlock {
    clears: bool,
    pass: bool,
    height: bool,
    query: bool,
    color_encoding: bool,
}

impl EarlyCullBlock {
    fn blocks(self) -> bool {
        self.clears || self.pass || self.height || self.query || self.color_encoding
    }

    fn count(self, counts: &mut EarlyCullCounts) {
        counts.clears += u64::from(self.clears);
        counts.pass += u64::from(self.pass);
        counts.height += u64::from(self.height);
        counts.query += u64::from(self.query);
        counts.color_encoding += u64::from(self.color_encoding);
    }
}

/// How often each [`EarlyCullBlock`] reason kept a draw from being dropped before the pass.
#[derive(Clone, Copy, Default)]
struct EarlyCullCounts {
    clears: u64,
    pass: u64,
    height: u64,
    query: u64,
    color_encoding: u64,
}

/// What `prepare_draw_raster` decided, under the names `draw_color_with` already uses.
struct DrawRasterPlan {
    rectangles: bool,
    topology: vk::PrimitiveTopology,
    key: PipelineKey,
    raster: crate::dynamic_state::Raster,
    blend_state: crate::dynamic_state::Blend,
    depth_clamp_draw: bool,
    eds3: crate::dynamic_state::Eds3Caps,
    scissor: vk::Rect2D,
    empty_scissor: bool,
    position_cull_late: Option<EarlyCullBlock>,
    keys: [Option<TargetKey>; MAX_TARGETS],
    color_mask: u32,
    log_pixel_key: Option<&'static str>,
    log_draw_index: Option<&'static str>,
}

struct Shader {
    vertex_plan: vertex_upload::VertexPlan,
    translated: Translated,
    module: std::sync::Arc<crate::shader_module::LazyShaderModule>,
    /// Its program for the interpreter: first entry in `programs`, exports depth; or why it
    /// cannot run there (`interpreter::lower`)
    program: Result<(u32, bool, usize), String>,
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
    /// The vertex and pixel programs' register files (`interpreter::register_file`)
    register_files: [usize; 2],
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
    /// Changes whenever another output marks rows of this output stale (`mark_written`).
    stale_version: u64,
    /// Latest `version` whose contents have been written back to guest memory. While less than
    /// `version`, guest RAM lags behind the GPU image and `PAGE_GPU_READ` traps CPU reads.
    materialized_version: u64,
    /// Resolve layout parameters when this output can be materialized back to guest RAM.
    writeback: Option<ResolveWriteback>,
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
    /// RB_COPY_DEST_INFO's red/blue swap of the resolve that wrote it last: its 8:8:8:8 texels
    /// lie in memory with red in component 2 (else in component 0). A fetch picks memory's
    /// components (`xenos_formats::output_channels`)
    swapped: bool,
    /// The whole memory of a texture made of resolves at whole tiles inside it
    /// (`adopt_cells`): later such resolves are places in it (`Layout::place_tiles`)
    whole_texture: bool,
    /// Columns and rows resolves wrote into it, from its corner: the most so far
    extent: [u32; 2],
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
            stale_version: 0,
            materialized_version: 0,
            writeback: None,
            float10_alias: false,
            memory,
            stale,
            write_end: memory.write_end(),
            watched_bytes: 0,
            swapped: false,
            whole_texture: false,
            extent: [0; 2],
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
    /// The image it is a view of (`VulkanRenderer::channel_view` makes others of it)
    image: vk::Image,
}

impl SampledView {
    fn of(image: &Image) -> Self {
        Self {
            handle: image.view,
            format: image.format,
            image: image.image,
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
                image: image.image,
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

/// A resolve output a texture part is read from: one at its address, one moved aside
/// (`VulkanRenderer::park`) that still holds rows of memory nothing wrote since, or the
/// packed depth image whose numeric output (live or parked) still holds those rows
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Live(u32),
    Parked(ParkedKey),
    Packed(u32),
}

/// Where a texture's memory is held among the resolve outputs (`texture_parts`)
enum TextureParts {
    /// In none: read from memory
    Memory,
    /// In outputs resolved at whole tiles inside it, each at its place (x, y) in the texture
    /// (`Layout::place_tiles`): made one output first (`adopt_cells`)
    Cells(Vec<(u32, [u32; 2])>),
    /// In these rows of outputs, in order (one part: one output)
    Outputs(Vec<Part>),
}

/// Stages of `draw_color_with` timed (env FREY_DRAW_STAGES=1; off: no clock read).
/// The discriminant is the index in [`DRAW_STAGE_NAMES`].
#[repr(usize)]
enum DrawStage {
    TargetsAndControl = 0,
    VertexShader = 1,
    Exporting = 2,
    PixelShader = 3,
    ExportOverlap = 4,
    ExportWait = 5,
    ExportsSentAhead = 6,
    ExportsApplied = 7,
    BeforeIndices = 8,
    Indices = 9,
    PipelineKey = 10,
    PipelineLookup = 11,
    Constants = 12,
    VertexBuffers = 13,
    Textures = 14,
    Viewport = 15,
    PassAndTargets = 16,
    Recording = 17,
}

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
    "textures and descriptor set",
    "viewport, stencil, buffer set",
    "pass and targets",
    "recording",
];

const _: () = assert!(DrawStage::Recording as usize + 1 == DRAW_STAGE_NAMES.len());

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

    /// Time since the previous mark goes to `stage`
    fn mark(&mut self, stage: DrawStage) {
        if let Some(last) = self.last {
            let now = std::time::Instant::now();
            self.nanos[stage as usize] += (now - last).as_nanos() as u64;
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

/// One slot reusable independently of the other texture bindings.
#[derive(Clone, Copy)]
struct SlotTexture {
    words: [u32; 6],
    sampler: SamplerOverride,
    binding: (vk::ImageView, vk::Sampler),
    memory_only: bool,
}

#[derive(Clone, Copy)]
struct DrawTexture {
    binding: (vk::ImageView, vk::Sampler),
    memory_only: bool,
}

#[derive(Clone, Copy)]
struct ClassifiedView {
    view: SampledView,
    memory_only: bool,
}

/// What a texture lookup's answer depends on: the memory epoch of texture writes (watched
/// texture and resolve output memory), texture images retired, image views destroyed,
/// resolve outputs made or dropped, written, and moved out of the shader-read layout, and
/// whether a draw restoring 7e3 EDRAM reads the resolve as numeric values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TextureStamp {
    epoch: Option<u64>,
    texture_generation: u64,
    view_generation: u64,
    resolved_generation: u64,
    resolve_coverage_generation: u64,
    resolved_writes: u64,
    resolved_states: u64,
    float10_restoring: bool,
}

/// `TextureStamp` paired with the current submission for draw and slot texture reuse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DrawTextureStamp {
    stamp: TextureStamp,
    submission: u64,
}

impl DrawTextureStamp {
    fn has_epoch(&self) -> bool {
        self.stamp.epoch.is_some()
    }

    /// Whether two stamps agree on everything a memory-only texture depends on (unaffected by
    /// writes, format unparks, or layout transitions of already-covered resolve outputs).
    fn matches_for_memory(&self, other: &Self) -> bool {
        self.submission == other.submission
            && self.stamp.epoch == other.stamp.epoch
            && self.stamp.texture_generation == other.stamp.texture_generation
            && self.stamp.view_generation == other.stamp.view_generation
            && self.stamp.resolve_coverage_generation == other.stamp.resolve_coverage_generation
            && self.stamp.float10_restoring == other.stamp.float10_restoring
    }
}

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
#[derive(Clone, Copy, Default)]
struct VolatileCopy {
    base: u32,
    first_word: u32,
    end_word: u32,
}

/// Distinct non-covered sub-ranges of one volatile vertex buffer uploaded during the current
/// submission, so multi-submesh draws (`first_word..end_word`) do not evict one another.
const MAX_VOLATILE_SLICES: usize = 8;

#[derive(Clone, Copy, Default)]
struct VolatileSlices {
    items: [VolatileCopy; MAX_VOLATILE_SLICES],
    len: u8,
}

impl VolatileSlices {
    fn find_covering(&self, first_word: u32, end_word: u32) -> Option<VolatileCopy> {
        self.items[..self.len as usize]
            .iter()
            .copied()
            .find(|copy| copy.first_word <= first_word && end_word <= copy.end_word)
    }

    fn insert(&mut self, added: VolatileCopy) {
        let mut kept = 0usize;
        for i in 0..self.len as usize {
            let existing = self.items[i];
            if added.first_word <= existing.first_word && existing.end_word <= added.end_word {
                continue;
            }
            self.items[kept] = existing;
            kept += 1;
        }
        if kept == MAX_VOLATILE_SLICES {
            self.items.copy_within(1..MAX_VOLATILE_SLICES, 0);
            kept = MAX_VOLATILE_SLICES - 1;
        }
        self.items[kept] = added;
        self.len = (kept + 1) as u8;
    }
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

/// A copy drawn into a resolve output (`copy_by_drawing`).
struct DrawnCopy {
    /// View in `SHADER_READ_ONLY_OPTIMAL`.
    source: vk::ImageView,
    address: u32,
    /// One face of a cube. The whole image when absent.
    layer: Option<(vk::ImageView, vk::Format)>,
    /// Destination rectangle.
    area: vk::Rect2D,
    /// Where `area`'s origin is read in the source.
    delta: [i32; 2],
    scale: f32,
    gather: crate::copy::Gather,
    clamp: crate::copy::Clamp,
}

/// The position fetch `check_positions` reads on a vertex shader's first draw.
struct PositionStream {
    /// Index of the vertex-fetch constant.
    constant: u32,
    stride: u32,
    /// Word offset of the position inside one vertex.
    offset: u32,
    format: u32,
    /// Vertices the draw submits. The check reads the first of them.
    vertices: u32,
}

/// What `prepare_draw_vertices` already knows about the draw.
struct VertexUploadInputs<'a> {
    indices: &'a [u32],
    cached_indices: Option<index_cache::Range>,
    vertex: u64,
    pixel: u64,
    maximum_index: Option<u32>,
    lowest_index: u32,
    tessellated: bool,
    rectangles: bool,
    /// The pixels the draw can reach: a pixel shader's memory export has records for each
    scissor: vk::Rect2D,
}

/// Vertex words, the index buffer, and memory-export room for one draw.
struct PreparedVertices<'a> {
    indices: std::borrow::Cow<'a, [u32]>,
    slots: [u32; shader::VERTEX_SLOTS],
    slots_in_cache: u32,
    index_buffer: vk::Buffer,
    index_type: vk::IndexType,
    draw_indices: crate::recorder::IndexedDraw,
    index_count: u32,
    memexport_region: Option<(u64, usize)>,
}

/// Index buffer and memory-export span the recording stage keeps. The vertex slots
/// were already consumed while the pass was prepared.
struct RecordedVertices<'a> {
    indices: &'a [u32],
    index_buffer: vk::Buffer,
    index_type: vk::IndexType,
    draw_indices: crate::recorder::IndexedDraw,
    index_count: u32,
    memexport_region: Option<(u64, usize)>,
}

/// Viewport, stencil reference, descriptor sets, and constant-buffer offsets a
/// recorded draw binds. The transform was consumed while the pass was prepared.
struct DrawBinding {
    viewport: vk::Viewport,
    stencil: [u32; 2],
    set: DrawTextures,
    buffer_set: vk::DescriptorSet,
    vertex_constants_offset: u64,
    pixel_constants_offset: u64,
}

/// Pipeline and dynamic state a colour draw issues. Blend constants are read from
/// the registers while the command is recorded.
struct ColorDrawState {
    pipeline: crate::pipeline_pool::PipelineRef,
    key: PipelineKey,
    raster: crate::dynamic_state::Raster,
    scissor: vk::Rect2D,
    depth_bias_slope: f32,
    blend_state: crate::dynamic_state::Blend,
    eds3: crate::dynamic_state::Eds3Caps,
    alpha_to_coverage: bool,
    depth_clamp_draw: bool,
}

/// The pass, vertices, binding, and issued state of one colour draw, plus the facts
/// the query, the extents, and the target dump read.
struct ColorDrawRecord<'a> {
    pass: DrawPass,
    vertices: RecordedVertices<'a>,
    binding: DrawBinding,
    state: ColorDrawState,
    tessellated: bool,
    sample_scale: u32,
    position_cull_late: Option<EarlyCullBlock>,
    scale: u32,
    target_key: TargetKey,
}

/// What `lookup_draw_pipeline` needs besides the draw itself.
struct PipelineLookupInputs<'a> {
    key: PipelineKey,
    topology: vk::PrimitiveTopology,
    null_pixel: bool,
    raster_depth: u32,
    log_pixel_key: Option<&'a str>,
    log_draw_index: Option<&'a str>,
}

/// The shaders one draw runs, after memexport and null-pixel substitutions.
struct DrawShaders {
    vertex: u64,
    pixel: u64,
    tessellated: bool,
    exporting: bool,
    null_pixel: bool,
}

/// Targets, clipping, and the control constants fixed before a draw's shaders are chosen.
struct DrawControl {
    target_key: TargetKey,
    scale: u32,
    sample_scale: u32,
    depth_offset: f32,
    depth_bias_slope: f32,
    clip_cntl: u32,
    clip_disabled: bool,
    color_control: u32,
    alpha_to_coverage: bool,
    alpha_function: u32,
}

/// What `prepare_draw_pass` already knows: the draw's targets and the push-constant inputs.
struct DrawPassInputs<'a> {
    keys: [Option<TargetKey>; MAX_TARGETS],
    tessellated: bool,
    target_key: TargetKey,
    scissor: vk::Rect2D,
    scale: u32,
    pixel: u64,
    color_mask: u32,
    transform: &'a [f32; 8],
    slots: &'a [u32; shader::VERTEX_SLOTS],
    depth_offset: f32,
    vport_snap: &'a [f32; 8],
    slots_in_cache: u32,
    programs: Option<[u32; 2]>,
    round_mode: u32,
}

/// The pass this draw joins, and the push constants packed for it.
#[derive(Clone, Copy)]
struct DrawPass {
    pass_key: ([Option<TargetKey>; MAX_TARGETS], u32),
    depth_key: DepthKey,
    area_width: u32,
    area_height: u32,
    bottom: u32,
    bound: [Option<TargetKey>; MAX_TARGETS],
    depth_view: vk::ImageView,
    color_views: [vk::ImageView; MAX_TARGETS],
    attachment_count: usize,
    push: [u8; crate::recorder::PUSH_BYTES],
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

impl Default for LastConstants {
    fn default() -> Self {
        Self {
            vertex: crate::constant_blocks::StageBlock::new(),
            pixel: crate::constant_blocks::StageBlock::new(),
            test: [u32::MAX; 4],
            color_bias: [u32::MAX; 4],
        }
    }
}

/// Per-texture volatility state for full textures repeatedly rewritten by the CPU.
///
/// Mirrors [`vertex_cache::RewriteHistory`]: after 4 distinct-frame rewrites within 64
/// frames, stops re-arming `mprotect` watches for 300 frames and checks a content hash at
/// most once per submission instead, avoiding per-frame `mprotect` + SIGSEGV storms and
/// `texture_epoch` invalidation of static textures in `texture_memo`.
#[derive(Clone, Copy, Default)]
struct TextureVolatility {
    last_write_frame: u64,
    streak: u8,
    retry_shift: u8,
    volatile_until: u64,
    /// The hash of the memory the image was copied from, and the submission it last matched in
    hash: u64,
    checked_submission: u64,
    /// The memory's new hash, until the image is copied from it (`copied`)
    changed: Option<PolledHash>,
}

/// A hash of a polled texture's memory and the submission it was taken in
#[derive(Clone, Copy)]
struct PolledHash {
    submission: u64,
    hash: u64,
}

impl TextureVolatility {
    const MAX_FRAME_GAP: u64 = 64;
    const REWRITES: u8 = 4;
    const RETRY_AFTER_FRAMES: u64 = 300;
    const MAX_RETRY_SHIFT: u8 = 4;

    fn is_polled(&self, frame: u64) -> bool {
        frame < self.volatile_until
    }

    fn note_write(&mut self, frame: u64) {
        if self.last_write_frame == frame {
            return;
        }
        if self.volatile_until != 0
            && frame.saturating_sub(self.volatile_until) > Self::MAX_FRAME_GAP
        {
            self.retry_shift = 0;
        }
        self.streak = if self.streak > 0
            && frame.saturating_sub(self.last_write_frame) <= Self::MAX_FRAME_GAP
        {
            self.streak.saturating_add(1)
        } else {
            1
        };
        self.last_write_frame = frame;
        if self.streak >= Self::REWRITES {
            self.volatile_until = frame + (Self::RETRY_AFTER_FRAMES << self.retry_shift);
            self.retry_shift = (self.retry_shift + 1).min(Self::MAX_RETRY_SHIFT);
            self.streak = 0;
        }
    }

    /// The image is being copied from the memory `changed` was taken of
    fn copied(&mut self) {
        if let Some(PolledHash { submission, hash }) = self.changed.take() {
            self.checked_submission = submission;
            self.hash = hash;
        }
    }

    /// Whether the memory differs from what the image was copied from. Asking changes nothing
    /// of that: the copy may still be refused (`RESTART_DRAW`) and must be asked for again
    fn is_dirty(&mut self, bus: &dyn GpuBus, address: u32, bytes: u32, submission: u64) -> bool {
        self.changed = None;
        if bus.has_gpu_read(address, bytes) {
            return true;
        }
        if self.checked_submission == submission {
            return false;
        }
        let Some(slice) = bus.physical_bytes(address, bytes as usize) else {
            return true;
        };
        let hash = bytes_hash(slice);
        if hash == self.hash {
            self.checked_submission = submission;
            return false;
        }
        self.changed = Some(PolledHash { submission, hash });
        true
    }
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
    /// Native compressed textures (`texture_native`): the dense guest mip levels read too,
    /// their range (address, bytes) and its write count when copied
    mips: Option<(u32, u32, Option<u32>)>,
    /// Sparse sub-tile base level (`< 32` blocks wide/tall) tracked by block content hash
    /// when false sharing with adjacent CPU allocations occurs (`sparse_texture`).
    sparse_base: Option<crate::sparse_texture::SparseRange>,
    /// Sparse sub-tile mip tail (`< 32` blocks wide/tall) tracked by block content hash
    /// when false sharing with adjacent CPU allocations occurs (`sparse_texture`).
    sparse_mips: Option<crate::sparse_texture::SparseRange>,
    /// Rewrite history for polling repeatedly updated full textures without `mprotect`.
    volatility: TextureVolatility,
}

impl Texture {
    /// The image is being copied from memory whose write count was `version` before the read
    fn copied(&mut self, version: Option<u32>) {
        self.version = version;
        self.volatility.copied();
    }

    fn is_polled(&self, frame: u64) -> bool {
        self.volatility.is_polled(frame)
            || self.sparse_base.as_ref().is_some_and(|r| r.is_polled())
            || self.sparse_mips.as_ref().is_some_and(|r| r.is_polled())
    }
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
    /// FREY_LOG_MEMEXPORT_RANGES, FREY_LOG_MEMEXPORT, FREY_LOG_UNKNOWN_PRIMITIVES: read once
    log_patches: Option<String>,
    patch: Option<u32>,
    no_memexport: bool,
    log_memexport_ranges: bool,
    log_memexport: bool,
    log_unknown_primitives: bool,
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
/// DXN/DXT5A fall back to decoded RGBA8 sRGB. Biased components (`2c - 1`, such as Far Cry 3's
/// DXT1 and Forza Horizon 2's DXN normal maps) have no native BC format and fall back to
/// `sign_conversion`.
fn native_compressed_format(format: u32, sign: u32) -> Option<vk::Format> {
    use frey_gpu::compressed::{
        FORMAT_DXN, FORMAT_DXT1, FORMAT_DXT2_3, FORMAT_DXT4_5, FORMAT_DXT5A,
    };
    if sign_conversion(format, sign, true).is_some() {
        return None;
    }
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

/// Typed uploads, including depth and RGB expansion: (source bytes a
/// texel, image format, whether its one component is every component's). The expand formats
/// are taken as half floats (assumption, `FORMAT_16_16_16_16_EXPAND`)
fn typed_texels(format: u32) -> Option<(u32, vk::Format, bool)> {
    match format {
        FORMAT_16 => Some((2, vk::Format::R16_UNORM, true)),
        FORMAT_32_FLOAT | FORMAT_24_8_FLOAT => Some((4, vk::Format::R32_SFLOAT, true)),
        FORMAT_32_32_32_FLOAT => Some((THREE_FLOAT_BYTES, vk::Format::R32G32B32A32_SFLOAT, false)),
        FORMAT_16_16_16_16_FLOAT | FORMAT_16_16_16_16_EXPAND => {
            Some((8, vk::Format::R16G16B16A16_SFLOAT, false))
        }
        FORMAT_16_16_FLOAT | FORMAT_16_16_EXPAND => Some((4, vk::Format::R16G16_SFLOAT, false)),
        FORMAT_16_FLOAT | FORMAT_16_EXPAND => Some((2, vk::Format::R16_SFLOAT, true)),
        FORMAT_32_32_FLOAT_EXPORT => Some((8, vk::Format::R32G32_SFLOAT, false)),
        FORMAT_32_32_32_32_FLOAT => Some((16, vk::Format::R32G32B32A32_SFLOAT, false)),
        _ => None,
    }
}

/// SQ_TEX_5 PACKED_MIPS: levels of 16 texels and less share one tile (the mip tail)
const PACKED_MIPS: u32 = 1 << 11;

/// Where a texture's base level lies in its tile when it is part of the packed mip tail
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

/// Whether a texture's base level is part of its packed mip tail: PACKED_MIPS set and its
/// smaller side 16 texels or less, as for the levels after it (`native_mip_levels`), whether
/// or not levels are stored (New Vegas's 8×32 tick stores none). Linear textures pack their
/// tail the same way: Gears of War 2's 16×16 8:8:8:8 lighting cube maps (linear, pitch 64)
/// hold each face's base at (16, 0) of its 32×32 block, the smaller levels nearer the corner
/// (read at the corner, characters' sky light came out in dark blue patches)
fn in_packed_tail(words: &[u32; 6], width: u32, height: u32) -> bool {
    words[5] & PACKED_MIPS != 0 && width.min(height) <= 16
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

/// `reserve`'s error while a draw is prepared and the upload buffer was submitted
const RESTART_DRAW: &str = "upload buffer submitted while the draw was prepared: prepared again";

/// Tries a draw gets: one restart for a full upload buffer, one for a texture it had to bring
/// into memory, and the one that stays.
const DRAW_ATTEMPTS: u32 = 3;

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
    Visibility,
    Tessellation,
}

/// `PassEnd` names in its order, for the report
const PASS_END_NAMES: [&str; 20] = [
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
    "visibility results",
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
    shader_variants: shader_variants::ShaderVariants,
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
    /// Measuring: helper devices the pipeline threads compile on (`helper_compile`)
    helpers: std::sync::Arc<crate::helper_compile::Helpers>,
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
    /// One spare allocation for depth resolves that alternate between two extents.
    spare_packed_depth: Option<(Image, vk::ImageLayout)>,
    /// Packed depth passes recorded and texture requests that use their results, by address.
    packed_depth_uses: HashMap<u32, [u64; 2]>,
    /// Resolve outputs sampled as smaller textures: (address, width, height) → the copy
    /// By (texture address, width, height, packed depth, format)
    cropped: HashMap<(u32, u32, u32, bool, i32), Cropped>,
    /// Views of resolve outputs (and crops of them) with their channels picked by a fetch's
    /// swizzle, by (image, view format, channels) (`channel_view`)
    channel_views: HashMap<(vk::Image, vk::Format, [u32; 4]), vk::ImageView>,
    /// Stacked textures (SQ_TEX_1 STACKED, a 2D texture of slices one under another) made
    /// of resolve outputs, by address (`texture_stacked`)
    stacked: HashMap<u32, stacked_texture::StackedTexture>,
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
    texture_sets: HashMap<TextureViews, vk::DescriptorSet>,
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
    /// The write count of the texture memory being copied (`watch_texture`). The texture keeps
    /// it once the copy is recorded (`commit_texture_upload`)
    watched_version: Option<u32>,
    /// Texture uploads by reason (new, constant changed, memory written) for the report
    upload_reasons: [u64; 3],
    /// Vertex buffer requests by what they found (`VertexRequest`)
    vertex_requests: [u64; VERTEX_REQUEST_KINDS],
    /// Vertex words copied in the current stats window, by (why the cache missed, where the
    /// copy went: `VertexRequest` Cached / NoVersion / NoRoom / Volatile / NoEntry for small
    /// one-shot buffers)
    vertex_words_window: [[u64; VERTEX_REQUEST_KINDS]; VERTEX_REQUEST_KINDS],
    /// Uploaded slices of each volatile buffer in the current submission by (address, endian).
    /// Later draws in the same submission reuse a covering slice while its guest bytes match.
    volatile_copies: HashMap<vertex_cache::VertexBufferKey, VolatileSlices>,
    /// Words of this window's volatile requests an earlier copy served
    volatile_reused_words: u64,
    /// Words of guest memory compared with a copy of the same submission instead of
    /// watching their pages, and those found equal (report)
    vertex_words_compared: [u64; 2],
    /// Requests per vertex buffer address (the first `VERTEX_ADDRESSES_TRACKED` addresses)
    vertex_addresses: HashMap<u32, u32>,
    /// Rewrites and reuse observed for each vertex buffer.
    vertex_rewrites: HashMap<vertex_cache::VertexBufferKey, vertex_cache::RewriteHistory>,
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
    /// One speculative readback per CPU fault. A miss stays protected and readable on demand.
    /// A single access during loading must not schedule copies for the lifetime of a surface.
    cpu_read_targets: HashSet<u32>,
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
    /// Per bound colour slot of the open pass: `(drawn_height, has_float10)` already stored in
    /// `self.targets`, avoiding up to four `HashMap` lookups per draw when neither changes.
    pass_target_drawn: [Option<(u32, bool)>; MAX_TARGETS],
    /// Scratch buffer reused for frequent diagnostic notes (`record_note_scratch`).
    note_scratch: String,
    /// `texture`: fetch constant words -> its narrowed validity stamp and the view answered then
    texture_memo: HashMap<[u32; 6], TextureMemoEntry>,
    /// Merged physical byte spans of all live and parked resolve outputs for O(log n) overlap
    /// tests, plus `resolve_coverage_generation` which advances only when newly covered physical
    /// bytes are added (never on `park`/`unpark` swaps between already-covered formats).
    resolve_ranges: Ranges,
    resolve_ranges_dirty: bool,
    resolve_ranges_counts: Option<(usize, usize)>,
    resolve_coverage_generation: u64,
    /// Merged physical byte spans of cached memory textures (base and guest mip ranges), so
    /// non-overlapping resolve write-backs need not advance `texture_epoch`.
    cached_texture_ranges: Ranges,
    /// Advances when a cached texture image is retired, even if its replacement fails.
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
    visibility: visibility::Visibility,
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
    last_constants: Option<Box<LastConstants>>,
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
    slot_textures_stamp: DrawTextureStamp,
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
    vertex_page_volatility: vertex_cache::PageVolatility,
    vertex_cache_buffer: Buffer,
    /// Index lists prepared for drawing, kept across frames (`index_cache`)
    index_cache: index_cache::IndexCache,
    position_bounds: crate::position_bounds::Cache,
    position_culled: [[u64; 2]; 2],
    position_early_blocked: EarlyCullCounts,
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
            let (buffer_layout, set_layout, pipeline_layout) =
                make_pipeline_layout(device, &context.device)?;
            if let Some(loader) = &context.device.executable_statistics {
                let _ = pipeline_build::EXECUTABLE_STATISTICS.set(loader.clone());
            }
            let helpers =
                std::sync::Arc::new(crate::helper_compile::Helpers::new(&context.device)?);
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
                shader_variants: shader_variants::ShaderVariants::new(),
                preparing_draw: false,
                restart_draw: false,
                draws_restarted: 0,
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
                helpers,
                patch_stages,
                pipelines_seen: 0,
                targets: HashMap::default(),
                resolved: HashMap::default(),
                packed_depth: HashMap::default(),
                spare_packed_depth: None,
                packed_depth_uses: HashMap::default(),
                cropped: HashMap::default(),
                channel_views: HashMap::default(),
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
                cpu_read_targets: HashSet::default(),
                exports_pending: Vec::new(),
                exports_ready: Vec::new(),
                export_ranges: Default::default(),
                export_bounds: (u32::MAX, 0),
                export_waits_skipped: 0,
                sets_made: 0,
                sets_forgotten: [0; 4],
                slot_pools_added: 0,
                discard_sites: HashMap::default(),
                pass_target_drawn: [None; MAX_TARGETS],
                note_scratch: String::new(),
                texture_memo: HashMap::default(),
                resolve_ranges: Ranges::default(),
                resolve_ranges_dirty: false,
                resolve_ranges_counts: None,
                resolve_coverage_generation: 0,
                cached_texture_ranges: Ranges::default(),
                texture_generation: 0,
                texture_memo_hits: 0,
                draws_at_submit: 0,
                early_submissions: 0,
                export_waits: 0,
                pixel_history_last: HashMap::default(),
                #[cfg(test)]
                pixel_history_for_test: None,
                counting_samples: false,
                visibility: visibility::Visibility::default(),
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
                slot_textures_stamp: DrawTextureStamp::default(),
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
                vertex_page_volatility: vertex_cache::PageVolatility::new(),
                vertex_cache_buffer,
                index_cache: index_cache::IndexCache::new(),
                position_bounds: Default::default(),
                position_culled: [[0; 2]; 2],
                position_early_blocked: EarlyCullCounts::default(),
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
    let mut texels = texture_upload::gather_linear_texels(source, width, height, pitch, tiled, 4);
    if depth {
        for word in texels.as_chunks_mut::<4>().0 {
            *word = crate::depth_color::clear_depth(u32::from_le_bytes(*word), true).to_le_bytes();
        }
    }
    texels
}

/// Bytes of a 32:32:32 float texel in memory
const THREE_FLOAT_BYTES: u32 = 12;

/// The texels of a 32:32:32 float texture (swapped little-endian `source`, `size` = width,
/// height, pitch in texels) as four floats each, W 1
fn three_float_texels(
    source: &[u8],
    (width, height, pitch): (u32, u32, u32),
    tiled: bool,
) -> Vec<u8> {
    let texel = THREE_FLOAT_BYTES as usize;
    let mut texels = Vec::with_capacity((width * height * 16) as usize);
    for y in 0..height {
        for x in 0..width {
            let index = if tiled {
                tiling::tiled_offset(x, y, pitch, THREE_FLOAT_BYTES)
            } else {
                y * pitch + x
            } as usize;
            texels.extend_from_slice(&source[index * texel..(index + 1) * texel]);
            texels.extend_from_slice(&1.0f32.to_le_bytes());
        }
    }
    texels
}

/// Guest source block edge and bytes per block for formats we upload from memory.
fn texture_source_element(format: u32) -> Option<(u32, u32)> {
    if let Some((bytes, _, _)) = typed_texels(format) {
        return Some((1, bytes));
    }
    if format == FORMAT_24_8 {
        return Some((1, 4));
    }
    match crate::texture_sign::element(format) {
        Some(element) => Some((1, element.bytes)),
        None => Some((4, frey_gpu::compressed::block_bytes(format)?)),
    }
}

/// The CPU uploads padded faces in full, even when the shader accesses fewer texels.
/// Bytes of one face: `tail_rows` (elements) are the rows above a linear base in its packed
/// mip tail (`packed_base_offset`), read too
fn texture_source_face_bytes(
    fetch: &FetchConstant,
    block: u32,
    element: u32,
    tail_rows: u32,
) -> u64 {
    let columns = fetch.pitch.max(fetch.width).div_ceil(block);
    let rows = fetch.height.div_ceil(block);
    if fetch.tiled {
        // A base in a packed mip tail can occupy the full padded tile.
        u64::from(tiling::tiled_extent(columns, rows, element))
    } else {
        u64::from(columns) * u64::from(rows + tail_rows) * u64::from(element)
    }
}

/// Bytes from one cube face to the next: a tiled face's padded tiles; a linear face's rows on
/// a 32-row boundary as a linear volume's slices (`texture_slice_rows`): Gears of War 2's
/// 16×16 linear cube maps keep their faces 8 KB apart at pitch 64 (read 16 rows apart, every
/// second face was empty space); each face from a 4 KB boundary
fn texture_source_face_stride(fetch: &FetchConstant, block: u32, element: u32) -> u64 {
    let face = if fetch.tiled {
        texture_source_face_bytes(fetch, block, element, 0)
    } else {
        let columns = fetch.pitch.max(fetch.width).div_ceil(block);
        let rows = crate::xenos_formats::texture_slice_rows(
            fetch.height.div_ceil(block),
            crate::context::CUBE_FACES,
        );
        u64::from(columns) * u64::from(rows) * u64::from(element)
    };
    face.next_multiple_of(u64::from(CUBE_FACE_ALIGNMENT))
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
        vk::Format::R16_UNORM => pixels
            .chunks_exact(2)
            .flat_map(|c| {
                let v = byte(f32::from(u16::from_le_bytes([c[0], c[1]])) / 65535.0);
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
        if let Some(helpers) = std::sync::Arc::get_mut(&mut self.helpers) {
            helpers.destroy();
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
        if let Some(compute) = &self.visibility.compute {
            compute.destroy(self.context.vk());
        }
        if let Some(buffer) = &self.visibility.buffer {
            self.context.destroy_buffer(buffer);
        }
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
        for (_, view) in self.channel_views.drain() {
            // SAFETY: the device is idle; a view of an image destroyed below
            unsafe { self.context.vk().destroy_image_view(view, None) };
        }
        for resolved in self
            .resolved
            .values()
            .chain(self.parked.values())
            .chain(self.packed_depth.values())
        {
            self.context.destroy_image(&resolved.image);
        }
        if let Some((image, _)) = self.spare_packed_depth.take() {
            self.context.destroy_image(&image);
        }
        for cropped in self.cropped.values() {
            self.context.destroy_image(&cropped.image);
        }
        for stacked in self.stacked.values() {
            self.context.destroy_image(&stacked.image);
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
mod pixel_export_tests;

#[cfg(test)]
#[path = "texture_gain_tests.rs"]
mod texture_gain_tests;

#[cfg(test)]
#[path = "texture_format_tests.rs"]
mod texture_format_tests;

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
mod audit_deep;

#[cfg(test)]
mod pipeline_key_tests;

#[cfg(test)]
mod position_clear_tests;

#[cfg(test)]
mod resolve_rectangle_tests;

#[cfg(test)]
mod rectangle_expansion_tests;

#[cfg(test)]
mod audit_frey_vulkan;

#[cfg(test)]
mod texture_key_tests;

#[cfg(test)]
mod su_vtx_quantization_tests;

fn write_le_f32s(dst: &mut [u8], values: &[f32]) {
    for (chunk, &value) in dst.chunks_exact_mut(4).zip(values) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
}

fn write_le_u32s(dst: &mut [u8], values: &[u32]) {
    for (chunk, &value) in dst.chunks_exact_mut(4).zip(values) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
}

fn pack_push_constants(
    transform: &[f32; 8],
    slots: &[u32; shader::VERTEX_SLOTS],
    raster_params: [f32; 4],
    vport_snap: &[f32; 8],
    vertex_flags: u32,
    programs: Option<[u32; 2]>,
    round_mode: u32,
) -> [u8; crate::interpreter::PUSH_BYTES as usize] {
    let mut push = [0u8; crate::interpreter::PUSH_BYTES as usize];
    write_le_f32s(&mut push[0..32], transform);
    let slots_end = 32 + 4 * shader::VERTEX_SLOTS;
    write_le_u32s(&mut push[32..slots_end], slots);
    write_le_f32s(&mut push[slots_end..slots_end + 16], &raster_params);
    write_le_f32s(
        &mut push[shader::VPORT_PUSH_OFFSET..shader::VPORT_PUSH_OFFSET + 32],
        vport_snap,
    );
    push[shader::VERTEX_FLAGS_PUSH_OFFSET..][..4].copy_from_slice(&vertex_flags.to_le_bytes());
    if let Some([vertex_program, pixel_program]) = programs {
        push[shader::PUSH_BYTES as usize..][..4].copy_from_slice(&vertex_program.to_le_bytes());
        push[shader::PUSH_BYTES as usize + 4..][..4].copy_from_slice(&pixel_program.to_le_bytes());
    }
    push[shader::PUSH_BYTES as usize + 8..][..4].copy_from_slice(&round_mode.to_le_bytes());
    push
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

/// Set 0 (buffers) and set 1 (textures) layouts and the pipeline layout of draws, made on
/// `device` for the device `caps` describes (the renderer's device, and the pipeline helper
/// devices of `helper_compile`, whose pipelines must match)
pub(crate) fn make_pipeline_layout(
    device: &ash::Device,
    caps: &crate::device::Device,
) -> Result<(vk::DescriptorSetLayout, vk::DescriptorSetLayout, vk::PipelineLayout), String> {
    // SAFETY: object creation with valid infos; the caller destroys them
    unsafe {
            let stages = crate::recorder::shader_stages(caps);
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
                    .descriptor_count(1 + u32::from(caps.indexed_vertex_buffers))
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
            // Pushed at the draws with push descriptors (`texture_descriptors::DrawTextures::Push`)
            let set_flags = if caps.push_descriptor.is_some() {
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
            Ok((buffer_layout, set_layout, pipeline_layout))
    }
}
