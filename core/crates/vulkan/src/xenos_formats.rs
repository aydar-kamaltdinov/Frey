// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Pure Xenos format, surface, stencil, resolve, linear-volume, and window/scissor helpers
//! extracted from `renderer.rs` so format and coordinate math stay self-contained and unit-tested.

use ash::vk;
use frey_gpu::texture::{FORMAT_8, FORMAT_8_8_8_8};

/// Render targets a draw can write (pixel shader exports 0-3)
pub(crate) const MAX_TARGETS: usize = 4;

/// Render targets are this tall at most (EDRAM holds 1280×720 at 32 bpp with MSAA 2x)
pub(crate) const TARGET_HEIGHT: u32 = 2048;

/// Depth buffers: 24-bit depth and 8-bit stencil on the console (D32 holds the depth exactly)
pub(crate) const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;

/// The depth buffers' aspects (views, barriers, clears); copies take the depth alone
pub(crate) const DEPTH_STENCIL: vk::ImageAspectFlags = vk::ImageAspectFlags::from_raw(
    vk::ImageAspectFlags::DEPTH.as_raw() | vk::ImageAspectFlags::STENCIL.as_raw(),
);

/// Depth buffers as attachments (and for clears)
pub(crate) const DEPTH_LAYOUT: vk::ImageLayout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

/// RB_DEPTHCONTROL stencil fields (a2xx rnndb): STENCIL_ENABLE bit 0, BACKFACE_ENABLE bit 7,
/// then 3-bit fields STENCILFUNC 8, STENCILFAIL 11, STENCILZPASS 14, STENCILZFAIL 17 and their
/// back-face forms 20, 23, 26, 29. Functions and operations are in Vulkan's order
pub(crate) const STENCIL_ENABLE: u32 = 1 << 0;
pub(crate) const STENCIL_BACKFACE: u32 = 1 << 7;
pub(crate) const STENCIL_FIELDS: u32 = STENCIL_ENABLE | 0xFFFF_FF80;

/// RB_DEPTHCONTROL: Z_ENABLE, Z_WRITE_ENABLE (ZFUNC in bits 4-6, Vulkan's CompareOp order)
pub(crate) const DEPTH_ENABLE: u32 = 1 << 1;
pub(crate) const DEPTH_WRITE: u32 = 1 << 2;

/// PA_SC_WINDOW_SCISSOR_TL bit 31: the scissor ignores the window offset
pub(crate) const SCISSOR_WINDOW_OFFSET_DISABLE: u32 = 1 << 31;
/// PA_SU_SC_MODE_CNTL: the window offset applies to vertices
pub(crate) const VTX_WINDOW_OFFSET_ENABLE: u32 = 1 << 16;

/// Texture format 16:16:16:16 float
pub(crate) const FORMAT_16_16_16_16_FLOAT: u32 = 32;
/// Texture formats 2:10:10:10 (and its _AS_16_16_16_16 view, 0x36) and 16:16
pub(crate) const FORMAT_2_10_10_10: u32 = 7;
pub(crate) const FORMAT_2_10_10_10_AS_16_16_16_16: u32 = 54;
pub(crate) const FORMAT_16_16: u32 = 25;
/// RB_COLOR_INFO 8:8:8:8 whose RGB is encoded as it is written (a2xx_colorformatx)
pub(crate) const COLOR_8_8_8_8_GAMMA: u32 = 1;
/// RB_COLOR_INFO EDRAM 32-bit 2:10:10:10 UNORM and 7e3 float formats (a2xx_colorformatx)
pub(crate) const COLOR_2_10_10_10: u32 = 2;
pub(crate) const COLOR_2_10_10_10_FLOAT: u32 = 3;
pub(crate) const COLOR_2_10_10_10_AS_16_16_16_16: u32 = 10;
pub(crate) const COLOR_2_10_10_10_FLOAT_AS_16_16_16_16: u32 = 12;
/// 16:16:16:16 fixed: Forza Horizon 2 resolves its 320×180 float bloom targets into it
pub(crate) const FORMAT_16_16_16_16: u32 = 26;
/// Texture format 16:16 float (FMT_16_16_FLOAT, a2xx_sq_surfaceformat): Alone in the Dark
/// resolves its 1040×600 post-processing targets into it and samples them
pub(crate) const FORMAT_16_16_FLOAT: u32 = 31;
/// Texture formats 16 and 16:16 "expand" (FMT_16_EXPAND, FMT_16_16_EXPAND): taken as half
/// floats like 16:16:16:16 expand (assumption; Alone in the Dark samples its 1024×1024 shadow
/// map, resolved as 16 float, as 16 expand)
pub(crate) const FORMAT_16_EXPAND: u32 = 27;
pub(crate) const FORMAT_16_16_EXPAND: u32 = 28;
/// Texture format 16 float (FMT_16_FLOAT): also a resolve destination (Alone in the Dark's
/// shadow map)
pub(crate) const FORMAT_16_FLOAT: u32 = 30;
/// Texture format 32:32:32:32 float (FMT_32_32_32_32_FLOAT; Alone in the Dark's 8192×3 tables)
pub(crate) const FORMAT_32_32_32_32_FLOAT: u32 = 38;
/// Texture format 32 float
pub(crate) const FORMAT_32_FLOAT: u32 = 36;
/// 32:32 and 32:32:32:32 float (memory export elements)
pub(crate) const FORMAT_32_32_FLOAT_EXPORT: u32 = 37;
pub(crate) const FORMAT_32_32_32_32_FLOAT_EXPORT: u32 = 38;
/// Texture format 16 (one 16-bit channel: Fable II's terrain heights)
pub(crate) const FORMAT_16: u32 = 24;
/// Texture format 8:8 (two channels)
pub(crate) const FORMAT_8_8: u32 = 10;
/// Texture format 1:5:5:5 (Fable II's in-level textures)
pub(crate) const FORMAT_1_5_5_5: u32 = 3;
/// Texture formats 8:8:8:8_A and 5:6:5 (a2xx_sq_surfaceformat)
pub(crate) const FORMAT_8_8_8_8_A: u32 = 14;
pub(crate) const FORMAT_5_6_5: u32 = 4;
/// Texture format 4:4:4:4 (FMT_4_4_4_4, a2xx_sq_surfaceformat; Fallout: New Vegas's menu font)
pub(crate) const FORMAT_4_4_4_4: u32 = 15;
/// Texture format 16:16:16:16 "expand": taken as four half floats (assumption; Fable II's
/// 64×1 tables)
pub(crate) const FORMAT_16_16_16_16_EXPAND: u32 = 29;
/// Packed fixed-point texture formats of a2xx_sq_surfaceformat (freedreno adreno-a2xx.xml;
/// AMD's Yamato yamato_genenum.h SurfaceFormat gives the same numbers) without an image
/// format of their own here: their texels are converted component by component
/// (`texture_sign`). Yamato's numbers are Xenos's wherever the games named in this file
/// confirmed them (2-4, 6, 7, 10, 15, 18-20, 22, 24-31, 36, 38, 49, 58, 59) but not in 50-56
/// (`frey_gpu::texture::base_format`): these are Yamato's, unconfirmed on Xenos. Components lie from the lowest bits up in the order the name
/// lists them from the highest, as in 1:5:5:5 and 2:10:10:10 (X lowest): 6:5:5 is X 5, Y 5,
/// Z 6; 5:5:5:1 is X 1, then Y, Z, W 5; 10:10:10:2 X 2, then three 10-bit components. Their
/// order follows from that naming rule, not from a document that gives it
pub(crate) const FORMAT_6_5_5: u32 = 5;
pub(crate) const FORMAT_5_5_5_1: u32 = 13;
pub(crate) const FORMAT_10_10_10_2: u32 = 21;
/// FMT_32, FMT_32_32, FMT_32_32_32_32: 32-bit fixed-point components (Mesa's fd2_util.c gives
/// them for the 32-bit non-float formats), converted to floats
pub(crate) const FORMAT_32: u32 = 33;
pub(crate) const FORMAT_32_32: u32 = 34;
pub(crate) const FORMAT_32_32_32_32: u32 = 35;
/// FMT_32_32_32_FLOAT: three floats a texel (fd2_util.c), sampled with W 1
pub(crate) const FORMAT_32_32_32_FLOAT: u32 = 57;
/// Bytes of a 32:32:32 float texel in memory
pub(crate) const THREE_FLOAT_BYTES: u32 = 12;
/// FMT_24_8 (a2xx_sq_surfaceformat): depth 24, stencil 8
pub(crate) const FORMAT_24_8: u32 = 22;
/// Texture format 24_8 float: 24-bit float depth (E4M20, `depth_color::clear_depth`) over 8-bit
/// stencil. Not in adreno-a2xx.xml, which skips 23 after FMT_24_8; R6xx keeps the same pair
/// next to each other (CB_COLOR*_INFO COLOR_24_8 19, COLOR_24_8_FLOAT 20, amd/regs.txt). Fable
/// II samples its float depth resolves (05DD2000, 05EB8000) with it
pub(crate) const FORMAT_24_8_FLOAT: u32 = 23;

/// SQ_TEX_3 (freedreno adreno-a2xx.xml): component selects precede the signed 6-bit
/// exponent adjustment. Mesa fd2_texture.c emits it; fd2_util.c uses -16 for 16.16 fixed.
const TEXTURE_EXPONENT_SHIFT: u32 = 13;
const TEXTURE_SWIZZLE_SHIFT: u32 = 1;
const TEXTURE_SWIZZLE_BITS: u32 = 3;

/// Texture fetch, colour write and resolve use the same signed six-bit bias.
fn signed_bias(field: u32) -> i32 {
    (field << 26) as i32 >> 26
}

/// Every power of two in -32..=31 is an exact normal f32.
fn bias_scale(bias: i32) -> f32 {
    f32::from_bits(((127 + bias) as u32) << 23)
}

/// Runtime texture gains as uniform words. All signed-six-bit powers of two (-32..31)
/// are exact normal f32 values. Descriptor-injected zero/one retain their value; real
/// components, including alpha, receive the exponent adjustment.
#[cfg(test)]
pub(crate) fn texture_gain_bits(word3: u32) -> [u32; 4] {
    fetch_gain_bits(0, 0, word3)
}

/// SQ_TEX_3 NUM_FORMAT (bit 0, `sq_tex_num_format`): 1 = integer, the components' stored
/// values rather than fractions of their range
const TEXTURE_NUM_FORMAT_INTEGER: u32 = 1;
/// SQ_TEX_0 SIGN_X..W: 2 bits a component from bit 2 (0 = unsigned)
const TEXTURE_SIGN_SHIFT: u32 = 2;

/// The largest stored value of each component (X, Y, Z, W) of an unsigned fixed-point texture
/// format: what an integer fetch returns for the full range (`fetch_gain_bits`); None for the
/// formats this does not apply to (floats, compressed, depth)
fn integer_range(format: u32) -> Option<[f32; 4]> {
    Some(match format {
        FORMAT_8 | FORMAT_8_8 | FORMAT_8_8_8_8 | FORMAT_8_8_8_8_A => [255.0; 4],
        FORMAT_4_4_4_4 => [15.0; 4],
        FORMAT_1_5_5_5 => [31.0, 31.0, 31.0, 1.0],
        FORMAT_5_6_5 => [31.0, 63.0, 31.0, 1.0],
        FORMAT_2_10_10_10 => [1023.0, 1023.0, 1023.0, 3.0],
        FORMAT_16 | FORMAT_16_16 | FORMAT_16_16_16_16 => [65535.0; 4],
        // The converted formats (`texture_sign::element`): each component's range; a missing
        // one reads 1 (W) or 0 (X, Y, Z: any range)
        FORMAT_6_5_5 => [31.0, 31.0, 63.0, 1.0],
        FORMAT_5_5_5_1 => [1.0, 31.0, 31.0, 31.0],
        FORMAT_10_10_10_2 => [3.0, 1023.0, 1023.0, 1023.0],
        FORMAT_32 | FORMAT_32_32 | FORMAT_32_32_32_32 => [u32::MAX as f32; 4],
        _ => return None,
    })
}

/// `texture_gain_bits` for a whole fetch constant (words 0, 1 and 3): with NUM_FORMAT integer
/// an unsigned fixed-point component reads as its stored value, its range times the fraction
/// the image returns. Fallout: New Vegas copies its resolved depth bits into a colour target
/// with an integer 8:8:8:8 fetch times 1/255 (as fractions the bits came out 255 times too
/// small, the restored depth was all but zero). Signed components keep the fraction (their
/// integer reading is not known here).
pub(crate) fn fetch_gain_bits(word0: u32, word1: u32, word3: u32) -> [u32; 4] {
    let bias = signed_bias(word3 >> TEXTURE_EXPONENT_SHIFT);
    let integer = word3 & TEXTURE_NUM_FORMAT_INTEGER != 0;
    if !integer && bias == 0 {
        return [1.0f32.to_bits(); 4];
    }
    let gain = bias_scale(bias);
    let range = integer.then(|| integer_range(word1 & 0x3F)).flatten();
    std::array::from_fn(|component| {
        let select = (word3 >> (TEXTURE_SWIZZLE_SHIFT + component as u32 * TEXTURE_SWIZZLE_BITS))
            & ((1 << TEXTURE_SWIZZLE_BITS) - 1);
        if select >= 4 {
            return 1.0f32.to_bits();
        }
        let unsigned = (word0 >> (TEXTURE_SIGN_SHIFT + 2 * select)) & 3 == 0;
        let scale = match range {
            Some(range) if unsigned => range[select as usize],
            _ => 1.0,
        };
        (gain * scale).to_bits()
    })
}

/// Render target formats (RB_COLOR_INFO): 8:8:8:8 (0, 1 gamma), 2:10:10:10 (2, 10),
/// 2:10:10:10 float (3, 12: Gears of War's HDR scene; 10-bit floats kept as 16-bit ones),
/// 16:16 and 16:16:16:16 fixed (4, 5: kept as 16-bit floats, their -32..32 range fits),
/// 16:16 and 16:16:16:16 float (6, 7), 32 and 32:32 float (14, 15)
pub(crate) fn color_format(format: u32) -> Option<vk::Format> {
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

/// Whether a render target format takes 64 bits a sample in EDRAM (16:16:16:16, its float form
/// and 32:32 float: 40 samples across a tile instead of 80)
pub(crate) fn is_64bit_color_format(format: u32) -> bool {
    frey_gpu::edram::format::ColorFormat::from_field(format)
        .is_some_and(|format| format.sample_size() == frey_gpu::edram::SampleSize::Bits64)
}

/// One image for the formats that are views of the same EDRAM data: 2:10:10:10 (2), its float
/// form (3), and the views 10 and 12. Gears of War draws its scene as 3 and resolves the same
/// place as 10 and 12; Fable II draws its title background as 2, the letters over it as 10 and
/// resolves 2. Apart, the resolves read never-drawn images. Likewise 8:8:8:8 (0) and its gamma
/// variant (1: the same bytes, encoded as they are written, `is_gamma_color_format`): Forza
/// Horizon 2 draws its intro movie as 1 and resolves the place as 0.
pub(crate) fn format_class(format: u32) -> u32 {
    match format {
        1 => 0,
        2 | 10 | 12 => 3,
        other => other,
    }
}

/// The render target format of a RB_COLOR_INFO value
pub(crate) fn color_info_format(info: u32) -> u32 {
    (info >> 16) & 0xF
}

/// Whether a render target format encodes RGB as it is written (8:8:8:8 gamma): shaders export
/// linear colours, blending decodes and encodes again, the bytes in EDRAM are the encoded ones
pub(crate) fn is_gamma_color_format(format: u32) -> bool {
    format == COLOR_8_8_8_8_GAMMA
}

/// Decodes a 10-bit unsigned 7e3 float (3-bit exponent with bias 3, 7-bit mantissa; range
/// 0..31.875) used by Xenos EDRAM `COLOR_2_10_10_10_FLOAT`.
pub(crate) fn decode_float7e3(bits: u32) -> f32 {
    let exp = (bits >> 7) & 0x7;
    let mant = bits & 0x7F;
    if exp == 0 {
        (mant as f32) / 512.0
    } else {
        ((128 + mant) as f32) * 2.0_f32.powi(exp as i32 - 10)
    }
}

/// Decodes `RB_COLOR_CLEAR` (raw 32-bit EDRAM pixel word) according to `RB_COLOR_INFO`'s
/// `a2xx_colorformatx` format.
pub(crate) fn clear_color_for_format(format: u32, value: u32) -> [f32; 4] {
    match format {
        COLOR_2_10_10_10 | COLOR_2_10_10_10_AS_16_16_16_16 => [
            (value & 0x3FF) as f32 / 1023.0,
            ((value >> 10) & 0x3FF) as f32 / 1023.0,
            ((value >> 20) & 0x3FF) as f32 / 1023.0,
            ((value >> 30) & 0x3) as f32 / 3.0,
        ],
        COLOR_2_10_10_10_FLOAT | COLOR_2_10_10_10_FLOAT_AS_16_16_16_16 => [
            decode_float7e3(value & 0x3FF),
            decode_float7e3((value >> 10) & 0x3FF),
            decode_float7e3((value >> 20) & 0x3FF),
            ((value >> 30) & 0x3) as f32 / 3.0,
        ],
        14 => [f32::from_bits(value), 0.0, 0.0, 1.0],
        _ => value.to_le_bytes().map(|c| c as f32 / 255.0),
    }
}

/// The stencil state of front and back faces from RB_DEPTHCONTROL (`STENCIL_FIELDS`):
/// without BACKFACE_ENABLE the back faces take the front's; reference and masks are dynamic
pub(crate) fn stencil_states(control: u32) -> (vk::StencilOpState, vk::StencilOpState) {
    let state = |shift: u32| {
        let field = |offset: u32| ((control >> (shift + offset)) & 7) as i32;
        vk::StencilOpState::default()
            .compare_op(vk::CompareOp::from_raw(field(0)))
            .fail_op(vk::StencilOp::from_raw(field(3)))
            .pass_op(vk::StencilOp::from_raw(field(6)))
            .depth_fail_op(vk::StencilOp::from_raw(field(9)))
    };
    let front = state(8);
    let back = if control & STENCIL_BACKFACE != 0 {
        state(20)
    } else {
        front
    };
    (front, back)
}

/// RB_COPY_DEST_INFO bit 24: the copy swaps red and blue on the way to memory (Xenos; not in the
/// a2xx rnndb, which has a 2-bit SWAP at 8-9 where Xenos keeps its format; inferred from Gears of
/// War 3, whose 8:8:8:8 resolves set it and whose textures of them swizzle ZYXW). Outputs kept
/// on the GPU hold the colours as drawn and are sampled so; memory written back swaps them
pub(crate) const RESOLVE_SWAP_RED_BLUE: u32 = 1 << 24;

/// `output_channels` when every component reads its own channel
pub(crate) const OUTPUT_CHANNELS_OWN: [u32; 4] = [0, 1, 2, 3];

/// Which channel of a resolve output's 8:8:8:8 image (0-3: red, green, blue, alpha; 4: zero;
/// 5: one) each component of a fetch reads. The fetch's swizzle (SQ_TEX_3 SWIZ_X..W) picks
/// components of the texel in memory, where the image's red is component 0, or component 2
/// when the resolve swapped red and blue (`RESOLVE_SWAP_RED_BLUE`).
pub(crate) fn output_channels(swizzle: u32, swapped: bool) -> [u32; 4] {
    const SWAPPED: [u32; 4] = [2, 1, 0, 3];
    std::array::from_fn(|component| {
        match (swizzle >> (TEXTURE_SWIZZLE_BITS * component as u32)) & 7 {
            select @ 0..=3 if swapped => SWAPPED[select as usize],
            select @ 0..=4 => select,
            _ => 5,
        }
    })
}

/// RB_COPY_DEST_INFO bits 13-15: the number format a resolve stores in (Xenos; not in the a2xx
/// rnndb): unsigned normalized, signed normalized, unsigned integer (`copy::Clamp`)
pub(crate) const RESOLVE_NUMBER_SHIFT: u32 = 13;
pub(crate) const RESOLVE_NUMBER_MASK: u32 = 7;
pub(crate) const RESOLVE_NUMBER_UNSIGNED: u32 = 0;
pub(crate) const RESOLVE_NUMBER_SIGNED: u32 = 1;
pub(crate) const RESOLVE_NUMBER_UNSIGNED_INTEGER: u32 = 2;

/// RB_COPY_DEST_INFO bits 16-21: the resolve's signed exponent bias
pub(crate) fn resolve_bias(info: u32) -> i32 {
    signed_bias(info >> 16)
}

/// A resolve's colour scale: the colour times 2^`resolve_bias`. Gears of War resolves its HDR
/// scene with -3 and multiplies by 8 when drawing it back (unscaled, its scene came out 8 times
/// as bright as on the reference emulator); it leaves alpha as it is, so the bias is taken to
/// scale RGB only
pub(crate) fn resolve_scale(info: u32) -> f32 {
    bias_scale(resolve_bias(info))
}

/// A render target's colour write scale: `RB_COLOR_INFO` bits 20-25 (`COLOR_EXP_BIAS`,
/// AMD R6xx / Adreno a2xx signed 6-bit exponent bias) multiply the colour written to
/// EDRAM by `2^bias`, alpha included and before blending. Gears of War 3 renders its 16:16:16:16 fixed-point
/// DOF/bloom passes with `+5` (`× 32`) and resolves them with `-5` (`÷ 32`); without the
/// write bias every pass darkened RGB by 32× and blacked out the out-of-focus background.
pub(crate) fn color_exp_scale(info: u32) -> f32 {
    bias_scale(signed_bias(info >> 20))
}

/// Linear volume slices start on a 32-row boundary, independently of their logical height.
/// Measured in the title's linear 16³ colour LUT: pitch 64 texels, slice starts 0x2000 bytes
/// apart, with 16 rows of texels followed by 16 padding rows. The 32³ LUT is unchanged.
const LINEAR_VOLUME_SLICE_ROWS: u32 = 32;

pub(crate) fn texture_slice_rows(height: u32, depth: u32) -> u32 {
    if depth > 1 {
        height.next_multiple_of(LINEAR_VOLUME_SLICE_ROWS)
    } else {
        height
    }
}

/// Source bytes through the last logical row of the final slice; its trailing padding is
/// not read. `texture_volume` bounds the result before allocating or reading guest memory.
pub(crate) fn linear_volume_bytes(pitch: u32, height: u32, depth: u32) -> u64 {
    let rows = u64::from(texture_slice_rows(height, depth)) * u64::from(depth.saturating_sub(1))
        + u64::from(height);
    rows * u64::from(pitch) * 4
}

/// Bytes of a tiled 32-bit volume at most one block (`tiling::VOLUME_BLOCK`) wide and tall:
/// whole blocks of 32×32×4 texels; None for a wider or taller one (its layout is not known)
pub(crate) fn tiled_volume_bytes(width: u32, height: u32, depth: u32) -> Option<u64> {
    let [block_width, block_height, block_depth] = frey_gpu::tiling::VOLUME_BLOCK;
    if width > block_width || height > block_height {
        return None;
    }
    let block_bytes = u64::from(block_width * block_height * block_depth) * 4;
    Some(u64::from(depth.div_ceil(block_depth)) * block_bytes)
}

/// Composes a 32-bit RGBA8 fetch endian swap (0 none, 1 8-in-16, 2 8-in-32, 3 16-in-32) with
/// the fetch swizzle (`SQ_TEX_3 SWIZ_X..W`) into a hardware `vk::ComponentMapping`, so raw
/// guest bytes can be copied straight to the GPU without CPU byte-swapping or swizzling.
pub(crate) fn endian_swizzle_mapping(swizzle: u32, endian: u32) -> vk::ComponentMapping {
    let xor = match endian & 3 {
        1 => 1,
        2 => 3,
        3 => 2,
        _ => 0,
    };
    let pick = |i: u32| match (swizzle >> (3 * i)) & 7 {
        c @ 0..=3 => match c ^ xor {
            0 => vk::ComponentSwizzle::R,
            1 => vk::ComponentSwizzle::G,
            2 => vk::ComponentSwizzle::B,
            _ => vk::ComponentSwizzle::A,
        },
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

/// The output image format of a resolve's RB_COPY_DEST_INFO format: 8:8:8:8 (6) and
/// 16:16:16:16 float (32, sampled later as that texture format)
pub(crate) fn resolve_format(format: u32) -> Option<vk::Format> {
    match format {
        FORMAT_8_8_8_8 => Some(vk::Format::R8G8B8A8_UNORM),
        FORMAT_16_16_16_16_FLOAT => Some(vk::Format::R16G16B16A16_SFLOAT),
        // 16:16:16:16 fixed kept as 16-bit floats like the render targets of the format (their
        // -32..32 range fits); sampled as they are
        FORMAT_16_16_16_16 => Some(vk::Format::R16G16B16A16_SFLOAT),
        // 2:10:10:10 (Gears of War); 16:16 kept as floats, sampled as they are
        FORMAT_2_10_10_10 => Some(vk::Format::A2B10G10R10_UNORM_PACK32),
        FORMAT_16_16 => Some(vk::Format::R16G16_SFLOAT),
        // Two half floats, as they are
        FORMAT_16_16_FLOAT => Some(vk::Format::R16G16_SFLOAT),
        FORMAT_16 => Some(vk::Format::R16_UNORM),
        // One half float
        FORMAT_16_FLOAT => Some(vk::Format::R16_SFLOAT),
        // 32-bit float (Fable II's luminance chain), sampled as that texture format
        FORMAT_32_FLOAT => Some(vk::Format::R32_SFLOAT),
        // 8-bit (Fable II's loading screen): sampled as (r, 0, 0, 1), not yet with the value
        // in every component as memory textures of the format are
        FORMAT_8 => Some(vk::Format::R8_UNORM),
        // 1:5:5:5 (Fable II's 256×256 mip chain), kept as 8:8:8:8: sampled from the image
        FORMAT_1_5_5_5 => Some(vk::Format::R8G8B8A8_UNORM),
        // 5:6:5 and 4:4:4:4 (UFC Undisputed 3's fight), kept as 8:8:8:8 too
        FORMAT_5_6_5 | FORMAT_4_4_4_4 => Some(vk::Format::R8G8B8A8_UNORM),
        _ => None,
    }
}

/// Bytes of a texel of resolve destination format `format` in memory (the output image may
/// hold it wider: 1:5:5:5, 5:6:5 and 4:4:4:4 are kept as 8:8:8:8)
pub(crate) fn resolve_texel_bytes(format: u32) -> u32 {
    match format {
        FORMAT_16_16_16_16_FLOAT | FORMAT_16_16_16_16 => 8,
        FORMAT_8 => 1,
        FORMAT_1_5_5_5 | FORMAT_5_6_5 | FORMAT_4_4_4_4 | FORMAT_16 | FORMAT_16_FLOAT => 2,
        _ => 4,
    }
}

/// One texel of a write-back from its image (`texel`) into guest memory (`out`, before the
/// endian swap): the same size copied; an 8:8:8:8 image packed into the 16-bit guest `format`
/// (X in the low bits, as textures of the format are read) or into 8 (X). `swap` exchanges red
/// and blue of 5:6:5 and 4:4:4:4 (`RESOLVE_SWAP_RED_BLUE`)
pub(crate) fn pack_written_back_texel(format: u32, swap: bool, texel: &[u8], out: &mut [u8]) {
    match out.len() {
        2 if texel.len() == 4 => {
            let unorm = |c: u8, max: u16| (u16::from(c) * max + 127) / 255;
            let (red, blue) = if swap { (2, 0) } else { (0, 2) };
            let value = match format {
                FORMAT_5_6_5 => {
                    unorm(texel[red], 31) | unorm(texel[1], 63) << 5 | unorm(texel[blue], 31) << 11
                }
                FORMAT_4_4_4_4 => {
                    unorm(texel[red], 15)
                        | unorm(texel[1], 15) << 4
                        | unorm(texel[blue], 15) << 8
                        | unorm(texel[3], 15) << 12
                }
                _ => {
                    unorm(texel[0], 31)
                        | unorm(texel[1], 31) << 5
                        | unorm(texel[2], 31) << 10
                        | u16::from(texel[3] >= 128) << 15
                }
            };
            out.copy_from_slice(&value.to_le_bytes());
        }
        1 => out[0] = texel[0],
        _ => out.copy_from_slice(&texel[..out.len()]),
    }
}

/// PA_SC_WINDOW_OFFSET: x (bits 0-14) and y (bits 16-30), signed 15-bit
pub(crate) fn window_offset(value: u32) -> (i32, i32) {
    let field = |v: u32| ((v & 0x7FFF) << 17) as i32 >> 17;
    (field(value), field(value >> 16))
}

/// PA_SC_WINDOW_SCISSOR_TL/BR: x (bits 0-14), y (bits 16-30)
pub(crate) fn scissor_point(value: u32) -> (u32, u32) {
    (value & 0x7FFF, (value >> 16) & 0x7FFF)
}

/// A copy-mode rectangle is rasterized against the window scissor, like other draws.
/// In a tiled pass the other bands' rectangles lie outside that scissor: neither their
/// copy nor their clear executes. The destination moves by the amount clipped off its left
/// and top, so clipping does not stretch or relocate a partial copy.
pub(crate) fn clipped_resolve_rect(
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

/// Four independent lanes of the texture cache hash.
pub(crate) const HASH_BLOCK_BYTES: usize = size_of::<[u64; 4]>();

/// A hash of guest bytes (the texture cache log and volatile texture polling):
/// 4-lane multiply-rotate over 32-byte blocks to saturate wide pipelines.
pub(crate) fn bytes_hash(bytes: &[u8]) -> u64 {
    const K0: u64 = 0x9E37_79B9_7F4A_7C15;
    const K1: u64 = 0xBF58_476D_1CE4_E5B9;
    let mut h0 = bytes.len() as u64;
    let mut h1 = h0 ^ K0;
    let mut h2 = h0.wrapping_mul(K1);
    let mut h3 = h1.rotate_left(17);
    let mut blocks = bytes.chunks_exact(HASH_BLOCK_BYTES);
    for block in &mut blocks {
        let w0 = u64::from_le_bytes(block[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(block[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(block[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(block[24..32].try_into().unwrap());
        h0 = (h0 ^ w0).wrapping_mul(K0).rotate_left(29);
        h1 = (h1 ^ w1).wrapping_mul(K1).rotate_left(31);
        h2 = (h2 ^ w2).wrapping_mul(K0).rotate_left(27);
        h3 = (h3 ^ w3).wrapping_mul(K1).rotate_left(33);
    }
    let mut hash = ((h0 ^ h1).wrapping_mul(K0).rotate_left(29) ^ h2)
        .wrapping_mul(K1)
        .rotate_left(31)
        ^ h3;
    let mut tail = blocks.remainder().chunks_exact(8);
    for chunk in &mut tail {
        let word = u64::from_le_bytes(chunk.try_into().unwrap());
        hash = (hash ^ word).wrapping_mul(K0).rotate_left(29);
    }
    for &byte in tail.remainder() {
        hash = (hash ^ byte as u64).wrapping_mul(K0).rotate_left(29);
    }
    hash
}

#[cfg(test)]
mod linear_volume_tests {
    use super::*;

    #[test]
    fn a_small_volume_skips_slice_padding_and_reads_its_last_slice() {
        assert_eq!(texture_slice_rows(16, 16), 32);
        // 15 full 32-row slices + 16 logical rows of the final slice = 496 rows * 64 texels * 4.
        assert_eq!(linear_volume_bytes(64, 16, 16), (15 * 32 + 16) * 64 * 4);
    }

    #[test]
    fn full_height_and_single_slice_volumes_keep_their_layout() {
        assert_eq!(texture_slice_rows(32, 32), 32);
        assert_eq!(linear_volume_bytes(32, 32, 32), 32 * 32 * 32 * 4);
        assert_eq!(texture_slice_rows(1, 1), 1);
        assert_eq!(linear_volume_bytes(1, 1, 1), 4);
    }

    #[test]
    fn endian_swizzle_mapping_matches_cpu_endian_swap_and_swizzle() {
        let raw = [0x11u8, 0x22, 0x33, 0x44];
        let select = [1u32, 2, 4, 5]; // G, B, 0, 1
        let swizzle = select[0] | (select[1] << 3) | (select[2] << 6) | (select[3] << 9);
        let read = |swiz: vk::ComponentSwizzle| match swiz {
            vk::ComponentSwizzle::R => raw[0],
            vk::ComponentSwizzle::G => raw[1],
            vk::ComponentSwizzle::B => raw[2],
            vk::ComponentSwizzle::A => raw[3],
            vk::ComponentSwizzle::ZERO => 0,
            vk::ComponentSwizzle::ONE => 0xFF,
            other => panic!("unexpected swizzle {other:?}"),
        };
        for endian in 0..4u32 {
            let mut swapped = raw;
            frey_gpu::compressed::swap_endian(&mut swapped, endian);
            let expected = select.map(|which| match which {
                0..=3 => swapped[which as usize],
                4 => 0,
                _ => 0xFF,
            });
            let mapping = endian_swizzle_mapping(swizzle, endian);
            let got = [
                read(mapping.r),
                read(mapping.g),
                read(mapping.b),
                read(mapping.a),
            ];
            assert_eq!(got, expected, "endian {endian}");
        }
    }
}

#[cfg(test)]
mod clear_color_tests {
    use super::*;

    #[test]
    fn float7e3_decodes_subnormals_one_and_max() {
        assert_eq!(decode_float7e3(0), 0.0);
        assert_eq!(decode_float7e3(0x00C), 12.0 / 512.0);
        assert_eq!(decode_float7e3(0x180), 1.0);
        assert_eq!(decode_float7e3(0x380), 16.0);
        assert_eq!(decode_float7e3(0x3FF), 31.875);
    }

    #[test]
    fn clear_color_decodes_2_10_10_10_float_and_standard_formats() {
        // Forza Horizon 2 main HDR target clear word (7e3 dark neutral gray, alpha 1.0)
        assert_eq!(
            clear_color_for_format(COLOR_2_10_10_10_FLOAT, 0xC0C0_300C),
            [12.0 / 512.0, 12.0 / 512.0, 12.0 / 512.0, 1.0]
        );
        // Forza Horizon 2 dynamic cubemap clear word (7e3 warm gray, alpha 0.0)
        assert_eq!(
            clear_color_for_format(COLOR_2_10_10_10_FLOAT, 0x0260_D43B),
            [59.0 / 512.0, 53.0 / 512.0, 38.0 / 512.0, 0.0]
        );
        // UNORM 2_10_10_10
        assert_eq!(
            clear_color_for_format(COLOR_2_10_10_10, 0xFFFF_FFFF),
            [1.0, 1.0, 1.0, 1.0]
        );
        // 8:8:8:8 (raw format 0): red in bits 7-0, green 15-8, blue 23-16, alpha 31-24
        assert_eq!(
            clear_color_for_format(0, 0x8000_80FF),
            [1.0, 128.0 / 255.0, 0.0, 128.0 / 255.0]
        );
        // 32-bit float single channel
        assert_eq!(
            clear_color_for_format(14, 1.5_f32.to_bits()),
            [1.5, 0.0, 0.0, 1.0]
        );
    }
}

#[cfg(test)]
mod resolve_format_tests {
    use super::*;

    #[test]
    fn sixteen_sixteen_float_resolves_into_two_half_floats() {
        // Alone in the Dark's 1040×600 post-processing targets (format 31)
        assert_eq!(
            resolve_format(FORMAT_16_16_FLOAT),
            Some(vk::Format::R16G16_SFLOAT)
        );
        assert_eq!(resolve_texel_bytes(FORMAT_16_16_FLOAT), 4);
        // and its shadow map (format 30)
        assert_eq!(
            resolve_format(FORMAT_16_FLOAT),
            Some(vk::Format::R16_SFLOAT)
        );
        assert_eq!(resolve_texel_bytes(FORMAT_16_FLOAT), 2);
    }

    #[test]
    fn every_resolve_output_format_has_a_copy_pipeline() {
        for format in 0..64 {
            if let Some(image) = resolve_format(format) {
                assert!(
                    crate::copy::FORMATS.contains(&image),
                    "format {format}: {image:?}"
                );
            }
        }
    }

    #[test]
    fn color_exp_scale_decodes_signed_six_bit_bias() {
        // RB_COLOR_INFO bits 20..25: signed 6-bit exponent bias
        assert_eq!(color_exp_scale(0x0000_0658), 1.0);
        // Gears of War 3 DOF/bloom: +5 (× 32) paired with resolve -5 (÷ 32)
        assert_eq!(color_exp_scale(0x0055_0658), 32.0);
        assert_eq!(resolve_scale(0x003B_0D01), 1.0 / 32.0);
        assert_eq!(
            color_exp_scale(0x0055_0658) * resolve_scale(0x003B_0D01),
            1.0
        );
        // Negative bias (-5 = 0x3B in bits 20..25)
        assert_eq!(color_exp_scale(0x03B0_0000), 1.0 / 32.0);
        for bias in -32..=31 {
            let field = (bias as u32 & 63) | 0x40;
            let expected = 2f32.powi(bias);
            assert_eq!(color_exp_scale(field << 20), expected);
            assert_eq!(resolve_scale(field << 16), expected);
            assert_eq!(texture_gain_bits(field << 13), [expected.to_bits(); 4]);
        }
    }
}

#[cfg(test)]
mod output_channel_tests {
    use super::*;

    /// The fetch swizzles seen over resolve outputs: ZYXW, and XYZW or ZYXW with W one
    #[test]
    fn a_fetch_of_a_resolve_output_reads_memorys_components() {
        const ZYXW: u32 = 2 | 1 << 3 | 3 << 9;
        const XYZ_ONE: u32 = 1 << 3 | 2 << 6 | 5 << 9;
        const ZYX_ONE: u32 = 2 | 1 << 3 | 5 << 9;
        const ZERO: u32 = 4 | 4 << 3 | 4 << 6 | 4 << 9;
        // A swapped resolve read ZYXW, or an unswapped one read XYZW: the colours as drawn
        assert_eq!(output_channels(ZYXW, true), OUTPUT_CHANNELS_OWN);
        assert_eq!(output_channels(XYZ_ONE, false), [0, 1, 2, 5]);
        assert_eq!(output_channels(ZYX_ONE, true), [0, 1, 2, 5]);
        // An unswapped resolve read ZYXW (Far Cry 3's depth bits): red and blue traded
        assert_eq!(output_channels(ZYXW, false), [2, 1, 0, 3]);
        assert_eq!(output_channels(ZERO, true), [4; 4]);
    }
}
