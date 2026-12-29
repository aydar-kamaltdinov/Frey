// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::{
    native_compressed_format, packed_base_offset, packed_tail_unknown, swizzle_mapping,
    texture_key_word0, texture_memo_key, TextureMips, PACKED_MIPS, TEXTURE_STACKED,
};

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
fn gamma_rgb_does_not_hide_converted_alpha() {
    use frey_gpu::compressed::FORMAT_DXT1;
    let gamma = super::GAMMA_RGB;
    let biased_alpha = gamma | (2 << 6);
    assert!(native_compressed_format(FORMAT_DXT1, gamma).is_some());
    assert!(native_compressed_format(FORMAT_DXT1, biased_alpha).is_none());
    let fetch = |sign: u32| [0x8100_0002 | (sign << 2), FORMAT_DXT1, 0, 0, 0, 1 << 9];
    let plain = fetch(gamma);
    let converted = fetch(biased_alpha);
    assert_ne!(texture_key_word0(plain[0]), texture_key_word0(converted[0]));
    assert_ne!(texture_memo_key(plain), texture_memo_key(converted));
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
    // Smaller side over 16: not in the tail; without PACKED_MIPS: neither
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
    // Linear textures pack their tail alike (Gears of War 2's 16×16 linear cube maps)
    assert_eq!(packed_base_offset(&linear, 8, 32), Some((16, 0)));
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

    let k_none = TextureMips::native(&no_mips, 1024, 1024).key();
    let k_six = TextureMips::native(&six_mips, 1024, 1024).key();
    let k_ten = TextureMips::native(&ten_mips, 1024, 1024).key();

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
        TextureMips::native(&other_mip_addr, 1024, 1024).key()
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
    assert_eq!(TextureMips::native(&base_only, 1024, 1024).key(), 1 << 4);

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
        TextureMips::native(&in_tail, 8, 8).key(),
        TextureMips::native(&not_tail, 8, 8).key()
    );

    // Non-native 2D path generates mips on GPU (ignores mip_address) but distinguishes levels
    assert_eq!(
        TextureMips::generated(&six_mips, 1024, 1024).key(),
        TextureMips::generated(&other_mip_addr, 1024, 1024).key()
    );
    assert_ne!(
        TextureMips::generated(&no_mips, 1024, 1024).key(),
        TextureMips::generated(&six_mips, 1024, 1024).key()
    );

    // Textures without mips (cube or direct typed uploads) normalize to 1 level
    assert_eq!(TextureMips::BASE.key(), 1 << 4);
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
    // Biased DXN (Forza Horizon 2: X, Y, Z biased) and biased DXT1 (Far Cry 3: X, Y biased):
    // no native BC format can apply `2c - 1`, so `native_compressed_format` must decline them
    // and let `sign_conversion` decode and convert their blocks
    const BIASED: u32 = 0b0010_1010;
    const BIASED_XY: u32 = 0b0000_1010;
    assert_eq!(native_compressed_format(FORMAT_DXN, BIASED), None);
    assert_eq!(native_compressed_format(FORMAT_DXT1, BIASED_XY), None);
    assert_eq!(
        super::sign_conversion(FORMAT_DXN, BIASED, true),
        Some(([8, 8, 0, 0], true))
    );
    assert_eq!(
        super::sign_conversion(FORMAT_DXT1, BIASED_XY, true),
        Some(([8; 4], true))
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

#[test]
fn linear_cube_faces_lie_thirty_two_rows_apart() {
    use super::texture_source_face_stride;
    // Gears of War 2's 16×16 8:8:8:8 linear cube (pitch 64): 64 × 32 × 4 bytes a face
    let linear = frey_gpu::texture::FetchConstant::decode(&[
        0x0080_4802,
        0x0071_C086,
        0x1401_E00F,
        0x0028_0C14,
        0x0000_00C3,
        0x0000_0E00,
    ]);
    assert!(!linear.tiled);
    assert_eq!(texture_source_face_stride(&linear, 1, 4), 8192);
    // A face 32 rows high or more keeps its own rows (4 KB aligned)
    let tall = frey_gpu::texture::FetchConstant {
        height: 64,
        width: 64,
        ..linear
    };
    assert_eq!(texture_source_face_stride(&tall, 1, 4), 64 * 64 * 4);
}

// Tiled 512x512 CTX1 while the base streams in, with levels 1..=9 stored.
const STREAMING_CTX1: [u32; 6] = [
    0x8400_02AA,
    0x1485_107C,
    0x003F_E1FF,
    0x06A8_0D10,
    0x003F_0A47,
    0x1485_1A18,
];

#[test]
fn instruction_mip_filter_selects_the_stored_level_before_upload() {
    use crate::sampler_cache::SamplerOverride;
    use frey_gpu::shader::ucode::{Fetch, Slot};

    let filter = |mip: u128| SamplerOverride::from_fetch(Fetch(Slot((0xf | mip << 4) << 44)));
    let mut base_only = STREAMING_CTX1;
    base_only[3] = (base_only[3] & !(3 << 23)) | (2 << 23);
    assert_eq!(
        super::sampled_image_words(base_only, filter(1)),
        super::stored_base_words(&STREAMING_CTX1).unwrap()
    );
    assert_eq!(super::sampled_image_words(base_only, filter(3)), base_only);
    assert_eq!(
        super::sampled_image_words(STREAMING_CTX1, filter(2)),
        STREAMING_CTX1
    );
}

#[test]
fn expanded_rgba_uses_the_stored_mip_size_without_changing_the_fetch_format() {
    // Tiled 512x512 8:8:8:8_AS_16_16_16_16. Only levels 1..=9 are resident.
    let words = [
        0x8400_00FE,
        0x1485_10B2,
        0x003F_E1FF,
        0x00A8_0C14,
        0x0000_0247,
        0x1485_1A18,
    ];
    let image = super::sampled_image_words(words, Default::default());
    let fetch = frey_gpu::texture::FetchConstant::decode(&image);
    assert_eq!((fetch.width, fetch.height, fetch.pitch), (256, 256, 256));
    assert_eq!(image[1], words[1]);
    assert_eq!(image[4], 0x203);
    assert_eq!(image[5], words[5] + 256 * 256 * 4);
}

#[test]
fn a_mip_chain_cannot_wrap_to_the_start_of_memory() {
    let mut words = STREAMING_CTX1;
    words[5] = 0xffff_fa18;
    assert_eq!(super::stored_base_words(&words), None);
    words[4] = 0x003f_0a4b;
    assert_eq!(super::stored_base_words(&words), None);
}

#[test]
fn a_decoded_bc_base_cannot_move_beyond_the_one_texel_mip() {
    let mut words = STREAMING_CTX1;
    words[2] = 63 | (63 << 13);
    words[5] &= !PACKED_MIPS;
    words[4] = (6 << 2) | (7 << 6);
    assert_eq!(super::stored_base_words(&words).unwrap()[2], 0);
    words[4] = (7 << 2) | (7 << 6);
    assert_eq!(super::stored_base_words(&words), None);
}

#[test]
fn a_forbidden_base_level_moves_decoded_textures_to_the_first_stored_level() {
    let words = STREAMING_CTX1;
    // Level 1: 256x256, pitch 256 (8 x 32), at the chain's start, 8 levels after it
    let first = [
        0x8200_02AA,
        0x1485_107C,
        0x001F_E0FF,
        0x06A8_0D10,
        0x003F_0A03,
        0x1485_9A18,
    ];
    assert_eq!(super::stored_base_words(&words), Some(first));
    assert_eq!(super::stored_base_words(&first), None);
    // Level 2 follows level 1's 64x64 blocks of 8 bytes; pitch 128
    let mut second = words;
    second[4] = 0x003F_0A4B;
    let moved = super::stored_base_words(&second).unwrap();
    assert_eq!(
        (moved[0], moved[1], moved[2], moved[4]),
        (0x8100_02AA, 0x1485_907C, 0x000F_E07F, 0x003F_09C3)
    );
    // Native BC images read the stored chain themselves (DXT1)
    let mut native = words;
    native[0] = 0x8400_0002;
    native[1] = 0x1485_1052;
    assert_eq!(super::stored_base_words(&native), None);
    // A 64x64 8:8:8:8 cube map (dimension 3): 32x32 faces at the chain's start, pitch 32
    let cube = [
        0x8100_0002,
        0x1485_1086,
        0x0007_E03F,
        0x00A8_0D10,
        0x0000_0184,
        0x1485_1E00,
    ];
    let moved = super::stored_base_words(&cube).unwrap();
    assert_eq!(
        (moved[0], moved[1], moved[2], moved[4]),
        (0x8040_0002, 0x1485_1086, 0x0003_E01F, 0x0000_0140)
    );
    // Level 5 (16x16) lies in the packed tail
    let mut tail = words;
    tail[4] = 0x003F_0A57;
    assert_eq!(super::stored_base_words(&tail), None);
}
