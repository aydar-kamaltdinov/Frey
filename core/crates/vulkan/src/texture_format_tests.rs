// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Memory textures of each format read into their images: the guest's bytes at an address,
//! a fetch constant naming them, the image's texels read back (a2xx_sq_surfaceformat formats,
//! `xenos_formats`).

use super::*;
use frey_gpu::bus::GpuBus;

const ADDRESS: u32 = 0x20_0000;
const IDENTITY_SWIZZLE: u32 = (1 << 3 | 2 << 6 | 3 << 9) << 1;

/// The texels of a `width`×1 untiled texture of `format` holding `bytes` (little-endian, no
/// endian swap), as its image holds them
fn upload(format: u32, width: u32, bytes: &[u8]) -> (vk::Format, Vec<u8>) {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = frey_gpu::replay::ReplayBus::default();
    bus.write_bytes(ADDRESS, bytes);
    let words = [
        FETCH_TYPE_TEXTURE,
        ADDRESS | format,
        width - 1,
        IDENTITY_SWIZZLE,
        0,
        TEXTURE_DIMENSION_2D << 9,
    ];
    for (index, word) in words.into_iter().enumerate() {
        bus.registers()
            .set(reg::FETCH_CONSTANTS + index as u32, word);
    }
    let view = renderer.texture(&mut bus, 0).unwrap();
    renderer.finish().unwrap();
    let texture = renderer
        .textures
        .values()
        .find(|texture| texture.image.view == view)
        .expect("the texture's image");
    let texels = renderer
        .context
        .read_image(&texture.image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .unwrap();
    (texture.image.format, texels)
}

fn snorm16(texels: &[u8]) -> Vec<i16> {
    texels
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect()
}

fn floats(texels: &[u8]) -> Vec<f32> {
    texels
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// An unsigned n-bit component's reading in a 16-bit signed normalized image
fn unorm(raw: u32, bits: u32) -> i16 {
    (raw as f32 / ((1u32 << bits) - 1) as f32 * i16::MAX as f32).round() as i16
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn packed_formats_read_their_components_from_the_lowest_bits() {
    // 10:10:10:2: X 2 bits, then Y, Z, W 10 bits
    let texel = 3 | 0x3FF << 2 | 0x200 << 12 | 1 << 22;
    let (format, texels) = upload(FORMAT_10_10_10_2, 1, &u32::to_le_bytes(texel));
    assert_eq!(format, vk::Format::R16G16B16A16_SNORM);
    assert_eq!(
        snorm16(&texels),
        [
            unorm(3, 2),
            unorm(0x3FF, 10),
            unorm(0x200, 10),
            unorm(1, 10)
        ]
    );
    // 6:5:5: X 5, Y 5, Z 6; no W (1)
    let texel: u16 = 1 | 31 << 5 | 32 << 10;
    let (_, texels) = upload(FORMAT_6_5_5, 1, &texel.to_le_bytes());
    assert_eq!(
        snorm16(&texels),
        [unorm(1, 5), unorm(31, 5), unorm(32, 6), i16::MAX]
    );
    // 5:5:5:1: X 1 bit, then Y, Z, W 5 bits
    let texel: u16 = 1 | 2 << 1 | 30 << 6 | 15 << 11;
    let (_, texels) = upload(FORMAT_5_5_5_1, 1, &texel.to_le_bytes());
    assert_eq!(
        snorm16(&texels),
        [i16::MAX, unorm(2, 5), unorm(30, 5), unorm(15, 5)]
    );
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn wide_fixed_and_three_float_formats_read_as_floats() {
    // 32:32:32:32: four 32-bit fractions, X in the first word
    let words = [u32::MAX, 0, 1 << 31, u32::MAX];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let (format, texels) = upload(FORMAT_32_32_32_32, 1, &bytes);
    assert_eq!(format, vk::Format::R32G32B32A32_SFLOAT);
    assert_eq!(floats(&texels), [1.0, 0.0, 0.5, 1.0]);
    // 32: its one component in every component
    let (_, texels) = upload(FORMAT_32, 1, &u32::MAX.to_le_bytes());
    assert_eq!(floats(&texels), [1.0; 4]);
    // 32:32:32 float: three floats a texel, W 1
    let values = [1.5f32, -2.0, 0.25, 7.0, 8.0, 9.0];
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (format, texels) = upload(FORMAT_32_32_32_FLOAT, 2, &bytes);
    assert_eq!(format, vk::Format::R32G32B32A32_SFLOAT);
    assert_eq!(floats(&texels), [1.5, -2.0, 0.25, 1.0, 7.0, 8.0, 9.0, 1.0]);
}

/// UFC Undisputed 3 keeps its particles' positions so, written by the CPU.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn four_half_floats_read_as_they_lie_in_memory() {
    // 1.0, -2.0, 0.5 and 65504.0 as half floats
    let halves: [u16; 4] = [0x3C00, 0xC000, 0x3800, 0x7BFF];
    let bytes: Vec<u8> = halves.iter().flat_map(|half| half.to_le_bytes()).collect();

    let (format, texels) = upload(FORMAT_16_16_16_16_FLOAT, 1, &bytes);
    assert_eq!(format, vk::Format::R16G16B16A16_SFLOAT);
    assert_eq!(texels[..8], bytes);
}
