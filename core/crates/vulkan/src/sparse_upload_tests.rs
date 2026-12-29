// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! BC1 updates after a CPU write to padding in a partially occupied tile.

use super::*;

const BASE: u32 = 0x10000;
const MIP: u32 = 0x20000;

/// Only the selected 64x64 level changes. A watched write advances its
/// version and the texture epoch together and consumes the watch.
struct Tile {
    registers: frey_gpu::registers::Registers,
    address: u32,
    bytes: [u8; 8192],
    watched: bool,
    version: u32,
}

impl Tile {
    fn new(address: u32) -> Self {
        Self {
            registers: Default::default(),
            address,
            bytes: [0x11; 8192],
            watched: false,
            version: 0,
        }
    }
}

impl GpuBus for Tile {
    fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
        &mut self.registers
    }

    fn read_physical(&mut self, _: u32) -> u32 {
        unreachable!()
    }

    fn write_physical(&mut self, address: u32, value: u32) {
        let offset = (address - self.address) as usize;
        self.bytes[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
        self.version += u32::from(std::mem::take(&mut self.watched));
    }

    fn read_bytes(&mut self, address: u32, out: &mut [u8]) {
        if address == self.address {
            out.copy_from_slice(&self.bytes[..out.len()]);
        } else {
            assert_eq!(address, BASE);
            out.fill(0x22);
        }
    }

    fn watch_for_textures(&mut self, address: u32, _: u32) {
        self.watched |= address == self.address;
    }

    fn texture_epoch(&self) -> Option<u64> {
        Some(u64::from(self.version))
    }

    fn range_version(&self, address: u32, _: u32) -> Option<u32> {
        Some(if address == self.address {
            self.version
        } else {
            0
        })
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device with native BC1"]
fn sparse_base_sees_a_write_after_a_hole_in_the_same_submission() {
    check_level(0);
}

#[test]
#[ignore = "requires an available headless Vulkan device with native BC1"]
fn sparse_mip_sees_a_write_after_a_hole_in_the_same_submission() {
    check_level(1);
}

fn check_level(level: u32) {
    let address = if level == 0 { BASE } else { MIP };
    let mut bus = Tile::new(address);
    let size = (64 << level) - 1;
    let words = [
        FETCH_TYPE_TEXTURE | (1 << 31) | (4 << 22),
        BASE | frey_gpu::compressed::FORMAT_DXT1,
        size | (size << 13),
        0x688 << 1,
        level << 6,
        MIP | (TEXTURE_DIMENSION_2D << 9),
    ];
    let mut renderer = VulkanRenderer::new().unwrap();
    renderer.texture_words(&mut bus, words).unwrap();
    renderer.finish().unwrap();
    assert!(bus.watched);
    let submission = renderer.submissions;
    let uploads = renderer.native_textures;

    // 128..256 is a hole in the same page as the first BC1 block.
    bus.write_physical(address + 128, 0xEEEE_EEEE);
    renderer.texture_words(&mut bus, words).unwrap();
    assert_eq!(renderer.native_textures, uploads);
    bus.write_physical(address, 0xCCCC_CCCC);
    renderer.texture_words(&mut bus, words).unwrap();
    assert_eq!(renderer.submissions, submission);
    renderer.finish().unwrap();

    let image = &renderer.textures.values().next().unwrap().image;
    assert_eq!(image.format, vk::Format::BC1_RGBA_UNORM_BLOCK);
    let blocks = renderer
        .context
        .read_image_level(image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, level)
        .unwrap();
    assert_eq!(&blocks[..4], &[0xCC; 4]);
    assert!(blocks[4..].iter().all(|&byte| byte == 0x11));
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn biased_dxt1_reuses_blocks_after_padding_writes_and_updates_generated_mips() {
    const BIASED_RG: u32 = 0x0A;
    let words = [
        FETCH_TYPE_TEXTURE | (1 << 31) | (4 << 22) | (BIASED_RG << 2),
        BASE | frey_gpu::compressed::FORMAT_DXT1,
        63 | (63 << 13),
        0x688 << 1,
        1 << 6,
        TEXTURE_DIMENSION_2D << 9,
    ];
    let mut bus = Tile::new(BASE);
    let mut renderer = VulkanRenderer::new().unwrap();
    let read_levels = |renderer: &VulkanRenderer| {
        let image = &renderer.textures.values().next().unwrap().image;
        assert_eq!(image.levels, 2);
        [0, 1].map(|level| {
            renderer
                .context
                .read_image_level(image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, level)
                .unwrap()
        })
    };
    renderer.texture_words(&mut bus, words).unwrap();
    renderer.finish().unwrap();
    let initial = read_levels(&renderer);

    // The first rewrite switches from a possible direct read to staging.
    bus.write_physical(BASE, 0xCCCC_CCCC);
    renderer.texture_words(&mut bus, words).unwrap();
    renderer.finish().unwrap();
    let updated = read_levels(&renderer);
    assert!(initial.iter().zip(&updated).all(|(a, b)| a != b));
    let uploads = renderer.upload_reasons;
    // Two different stores past the last block of the second page.
    for offset in [7616, 6924] {
        bus.write_physical(BASE + offset, 0xEEEE_EEEE);
        renderer.texture_words(&mut bus, words).unwrap();
        assert!(!bus.watched);
        assert_eq!(renderer.upload_reasons, uploads);
    }
    bus.write_physical(BASE, 0x1111_1111);
    renderer.texture_words(&mut bus, words).unwrap();
    renderer.finish().unwrap();
    assert!(initial == read_levels(&renderer));
}
