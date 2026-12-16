// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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
