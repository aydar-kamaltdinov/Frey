// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Synthetic renderer passes exercising attachment visibility and repeated clears.
//! scripts/validate_renderer_attachments.sh also runs them with synchronization validation.

use super::coverage_tests::{
    constant_color, constant_color_program, rectangle_bus, rectangle_draw,
};
use super::*;

const WIDTH: u32 = 32;
const HEIGHT: u32 = 16;

fn rectangle(x: u32, y: u32, width: u32, height: u32) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D {
            x: x as i32,
            y: y as i32,
        },
        extent: vk::Extent2D { width, height },
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn rendering_loads_prior_color_depth_and_stencil_after_an_instance_ends() {
    for across_submission in [false, true] {
        check_reopen(across_submission);
    }
}

fn check_reopen(across_submission: bool) {
    const DESTINATION: u32 = 0x4000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    let extent = rectangle(0, 0, WIDTH, HEIGHT);
    let corner = rectangle(WIDTH / 2, HEIGHT / 2, WIDTH / 2, HEIGHT / 2);
    let depth_control = STENCIL_ENABLE | (vk::CompareOp::EQUAL.as_raw() as u32) << 8;
    for (register, value) in [
        (reg::RB_DEPTH_INFO, DEPTH_FLOAT | 64),
        (reg::RB_DEPTHCONTROL, depth_control),
        (RB_STENCILREFMASK, 0xFFA5),
        (reg::RB_COLOR_CLEAR, 0xFF00_00FF),
        (RB_DEPTH_CLEAR, 0xE000_00A5), // E4M20 .5, stencil A5.
        (reg::RB_COPY_DEST_BASE, DESTINATION),
        (reg::RB_COPY_DEST_PITCH, WIDTH | (HEIGHT << 16)),
    ] {
        bus.registers.set(register, value);
    }
    let target = renderer.color_target(&mut bus).unwrap();
    renderer
        .clear_rect(&mut bus, target, extent, true, true)
        .unwrap();

    let program = constant_color_program();
    let draw = rectangle_draw(&program);
    // Write the first half. The second pass loads the same color and stencil data.
    bus.registers
        .set(reg::PA_SC_WINDOW_SCISSOR_BR, WIDTH / 2 | (HEIGHT << 16));
    constant_color(&mut bus, [1.0, 0.0, 0.0, 1.0]);
    renderer.draw(&mut bus, &draw).unwrap();
    assert!(renderer.pass.is_some());
    let submitted = renderer.submissions;
    if across_submission {
        renderer.flush().unwrap();
    } else {
        renderer.end_pass(PassEnd::OtherTargets);
    }
    bus.registers.set(reg::PA_SC_WINDOW_SCISSOR_TL, WIDTH / 2);
    bus.registers
        .set(reg::PA_SC_WINDOW_SCISSOR_BR, WIDTH | (HEIGHT << 16));
    constant_color(&mut bus, [0.0, 1.0, 0.0, 1.0]);
    renderer.draw(&mut bus, &draw).unwrap();
    assert_eq!(
        renderer.submissions,
        submitted + u64::from(across_submission)
    );
    assert_eq!(renderer.passes_begun[0], 2);

    // The production standalone clears preserve prior pixels outside their rectangle.
    renderer
        .clear_color_now(PendingClear {
            key: target,
            rect: corner,
            color: [0.0, 0.0, 1.0, 1.0],
        })
        .unwrap();
    renderer.clear_depth_now(PendingDepthClear {
        key: (64, WIDTH, 1),
        rect: corner,
        depth: 0.25,
        stencil: 0x5A,
    });
    renderer.resolve_depth(&mut bus, extent, [0, 0]).unwrap();
    renderer.finish().unwrap();

    let color = &renderer.targets[&target];
    let color_bytes = renderer
        .context
        .read_image(&color.image, color.layout)
        .unwrap();
    let depth = &renderer.resolved[&DESTINATION];
    let depth_bytes = renderer
        .context
        .read_image(&depth.image, depth.layout)
        .unwrap();
    let packed = &renderer.packed_depth[&DESTINATION];
    let packed_bytes = renderer
        .context
        .read_image(&packed.image, packed.layout)
        .unwrap();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let at = ((y * WIDTH + x) * 4) as usize;
            let (color, depth, packed) = if x >= WIDTH / 2 && y >= HEIGHT / 2 {
                ([0, 0, 255, 255], 0.25, [0, 0, 0x5A, 0xD0])
            } else {
                let color = if x < WIDTH / 2 {
                    [255, 0, 0, 255]
                } else {
                    [0, 255, 0, 255]
                };
                (color, 0.5, [0, 0, 0xA5, 0xE0])
            };
            assert_eq!(color_bytes[at..at + 4], color, "color ({x}, {y})");
            assert_eq!(
                f32::from_le_bytes(depth_bytes[at..at + 4].try_into().unwrap()),
                depth,
                "depth ({x}, {y})"
            );
            assert_eq!(
                packed_bytes[at..at + 4],
                packed,
                "packed depth/stencil ({x}, {y})"
            );
        }
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn whole_transfer_clear_follows_the_new_targets_initialization() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let target = renderer
        .color_target(&mut rectangle_bus(WIDTH, HEIGHT))
        .unwrap();
    assert!(!renderer.targets.contains_key(&target));
    // The first clear initializes the newly allocated image in TRANSFER_DST.
    // clear_whole then records a second clear of that image in the same layout.
    renderer.clear_whole(target).unwrap();
    assert_eq!(renderer.whole_clears_skipped, 0);
    renderer.finish().unwrap();
    let target = &renderer.targets[&target];
    assert_eq!(target.layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
    let pixels = renderer
        .context
        .read_image(&target.image, target.layout)
        .unwrap();
    assert!(pixels.iter().all(|&byte| byte == 0));
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn whole_clear_erases_a_target_created_by_a_previous_partial_clear() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    bus.registers.set(reg::RB_COLOR_CLEAR, 0xFFFF_0000);
    let key = renderer.color_target(&mut bus).unwrap();
    let rect = rectangle(0, HEIGHT / 2, WIDTH, HEIGHT / 2);

    assert!(!renderer.targets.contains_key(&key));
    renderer
        .clear_rect(&mut bus, key, rect, true, false)
        .unwrap();
    renderer.finish().unwrap();

    let target = &renderer.targets[&key];
    let pixels = renderer
        .context
        .read_image(&target.image, target.layout)
        .unwrap();
    let at = (WIDTH * (HEIGHT / 2) * 4) as usize;
    assert_eq!(&pixels[at..at + 4], &[255, 0, 0, 255]);

    renderer.clear_whole(key).unwrap();
    renderer.finish().unwrap();
    let target = &renderer.targets[&key];
    let pixels = renderer
        .context
        .read_image(&target.image, target.layout)
        .unwrap();
    assert_eq!(&pixels[at..at + 4], &[0; 4]);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn an_older_msaa_clear_cannot_overwrite_a_whole_clear() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    bus.registers.set(reg::RB_SURFACE_INFO, WIDTH | (2 << 16));
    bus.registers.set(reg::RB_COLOR_CLEAR, 0xFFFF_0000);
    let key = renderer.color_target(&mut bus).unwrap();
    if key.samples == 1 {
        eprintln!("multisampled color targets unavailable");
        return;
    }
    renderer.target(key).unwrap();
    let rect = rectangle(0, 0, WIDTH, HEIGHT);
    renderer
        .clear_rect(&mut bus, key, rect, true, false)
        .unwrap();
    renderer.clear_whole(key).unwrap();
    renderer.finish().unwrap();

    renderer
        .pixel_history_sample(key, 0, 0, "whole clear", "none")
        .unwrap();
    assert_eq!(
        renderer.pixel_history_last[&key],
        "0.0000 0.0000 0.0000 0.0000 z none"
    );
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn an_empty_alias_clear_does_not_create_or_clear_attachments() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    let key = renderer.color_target(&mut bus).unwrap();
    let rect = rectangle(0, TARGET_HEIGHT, WIDTH, 0);

    renderer
        .clear_rect(&mut bus, key, rect, true, true)
        .unwrap();

    assert!(renderer.pending_clears.is_empty());
    assert!(renderer.pending_depth_clears.is_empty());
    assert!(renderer.targets.is_empty());
    assert!(renderer.depth_targets.is_empty());
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn whole_clear_erases_depth_packed_after_a_deferred_color_clear() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    bus.registers.set(reg::RB_DEPTH_INFO, DEPTH_FLOAT | 64);
    bus.registers.set(RB_DEPTH_CLEAR, 0xE000_0000); // E4M20 .5.
    let key = renderer.color_target(&mut bus).unwrap();
    renderer.target(key).unwrap();
    let rect = rectangle(0, 0, WIDTH, HEIGHT);
    renderer
        .clear_rect(&mut bus, key, rect, false, true)
        .unwrap();
    renderer.flush_depth_clears(None).unwrap();

    renderer
        .clear_rect(&mut bus, key, rect, true, false)
        .unwrap();
    let program = constant_color_program();
    let draw = rectangle_draw(&program);
    assert!(renderer.depth_as_color(&mut bus, &draw).unwrap());
    renderer.finish().unwrap();

    let target = &renderer.targets[&key];
    let pixels = renderer
        .context
        .read_image(&target.image, target.layout)
        .unwrap();
    assert_ne!(&pixels[..4], &[0; 4]);

    renderer.clear_whole(key).unwrap();
    renderer.finish().unwrap();
    let target = &renderer.targets[&key];
    let pixels = renderer
        .context
        .read_image(&target.image, target.layout)
        .unwrap();
    assert_eq!(&pixels[..4], &[0; 4]);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn overlapping_colour_clears_preserve_both_bands_across_a_draw() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    let key = renderer.color_target(&mut bus).unwrap();
    for (rect, color) in [
        (rectangle(0, 0, WIDTH, HEIGHT), 0xFFFF_0000),
        (rectangle(WIDTH / 2, 0, WIDTH / 2, HEIGHT), 0xFF00_FF00),
    ] {
        bus.registers.set(reg::RB_COLOR_CLEAR, color);
        renderer
            .clear_rect(&mut bus, key, rect, true, false)
            .unwrap();
    }
    bus.registers.set(
        reg::PA_SC_WINDOW_SCISSOR_BR,
        WIDTH / 2 | ((HEIGHT / 2) << 16),
    );
    constant_color(&mut bus, [0.0, 0.0, 1.0, 1.0]);
    let program = constant_color_program();
    renderer.draw(&mut bus, &rectangle_draw(&program)).unwrap();
    assert_eq!(renderer.pass_height, HEIGHT / 2);
    assert_eq!(renderer.pending_clears.len(), 2);
    assert!(renderer
        .pending_clears
        .iter()
        .all(|clear| clear.below(HEIGHT / 2)));
    renderer.finish().unwrap();
    let target = &renderer.targets[&key];
    let pixels = renderer
        .context
        .read_image(&target.image, target.layout)
        .unwrap();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let expected = if x >= WIDTH / 2 {
                [0, 255, 0, 255]
            } else if y < HEIGHT / 2 {
                [0, 0, 255, 255]
            } else {
                [255, 0, 0, 255]
            };
            let i = ((y * WIDTH + x) * 4) as usize;
            assert_eq!(pixels[i..i + 4], expected, "pixel ({x}, {y})");
        }
    }
}
