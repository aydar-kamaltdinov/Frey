// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Synthetic renderer passes exercising attachment visibility and repeated clears.
//! scripts/validate_renderer_attachments.sh also runs them with synchronization validation.

use super::coverage_tests::{
    constant_color, constant_color_program, rectangle_bus, rectangle_draw,
};
use super::*;
use frey_gpu::edram::tiles::Planes;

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
fn full_clear_replaces_only_earlier_rectangles_of_the_same_attachment() {
    let area = rectangle(0, 0, WIDTH, HEIGHT);
    let half = rectangle(0, 0, WIDTH / 2, HEIGHT);
    let below = rectangle(0, HEIGHT, WIDTH, HEIGHT);
    let depth = vk::ImageAspectFlags::DEPTH;
    let color = vk::ImageAspectFlags::COLOR;
    let mut pending = vec![
        (half, color),
        (half, depth),
        (area, DEPTH_STENCIL),
        (area, depth),
        (below, depth),
    ];
    let mut rectangles = Vec::new();
    let mut take = |mask| {
        attachment_clear::take_load_clear(&mut pending, area, &mut rectangles, |&(rect, aspect)| {
            aspect
                .intersects(mask)
                .then(|| (rect, vk::ClearAttachment::default().aspect_mask(aspect)))
        })
    };
    assert!(take(color).is_none());
    assert!(take(DEPTH_STENCIL).is_some());
    assert_eq!(pending, [(below, depth)]);
    assert_eq!(rectangles.len(), 2);
    assert_eq!(rectangles[0].0.aspect_mask, color);
    assert_eq!(rectangles[1].0.aspect_mask, depth);
    assert_eq!(rectangles[1].1.rect, area);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn rendering_loads_prior_color_depth_and_stencil_after_an_instance_ends() {
    for across_submission in [false, true] {
        check_reopen(across_submission);
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn float_depth_test_uses_the_same_precision_as_packed_edram() {
    use frey_gpu::edram::format::DepthFormat;

    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    let program = constant_color_program();
    let draw = rectangle_draw(&program);
    let extent = rectangle(0, 0, WIDTH, HEIGHT);
    let target = renderer.color_target(&mut bus).unwrap();
    bus.registers.set(reg::RB_DEPTH_INFO, DEPTH_FLOAT | 64);
    bus.registers.set(reg::RB_COLOR_CLEAR, 0);
    // The rectangle has z = 1. Scale it to a value between two E4M20 steps.
    bus.registers.set(reg::PA_CL_VTE_CNTL, 0x300 | (1 << 4));
    bus.registers.set(
        reg::RB_DEPTHCONTROL,
        DEPTH_ENABLE | (vk::CompareOp::EQUAL.as_raw() as u32) << 4,
    );
    constant_color(&mut bus, [1.0, 0.0, 0.0, 1.0]);
    for z in [
        0.0,
        -0.0,
        2f32.powi(-34),
        2f32.powi(-14),
        f32::from_bits(2f32.powi(-14).to_bits() + 4),
        0.5,
        f32::from_bits(0.5f32.to_bits() + 5),
        f32::from_bits(0.5f32.to_bits() + 12),
        5.75 * 2f32.powi(-34),
    ] {
        bus.registers.set(reg::PA_CL_VPORT_XSCALE + 4, z.to_bits());
        let packed = DepthFormat::Float24.encode(z, 0);
        for (depth, red) in [(packed, 255), (packed + 0x100, 0)] {
            bus.registers.set(reg::RB_DEPTH_CLEAR, depth);
            renderer
                .clear_rect(&mut bus, target, extent, true, true)
                .unwrap();
            renderer.draw(&mut bus, &draw).unwrap();
            renderer.finish().unwrap();
            let image = &renderer.targets[&target];
            let pixels = renderer
                .context
                .read_image(&image.image, image.layout)
                .unwrap();
            let at = ((HEIGHT / 2 * WIDTH + WIDTH / 2) * 4) as usize;
            assert_eq!(pixels[at], red, "z {z} against {depth:08x}");
        }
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
        (reg::RB_STENCILREFMASK, 0xFFA5),
        (reg::RB_COLOR_CLEAR, 0xFF00_00FF),
        (reg::RB_DEPTH_CLEAR, 0xE000_00A5), // E4M20 .5, stencil A5.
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
    renderer
        .clear_depth_now(PendingDepthClear {
            key: DepthKey::new(DEPTH_FLOAT | 64, WIDTH, 1, 0),
            rect: corner,
            depth: 0.25,
            stencil: 0x5A,
            aspects: DEPTH_STENCIL,
        })
        .unwrap();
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
                ([0, 0, 255, 255], 0.25, [0x5A, 0, 0, 0xD0])
            } else {
                let color = if x < WIDTH / 2 {
                    [255, 0, 0, 255]
                } else {
                    [0, 255, 0, 255]
                };
                (color, 0.5, [0xA5, 0, 0, 0xE0])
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

/// A resolve's clear stays with the image it names when another surface takes the place in
/// between. Fable II clears its scene, draws its 560- and 320-wide passes at the same tiles
/// and comes back to the scene: nothing carries over from those (another layout), and the
/// scene image must hold the clear, not the frame before
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_clear_stays_with_its_image_when_another_surface_takes_its_place() {
    // Two whole tiles side by side; the other surface has them one above the other
    const SCENE_WIDTH: u32 = 160;
    const SCENE_HEIGHT: u32 = 16;
    const OTHER_WIDTH: u32 = 80;
    const OTHER_HEIGHT: u32 = 32;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let program = constant_color_program();

    let mut scene = rectangle_bus(SCENE_WIDTH, SCENE_HEIGHT);
    constant_color(&mut scene, [0.0, 0.0, 1.0, 1.0]);
    renderer
        .draw(&mut scene, &rectangle_draw(&program))
        .unwrap();
    let key = renderer.color_target(&mut scene).unwrap();
    scene.registers.set(reg::RB_COLOR_CLEAR, 0xFF00_00FF);
    renderer
        .clear_rect(
            &mut scene,
            key,
            rectangle(0, 0, SCENE_WIDTH, SCENE_HEIGHT),
            true,
            false,
        )
        .unwrap();

    let mut other = rectangle_bus(OTHER_WIDTH, OTHER_HEIGHT);
    constant_color(&mut other, [0.0, 1.0, 0.0, 1.0]);
    renderer
        .draw(&mut other, &rectangle_draw(&program))
        .unwrap();

    // Back to the scene: only its left tile is drawn
    scene.registers.set(
        reg::PA_SC_WINDOW_SCISSOR_BR,
        SCENE_WIDTH / 2 | (SCENE_HEIGHT << 16),
    );
    constant_color(&mut scene, [1.0, 1.0, 0.0, 1.0]);
    renderer
        .draw(&mut scene, &rectangle_draw(&program))
        .unwrap();
    renderer.finish().unwrap();

    let target = &renderer.targets[&key];
    let pixels = renderer
        .context
        .read_image(&target.image, target.layout)
        .unwrap();
    for y in 0..SCENE_HEIGHT {
        for x in 0..SCENE_WIDTH {
            let expected = if x < SCENE_WIDTH / 2 {
                [255, 255, 0, 255]
            } else {
                [255, 0, 0, 255]
            };
            let i = ((y * SCENE_WIDTH + x) * 4) as usize;
            assert_eq!(pixels[i..i + 4], expected, "pixel ({x}, {y})");
        }
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn overlapping_colour_clears_preserve_both_bands_across_a_draw() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    let key = renderer.color_target(&mut bus).unwrap();
    for (rect, color) in [
        (rectangle(0, 0, WIDTH, HEIGHT), 0xFF00_00FF),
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
    // The pass covers whole rows of tiles: no half of a clear is left for a pass of its own
    assert_eq!(renderer.pass_height, HEIGHT);
    assert!(renderer.pending_clears.is_empty());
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

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn growing_edram_targets_preserves_earlier_color_and_depth_rows() {
    const DESTINATION: u32 = 0x5000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    bus.registers.set(reg::RB_DEPTH_INFO, DEPTH_FLOAT | 64);
    let target = renderer.color_target(&mut bus).unwrap();
    let depth_key = DepthKey::new(DEPTH_FLOAT | 64, WIDTH, 1, 0);

    // First clear allocates the initial 256-row bucket for both colour and depth.
    renderer
        .clear_color_now(PendingClear {
            key: target,
            rect: rectangle(0, 0, WIDTH, HEIGHT),
            color: [1.0, 0.0, 0.0, 1.0],
        })
        .unwrap();
    // As a resolve's clear does: the image is made first, and its own clear waits in the
    // queue before the clears that follow
    renderer.depth_rows(depth_key, HEIGHT).unwrap();
    renderer.pending_depth_clears.push(PendingDepthClear {
        key: depth_key,
        rect: rectangle(0, 0, WIDTH, HEIGHT),
        depth: 0.5,
        stencil: 0xA5,
        aspects: DEPTH_STENCIL,
    });
    renderer.flush_depth_clears(None).unwrap();
    assert_eq!(renderer.targets[&target].image.height, 256);
    assert_eq!(renderer.depth_targets[&depth_key].image.height, 256);

    // Clearing rows 600..616 grows both targets to the 768-row bucket and keeps rows 0..16.
    renderer
        .clear_color_now(PendingClear {
            key: target,
            rect: rectangle(0, 600, WIDTH, HEIGHT),
            color: [0.0, 1.0, 0.0, 1.0],
        })
        .unwrap();
    renderer.pending_depth_clears.push(PendingDepthClear {
        key: depth_key,
        rect: rectangle(0, 600, WIDTH, HEIGHT),
        depth: 0.25,
        stencil: 0x5A,
        aspects: DEPTH_STENCIL,
    });
    renderer.flush_depth_clears(None).unwrap();
    assert_eq!(renderer.targets[&target].image.height, 768);
    assert_eq!(renderer.depth_targets[&depth_key].image.height, 768);
    assert_eq!(renderer.target_grows, [1, 1]);

    // The clears above went to the images directly: the depth image holds its tiles
    let _ = renderer.edram.claim(
        edram_claims::Holder::Depth(depth_key),
        edram_claims::depth_surface(depth_key).tiles(616),
        frey_gpu::edram::tiles::Access::planes(Planes::WORD, Planes::WORD),
        &[],
        Planes::NONE,
    );
    bus.registers.set(reg::RB_COPY_DEST_BASE, DESTINATION);
    bus.registers
        .set(reg::RB_COPY_DEST_PITCH, WIDTH | (616 << 16));
    renderer
        .resolve_depth(&mut bus, rectangle(0, 0, WIDTH, 616), [0, 0])
        .unwrap();
    renderer.finish().unwrap();

    let color = &renderer.targets[&target];
    let color_bytes = renderer
        .context
        .read_image(&color.image, color.layout)
        .unwrap();
    assert_eq!(&color_bytes[..4], &[255, 0, 0, 255]);
    let mid = (300 * WIDTH * 4) as usize;
    assert_eq!(&color_bytes[mid..mid + 4], &[0, 0, 0, 0]);
    let low = (600 * WIDTH * 4) as usize;
    assert_eq!(&color_bytes[low..low + 4], &[0, 255, 0, 255]);

    let depth = &renderer.resolved[&DESTINATION];
    let depth_bytes = renderer
        .context
        .read_image(&depth.image, depth.layout)
        .unwrap();
    assert_eq!(
        f32::from_le_bytes(depth_bytes[..4].try_into().unwrap()),
        0.5
    );
    assert_eq!(
        f32::from_le_bytes(depth_bytes[low..low + 4].try_into().unwrap()),
        0.25
    );
}

/// Gears of War 1 keeps its 1x 8:8:8:8 shadow mask at its own EDRAM base (without a wide depth
/// image there) and clears it back to white (UNORM24 depth 1.0, stencil 0xFF -> 0xFFFFFFFF)
/// before each light pass using a half-pitch 4x MSAA `MODE_DEPTH_ONLY` rectangle. Once the wide
/// colour target is read again, the depth image's bits come into it (`edram_claims`).
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn msaa_4x_depth_only_clear_reads_white_through_the_wide_shadow_mask() {
    const SHADOW_BASE: u32 = 128;
    const SCENE_DEPTH_BASE: u32 = 640;
    // Whole EDRAM tiles: a 4x tile is 40 pixels wide and 8 tall
    const MASK_WIDTH: u32 = 80;
    const MASK_HEIGHT: u32 = 16;
    const WIDE_WIDTH: u32 = MASK_WIDTH * 2;
    const WIDE_HEIGHT: u32 = MASK_HEIGHT * 2;
    const DEPTH_FUNC_ALWAYS: u32 = 7 << 4;
    const STENCIL_FUNC_ALWAYS: u32 = 7 << 8;
    const STENCIL_ZPASS_REPLACE: u32 = 2 << 14;

    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let program = constant_color_program();

    // Step 1: prior light pass draws shadows into the 1x wide 8:8:8:8 shadow mask at SHADOW_BASE
    // while RB_DEPTH_INFO points at SCENE_DEPTH_BASE, so no (SHADOW_BASE, WIDE_WIDTH, 1) depth
    // target exists yet.
    let mut wide_bus = rectangle_bus(WIDE_WIDTH, WIDE_HEIGHT);
    wide_bus.registers.set(reg::RB_COLOR_INFO, SHADOW_BASE);
    wide_bus.registers.set(reg::RB_DEPTH_INFO, SCENE_DEPTH_BASE);
    constant_color(&mut wide_bus, [0.25, 0.25, 0.25, 1.0]);
    renderer
        .draw(&mut wide_bus, &rectangle_draw(&program))
        .unwrap();
    let wide_key = TargetKey {
        base: SHADOW_BASE,
        format: 0,
        pitch: WIDE_WIDTH,
        samples: 1,
        msaa: 0,
    };
    assert!(renderer.targets.contains_key(&wide_key));
    assert!(!renderer
        .depth_targets
        .contains_key(&DepthKey::new(SHADOW_BASE, WIDE_WIDTH, 1, 0)));

    // Step 2: half-pitch 4x MSAA MODE_DEPTH_ONLY rectangle clears SHADOW_BASE to UNORM24 depth 1.0
    // and stencil 0xFF (packed 8:8:8:8 RGBA = [255, 255, 255, 255]).
    let mut clear_bus = rectangle_bus(MASK_WIDTH, MASK_HEIGHT);
    for (register, value) in [
        (reg::RB_SURFACE_INFO, MASK_WIDTH | (MSAA_4X_SAMPLES << 16)),
        (reg::RB_COLOR_INFO, SHADOW_BASE),
        (reg::RB_DEPTH_INFO, SHADOW_BASE),
        (reg::RB_MODECONTROL, MODE_DEPTH_ONLY),
        (reg::PA_CL_CLIP_CNTL, CLIP_DISABLE),
        // Window-space XY (`VTX_XY_FMT`, bit 8) with viewport Z offset = 1.0 (`bit 5`).
        (reg::PA_CL_VTE_CNTL, 0x120),
        (reg::PA_CL_VPORT_XSCALE + 5, 1.0f32.to_bits()),
        (
            reg::RB_DEPTHCONTROL,
            DEPTH_ENABLE
                | DEPTH_WRITE
                | DEPTH_FUNC_ALWAYS
                | STENCIL_ENABLE
                | STENCIL_FUNC_ALWAYS
                | STENCIL_ZPASS_REPLACE,
        ),
        (reg::RB_STENCILREFMASK, 0x00FF_FFFF),
    ] {
        clear_bus.registers.set(register, value);
    }
    renderer
        .draw(&mut clear_bus, &rectangle_draw(&program))
        .unwrap();
    // Step 3: the mask is read as the wide colour surface again: the depth image's bits come
    // into the colour image
    renderer
        .claim_colour_read(wide_key, rectangle(0, 0, WIDE_WIDTH, WIDE_HEIGHT))
        .unwrap();
    renderer.finish().unwrap();

    let shadow_mask = &renderer.targets[&wide_key];
    let pixels = renderer
        .context
        .read_image(&shadow_mask.image, shadow_mask.layout)
        .unwrap();
    for y in 0..WIDE_HEIGHT {
        for x in 0..WIDE_WIDTH {
            let at = ((y * WIDE_WIDTH + x) * 4) as usize;
            assert_eq!(
                &pixels[at..at + 4],
                &[255, 255, 255, 255],
                "shadow mask pixel ({x}, {y}) must be cleared to white"
            );
        }
    }
}

/// A clear inside an open pass leaves the next draw its buffers, even when that draw binds
/// nothing new. MoltenVK loses descriptor set 0 there (`recorder::Leave::KeptByClears`): NHL
/// Legacy Edition's line-up screen stayed black
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_draw_after_a_clear_inside_the_pass_still_reads_its_buffers() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let program = constant_color_program();
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    constant_color(&mut bus, [1.0, 0.0, 0.0, 1.0]);
    renderer.draw(&mut bus, &rectangle_draw(&program)).unwrap();
    let target = renderer.color_target(&mut bus).unwrap();
    renderer.pending_clears.push(PendingClear {
        key: target,
        rect: rectangle(0, 0, WIDTH, HEIGHT),
        color: [0.0, 1.0, 0.0, 1.0],
    });
    renderer.draw(&mut bus, &rectangle_draw(&program)).unwrap();
    assert_eq!(renderer.clears_inside_open_pass, 1);
    renderer.finish().unwrap();

    let image = &renderer.targets[&target];
    let pixels = renderer
        .context
        .read_image(&image.image, image.layout)
        .unwrap();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let at = ((y * WIDTH + x) * 4) as usize;
            assert_eq!(&pixels[at..at + 4], &[255, 0, 0, 255], "pixel ({x}, {y})");
        }
    }
}

/// RB_COLOR_INFO format 1 encodes what draws and blending write, not what clears do (their
/// value is the word in EDRAM); format 0 on the same image goes on in another pass, unencoded
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn the_gamma_target_format_encodes_draws_and_blends_linear_colours() {
    const GAMMA_FORMAT: u32 = COLOR_8_8_8_8_GAMMA << 16;
    const BLEND_ONE_ONE: u32 = 0x0101_0101;
    /// sRGB of 0.25 and 0.5
    const ENCODED_QUARTER: u8 = 137;
    const ENCODED_HALF: u8 = 188;
    const CLEARED: u8 = 0x40;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    let quarter = WIDTH / 4;
    let raw_info = bus.registers.get(reg::COLOR_INFO_REGISTERS[0]);
    // Blending on (BLEND_DISABLE clear), the alpha test off
    bus.registers.set(reg::RB_COLORCONTROL, 0);
    bus.registers.set(
        reg::RB_COLOR_CLEAR,
        u32::from_le_bytes([CLEARED, CLEARED, CLEARED, 0xFF]),
    );
    let target = renderer.color_target(&mut bus).unwrap();
    renderer
        .clear_rect(
            &mut bus,
            target,
            rectangle(0, 0, WIDTH, HEIGHT),
            true,
            false,
        )
        .unwrap();
    let program = constant_color_program();
    let draw = rectangle_draw(&program);
    constant_color(&mut bus, [0.25, 0.25, 0.25, 0.25]);
    // Column by column: gamma, gamma twice added up, unencoded; the last one stays cleared
    let columns = [(0, GAMMA_FORMAT, 1), (1, GAMMA_FORMAT, 2), (2, 0, 1)];
    for (column, format, times) in columns {
        bus.registers
            .set(reg::COLOR_INFO_REGISTERS[0], raw_info | format);
        bus.registers
            .set(reg::PA_SC_WINDOW_SCISSOR_TL, column * quarter);
        bus.registers.set(
            reg::PA_SC_WINDOW_SCISSOR_BR,
            (column + 1) * quarter | (HEIGHT << 16),
        );
        for time in 0..times {
            let blend = if time == 0 {
                0x0001_0001
            } else {
                BLEND_ONE_ONE
            };
            bus.registers.set(reg::BLEND_REGISTERS[0], blend);
            renderer.draw(&mut bus, &draw).unwrap();
        }
    }
    assert_eq!(renderer.passes_begun[0], 2, "one pass a target format");
    renderer.finish().unwrap();
    let image = &renderer.targets[&target];
    let bytes = renderer
        .context
        .read_image(&image.image, image.layout)
        .unwrap();
    let expected = [
        [ENCODED_QUARTER, ENCODED_QUARTER, ENCODED_QUARTER, 64],
        [ENCODED_HALF, ENCODED_HALF, ENCODED_HALF, 128],
        [64, 64, 64, 64],
        [CLEARED, CLEARED, CLEARED, 0xFF],
    ];
    for (column, expected) in expected.iter().enumerate() {
        let at = column * quarter as usize * 4;
        for (channel, value) in expected.iter().enumerate() {
            let read = bytes[at + channel];
            assert!(
                read.abs_diff(*value) <= 1,
                "column {column} channel {channel}: {read}, expected {value}"
            );
        }
    }
}

/// EDRAM words in another colour format are brought over only where the draw may leave them:
/// not under a rectangle that writes every channel, but under one that blends, writes some of
/// the channels, or covers a part of the tiles
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_rectangle_written_whole_loads_nothing_from_another_format() {
    const OTHER_FORMAT: u32 = 3 << 16;
    const ONE_TILE: u32 = 80;
    const ROWS: u32 = 16;
    const COPY: u32 = 0x0001_0001;
    const BLEND_ONE_ONE: u32 = 0x0101_0101;
    const RED: u32 = 0b0001;
    const ALL: u32 = 0b1111;
    let program = constant_color_program();
    let draw = rectangle_draw(&program);
    for (blend, mask, width, loads) in [
        (COPY, ALL, 2 * ONE_TILE, 0),
        (BLEND_ONE_ONE, ALL, 2 * ONE_TILE, 1),
        (COPY, RED, 2 * ONE_TILE, 1),
        (COPY, ALL, ONE_TILE + ONE_TILE / 2, 1),
    ] {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = rectangle_bus(2 * ONE_TILE, ROWS);
        constant_color(&mut bus, [1.0; 4]);
        let info = bus.registers.get(reg::RB_COLOR_INFO);
        bus.registers.set(reg::RB_COLOR_INFO, info | OTHER_FORMAT);
        renderer.draw(&mut bus, &draw).unwrap();
        bus.registers.set(reg::RB_COLOR_INFO, info);
        bus.registers.set(reg::RB_COLORCONTROL, 0);
        bus.registers.set(reg::BLEND_REGISTERS[0], blend);
        bus.registers.set(reg::RB_COLOR_MASK, mask);
        bus.registers
            .set(reg::PA_SC_WINDOW_SCISSOR_BR, width | (ROWS << 16));
        let before = renderer.passes_begun[1];
        renderer.draw(&mut bus, &draw).unwrap();
        assert_eq!(
            renderer.passes_begun[1] - before,
            loads,
            "blend {blend:08X} mask {mask:X} width {width}"
        );
        renderer.finish().unwrap();
    }
}

/// A 7e3 surface copied via its UNORM view retains its ten-bit codes. Scanout
/// must recover them before indexing either an identity or a custom display LUT.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn scanout_reads_float10_bits_before_the_display_ramp() {
    use frey_gpu::display::{D1GRPH_CONTROL, DC_LUT_PWL_DATA, DC_LUT_RW_INDEX, DC_LUT_RW_MODE};

    const FRONT: u32 = 0x4000;
    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    bus.registers.set(D1GRPH_CONTROL, 1 << 8);
    bus.registers.set(
        reg::RB_COLOR_INFO,
        COLOR_2_10_10_10_FLOAT_AS_16_16_16_16 << 16,
    );
    constant_color(&mut bus, [1.0, 2.0, 8.0, 1.0]);
    renderer
        .draw(&mut bus, &rectangle_draw(&constant_color_program()))
        .unwrap();

    for (register, value) in [
        (reg::RB_MODECONTROL, MODE_COPY),
        (reg::RB_COLOR_INFO, COLOR_2_10_10_10_AS_16_16_16_16 << 16),
        (reg::RB_COPY_CONTROL, 1 << 20),
        (reg::RB_COPY_DEST_BASE, FRONT),
        (reg::RB_COPY_DEST_PITCH, WIDTH | (HEIGHT << 16)),
        (reg::RB_COPY_DEST_INFO, FORMAT_2_10_10_10 << 7),
    ] {
        bus.registers.set(register, value);
    }
    renderer.draw(&mut bus, &rectangle_draw(&[])).unwrap();
    assert!(renderer.resolved[&FRONT].float10_alias);

    // The 7e3 codes for 1, 2, 8 are 384, 512, 768. Change only the segment
    // containing the green input to distinguish lookup from post-LUT packing.
    for (frame, expected) in [(1, [96, 128, 191]), (2, [96, 0, 191])] {
        if frame == 2 {
            bus.registers.set(DC_LUT_RW_MODE / 4, 1);
            bus.registers.set(DC_LUT_RW_INDEX / 4, 512 / 8);
            for _ in 0..3 {
                bus.registers.set(DC_LUT_PWL_DATA / 4, 0);
            }
        }
        renderer.frames = frame;
        renderer.copy_front_buffer(&mut bus, FRONT);
        renderer.finish().unwrap();
        let (_, _, rgba) = renderer.latest_frame().unwrap();
        assert!(
            rgba.chunks_exact(4).all(|pixel| pixel[..3] == expected),
            "frame {frame}: {:?}",
            &rgba[..4]
        );
    }
}

/// A partial gamma pass must preserve the stored bytes outside the scissor.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn gamma_pass_preserves_every_unwritten_byte() {
    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    let key = renderer.color_target(&mut bus).unwrap();
    for byte in 0..=255u32 {
        bus.registers.set(reg::RB_COLOR_CLEAR, byte * 0x01010101);
        let pixel = rectangle(byte % WIDTH, byte / WIDTH, 1, 1);
        renderer
            .clear_rect(&mut bus, key, pixel, true, false)
            .unwrap();
    }
    bus.registers
        .set(reg::RB_COLOR_INFO, COLOR_8_8_8_8_GAMMA << 16);
    bus.registers.set(reg::PA_SC_WINDOW_SCISSOR_TL, 8 << 16);
    constant_color(&mut bus, [1.0; 4]);
    let program = constant_color_program();
    for _ in 0..2 {
        renderer.draw(&mut bus, &rectangle_draw(&program)).unwrap();
        renderer.finish().unwrap();
    }
    let target = &renderer.targets[&key];
    let pixels = renderer
        .context
        .read_image(&target.image, target.layout)
        .unwrap();
    for byte in 0..=255usize {
        assert_eq!(&pixels[byte * 4..][..4], &[byte as u8; 4]);
    }
    assert_eq!(&pixels[256 * 4..][..4], &[255; 4]);
}
