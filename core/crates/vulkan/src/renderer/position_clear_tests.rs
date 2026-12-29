// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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
    let depth = DepthKey::new(1, 1120, 1, 0);
    let other_depth = DepthKey::new(1, 560, 1, 0);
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
