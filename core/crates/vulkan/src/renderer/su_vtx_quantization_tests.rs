// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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
fn texture_volatility_polls_after_four_rewrites_and_expires() {
    let mut v = super::TextureVolatility::default();
    assert!(!v.is_polled(10));
    v.note_write(10);
    v.note_write(10); // same frame does not advance streak
    v.note_write(11);
    v.note_write(12);
    assert!(!v.is_polled(12));
    v.note_write(13);
    assert!(v.is_polled(13));
    assert!(v.is_polled(312));
    assert!(!v.is_polled(313));
    // Continued writes right after expiry back off to 600 frames.
    for frame in 314..=317 {
        v.note_write(frame);
        assert_eq!(v.is_polled(frame), frame == 317);
    }
    assert!(v.is_polled(916));
    assert!(!v.is_polled(917));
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

#[test]
fn memory_draw_texture_stamp_ignores_format_swaps_within_existing_resolve_coverage() {
    use super::{DrawTextureStamp, TextureStamp};
    let base = DrawTextureStamp {
        stamp: TextureStamp {
            epoch: Some(7),
            texture_generation: 3,
            view_generation: 2,
            resolved_generation: 10,
            resolve_coverage_generation: 4,
            resolved_writes: 100,
            resolved_states: 80,
            float10_restoring: false,
        },
        submission: 5,
    };
    let after_unpark = DrawTextureStamp {
        stamp: TextureStamp {
            resolved_generation: 12,
            resolved_writes: 101,
            resolved_states: 82,
            ..base.stamp
        },
        ..base
    };
    assert!(base.matches_for_memory(&after_unpark));

    let after_new_resolve_range = DrawTextureStamp {
        stamp: TextureStamp {
            resolve_coverage_generation: 5,
            ..after_unpark.stamp
        },
        ..after_unpark
    };
    assert!(!base.matches_for_memory(&after_new_resolve_range));
}

#[test]
fn ranges_covers_merged_and_disjoint_intervals() {
    use super::Ranges;
    let mut ranges = Ranges::default();
    ranges.add((0x1000, 0x2000));
    ranges.add((0x3000, 0x4000));
    assert!(ranges.covers((0x1000, 0x2000)));
    assert!(ranges.covers((0x1200, 0x1800)));
    assert!(!ranges.covers((0x1800, 0x3200)));
    assert!(!ranges.covers((0x0800, 0x1200)));

    ranges.add((0x2000, 0x3000));
    assert!(ranges.covers((0x1000, 0x4000)));
    assert!(ranges.covers((0x1800, 0x3200)));
}
