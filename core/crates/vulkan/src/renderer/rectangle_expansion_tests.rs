// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::*;
use crate::guest_data::half_to_f32;

fn assert_full_rectangle(indices: &[u32], points: &[[f64; 2]], expected_area: f64) {
    assert_eq!(indices.len(), 6);
    assert_eq!(points.len(), 4);
    let mut doubled_area = 0.0;
    for triangle in indices.chunks_exact(3) {
        let [a, b, c] = [
            points[triangle[0] as usize],
            points[triangle[1] as usize],
            points[triangle[2] as usize],
        ];
        let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        assert!(
            cross.is_finite() && cross != 0.0,
            "degenerate triangle {triangle:?}: {points:?}"
        );
        doubled_area += cross.abs();
    }
    assert_eq!(
        doubled_area,
        2.0 * expected_area,
        "both triangles cover the rectangle"
    );
}

fn pair(x: u16, y: u16) -> u32 {
    x as u32 | (y as u32) << 16
}

#[test]
fn signed_short4_rectangles_complete_components_and_uv_for_every_corner_order() {
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for extent in [100i16, 32767] {
        for order in orders {
            // Position starts after an invariant packed attribute; UV remains float2.
            let vertex = |x: i16, y: i16, u: f32, v: f32| {
                [
                    0xDEAD_BEEF,
                    pair(x as u16, y as u16),
                    pair(0, 32767),
                    u.to_bits(),
                    v.to_bits(),
                ]
            };
            let mut data = [[
                vertex(-extent, -extent, 0.0, 0.0),
                vertex(extent, -extent, 1.0, 0.0),
                vertex(extent, extent, 1.0, 1.0),
            ]
            .concat()];
            let indices = VulkanRenderer::expand_rectangles(
                &order,
                &mut data,
                &[5],
                Some((0, 1)),
                26,
                true,
            )
            .unwrap();
            assert_eq!(data[0].len(), 20);
            assert_eq!(
                &data[0][15..],
                &vertex(-extent, extent, 0.0, 1.0),
                "extent {extent}, order {order:?}"
            );
            assert!(data[0]
                .chunks_exact(5)
                .all(|vertex| vertex[0] == 0xDEAD_BEEF));
            let points: Vec<_> = data[0]
                .chunks_exact(5)
                .map(|vertex| {
                    [
                        (vertex[1] as u16 as i16) as f64,
                        ((vertex[1] >> 16) as u16 as i16) as f64,
                    ]
                })
                .collect();
            assert_full_rectangle(&indices, &points, 4.0 * (extent as f64).powi(2));
        }
    }
}

#[test]
fn unsigned_short4_rectangles_keep_values_above_the_signed_range() {
    let vertex = |x: u16, y: u16, u: f32, v: f32| {
        [pair(x, y), pair(0, u16::MAX), u.to_bits(), v.to_bits()]
    };
    let mut data = [[
        vertex(100, 200, 0.0, 0.0),
        vertex(50000, 200, 1.0, 0.0),
        vertex(50000, 60000, 1.0, 1.0),
    ]
    .concat()];
    let indices =
        VulkanRenderer::expand_rectangles(&[0, 1, 2], &mut data, &[4], Some((0, 0)), 26, false)
            .unwrap();
    assert_eq!(&data[0][12..], &vertex(100, 60000, 0.0, 1.0));
    let points: Vec<_> = data[0]
        .chunks_exact(4)
        .map(|vertex| [(vertex[0] as u16) as f64, (vertex[0] >> 16) as f64])
        .collect();
    assert_full_rectangle(&indices, &points, (50000.0 - 100.0) * (60000.0 - 200.0));
}

#[test]
fn float2_rectangles_keep_float_positions_and_uv() {
    let vertex =
        |x: f32, y: f32, u: f32, v: f32| [x.to_bits(), y.to_bits(), u.to_bits(), v.to_bits()];
    let mut data = [[
        vertex(-100.0, -50.0, 0.0, 0.0),
        vertex(100.0, -50.0, 1.0, 0.0),
        vertex(100.0, 50.0, 1.0, 1.0),
    ]
    .concat()];
    let indices =
        VulkanRenderer::expand_rectangles(&[0, 1, 2], &mut data, &[4], Some((0, 0)), 37, false)
            .unwrap();
    assert_eq!(&data[0][12..], &vertex(-100.0, 50.0, 0.0, 1.0));
    let points: Vec<_> = data[0]
        .chunks_exact(4)
        .map(|vertex| {
            [
                f32::from_bits(vertex[0]) as f64,
                f32::from_bits(vertex[1]) as f64,
            ]
        })
        .collect();
    assert_full_rectangle(&indices, &points, 200.0 * 100.0);
}

#[test]
fn half2_rectangles_complete_half_components_and_float_uv() {
    let vertex = |x: f32, y: f32, u: f32, v: f32| {
        [
            pair(float_to_half(x.to_bits()), float_to_half(y.to_bits())),
            u.to_bits(),
            v.to_bits(),
        ]
    };
    let mut data = [[
        vertex(-2.0, -4.0, 0.0, 0.0),
        vertex(2.0, -4.0, 1.0, 0.0),
        vertex(2.0, 4.0, 1.0, 1.0),
    ]
    .concat()];
    let indices =
        VulkanRenderer::expand_rectangles(&[0, 1, 2], &mut data, &[3], Some((0, 0)), 31, false)
            .unwrap();
    assert_eq!(&data[0][9..], &vertex(-2.0, 4.0, 0.0, 1.0));
    let points: Vec<_> = data[0]
        .chunks_exact(3)
        .map(|vertex| {
            [
                half_to_f32(vertex[0] as u16) as f64,
                half_to_f32((vertex[0] >> 16) as u16) as f64,
            ]
        })
        .collect();
    assert_full_rectangle(&indices, &points, 4.0 * 8.0);
}
