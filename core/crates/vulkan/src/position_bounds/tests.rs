// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use frey_gpu::bus::GpuBus;
use frey_gpu::registers::Registers;
use frey_gpu::renderer::Draw;

use crate::geometry_state::{primitive, reg};
use crate::shader::format;

use super::program::{PositionProgram, DOT4, POSITION};
use super::*;

const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn rect(x: i32, y: i32, w: u32, h: u32) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D { x, y },
        extent: vk::Extent2D {
            width: w,
            height: h,
        },
    }
}

fn half_fetch_dot4() -> Vec<u32> {
    let exec_end = (2u128 << 44) | (5 << 12) | (1 << 16) | 1;
    let swizzle = 1 | (3 << 6) | (5 << 9); // destination yxw1
    let fetch = (u128::from(format::K_16_16_16_16_FLOAT) << 48) | (swizzle << 32) | (5 << 64);
    let alu: [u128; 4] = std::array::from_fn(|i| {
        u128::from(POSITION)
            | (1 << 15)
            | (1 << (16 + i))
            | (u128::from(DOT4) << 88)
            | (1 << 94)
            | ((i as u128) << 80)
    });
    [exec_end, fetch, alu[0], alu[1], alu[2], alu[3]]
        .into_iter()
        .flat_map(|slot| [slot as u32, (slot >> 32) as u32, (slot >> 64) as u32])
        .collect()
}

#[test]
fn recognizes_complete_dot_matrix_and_supported_half_swizzle() {
    let words = half_fetch_dot4();
    let program = PositionProgram::recognize(&words).expect("half-float matrix program");
    assert_eq!(
        program.fetch.decode(&[0x4000_3c00, 0x4400_4200]),
        Some([2.0, 1.0, 4.0, 1.0])
    );
    assert!(program.fetch.decode(&[0x4000_3c00, 0x7e00_4200]).is_none());
    let mut regs = Registers::default();
    for (c, row) in IDENTITY.iter().enumerate() {
        for (lane, value) in row.iter().enumerate() {
            regs.set(
                reg::FLOAT_CONSTANTS + (c * 4 + lane) as u32,
                value.to_bits(),
            );
        }
    }
    assert_eq!(program.matrix(&regs), IDENTITY);
}

#[test]
fn rejects_predicated_or_incomplete_position_exports() {
    let mut words = half_fetch_dot4();
    words[7] |= 2 << 27; // predicated first DOT4
    assert!(PositionProgram::recognize(&words).is_none());
    let mut words = half_fetch_dot4();
    words[15] ^= (8 | 4) << 16; // duplicate z and never write w
    assert!(PositionProgram::recognize(&words).is_none());
    let mut words = half_fetch_dot4();
    words[7] ^= 3 << 8; // duplicate one source channel in the DOT4
    assert!(PositionProgram::recognize(&words).is_none());
}

#[test]
fn culls_only_beyond_outward_padding_and_respects_window_offset() {
    let mut bounds = ObjectBounds::from_vertex([-0.5, 0.25, 0.25, 1.0]);
    bounds.include([0.5, 0.5, 0.5, 1.0]);
    let viewport = vk::Viewport::default()
        .x(0.0)
        .y(-25.0)
        .width(80.0)
        .height(80.0);
    let screen = bounds.project(IDENTITY, viewport, [0.0; 8], 1.0).unwrap();
    assert!(screen.misses(rect(0, 0, 80, 23)));
    assert!(!screen.misses(rect(0, 0, 80, 25)));
    assert!(!screen.misses(rect(0, 25, 80, 10)));
    assert!(screen.misses(rect(0, 38, 80, 10)));
    let flipped = vk::Viewport::default()
        .x(0.0)
        .y(55.0)
        .width(80.0)
        .height(-80.0);
    let screen = bounds.project(IDENTITY, flipped, [0.0; 8], 1.0).unwrap();
    assert!(screen.misses(rect(0, 12, 80, 23)));
}

#[test]
fn crossing_the_camera_plane_disables_rejection() {
    let mut bounds = ObjectBounds::from_vertex([-0.5, 0.25, -0.25, 1.0]);
    bounds.include([0.5, 0.5, 0.5, 1.0]);
    let mut projection = IDENTITY;
    projection[3] = [0.0, 0.0, 1.0, 0.0];
    assert!(bounds
        .project(projection, vk::Viewport::default(), [0.0; 8], 1.0)
        .is_none());
}

#[test]
fn projected_corner_bounds_contain_interior_points() {
    let mut bounds = ObjectBounds::from_vertex([-1.0, -1.0, -1.0, 1.0]);
    bounds.include([1.0, 1.0, 1.0, 1.0]);
    let mut projection = IDENTITY;
    projection[0] = [8.0, 2.0, 3.0, 17.0];
    projection[1] = [-12.0, 2.0, 3.0, -9.0];
    projection[3] = [1.0, -1.0, 1.0, 4.0];
    let ndc = bounds.projected_xy(projection).unwrap();
    for x in -4..=4 {
        for y in -4..=4 {
            for z in -4..=4 {
                let point = [
                    f64::from(x) / 4.0,
                    f64::from(y) / 4.0,
                    f64::from(z) / 4.0,
                    1.0,
                ];
                for axis in 0..2 {
                    let value = dot(projection[axis], point) / dot(projection[3], point);
                    assert!(ndc[axis].min <= value && value <= ndc[axis].max);
                }
            }
        }
    }
}

#[test]
fn rewriting_index_or_vertex_memory_invalidates_cached_screen_bounds() {
    let mut bus = frey_gpu::replay::ReplayBus::with_gpu_ownership();
    let shader = half_fetch_dot4();
    let draw = Draw {
        opcode: 0,
        initiator: (3 << 16) | primitive::TRIANGLE_LIST,
        payload: &[0x1000, 0],
        vertex_shader: &shader,
        pixel_shader: &[],
        vertex_hash: frey_gpu::renderer::shader_hash(&shader),
        pixel_hash: 0,
    };
    let registers = bus.registers();
    registers.set(reg::FETCH_CONSTANTS, 0x2003);
    registers.set(reg::FETCH_CONSTANTS + 1, (4 * 5) << 2);
    for (c, row) in IDENTITY.iter().enumerate() {
        for (lane, value) in row.iter().enumerate() {
            registers.set(
                reg::FLOAT_CONSTANTS + (c * 4 + lane) as u32,
                value.to_bits(),
            );
        }
    }
    let y_bits = |y: u16| u32::from(y).to_le_bytes();
    for vertex in 0..3 {
        bus.write_bytes(0x2000 + vertex * 20, &y_bits(0x3800)); // y = +0.5
    }
    bus.write_bytes(0x2000 + 3 * 20, &y_bits(0xb800)); // y = -0.5
    bus.write_bytes(0x1000, &[0, 0, 1, 0, 2, 0, 0, 0]);
    let viewport = vk::Viewport::default().width(80.0).height(80.0);
    let mut cache = Cache::default();
    let mut misses = |bus: &mut frey_gpu::replay::ReplayBus| {
        cache.misses(bus, &draw, viewport, [0.0; 8], 1.0, rect(0, 0, 80, 40))
    };
    // The old positions would cull the draw. A pending resolve must prevent
    // both decoding those bytes and reusing a previously cached bound.
    bus.protect_gpu_read(0x2000, 4);
    assert!(!misses(&mut bus));
    bus.unprotect_gpu_read(0x2000, 4);
    assert!(misses(&mut bus));
    for address in [0x2000, 0x1000] {
        bus.protect_gpu_read(address, 4);
        assert!(!misses(&mut bus));
        bus.unprotect_gpu_read(address, 4);
        assert!(misses(&mut bus));
    }
    bus.write_bytes(0x1004, &[3, 0, 0, 0]);
    assert!(!misses(&mut bus));
    bus.write_bytes(0x2000 + 3 * 20, &y_bits(0x3800));
    assert!(misses(&mut bus));
}
