// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Synthetic coverage regression: alpha-to-mask affects coverage even when alpha writes
//! are disabled. The guest programs contain only homebrew vertex fetch/export and a
//! constructed ADDv color export; no game microcode or data is needed.

use super::*;

pub(super) struct CoverageBus {
    pub(super) registers: frey_gpu::registers::Registers,
    vertices: [u8; 24],
}

impl GpuBus for CoverageBus {
    fn read_physical(&mut self, address: u32) -> u32 {
        address
            .checked_sub(0x1000)
            .and_then(|at| self.vertices.get(at as usize..at as usize + 4))
            .map(|bytes| u32::from_be_bytes(bytes.try_into().unwrap()))
            .unwrap_or(0)
    }

    fn write_physical(&mut self, _: u32, _: u32) {}

    fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
        &mut self.registers
    }
}

pub(super) fn rectangle_bus(width: u32, height: u32) -> CoverageBus {
    let mut bus = CoverageBus {
        registers: Default::default(),
        vertices: [0; 24],
    };
    for (register, value) in [
        (reg::RB_SURFACE_INFO, width),
        (reg::RB_COLOR_INFO, 0),
        (reg::RB_COLOR_MASK, 0xF),
        (reg::RB_COLORCONTROL, 1 << 5),
        (reg::RB_MODECONTROL, 4),
        (reg::PA_CL_VTE_CNTL, 0x300),
        (reg::PA_SC_WINDOW_SCISSOR_BR, width | (height << 16)),
        (reg::FETCH_CONSTANTS, 0x1003),
        (reg::FETCH_CONSTANTS + 1, (6 << 2) | 2),
    ] {
        bus.registers.set(register, value);
    }
    for (out, value) in bus.vertices.chunks_exact_mut(4).zip([
        -0.5f32,
        -0.5,
        width as f32 - 0.5,
        -0.5,
        width as f32 - 0.5,
        height as f32 - 0.5,
    ]) {
        out.copy_from_slice(&value.to_be_bytes());
    }
    bus
}

pub(super) fn constant_color_program() -> [u32; 6] {
    // EXEC_END, one ADDv export0 = C0 + C0.
    let clause = (2u64 << 44) | (1 << 12) | 1;
    let alu = (1u128 << 15) | (0xF << 16) | (63 << 26);
    [
        clause as u32,
        (clause >> 32) as u32,
        0,
        alu as u32,
        (alu >> 32) as u32,
        (alu >> 64) as u32,
    ]
}

pub(super) fn rectangle_draw(pixel: &[u32]) -> Draw<'_> {
    // gpu-005's homebrew float2 position shader, also used by the resolve tests.
    const VERTEX: [u32; 15] = [
        0x10011002, 0x00001200, 0xc4000000, 0, 0x1003c200, 0x22000000, 0x00080000, 0x00253b48, 2,
        0xc80f803e, 0, 0xc2000000, 0, 0, 0,
    ];
    Draw {
        opcode: 0,
        initiator: (3 << 16) | (SOURCE_AUTO << 6) | primitive::RECTANGLE_LIST,
        payload: &[],
        vertex_shader: &VERTEX,
        pixel_shader: pixel,
        vertex_hash: frey_gpu::renderer::shader_hash(&VERTEX),
        pixel_hash: frey_gpu::renderer::shader_hash(pixel),
    }
}

pub(super) fn constant_color(bus: &mut CoverageBus, color: [f32; 4]) {
    for (component, value) in color.into_iter().enumerate() {
        bus.registers.set(
            reg::FLOAT_CONSTANTS + shader::STAGE_CONSTANTS * 4 + component as u32,
            (value * 0.5).to_bits(),
        );
    }
}

/// Toggling A2C must select a different cached pipeline. With A2C enabled, transparent
/// pixels preserve the background; opaque pixels draw. With it disabled, alpha alone
/// does not prevent a color write. Only the endpoints are asserted because Vulkan's
/// intermediate alpha-to-coverage mapping is implementation-dependent.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn alpha_to_coverage_uses_shader_alpha_and_is_part_of_pipeline_state() {
    const WIDTH: u32 = 32;
    const HEIGHT: u32 = 16;
    let target = TargetKey {
        base: 0,
        pitch: WIDTH,
        format: 0,
        samples: 1,
        msaa: 0,
    };
    let rect = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: WIDTH,
            height: HEIGHT,
        },
    };
    let mut bus = rectangle_bus(WIDTH, HEIGHT);
    bus.registers.set(reg::RB_COLOR_MASK, 0x7); // RGB only, while coverage needs alpha.
    let pixel = constant_color_program();
    let draw = rectangle_draw(&pixel);
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    for (coverage, alpha, expected) in [
        (false, 0.0f32, [255, 0, 0, 255]),
        (true, 0.0, [0, 0, 255, 255]),
        (true, 1.0, [255, 0, 0, 255]),
        (false, 0.0, [255, 0, 0, 255]),
    ] {
        bus.registers.set(reg::RB_COLOR_CLEAR, 0xFF00_00FF);
        renderer
            .clear_rect(&mut bus, target, rect, true, false)
            .unwrap();
        bus.registers.set(
            reg::RB_COLORCONTROL,
            (1 << 5) | if coverage { ALPHA_TO_MASK_ENABLE } else { 0 },
        );
        constant_color(&mut bus, [1.0, 0.0, 0.0, alpha]);
        renderer.draw(&mut bus, &draw).unwrap();
        renderer.finish().unwrap();
        let target = &renderer.targets[&target];
        let pixels = renderer
            .context
            .read_image(&target.image, target.layout)
            .unwrap();
        for y in 0..HEIGHT as usize {
            for x in 0..WIDTH as usize {
                let at = (y * WIDTH as usize + x) * 4;
                assert_eq!(
                    &pixels[at..at + 4],
                    &expected,
                    "A2C={coverage}, alpha={alpha}, pixel=({x},{y})"
                );
            }
        }
    }
}
