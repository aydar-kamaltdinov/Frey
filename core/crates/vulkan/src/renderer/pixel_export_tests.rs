// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Memory export from a pixel shader: UFC Undisputed 3 compresses its fighters' skin into
//! guest memory with one, so every pixel the rectangle covers must reach memory.

use super::coverage_tests::{rectangle_bus, rectangle_draw, CoverageBus};
use super::*;
use frey_gpu::registers::Registers;

const WIDTH: u32 = 32;
const HEIGHT: u32 = 16;
/// The scissor's first pixel: records are counted from here, not from the target's corner
const LEFT: u32 = 8;
const TOP: u32 = 4;

const DESTINATION: u32 = 0x4000;
const EXPORTED: [f32; 4] = [1.0, 2.0, 3.0, 4.0];

/// `rectangle_bus` that keeps what is written to memory.
struct ExportBus {
    inner: CoverageBus,
    writes: Vec<(u32, Vec<u8>)>,
}

impl GpuBus for ExportBus {
    fn read_physical(&mut self, address: u32) -> u32 {
        self.inner.read_physical(address)
    }
    fn write_physical(&mut self, _: u32, _: u32) {}
    fn registers(&mut self) -> &mut Registers {
        self.inner.registers()
    }
    fn write_bytes(&mut self, address: u32, bytes: &[u8]) {
        self.writes.push((address, bytes.to_vec()));
    }
}

/// EXEC_END with eA = C0 + C0, eM0 = C1 + C1.
fn exporting_program() -> [u32; 9] {
    const INSTRUCTIONS: u32 = 2;
    const EXEC_END: u32 = 2 << 12;
    const FIRST_ADDRESS: u32 = 1;

    const EXPORT: u32 = 1 << 15;
    const EVERY_CHANNEL: u32 = 0xF << 16;
    const NO_SCALAR: u32 = 63 << 26;
    const ADDRESS_REGISTER: u32 = 32;
    const DATA_REGISTER: u32 = 33;
    const BOTH_SOURCES_C1: u32 = 1 << 16 | 1 << 8;

    let export = EXPORT | EVERY_CHANNEL | NO_SCALAR;
    [
        INSTRUCTIONS << 12 | FIRST_ADDRESS,
        EXEC_END,
        0,
        export | ADDRESS_REGISTER,
        0,
        0,
        export | DATA_REGISTER,
        0,
        BOTH_SOURCES_C1,
    ]
}

/// Sets pixel constant `vector` to half of `value`: the program doubles it.
fn set_half(bus: &mut ExportBus, vector: u32, value: [f32; 4]) {
    let first = reg::FLOAT_CONSTANTS + 4 * (shader::STAGE_CONSTANTS + vector);
    for (component, value) in value.into_iter().enumerate() {
        bus.registers()
            .set(first + component as u32, (value * 0.5).to_bits());
    }
}

/// eA as a title's stream constant: the dword address under 01, index 0, 32:32:32:32 float.
fn stream_constant() -> [f32; 4] {
    const TWO_23: f32 = 8_388_608.0;
    let base = f32::from_bits(1 << 30 | DESTINATION / 4);
    let format = (FORMAT_32_32_32_32_FLOAT_EXPORT << 8) as f32;
    [base, TWO_23, TWO_23 + format, TWO_23]
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn data_before_the_first_address_does_not_write_guest_memory() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = ExportBus {
        inner: rectangle_bus(WIDTH, HEIGHT),
        writes: Vec::new(),
    };
    set_half(&mut bus, 0, stream_constant());
    set_half(&mut bus, 1, EXPORTED);
    let mut program = exporting_program();
    program[3..].rotate_left(3); // eM0 before eA
    renderer.draw(&mut bus, &rectangle_draw(&program)).unwrap();
    assert!(!renderer.exports_pending.is_empty());
    renderer.settle_exports(&mut bus).unwrap();
    assert!(bus.writes.is_empty());
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn every_pixel_of_a_rectangle_exports_to_memory() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = ExportBus {
        inner: rectangle_bus(WIDTH, HEIGHT),
        writes: Vec::new(),
    };
    bus.registers()
        .set(reg::PA_SC_WINDOW_SCISSOR_TL, TOP << 16 | LEFT);
    set_half(&mut bus, 0, stream_constant());
    set_half(&mut bus, 1, EXPORTED);

    let program = exporting_program();
    renderer.draw(&mut bus, &rectangle_draw(&program)).unwrap();
    renderer.settle_exports(&mut bus).unwrap();
    renderer.finish().unwrap();

    let bytes: Vec<u8> = EXPORTED.iter().flat_map(|v| v.to_le_bytes()).collect();
    let pixels = (WIDTH - LEFT) * (HEIGHT - TOP);
    assert_eq!(bus.writes.len(), pixels as usize);
    for write in &bus.writes {
        assert_eq!(write, &(DESTINATION, bytes.clone()));
    }
}

#[test]
fn an_exporting_pixel_shader_is_a_valid_module() {
    use frey_gpu::shader::disasm::Stage;

    let program = exporting_program();
    // PARAM_GEN reads gl_FragCoord too: the module may declare it only once
    for param_gen in [0, 1] {
        let control = shader::ControlConstants {
            param_gen,
            ..Default::default()
        };
        let translated =
            shader::translate(&program, Stage::Pixel, 0, 0, 0, &control).expect("translated");
        assert!(translated.memexport);
        assert_eq!(translated.memexport_records, 1);
        shader::tests::validate(&translated.spirv);
    }
}
