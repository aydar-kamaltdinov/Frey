// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Synthetic EXP_ADJUST regressions. These programs are constructed from the repository's
//! documented instruction fields and the gpu-005 homebrew float2 position fixture; they
//! contain no game microcode or data. Tests exercise the renderer's normal uniform cache,
//! memory textures, resolved textures, and vertex texture fetch bindings.

use super::*;

const WIDTH: u32 = 32;
const HEIGHT: u32 = 16;
const TEXTURE_SLOT: u32 = 1; // Slot 0 overlaps the position vertex-fetch constant.
const VERTEX_ADDRESS: u32 = 0x1000;
const TEXTURE_ADDRESS: u32 = 0x4000;
const RESOLVE_ADDRESS: u32 = 0x8000;
const IDENTITY: [u32; 4] = [0, 1, 2, 3];
const POSITION: [u32; 15] = [
    0x10011002, 0x00001200, 0xc4000000, 0, 0x1003c200, 0x22000000, 0x00080000, 0x00253b48, 2,
    0xc80f803e, 0, 0xc2000000, 0, 0, 0,
];

fn words(slot: u128) -> [u32; 3] {
    [slot as u32, (slot >> 32) as u32, (slot >> 64) as u32]
}

fn slot(words: &[u32]) -> u128 {
    u128::from(words[0]) | (u128::from(words[1]) << 32) | (u128::from(words[2]) << 64)
}

/// MAXv export = Rsource, Rsource, with no scalar operation.
fn export(source: u32, destination: u32) -> u128 {
    u128::from(destination)
        | (1 << 15)
        | (0xF << 16)
        | (63 << 26)
        | (u128::from(source) << 72)
        | (u128::from(source) << 80)
        | (2 << 88)
        | (1 << 94)
        | (1 << 95)
}

/// A point texture sample into R1; a one-texel texture makes coordinates immaterial.
fn sample(constant: u32) -> u128 {
    1 | (1 << 12) | (u128::from(constant) << 20) | ((0u128 | (1 << 3) | (2 << 6) | (3 << 9)) << 32)
}

fn pixel_sample() -> Vec<u32> {
    // EXEC_END at slot 1: fetch, then ALU export.
    let clause = (2u128 << 44) | (2 << 12) | (1 << 16) | 1;
    [
        words(clause),
        words(sample(TEXTURE_SLOT)),
        words(export(1, 0)),
    ]
    .concat()
}

fn pixel_interpolant() -> Vec<u32> {
    let clause = (2u128 << 44) | (1 << 12) | 1;
    [words(clause), words(export(0, 0))].concat()
}

fn vertex_sample() -> Vec<u32> {
    // Preserve the homebrew fetch/ALLOC clauses and append texture fetch + parameter
    // export to its final EXEC_END. Its instructions become: position export, texture
    // fetch, parameter export; only instruction 1 has the fetch bit set.
    let old = slot(&POSITION[3..6]);
    let clause = (old >> 48) & !((7 << 12) | (0xFFF << 16));
    let clause = clause | (3 << 12) | (1 << 18);
    let control = (old & ((1 << 48) - 1)) | (clause << 48);
    let mut program = Vec::from(&POSITION[..3]);
    program.extend(words(control));
    program.extend_from_slice(&POSITION[6..12]);
    program.extend(words(sample(TEXTURE_SLOT)));
    program.extend(words(export(1, 0)));
    program
}

fn descriptor_word3(exponent: i32, swizzle: [u32; 4]) -> u32 {
    assert!((-32..=31).contains(&exponent));
    let swizzle = swizzle
        .into_iter()
        .enumerate()
        .fold(0, |value, (channel, selector)| {
            value | (selector << (3 * channel))
        });
    (swizzle << 1) | (((exponent as u32) & 63) << 13)
}

struct TextureBus {
    registers: frey_gpu::registers::Registers,
    memory: Vec<u8>,
}

impl TextureBus {
    fn new(texel: [u8; 4]) -> Self {
        let mut bus = Self {
            registers: Default::default(),
            memory: vec![0; 0x10000],
        };
        for (register, value) in [
            (reg::RB_SURFACE_INFO, WIDTH),
            (reg::RB_COLOR_INFO, 0),
            (reg::RB_COLOR_MASK, 0xF),
            (reg::RB_MODECONTROL, 4),
            (reg::RB_COLORCONTROL, 1 << 5),
            (reg::PA_CL_VTE_CNTL, 0x300),
            (reg::PA_SC_WINDOW_SCISSOR_BR, WIDTH | (HEIGHT << 16)),
            (reg::FETCH_CONSTANTS, VERTEX_ADDRESS | 3),
            (reg::FETCH_CONSTANTS + 1, (6 << 2) | 2),
        ] {
            bus.registers.set(register, value);
        }
        for (out, value) in bus.memory[VERTEX_ADDRESS as usize..VERTEX_ADDRESS as usize + 24]
            .chunks_exact_mut(4)
            .zip([
                -0.5f32,
                -0.5,
                WIDTH as f32 - 0.5,
                -0.5,
                WIDTH as f32 - 0.5,
                HEIGHT as f32 - 0.5,
            ])
        {
            out.copy_from_slice(&value.to_be_bytes());
        }
        bus.memory[TEXTURE_ADDRESS as usize..TEXTURE_ADDRESS as usize + 4].copy_from_slice(&texel);
        bus.texture(TEXTURE_ADDRESS, FORMAT_8_8_8_8, [1, 1], 0, IDENTITY);
        bus
    }

    fn texture(
        &mut self,
        address: u32,
        format: u32,
        size: [u32; 2],
        exponent: i32,
        swizzle: [u32; 4],
    ) {
        let descriptor = [
            1 << 22, // A linear 32-texel row pitch.
            address | format,
            (size[0] - 1) | ((size[1] - 1) << 13),
            descriptor_word3(exponent, swizzle),
            0,
            1 << 9, // 2D.
        ];
        for (index, value) in descriptor.into_iter().enumerate() {
            self.registers.set(
                reg::FETCH_CONSTANTS + TEXTURE_SLOT * 6 + index as u32,
                value,
            );
        }
    }

    fn band(&mut self, first: u32, end: u32) {
        self.registers
            .set(reg::PA_SC_WINDOW_SCISSOR_TL, first << 16);
        self.registers
            .set(reg::PA_SC_WINDOW_SCISSOR_BR, WIDTH | (end << 16));
    }
}

impl GpuBus for TextureBus {
    fn read_physical(&mut self, physical: u32) -> u32 {
        self.memory
            .get(physical as usize..physical as usize + 4)
            .map(|bytes| u32::from_be_bytes(bytes.try_into().unwrap()))
            .unwrap_or(0)
    }

    fn write_physical(&mut self, physical: u32, value: u32) {
        if let Some(bytes) = self
            .memory
            .get_mut(physical as usize..physical as usize + 4)
        {
            bytes.copy_from_slice(&value.to_be_bytes());
        }
    }

    fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
        &mut self.registers
    }

    fn physical_bytes(&self, physical: u32, length: usize) -> Option<&[u8]> {
        self.memory
            .get(physical as usize..physical as usize + length)
    }

    fn range_version(&self, _: u32, _: u32) -> Option<u32> {
        Some(0)
    }
}

fn draw(renderer: &mut VulkanRenderer, bus: &mut TextureBus, vertex: &[u32], pixel: &[u32]) {
    renderer
        .draw(
            bus,
            &Draw {
                opcode: 0,
                initiator: (3 << 16) | (SOURCE_AUTO << 6) | primitive::RECTANGLE_LIST,
                payload: &[],
                vertex_shader: vertex,
                pixel_shader: pixel,
                vertex_hash: frey_gpu::renderer::shader_hash(vertex),
                pixel_hash: frey_gpu::renderer::shader_hash(pixel),
            },
        )
        .unwrap();
}

fn target_pixels(renderer: &mut VulkanRenderer) -> Vec<u8> {
    renderer.finish().unwrap();
    let target = &renderer.targets[&TargetKey {
        base: 0,
        pitch: WIDTH,
        format: 0,
        samples: 1,
    }];
    renderer
        .context
        .read_image(&target.image, target.layout)
        .unwrap()
}

fn assert_region(pixels: &[u8], first: u32, end: u32, expected: [u8; 4]) {
    for y in first..end {
        for x in 0..WIDTH {
            let at = ((y * WIDTH + x) * 4) as usize;
            assert_eq!(&pixels[at..at + 4], &expected, "pixel ({x},{y})");
        }
    }
}

#[test]
fn exponent_adjust_is_signed_and_preserves_descriptor_constants() {
    for exponent in [-32, -1, 0, 1, 31] {
        let scale = 2f32.powi(exponent);
        let gains = texture_gain_bits(descriptor_word3(exponent, [0, 5, 4, 3])).map(f32::from_bits);
        assert_eq!(gains, [scale, 1.0, 1.0, scale], "exponent {exponent}");
    }
    for selector in 0..=7 {
        assert_eq!(
            texture_gain_bits(descriptor_word3(0, [selector; 4])),
            [1f32.to_bits(); 4]
        );
    }
}

/// All changed exponent values are drawn before a submission. Constants, shader programs,
/// and the memory image remain unchanged; only the exponent and dynamic scissor differ.
/// A stale LastConstants block paints the wrong bands, while shader specialization or a
/// texture reupload changes the cache counts checked below.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn memory_texture_gain_changes_uniforms_without_new_images_or_shader_variants() {
    let input = [32u8, 48, 64, 96];
    let mut bus = TextureBus::new(input);
    let pixel = pixel_sample();
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut counts = None;
    for (band, exponent) in [0, 1, -1, -2].into_iter().enumerate() {
        bus.texture(TEXTURE_ADDRESS, FORMAT_8_8_8_8, [1, 1], exponent, IDENTITY);
        bus.band(band as u32 * 4, band as u32 * 4 + 4);
        draw(&mut renderer, &mut bus, &POSITION, &pixel);
        let current = (
            renderer.shaders.len(),
            renderer.pipelines.len(),
            renderer.textures.len(),
            renderer.upload_reasons,
            renderer
                .textures
                .values()
                .next()
                .expect("uploaded texture")
                .image
                .image,
        );
        match counts {
            None => counts = Some(current),
            Some(expected) => assert_eq!(current, expected),
        }
    }
    let pixels = target_pixels(&mut renderer);
    for (band, exponent) in [0, 1, -1, -2].into_iter().enumerate() {
        let expected = input.map(|value| (f32::from(value) * 2f32.powi(exponent)).round() as u8);
        assert_region(&pixels, band as u32 * 4, band as u32 * 4 + 4, expected);
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn memory_texture_gain_scales_real_alpha_but_not_swizzle_zero_or_one() {
    let mut bus = TextureBus::new([32, 48, 64, 96]);
    bus.texture(TEXTURE_ADDRESS, FORMAT_8_8_8_8, [1, 1], 1, [0, 5, 4, 3]);
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    draw(&mut renderer, &mut bus, &POSITION, &pixel_sample());
    assert_region(&target_pixels(&mut renderer), 0, HEIGHT, [64, 255, 0, 192]);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn vertex_texture_fetch_reads_the_shared_runtime_gain_uniforms() {
    let mut bus = TextureBus::new([32, 48, 64, 96]);
    bus.texture(TEXTURE_ADDRESS, FORMAT_8_8_8_8, [1, 1], 1, IDENTITY);
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    draw(
        &mut renderer,
        &mut bus,
        &vertex_sample(),
        &pixel_interpolant(),
    );
    assert_region(&target_pixels(&mut renderer), 0, HEIGHT, [64, 96, 128, 192]);
}

/// The existing resolve scales RGB only. Alpha is zero in this fixture so no assumption
/// about missing format components or a reciprocal alpha exponent is introduced.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn resolved_texture_fetch_restores_a_negative_copy_exponent() {
    let input = [64u8, 128, 192, 0];
    let mut bus = TextureBus::new(input);
    bus.registers.set(reg::RB_COLOR_INFO, 7 << 16); // RGBA16F source target.
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let pixel = pixel_sample();
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    for (register, value) in [
        (reg::RB_MODECONTROL, MODE_COPY),
        (reg::RB_COPY_CONTROL, 1 << 20),
        (reg::RB_COPY_DEST_BASE, RESOLVE_ADDRESS),
        (reg::RB_COPY_DEST_PITCH, WIDTH | (HEIGHT << 16)),
        (
            reg::RB_COPY_DEST_INFO,
            (62 << 16) | (FORMAT_16_16_16_16 << 7),
        ),
    ] {
        bus.registers.set(register, value);
    }
    draw(&mut renderer, &mut bus, &POSITION, &[]);
    bus.registers.set(reg::RB_COLOR_INFO, 0);
    bus.registers.set(reg::RB_MODECONTROL, 4);
    bus.texture(
        RESOLVE_ADDRESS,
        FORMAT_16_16_16_16,
        [WIDTH, HEIGHT],
        2,
        IDENTITY,
    );
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    let pixels = target_pixels(&mut renderer);
    assert_region(&pixels, 0, HEIGHT, input);
    let resolved = &renderer.resolved[&RESOLVE_ADDRESS];
    let raw = renderer
        .context
        .read_image(&resolved.image, resolved.layout)
        .unwrap();
    for channel in 0..4 {
        let at = channel * 2;
        let value = half_to_f32(u16::from_le_bytes(raw[at..at + 2].try_into().unwrap()));
        let expected = f32::from(input[channel]) / 255.0 * 0.25;
        assert!(
            (value - expected).abs() < 0.0005,
            "resolved channel {channel}: {value} vs {expected}"
        );
    }
}

#[test]
fn synthetic_texture_fetch_programs_validate_as_spirv() {
    use std::process::Command;
    let programs = [
        ("position", POSITION.to_vec(), Stage::Vertex, 0),
        ("pixel-sample", pixel_sample(), Stage::Pixel, 0),
        ("vertex-sample", vertex_sample(), Stage::Vertex, 0),
        ("pixel-interpolant", pixel_interpolant(), Stage::Pixel, 1),
    ];
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let directory =
        std::env::temp_dir().join(format!("frey-texture-gain-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    for (name, words, stage, interpolants) in programs {
        let translated =
            shader::translate(&words, stage, interpolants, 0, 0, &Default::default()).unwrap();
        let path = directory.join(format!("{name}.spv"));
        let bytes: Vec<u8> = translated
            .spirv
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        std::fs::write(&path, bytes).unwrap();
        if let Ok(output) = Command::new("spirv-val").arg(&path).output() {
            assert!(
                output.status.success(),
                "{name}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
    std::fs::remove_dir_all(directory).unwrap();
}
