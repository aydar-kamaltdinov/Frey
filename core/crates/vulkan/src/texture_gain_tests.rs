// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Synthetic texture gain and LOD regressions using the documented instruction fields
//! and the gpu-005 homebrew float2 position fixture. Tests exercise the renderer's
//! normal uniform cache, memory textures, resolved textures, and vertex texture fetches.

use super::*;
use crate::geometry_state::reg;
use crate::guest_data::half_to_f32;
use frey_gpu::shader::ucode::{
    FETCH_GET_COMPUTED_LOD, FETCH_SET_GRADIENTS_HORIZONTAL, FETCH_SET_GRADIENTS_VERTICAL,
};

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
    pixel_sample_program(sample(TEXTURE_SLOT))
}

fn pixel_sample_program(fetch: u128) -> Vec<u32> {
    // EXEC_END at slot 1: fetch, then ALU export.
    let clause = (2u128 << 44) | (2 << 12) | (1 << 16) | 1;
    [words(clause), words(fetch), words(export(1, 0))].concat()
}

fn pixel_interpolant() -> Vec<u32> {
    let clause = (2u128 << 44) | (1 << 12) | 1;
    [words(clause), words(export(0, 0))].concat()
}

/// Run with Vulkan validation enabled. Teardown must destroy both the ready interpreter
/// pipeline and a pipeline still held as a completed Pending result.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn interpreter_pipeline_cache_is_destroyed_with_renderer() {
    use crate::pipeline_pool::PipelineRef;

    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    if renderer.interpreter.is_none() {
        renderer.interpreter = Some(
            crate::interpreter::Interpreter::new(renderer.context.vk())
                .expect("interpreter shader modules"),
        );
    }
    let pixel = pixel_interpolant();
    let mut keys = [0; 2];
    for (index, (words, stage)) in [
        (POSITION.as_slice(), Stage::Vertex),
        (pixel.as_slice(), Stage::Pixel),
    ]
    .into_iter()
    .enumerate()
    {
        let hash = frey_gpu::renderer::shader_hash(words);
        let key = renderer
            .shader(words, hash, stage, 0, None, false)
            .unwrap()
            .key;
        let mut translated = renderer.shaders.remove(&key).unwrap().unwrap();
        if translated.program.is_err() {
            translated.program = renderer.prepare_program(
                words,
                stage,
                translated.interface(),
                (0, 0),
                &Default::default(),
            );
        }
        assert!(translated.program.is_ok(), "{:?}", translated.program);
        renderer.shaders.insert(key, Ok(translated));
        keys[index] = key;
    }
    let topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    let key = PipelineKey {
        vertex: keys[0],
        pixel: keys[1],
        blend: [0; MAX_TARGETS],
        color_mask: 0xF,
        alpha_to_coverage: false,
        targets: 1,
        cull: 0,
        topology: topology.as_raw(),
        depth: 0,
        formats: [
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::UNDEFINED,
            vk::Format::UNDEFINED,
            vk::Format::UNDEFINED,
        ],
        clip_disabled: false,
        samples: 1,
    };
    let make = |renderer: &mut VulkanRenderer, key: PipelineKey| {
        let (PipelineRef::Pending(pipeline), _) = renderer
            .interpreter_pipeline(key, topology, 0)
            .expect("translated interpreter fixture")
        else {
            panic!("new interpreter pipeline must have a pending result");
        };
        assert_ne!(pipeline.wait().unwrap(), vk::Pipeline::null());
    };
    make(&mut renderer, key);
    assert!(matches!(
        renderer.interpreter_pipeline(key, topology, 0),
        Some((PipelineRef::Ready(_), _))
    ));
    make(
        &mut renderer,
        PipelineKey {
            color_mask: 0,
            ..key
        },
    );
    assert_eq!(renderer.interpreter_pipelines.len(), 2);
    drop(renderer);
}

#[test]
#[ignore = "requires an available headless Vulkan device with large points"]
fn point_parameter_generation_writes_coordinates_only_for_points() {
    const POINT_ADDRESS: u32 = VERTEX_ADDRESS + 0x100;
    const CENTER: u32 = 8;
    const SIZE: u32 = 4;
    const FORMAT: u32 = 15; // RG32 float render target.

    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    // SAFETY: this query uses the physical device that owns the renderer.
    let features = unsafe {
        let device = &renderer.context.device;
        device
            .instance
            .get_physical_device_features(device.physical)
    };
    if features.large_points == 0 {
        eprintln!(
            "large points unavailable on {}",
            renderer.context.device.name
        );
        return;
    }

    let mut bus = TextureBus::new([0; 4]);
    // PARAM_GEN_POS=4; choose one fixed-size point without a vertex point-size export.
    let radius = SIZE / 2 * 16;
    for (register, value) in [
        (reg::RB_COLOR_INFO, FORMAT << 16),
        (frey_gpu::registers::SQ_PROGRAM_CNTL, PARAM_GEN),
        (reg::SQ_CONTEXT_MISC, 4 << 8),
        (reg::PA_SU_POINT_SIZE, radius | (radius << 16)),
        (reg::FETCH_CONSTANTS, POINT_ADDRESS | 3),
        (reg::FETCH_CONSTANTS + 1, (2 << 2) | 2),
    ] {
        bus.registers.set(register, value);
    }
    // The Direct3D pixel-centre adjustment places the vertex at Vulkan (8, 8).
    for out in bus.memory[POINT_ADDRESS as usize..POINT_ADDRESS as usize + 8].chunks_exact_mut(4) {
        out.copy_from_slice(&(CENTER as f32 - 0.5).to_be_bytes());
    }
    // MAXv export0 = R4.zwxy, R4.zwxy. The attachment stores only the first two lanes.
    let exec_end = (2u128 << 44) | (1 << 12) | 1;
    let swizzle = 0xAAu128;
    let pixel = [
        words(exec_end),
        words(export(4, 0) | (swizzle << 48) | (swizzle << 40)),
    ]
    .concat();
    renderer
        .draw(
            &mut bus,
            &Draw {
                opcode: 0,
                initiator: (1 << 16) | (SOURCE_AUTO << 6) | primitive::POINT_LIST,
                payload: &[],
                vertex_shader: &POSITION,
                pixel_shader: &pixel,
                vertex_hash: frey_gpu::renderer::shader_hash(&POSITION),
                pixel_hash: frey_gpu::renderer::shader_hash(&pixel),
            },
        )
        .unwrap();

    let target = TargetKey {
        base: 0,
        pitch: WIDTH,
        format: FORMAT,
        samples: 1,
        msaa: 0,
    };
    let read_target = |renderer: &mut VulkanRenderer| {
        renderer.finish().unwrap();
        let target = &renderer.targets[&target];
        renderer
            .context
            .read_image(&target.image, target.layout)
            .unwrap()
    };
    let read_pixel = |image: &[u8], x: u32, y: u32| {
        let offset = ((y * WIDTH + x) * 8) as usize;
        std::array::from_fn(|lane| {
            let word = offset + lane * 4;
            u32::from_le_bytes(image[word..word + 4].try_into().unwrap())
        })
    };
    let point = read_target(&mut renderer);
    let start = CENTER - SIZE / 2;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let expected = [x, y].map(|index| ((index as f32 + 0.5) / SIZE as f32).to_bits());
            assert_eq!(
                read_pixel(&point, start + x, start + y),
                expected,
                "point ({x}, {y})"
            );
        }
    }

    // Same guest PS and PARAM_GEN register, now in the non-point variant. Overwrite
    // the existing point so zero can only come from executing the new rectangle draw.
    bus.registers.set(reg::FETCH_CONSTANTS, VERTEX_ADDRESS | 3);
    bus.registers.set(reg::FETCH_CONSTANTS + 1, (6 << 2) | 2);
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    let rectangle = read_target(&mut renderer);
    for y in start..start + SIZE {
        for x in start..start + SIZE {
            assert_eq!(read_pixel(&rectangle, x, y), [0, 0], "rectangle ({x}, {y})");
        }
    }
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

fn vertex_memory_export(address_constant: u32, data_constant: u32) -> Vec<u32> {
    // Replace the unused parameter allocation with ALLOC Memory. The position fetch and
    // position allocation are unchanged. The final EXEC_END now runs three ALU instructions.
    let allocation = (12u128 << 44) | (3 << 41);
    let begin = (slot(&POSITION[..3]) & ((1 << 48) - 1)) | (allocation << 48);
    let end = (slot(&POSITION[3..6]) & !(7 << 60)) | (3 << 60);
    let export_constant = |source, destination| export(source, destination) & !(3 << 94);
    let mut program = Vec::from(words(begin));
    program.extend(words(end));
    program.extend_from_slice(&POSITION[6..12]);
    program.extend(words(export_constant(address_constant, 32))); // eA
    program.extend(words(export_constant(data_constant, 33))); // eM0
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
            1 << 22 | FETCH_TYPE_TEXTURE, // A linear 32-texel row pitch.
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

fn draw(renderer: &mut VulkanRenderer, bus: &mut dyn GpuBus, vertex: &[u32], pixel: &[u32]) {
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
        msaa: 0,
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
#[ignore = "requires a headless Vulkan device with FREY_MSAA=1"]
fn pixel_history_reads_multisampled_color() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let msaa_mode = 2;
    if renderer.context.device.sample_count(msaa_mode) == 1 {
        eprintln!("multisample pixel history requires FREY_MSAA=1 and hardware support");
        return;
    }
    let mut bus = TextureBus::new([31, 79, 157, 229]);
    bus.registers
        .set(reg::RB_SURFACE_INFO, WIDTH | (msaa_mode << 16));
    renderer.pixel_history_for_test = Some((WIDTH / 2, HEIGHT / 2, Some(renderer.frames)));
    draw(&mut renderer, &mut bus, &POSITION, &pixel_sample());

    let target = renderer.color_target(&mut bus).unwrap();
    assert!(target.samples > 1);
    assert_eq!(
        renderer.pixel_history_last.get(&target).map(String::as_str),
        Some("0.1216 0.3098 0.6157 0.8980 z -"),
    );
}

// The same producer writes to a different stream after the first one has retired.
const EXPORT_A: u32 = 0x6000;
const EXPORT_B: u32 = 0x7000;
const EXPORT_VALUE: f32 = 0.25;

pub(super) fn export_to(
    renderer: &mut VulkanRenderer,
    bus: &mut dyn GpuBus,
    destination: u32,
    data: [f32; 4],
) {
    const ADDRESS_CONSTANT: u32 = 7;
    const DATA_CONSTANT: u32 = 8;
    const STREAM_BIAS: u32 = 0x4B00_0000;
    let address = [
        0x4000_0000 | (destination >> 2),
        STREAM_BIAS,
        STREAM_BIAS | (FORMAT_32_32_32_32_FLOAT_EXPORT << 8),
        STREAM_BIAS | 1,
    ];
    bus.registers()
        .set_run(reg::FLOAT_CONSTANTS + 4 * ADDRESS_CONSTANT, &address, false);
    bus.registers().set_run(
        reg::FLOAT_CONSTANTS + 4 * DATA_CONSTANT,
        &data.map(f32::to_bits),
        false,
    );
    let vertex = vertex_memory_export(ADDRESS_CONSTANT, DATA_CONSTANT);
    draw(renderer, bus, &vertex, &pixel_sample());
}

fn switched_export() -> (VulkanRenderer, TextureBus) {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = TextureBus::new([31, 79, 157, 229]);
    export_to(&mut renderer, &mut bus, EXPORT_A, [EXPORT_VALUE; 4]);
    renderer.settle_exports(&mut bus).unwrap();
    assert_eq!(
        bus.read_physical(EXPORT_A),
        EXPORT_VALUE.to_bits().swap_bytes()
    );
    export_to(&mut renderer, &mut bus, EXPORT_B, [EXPORT_VALUE; 4]);
    assert_eq!(bus.read_physical(EXPORT_B), 0);
    assert!(!renderer.exports_pending.is_empty());
    (renderer, bus)
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn switched_export_feeds_the_next_texture_fetch() {
    let (mut renderer, mut bus) = switched_export();
    bus.texture(EXPORT_B, FORMAT_8_8_8_8, [1, 1], 0, IDENTITY);
    draw(&mut renderer, &mut bus, &POSITION, &pixel_sample());
    let pixels = target_pixels(&mut renderer);
    renderer.settle_exports(&mut bus).unwrap();
    assert_eq!(
        bus.read_physical(EXPORT_B),
        EXPORT_VALUE.to_bits().swap_bytes()
    );
    assert_region(&pixels, 0, HEIGHT, EXPORT_VALUE.to_le_bytes());
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn switched_export_feeds_another_exporting_draw() {
    let (mut renderer, mut bus) = switched_export();
    bus.texture(EXPORT_B, FORMAT_8_8_8_8, [1, 1], 0, IDENTITY);
    // The same draw consumes B as a texture and writes A through eM0.
    export_to(&mut renderer, &mut bus, EXPORT_A, [0.5; 4]);
    assert_eq!(
        bus.read_physical(EXPORT_B),
        EXPORT_VALUE.to_bits().swap_bytes()
    );
    assert_region(
        &target_pixels(&mut renderer),
        0,
        HEIGHT,
        EXPORT_VALUE.to_le_bytes(),
    );
    renderer.settle_exports(&mut bus).unwrap();
    assert_eq!(bus.read_physical(EXPORT_A), 0.5f32.to_bits().swap_bytes());
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn switched_export_includes_the_pixel_shaders_element_offset() {
    // eA copies C0, eM1 writes C1 one element beyond the base. The address
    // uses the CPU's 4 KiB physical window and the stream declares one index.
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = TextureBus::new([31, 79, 157, 229]);
    let base = 0xe000_0000 + EXPORT_B - 0x1000 - 16;
    let bias = 0x4b00_0000;
    let constants = [
        0x4000_0000 | (base >> 2),
        bias,
        bias | (FORMAT_32_32_32_32_FLOAT_EXPORT << 8),
        bias | 1,
        EXPORT_VALUE.to_bits(),
        0,
        0,
        0,
    ];
    bus.registers.set_run(
        reg::FLOAT_CONSTANTS + 4 * shader::STAGE_CONSTANTS,
        &constants,
        false,
    );
    let copy = |source, destination| words(export(source, destination) & !(3 << 94));
    let pixel = [
        words((2u128 << 44) | (2 << 12) | 1),
        copy(0, shader::EXPORT_ADDRESS),
        copy(1, shader::EXPORT_DATA_FIRST + 1),
    ]
    .concat();
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    bus.texture(EXPORT_B, FORMAT_8_8_8_8, [1, 1], 0, IDENTITY);
    draw(&mut renderer, &mut bus, &POSITION, &pixel_sample());
    let pixels = target_pixels(&mut renderer);
    renderer.settle_exports(&mut bus).unwrap();
    assert_eq!(
        bus.read_physical(EXPORT_B),
        EXPORT_VALUE.to_bits().swap_bytes()
    );
    assert_region(&pixels, 0, HEIGHT, EXPORT_VALUE.to_le_bytes());
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn switched_export_supplies_the_copy_rectangle() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = TextureBus::new([31, 79, 157, 229]);
    // The export replaces two invalid float2 positions. The last one is in RAM.
    bus.write_physical(EXPORT_B, f32::NAN.to_bits().swap_bytes());
    bus.write_physical(EXPORT_B + 16, 32f32.to_bits().swap_bytes());
    bus.write_physical(EXPORT_B + 20, 16f32.to_bits().swap_bytes());
    export_to(&mut renderer, &mut bus, EXPORT_B, [0., 0., 32., 0.]);
    bus.registers.set(reg::RB_MODECONTROL, MODE_COPY);
    bus.registers.set(reg::FETCH_CONSTANTS, EXPORT_B | 3);
    bus.registers.set(reg::FETCH_CONSTANTS + 1, 6 << 2); // Little-endian float2.
    draw(&mut renderer, &mut bus, &POSITION, &[]);
    assert_eq!(bus.read_physical(EXPORT_B), 0);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn switched_export_no_longer_blocks_reads_of_the_previous_destination() {
    let (mut renderer, mut bus) = switched_export();
    bus.texture(EXPORT_A, FORMAT_8_8_8_8, [1, 1], 0, IDENTITY);
    let before = renderer.export_waits_skipped;
    draw(&mut renderer, &mut bus, &POSITION, &pixel_sample());
    assert_eq!(renderer.export_waits_skipped, before + 1);
    let pixels = target_pixels(&mut renderer);
    assert_region(&pixels, 0, HEIGHT, EXPORT_VALUE.to_le_bytes());
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn switched_export_is_visible_after_a_pm4_wait() {
    use frey_gpu::command_processor::{CommandProcessor, Progress};
    use frey_gpu::pm4::opcodes::{SET_SHADER_CONSTANTS, WAIT_FOR_IDLE};
    use frey_gpu::registers::CP_RB_WPTR;

    let (renderer, mut bus) = switched_export();
    let mut cp = CommandProcessor::default();
    cp.renderer = Some(Box::new(renderer));
    cp.set_ring(0, 16);
    let packets = [
        0xc000_0000 | (u32::from(WAIT_FOR_IDLE) << 8),
        0,
        0xc002_0000 | (u32::from(SET_SHADER_CONSTANTS) << 8),
        EXPORT_B,
        0,
        1,
    ];
    for (index, word) in packets.into_iter().enumerate() {
        bus.write_physical(4 * index as u32, word);
    }
    bus.registers.set(CP_RB_WPTR, packets.len() as u32);
    assert_eq!(cp.process(&mut bus), Progress::Idle);
    assert_eq!(
        bus.registers.get(reg::FLOAT_CONSTANTS),
        EXPORT_VALUE.to_bits().swap_bytes()
    );
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn pixel_history_retires_a_draw_with_memory_exports() {
    const DESTINATION: u32 = 0x6000;
    let data = [0.25f32, -0.5, 1.25, -2.5];
    let mut bus = TextureBus::new([31, 79, 157, 229]);
    bus.registers.set(reg::RB_DEPTH_INFO, DEPTH_FLOAT | 64);
    bus.registers
        .set(reg::RB_DEPTHCONTROL, DEPTH_ENABLE | DEPTH_WRITE | 0x70);
    let sentinel = [0xCD; 16];
    let destination = DESTINATION as usize..DESTINATION as usize + sentinel.len();
    bus.memory[destination.clone()].copy_from_slice(&sentinel);

    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    renderer.pixel_history_for_test = Some((WIDTH / 2, HEIGHT / 2, Some(renderer.frames)));
    export_to(&mut renderer, &mut bus, DESTINATION, data);

    // The diagnostic retired the draw's submission and read a real depth attachment.
    let history = renderer.pixel_history_last.values().next().unwrap();
    assert!(!history.ends_with(" z -"));
    assert!(renderer.exports_pending.is_empty());
    assert_eq!(renderer.exports_ready.len(), 1);
    assert_eq!(bus.memory[destination.clone()], sentinel);

    renderer.idle(&mut bus);
    assert!(renderer.exports_ready.is_empty());
    let expected = data
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(bus.memory[destination], expected);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_guest_fence_waits_for_counts_but_not_private_draws() {
    let mut bus = TextureBus::new([31, 79, 157, 229]);
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let pixel = pixel_sample();
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    assert_eq!(renderer.work_recorded(), 0);

    renderer.sample_count(&mut bus, 0x6000);
    let ticket = renderer.submissions + 1;
    assert_eq!(renderer.work_recorded(), ticket);
    renderer.flush().expect("submit sample count");
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    assert_eq!(renderer.work_recorded(), ticket);
    renderer.finish_work(ticket);
    assert!(renderer.complete_work(&mut bus) >= ticket);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn empty_sample_events_reuse_the_prefix_and_draws_keep_their_scale() {
    let mut bus = TextureBus::new([31, 79, 157, 229]);
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let pixel = pixel_sample();
    let events = [0x6000, 0x6040, 0x6080, 0x60c0];
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    renderer.sample_count(&mut bus, events[0]);
    // A nonempty window on a zero-pitch surface cannot add coverage, even
    // when the guest requests 4x MSAA. The next real draw uses its own scale.
    bus.registers.set(reg::RB_SURFACE_INFO, 2 << 16);
    bus.registers.set(reg::RB_COLOR_MASK, 0);
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    assert_eq!(renderer.zero_pitch_draws, 1);
    bus.registers.set(reg::RB_SURFACE_INFO, WIDTH);
    bus.registers.set(reg::RB_COLOR_MASK, 0xF);
    renderer.sample_count(&mut bus, events[1]);
    assert_eq!(renderer.slot.queries_ended, 0);
    assert_eq!(renderer.slot.open_query_scale, None);

    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    assert_eq!(renderer.slot.open_query_scale, Some(1));
    bus.registers.set(reg::RB_SURFACE_INFO, WIDTH | (1 << 16));
    renderer.sample_count(&mut bus, events[2]);
    renderer.sample_count(&mut bus, events[3]);
    assert_eq!(renderer.slot.query_scales, [1]);
    assert_eq!(
        renderer.slot.sample_events,
        [
            (events[0], 0, 0),
            (events[1], 0, 0),
            (events[2], 1, 0),
            (events[3], 1, 0)
        ]
    );

    renderer.finish().unwrap();
    let writes = &renderer.sample_writes;
    assert_eq!(writes.len(), events.len());
    assert_eq!(&writes[..2], &[(events[0], 0, 0), (events[1], 0, 0)]);
    assert!(writes[2].1 > 0);
    assert_eq!(writes[2], (events[2], writes[3].1, 0));
    assert_eq!(writes[3].0, events[3]);
}

#[test]
fn blend_variants_ignore_only_masked_equations() {
    let rgb = 0x405;
    let alpha = 0x711;
    let control = rgb | (alpha << 16);
    assert_eq!(blend_control_for_mask(control, 0xF), control);
    assert_eq!(blend_control_for_mask(control, 3), rgb | (1 << 16));
    assert_eq!(blend_control_for_mask(control, 8), 1 | (alpha << 16));
    assert_eq!(blend_control_for_mask(control, 0), 0);
    assert_eq!(blend_control_for_mask(1 | (alpha << 16), 7), 0);
    assert_eq!(blend_control_for_mask(rgb | (1 << 16), 8), 0);
    assert_eq!(blend_control_for_mask(0, 8), 0);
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

const MIP_COLORS: [[u8; 4]; 2] = [[16, 16, 16, 255], [240, 240, 240, 255]];

fn patterned_mip_texture() -> TextureBus {
    // Filtering adjacent columns generates mip 1 with only their mean.
    let mut bus = TextureBus::new(MIP_COLORS[0]);
    bus.texture(
        TEXTURE_ADDRESS,
        FORMAT_8_8_8_8,
        [WIDTH, HEIGHT],
        0,
        IDENTITY,
    );
    let first = TEXTURE_ADDRESS as usize;
    let end = first + (WIDTH * HEIGHT * 4) as usize;
    for (texel, bytes) in bus.memory[first..end].chunks_exact_mut(4).enumerate() {
        bytes.copy_from_slice(&MIP_COLORS[texel % 2]);
    }
    bus
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn texture_instruction_can_select_only_the_base_mip() {
    let mut bus = patterned_mip_texture();
    // SQ_TEX_4 makes the generated mip available. Both TEX instructions ask
    // for explicit LOD 1; only the second overrides MIP_FILTER to base-only.
    bus.registers
        .set(reg::FETCH_CONSTANTS + TEXTURE_SLOT * 6 + 4, 1 << 6);
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let bands = [(0, HEIGHT / 2, 3u128), (HEIGHT / 2, HEIGHT, 2u128)];
    for (first, end, mip_filter) in bands {
        bus.band(first, end);
        let fetch = sample(TEXTURE_SLOT) | (mip_filter << (32 + 16)) | (16 << (64 + 2));
        draw(
            &mut renderer,
            &mut bus,
            &POSITION,
            &pixel_sample_program(fetch),
        );
    }

    let pixels = target_pixels(&mut renderer);
    for (first, end, filter) in bands {
        let expect_base = filter == 2;
        for y in first..end {
            for x in 0..WIDTH {
                let at = ((y * WIDTH + x) * 4) as usize;
                let pixel = &pixels[at..at + 4];
                let matches = if expect_base {
                    MIP_COLORS.iter().any(|color| pixel == color)
                } else {
                    pixel[..3].iter().all(|&c| (127..=129).contains(&c)) && pixel[3] == 255
                };
                assert!(
                    matches,
                    "pixel ({x},{y}) was {pixel:?}, base mip = {expect_base}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn guest_sampler_lod_bias_changes_pixels_at_implicit_and_explicit_lod() {
    let mut bus = patterned_mip_texture();
    // PARAM_GEN supplies R0 with fragment position. With unnormalized XY,
    // one screen pixel spans one base texel, so implicit LOD starts at zero.
    bus.registers
        .set(frey_gpu::registers::SQ_PROGRAM_CNTL, PARAM_GEN);
    let sampler_word4 = reg::FETCH_CONSTANTS + TEXTURE_SLOT * 6 + 4;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    // Reuse each program while switching its sampler bias back and forth.
    let lod_cases = [
        (0, 0, false),
        (0, 1, true),
        (0, 0, false),
        (0, 1, true),
        (1, 0, true),
        (1, -1, false),
        (1, 0, true),
        (1, -1, false),
    ];
    let band_height = HEIGHT / (2 * lod_cases.len() as u32);
    let cases = [false, true].into_iter().flat_map(|implicit| {
        lod_cases.map(|(instruction_lod, sampler_lod, coarse)| {
            (implicit, instruction_lod, sampler_lod, coarse)
        })
    });
    for (band, (implicit, instruction_lod, sampler_lod, _)) in cases.clone().enumerate() {
        let mut fetch = sample(TEXTURE_SLOT);
        if implicit {
            fetch |= 1 << 25 | 1 << 28 | 1 << (32 + 28); // Unnormalized XY, USE_COMP_LOD.
        }
        // The instruction uses 4 fraction bits. The sampler constant uses
        // 5 fraction bits and also selects the last mip level (1).
        fetch |= (instruction_lod as u128 * 16) << (64 + 2);
        let bias = ((sampler_lod * 32) as u32 & 0x3ff) << 12;
        bus.registers.set(sampler_word4, (1 << 6) | bias);
        let first = band as u32 * band_height;
        bus.band(first, first + band_height);
        draw(
            &mut renderer,
            &mut bus,
            &POSITION,
            &pixel_sample_program(fetch),
        );
    }
    let pixels = target_pixels(&mut renderer);
    for (band, (implicit, instruction_lod, sampler_lod, coarse)) in cases.enumerate() {
        let first = band as u32 * band_height;
        for y in first..first + band_height {
            for x in 0..WIDTH {
                let at = ((y * WIDTH + x) * 4) as usize;
                let pixel = &pixels[at..at + 4];
                let matches = if coarse {
                    pixel[..3].iter().all(|&c| (127..=129).contains(&c)) && pixel[3] == 255
                } else {
                    MIP_COLORS.iter().any(|color| pixel == color)
                };
                assert!(
                    matches,
                    "pixel ({x},{y}) was {pixel:?}, implicit={implicit}, instruction LOD={instruction_lod}, sampler bias={sampler_lod}",
                );
            }
        }
    }
}

/// Texture fetch fields: unnormalized coordinates, USE_COMP_LOD, USE_REG_GRADIENTS
const UNNORMALIZED: u128 = 1 << 25;
const COMPUTED_LOD: u128 = 1 << (32 + 28);
const REGISTER_GRADIENTS: u128 = 1 << 64;

/// Pixel program: `fetches` (fetch slots) in order, then an export of R1
fn pixel_fetches_program(fetches: &[u128]) -> Vec<u32> {
    let count = fetches.len() as u128;
    let sequence: u128 = (0..count).map(|index| 1 << (2 * index)).sum();
    let clause = (2u128 << 44) | ((count + 1) << 12) | (sequence << 16) | 1;
    let mut program = words(clause).to_vec();
    for &fetch in fetches {
        program.extend(words(fetch));
    }
    program.extend(words(export(1, 0)));
    program
}

/// Draws `program` over the rows `first..end` with fragment positions in R0
fn draw_band(
    renderer: &mut VulkanRenderer,
    bus: &mut TextureBus,
    (first, end): (u32, u32),
    program: &[u32],
) {
    bus.band(first, end);
    draw(renderer, bus, &POSITION, program);
}

fn is_coarse(pixel: &[u8]) -> bool {
    pixel[..3].iter().all(|&c| (127..=129).contains(&c)) && pixel[3] == 255
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn set_gradients_replace_the_derivatives_of_the_computed_lod() {
    // Unnormalized coordinates from the fragment position (whole pixels; Z 0): one texel a
    // pixel, LOD 0 from the derivatives. TEX_SET_GRADIENTS_H takes (x, 0) and _V (0, y) in
    // texels: LOD log2(max(x, y)), the base level up to 1 texel and the last (the mean) from 2
    let mut bus = patterned_mip_texture();
    bus.registers
        .set(frey_gpu::registers::SQ_PROGRAM_CNTL, PARAM_GEN);
    bus.registers
        .set(reg::FETCH_CONSTANTS + TEXTURE_SLOT * 6 + 4, 1 << 6);
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let fetch = sample(TEXTURE_SLOT) | UNNORMALIZED | 1 << 28 | COMPUTED_LOD;
    // Source selects x, z, z and z, y, z
    let horizontal = u128::from(FETCH_SET_GRADIENTS_HORIZONTAL) | (2 << 2 | 2 << 4) << 26;
    let vertical = u128::from(FETCH_SET_GRADIENTS_VERTICAL) | (2 | 1 << 2 | 2 << 4) << 26;
    // LOD_BIAS -4 (1/16 level units): LOD log2(max(x, y)) - 4, below 0 up to 15 texels
    const BIAS_MINUS_FOUR: u128 = ((-64i32 as u32 & 0x7F) as u128) << (64 + 2);
    let (half, three_quarters) = (HEIGHT / 2, HEIGHT * 3 / 4);
    let with = |last: u128| pixel_fetches_program(&[horizontal, vertical, last]);
    draw_band(
        &mut renderer,
        &mut bus,
        (0, half),
        &with(fetch | REGISTER_GRADIENTS),
    );
    draw_band(
        &mut renderer,
        &mut bus,
        (half, three_quarters),
        &pixel_fetches_program(&[fetch]),
    );
    draw_band(
        &mut renderer,
        &mut bus,
        (three_quarters, HEIGHT),
        &with(fetch | REGISTER_GRADIENTS | BIAS_MINUS_FOUR),
    );
    let pixels = target_pixels(&mut renderer);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let at = ((y * WIDTH + x) * 4) as usize;
            let pixel = &pixels[at..at + 4];
            let (base, coarse) = match y {
                y if y < half => (x.max(y) <= 1, x.max(y) >= 2),
                y if y < three_quarters => (true, false),
                _ => (x < 16, false),
            };
            if base {
                assert!(MIP_COLORS.iter().any(|c| pixel == c), "({x},{y}) {pixel:?}");
            } else if coarse {
                assert!(is_coarse(pixel), "({x},{y}) {pixel:?}");
            }
        }
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn get_computed_lod_returns_the_unclamped_lod_in_x() {
    // A texture of one level: the computed LOD is still the derivatives' (normalized
    // coordinates from the fragment position: 32 texels a pixel, LOD 5, read as 1.0), and 0
    // for unnormalized ones (a texel a pixel)
    let mut bus = patterned_mip_texture();
    bus.registers
        .set(frey_gpu::registers::SQ_PROGRAM_CNTL, PARAM_GEN);
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let lod = (sample(TEXTURE_SLOT) & !0x1F) | u128::from(FETCH_GET_COMPUTED_LOD) | 1 << 28;
    let half = HEIGHT / 2;
    draw_band(
        &mut renderer,
        &mut bus,
        (0, half),
        &pixel_fetches_program(&[lod]),
    );
    draw_band(
        &mut renderer,
        &mut bus,
        (half, HEIGHT),
        &pixel_fetches_program(&[lod | UNNORMALIZED]),
    );
    let pixels = target_pixels(&mut renderer);
    assert_region(&pixels, 0, half, [255, 0, 0, 255]);
    assert_region(&pixels, half, HEIGHT, [0, 0, 0, 255]);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn distance_vector_is_one_then_the_product_of_the_y_components() {
    // DSTv R1 = R0, R0 with the fragment position (whole pixels) in R0: X 1, Y y * y. With
    // one source negated Y is -y * y, 0 on the target; Y from either source alone would be
    // y on one of the two (1 from row 1 on)
    let mut bus = patterned_mip_texture();
    bus.registers
        .set(frey_gpu::registers::SQ_PROGRAM_CNTL, PARAM_GEN);
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    const VECTOR_OPCODE_SHIFT: u32 = 88;
    const NEGATE_SOURCE_1: u128 = 1 << (32 + 26);
    const NEGATE_SOURCE_2: u128 = 1 << (32 + 25);
    let distance =
        (export(0, 1) & !(1 << 15) & !(0x1F << VECTOR_OPCODE_SHIFT)) | 28 << VECTOR_OPCODE_SHIFT;
    let clause = (2u128 << 44) | (2 << 12) | 1;
    let program = |alu: u128| [words(clause), words(alu), words(export(1, 0))].concat();
    let quarter = HEIGHT / 4;
    let bands = [
        ((0, quarter), distance, true),
        ((quarter, 2 * quarter), distance | NEGATE_SOURCE_1, false),
        ((2 * quarter, HEIGHT), distance | NEGATE_SOURCE_2, false),
    ];
    for (rows, alu, _) in bands {
        draw_band(&mut renderer, &mut bus, rows, &program(alu));
    }
    let pixels = target_pixels(&mut renderer);
    for ((first, end), _, positive) in bands {
        for y in first..end {
            for x in 0..WIDTH {
                let at = ((y * WIDTH + x) * 4) as usize;
                let (red, green) = (pixels[at], pixels[at + 1]);
                assert_eq!(red, 255, "({x},{y})");
                let expected = if positive && y > 0 { 255 } else { 0 };
                assert_eq!(green, expected, "({x},{y})");
            }
        }
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn thirteenth_pixel_texture_survives_a_vertex_texture_fetch() {
    let mut bus = TextureBus::new([12, 34, 56, 255]);
    let expected = [203, 101, 51, 255];
    let last = 0x6000;
    bus.memory[last..last + 4].copy_from_slice(&expected);
    for slot in 2..=13 {
        for i in 0..6 {
            let word = bus
                .registers
                .get(reg::FETCH_CONSTANTS + TEXTURE_SLOT * 6 + i);
            bus.registers.set(reg::FETCH_CONSTANTS + slot * 6 + i, word);
        }
    }
    bus.registers.set(
        reg::FETCH_CONSTANTS + 13 * 6 + 1,
        last as u32 | FORMAT_8_8_8_8,
    );

    // Two EXEC clauses of six fetches, then EXEC_END with the last fetch and export.
    let six = (1u128 << 44) | (0x555 << 16) | (6 << 12);
    let end = (2u128 << 44) | (1 << 16) | (2 << 12) | 14;
    let mut pixel = Vec::from(words((six | 2) | ((six | 8) << 48)));
    pixel.extend(words(end));
    for constant in 1..=13 {
        pixel.extend(words(sample(constant)));
    }
    pixel.extend(words(export(1, 0)));
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    draw(&mut renderer, &mut bus, &vertex_sample(), &pixel);
    assert_region(&target_pixels(&mut renderer), 0, HEIGHT, expected);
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

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn fixed_function_alpha_test_is_applied_only_to_draws_that_enable_it() {
    let input = [31, 79, 157, 229];
    let mut bus = TextureBus::new(input);
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let pixel = pixel_sample();

    bus.registers.set(reg::RB_ALPHA_REF, 0.5f32.to_bits());
    let less = (1 << 5) | ALPHA_TEST_ENABLE | 1;
    bus.band(0, 4);
    bus.registers.set(reg::RB_COLORCONTROL, less);
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    // ALWAYS must also pass unordered comparisons when the tested module
    // serves a later draw with the fixed alpha test disabled.
    bus.registers.set(reg::RB_ALPHA_REF, f32::NAN.to_bits());
    bus.band(4, 8);
    bus.registers.set(reg::RB_COLORCONTROL, 1 << 5);
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    bus.band(8, 12);
    bus.registers
        .set(reg::RB_COLORCONTROL, less | ALPHA_FUNCTION_ALWAYS);
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    bus.band(12, HEIGHT);
    bus.registers.set(reg::RB_COLORCONTROL, less);
    draw(&mut renderer, &mut bus, &POSITION, &pixel);

    let pixels = target_pixels(&mut renderer);
    assert_region(&pixels, 0, 4, [0; 4]);
    assert_region(&pixels, 4, 12, input);
    assert_region(&pixels, 12, HEIGHT, [0; 4]);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn all_alpha_functions_match_ordered_comparisons() {
    let input = [31, 79, 157, 255];
    let pixel = pixel_sample();
    for (reference, relation) in [(2.0f32, 1), (1.0, 2), (0.5, 4), (f32::NAN, 0)] {
        let mut bus = TextureBus::new(input);
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        bus.registers.set(reg::RB_ALPHA_REF, reference.to_bits());
        for function in 0..8 {
            bus.band(function * 2, function * 2 + 2);
            bus.registers.set(
                reg::RB_COLORCONTROL,
                (1 << 5) | ALPHA_TEST_ENABLE | function,
            );
            draw(&mut renderer, &mut bus, &POSITION, &pixel);
        }
        let pixels = target_pixels(&mut renderer);
        for function in 0..8 {
            let passes = function == 7 || function & relation != 0;
            assert_region(
                &pixels,
                function * 2,
                function * 2 + 2,
                if passes { input } else { [0; 4] },
            );
        }
    }
}

/// A matching resolve copies every channel unchanged and the output can be sampled immediately.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn matching_colour_resolve_preserves_bytes_for_texture_reads() {
    let input = [31, 79, 157, 229];
    let pixels = colour_round_trip(input, 0, FORMAT_8_8_8_8);
    assert_region(&pixels, 0, HEIGHT, input);
}

/// Gamma target writes and gamma texture reads must agree through a raw resolve.
/// Quantization can move RGB by a code or two. Alpha stays linear throughout.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn gamma_resolve_round_trip_preserves_linear_colour() {
    let input = [64, 128, 192, 229];
    let pixels = colour_round_trip(input, GAMMA_RGB, FORMAT_8_8_8_8);
    // EDRAM backing images can be taller than the drawn rectangle.
    let drawn = &pixels[..(WIDTH * HEIGHT * 4) as usize];
    for texel in drawn.chunks_exact(4) {
        for channel in 0..3 {
            assert!(
                texel[channel].abs_diff(input[channel]) <= 2,
                "{texel:?} vs {input:?}"
            );
        }
        assert_eq!(texel[3], input[3]);
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn biased_resolve_decodes_rgb_and_preserves_alpha() {
    // SQ_TEX_SIGN_UNSIGNED_BIASED on RGB. Neutral displacement is near zero.
    let pixels = colour_round_trip([128, 192, 64, 229], 0b10_10_10, FORMAT_8_8_8_8);
    assert_region(&pixels, 0, HEIGHT, [1, 129, 0, 229]);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn biased_2101010_resolve_decodes_rgb_and_preserves_alpha() {
    // Thirds are exact in 8, 10 and 2 bits. Only the final UNORM target clips negative red.
    let pixels = colour_round_trip([85, 170, 255, 170], 0b10_10_10, FORMAT_2_10_10_10);
    assert_region(&pixels, 0, HEIGHT, [0, 85, 255, 170]);
}

fn colour_round_trip(input: [u8; 4], signs: u32, format: u32) -> Vec<u8> {
    let mut bus = TextureBus::new(input);
    if signs == GAMMA_RGB {
        bus.registers.set(
            reg::RB_COLOR_INFO,
            crate::xenos_formats::COLOR_8_8_8_8_GAMMA << 16,
        );
    }
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let pixel = pixel_sample();
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    for (register, value) in [
        (reg::RB_MODECONTROL, MODE_COPY),
        (reg::RB_COPY_CONTROL, 1 << 20),
        (reg::RB_COPY_DEST_BASE, RESOLVE_ADDRESS),
        (reg::RB_COPY_DEST_PITCH, WIDTH | (HEIGHT << 16)),
        (reg::RB_COPY_DEST_INFO, format << 7),
    ] {
        bus.registers.set(register, value);
    }
    draw(&mut renderer, &mut bus, &POSITION, &[]);
    if format == FORMAT_8_8_8_8 && env_once!("FREY_NO_COPY_IMAGE").is_none() {
        assert_eq!(renderer.transfer_copies, 1);
    }
    // Repeat a resolve to the existing image. One completed write publishes one version.
    let previous = renderer.resolved[&RESOLVE_ADDRESS].version;
    draw(&mut renderer, &mut bus, &POSITION, &[]);
    assert_eq!(renderer.resolved[&RESOLVE_ADDRESS].version, previous + 1);
    bus.registers.set(reg::RB_MODECONTROL, 4);
    bus.texture(RESOLVE_ADDRESS, format, [WIDTH, HEIGHT], 0, IDENTITY);
    bus.registers.set(reg::RB_COLOR_INFO, 0);
    if signs != 0 {
        let fetch = reg::FETCH_CONSTANTS + TEXTURE_SLOT * 6;
        let descriptor = bus.registers.get(fetch) | (signs << 2);
        bus.registers.set(fetch, descriptor);
    }
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    target_pixels(&mut renderer)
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

/// Regression for D24FS8 depth resolves sampled as FORMAT_8_8_8_8 and restored into EDRAM
/// depth/stencil through an aliased 8:8:8:8 colour target:
/// 1. Every byte of `(D24 << 8) | S8` is distinct and non-zero (`0xD8_96_3C_41`), so any
///    red/blue swap between `depth_color.frag` and `output_channels` fails immediately.
/// 2. Sampling the unswapped depth resolve with `SWIZZLE = ZYXW` (`D3DFMT_A8R8G8B8`, as in
///    Forza Horizon 2 motion-blur depth reconstruction and Far Cry 3 stencil passes) yields
///    `(D[15:8], D[7:0], S[7:0], D[23:16])`; `SWIZZLE = XYZW` (Fallout: New Vegas) yields
///    `(S[7:0], D[7:0], D[15:8], D[23:16])`; `RESOLVE_SWAP_RED_BLUE` inverts red and blue.
/// 3. Writing `(S[7:0], D[7:0], D[15:8], D[23:16])` into an EDRAM 8:8:8:8 target at a depth
///    buffer's base (and overwriting red alone via `RB_COLOR_MASK = 0x1`, as Far Cry 3's
///    half-resolution stencil pass does) restores exact E4M20 depth and stencil via
///    `edram_transfer`.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn resolved_depth_fetched_as_8888_applies_swizzle_and_restores_edram_depth_stencil() {
    // 160 = 2 × 80-pixel EDRAM tiles and 5 × 32-texel linear fetch pitch units.
    const TILE_WIDTH: u32 = 160;
    // The backing target can have extra rows. Only the scissored rectangle was drawn.
    const DRAWN_BYTES: usize = (TILE_WIDTH * HEIGHT * 4) as usize;
    const DEPTH_BASE: u32 = 64;
    const RESTORE_BASE: u32 = 128;
    const RESTORED_RESOLVE: u32 = 0xC000;
    const LIGHTING_TEXTURE: u32 = 0x5000;
    const DEPTH_WORD: u32 = 0xD896_3C41;
    const ZYXW: [u32; 4] = [2, 1, 0, 3];

    let set_linear_texture =
        |bus: &mut TextureBus, address: u32, size: [u32; 2], swizzle: [u32; 4]| {
            let pitch_units = (size[0].max(32) / 32) << 22;
            let descriptor = [
                pitch_units | FETCH_TYPE_TEXTURE,
                address | FORMAT_8_8_8_8,
                (size[0] - 1) | ((size[1] - 1) << 13),
                descriptor_word3(0, swizzle),
                0,
                1 << 9,
            ];
            for (index, value) in descriptor.into_iter().enumerate() {
                bus.registers.set(
                    reg::FETCH_CONSTANTS + TEXTURE_SLOT * 6 + index as u32,
                    value,
                );
            }
        };

    let mut bus = TextureBus::new([0; 4]);
    bus.memory.resize(0x20000, 0);
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let pixel = pixel_sample();

    bus.registers.set(reg::RB_SURFACE_INFO, TILE_WIDTH);
    bus.registers
        .set(reg::PA_SC_WINDOW_SCISSOR_BR, TILE_WIDTH | (HEIGHT << 16));
    for (out, value) in bus.memory[VERTEX_ADDRESS as usize..VERTEX_ADDRESS as usize + 24]
        .chunks_exact_mut(4)
        .zip([
            -0.5f32,
            -0.5,
            TILE_WIDTH as f32 - 0.5,
            -0.5,
            TILE_WIDTH as f32 - 0.5,
            HEIGHT as f32 - 0.5,
        ])
    {
        out.copy_from_slice(&value.to_be_bytes());
    }

    let area = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: TILE_WIDTH,
            height: HEIGHT,
        },
    };

    // Clear D24FS8 depth+stencil to 0xD896_3C41 and resolve unswapped to RESOLVE_ADDRESS.
    for (register, value) in [
        (reg::RB_COLOR_INFO, 0),
        (reg::RB_DEPTH_INFO, DEPTH_FLOAT | DEPTH_BASE),
        (reg::RB_DEPTH_CLEAR, DEPTH_WORD),
        (reg::RB_COPY_CONTROL, (1 << 20) | 4),
        (reg::RB_COPY_DEST_BASE, RESOLVE_ADDRESS),
        (reg::RB_COPY_DEST_PITCH, TILE_WIDTH | (HEIGHT << 16)),
        (reg::RB_COPY_DEST_INFO, 0x0000_4302),
    ] {
        bus.registers.set(register, value);
    }
    let depth_key = VulkanRenderer::depth_key_now(&mut bus, TILE_WIDTH, 1);
    renderer.depth_rows(depth_key, HEIGHT).unwrap();
    let color0 = renderer.color_target(&mut bus).unwrap();
    renderer
        .clear_rect(&mut bus, color0, area, false, true)
        .unwrap();
    renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();

    let read_color_base = |renderer: &mut VulkanRenderer, base: u32| -> Vec<u8> {
        renderer.finish().unwrap();
        let target = &renderer.targets[&TargetKey {
            base,
            pitch: TILE_WIDTH,
            format: 0,
            samples: 1,
            msaa: 0,
        }];
        renderer
            .context
            .read_image(&target.image, target.layout)
            .unwrap()
    };

    // 1. Unswapped depth resolve sampled with ZYXW (Forza Horizon 2 & Far Cry 3):
    //    (F.x, F.y, F.z, F.w) = (D[15:8], D[7:0], S[7:0], D[23:16]).
    bus.registers.set(reg::RB_DEPTHCONTROL, 0);
    set_linear_texture(&mut bus, RESOLVE_ADDRESS, [TILE_WIDTH, HEIGHT], ZYXW);
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    let zyxw_pixels = read_color_base(&mut renderer, 0);
    for chunk in zyxw_pixels[..DRAWN_BYTES].chunks_exact(4) {
        assert_eq!(chunk, &[0x96, 0x3C, 0x41, 0xD8]);
    }

    // 2. Unswapped depth resolve sampled with XYZW (or ZYXW + shader .zyxw export, as Far Cry 3
    //    writes into RESTORE_BASE to restore EDRAM depth and stencil):
    //    (F.x, F.y, F.z, F.w) = (S[7:0], D[7:0], D[15:8], D[23:16]).
    bus.registers.set(reg::RB_COLOR_INFO, RESTORE_BASE);
    set_linear_texture(&mut bus, RESOLVE_ADDRESS, [TILE_WIDTH, HEIGHT], IDENTITY);
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    let xyzw_pixels = read_color_base(&mut renderer, RESTORE_BASE);
    for chunk in xyzw_pixels[..DRAWN_BYTES].chunks_exact(4) {
        assert_eq!(chunk, &[0x41, 0x3C, 0x96, 0xD8]);
    }

    // 3. Overwrite stencil alone on the bottom half of RESTORE_BASE with 0x7E using
    //    RB_COLOR_MASK = 0x1 (red channel only, as Far Cry 3's stencil pass does).
    bus.write_physical(
        TEXTURE_ADDRESS,
        u32::from_be_bytes([0x7E, 0xAA, 0xBB, 0xCC]),
    );
    set_linear_texture(&mut bus, TEXTURE_ADDRESS, [1, 1], IDENTITY);
    bus.registers.set(reg::RB_COLOR_MASK, 0x1);
    bus.registers
        .set(reg::PA_SC_WINDOW_SCISSOR_TL, (HEIGHT / 2) << 16);
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    bus.registers.set(reg::RB_COLOR_MASK, 0xF);
    bus.registers.set(reg::PA_SC_WINDOW_SCISSOR_TL, 0);

    // Run a stencil-masked lighting draw (stencil == 0x7E) into base 0 using RESTORE_BASE as
    // depth/stencil, triggering the EDRAM colour -> depth+stencil load, then resolve RESTORE_BASE.
    bus.registers.set(reg::RB_COLOR_INFO, 0);
    bus.registers
        .set(reg::RB_DEPTH_INFO, DEPTH_FLOAT | RESTORE_BASE);
    bus.registers.set(reg::RB_COLOR_CLEAR, 0);
    let color0 = renderer.color_target(&mut bus).unwrap();
    renderer
        .clear_rect(&mut bus, color0, area, true, false)
        .unwrap();
    // TextureBus reports a constant range version. Use a separate texel so the
    // cached stencil source is still valid when the lighting draw binds its texture.
    bus.write_physical(LIGHTING_TEXTURE, u32::from_be_bytes([200, 100, 50, 255]));
    set_linear_texture(&mut bus, LIGHTING_TEXTURE, [1, 1], IDENTITY);
    bus.registers.set(
        reg::RB_DEPTHCONTROL,
        STENCIL_ENABLE | ((vk::CompareOp::EQUAL.as_raw() as u32) << 8),
    );
    bus.registers.set(reg::RB_STENCILREFMASK, 0xFF7E);
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    bus.registers.set(reg::RB_DEPTHCONTROL, 0);

    let lit_pixels = read_color_base(&mut renderer, 0);
    for y in 0..HEIGHT {
        let expected_lit = if y < HEIGHT / 2 {
            [0, 0, 0, 0]
        } else {
            [200, 100, 50, 255]
        };
        for x in 0..TILE_WIDTH {
            let at = ((y * TILE_WIDTH + x) * 4) as usize;
            assert_eq!(
                &lit_pixels[at..at + 4],
                &expected_lit,
                "stencil-masked lighting ({x}, {y})"
            );
        }
    }

    bus.registers.set(reg::RB_COPY_DEST_BASE, RESTORED_RESOLVE);
    renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
    renderer.finish().unwrap();

    let expected_depth = crate::depth_color::clear_depth(DEPTH_WORD, true);
    let restored_numeric = &renderer.resolved[&RESTORED_RESOLVE];
    let numeric_bytes = renderer
        .context
        .read_image(&restored_numeric.image, restored_numeric.layout)
        .unwrap();
    let restored_packed = &renderer.packed_depth[&RESTORED_RESOLVE];
    let packed_bytes = renderer
        .context
        .read_image(&restored_packed.image, restored_packed.layout)
        .unwrap();
    for y in 0..HEIGHT {
        let expected_stencil = if y < HEIGHT / 2 { 0x41 } else { 0x7E };
        for x in 0..TILE_WIDTH {
            let at = ((y * TILE_WIDTH + x) * 4) as usize;
            let got_depth = f32::from_le_bytes(numeric_bytes[at..at + 4].try_into().unwrap());
            assert_eq!(got_depth, expected_depth, "restored depth ({x}, {y})");
            assert_eq!(
                &packed_bytes[at..at + 4],
                &[expected_stencil, 0x3C, 0x96, 0xD8],
                "restored packed depth/stencil ({x}, {y})"
            );
        }
    }

    // 4. Depth resolve with RESOLVE_SWAP_RED_BLUE set sampled as ZYXW trades red and blue.
    bus.registers
        .set(reg::RB_DEPTH_INFO, DEPTH_FLOAT | DEPTH_BASE);
    bus.registers.set(reg::RB_COPY_DEST_BASE, RESOLVE_ADDRESS);
    bus.registers
        .set(reg::RB_COPY_DEST_INFO, RESOLVE_SWAP_RED_BLUE | 0x0000_4302);
    renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
    bus.registers.set(reg::RB_COLOR_INFO, 0);
    set_linear_texture(&mut bus, RESOLVE_ADDRESS, [TILE_WIDTH, HEIGHT], ZYXW);
    draw(&mut renderer, &mut bus, &POSITION, &pixel);
    let swapped_pixels = read_color_base(&mut renderer, 0);
    for chunk in swapped_pixels[..DRAWN_BYTES].chunks_exact(4) {
        assert_eq!(chunk, &[0x41, 0x3C, 0x96, 0xD8]);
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
        (
            "pixel-register-gradients",
            pixel_fetches_program(&[
                u128::from(FETCH_SET_GRADIENTS_HORIZONTAL),
                u128::from(FETCH_SET_GRADIENTS_VERTICAL),
                sample(TEXTURE_SLOT) | UNNORMALIZED | COMPUTED_LOD | REGISTER_GRADIENTS,
            ]),
            Stage::Pixel,
            0,
        ),
        (
            "pixel-computed-lod",
            pixel_fetches_program(&[
                (sample(TEXTURE_SLOT) & !0x1F) | u128::from(FETCH_GET_COMPUTED_LOD)
            ]),
            Stage::Pixel,
            0,
        ),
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
