// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Write-backs of resolve outputs into guest memory in the guest's texel format

use super::*;

/// A 1:5:5:5 texel as textures of the format are read (X in the low five bits, W the top bit)
fn read_1_5_5_5(bytes: [u8; 2]) -> [u8; 4] {
    let value = u16::from_le_bytes(bytes) as u32;
    let five = |shift: u32| (((value >> shift) & 31) * 255 / 31) as u8;
    [
        five(0),
        five(5),
        five(10),
        if value & 0x8000 != 0 { 255 } else { 0 },
    ]
}

#[test]
fn written_back_1_5_5_5_texels_read_back_as_written() {
    for texel in [
        [0, 0, 0, 0],
        [255, 255, 255, 255],
        [255, 0, 0, 255],
        [0, 132, 255, 0],
    ] {
        let mut out = [0u8; 2];
        pack_written_back_texel(crate::xenos_formats::FORMAT_1_5_5_5, false, &texel, &mut out);
        let back = read_1_5_5_5(out);
        for c in 0..4 {
            assert!(
                back[c].abs_diff(texel[c]) <= 4,
                "{texel:?} came back as {back:?}"
            );
        }
    }
}

#[test]
fn written_back_5_6_5_and_4_4_4_4_texels_put_x_in_the_low_bits() {
    use crate::xenos_formats::{FORMAT_4_4_4_4, FORMAT_5_6_5};
    let pack = |format, swap| {
        let mut out = [0u8; 2];
        pack_written_back_texel(format, swap, &[255, 0, 136, 17], &mut out);
        u16::from_le_bytes(out)
    };
    assert_eq!(pack(FORMAT_5_6_5, false), 31 | 17 << 11);
    assert_eq!(pack(FORMAT_5_6_5, true), 17 | 31 << 11);
    assert_eq!(pack(FORMAT_4_4_4_4, false), 15 | 8 << 8 | 1 << 12);
    assert_eq!(pack(FORMAT_4_4_4_4, true), 8 | 15 << 8 | 1 << 12);
}

#[test]
fn written_back_texels_take_the_guest_size_only() {
    let mut eight = [0u8; 1];
    pack_written_back_texel(crate::xenos_formats::FORMAT_1_5_5_5, false, &[200, 1, 2, 3], &mut eight);
    assert_eq!(eight, [200]);
    let mut wide = [0u8; 8];
    pack_written_back_texel(crate::xenos_formats::FORMAT_1_5_5_5, false, &[1, 2, 3, 4, 5, 6, 7, 8], &mut wide);
    assert_eq!(wide, [1, 2, 3, 4, 5, 6, 7, 8]);
}

#[derive(Default)]
struct ReadTrapBus {
    registers: frey_gpu::registers::Registers,
    writes: Vec<(u32, Vec<u8>)>,
    protected_pages: std::collections::BTreeSet<u32>,
    page_versions: std::collections::BTreeMap<u32, u32>,
}

impl ReadTrapBus {
    fn page_range(physical: u32, length: u32) -> std::ops::RangeInclusive<u32> {
        let first = physical >> 12;
        let last = physical.saturating_add(length.max(1) - 1) >> 12;
        first..=last
    }
}

impl GpuBus for ReadTrapBus {
    fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
        &mut self.registers
    }

    fn read_physical(&mut self, _physical: u32) -> u32 {
        0
    }

    fn read_bytes(&mut self, _physical: u32, out: &mut [u8]) {
        out.fill(0);
    }

    fn write_physical(&mut self, physical: u32, value: u32) {
        self.writes.push((physical, value.to_be_bytes().to_vec()));
    }

    fn write_bytes(&mut self, physical: u32, bytes: &[u8]) {
        if !bytes.is_empty() {
            for page in Self::page_range(physical, bytes.len() as u32) {
                *self.page_versions.entry(page).or_default() += 1;
            }
        }
        self.writes.push((physical, bytes.to_vec()));
    }

    fn range_version(&self, physical: u32, length: u32) -> Option<u32> {
        if length == 0 {
            return Some(0);
        }
        Some(
            Self::page_range(physical, length)
                .map(|page| self.page_versions.get(&page).copied().unwrap_or(0))
                .fold(0u32, u32::wrapping_add),
        )
    }

    fn protect_gpu_read(&mut self, physical: u32, length: u32) {
        if length == 0 {
            return;
        }
        for page in Self::page_range(physical, length) {
            self.protected_pages.insert(page);
        }
    }

    fn unprotect_gpu_read(&mut self, physical: u32, length: u32) {
        if length == 0 {
            return;
        }
        for page in Self::page_range(physical, length) {
            self.protected_pages.remove(&page);
        }
    }

    fn has_gpu_read(&self, physical: u32, length: u32) -> bool {
        if length == 0 {
            return false;
        }
        Self::page_range(physical, length).any(|page| self.protected_pages.contains(&page))
    }
}

fn insert_resolved_rgba(renderer: &mut VulkanRenderer, address: u32, width: u32, height: u32) {
    let image = renderer
        .context
        .output_image(
            width,
            height,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
        )
        .expect("output image");
    renderer.clear_new_image(image.image);
    renderer.resolved_writes += 1;
    let layout = Layout {
        base: address,
        pitch: width,
        height,
        texel_bytes: 4,
    };
    let mut resolved = Resolved::new(
        image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        renderer.resolved_writes,
        layout,
    );
    resolved.stale = Ranges::default();
    resolved.extent = [width, height];
    resolved.watched_bytes = width * height * 4;
    resolved.pending_readback.add(layout.line());
    resolved.writeback = Some(ResolveWriteback {
        width,
        height,
        info: 0,
        guest_bytes: 4,
    });
    renderer.resolved.insert(address, resolved);
}

/// The draw's vertices and constants are uploaded before its textures are looked up. A texture
/// over a resolve's output submits that upload buffer, so the draw must upload them again.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_draw_that_brings_its_texture_into_memory_is_prepared_again() {
    const OUTPUT: u32 = 0x06CB_B000;
    const OUTPUT_SIZE: u32 = 128;
    const TEXTURE: u32 = OUTPUT + 0x1000;
    const TEXTURE_SIZE: u32 = 32;
    // Constant 0 holds the rectangle's vertices
    const TEXTURE_CONSTANT: u32 = 1;

    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = ReadTrapBus {
        registers: super::coverage_tests::rectangle_bus(32, 16).registers,
        ..Default::default()
    };
    insert_resolved_rgba(&mut renderer, OUTPUT, OUTPUT_SIZE, OUTPUT_SIZE);
    bus.protect_gpu_read(OUTPUT, OUTPUT_SIZE * OUTPUT_SIZE * 4);

    let words = [
        FETCH_TYPE_TEXTURE,
        TEXTURE | FORMAT_8_8_8_8,
        (TEXTURE_SIZE - 1) | (TEXTURE_SIZE - 1) << 13,
        0,
        0,
        TEXTURE_DIMENSION_2D << 9,
    ];
    for (index, word) in words.into_iter().enumerate() {
        let register = reg::FETCH_CONSTANTS + 6 * TEXTURE_CONSTANT + index as u32;
        bus.registers.set(register, word);
    }

    let program = shader::tests::sample_program(&[(TEXTURE_CONSTANT, [3, 3, 3])]);
    let draw = super::coverage_tests::rectangle_draw(&program);
    renderer.draw(&mut bus, &draw).unwrap();

    assert!(!bus.has_gpu_read(TEXTURE, TEXTURE_SIZE * TEXTURE_SIZE * 4));
    assert_eq!(renderer.draws_restarted, 1);
    renderer.finish().unwrap();
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn on_demand_readback_materializes_any_size_and_promotes_cpu_target() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = ReadTrapBus::default();
    const CPU_ADDR: u32 = 0x06CB_B000;
    const GPU_ONLY_ADDR: u32 = 0x060D_7000;
    const EVICTED_ADDR: u32 = 0x0700_0000;

    // A large 128x128 resolve output and a small 32x32 GPU-only output stay on the GPU
    // with zero write-backs queued until the CPU traps on a page.
    insert_resolved_rgba(&mut renderer, CPU_ADDR, 128, 128);
    insert_resolved_rgba(&mut renderer, GPU_ONLY_ADDR, 32, 32);
    bus.protect_gpu_read(CPU_ADDR, 128 * 128 * 4);
    bus.protect_gpu_read(GPU_ONLY_ADDR, 32 * 32 * 4);
    assert!(renderer.writebacks_recorded.is_empty());
    assert!(!renderer.results_pending());

    // CPU reads a byte inside the 128x128 output -> traps into `materialize_gpu_read`.
    let submissions_before = renderer.submissions;
    renderer.materialize_gpu_read(&mut bus, CPU_ADDR + 0x123);
    assert!(renderer.submissions > submissions_before);
    assert_eq!(bus.writes.len(), 1);
    assert_eq!(bus.writes[0].0, CPU_ADDR);
    assert_eq!(bus.writes[0].1.len(), 128 * 128 * 4);
    assert!(!bus.has_gpu_read(CPU_ADDR, 128 * 128 * 4));
    assert!(renderer.cpu_read_targets.contains(&CPU_ADDR));
    // The untouched GPU-only output was NOT read back and keeps its read protection armed.
    assert!(bus.has_gpu_read(GPU_ONLY_ADDR, 32 * 32 * 4));
    assert!(!renderer.cpu_read_targets.contains(&GPU_ONLY_ADDR));

    // Subsequent read on already-materialized pages is a no-op.
    let submissions_after = renderer.submissions;
    renderer.materialize_gpu_read(&mut bus, CPU_ADDR);
    assert_eq!(renderer.submissions, submissions_after);
    assert_eq!(bus.writes.len(), 1);

    // Frame 1+ adaptive pipelined path: next resolve to a learned CPU target records an
    // async write-back and flushes; trapping before retirement waits only for that flight
    // without issuing a duplicate copy.
    renderer.resolved_writes += 1;
    let next_version = renderer.resolved_writes;
    let wb = renderer.resolved[&CPU_ADDR].writeback.unwrap();
    let output = renderer.resolved.get_mut(&CPU_ADDR).unwrap();
    output.version = next_version;
    output.pending_readback.add(output.memory.line());
    bus.protect_gpu_read(CPU_ADDR, 128 * 128 * 4);
    renderer
        .record_writeback_source(ReadbackSource::Live(CPU_ADDR), CPU_ADDR, wb)
        .expect("adaptive record");
    renderer.flush().expect("adaptive flush");
    assert!(renderer.results_pending());
    let submissions_in_flight = renderer.submissions;
    renderer.materialize_gpu_read(&mut bus, CPU_ADDR);
    assert_eq!(
        renderer.submissions, submissions_in_flight,
        "trapping on an already in-flight adaptive write-back must retire it without re-submitting"
    );
    assert_eq!(bus.writes.len(), 2);
    assert_eq!(bus.writes[1].0, CPU_ADDR);
    assert!(!bus.has_gpu_read(CPU_ADDR, 128 * 128 * 4));

    // Safety fallback: a protected page with no matching live/parked output still lifts
    // `PAGE_GPU_READ` so the guest CPU can never fault forever.
    bus.protect_gpu_read(EVICTED_ADDR, 4096);
    renderer.materialize_gpu_read(&mut bus, EVICTED_ADDR + 16);
    assert!(!bus.has_gpu_read(EVICTED_ADDR, 4096));
}

#[test]
fn writeback_refreshes_clean_overlapping_resolves_without_masking_cpu_overwrites() {
    let mut bus = ReadTrapBus::default();
    const CLEAN_SIBLING: u32 = 0x01F8_E000;
    const BAND: u32 = 0x020C_E000;
    const DIRTY_SIBLING: u32 = 0x0218_0000;
    const DISJOINT: u32 = 0x0300_0000;

    let mut resolve_memory = frey_gpu::fast_hash::FastMap::default();
    resolve_memory.insert(
        CLEAN_SIBLING,
        (0x0018_0000, bus.range_version(CLEAN_SIBLING, 0x0018_0000)),
    );
    resolve_memory.insert(BAND, (0x0014_0000, bus.range_version(BAND, 0x0014_0000)));
    resolve_memory.insert(
        DIRTY_SIBLING,
        (0x0010_0000, bus.range_version(DIRTY_SIBLING, 0x0010_0000)),
    );
    resolve_memory.insert(DISJOINT, (0x1000, bus.range_version(DISJOINT, 0x1000)));

    // Simulate a prior CPU write into DIRTY_SIBLING (outside CLEAN_SIBLING) before BAND materializes.
    bus.write_bytes(DIRTY_SIBLING + 0x4_0000, &[1, 2, 3, 4]);

    let clean = crate::renderer::writeback::clean_overlapping_resolves(
        &resolve_memory,
        &bus,
        BAND,
        0x0014_0000,
    );
    assert!(clean.contains(&BAND));
    assert!(
        clean.contains(&CLEAN_SIBLING),
        "clean overlapping resolve must have its watched version refreshed on GPU writeback"
    );
    assert!(
        !clean.contains(&DIRTY_SIBLING),
        "already CPU-dirtied overlapping resolve must not be refreshed"
    );
    assert!(!clean.contains(&DISJOINT));
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn async_readback_request_flushes_without_duplicate_submit_and_completes_on_idle() {
    use frey_gpu::renderer::Renderer;

    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = ReadTrapBus::default();
    const CPU_ADDR: u32 = 0x0637_3000;

    insert_resolved_rgba(&mut renderer, CPU_ADDR, 64, 32);
    bus.protect_gpu_read(CPU_ADDR, 64 * 32 * 4);

    // First async CPU read request records + flushes the copy and marks `CPU_ADDR` as a learned
    // CPU target; `idle` polls completion and lifts `PAGE_GPU_READ`.
    let before = renderer.submissions;
    // Model a pipeline that is still compiling. A bounded wait lets a blocking
    // implementation fail this test without deadlocking the recorder on drop.
    let (release, delayed) = std::sync::mpsc::channel();
    renderer.rec.commands(move |_, _| {
        let _ = delayed.recv_timeout(std::time::Duration::from_secs(2));
    });
    renderer.request_gpu_read(&mut bus, CPU_ADDR);
    assert!(renderer.submissions > before);
    assert!(renderer.cpu_read_targets.contains(&CPU_ADDR));
    renderer.idle(&mut bus);
    release.send(()).expect("idle waited for the recorder");
    assert!(renderer.results_pending());
    assert!(bus.has_gpu_read(CPU_ADDR, 64 * 32 * 4));
    assert!(bus.writes.is_empty());
    while bus.has_gpu_read(CPU_ADDR, 64 * 32 * 4) {
        renderer.idle(&mut bus);
    }
    assert_eq!(bus.writes.len(), 1);

    // Next frame's adaptive resolve flushes the copy ahead of time; an async CPU request while
    // it is in flight must not submit a duplicate copy, and `drain_overlapping_writebacks`
    // commits it before a subsequent resolve can overwrite the target.
    renderer.resolved_writes += 1;
    let next_version = renderer.resolved_writes;
    let wb = renderer.resolved[&CPU_ADDR].writeback.unwrap();
    let output = renderer.resolved.get_mut(&CPU_ADDR).unwrap();
    output.version = next_version;
    output.pending_readback.add(output.memory.line());
    bus.protect_gpu_read(CPU_ADDR, 64 * 32 * 4);
    renderer
        .record_writeback_source(ReadbackSource::Live(CPU_ADDR), CPU_ADDR, wb)
        .expect("adaptive record");
    renderer.flush().expect("adaptive flush");
    let submitted = renderer.submissions;
    renderer.request_gpu_read(&mut bus, CPU_ADDR);
    assert_eq!(renderer.submissions, submitted);
    renderer.drain_overlapping_writebacks(&mut bus, CPU_ADDR, 64 * 32 * 4);
    assert!(!bus.has_gpu_read(CPU_ADDR, 64 * 32 * 4));
    assert_eq!(bus.writes.len(), 2);
}

#[test]
fn rgba_writeback_matches_per_texel_swizzle_before_endian_conversion() {
    let mut memory = Vec::new();
    for (width, height) in [(1, 1), (37, 41), (64, 32), (1280, 720)] {
        let src: Vec<_> = (0..width * height * 4)
            .map(|i: u32| (i ^ (i >> 8) ^ (i >> 16)) as u8)
            .collect();
        for tiled in [true, false] {
            for swap in [false, true] {
                for endian in 0..4 {
                    let copy = Writeback {
                        buffer: Default::default(),
                        address: 0,
                        ranges: Ranges::default(),
                        width,
                        height,
                        tiled,
                        swap,
                        endian,
                        texel_bytes: 4,
                        guest_bytes: 4,
                        format: 6,
                    };
                    let end = copy.pack_into(&src, &mut memory);
                    let mut expected = vec![0; tiling::tiled_extent(width, height, 4) as usize];
                    let mut expected_end = 0;
                    for y in 0..height {
                        for x in 0..width {
                            let index = y * width + x;
                            let offset = if tiled {
                                tiling::tiled_offset(x, y, width, 4)
                            } else {
                                index
                            };
                            let at = offset as usize * 4;
                            let pixel = &mut expected[at..at + 4];
                            pixel.copy_from_slice(&src[index as usize * 4..][..4]);
                            if swap {
                                pixel.swap(0, 2);
                            }
                            expected_end = expected_end.max(at + 4);
                        }
                    }
                    frey_gpu::compressed::swap_endian(&mut expected[..expected_end], endian);
                    assert_eq!(end, expected_end);
                    assert!(
                        memory[..end] == expected[..end],
                        "{width}x{height}, tiled={tiled}, swap={swap}, endian={endian}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_single_cpu_fault_predicts_only_one_whole_resolve() {
    const ADDRESS: u32 = 0x0600_0000;
    const BYTES: u32 = 64 * 32 * 4;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = ReadTrapBus::default();
    insert_resolved_rgba(&mut renderer, ADDRESS, 64, 32);
    bus.protect_gpu_read(ADDRESS, BYTES);
    renderer.materialize_gpu_read(&mut bus, ADDRESS);
    assert_eq!(bus.writes.len(), 1);

    let publish = |renderer: &mut VulkanRenderer, bus: &mut ReadTrapBus, whole| {
        renderer.resolved_writes += 1;
        renderer.resolved.get_mut(&ADDRESS).unwrap().version = renderer.resolved_writes;
        renderer
            .publish_color_resolve(bus, ADDRESS, 0, (ADDRESS, ADDRESS + BYTES), whole)
            .unwrap();
    };

    let before = renderer.submissions;
    publish(&mut renderer, &mut bus, false);
    assert_eq!(renderer.submissions, before);
    publish(&mut renderer, &mut bus, true);
    assert_eq!(renderer.submissions, before + 1);
    renderer.drain_overlapping_writebacks(&mut bus, ADDRESS, BYTES);
    assert_eq!(bus.writes.len(), 2);

    // No further CPU request. Later versions stay protected until actually read.
    for _ in 0..3 {
        publish(&mut renderer, &mut bus, true);
        assert!(bus.has_gpu_read(ADDRESS, BYTES));
        assert_eq!(renderer.submissions, before + 1);
        assert!(!renderer.results_pending());
    }
    renderer.materialize_gpu_read(&mut bus, ADDRESS + BYTES - 1);
    assert_eq!(bus.writes.len(), 3);
    assert!(!bus.has_gpu_read(ADDRESS, BYTES));
    let output = &renderer.resolved[&ADDRESS];
    assert!(output.pending_readback.is_empty());
    assert!(renderer.cpu_read_targets.contains(&ADDRESS));
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_right_edge_tile_does_not_protect_or_overwrite_the_next_allocation() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = ReadTrapBus::default();
    // A 64-column strip at column 704 has the parent pitch, even when it
    // occupies its own Vulkan image. Its last tile ends at the parent's end.
    const BASE: u32 = 0x0400_0000;
    const NEXT: u32 = BASE + 768 * 768 * 4;
    let strip = Layout {
        base: BASE + 22 * 4096,
        pitch: 768,
        height: 768,
        texel_bytes: 4,
    };
    let end = strip.copied_watch_end([0, 0], [64, 768], true);
    assert_eq!(end, NEXT);
    insert_resolved_rgba(&mut renderer, strip.base, strip.pitch, strip.height);
    let output = renderer.resolved.get_mut(&strip.base).unwrap();
    output.watched_bytes = 0;
    output.pending_readback = Ranges::default();
    renderer
        .publish_color_resolve(&mut bus, strip.base, 0, (strip.base, end), true)
        .unwrap();
    assert!(bus.has_gpu_read(NEXT - 1, 1));
    assert!(!bus.has_gpu_read(NEXT, 1));
    renderer.materialize_gpu_read(&mut bus, NEXT - 1);
    assert_eq!(bus.writes.len(), 1);
    assert_eq!(bus.writes[0].0 + bus.writes[0].1.len() as u32, NEXT);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn tiled_updates_land_in_the_full_resolve_before_its_first_fetch() {
    let mut renderer = VulkanRenderer::new().unwrap();
    const BASE: u32 = 0x0400_0000;
    insert_resolved_rgba(&mut renderer, BASE, 768, 768);
    let format = vk::Format::R8G8B8A8_UNORM;
    let lookup = |renderer: &VulkanRenderer, cell, height| {
        renderer.resolve_band(&cell, 64, format, 768, height, (0, 0), true)
    };
    let cell = Layout {
        base: BASE + 22 * 4096 + 768 * 256 * 4,
        pitch: 768,
        height: 64,
        texel_bytes: 4,
    };
    assert_eq!(lookup(&renderer, cell, 512), Some((BASE, 704, 256)));
    assert_eq!(lookup(&renderer, cell, 64), None);
    renderer.resolved.get_mut(&BASE).unwrap().extent = [64, 64];
    assert_eq!(lookup(&renderer, cell, 512), None);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_cpu_read_does_not_wait_for_a_later_speculative_copy() {
    use frey_gpu::renderer::Renderer;

    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = ReadTrapBus::default();
    const A: u32 = 0x0100_0000;
    const B: u32 = 0x0200_0000;
    for addr in [A, B] {
        insert_resolved_rgba(&mut renderer, addr, 32, 32);
        bus.protect_gpu_read(addr, 4096);
    }
    // Hold both copies until the waiter has registered. Then make them both
    // eligible for a fence wait, independent of the host's scheduling.
    let (release, delayed) = std::sync::mpsc::channel();
    renderer.rec.commands(move |_, _| {
        let _ = delayed.recv_timeout(std::time::Duration::from_secs(5));
    });
    renderer.request_gpu_read(&mut bus, A);
    let output = &renderer.resolved[&B];
    renderer
        .record_writeback_source(ReadbackSource::Live(B), B, output.writeback.unwrap())
        .unwrap();
    renderer.flush().unwrap();
    release.send(()).unwrap();
    renderer.rec.wait_submitted(renderer.submissions - 1).unwrap();

    renderer.wait_pending_writebacks();
    renderer.write_back(&mut bus);
    assert!(!bus.has_gpu_read(A, 4096));
    assert!(bus.has_gpu_read(B, 4096));
    assert_eq!(bus.writes.len(), 1);
    renderer.drain_overlapping_writebacks(&mut bus, B, 4096);
    assert!(!bus.has_gpu_read(B, 4096));
    assert_eq!(bus.writes.len(), 2);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_new_band_does_not_restore_an_old_image_over_cpu_data() {
    const BASE: u32 = 0x0400_0000;
    const ROW: u32 = 512 * 4;
    const START: u32 = BASE + 128 * ROW;
    const END: u32 = START + 256 * ROW;
    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = ReadTrapBus::default();
    insert_resolved_rgba(&mut renderer, BASE, 512, 512);
    bus.protect_gpu_read(BASE, 512 * ROW);
    renderer.materialize_gpu_read(&mut bus, BASE);
    bus.writes.clear();

    // The title reuses both sides of the band for compressed textures.
    renderer.resolved_writes += 1;
    renderer.resolved.get_mut(&BASE).unwrap().version = renderer.resolved_writes;
    renderer
        .publish_color_resolve(&mut bus, BASE, 0, (START, END), false)
        .unwrap();
    renderer.materialize_gpu_read(&mut bus, START);
    let spans: Vec<_> = bus
        .writes
        .iter()
        .map(|(a, b)| (*a, *a + b.len() as u32))
        .collect();
    assert_eq!(spans, [(START, END)]);
    assert!(!bus.has_gpu_read(BASE, 512 * ROW));
}
