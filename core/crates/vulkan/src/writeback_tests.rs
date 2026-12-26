// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Write-backs of resolve outputs into guest memory in the guest's texel format

use super::writeback::ReadbackSource;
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
        pack_written_back_texel(
            crate::xenos_formats::FORMAT_1_5_5_5,
            false,
            &texel,
            &mut out,
        );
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
    pack_written_back_texel(
        crate::xenos_formats::FORMAT_1_5_5_5,
        false,
        &[200, 1, 2, 3],
        &mut eight,
    );
    assert_eq!(eight, [200]);
    let mut wide = [0u8; 8];
    pack_written_back_texel(
        crate::xenos_formats::FORMAT_1_5_5_5,
        false,
        &[1, 2, 3, 4, 5, 6, 7, 8],
        &mut wide,
    );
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

    fn read_physical(&mut self, physical: u32) -> u32 {
        self.writes
            .iter()
            .rev()
            .find_map(|(base, data)| {
                let offset = physical.checked_sub(*base)? as usize;
                let word = data.get(offset..offset + 4)?;
                Some(u32::from_be_bytes(word.try_into().unwrap()))
            })
            .unwrap_or(0)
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

    fn gpu_store_done(&mut self, physical: u32, length: u32, _: bool) {
        assert!(
            self.has_gpu_read(physical, length),
            "released before publication"
        );
        for page in Self::page_range(physical, length) {
            *self.page_versions.entry(page).or_default() += 1;
        }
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
    insert_resolved(renderer, address, width, height, vk::Format::R8G8B8A8_UNORM);
}

fn insert_resolved(
    renderer: &mut VulkanRenderer,
    address: u32,
    width: u32,
    height: u32,
    format: vk::Format,
) {
    let size = crate::context::texel_bytes(format);
    let image = renderer
        .context
        .output_image(
            width,
            height,
            format,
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
        texel_bytes: size,
    };
    let mut resolved = Resolved::new(
        image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        renderer.resolved_writes,
        layout,
    );
    resolved.stale = Ranges::default();
    resolved.extent = [width, height];
    resolved.watched_bytes = width * height * size;
    resolved.pending_readback.add(layout.line());
    resolved.writeback = Some(ResolveWriteback {
        width,
        height,
        info: 0,
        guest_bytes: size,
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
fn on_demand_readback_materializes_any_size() {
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
    // The untouched GPU-only output was NOT read back and keeps its read protection armed.
    assert!(bus.has_gpu_read(GPU_ONLY_ADDR, 32 * 32 * 4));

    // Subsequent read on already-materialized pages is a no-op.
    let submissions_after = renderer.submissions;
    renderer.materialize_gpu_read(&mut bus, CPU_ADDR);
    assert_eq!(renderer.submissions, submissions_after);
    assert_eq!(bus.writes.len(), 1);

    // A read of bytes whose copy is already on the GPU waits only for that flight,
    // without a second copy.
    renderer.resolved_writes += 1;
    let next_version = renderer.resolved_writes;
    let wb = renderer.resolved[&CPU_ADDR].writeback.unwrap();
    let output = renderer.resolved.get_mut(&CPU_ADDR).unwrap();
    output.version = next_version;
    output.pending_readback.add(output.memory.line());
    bus.protect_gpu_read(CPU_ADDR, 128 * 128 * 4);
    renderer
        .record_writeback_source(ReadbackSource::Live(CPU_ADDR), CPU_ADDR, wb)
        .expect("record");
    let ticket = renderer.submissions + 1;
    assert_eq!(renderer.work_recorded(), ticket);
    renderer.flush().expect("flush");
    assert_eq!(renderer.work_recorded(), ticket);
    assert!(renderer.results_pending());
    let submissions_in_flight = renderer.submissions;
    renderer.materialize_gpu_read(&mut bus, CPU_ADDR);
    assert_eq!(
        renderer.submissions, submissions_in_flight,
        "trapping on an already in-flight write-back must retire it without re-submitting"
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

    // The first request flushes the copy. Only completion can release the page.
    let before = renderer.submissions;
    // Model a pipeline that is still compiling. A bounded wait lets a blocking
    // implementation fail this test without deadlocking the recorder on drop.
    let (release, delayed) = std::sync::mpsc::channel();
    renderer.rec.commands(move |_, _| {
        let _ = delayed.recv_timeout(std::time::Duration::from_secs(2));
    });
    renderer.request_gpu_read(&mut bus, CPU_ADDR);
    assert!(renderer.submissions > before);
    renderer.idle(&mut bus);
    release.send(()).expect("idle waited for the recorder");
    assert!(renderer.results_pending());
    assert!(bus.has_gpu_read(CPU_ADDR, 64 * 32 * 4));
    assert!(bus.writes.is_empty());
    while bus.has_gpu_read(CPU_ADDR, 64 * 32 * 4) {
        renderer.idle(&mut bus);
    }
    assert_eq!(bus.writes.len(), 1);

    // The copy is on the GPU already; an async CPU request while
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
        .expect("record");
    renderer.flush().expect("flush");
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
                        staging: None,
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
fn only_a_read_copies_a_resolve_however_often_it_was_read_before() {
    const ADDRESS: u32 = 0x0600_0000;
    const BYTES: u32 = 64 * 32 * 4;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = ReadTrapBus::default();
    insert_resolved_rgba(&mut renderer, ADDRESS, 64, 32);
    for reads in 1..4 {
        let before = renderer.submissions;
        renderer.publish_resolve(&mut bus, ADDRESS, 0, (ADDRESS, ADDRESS + BYTES));
        assert_eq!(renderer.submissions, before);
        assert!(renderer.writebacks_recorded.is_empty());
        assert!(!renderer.results_pending());
        assert!(bus.has_gpu_read(ADDRESS, BYTES));
        renderer.materialize_gpu_read(&mut bus, ADDRESS + BYTES - 1);
        assert!(!bus.has_gpu_read(ADDRESS, BYTES));
        assert_eq!(bus.writes.len(), reads);
        assert!(renderer.resolved[&ADDRESS].pending_readback.is_empty());
    }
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
    renderer.publish_resolve(&mut bus, strip.base, 0, (strip.base, end));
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
fn a_cpu_read_does_not_wait_for_a_later_copy() {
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
    renderer
        .rec
        .wait_submitted(renderer.submissions - 1)
        .unwrap();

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
    renderer.publish_resolve(&mut bus, BASE, 0, (START, END));
    renderer.materialize_gpu_read(&mut bus, START);
    let spans: Vec<_> = bus
        .writes
        .iter()
        .map(|(a, b)| (*a, *a + b.len() as u32))
        .collect();
    assert_eq!(spans, [(START, END)]);
    assert!(!bus.has_gpu_read(BASE, 512 * ROW));
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn pm4_flushes_keep_outputs_resident_until_their_first_ram_consumer() {
    use frey_gpu::command_processor::{CommandProcessor, Progress};
    use frey_gpu::pm4::opcodes::*;
    use frey_gpu::registers::CP_RB_WPTR;

    const RING: u32 = 0x1000;
    const SOURCE: u32 = 0x2000;
    const OTHER: u32 = 0x4000;
    let mut bus = ReadTrapBus::default();
    let mut renderer = VulkanRenderer::new().unwrap();
    for base in [SOURCE, OTHER] {
        bus.write_physical(base, 0xDEAD_BEEF);
        insert_resolved_rgba(&mut renderer, base, 32, 32);
        bus.protect_gpu_read(base, 4096);
    }
    let mut cp = CommandProcessor::default();
    cp.renderer = Some(Box::new(renderer));
    cp.set_ring(RING, 64);
    let mut end = 0;
    let mut submit = |bus: &mut ReadTrapBus, opcode: u8, payload: &[u32]| {
        let header = TYPE3 << TYPE_SHIFT
            | (payload.len() as u32 - 1) << COUNT_SHIFT
            | u32::from(opcode) << OPCODE_SHIFT;
        for word in std::iter::once(header).chain(payload.iter().copied()) {
            bus.write_physical(RING + end * 4, word);
            end += 1;
        }
        bus.registers().set(CP_RB_WPTR, end);
        assert_eq!(cp.process(bus), Progress::Idle);
    };
    submit(&mut bus, EVENT_WRITE, &[TILE_FLUSH]);
    submit(&mut bus, EVENT_WRITE, &[CACHE_FLUSH]);
    assert!(bus.has_gpu_read(SOURCE, 4));
    submit(&mut bus, INVALIDATE_STATE, &[INVALIDATE_VERTEX_SHADER]);
    submit(&mut bus, IM_LOAD, &[SOURCE, 1]);
    assert!(!bus.has_gpu_read(SOURCE, 4));
    assert!(bus.has_gpu_read(OTHER, 4));

    bus.registers().set(0x4000, u32::MAX);
    submit(&mut bus, SET_SHADER_CONSTANTS, &[OTHER, 0, 1]);
    assert!(!bus.has_gpu_read(OTHER, 4));
    assert_eq!(bus.registers().get(0x4000), 0);
    assert_eq!(cp.vertex_shader.as_slice(), &[0]);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn depth_resolve_materializes_packed_depth_and_stencil_on_cpu_read() {
    const BASE: u32 = 0x4000;
    const SIDE: u32 = 32;
    const CLEAR: u32 = 0xE000_00A5;
    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = ReadTrapBus {
        registers: coverage_tests::rectangle_bus(SIDE, SIDE).registers,
        ..Default::default()
    };
    for (register, value) in [
        (reg::RB_DEPTH_INFO, DEPTH_FLOAT | 1),
        (reg::RB_DEPTH_CLEAR, CLEAR),
        (reg::RB_COPY_DEST_BASE, BASE),
        (reg::RB_COPY_DEST_PITCH, SIDE | (SIDE << 16)),
        (reg::RB_COPY_DEST_INFO, 2), // tiled, swap bytes within each word
    ] {
        bus.registers.set(register, value);
    }
    let target = renderer.color_target(&mut bus).unwrap();
    let area = vk::Rect2D::default().extent(vk::Extent2D {
        width: SIDE,
        height: SIDE,
    });
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
    assert!(bus.writes.is_empty());
    assert!(bus.has_gpu_read(BASE, 4));
    renderer.materialize_gpu_read(&mut bus, BASE);
    assert_eq!(bus.read_physical(BASE), CLEAR);
    assert_eq!(bus.read_physical(BASE + SIDE * SIDE * 4 - 4), CLEAR);
    assert!(!bus.has_gpu_read(BASE, 4));

    // Reusing the address for colour must not read the previous packed depth.
    renderer.park(BASE);
    insert_resolved_rgba(&mut renderer, BASE, SIDE, SIDE);
    bus.protect_gpu_read(BASE, SIDE * SIDE * 4);
    renderer.materialize_gpu_read(&mut bus, BASE);
    assert_eq!(bus.read_physical(BASE), 0);
}

/// Guest RAM of the size the renderer imports, all of it one page-aligned allocation
struct HostRam {
    allocation: std::sync::Arc<Allocation>,
}
struct Allocation(*mut u8);
// SAFETY: the retained owner only frees the allocation on final drop.
// Tests access the raw pointer exclusively outside GPU work.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl HostRam {
    const LAYOUT: std::alloc::Layout = match std::alloc::Layout::from_size_align(
        frey_gpu::bus::PHYSICAL_MASK as usize + 1,
        1 << 16,
    ) {
        Ok(layout) => layout,
        Err(_) => panic!("a valid layout"),
    };

    fn word(&self, address: u32) -> u32 {
        // SAFETY: inside the allocation; the GPU finished with it
        unsafe {
            u32::from_be(
                self.allocation
                    .0
                    .add(address as usize)
                    .cast::<u32>()
                    .read_volatile(),
            )
        }
    }
}

impl Default for HostRam {
    fn default() -> Self {
        // SAFETY: the layout has a size
        let ptr = unsafe { std::alloc::alloc_zeroed(Self::LAYOUT) };
        assert!(!ptr.is_null());
        Self {
            allocation: std::sync::Arc::new(Allocation(ptr)),
        }
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout
        unsafe { std::alloc::dealloc(self.0, HostRam::LAYOUT) };
    }
}

// SAFETY: Allocation owns the aligned range until the last reference drops.
unsafe impl frey_gpu::bus::GuestRam for HostRam {
    const BYTES: u64 = frey_gpu::bus::PHYSICAL_MASK as u64 + 1;

    unsafe fn from_dma_buf(_: std::fs::File, _: frey_gpu::bus::RamId) -> Option<Self> {
        None
    }

    fn host_memory(&mut self) -> Option<(*mut u8, frey_gpu::bus::HostBacking)> {
        Some((self.allocation.0, self.allocation.clone()))
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device and FREY_SHARED_RAM=1"]
fn shared_depth_reaches_ram_only_on_demand() {
    // In the second window of guest RAM, not at its start
    const BASE: u32 = 0x0500_4000;
    const SIDE: u32 = 32;
    const CLEAR: u32 = 0xE000_00A5;
    let mut renderer = VulkanRenderer::new().unwrap();
    let (ram, backing) = renderer.guest_memory::<HostRam>();
    assert!(
        renderer.guest_ram.is_some(),
        "run with FREY_SHARED_RAM=1: {backing}"
    );
    let mut bus = ReadTrapBus {
        registers: coverage_tests::rectangle_bus(SIDE, SIDE).registers,
        ..Default::default()
    };
    for (register, value) in [
        (reg::RB_DEPTH_INFO, DEPTH_FLOAT | 1),
        (reg::RB_DEPTH_CLEAR, CLEAR),
        (reg::RB_COPY_DEST_BASE, BASE),
        (reg::RB_COPY_DEST_PITCH, SIDE | (SIDE << 16)),
        (reg::RB_COPY_DEST_INFO, 2), // tiled, swap bytes within each word
    ] {
        bus.registers.set(register, value);
    }
    let target = renderer.color_target(&mut bus).unwrap();
    let area = vk::Rect2D::default().extent(vk::Extent2D {
        width: SIDE,
        height: SIDE,
    });
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
    renderer.finish_for("test").unwrap();
    assert!(bus.has_gpu_read(BASE, 4));
    assert_eq!(ram.word(BASE), 0);
    let (release, delayed) = std::sync::mpsc::channel();
    renderer.rec.commands(move |_, _| {
        let _ = delayed.recv_timeout(std::time::Duration::from_secs(2));
    });
    renderer.request_gpu_read(&mut bus, BASE);
    let submitted = renderer.submissions;
    renderer.request_gpu_read(&mut bus, BASE + 4);
    assert_eq!(renderer.submissions, submitted);
    assert!(bus.has_gpu_read(BASE, 4));
    assert_eq!(bus.range_version(BASE, 4), Some(0));
    release.send(()).unwrap();
    renderer.materialize_gpu_read(&mut bus, BASE);
    assert!(!bus.has_gpu_read(BASE, 4));
    assert!(bus.writes.is_empty());
    assert_eq!(bus.range_version(BASE, 4), Some(1));
    for word in 0..SIDE * SIDE {
        assert_eq!(ram.word(BASE + 4 * word), CLEAR, "word {word}");
    }
    assert_eq!(
        [ram.word(BASE - 4), ram.word(BASE + 4 * SIDE * SIDE)],
        [0, 0]
    );
    // A band at the same address must not replace the rest of the packed depth.
    renderer.park(BASE);
    insert_resolved_rgba(&mut renderer, BASE, SIDE, SIDE);
    let end = BASE + SIDE * SIDE * 4;
    renderer
        .resolved
        .get_mut(&BASE)
        .unwrap()
        .pending_readback
        .remove((BASE + 4, end));
    bus.protect_gpu_read(BASE, 4);
    renderer.materialize_gpu_read(&mut bus, BASE);
    assert_eq!(bus.writes, [(BASE, vec![0; 4])]);
    assert_eq!(ram.word(BASE + 4), CLEAR);
    drop(renderer);
}

/// Depth and stencil bits of an output are read after a resolve of another size took its place
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_replaced_depth_output_keeps_its_unread_bits() {
    const BASE: u32 = 0x4000;
    const SIDE: u32 = 32;
    const FIRST: u32 = 0xE000_00A5;
    const SECOND: u32 = 0xD000_005A;
    const HALF: u32 = SIDE * SIDE * 4;
    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = ReadTrapBus {
        registers: coverage_tests::rectangle_bus(SIDE, 2 * SIDE).registers,
        ..Default::default()
    };
    bus.registers.set(reg::RB_DEPTH_INFO, DEPTH_FLOAT | 1);
    bus.registers.set(reg::RB_COPY_DEST_BASE, BASE);
    bus.registers.set(reg::RB_COPY_DEST_INFO, 2); // tiled, swap bytes within each word
    let resolve = |renderer: &mut VulkanRenderer, bus: &mut ReadTrapBus, height, value| {
        bus.registers.set(reg::RB_DEPTH_CLEAR, value);
        bus.registers
            .set(reg::RB_COPY_DEST_PITCH, SIDE | (height << 16));
        let target = renderer.color_target(bus).unwrap();
        let area = vk::Rect2D::default().extent(vk::Extent2D {
            width: SIDE,
            height,
        });
        renderer.clear_rect(bus, target, area, false, true).unwrap();
        renderer.resolve_depth(bus, area, [0, 0]).unwrap();
    };
    // The first output reaches past the second, then comes back
    resolve(&mut renderer, &mut bus, 2 * SIDE, FIRST);
    resolve(&mut renderer, &mut bus, SIDE, SECOND);
    renderer.materialize_gpu_read(&mut bus, BASE + HALF);
    assert_eq!(bus.read_physical(BASE + HALF), FIRST);
    renderer.materialize_gpu_read(&mut bus, BASE);
    assert_eq!(bus.read_physical(BASE), SECOND);
    resolve(&mut renderer, &mut bus, 2 * SIDE, FIRST);
    resolve(&mut renderer, &mut bus, SIDE, SECOND);
    resolve(&mut renderer, &mut bus, 2 * SIDE, SECOND);
    renderer.materialize_gpu_read(&mut bus, BASE + HALF);
    assert_eq!(bus.read_physical(BASE), SECOND);
    assert_eq!(bus.read_physical(BASE + HALF), SECOND);
}

#[test]
#[ignore = "requires an available headless Vulkan device and FREY_SHARED_RAM=1"]
fn shared_tiled_tail_matches_staging_down_to_the_last_byte() {
    const BASE: u32 = 0x0800_0000;
    let mut renderer = VulkanRenderer::new().unwrap();
    let (ram, _) = renderer.guest_memory::<HostRam>();
    assert!(renderer.guest_stores.is_some());
    let mut bus = ReadTrapBus::default();
    let mut address = BASE;
    for (width, height, format) in [
        (32, 1, vk::Format::R16G16B16A16_SFLOAT),
        (64, 17, vk::Format::R16G16B16A16_SFLOAT),
        (64, 33, vk::Format::R8G8B8A8_UNORM),
        (64, 40, vk::Format::R8G8B8A8_UNORM),
        (64, 48, vk::Format::R8G8B8A8_UNORM),
        (64, 63, vk::Format::R8G8B8A8_UNORM),
    ] {
        let size = crate::context::texel_bytes(format);
        let bytes = frey_gpu::tiling::tiled_size(width, height, size);
        let layout = Layout {
            base: address,
            pitch: width,
            height,
            texel_bytes: size,
        };
        let end = layout.copied_watch_end([0, 0], [width, height], true);
        // SAFETY: disjoint ranges of our test allocation, not yet used by Vulkan.
        unsafe {
            ram.allocation
                .0
                .add(address as usize)
                .write_bytes(0xA5, bytes as usize)
        };
        insert_resolved(&mut renderer, address, width, height, format);
        renderer.publish_resolve(&mut bus, address, 0, (address, end));
        renderer.materialize_gpu_read(&mut bus, address);
        assert!(bus.writes.is_empty());
        // Obtain the CPU reference by requesting the same unchanged image again.
        let stores = renderer.guest_stores.take();
        renderer.publish_resolve(&mut bus, address, 0, (address, end));
        renderer.materialize_gpu_read(&mut bus, address);
        renderer.guest_stores = stores;
        let (base, mut expected) = bus.writes.pop().unwrap();
        assert_eq!(base, address);
        expected.resize(bytes as usize, 0xA5);
        // SAFETY: the synchronous request waited for the above range.
        let result = unsafe {
            std::slice::from_raw_parts(ram.allocation.0.add(address as usize), bytes as usize)
        };
        assert_eq!(
            result.iter().zip(&expected).position(|(a, b)| a != b),
            None,
            "{width}x{height} {format:?}"
        );
        address += bytes;
    }
    drop(renderer);
}

#[test]
#[ignore = "requires an available headless Vulkan device and FREY_SHARED_RAM=1"]
fn imported_buffer_retains_guest_allocation_until_destroyed() {
    let mut renderer = VulkanRenderer::new().unwrap();
    let (ram, _) = renderer.guest_memory::<HostRam>();
    let allocation = std::sync::Arc::downgrade(&ram.allocation);
    drop(ram);
    assert!(allocation.upgrade().is_some());
    drop(renderer);
    assert!(allocation.upgrade().is_none());
}

mod shared_reads {
    use super::*;
    use frey_gpu::bus::{DmaSource, PendingRead, RamId, WaitForRead};
    struct Read(Option<Vec<u8>>);
    impl PendingRead for Read {
        fn commit(self: Box<Self>, _: WaitForRead) -> DmaSource {
            match self.0 {
                Some(bytes) => DmaSource::Snapshot(bytes),
                None => DmaSource::Direct(Box::new(())),
            }
        }
    }
    struct Bus {
        registers: frey_gpu::registers::Registers,
        snapshot: bool,
        /// What the CPU sees of any address
        lent: Vec<u8>,
    }
    impl GpuBus for Bus {
        fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
            &mut self.registers
        }
        fn read_physical(&mut self, _: u32) -> u32 {
            panic!("unexpected CPU copy")
        }
        fn write_physical(&mut self, _: u32, _: u32) {
            unreachable!()
        }
        fn physical_bytes(&self, _: u32, length: usize) -> Option<&[u8]> {
            self.lent.get(..length)
        }
        fn try_dma_read(&self, _: &RamId, _: u32, length: u32) -> Option<Box<dyn PendingRead>> {
            Some(Box::new(Read(
                self.snapshot.then(|| vec![0xBC; length as usize]),
            )))
        }
    }
    #[test]
    #[ignore = "requires an available headless Vulkan device and FREY_SHARED_RAM=1"]
    fn native_levels_share_one_read_before_a_staged_sparse_tail() {
        const BASE: u32 = 0x1000_0000;
        const MIPS: u32 = 0x1100_0000;
        const DENSE: u32 = 32768 + 8192;
        struct Chain(Bus);
        impl GpuBus for Chain {
            fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
                self.0.registers()
            }
            fn read_physical(&mut self, _: u32) -> u32 {
                unreachable!()
            }
            fn write_physical(&mut self, _: u32, _: u32) {
                unreachable!()
            }
            fn read_bytes(&mut self, address: u32, out: &mut [u8]) {
                assert_eq!(address, MIPS + DENSE);
                out.fill(0x44);
            }
            fn try_dma_read(
                &self,
                id: &RamId,
                address: u32,
                n: u32,
            ) -> Option<Box<dyn PendingRead>> {
                if address == MIPS {
                    assert_eq!(n, DENSE);
                }
                self.0.try_dma_read(id, address, n)
            }
        }
        for snapshot in [false, true] {
            let mut renderer = VulkanRenderer::new().unwrap();
            let (ram, _) = renderer.guest_memory::<HostRam>();
            let mut bus = Chain(Bus {
                registers: Default::default(),
                snapshot,
                lent: Vec::new(),
            });
            // SAFETY: disjoint ranges of the test allocation before submission.
            unsafe {
                ram.allocation
                    .0
                    .add(BASE as usize)
                    .write_bytes(0x11, 131072);
                ram.allocation.0.add(MIPS as usize).write_bytes(0x22, 32768);
                ram.allocation
                    .0
                    .add(MIPS as usize + 32768)
                    .write_bytes(0x33, 8192);
            }
            let words = [
                FETCH_TYPE_TEXTURE | (1 << 31) | (16 << 22),
                BASE | frey_gpu::compressed::FORMAT_DXT1,
                511 | (511 << 13),
                0x688 << 1,
                3 << 6,
                MIPS | (TEXTURE_DIMENSION_2D << 9),
            ];
            renderer.texture_words(&mut bus, words).unwrap();
            renderer.finish().unwrap();
            let image = &renderer
                .textures
                .iter()
                .find(|(k, _)| k.0 == BASE)
                .unwrap()
                .1
                .image;
            assert_eq!(image.levels, 4);
            for (i, color) in [0x11, 0x22, 0x33, 0x44].into_iter().enumerate() {
                let actual = renderer
                    .context
                    .read_image_level(image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, i as u32)
                    .unwrap();
                let expected = if snapshot && i < 3 { 0xbc } else { color };
                assert_eq!(actual.len(), 131072 >> (2 * i));
                assert!(
                    actual.iter().all(|&b| b == expected),
                    "level {i}, snapshot {snapshot}"
                );
            }
            assert_eq!(
                (renderer.dma_direct, renderer.dma_snapshots),
                if snapshot { (0, 2) } else { (2, 0) }
            );
        }
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device and FREY_SHARED_RAM=1"]
    fn shared_linear_uploads_respect_pitch_and_pre_submit_writes() {
        let mut renderer = VulkanRenderer::new().unwrap();
        let (ram, _) = renderer.guest_memory::<HostRam>();
        assert!(renderer.guest_ram.is_some());
        let mut bus = Bus {
            registers: Default::default(),
            snapshot: false,
            lent: Vec::new(),
        };
        for (i, (format, size)) in [
            (frey_gpu::texture::FORMAT_8, 1usize),
            (FORMAT_16, 2),
            (FORMAT_8_8_8_8, 4),
            (FORMAT_16_16_16_16_FLOAT, 8),
            (FORMAT_32_32_32_32_FLOAT, 16),
        ]
        .into_iter()
        .enumerate()
        {
            let base = 0x200000 + (i as u32) * 4096;
            let words = [
                FETCH_TYPE_TEXTURE | (1 << 22),
                base | format,
                3 | (1 << 13),
                0,
                0,
                TEXTURE_DIMENSION_2D << 9,
            ];
            // SAFETY: two rows in a separate page before any GPU work on it.
            unsafe {
                let at = ram.allocation.0.add(base as usize);
                at.write_bytes(0x11, 4 * size);
                at.add(32 * size).write_bytes(0x22, 4 * size);
            }
            bus.snapshot = i == 2;
            renderer.texture_words(&mut bus, words).unwrap();
            renderer.finish().unwrap();
            let image = &renderer
                .textures
                .iter()
                .find(|(k, _)| k.0 == base)
                .unwrap()
                .1
                .image;
            let bytes = renderer
                .context
                .read_image(image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .unwrap();
            let expected = if bus.snapshot {
                vec![0xBC; 8 * size]
            } else {
                [vec![0x11; 4 * size], vec![0x22; 4 * size]].concat()
            };
            assert_eq!(bytes, expected, "format {format}");
        }
        let volume = [
            FETCH_TYPE_TEXTURE,
            0x300000 | FORMAT_8_8_8_8,
            31 | (31 << 11) | (7 << 22),
            0,
            0,
            TEXTURE_DIMENSION_3D << 9,
        ];
        renderer
            .texture_volume(&mut bus, 0x300000, &volume, &FetchConstant::decode(&volume))
            .unwrap();
        renderer.finish().unwrap();
        assert_eq!((renderer.dma_direct, renderer.dma_snapshots), (5, 1));
        drop(renderer);
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device and FREY_SHARED_RAM=1"]
    fn shared_vertices_match_cpu_endian_and_snapshots() {
        let mut renderer = VulkanRenderer::new().unwrap();
        let (ram, _) = renderer.guest_memory::<HostRam>();
        let base = 0x1000_1000;
        let input: Vec<u8> = (0..1036).map(|i| i as u8).collect();
        // SAFETY: this test owns the range and has not submitted any work yet.
        unsafe {
            ram.allocation
                .0
                .add(base as usize)
                .copy_from_nonoverlapping(input.as_ptr(), input.len());
        }
        let mut bus = Bus {
            registers: Default::default(),
            snapshot: false,
            lent: Vec::new(),
        };
        let mut expected = Vec::new();
        for endian in [0, 1, 2, 3, 2] {
            let start = expected.len();
            bus.snapshot = start == 1036;
            renderer
                .shared_vertices(&bus, base, endian, 259, start as u32)
                .unwrap();
            expected.resize(start + 259, 0xBCBCBCBC);
            if !bus.snapshot {
                crate::guest_data::copy_swapped_words(&input, &mut expected[start..], endian);
            }
        }
        renderer.finish().unwrap();
        // SAFETY: finish retired every write to this mapped cache range.
        let actual = unsafe {
            std::slice::from_raw_parts(
                renderer.vertex_cache_buffer.mapped.unwrap().cast::<u32>(),
                expected.len(),
            )
        };
        assert_eq!(actual, expected);
        assert_eq!((renderer.dma_direct, renderer.dma_snapshots), (4, 1));
        drop(renderer);
        drop(ram);
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device and FREY_SHARED_RAM=1"]
    fn shared_tiled_matches_staged() {
        let mut renderer = VulkanRenderer::new().unwrap();
        let (ram, _) = renderer.guest_memory::<HostRam>();
        let mut bus = Bus {
            registers: Default::default(),
            snapshot: false,
            lent: Vec::new(),
        };
        let mut staged = frey_gpu::replay::ReplayBus::default();
        let input: Vec<u8> = (0..16384).map(|i| (i * 37 + i / 11) as u8).collect();
        for (i, format) in [
            FORMAT_8_8_8_8,
            FORMAT_16_16_16_16_FLOAT,
            FORMAT_32_32_32_32_FLOAT,
            frey_gpu::compressed::FORMAT_DXT1,
        ]
        .into_iter()
        .enumerate()
        {
            let base = 0x1000_0000 + i as u32 * 0x10000;
            let size = if i == 3 { 128 } else { 32 };
            // SAFETY: a separate unused range for each format.
            unsafe {
                ram.allocation
                    .0
                    .add(base as usize)
                    .copy_from_nonoverlapping(input.as_ptr(), input.len());
            }
            staged.write_bytes(base + 0x8000, &input);
            let mut read = |bus: &mut dyn GpuBus, address| {
                let words = [
                    FETCH_TYPE_TEXTURE | (1 << 31) | ((size / 32) << 22),
                    address | format | (2 << 6),
                    size - 1 | ((size - 1) << 13),
                    0x688 << 1,
                    0,
                    TEXTURE_DIMENSION_2D << 9,
                ];
                renderer.texture_words(bus, words).unwrap();
                renderer.finish().unwrap();
                let image = &renderer
                    .textures
                    .iter()
                    .find(|(k, _)| k.0 == address)
                    .unwrap()
                    .1
                    .image;
                renderer
                    .context
                    .read_image(image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .unwrap()
            };
            let direct = read(&mut bus, base);
            let reference = read(&mut staged, base + 0x8000);
            assert_eq!(direct.len(), reference.len());
            assert_eq!(
                direct.iter().zip(&reference).position(|(a, b)| a != b),
                None,
                "format {format}"
            );
            assert_eq!(renderer.dma_direct, i as u64 + 1);
        }
        drop(renderer);
        drop(ram);
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device and FREY_SHARED_RAM=1"]
    fn an_unwritten_texture_read_in_place_is_named_in_the_report() {
        const SIDE: u32 = 128;
        const BYTES: usize = 0x4000;
        let mut renderer = VulkanRenderer::new().unwrap();
        let (ram, _) = renderer.guest_memory::<HostRam>();
        let mut bus = Bus {
            registers: Default::default(),
            snapshot: false,
            lent: vec![0; BYTES],
        };
        let mut notes = |address: u32, bus: &mut Bus| {
            let words = [
                FETCH_TYPE_TEXTURE | (1 << 31) | ((SIDE / 32) << 22),
                address | frey_gpu::compressed::FORMAT_DXT1 | (2 << 6),
                SIDE - 1 | ((SIDE - 1) << 13),
                0x688 << 1,
                0,
                TEXTURE_DIMENSION_2D << 9,
            ];
            renderer.texture_words(bus, words).unwrap();
            renderer.finish().unwrap();
            let zero = |note: &&String| note.contains("base level") && note.contains("all zero");
            (
                renderer.dma_direct,
                renderer.ignored_fetch.keys().filter(zero).count(),
            )
        };
        assert_eq!(notes(0x1000_0000, &mut bus), (1, 1));
        *bus.lent.last_mut().unwrap() = 1;
        bus.lent[0] = 1;
        assert_eq!(notes(0x1001_0000, &mut bus), (2, 1));
        drop(renderer);
        drop(ram);
    }
}
