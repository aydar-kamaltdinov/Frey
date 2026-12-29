// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Write-backs of resolve outputs into guest memory in the guest's texel format

use super::writeback::{publish_writeback, ReadbackSource};
use super::*;

#[path = "sparse_upload_tests.rs"]
mod sparse_upload_tests;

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
    pending_cpu_store: bool,
    registers: frey_gpu::registers::Registers,
    writes: Vec<(u32, Vec<u8>)>,
    protected_pages: std::collections::BTreeSet<u32>,
    discarded: Vec<(u32, u32)>,
    page_versions: std::collections::BTreeMap<u32, u32>,
    version_queries: std::cell::Cell<usize>,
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

    fn can_store_resolve(&self, _: u32, _: u32) -> bool {
        !self.pending_cpu_store
    }

    fn gpu_epoch(&self) -> Option<u64> {
        Some(self.writes.len() as u64)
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
        self.version_queries.set(self.version_queries.get() + 1);
        if length == 0 {
            return Some(0);
        }
        Some(
            Self::page_range(physical, length)
                .map(|page| self.page_versions.get(&page).copied().unwrap_or(0))
                .fold(0u32, u32::wrapping_add),
        )
    }

    fn protect_gpu_read(&mut self, physical: u32, length: u32) -> Vec<(u32, u32)> {
        if length == 0 {
            return Vec::new();
        }
        for page in Self::page_range(physical, length) {
            self.protected_pages.insert(page);
        }
        std::mem::take(&mut self.discarded)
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

#[test]
fn readback_lead_only_counts_flushes_of_the_published_version() {
    let published = super::writeback::Publication::new(7, 11);
    let request = std::time::Instant::now();
    let (elapsed, flushes) = published.lead(7, request, 11).unwrap();
    assert_eq!(flushes, 0);
    assert_eq!(published.lead(7, request, 14), Some((elapsed, 3)));
    assert_eq!(published.lead(8, request, 14), None);
    assert_eq!(published.lead(7, request, 10), None);
}

#[test]
fn readback_latency_counts_a_coalesced_page_once_under_its_first_source() {
    use super::writeback::ReadSource;
    let mut bus = ReadTrapBus::default();
    let mut reads = CpuReads::default();
    bus.protect_gpu_read(0x1000, 4096);
    reads.asked(0x1000, ReadSource::Queued);
    reads.asked(0x1000, ReadSource::Immediate);
    reads.asked(0x2000, ReadSource::Immediate);
    reads.answered(&bus);
    assert!(reads.report().contains("queued 0 pages"));
    bus.unprotect_gpu_read(0x1000, 4096);
    reads.answered(&bus);
    let report = reads.report();
    assert!(report.contains("queued 1 pages"));
    assert!(report.contains("synchronous 1 pages"));
    assert!(report.contains("1 coalesced"));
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
        area: vk::Rect2D::default().extent(vk::Extent2D { width, height }),
        info: 0,
        guest_bytes: size,
    });
    renderer.resolved.insert(address, resolved);
}

impl VulkanRenderer {
    fn publish_resolve(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        info: u32,
        written: impl Into<Ranges>,
    ) {
        let image = &self.resolved[&address].image;
        let area = vk::Rect2D::default().extent(vk::Extent2D {
            width: image.width,
            height: image.height,
        });
        self.publish_resolve_rect(bus, address, info, area, written);
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn dma_indices_see_a_resolve_before_the_first_cpu_read() {
    const INDICES: u32 = 0x2000;
    const OTHER: u32 = 0x4000;
    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = ReadTrapBus {
        registers: super::coverage_tests::rectangle_bus(32, 16).registers,
        ..Default::default()
    };
    // RAM still contains the old triangle. The new image contains only zeros.
    insert_resolved_rgba(&mut renderer, OTHER, 32, 32);
    bus.protect_gpu_read(OTHER, 4096);
    let pixel = super::coverage_tests::constant_color_program();
    for (base, warm) in [(INDICES, false), (INDICES + 4096, true)] {
        let draw = Draw {
            opcode: frey_gpu::pm4::opcodes::DRAW_INDX,
            initiator: (3 << 16) | (SOURCE_DMA << 6) | primitive::TRIANGLE_LIST,
            payload: &[base, 3],
            ..super::coverage_tests::rectangle_draw(&pixel)
        };
        bus.write_bytes(base, &[0, 0, 1, 0, 2, 0, 0, 0]);
        if warm {
            renderer.draw(&mut bus, &draw).unwrap();
            assert_eq!(renderer.index_list, [0, 1, 2]);
        }
        insert_resolved_rgba(&mut renderer, base, 32, 32);
        bus.protect_gpu_read(base, 4096);
        renderer.draw(&mut bus, &draw).unwrap();
        assert_eq!(renderer.index_list, [0, 0, 0], "warm={warm}");
        assert_eq!(bus.read_physical(base), 0);
        let reused = renderer.index_cache.reused;
        renderer.draw(&mut bus, &draw).unwrap();
        assert_eq!(renderer.index_cache.reused, reused + 1);
    }
    assert!(bus.has_gpu_read(OTHER, 4096));
    renderer.finish().unwrap();
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn copy_rectangle_reads_its_first_vertex_from_an_earlier_resolve() {
    const IMAGE: u32 = 0x1000;
    const FIRST: u32 = IMAGE + 4096 - 8;
    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = ReadTrapBus {
        registers: super::coverage_tests::rectangle_bus(32, 16).registers,
        ..Default::default()
    };
    bus.registers.set(reg::RB_MODECONTROL, MODE_COPY);
    bus.registers.set(reg::FETCH_CONSTANTS, FIRST | 3);
    // The resolve replaces the invalid corner with (0, 0). The two other
    // vertices live on the next page and are already readable.
    bus.write_physical(FIRST, f32::NAN.to_bits());
    for (i, value) in [32_f32, 0., 32., 16.].into_iter().enumerate() {
        bus.write_physical(FIRST + 8 + i as u32 * 4, value.to_bits());
    }
    insert_resolved_rgba(&mut renderer, IMAGE, 32, 32);
    bus.protect_gpu_read(IMAGE, 4096);
    let draw = super::coverage_tests::rectangle_draw(&[]);
    renderer.draw(&mut bus, &draw).unwrap();
    assert_eq!(bus.read_physical(FIRST), 0);
    renderer.finish().unwrap();
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_large_vertex_binding_leaves_an_unused_resolve_in_place() {
    const OTHER: u32 = 0x2000;
    const VERTICES: u32 = OTHER - 6 * 4;
    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = ReadTrapBus {
        registers: super::coverage_tests::rectangle_bus(32, 16).registers,
        ..Default::default()
    };
    bus.registers.set(reg::FETCH_CONSTANTS, VERTICES | 3);
    bus.registers
        .set(reg::FETCH_CONSTANTS + 1, (0xFF_FFFF << 2) | 2);
    insert_resolved_rgba(&mut renderer, OTHER, 32, 32);
    bus.protect_gpu_read(OTHER, 4096);
    let pixel = super::coverage_tests::constant_color_program();
    let draw = Draw {
        initiator: (3 << 16) | (SOURCE_AUTO << 6) | primitive::TRIANGLE_LIST,
        ..super::coverage_tests::rectangle_draw(&pixel)
    };
    // The triangle uses six words. The cache would round the copy to eight.
    for _ in 0..2 {
        renderer.draw(&mut bus, &draw).unwrap();
    }
    let key = vertex_cache::VertexBufferKey {
        address: VERTICES,
        endian: 2,
    };
    assert_eq!(renderer.vertex_cache.entry_mut(key).unwrap().words, 6);
    assert!(bus.has_gpu_read(OTHER, 4096));
    renderer.finish().unwrap();
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_resolve_replaces_cached_vertex_words_before_the_next_draw() {
    const VERTICES: u32 = 0x1000;
    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = ReadTrapBus {
        registers: super::coverage_tests::rectangle_bus(32, 16).registers,
        ..Default::default()
    };
    bus.write_bytes(VERTICES, &1_f32.to_be_bytes());
    let pixel = super::coverage_tests::constant_color_program();
    let draw = Draw {
        initiator: (3 << 16) | (SOURCE_AUTO << 6) | primitive::TRIANGLE_LIST,
        ..super::coverage_tests::rectangle_draw(&pixel)
    };
    // Small streams use the persistent cache on their second use.
    for _ in 0..2 {
        renderer.draw(&mut bus, &draw).unwrap();
    }
    let key = vertex_cache::VertexBufferKey {
        address: VERTICES,
        endian: 2,
    };
    let before = renderer.vertex_cache.entry_mut(key).unwrap().version;
    insert_resolved_rgba(&mut renderer, VERTICES, 32, 32);
    bus.protect_gpu_read(VERTICES, 4096);
    renderer.draw(&mut bus, &draw).unwrap();
    assert_eq!(bus.read_physical(VERTICES), 0);
    let after = renderer.vertex_cache.entry_mut(key).unwrap().version;
    assert_ne!(before, after);
    assert_eq!(Some(after), bus.range_version(VERTICES, 24));
    renderer.finish().unwrap();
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
        .record_writeback_source(&bus, ReadbackSource::Live(CPU_ADDR), CPU_ADDR, wb)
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
fn versioned_writeback_leaves_the_store_dirty_for_an_independent_reader() {
    const ADDRESS: u32 = 0x4000;
    const BYTES: u32 = 4096;
    let mut bus = frey_gpu::replay::ReplayBus::default();
    bus.write_bytes(ADDRESS, &[1]);
    let mut resolves = frey_gpu::fast_hash::FastMap::default();
    resolves.insert(ADDRESS, (BYTES, bus.range_version(ADDRESS, BYTES)));
    assert!(bus.take_dirty(ADDRESS, BYTES));
    assert!(!bus.take_dirty(ADDRESS, BYTES));

    publish_writeback(
        &mut resolves,
        &mut bus,
        (ADDRESS, ADDRESS + BYTES),
        Some((ADDRESS, 1)),
        |bus| {
            bus.write_bytes(ADDRESS, &[2]);
        },
    );
    assert_eq!(resolves[&ADDRESS].1, bus.range_version(ADDRESS, BYTES));
    assert!(bus.take_dirty(ADDRESS, BYTES));
    assert!(!bus.take_dirty(ADDRESS, BYTES));
}

#[test]
fn writeback_does_not_hide_a_cpu_store_on_a_neighbouring_page_during_publication() {
    const PAGE: u32 = super::writeback::PAGE_SIZE;
    const BASE: u32 = 0x4000;
    const BYTES: u32 = 2 * PAGE;
    for (gpu, cpu) in [(BASE, BASE + PAGE), (BASE + PAGE, BASE)] {
        let mut bus = ReadTrapBus::default();
        let mut resolves = frey_gpu::fast_hash::FastMap::default();
        // Both pages already contribute to the saved version.
        bus.write_bytes(BASE + PAGE - 1, &[1, 2]);
        resolves.insert(BASE, (BYTES, bus.range_version(BASE, BYTES)));
        bus.protect_gpu_read(gpu, PAGE);
        assert!(bus.claim_gpu_writeback(gpu, PAGE));

        publish_writeback(
            &mut resolves,
            &mut bus,
            (gpu, gpu + PAGE),
            Some((gpu, PAGE)),
            |bus| {
                // The CPU can change the unclaimed page after the version check.
                bus.write_bytes(cpu, &[3]);
                bus.gpu_store_done(gpu, PAGE, true);
            },
        );
        assert_eq!(resolves[&BASE].1, Some(3));
        assert_ne!(resolves[&BASE].1, bus.range_version(BASE, BYTES));
    }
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

    let length = resolve_memory[&BAND].0;
    bus.protect_gpu_read(BAND, length);
    assert!(bus.claim_gpu_writeback(BAND, length));
    publish_writeback(
        &mut resolve_memory,
        &mut bus,
        (BAND, BAND + length),
        Some((BAND, length)),
        |bus| {
            bus.gpu_store_done(BAND, length, true);
        },
    );
    let clean = |address| {
        let (bytes, version) = resolve_memory[&address];
        version == bus.range_version(address, bytes)
    };
    assert!(clean(BAND));
    assert!(
        clean(CLEAN_SIBLING),
        "clean overlapping resolve must stay clean"
    );
    assert!(
        !clean(DIRTY_SIBLING),
        "an earlier CPU write must still invalidate its resolve"
    );
    assert_eq!(resolve_memory[&DISJOINT].1, Some(0));
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn failed_sample_submission_without_a_fence_stops_polling() {
    use frey_gpu::renderer::Renderer;
    assert_eq!(occlusion_results(), OcclusionResults::Exact);
    check_failed_result_submission(|renderer, bus| {
        assert!(renderer.sample_count(bus, 0x2000));
    });
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn failed_export_submission_without_a_fence_stops_polling() {
    check_failed_result_submission(|renderer, _| {
        let offset = renderer.reserve(32).unwrap();
        renderer.slot.upload.write(offset, &[0; 32]);
        renderer.exports_pending.push(memexport::Pending::unknown(
            renderer.submissions,
            offset,
            32,
        ));
    });
}

fn check_failed_result_submission(record: impl Fn(&mut VulkanRenderer, &mut ReadTrapBus)) {
    use frey_gpu::renderer::Renderer;
    for at_frame_end in [true, false] {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = ReadTrapBus::default();
        let (send, failure) = std::sync::mpsc::channel();
        renderer.on_failure(Box::new(move |reason| send.send(reason).unwrap()));
        record(&mut renderer, &mut bus);
        assert!(renderer.results_pending());
        renderer.pool_resetter.inject_failure();
        if at_frame_end {
            renderer.frame_end(&mut bus, 0);
        } else {
            renderer.idle(&mut bus);
        }
        assert!(!renderer.results_pending(), "at_frame_end={at_frame_end}");
        assert!(failure
            .try_recv()
            .unwrap()
            .contains("injected pool reset failure"));
        let lines = renderer.log.len();
        renderer.idle(&mut bus);
        assert_eq!(renderer.log.len(), lines);
        assert_eq!(renderer.flush_sites.values().sum::<u64>(), 1);
        assert!(failure.try_recv().is_err());
        assert!(bus.writes.is_empty());
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn failed_draw_copy_readback_keeps_guest_memory_intact() {
    use crate::memory_copy::MemoryCopy;
    let copy = MemoryCopy {
        source: 0x2000,
        destination: 0x4000,
        bytes: 64,
    };
    for address in [copy.source, copy.destination] {
        let mut renderer = VulkanRenderer::new().unwrap();
        let mut bus = ReadTrapBus::default();
        insert_resolved_rgba(&mut renderer, address, 32, 32);
        bus.protect_gpu_read(address, 4096);
        renderer.pool_resetter.inject_failure();
        let result = renderer.perform_draw_copy(&mut bus, copy);
        assert!(renderer.rec.failed());
        assert!(bus.has_gpu_read(address, 4096));
        assert!(
            bus.writes.is_empty(),
            "copied after readback failed at {address:#x}"
        );
        assert!(result.is_err());
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn failed_readback_submission_keeps_sync_pages_protected() {
    check_failed_readback_submission(true);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn failed_readback_submission_keeps_async_pages_protected() {
    check_failed_readback_submission(false);
}

fn check_failed_readback_submission(wait: bool) {
    use frey_gpu::renderer::Renderer;
    const ADDRESS: u32 = 0x0637_3000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = ReadTrapBus::default();
    insert_resolved_rgba(&mut renderer, ADDRESS, 32, 32);
    bus.protect_gpu_read(ADDRESS, 4096);
    let (send, failure) = std::sync::mpsc::channel();
    renderer.on_failure(Box::new(move |reason| send.send(reason).unwrap()));
    // Slot preparation fails after recording the copy but before queuing it.
    renderer.pool_resetter.inject_failure();
    if wait {
        renderer.materialize_gpu_read(&mut bus, ADDRESS);
    } else {
        renderer.request_gpu_read(&mut bus, ADDRESS);
    }
    assert!(bus.has_gpu_read(ADDRESS, 4096), "wait={wait}");
    assert!(bus.writes.is_empty());
    assert_eq!(renderer.writebacks_recorded.len(), 1);
    assert!(failure
        .try_recv()
        .unwrap()
        .contains("injected pool reset failure"));
    renderer.idle(&mut bus);
    assert!(!renderer.results_pending());
    assert!(bus.has_gpu_read(ADDRESS, 4096));
    assert!(failure.try_recv().is_err());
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
        .record_writeback_source(&bus, ReadbackSource::Live(CPU_ADDR), CPU_ADDR, wb)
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
#[ignore = "requires an available headless Vulkan device"]
fn a_new_partial_resolve_does_not_restore_discarded_writeback_bytes() {
    const BASE: u32 = 0x0637_3000;
    const PAGE: u32 = 4096;
    const NEXT: u32 = BASE + PAGE;
    const LAST: u32 = NEXT + PAGE - 4;
    const LINEAR: u32 = 1 << 3;
    for submitted in [false, true] {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = ReadTrapBus::default();
        insert_resolved_rgba(&mut renderer, BASE, 64, 32);
        renderer.publish_resolve(&mut bus, BASE, LINEAR, (BASE, NEXT + PAGE));
        if submitted {
            let wb = renderer.resolved[&BASE].writeback.unwrap();
            renderer
                .record_writeback_source(&bus, ReadbackSource::Live(BASE), BASE, wb)
                .unwrap();
            renderer.flush().unwrap();
        }
        // The new occupant uses only the first half of the second page for a resolve.
        bus.unprotect_gpu_read(NEXT, PAGE);
        bus.discarded.push((NEXT, NEXT + PAGE));
        bus.write_bytes(LAST, &42u32.to_be_bytes());
        bus.write_physical(BASE, u32::MAX);
        bus.write_physical(NEXT, u32::MAX);
        insert_resolved_rgba(&mut renderer, NEXT, 32, 16);
        renderer.publish_resolve(&mut bus, NEXT, LINEAR, (NEXT, NEXT + PAGE / 2));
        renderer.materialize_gpu_range(&mut bus, BASE, 2 * PAGE, true);
        assert_eq!(bus.read_physical(BASE), 0);
        assert_eq!(bus.read_physical(NEXT), 0);
        assert_eq!(bus.read_physical(LAST), 42, "submitted={submitted}");
        assert!(!bus.has_gpu_read(BASE, 2 * PAGE));
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_sparse_direct_store_does_not_hide_cpu_data_in_row_padding() {
    const BASE: u32 = 0x4000;
    const PAGE: u32 = super::writeback::PAGE_SIZE;
    let layout = crate::resolve_memory::Layout {
        base: BASE,
        pitch: 32,
        height: 32,
        texel_bytes: 4,
    };
    // Each row skips four pixels. The last texel still ends at the page boundary.
    let ranges = layout.copied_ranges([4, 0], [28, 32], false, 0);
    assert_eq!(ranges.iter().last().unwrap().1, BASE + PAGE);
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = ReadTrapBus::default();
    renderer
        .resolve_memory
        .insert(BASE, (PAGE, bus.range_version(BASE, PAGE)));
    bus.write_bytes(BASE + 4, &[42]);
    bus.protect_gpu_read(BASE, PAGE);
    assert!(bus.claim_gpu_writeback(BASE, PAGE));
    renderer.writebacks_ready.push(Writeback {
        staging: None,
        address: BASE,
        ranges,
        width: 32,
        height: 32,
        tiled: false,
        swap: false,
        endian: 0,
        texel_bytes: 4,
        guest_bytes: 4,
        format: frey_gpu::texture::FORMAT_8_8_8_8,
    });
    renderer.write_back_resolves(&mut bus);
    assert_ne!(
        renderer.resolve_memory[&BASE].1,
        bus.range_version(BASE, PAGE)
    );
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn staged_fragments_share_version_checks_without_covering_gaps_or_recycled_pages() {
    const PAGE: u32 = super::writeback::PAGE_SIZE;
    const BASE: u32 = 0x4000;
    const END: u32 = BASE + 3 * PAGE;
    let middle = BASE + PAGE;
    let last = middle + PAGE;
    let data = vec![7; (END - BASE) as usize];
    let fragments = [
        (BASE, BASE + 4),
        (middle - 4, middle + 4),
        (last + 8, last + 12),
        (END - 4, END),
    ];
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    for recycle in [false, true] {
        let mut bus = ReadTrapBus::default();
        renderer.resolve_memory.insert(BASE, (END - BASE, Some(0)));
        bus.write_bytes(BASE + 16, &[42]); // Older CPU data in a gap.
        bus.protect_gpu_read(BASE, END - BASE);
        if recycle {
            bus.unprotect_gpu_read(middle, PAGE);
            bus.write_bytes(middle, &[55]);
        }
        renderer.commit_staged(&mut bus, BASE, BASE, &data, &fragments);
        if !recycle {
            assert_eq!(bus.version_queries.get(), 2);
        }
        let mut expected = vec![(BASE + 16, vec![42])];
        if recycle {
            expected.push((middle, vec![55]));
        }
        expected.extend([
            (BASE, vec![7; 4]),
            (middle - 4, vec![7; if recycle { 4 } else { 8 }]),
            (last + 8, vec![7; 4]),
            (END - 4, vec![7; 4]),
        ]);
        assert_eq!(bus.writes, expected);
        assert_ne!(
            renderer.resolve_memory[&BASE].1,
            bus.range_version(BASE, END - BASE)
        );
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn staged_readback_preserves_a_recycled_page() {
    check_recycled_readback(1);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn staged_readback_preserves_a_recycled_page_and_commits_its_neighbor() {
    check_recycled_readback(2);
}

fn check_recycled_readback(pages: u32) {
    const BASE: u32 = 0x0637_3000;
    const PAGE: u32 = 4096;
    const NEW_WORD: u32 = 0xDEAD_BEEF;
    let bytes = pages * PAGE;
    let recycled = BASE + bytes - PAGE;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = ReadTrapBus::default();
    bus.write_physical(BASE, u32::MAX);
    insert_resolved_rgba(&mut renderer, BASE, 32 * pages, 32);
    renderer.publish_resolve(&mut bus, BASE, 0, (BASE, BASE + bytes));
    let wb = renderer.resolved[&BASE].writeback.unwrap();
    renderer
        .record_writeback_source(&bus, ReadbackSource::Live(BASE), BASE, wb)
        .unwrap();
    renderer.flush().unwrap();
    assert!(renderer.staged_overlap(recycled, recycled + PAGE));
    assert!(bus.has_gpu_read(recycled, PAGE));

    // Freeing and reusing a frame removes its trap and changes its watched
    // version. An ordinary CPU store would have to wait for the readback.
    bus.unprotect_gpu_read(recycled, PAGE);
    bus.write_bytes(recycled, &NEW_WORD.to_be_bytes());
    if pages > 1 {
        assert!(bus.has_gpu_read(BASE, PAGE));
    }
    renderer.drain_overlapping_writebacks(&mut bus, BASE, bytes);
    assert!(!bus.has_gpu_read(BASE, bytes));
    if pages > 1 {
        assert_eq!(
            bus.read_physical(BASE),
            0,
            "the first page still belongs to the resolve"
        );
    }
    assert_eq!(bus.read_physical(recycled), NEW_WORD);
    if pages > 1 {
        assert!(renderer.resolve_overwritten(&mut bus, BASE).unwrap());
    }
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

fn hold_recorder(renderer: &mut VulkanRenderer) -> std::sync::mpsc::Sender<()> {
    let (release, delayed) = std::sync::mpsc::channel();
    renderer.rec.commands(move |_, _| {
        let _ = delayed.recv_timeout(std::time::Duration::from_secs(5));
    });
    release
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
    let release = hold_recorder(&mut renderer);
    renderer.request_gpu_read(&mut bus, A);
    let output = &renderer.resolved[&B];
    renderer
        .record_writeback_source(&bus, ReadbackSource::Live(B), B, output.writeback.unwrap())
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
fn idle_publishes_a_ready_read_before_waiting_for_another_request() {
    use frey_gpu::renderer::Renderer;

    const A: u32 = 0x0100_0000;
    const B: u32 = 0x0200_0000;
    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = ReadTrapBus::default();
    let release = hold_recorder(&mut renderer);
    for address in [A, B] {
        insert_resolved_rgba(&mut renderer, address, 32, 32);
        bus.protect_gpu_read(address, 4096);
        renderer.request_gpu_read(&mut bus, address);
    }
    release.send(()).unwrap();
    renderer
        .rec
        .wait_submitted(renderer.submissions - 1)
        .unwrap();
    // A retired during other work. B is submitted and eligible for a blocking wait.
    renderer.retire_oldest().unwrap();
    assert!(bus.has_gpu_read(A, 4096));
    renderer.idle(&mut bus);
    assert!(!bus.has_gpu_read(A, 4096));
    assert!(bus.has_gpu_read(B, 4096));
    renderer.idle(&mut bus);
    assert!(!bus.has_gpu_read(B, 4096));
    assert_eq!(bus.writes.len(), 2);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_draw_publishes_a_ready_read_during_an_open_pass() {
    use frey_gpu::renderer::Renderer;

    const A: u32 = 0x0100_0000;
    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = ReadTrapBus {
        registers: super::coverage_tests::rectangle_bus(32, 16).registers,
        ..Default::default()
    };
    insert_resolved_rgba(&mut renderer, A, 32, 32);
    bus.protect_gpu_read(A, 4096);
    let release = hold_recorder(&mut renderer);
    renderer.request_gpu_read(&mut bus, A);
    let pixel = super::coverage_tests::constant_color_program();
    let draw = super::coverage_tests::rectangle_draw(&pixel);
    renderer.draw(&mut bus, &draw).unwrap();
    release.send(()).unwrap();
    renderer.retire_oldest().unwrap();
    assert!(renderer.pass.is_some());
    assert!(bus.has_gpu_read(A, 4096));
    renderer.draw(&mut bus, &draw).unwrap();
    assert!(!bus.has_gpu_read(A, 4096));
    assert_eq!(bus.writes.len(), 1);
    renderer.finish().unwrap();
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

fn depth_fixture(base: u32, side: u32, clear: u32) -> (VulkanRenderer, ReadTrapBus, vk::Rect2D) {
    let renderer = VulkanRenderer::new().unwrap();
    let mut bus = ReadTrapBus {
        registers: coverage_tests::rectangle_bus(side, side).registers,
        ..Default::default()
    };
    for (register, value) in [
        (reg::RB_DEPTH_INFO, DEPTH_FLOAT | 1),
        (reg::RB_DEPTH_CLEAR, clear),
        (reg::RB_COPY_DEST_BASE, base),
        (reg::RB_COPY_DEST_PITCH, side | (side << 16)),
        (reg::RB_COPY_DEST_INFO, 2), // tiled, swap bytes within each word
    ] {
        bus.registers.set(register, value);
    }
    let area = vk::Rect2D::default().extent(vk::Extent2D {
        width: side,
        height: side,
    });
    (renderer, bus, area)
}

fn resolve_cleared_depth(renderer: &mut VulkanRenderer, bus: &mut ReadTrapBus, area: vk::Rect2D) {
    let target = renderer.color_target(bus).unwrap();
    renderer.clear_rect(bus, target, area, false, true).unwrap();
    renderer.resolve_depth(bus, area, [0, 0]).unwrap();
    assert!(bus.has_gpu_read(bus.registers.get(reg::RB_COPY_DEST_BASE), 4));
}

fn check_partial_depth_resolve_preserves_exports(tiled: bool) {
    const BASE: u32 = 0x7000;
    const SIDE: u32 = 32;
    const CLEAR: u32 = 0xE000_00A5;
    const VALUE: f32 = 0.25;
    let (mut renderer, mut bus, area) = depth_fixture(BASE, SIDE, CLEAR);
    if !tiled {
        bus.registers.set(reg::RB_COPY_DEST_INFO, 2 | (1 << 3));
    }
    texture_gain_tests::export_to(&mut renderer, &mut bus, BASE, [VALUE; 4]);
    let target = renderer.color_target(&mut bus).unwrap();
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    let half = vk::Rect2D::default().extent(vk::Extent2D {
        width: SIDE / 2,
        height: SIDE,
    });
    renderer
        .resolve_depth(&mut bus, half, [SIDE / 2, 0])
        .unwrap();
    let expected = VALUE.to_bits().swap_bytes();
    assert_eq!(bus.read_physical(BASE), expected, "missing before readback");
    renderer.materialize_gpu_read(&mut bus, BASE);
    assert!(!bus.has_gpu_read(BASE, 4096));
    let right = if tiled {
        frey_gpu::tiling::tiled_offset(SIDE / 2, 0, SIDE, 4)
    } else {
        SIDE / 2
    };
    assert_eq!(bus.read_physical(BASE + right * 4), CLEAR);
    for offset in (0..16).step_by(4) {
        assert_eq!(
            bus.read_physical(BASE + offset),
            expected,
            "tiled={tiled}, offset={offset}"
        );
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_partial_depth_resolve_preserves_exports_outside_its_tiled_rectangle() {
    check_partial_depth_resolve_preserves_exports(true);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_partial_depth_resolve_preserves_exports_outside_its_linear_rectangle() {
    check_partial_depth_resolve_preserves_exports(false);
}

fn check_depth_resolve_packing(first: u32, second: u32) {
    const BASE: u32 = 0x7000;
    const SIDE: u32 = 32;
    const CLEAR: u32 = 0xE000_00A5;
    const LINEAR: u32 = 1 << 3;
    let (mut renderer, mut bus, area) = depth_fixture(BASE, SIDE, CLEAR);
    let target = renderer.color_target(&mut bus).unwrap();
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    let pixel = vk::Rect2D::default().extent(vk::Extent2D {
        width: 1,
        height: 1,
    });
    // These texels have different physical locations in linear and tiled
    // memory. Neither write overlaps the other under either layout.
    let copies = [(first, [0, 1]), (second, [31, 31])];
    for (info, crop) in copies {
        bus.registers.set(reg::RB_COPY_DEST_INFO, info);
        renderer.resolve_depth(&mut bus, pixel, crop).unwrap();
    }
    if first == second {
        assert!(
            bus.writes.is_empty(),
            "compatible resolves should stay resident"
        );
    }
    renderer.materialize_gpu_read(&mut bus, BASE);
    assert!(!bus.has_gpu_read(BASE, 4096));
    for (info, [x, y]) in copies {
        let index = if info & LINEAR != 0 {
            y * SIDE + x
        } else {
            frey_gpu::tiling::tiled_offset(x, y, SIDE, 4)
        };
        let expected = if info & 3 == 2 {
            CLEAR
        } else {
            CLEAR.swap_bytes()
        };
        assert_eq!(
            bus.read_physical(BASE + 4 * index),
            expected,
            "at ({x},{y})"
        );
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn partial_depth_resolves_keep_their_own_byte_order() {
    check_depth_resolve_packing(2, 0);
    check_depth_resolve_packing(2, 2);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn partial_depth_resolves_keep_their_own_tiling() {
    const LINEAR: u32 = 1 << 3;
    check_depth_resolve_packing(2, LINEAR | 2);
    check_depth_resolve_packing(LINEAR | 2, 2);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn failed_readback_prevents_a_resolve_packing_change() {
    const BASE: u32 = 0x7000;
    let (mut renderer, mut bus, mut area) = depth_fixture(BASE, 32, 0xE000_00A5);
    resolve_cleared_depth(&mut renderer, &mut bus, area);
    let original = renderer.resolved[&BASE].version;
    area.extent.width = 16;
    bus.registers.set(reg::RB_COPY_DEST_INFO, 0);
    renderer.pool_resetter.inject_failure();
    let error = renderer.resolve_depth(&mut bus, area, [16, 0]).unwrap_err();
    assert!(error.contains("injected pool reset failure"));
    assert_eq!(renderer.resolved[&BASE].version, original);
    assert!(bus.has_gpu_read(BASE, 4096));
    assert!(bus.writes.is_empty());
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn disjoint_depth_tiles_leave_the_middle_page_under_cpu_ownership() {
    const BASE: u32 = 0x7000;
    const TILE: u32 = frey_gpu::tiling::TILE;
    const PAGE: u32 = TILE * TILE * 4;
    const CLEAR: u32 = 0xE000_00A5;
    let (mut renderer, mut bus, area) = depth_fixture(BASE, TILE * 3, CLEAR);
    let target = renderer.color_target(&mut bus).unwrap();
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    let tile = vk::Rect2D::default().extent(vk::Extent2D {
        width: TILE,
        height: TILE,
    });
    renderer
        .resolve_depth(&mut bus, tile, [2 * TILE, 0])
        .unwrap();
    renderer.resolve_depth(&mut bus, tile, [0, 0]).unwrap();
    assert!(bus.has_gpu_read(BASE, PAGE));
    assert!(!bus.has_gpu_read(BASE + PAGE, PAGE));
    assert!(bus.has_gpu_read(BASE + 2 * PAGE, PAGE));
    // A CPU write in the gap invalidates the texture view, not its pending tiles.
    bus.write_bytes(BASE + PAGE, &42u32.to_be_bytes());
    assert!(renderer.resolve_overwritten(&mut bus, BASE).unwrap());
    renderer.materialize_gpu_read(&mut bus, BASE);
    assert!(!bus.has_gpu_read(BASE, 3 * PAGE));
    assert_eq!(bus.read_physical(BASE), CLEAR);
    assert_eq!(bus.read_physical(BASE + PAGE), 42);
    assert_eq!(bus.read_physical(BASE + 2 * PAGE), CLEAR);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn resolve_and_memory_export_keep_the_last_writer_of_each_byte() {
    const BASE: u32 = 0x7000;
    const SIDE: u32 = 32;
    const CLEAR: u32 = 0xE000_00A5;
    const EXPORTED: u32 = BASE + 16;
    const VALUE: f32 = 0.25;
    for (export_last, staged) in [(true, false), (true, true), (false, false)] {
        let (mut renderer, mut bus, area) = depth_fixture(BASE, SIDE, CLEAR);
        if export_last {
            resolve_cleared_depth(&mut renderer, &mut bus, area);
            if staged {
                let wb = renderer.resolved[&BASE].writeback.unwrap();
                renderer
                    .record_writeback_source(&bus, ReadbackSource::Live(BASE), BASE, wb)
                    .unwrap();
                renderer.finish().unwrap();
                assert_eq!(renderer.writebacks_ready.len(), 1);
            }
        }
        texture_gain_tests::export_to(&mut renderer, &mut bus, EXPORTED, [VALUE; 4]);
        assert!(!renderer.exports_pending.is_empty());
        if !export_last {
            resolve_cleared_depth(&mut renderer, &mut bus, area);
            assert_eq!(bus.read_physical(EXPORTED), VALUE.to_bits().swap_bytes());
        }
        renderer.settle_exports(&mut bus).unwrap();
        renderer.materialize_gpu_read(&mut bus, BASE);
        assert!(!bus.has_gpu_read(BASE, 4096));
        for at in (BASE..BASE + SIDE * SIDE * 4).step_by(4) {
            let expected = if export_last && (EXPORTED..EXPORTED + 16).contains(&at) {
                VALUE.to_bits().swap_bytes()
            } else {
                CLEAR
            };
            assert_eq!(
                bus.read_physical(at),
                expected,
                "export_last={export_last} staged={staged} at {at:#x}"
            );
        }
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn linear_depth_resolve_does_not_wait_for_exports_to_unused_rows() {
    const BASE: u32 = 0x7000;
    const SIDE: u32 = 32;
    const EXPORTED: u32 = BASE + 16 * SIDE * 4;
    let (mut renderer, mut bus, mut area) = depth_fixture(BASE, SIDE, 0xE000_00A5);
    bus.registers.set(reg::RB_COPY_DEST_INFO, 1 << 3); // linear
    area.extent.height = 1;
    texture_gain_tests::export_to(&mut renderer, &mut bus, EXPORTED, [0.25; 4]);
    resolve_cleared_depth(&mut renderer, &mut bus, area);
    assert!(!renderer.exports_pending.is_empty());
    assert!(bus.writes.is_empty());
    renderer.settle_exports(&mut bus).unwrap();
    assert_eq!(bus.read_physical(EXPORTED), 0.25f32.to_bits().swap_bytes());
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn failed_readback_while_publishing_an_export_fails_its_ticket() {
    const BASE: u32 = 0x7000;
    let (mut renderer, mut bus, area) = depth_fixture(BASE, 32, 0xE000_00A5);
    resolve_cleared_depth(&mut renderer, &mut bus, area);
    texture_gain_tests::export_to(&mut renderer, &mut bus, BASE, [0.25; 4]);
    renderer.finish().unwrap();
    assert!(!renderer.exports_ready.is_empty());
    renderer.pool_resetter.inject_failure();
    assert_eq!(
        renderer.complete_work(&mut bus),
        frey_gpu::renderer::FAILED_TICKET
    );
    assert!(renderer.rec.failed());
    assert!(bus.has_gpu_read(BASE, 4096));
    assert!(bus.writes.is_empty());
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn exports_retired_during_readback_are_published_before_their_ticket() {
    const BASE: u32 = 0x7000;
    const NEXT: u32 = 0x9000;
    let (mut renderer, mut bus, area) = depth_fixture(BASE, 32, 0xE000_00A5);
    resolve_cleared_depth(&mut renderer, &mut bus, area);
    texture_gain_tests::export_to(&mut renderer, &mut bus, BASE, [0.25; 4]);
    let first = renderer.exports_recorded();
    // Keep the first draw in flight until the second is recorded.
    let (release, delayed) = std::sync::mpsc::channel();
    renderer.rec.commands(move |_, _| {
        let _ = delayed.recv_timeout(std::time::Duration::from_secs(2));
    });
    renderer.flush().unwrap();
    texture_gain_tests::export_to(&mut renderer, &mut bus, NEXT, [0.5; 4]);
    let second = renderer.exports_recorded();
    assert!(second > first);
    release.send(()).unwrap();
    renderer.finish_submissions(first).unwrap();
    // Publishing the first export reads back the page and submits the
    // second draw with the copy. Its bytes must reach RAM in this call.
    let completed = renderer.complete_work(&mut bus);
    assert_ne!(completed, frey_gpu::renderer::FAILED_TICKET);
    assert!(completed >= second);
    assert_eq!(bus.read_physical(BASE), 0.25f32.to_bits().swap_bytes());
    assert_eq!(bus.read_physical(NEXT), 0.5f32.to_bits().swap_bytes());
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn depth_resolve_materializes_packed_depth_and_stencil_on_cpu_read() {
    const BASE: u32 = 0x4000;
    const SIDE: u32 = 32;
    const CLEAR: u32 = 0xE000_00A5;
    let (mut renderer, mut bus, area) = depth_fixture(BASE, SIDE, CLEAR);
    resolve_cleared_depth(&mut renderer, &mut bus, area);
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
enum Backing {
    Heap,
    #[cfg(target_os = "android")]
    DmaBuf,
}
struct Allocation(*mut u8, Backing);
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
            allocation: std::sync::Arc::new(Allocation(ptr, Backing::Heap)),
        }
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        match self.1 {
            // SAFETY: allocated with this layout in HostRam::default.
            Backing::Heap => unsafe { std::alloc::dealloc(self.0, HostRam::LAYOUT) },
            #[cfg(target_os = "android")]
            Backing::DmaBuf => {
                // SAFETY: the complete mapping created by from_dma_buf.
                unsafe { libc::munmap(self.0.cast(), HostRam::LAYOUT.size()) };
            }
        }
    }
}

// SAFETY: Allocation owns the aligned range until the last reference drops.
unsafe impl frey_gpu::bus::GuestRam for HostRam {
    const BYTES: u64 = frey_gpu::bus::PHYSICAL_MASK as u64 + 1;

    #[cfg(not(target_os = "android"))]
    unsafe fn from_dma_buf(_: std::fs::File, _: frey_gpu::bus::RamId) -> Option<Self> {
        None
    }

    #[cfg(target_os = "android")]
    unsafe fn from_dma_buf(file: std::fs::File, _: frey_gpu::bus::RamId) -> Option<Self> {
        use std::os::fd::AsRawFd;
        // SAFETY: the renderer supplies a fresh coherent allocation of BYTES
        // bytes. mmap retains its own reference after the file is closed.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                Self::LAYOUT.size(),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        (ptr != libc::MAP_FAILED).then(|| Self {
            allocation: std::sync::Arc::new(Allocation(ptr.cast(), Backing::DmaBuf)),
        })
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
fn shared_resolve_falls_back_to_staging_after_partial_reuse() {
    const BASE: u32 = 0x0500_4000;
    const PAGE: u32 = 4096;
    const END: u32 = BASE + 2 * PAGE;
    let mut renderer = VulkanRenderer::new().unwrap();
    let (_ram, backing) = renderer.guest_memory::<HostRam>();
    assert!(renderer.guest_stores.is_some(), "{backing}");
    let mut bus = ReadTrapBus::default();
    insert_resolved_rgba(&mut renderer, BASE, 64, 32);
    renderer.publish_resolve(&mut bus, BASE, 0, (BASE, END));

    // A direct dispatch would overwrite both pages. Only the first still
    // belongs to this resolve when its CPU reader requests it.
    bus.unprotect_gpu_read(BASE + PAGE, PAGE);
    renderer.materialize_gpu_read(&mut bus, BASE);
    assert_eq!(bus.writes, [(BASE, vec![0; PAGE as usize])]);
    assert!(!bus.has_gpu_read(BASE, 2 * PAGE));

    // A fresh resolve can use the prepared descriptor and bypass staging.
    bus.writes.clear();
    renderer.publish_resolve(&mut bus, BASE, 0, (BASE, END));
    renderer.materialize_gpu_read(&mut bus, BASE);
    assert!(bus.writes.is_empty());
    assert!(!bus.has_gpu_read(BASE, 2 * PAGE));
    assert_eq!(bus.range_version(BASE + PAGE, PAGE), Some(1));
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
        (1280, 720, vk::Format::R8G8B8A8_UNORM),
        (1920, 1080, vk::Format::R8G8B8A8_UNORM),
    ] {
        let size = crate::context::texel_bytes(format);
        let bytes = frey_gpu::tiling::tiled_size(width, height, size);
        let layout = Layout {
            base: address,
            pitch: width,
            height,
            texel_bytes: size,
        };
        let written = layout.copied_ranges([0, 0], [width, height], true, 0);
        // SAFETY: disjoint ranges of our test allocation, not yet used by Vulkan.
        unsafe {
            ram.allocation
                .0
                .add(address as usize)
                .write_bytes(0xA5, bytes as usize)
        };
        insert_resolved(&mut renderer, address, width, height, format);
        // The fixture normally starts with full rows already marked. Publish
        // only this copy, leaving the gaps of its last tile row untouched.
        renderer
            .resolved
            .get_mut(&address)
            .unwrap()
            .pending_readback = Ranges::default();
        bus.page_versions.clear();
        renderer.publish_resolve(&mut bus, address, 0, written.clone());
        renderer.materialize_gpu_read(&mut bus, address);
        assert!(
            bus.writes.is_empty(),
            "unexpected staging of {width}x{height}"
        );
        assert!(!bus.page_versions.is_empty());
        assert!(bus.page_versions.values().all(|&version| version == 1));
        assert!(!bus.has_gpu_read(address, bytes));
        // Obtain the CPU reference by requesting the same unchanged image again.
        bus.pending_cpu_store = true;
        renderer.publish_resolve(&mut bus, address, 0, written);
        renderer.materialize_gpu_read(&mut bus, address);
        bus.pending_cpu_store = false;
        assert!(!bus.writes.is_empty());
        let mut expected = vec![0xA5; bytes as usize];
        for (base, data) in bus.writes.drain(..) {
            let first = (base - address) as usize;
            expected[first..first + data.len()].copy_from_slice(&data);
        }
        assert!(expected.contains(&0xA5));
        assert_eq!(
            expected.iter().filter(|&&v| v == 0).count(),
            (width * height * size) as usize
        );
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
fn imported_buffer_retains_the_backing_it_needs() {
    let mut renderer = VulkanRenderer::new().unwrap();
    let (ram, backing) = renderer.guest_memory::<HostRam>();
    assert!(renderer.guest_ram.is_some(), "{backing}");
    let allocation = std::sync::Arc::downgrade(&ram.allocation);
    drop(ram);
    // Android imports its own descriptor. A host pointer import needs
    // the original allocation until the Vulkan buffer is released.
    assert_eq!(allocation.upgrade().is_some(), !cfg!(target_os = "android"));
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
    fn shared_linear_r8_rewrites_switch_from_dma_to_content_checks() {
        check_linear_rewrites(TEXTURE_DIMENSION_2D);
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device and FREY_SHARED_RAM=1"]
    fn shared_volume_rewrites_check_the_last_padded_slice() {
        check_linear_rewrites(TEXTURE_DIMENSION_3D);
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn tiled_volume_base_follows_the_packed_flag_even_on_a_cache_hit() {
        let mut renderer = VulkanRenderer::new().unwrap();
        let mut plane = Plane::new(32 * 32 * 16 * 4);
        for y in 0..16 {
            for x in 16..32 {
                let at = frey_gpu::tiling::tiled_volume_offset_32(x, y, 0) as usize * 4;
                plane.bus.lent[at..at + 4].fill(0x42);
            }
        }
        for (flags, expected) in [(PACKED_MIPS, 0x42), (0, 0xff), (PACKED_MIPS, 0x42)] {
            let words = [
                FETCH_TYPE_TEXTURE | (1 << 31) | (1 << 22),
                PLANE_BASE | FORMAT_8_8_8_8,
                15 | (15 << 11) | (15 << 22),
                0x688 << 1,
                0,
                (TEXTURE_DIMENSION_3D << 9) | flags,
            ];
            let view = renderer.texture_words(&mut plane, words).unwrap();
            renderer.finish().unwrap();
            let texture = renderer
                .textures
                .values()
                .find(|t| t.image.image == view.image)
                .unwrap();
            let slice = renderer
                .context
                .read_image(&texture.image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .unwrap();
            assert_eq!(slice, vec![expected; 16 * 16 * 4]);
        }
    }

    const PLANE_BASE: u32 = 0x20_0000;
    const RACING_WRITE: u32 = 6;
    struct Plane {
        bus: Bus,
        version: u32,
        watches: u32,
        copies: u32,
        copied_bytes: usize,
    }
    impl GpuBus for Plane {
        fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
            self.bus.registers()
        }
        fn read_physical(&mut self, _: u32) -> u32 {
            unreachable!()
        }
        fn write_physical(&mut self, _: u32, _: u32) {
            unreachable!()
        }
        fn texture_epoch(&self) -> Option<u64> {
            Some(u64::from(self.version))
        }
        fn range_version(&self, _: u32, _: u32) -> Option<u32> {
            Some(self.version)
        }
        fn watch_for_textures(&mut self, _: u32, _: u32) {
            self.watches += 1;
        }
        fn physical_bytes(&self, address: u32, length: usize) -> Option<&[u8]> {
            self.bus.physical_bytes(address, length)
        }
        fn read_bytes(&mut self, address: u32, out: &mut [u8]) {
            let start = (address - PLANE_BASE) as usize;
            self.copies += u32::from(start == 0);
            self.copied_bytes += out.len();
            out.copy_from_slice(&self.bus.lent[start..start + out.len()]);
            // A store between the lookup and the snapshot changes one texel.
            if start == 0 && self.version == RACING_WRITE {
                out[0] = 0xCC;
            }
        }
        fn try_dma_read(
            &self,
            id: &RamId,
            address: u32,
            length: u32,
        ) -> Option<Box<dyn PendingRead>> {
            if self.bus.snapshot {
                let start = (address - PLANE_BASE) as usize;
                let bytes = self.bus.lent[start..start + length as usize].to_vec();
                return Some(Box::new(Read(Some(bytes))));
            }
            self.bus.try_dma_read(id, address, length)
        }
    }

    impl Plane {
        fn new(bytes: usize) -> Self {
            Self {
                bus: Bus {
                    registers: Default::default(),
                    snapshot: false,
                    lent: vec![0xFF; bytes],
                },
                version: 0,
                watches: 0,
                copies: 0,
                copied_bytes: 0,
            }
        }
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device and FREY_SHARED_RAM=1"]
    fn rewritten_dxt1_sees_two_versions_in_one_submission() {
        // A tiled DXT1 base with biased channels needs a compute decode and
        // generated mips. The source fills a 32 by 32 tile of 8-byte blocks.
        const BYTES: usize = 32 * 32 * 8;
        const BIASED_RGB: u32 = 0x2A;
        let words = [
            FETCH_TYPE_TEXTURE | (1 << 31) | (4 << 22) | (BIASED_RGB << 2),
            PLANE_BASE | frey_gpu::compressed::FORMAT_DXT1,
            127 | (63 << 13),
            0x688 << 1,
            1 << 6,
            TEXTURE_DIMENSION_2D << 9,
        ];
        let mut renderer = VulkanRenderer::new().unwrap();
        let (ram, _) = renderer.guest_memory::<HostRam>();
        let mut plane = Plane::new(BYTES);
        let mut images = Vec::new();
        let mut frame = |version, value| {
            renderer.frames += 1;
            plane.version = version;
            plane.bus.lent.fill(value);
            // SAFETY: the previous submission finished and the plane fits in RAM.
            unsafe {
                ram.allocation
                    .0
                    .add(PLANE_BASE as usize)
                    .write_bytes(value, BYTES)
            };
            renderer.texture_words(&mut plane, words).unwrap();
            if version != 4 {
                renderer.finish().unwrap();
            }
            if version == 0 || version == 5 {
                let image = &renderer.textures.values().next().unwrap().image;
                assert_eq!(image.levels, 2);
                let layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                images.push([0, 1].map(|level| {
                    renderer
                        .context
                        .read_image_level(image, layout, level)
                        .unwrap()
                }));
            }
            (renderer.dma_direct, plane.watches, plane.copies)
        };
        assert_eq!(frame(0, 6), (1, 1, 0));
        for version in 1..=4 {
            assert_eq!(frame(version, version as u8), (1, version + 1, version));
        }
        // No finish between these draws. The second must see the CPU write.
        assert_eq!(frame(5, 6), (1, 6, 5));
        assert_eq!(plane.copied_bytes, 5 * BYTES);
        assert!(
            images[0] == images[1],
            "staged base or mip differs from DMA"
        );
    }

    fn check_linear_rewrites(dimension: u32) {
        const PITCH: usize = 64;
        const WIDTH: usize = 48;
        const HEIGHT: usize = 16;
        let mut renderer = VulkanRenderer::new().unwrap();
        let (ram, backing) = renderer.guest_memory::<HostRam>();
        assert!(renderer.guest_ram.is_some(), "{backing}");
        let width = WIDTH as u32 - 1;
        let height = HEIGHT as u32 - 1;
        let (format, size, unit, rows) = if dimension == TEXTURE_DIMENSION_3D {
            // Two slices starting 32 rows apart. The last one has no trailing padding.
            (
                FORMAT_8_8_8_8,
                width | (height << 11) | (1 << 22),
                4,
                32 + HEIGHT,
            )
        } else {
            (
                frey_gpu::texture::FORMAT_8,
                width | (height << 13),
                1,
                HEIGHT,
            )
        };
        let bytes = PITCH * rows * unit;
        let mut plane = Plane::new(bytes);
        let words = [
            FETCH_TYPE_TEXTURE | ((PITCH as u32 / 32) << 22),
            PLANE_BASE | format,
            size,
            0,
            0,
            dimension << 9,
        ];
        let mut frame = |version: u32, value: u8| {
            renderer.frames += 1;
            plane.version = version;
            for row in plane.bus.lent.chunks_exact_mut(PITCH * unit) {
                row[..WIDTH * unit].fill(value);
            }
            if version == 9 {
                plane.bus.lent[bytes - PITCH * unit] ^= 1;
            }
            if version == 5 && dimension == TEXTURE_DIMENSION_3D {
                // A store in the row tail and one between slices touch no texels.
                plane.bus.lent[WIDTH * unit] ^= 1;
                plane.bus.lent[PITCH * HEIGHT * unit] ^= 1;
            }
            // SAFETY: the imported allocation covers this plane and the previous
            // submission has finished. Both the CPU and DMA see the same bytes.
            unsafe {
                ram.allocation
                    .0
                    .add(PLANE_BASE as usize)
                    .copy_from_nonoverlapping(plane.bus.lent.as_ptr(), bytes);
            }
            renderer.texture_words(&mut plane, words).unwrap();
            renderer.finish().unwrap();
            (renderer.dma_direct, plane.watches, plane.copies)
        };

        // Stable data stays on the original DMA upload. The fourth rewrite
        // in a distinct frame takes the first staged snapshot.
        assert_eq!(frame(0, 1), (1, 1, 0));
        assert_eq!(frame(0, 1), (1, 1, 0));
        for version in 1..4 {
            assert_eq!(
                frame(version, version as u8 + 1),
                (u64::from(version + 1), version + 1, 0)
            );
        }
        assert_eq!(frame(4, 5), (4, 4, 1));
        assert_eq!(frame(5, 5), (4, 4, 1));
        // Restoring the bytes seen during lookup must refresh the raced image.
        assert_eq!(frame(RACING_WRITE, 6), (4, 4, 2));
        assert_eq!(frame(7, 6), (4, 4, 3));
        assert_eq!(frame(8, 6), (4, 4, 3));
        if dimension == TEXTURE_DIMENSION_3D {
            // A write confined to the last row of the second slice must be noticed.
            assert_eq!(frame(9, 6), (4, 4, 4));
            assert_eq!(plane.copied_bytes, 4 * WIDTH * HEIGHT * 2 * unit);
        }
        assert_eq!(renderer.dma_snapshots, 0);
        let check_pixels = |renderer: &VulkanRenderer, value| {
            let image = &renderer.textures.values().next().unwrap().image;
            let pixels = renderer
                .context
                .read_image(image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .unwrap();
            // read_image reads the first slice.
            assert_eq!(pixels.len(), WIDTH * HEIGHT * unit);
            assert_eq!(pixels.iter().copied().find(|&p| p != value), None);
        };
        check_pixels(&renderer, 6);

        // Unwatched writes leave the epoch unchanged. Test a changed and
        // an unchanged second lookup, then break the new watch with a store.
        for values in [&[7, 8][..], &[9, 9, 10], &[11, 12, 13]] {
            renderer.frames += 1;
            let submission = renderer.submissions;
            let mut copies = plane.copies;
            let watches = plane.watches;
            for (i, &value) in values.iter().enumerate() {
                if i != 1 {
                    plane.version += 1;
                }
                if i == 0 || value != values[i - 1] {
                    copies += 1;
                    plane.bus.lent.fill(value);
                    // SAFETY: the plane fits in RAM and previous DMA uploads
                    // finished. Staged copies read the private snapshot.
                    unsafe {
                        ram.allocation
                            .0
                            .add(PLANE_BASE as usize)
                            .write_bytes(value, bytes);
                    }
                }
                let texture = renderer
                    .texture_words_classified(&mut plane, words)
                    .unwrap();
                assert_eq!(texture.reuse == TextureReuse::Unwatched, i == 0);
                assert_eq!(plane.copies, copies);
                assert_eq!(plane.watches, watches + i as u32);
            }
            // Stable draws after the second lookup need no extra content checks.
            let hits = renderer.texture_memo_hits;
            renderer.texture_words(&mut plane, words).unwrap();
            assert_eq!(renderer.texture_memo_hits, hits + 1);
            assert_eq!(plane.copies, copies);
            assert_eq!(renderer.dma_direct, 4);
            assert_eq!(renderer.submissions, submission);
            renderer.finish().unwrap();
            check_pixels(&renderer, *values.last().unwrap());
        }
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn packed_byte_and_typed_bases_use_the_tail_corner() {
        check_packed_bases(false);
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device and FREY_SHARED_RAM=1"]
    fn shared_packed_byte_and_typed_bases_use_the_tail_corner() {
        check_packed_bases(true);
    }

    fn check_packed_bases(shared: bool) {
        const PITCH: u32 = 32;
        let mut renderer = VulkanRenderer::new().unwrap();
        let ram = shared.then(|| renderer.guest_memory::<HostRam>().0);
        assert_eq!(renderer.guest_ram.is_some(), shared);
        for (format, unit, tiled, endian) in [
            (frey_gpu::texture::FORMAT_8, 1, false, 0),
            (FORMAT_16, 2, false, 0),
            (FORMAT_32_FLOAT, 4, false, 2),
            (FORMAT_32_FLOAT, 4, true, 0),
        ] {
            for (width, height, left, top) in [(8, 8, 16, 0), (16, 4, 0, 16)] {
                let rows = if tiled { 32 } else { top + height };
                let mut plane = Plane::new((PITCH * rows * unit) as usize);
                let bytes = &mut plane.bus.lent;
                bytes.fill(0);
                for y in 0..height {
                    for x in 0..width {
                        let index = if tiled {
                            tiling::tiled_offset(x + left, y + top, PITCH, unit)
                        } else {
                            (y + top) * PITCH + x + left
                        };
                        let start = (index * unit) as usize;
                        for lane in 0..unit {
                            let byte = if endian == 2 { 3 - lane } else { lane };
                            bytes[start + byte as usize] = (y * width + x + lane + 1) as u8;
                        }
                    }
                }
                if let Some(ram) = &ram {
                    // SAFETY: the previous submission finished and the tile fits in RAM.
                    unsafe {
                        ram.allocation
                            .0
                            .add(PLANE_BASE as usize)
                            .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
                    }
                }
                // The first three fetches switch only the packed bit, without
                // changing the address or version. Then force a DMA snapshot.
                let dma = shared && !tiled && endian == 0;
                let direct = renderer.dma_direct;
                let snapshots = renderer.dma_snapshots;
                for (packed, snapshot) in
                    [(true, false), (false, false), (true, false), (true, true)]
                {
                    if snapshot {
                        if !dma {
                            break;
                        }
                        plane.version += 1;
                        plane.bus.snapshot = true;
                        for byte in &mut plane.bus.lent {
                            *byte += 0x40;
                        }
                    }
                    let words = [
                        FETCH_TYPE_TEXTURE | (1 << 22) | (u32::from(tiled) << 31),
                        PLANE_BASE | format | (endian << 6),
                        (width - 1) | ((height - 1) << 13),
                        0x688 << 1,
                        0,
                        (TEXTURE_DIMENSION_2D << 9) | if packed { PACKED_MIPS } else { 0 },
                    ];
                    let view = renderer.texture_words(&mut plane, words).unwrap();
                    renderer.finish().unwrap();
                    let texture = renderer
                        .textures
                        .values()
                        .find(|t| t.image.image == view.image)
                        .unwrap();
                    let pixels = renderer
                        .context
                        .read_image(&texture.image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .unwrap();
                    assert_eq!(pixels.len(), (width * height * unit) as usize);
                    for (i, &byte) in pixels.iter().enumerate() {
                        let expected = if packed {
                            (i / unit as usize + i % unit as usize + 1) as u8
                                + u8::from(snapshot) * 0x40
                        } else {
                            0
                        };
                        assert_eq!(byte, expected,
                            "format {format}, {width}x{height}, tiled={tiled}, packed={packed}, byte {i}");
                    }
                }
                if dma {
                    assert_eq!(renderer.dma_direct - direct, 2);
                    assert_eq!(renderer.dma_snapshots - snapshots, 1);
                }
            }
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

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_cpu_write_in_the_live_output_preserves_the_parked_tail() {
    const BASE: u32 = 0x7000;
    const TILE: u32 = frey_gpu::tiling::TILE;
    const PAGE: u32 = TILE * TILE * 4;
    const CLEAR: u32 = 0xE000_00A5;
    let (mut renderer, mut bus, area) = depth_fixture(BASE, 2 * TILE, CLEAR);
    let target = renderer.color_target(&mut bus).unwrap();
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    let tile = vk::Rect2D::default().extent(vk::Extent2D {
        width: TILE,
        height: TILE,
    });
    // The taller output owns only page 2. A shorter output at the same
    // base owns page 1 and watches pages 0 and 1 for texture invalidation.
    renderer.resolve_depth(&mut bus, tile, [0, TILE]).unwrap();
    bus.registers
        .set(reg::RB_COPY_DEST_PITCH, (2 * TILE) | (TILE << 16));
    renderer.resolve_depth(&mut bus, tile, [TILE, 0]).unwrap();
    assert!(!bus.has_gpu_read(BASE, PAGE));
    bus.write_bytes(BASE, &42u32.to_be_bytes());
    assert!(renderer.resolve_overwritten(&mut bus, BASE).unwrap());
    assert_eq!(bus.read_physical(BASE), 42);
    assert_eq!(bus.read_physical(BASE + PAGE), CLEAR);
    assert_eq!(bus.read_physical(BASE + 2 * PAGE), CLEAR);
    assert!(!bus.has_gpu_read(BASE, 3 * PAGE));
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_partial_format_change_keeps_the_other_half_of_the_parked_image() {
    const BASE: u32 = 0x7000;
    const SIDE: u32 = frey_gpu::tiling::TILE;
    const CLEAR: u32 = 0xE000_00A5;
    let (mut renderer, mut bus, area) = depth_fixture(BASE, SIDE, CLEAR);
    // The colour resolve is zero everywhere, but RAM still holds old bytes.
    bus.write_physical(BASE, 0xDEAD_BEEF);
    insert_resolved_rgba(&mut renderer, BASE, SIDE, SIDE);
    renderer.publish_resolve(&mut bus, BASE, 0, (BASE, BASE + SIDE * SIDE * 4));
    let target = renderer.color_target(&mut bus).unwrap();
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    let half = vk::Rect2D::default().extent(vk::Extent2D {
        width: SIDE / 2,
        height: SIDE,
    });
    // Depth replaces the right half of every row, leaving colour on the left.
    renderer
        .resolve_depth(&mut bus, half, [SIDE / 2, 0])
        .unwrap();
    renderer.materialize_gpu_read(&mut bus, BASE);
    let right = frey_gpu::tiling::tiled_offset(SIDE / 2, 0, SIDE, 4);
    assert_eq!(bus.read_physical(BASE + right * 4), CLEAR);
    assert_eq!(bus.read_physical(BASE), 0);
    assert!(!bus.has_gpu_read(BASE, SIDE * SIDE * 4));
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn evicting_the_last_parked_owner_publishes_its_bytes_and_releases_the_page() {
    const BASE: u32 = 0x7000;
    const SIDE: u32 = frey_gpu::tiling::TILE;
    const BYTES: u32 = SIDE * SIDE * 4;
    const CLEAR: u32 = 0xE000_00A5;
    let (mut renderer, mut bus, area) = depth_fixture(BASE, SIDE, CLEAR);
    resolve_cleared_depth(&mut renderer, &mut bus, area);
    renderer.park(BASE);
    assert_eq!(renderer.parked.len(), 1);
    assert!(bus.has_gpu_read(BASE, BYTES));
    assert_eq!(bus.read_physical(BASE), 0);

    renderer.trim_parked(&mut bus, 0).unwrap();
    assert!(renderer.parked.is_empty());
    assert!(!bus.has_gpu_read(BASE, BYTES));
    for address in (BASE..BASE + BYTES).step_by(4) {
        assert_eq!(bus.read_physical(address), CLEAR, "{address:#x}");
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device and FREY_SHARED_RAM=1"]
fn shared_partial_resolves_preserve_neighbours_and_claim_only_touched_pages() {
    const BASE: u32 = 0x0800_4000;
    const PITCH: u32 = 96;
    const HEIGHT: u32 = 44;
    const INFO: u32 = 0xEF82; // FORMAT_16_16_FLOAT (31), tiled, 8-in-32
    const UNTOUCHED: u8 = 0xA5;
    let mut renderer = VulkanRenderer::new().unwrap();
    let (ram, backing) = renderer.guest_memory::<HostRam>();
    assert!(renderer.guest_stores.is_some(), "{backing}");
    insert_resolved(
        &mut renderer,
        BASE,
        PITCH,
        HEIGHT,
        vk::Format::R16G16_SFLOAT,
    );
    let output = renderer.resolved.get_mut(&BASE).unwrap();
    output.pending_readback = Ranges::default();
    let layout = output.memory;
    let image = output.image.image;
    let bytes = tiling::tiled_size(PITCH, HEIGHT, 4) as usize;

    // Two distinct finite half floats per texel expose both a wrong source
    // offset and a scratch row stride that still includes the unused columns.
    let pixel = |x: u32, y: u32| 0x4000_3C00 | (y << 16) | x;
    let data: Vec<_> = (0..PITCH * HEIGHT)
        .flat_map(|i| pixel(i % PITCH, i / PITCH).to_le_bytes())
        .collect();
    let offset = renderer.upload(&data).unwrap();
    let buffer = renderer.slot.upload.handle();
    renderer.rec.commands(move |device, command| {
        let color = vk::ImageAspectFlags::COLOR;
        let dst = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        image_barrier(device, command, image, color, dst, dst);
        let copy = vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(layers(color))
            .image_extent(vk::Extent3D {
                width: PITCH,
                height: HEIGHT,
                depth: 1,
            });
        // SAFETY: the upload slot holds the whole image until the fence.
        unsafe { device.cmd_copy_buffer_to_image(command, buffer, image, dst, &[copy]) };
    });

    for ([x, y], [width, height], direct) in [
        ([0, 0], [80, 44], true),  // 80 visible columns, all six pages
        ([35, 5], [53, 21], true), // pages 1 and 2, both origins offset
        ([0, 0], [64, 44], false), // pages 0, 1, 3 and 4, leaving page 2 free
    ] {
        let mut bus = ReadTrapBus::default();
        let area = vk::Rect2D::default()
            .offset(vk::Offset2D {
                x: x as i32,
                y: y as i32,
            })
            .extent(vk::Extent2D { width, height });
        let mut expected = vec![UNTOUCHED; bytes];
        let mut versions = std::collections::BTreeMap::new();
        for row in y..y + height {
            for col in x..x + width {
                let at = 4 * tiling::tiled_offset(col, row, PITCH, 4);
                expected[at as usize..at as usize + 4]
                    .copy_from_slice(&pixel(col, row).to_be_bytes());
                versions.insert((BASE + at) / super::writeback::PAGE_SIZE, 1);
            }
        }
        // SAFETY: the allocation covers the padded image and any earlier dispatch has retired.
        let address = unsafe {
            let address = ram.allocation.0.add(BASE as usize);
            address.write_bytes(UNTOUCHED, bytes);
            address
        };
        let written = layout.copied_ranges([x, y], [width, height], true, INFO & 3);
        renderer.publish_resolve_rect(&mut bus, BASE, INFO, area, written);
        assert!(bus.protected_pages.iter().eq(versions.keys()), "{area:?}");
        let wb = renderer.resolved[&BASE].writeback.unwrap();
        renderer
            .record_writeback_source(&bus, ReadbackSource::Live(BASE), BASE, wb)
            .unwrap();
        assert_eq!(renderer.writebacks_recorded.len(), 1);
        assert_eq!(
            renderer.writebacks_recorded[0].staging.is_none(),
            direct,
            "{area:?}"
        );
        renderer.finish().unwrap();
        renderer.write_back_resolves(&mut bus);
        assert!(bus.protected_pages.is_empty());
        assert_eq!(bus.page_versions, versions, "{area:?}");
        assert_eq!(bus.writes.is_empty(), direct, "{area:?}");

        // SAFETY: the synchronous finish waited for all writes to this range.
        let mut actual = unsafe { std::slice::from_raw_parts(address, bytes) }.to_vec();
        // The test bus captures staged writes separately from the shared allocation.
        if !direct {
            assert!(actual.iter().all(|&byte| byte == UNTOUCHED));
            for (start, data) in bus.writes {
                let at = (start - BASE) as usize;
                actual[at..at + data.len()].copy_from_slice(&data);
            }
        }
        let mismatch = actual.iter().zip(&expected).position(|(a, b)| a != b);
        assert_eq!(mismatch, None, "{area:?}");
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn adopting_a_partial_tile_keeps_the_rest_of_the_parent() {
    check_partial_tile(0);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_tile_with_different_byte_order_stays_separate() {
    check_partial_tile(2);
}

fn check_partial_tile(tile_endian: u32) {
    const BASE: u32 = 0x0400_0000;
    const TILE: u32 = BASE + 32 * 32 * 4;
    const WIDTH: u32 = 128;
    const HEIGHT: u32 = 64;
    const OLD: u32 = 0xFFFF_FFFF;
    const NEW: u32 = 0x5555_5555;

    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = ReadTrapBus {
        registers: super::coverage_tests::rectangle_bus(WIDTH, HEIGHT).registers,
        ..Default::default()
    };
    bus.registers.set(reg::RB_MODECONTROL, MODE_COPY);
    bus.registers.set(reg::RB_COPY_CONTROL, 1 << 20);
    let draw = super::coverage_tests::rectangle_draw(&[]);
    let target = renderer.color_target(&mut bus).unwrap();
    // The smaller target starts one tile into the first. Its rectangle only
    // modifies x=48..64 of the parent, leaving x=32..48 in that tile alone.
    for (address, x, right, height, color) in
        [(BASE, 0, WIDTH, HEIGHT, OLD), (TILE, 16, 32, 32, NEW)]
    {
        let endian = if address == BASE { 0 } else { tile_endian };
        bus.registers
            .set(reg::RB_COPY_DEST_INFO, FORMAT_8_8_8_8 << 7 | endian);
        bus.registers.set(reg::RB_COPY_DEST_BASE, address);
        bus.registers
            .set(reg::RB_COPY_DEST_PITCH, WIDTH | (height << 16));
        bus.registers.set(reg::RB_COLOR_CLEAR, color);
        let full = vk::Rect2D::default().extent(vk::Extent2D {
            width: WIDTH,
            height: HEIGHT,
        });
        renderer
            .clear_rect(&mut bus, target, full, true, false)
            .unwrap();
        for (i, v) in [x, 0, right, 0, right, height].into_iter().enumerate() {
            bus.write_physical(0x1000 + i as u32 * 4, (v as f32 - 0.5).to_bits());
        }
        renderer.draw(&mut bus, &draw).unwrap();
    }
    let words = [
        1 << 31 | (WIDTH / 32) << 22 | FETCH_TYPE_TEXTURE,
        BASE | FORMAT_8_8_8_8,
        (WIDTH - 1) | ((HEIGHT - 1) << 13),
        (1 << 3 | 2 << 6 | 3 << 9) << 1,
        0,
        TEXTURE_DIMENSION_2D << 9,
    ];
    let parts = renderer.texture_parts(&FetchConstant::decode(&words), BASE);
    assert!(matches!(parts, TextureParts::Cells(ref cells) if cells == &[(TILE, [32, 0])]));
    renderer.texture_words(&mut bus, words).unwrap();
    assert_eq!(renderer.resolved.contains_key(&TILE), tile_endian != 0);
    assert_eq!(bus.has_gpu_read(TILE, 4096), tile_endian == 0);
    renderer.materialize_gpu_read(&mut bus, TILE);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let pixel = BASE + 4 * tiling::tiled_offset(x, y, WIDTH, 4);
            let changed = (48..64).contains(&x) && y < 32;
            assert_eq!(
                bus.read_physical(pixel),
                if changed { NEW } else { OLD },
                "({x},{y})"
            );
        }
    }
}
