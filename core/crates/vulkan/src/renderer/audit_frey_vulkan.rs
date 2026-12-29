// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

struct Bus {
    registers: frey_gpu::registers::Registers,
}
impl GpuBus for Bus {
    fn read_physical(&mut self, _: u32) -> u32 {
        0
    }
    fn write_physical(&mut self, _: u32, _: u32) {}
    fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
        &mut self.registers
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn linear_r8_refresh_keeps_the_snapshot_and_skips_row_padding() {
    const BASE: u32 = 0x200_000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = frey_gpu::replay::ReplayBus::default();
    // Two rows of four texels at a pitch of 32. Padding must never become row two.
    let words = [
        FETCH_TYPE_TEXTURE | (1 << 22),
        BASE | frey_gpu::texture::FORMAT_8,
        3 | (1 << 13),
        0,
        0,
        TEXTURE_DIMENSION_2D << 9,
    ];
    renderer.texture_words(&mut bus, words).unwrap();
    bus.write_physical(BASE, 0x0102_0304);
    bus.write_physical(BASE + 4, u32::MAX);
    bus.write_physical(BASE + 32, 0x0506_0708);
    renderer.texture_words(&mut bus, words).unwrap();
    bus.write_physical(BASE, 0);
    renderer.finish().unwrap();
    let texture = renderer.textures.values().next().unwrap();
    let pixels = renderer
        .context
        .read_image(&texture.image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .unwrap();
    assert_eq!(pixels, [1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn fixed_cube_from_guest_memory_keeps_its_texel_format() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = Bus {
        registers: Default::default(),
    };
    let words = [
        FETCH_TYPE_TEXTURE | (4 << 22) | (1 << 31),
        0x200000 | FORMAT_16,
        127 | (127 << 13),
        0,
        0,
        TEXTURE_DIMENSION_CUBE << 9,
    ];
    for (index, word) in words.into_iter().enumerate() {
        bus.registers.set(reg::FETCH_CONSTANTS + index as u32, word);
    }
    let view = renderer.texture(&mut bus, 0).unwrap();
    let texture = renderer.textures.values().next().unwrap();
    assert_eq!(texture.image.format, vk::Format::R16_UNORM);
    assert_eq!(texture.bytes, 6 * 128 * 128 * 2);
    assert_eq!(renderer.texture(&mut bus, 0).unwrap(), view);
    renderer.finish().unwrap();
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn resolved_cube_replaces_an_image_when_its_face_size_changes() {
    const BASE: u32 = 0x200_000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let add_faces = |renderer: &mut VulkanRenderer, size: u32, format| {
        let bytes = texel_bytes(format);
        let stride = (size * size * bytes).next_multiple_of(CUBE_FACE_ALIGNMENT);
        for face in 0..crate::context::CUBE_FACES {
            let base = BASE + face * stride;
            let image = renderer
                .context
                .image(
                    size,
                    size,
                    format,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageAspectFlags::COLOR,
                )
                .unwrap();
            renderer.clear_new_image(image.image);
            renderer.resolved_writes += 1;
            let source = Resolved::new(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                renderer.resolved_writes,
                Layout {
                    base,
                    pitch: size,
                    height: size,
                    texel_bytes: bytes,
                },
            );
            if let Some(old) = renderer.resolved.insert(base, source) {
                renderer.discard_image(old.image);
            }
        }
    };

    add_faces(&mut renderer, 16, vk::Format::R8G8B8A8_UNORM);
    let old_view = renderer.resolved_cube(BASE, 16).unwrap().unwrap();
    let old_image = renderer.resolved_cubes[&BASE].image.image;
    let old_faces = renderer.resolved_cubes[&BASE].faces;
    renderer.flush().unwrap();

    // Shrink first so a regression cannot submit a render area bigger than the
    // cached attachment. The old cube's first copy may still be in flight.
    add_faces(&mut renderer, 8, vk::Format::R8G8B8A8_UNORM);
    let resized_view = renderer.resolved_cube(BASE, 8).unwrap().unwrap();
    assert_eq!(renderer.resolved_cubes[&BASE].image.width, 8);
    assert_ne!(resized_view, old_view);
    assert_eq!(renderer.resolved_cubes.len(), 1);
    assert_eq!(renderer.garbage.attachment_views, old_faces);
    assert!(
        renderer
            .garbage
            .images
            .iter()
            .any(|image| image.image == old_image),
        "the previous cube must survive until the current submission retires"
    );
    let copies = renderer.passes_begun[1];
    assert_eq!(renderer.resolved_cube(BASE, 8).unwrap(), Some(resized_view));
    assert_eq!(renderer.passes_begun[1], copies);

    // The old cube cannot stand in for a missing face. A new version of that
    // face needs just its own layer refreshed, preserving the other five.
    let last = BASE + (crate::context::CUBE_FACES - 1) * CUBE_FACE_ALIGNMENT;
    let mut face = renderer.resolved.remove(&last).unwrap();
    assert_eq!(renderer.resolved_cube(BASE, 8).unwrap(), None);
    renderer.resolved_writes += 1;
    face.version = renderer.resolved_writes;
    renderer.resolved.insert(last, face);
    assert_eq!(renderer.resolved_cube(BASE, 8).unwrap(), Some(resized_view));
    assert_eq!(renderer.passes_begun[1], copies + 1);

    add_faces(&mut renderer, 32, vk::Format::R8G8B8A8_UNORM);
    assert_ne!(
        renderer.resolved_cube(BASE, 32).unwrap(),
        Some(resized_view)
    );
    assert_eq!(renderer.resolved_cubes[&BASE].image.width, 32);
    // Same size, new format. At 128x128 the six R16 faces are 32 KiB apart.
    add_faces(&mut renderer, 128, vk::Format::R8G8B8A8_UNORM);
    let rgba = renderer.resolved_cube(BASE, 128).unwrap().unwrap();
    add_faces(&mut renderer, 128, vk::Format::R16_UNORM);
    let fixed = renderer.resolved_cube(BASE, 128).unwrap().unwrap();
    assert_ne!(rgba, fixed);
    assert_eq!(
        renderer.resolved_cubes[&BASE].image.format,
        vk::Format::R16_UNORM
    );
    let copies = renderer.passes_begun[1];
    assert_eq!(renderer.resolved_cube(BASE, 128).unwrap(), Some(fixed));
    assert_eq!(renderer.passes_begun[1], copies);
    renderer.finish().unwrap();
}

/// A 128×128 texture with a 64×64 cell resolved to the address of its tile (1, 1): the
/// cell is named with its place; an output that wrote whole rows from a block on is not
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_texture_names_the_cells_resolved_at_whole_tiles_inside_it() {
    const WIDTH: u32 = 128;
    const A: u32 = 0x10_0000;
    const TILE_BYTES: u32 = 4096;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let add = |renderer: &mut VulkanRenderer, base, height, extent: [u32; 2]| {
        let image = renderer
            .context
            .image(
                WIDTH,
                height,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        let mut output = Resolved::new(
            image,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            1,
            Layout {
                base,
                pitch: WIDTH,
                height,
                texel_bytes: 4,
            },
        );
        output.extent = extent;
        renderer.resolved.insert(base, output);
    };
    let fetch = FetchConstant::decode(&[
        1 << 31,
        A | FORMAT_8_8_8_8,
        (WIDTH - 1) | ((WIDTH - 1) << 13),
        0,
        0,
        0,
    ]);
    // Whole rows from the second block of rows on: rows of the texture, not a cell
    let rows = A + 4 * TILE_BYTES;
    add(&mut renderer, rows, 96, [WIDTH, 96]);
    assert!(!matches!(
        renderer.texture_parts(&fetch, A),
        TextureParts::Cells(_)
    ));
    // Tile (1, 1) of a texture 4 tiles wide
    let cell = A + 5 * TILE_BYTES;
    add(&mut renderer, cell, 96, [64, 64]);
    // A narrower view keeps the same guest stride. The cell starts outside a 32-wide view.
    let view = |width| FetchConstant {
        width,
        pitch: WIDTH,
        ..fetch
    };
    assert!(!matches!(
        renderer.texture_parts(&view(32), A),
        TextureParts::Cells(_)
    ));
    for texture in [fetch, view(96)] {
        let TextureParts::Cells(mut cells) = renderer.texture_parts(&texture, A) else {
            panic!("missing tile for width {}", texture.width);
        };
        cells.sort();
        assert_eq!(cells, vec![(rows, [0, 32]), (cell, [32, 32])]);
    }
    renderer.finish().unwrap();
}

/// A resolved depth image has two views of one guest allocation: numeric depth for
/// depth-format fetches, and stored D24FS8 bytes for an RGBA8 reinterpretation.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_texture_takes_each_block_of_rows_from_the_output_that_wrote_it_last() {
    // Output A: 32×96, rows 0-63 written by it. Output B starts 32 rows into A (its own
    // image: it was resolved before A grew over it) and wrote rows 32-63 of A's memory
    // since. A texture of A's 96 rows: A's rows 0-31, B's 0-31, then rows 64-95 that no
    // output wrote (named; A as it was). Then a parked image holding A's rows 0-31 newer
    // than A, written 20 rows deep in A since: rows 0-19 from A, 20-31 from the parked one
    const WIDTH: u32 = 32;
    const A: u32 = 0x10_0000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let layout = |base, height| Layout {
        base,
        pitch: WIDTH,
        height,
        texel_bytes: 4,
    };
    let block = layout(A, 0).block_bytes();
    let b = A + block;
    let add = |renderer: &mut VulkanRenderer, base, height, written: (u32, u32)| {
        let image = renderer
            .context
            .image(
                WIDTH,
                height,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        let mut output = Resolved::new(
            image,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            1,
            layout(base, height),
        );
        output.stale.remove(written);
        renderer.resolved.insert(base, output);
    };
    add(&mut renderer, b, 32, (b, b + block));
    add(&mut renderer, A, 96, (A, A + 2 * block));
    // B's write after A's: those bytes stale in A
    renderer
        .resolved
        .get_mut(&A)
        .unwrap()
        .stale
        .add((b, b + block));
    let fetch = |height: u32| {
        FetchConstant::decode(&[
            1 << 31,
            A | FORMAT_8_8_8_8,
            (WIDTH - 1) | ((height - 1) << 13),
            0,
            0,
            0,
        ])
    };
    let parts =
        |renderer: &mut VulkanRenderer, height| match renderer.texture_parts(&fetch(height), A) {
            TextureParts::Outputs(parts) => parts,
            TextureParts::Memory => panic!("read from memory"),
            TextureParts::Cells(_) => panic!("cells of a texture"),
        };
    let part = |source, from_y, to_y, rows| Part {
        source: Source::Live(source),
        from_y,
        to_y,
        rows,
    };
    assert_eq!(parts(&mut renderer, 32), vec![part(A, 0, 0, 32)]);
    assert_eq!(
        parts(&mut renderer, 64),
        vec![part(A, 0, 0, 32), part(b, 0, 32, 32)]
    );
    // Rows 64-95 held by no output: A as it was, named in the report
    assert_eq!(parts(&mut renderer, 96), vec![part(A, 0, 0, 96)]);
    assert!(renderer
        .ignored_fetch
        .keys()
        .any(|note| note.contains("32 of 96 rows held by no resolve output")));
    // A parked image of A's first 32 rows wrote them after A; A wrote rows 0-19 again since
    let row = layout(A, 0).row();
    let image = renderer
        .context
        .image(
            WIDTH,
            32,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )
        .unwrap();
    let key = (A, vk::Format::R8G8B8A8_UNORM, WIDTH, 32);
    let mut parked = Resolved::new(
        image,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        2,
        layout(A, 32),
    );
    parked.stale.remove((A, A + block));
    parked.stale.add((A, A + 20 * row));
    renderer.parked.insert(key, parked);
    let a = renderer.resolved.get_mut(&A).unwrap();
    a.stale.add((A + 20 * row, A + block));
    assert_eq!(
        parts(&mut renderer, 64),
        vec![
            part(A, 0, 0, 20),
            Part {
                source: Source::Parked(key),
                from_y: 20,
                to_y: 20,
                rows: 12
            },
            part(b, 0, 32, 32)
        ]
    );
    // B's texture: B itself
    let b_fetch = FetchConstant::decode(&[
        1 << 31,
        b | FORMAT_8_8_8_8,
        (WIDTH - 1) | (31 << 13),
        0,
        0,
        0,
    ]);
    assert!(matches!(
        renderer.texture_parts(&b_fetch, b),
        TextureParts::Outputs(parts) if parts == vec![part(b, 0, 0, 32)]
    ));
}

/// A store that lands right after a vertex buffer's pages are watched must make the cached
/// copy look written at its next use: the copy's version is the one read before the watch
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_store_right_after_the_watch_makes_the_cached_vertex_copy_stale() {
    struct RacingBus {
        registers: frey_gpu::registers::Registers,
        bytes: [u8; 16],
        version: u32,
        watched: bool,
    }
    impl GpuBus for RacingBus {
        fn read_physical(&mut self, _: u32) -> u32 {
            unreachable!("the memory is lent in place")
        }
        fn write_physical(&mut self, _: u32, _: u32) {}
        fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
            &mut self.registers
        }
        fn physical_bytes(&self, _: u32, length: usize) -> Option<&[u8]> {
            self.bytes.get(..length)
        }
        /// The title stores right after the first watch: counted, and the watch ends
        fn watch(&mut self, _: u32, _: u32) {
            if !self.watched {
                self.watched = true;
                self.bytes = [0x22; 16];
                self.version += 1;
            }
        }
        fn range_version(&self, _: u32, _: u32) -> Option<u32> {
            Some(self.version)
        }
    }
    const ADDRESS: u32 = 0x4000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = RacingBus {
        registers: Default::default(),
        bytes: [0x11; 16],
        version: 0,
        watched: false,
    };
    let key = vertex_cache::VertexBufferKey {
        address: ADDRESS,
        endian: 2,
    };
    let mut upload = |bus: &mut RacingBus| {
        renderer
            .upload_vertex_words_looked_up(bus, key.address, key.endian, 4, 4, 0)
            .unwrap()
            .0
    };
    // Twice: a small buffer goes into the cache at its second request
    upload(&mut bus);
    let cached = upload(&mut bus);
    assert!(cached.in_cache);
    let again = upload(&mut bus);
    assert_eq!(
        renderer.vertex_requests[VertexRequest::Rewritten as usize],
        1,
        "the copy made around the store is found written"
    );
    let _ = again;
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn volatile_vertex_upload_observes_writes_within_the_same_submission() {
    struct VertexBus {
        registers: frey_gpu::registers::Registers,
        bytes: [u8; 16],
        version: u32,
        lend: bool,
    }
    impl GpuBus for VertexBus {
        fn read_physical(&mut self, _: u32) -> u32 {
            unreachable!("the memory is lent in place")
        }
        fn write_physical(&mut self, physical: u32, word: u32) {
            assert_eq!(physical, ADDRESS);
            self.bytes[..4].copy_from_slice(&word.to_be_bytes());
            self.version += 1;
        }
        fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
            &mut self.registers
        }
        fn physical_bytes(&self, physical: u32, length: usize) -> Option<&[u8]> {
            assert_eq!(physical, ADDRESS);
            self.lend.then(|| &self.bytes[..length])
        }
        fn read_bytes(&mut self, physical: u32, out: &mut [u8]) {
            assert_eq!(physical, ADDRESS);
            out.copy_from_slice(&self.bytes[..out.len()]);
        }
        fn watch(&mut self, _: u32, _: u32) {
            panic!("volatile uploads compare their bytes instead of watching pages");
        }
        fn range_version(&self, physical: u32, length: u32) -> Option<u32> {
            assert_eq!((physical, length), (ADDRESS, 16));
            Some(self.version)
        }
    }
    const ADDRESS: u32 = 0x4000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = VertexBus {
        registers: Default::default(),
        bytes: [0x11; 16],
        version: 0,
        lend: true,
    };
    let key = vertex_cache::VertexBufferKey {
        address: ADDRESS,
        endian: 2,
    };
    let history = renderer.vertex_rewrites.entry(key).or_default();
    for frame in 1..=4 {
        history.is_volatile(frame, true);
    }
    renderer.frames = 4;
    let submission = renderer.submissions;
    let mut upload = |bus: &mut VertexBus| {
        renderer
            .upload_vertex_words_looked_up(bus, key.address, key.endian, 4, 4, 0)
            .unwrap()
            .0
            .base
    };
    let before = upload(&mut bus);
    assert_eq!(upload(&mut bus), before);
    // A paged bus supplies the same bytes through read_bytes. Exercise both
    // reuse and invalidation on this path with an endian-sensitive value.
    bus.lend = false;
    assert_eq!(upload(&mut bus), before);
    bus.write_physical(ADDRESS, 0x1234_5678);
    let after = upload(&mut bus);
    assert_ne!(after, before);
    assert_eq!(upload(&mut bus), after);
    bus.lend = true;
    assert_eq!(upload(&mut bus), after);
    assert_eq!(renderer.submissions, submission);
    let mapped = renderer.slot.upload.mapped().expect("mapped upload buffer");
    // SAFETY: these words were written by the two uploads in the still-open slot.
    unsafe {
        assert_eq!(
            mapped.cast::<u32>().add(before as usize).read(),
            0x1111_1111
        );
        assert_eq!(mapped.cast::<u32>().add(after as usize).read(), 0x1234_5678);
    }
}

#[test]
fn volatile_slices_retain_disjoint_submeshes_and_subsume_covered_ranges() {
    let mut slices = VolatileSlices::default();
    slices.insert(VolatileCopy {
        base: 100,
        first_word: 0,
        end_word: 6830,
    });
    slices.insert(VolatileCopy {
        base: 200,
        first_word: 6830,
        end_word: 12400,
    });
    slices.insert(VolatileCopy {
        base: 300,
        first_word: 12400,
        end_word: 18684,
    });

    assert_eq!(slices.find_covering(0, 6830).map(|c| c.base), Some(100));
    assert_eq!(slices.find_covering(6830, 12400).map(|c| c.base), Some(200));
    assert_eq!(
        slices.find_covering(12400, 18684).map(|c| c.base),
        Some(300)
    );
    assert!(slices.find_covering(0, 12400).is_none());

    // A full-buffer upload subsumes all three submesh slices.
    slices.insert(VolatileCopy {
        base: 400,
        first_word: 0,
        end_word: 18684,
    });
    assert_eq!(slices.len, 1);
    assert_eq!(slices.find_covering(6830, 12400).map(|c| c.base), Some(400));
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn short_static_vertex_buffer_grows_in_cache_without_per_draw_renting() {
    struct StaticMeshBus {
        registers: frey_gpu::registers::Registers,
        bytes: Vec<u8>,
        version: u32,
    }
    impl GpuBus for StaticMeshBus {
        fn read_physical(&mut self, _: u32) -> u32 {
            unreachable!("the memory is lent in place")
        }
        fn write_physical(&mut self, _: u32, _: u32) {}
        fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
            &mut self.registers
        }
        fn physical_bytes(&self, physical: u32, length: usize) -> Option<&[u8]> {
            let start = (physical - ADDRESS) as usize;
            self.bytes.get(start..start + length)
        }
        fn range_version(&self, _: u32, _: u32) -> Option<u32> {
            Some(self.version)
        }
    }
    const ADDRESS: u32 = 0x0C6D_8000;
    const TOTAL_WORDS: u32 = 16_000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = StaticMeshBus {
        registers: Default::default(),
        bytes: vec![0x5A; TOTAL_WORDS as usize * 4],
        version: 7,
    };
    // First submesh reads 8 500 words -> caches 9 216 words.
    let (first, covers) = renderer
        .upload_vertex_words_looked_up(&mut bus, ADDRESS, 2, TOTAL_WORDS, 8_500, 0)
        .unwrap();
    assert!(first.in_cache);
    assert_eq!(covers, Some(9_216));

    // Second submesh reads words 8 500..11 000 of the unchanged static mesh: must grow the
    // cached copy directly to `TOTAL_WORDS` instead of renting a per-draw part.
    let (grown, grown_covers) = renderer
        .upload_vertex_words_looked_up(&mut bus, ADDRESS, 2, TOTAL_WORDS, 11_000, 8_500)
        .unwrap();
    assert!(grown.in_cache);
    assert_eq!(grown_covers, Some(TOTAL_WORDS));
    assert_eq!(renderer.vertex_requests[VertexRequest::Part as usize], 0);

    // Later submeshes reaching up to `TOTAL_WORDS` hit the grown cache entry directly.
    let (third, _) = renderer
        .upload_vertex_words_looked_up(&mut bus, ADDRESS, 2, TOTAL_WORDS, 15_500, 11_000)
        .unwrap();
    assert!(third.in_cache);
    assert_eq!(third.base, grown.base);
    assert_eq!(renderer.vertex_requests[VertexRequest::Hit as usize], 1);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn depth_resolve_selects_packed_bits_and_preserves_numeric_depth_across_bands() {
    check_depth_resolve_bands(0);
    check_depth_resolve_bands(2);
}

#[derive(Default)]
struct DepthBus {
    registers: frey_gpu::registers::Registers,
}
impl GpuBus for DepthBus {
    fn read_physical(&mut self, _: u32) -> u32 {
        0
    }
    fn write_physical(&mut self, _: u32, _: u32) {}
    fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
        &mut self.registers
    }
    fn range_version(&self, _: u32, _: u32) -> Option<u32> {
        Some(0)
    }
}

fn check_depth_resolve_bands(msaa_mode: u32) {
    const WIDTH: u32 = 32;
    const ROWS: u32 = 32;
    const DESTINATION: u32 = 0x4000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    if msaa_mode != 0 && renderer.context.device.sample_count(msaa_mode) == 1 {
        eprintln!("multisample depth resolve requires FREY_MSAA=1 and hardware support");
        return;
    }
    let mut bus = DepthBus::default();
    for (register, value) in [
        (reg::RB_SURFACE_INFO, WIDTH | (msaa_mode << 16)),
        (reg::RB_COLOR_INFO, 0),
        (reg::RB_DEPTH_INFO, DEPTH_FLOAT | 1),
        (reg::RB_COPY_CONTROL, (1 << 20) | 4),
        (reg::RB_COPY_DEST_BASE, DESTINATION),
        (reg::RB_COPY_DEST_PITCH, WIDTH | ((2 * ROWS) << 16)),
    ] {
        bus.registers.set(register, value);
    }
    let target = renderer.color_target(&mut bus).unwrap();
    let area = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: WIDTH,
            height: ROWS,
        },
    };
    bus.registers.set(reg::RB_DEPTH_CLEAR, 0xE000_00A5); // E4M20 .5, stencil A5.
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
    // The next packet describes only the remaining 32 rows of the same 64-row image.
    // Its source starts at y=0 while its destination starts at y=32.
    bus.registers.set(reg::RB_DEPTH_CLEAR, 0xD000_005A); // E4M20 .25, stencil 5A.
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    bus.registers
        .set(reg::RB_COPY_DEST_BASE, DESTINATION + WIDTH * ROWS * 4);
    bus.registers
        .set(reg::RB_COPY_DEST_PITCH, WIDTH | (ROWS << 16));
    renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
    assert_eq!(renderer.resolved[&DESTINATION].image.height, 2 * ROWS);
    let numeric_view = renderer.resolved[&DESTINATION].image.view;
    let fetch = |bus: &mut DepthBus, format| {
        let words = [
            1 << 22 | FETCH_TYPE_TEXTURE,
            DESTINATION | format,
            (WIDTH - 1) | ((2 * ROWS - 1) << 13),
            (1 << 3 | 2 << 6 | 3 << 9) << 1,
            0,
            1 << 9,
        ];
        for (index, word) in words.into_iter().enumerate() {
            bus.registers.set(reg::FETCH_CONSTANTS + index as u32, word);
        }
    };
    for format in [22, 23] {
        fetch(&mut bus, format);
        assert_eq!(
            renderer.texture(&mut bus, 0).unwrap(),
            numeric_view,
            "format {format}"
        );
    }
    fetch(&mut bus, FORMAT_8_8_8_8);
    let packed_view = renderer.texture(&mut bus, 0).unwrap();
    assert_eq!(renderer.packed_depth[&DESTINATION].image.height, 2 * ROWS);
    assert_eq!(renderer.packed_depth[&DESTINATION].image.view, packed_view);
    assert_ne!(packed_view, numeric_view);
    assert_eq!(
        renderer.resolved[&DESTINATION].version,
        renderer.packed_depth[&DESTINATION].version
    );
    renderer.finish().unwrap();
    let numeric = &renderer.resolved[&DESTINATION];
    let numeric_bytes = renderer
        .context
        .read_image(&numeric.image, numeric.layout)
        .unwrap();
    let packed = &renderer.packed_depth[&DESTINATION];
    let packed_bytes = renderer
        .context
        .read_image(&packed.image, packed.layout)
        .unwrap();
    for (band, (depth, rgba)) in [(0.5f32, [0xA5, 0, 0, 0xE0]), (0.25, [0x5A, 0, 0, 0xD0])]
        .into_iter()
        .enumerate()
    {
        let start = band * (WIDTH * ROWS * 4) as usize;
        let end = start + (WIDTH * ROWS * 4) as usize;
        assert!(
            numeric_bytes[start..end]
                .chunks_exact(4)
                .all(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()) == depth),
            "numeric band {band}"
        );
        assert!(
            packed_bytes[start..end]
                .chunks_exact(4)
                .all(|pixel| pixel == rgba),
            "packed band {band}"
        );
    }
    // Reusing the same allocation for colour must not resurrect the older companion.
    renderer.park(DESTINATION);
    let color = renderer
        .context
        .image(
            WIDTH,
            2 * ROWS,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )
        .unwrap();
    renderer.clear_new_image(color.image);
    let color_view = color.view;
    renderer.resolved_writes += 1;
    // A resolve output appeared or went (`resolved_generation`)
    renderer.resolved_generation += 1;
    let mut output = Resolved::new(
        color,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        renderer.resolved_writes,
        Layout {
            base: DESTINATION,
            pitch: WIDTH,
            height: 2 * ROWS,
            texel_bytes: 4,
        },
    );
    output.stale = Ranges::default();
    renderer.resolved.insert(DESTINATION, output);
    fetch(&mut bus, FORMAT_8_8_8_8);
    assert_eq!(renderer.texture(&mut bus, 0).unwrap(), color_view);
    assert_ne!(color_view, packed_view);
}

/// A colour resolve that takes only the top of a depth resolve's memory parks the numeric
/// depth. An 8:8:8:8 fetch of the whole surface still reads the lower rows from the packed
/// depth (Forza Horizon 2: the car sits in those rows; the colour image there is stale).
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn colour_band_leaves_packed_depth_rows_for_an_8888_fetch() {
    const WIDTH: u32 = 32;
    const ROWS: u32 = 32;
    const DESTINATION: u32 = 0x4000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = DepthBus::default();
    for (register, value) in [
        (reg::RB_SURFACE_INFO, WIDTH),
        (reg::RB_COLOR_INFO, 0),
        (reg::RB_DEPTH_INFO, DEPTH_FLOAT | 1),
        (reg::RB_COPY_CONTROL, (1 << 20) | 4),
        (reg::RB_COPY_DEST_BASE, DESTINATION),
        (reg::RB_COPY_DEST_PITCH, WIDTH | ((2 * ROWS) << 16)),
    ] {
        bus.registers.set(register, value);
    }
    let target = renderer.color_target(&mut bus).unwrap();
    let area = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: WIDTH,
            height: ROWS,
        },
    };
    bus.registers.set(reg::RB_DEPTH_CLEAR, 0xE000_00A5);
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
    let lower_clear = 0xD000_005A;
    bus.registers.set(reg::RB_DEPTH_CLEAR, lower_clear);
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    bus.registers
        .set(reg::RB_COPY_DEST_BASE, DESTINATION + WIDTH * ROWS * 4);
    bus.registers
        .set(reg::RB_COPY_DEST_PITCH, WIDTH | (ROWS << 16));
    renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
    let memory = renderer.resolved[&DESTINATION].memory;
    assert!(renderer.packed_depth[&DESTINATION]
        .memory
        .same_rows(&memory));
    renderer.park(DESTINATION);
    let color = renderer
        .context
        .output_image(
            memory.pitch,
            memory.height,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        )
        .unwrap();
    renderer.clear_new_image(color.image);
    renderer.resolved_generation += 1;
    let output = Resolved::new(
        color,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        renderer.resolved_writes,
        memory,
    );
    renderer.resolved.insert(DESTINATION, output);
    renderer.mark_written(
        DESTINATION,
        vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: WIDTH,
                height: ROWS,
            },
        },
    );
    let words = [
        1 << 22 | (1 << 31) | FETCH_TYPE_TEXTURE,
        DESTINATION | FORMAT_8_8_8_8,
        (WIDTH - 1) | ((2 * ROWS - 1) << 13),
        (1 << 3 | 2 << 6 | 3 << 9) << 1,
        0,
        1 << 9,
    ];
    for (index, word) in words.into_iter().enumerate() {
        bus.registers.set(reg::FETCH_CONSTANTS + index as u32, word);
    }
    let decoded = FetchConstant::decode(&words);
    let TextureParts::Outputs(parts) = renderer.texture_parts(&decoded, DESTINATION) else {
        panic!("depth rows were not stitched into the colour fetch");
    };
    assert!(
        parts.iter().any(|part| {
            matches!(part.source, Source::Packed(DESTINATION)) && part.to_y >= ROWS && part.rows > 0
        }),
        "lower rows stayed on the colour image"
    );
    renderer.texture(&mut bus, 0).unwrap();
    renderer.finish().unwrap();
    let cropped = renderer.cropped.values().next().expect("stitched texture");
    let bytes = renderer
        .context
        .read_image(&cropped.image, cropped.layout)
        .unwrap();
    let split = (WIDTH * ROWS * 4) as usize;
    assert_eq!(bytes.len(), 2 * split);
    assert!(
        bytes[..split]
            .chunks_exact(4)
            .all(|pixel| pixel == [0, 0, 0, 0]),
        "colour rows"
    );
    // Identity 8:8:8:8 puts the low byte (stencil) in red.
    assert!(
        bytes[split..]
            .chunks_exact(4)
            .all(|pixel| pixel == lower_clear.to_le_bytes()),
        "packed depth rows"
    );
}

/// A 2:10:10:10 fetch spans swapped RGBA bytes, a separately resolved 2:10:10:10
/// band and unwritten rows. Only the missing rows may fall back to the cleared base.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn mixed_resolve_bands_preserve_each_word_for_a_2101010_fetch() {
    const WIDTH: u32 = 32;
    const ROWS: u32 = 32;
    const BASE: u32 = 0x4000;
    const MIDDLE: u32 = BASE + WIDTH * ROWS * 4;
    const RGBA: vk::Format = vk::Format::R8G8B8A8_UNORM;
    const PACKED: vk::Format = vk::Format::A2B10G10R10_UNORM_PACK32;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = frey_gpu::replay::ReplayBus::default();
    bus.registers().set(reg::RB_SURFACE_INFO, WIDTH);
    let target = renderer.color_target(&mut bus).unwrap();
    let band = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: WIDTH,
            height: ROWS,
        },
    };
    renderer
        .ensure_resolve_output(BASE, WIDTH, 3 * ROWS, RGBA, 4, false, false)
        .unwrap();
    renderer.resolved.get_mut(&BASE).unwrap().swapped = true;
    renderer
        .ensure_resolve_output(MIDDLE, WIDTH, ROWS, PACKED, 4, false, false)
        .unwrap();

    // Warm the cache with just the top band, resolve opaque red into the separate
    // image, then overwrite those rows in the base. The last band stays untouched.
    for (address, y, clear, middle) in [
        (BASE, 0, 0xA65C_3412, 0u32),
        (MIDDLE, 0, 0xFF00_00FF, 0xC000_03FF),
        (BASE, ROWS as i32, 0x628B_CDEF, 0x62EF_CD8B),
    ] {
        bus.registers().set(reg::RB_COLOR_CLEAR, clear);
        renderer
            .clear_rect(&mut bus, target, band, true, false)
            .unwrap();
        renderer.target_rows(target, ROWS).unwrap();
        renderer.claim_colour_read(target, band).unwrap();
        renderer
            .transition_rows(target, ROWS, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .unwrap();
        renderer
            .copy_by_drawing(DrawnCopy {
                source: renderer.targets[&target].image.view,
                address,
                layer: None,
                area: vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y },
                    ..band
                },
                delta: [0, -y],
                scale: 1.0,
                gather: crate::copy::Gather::Texel,
                clamp: crate::copy::Clamp::None,
            })
            .unwrap();

        for format in [FORMAT_2_10_10_10, FORMAT_2_10_10_10_AS_16_16_16_16] {
            let words = [
                1 << 31 | 1 << 22 | FETCH_TYPE_TEXTURE,
                BASE | format,
                (WIDTH - 1) | ((3 * ROWS - 1) << 13),
                (1 << 3 | 2 << 6 | 3 << 9) << 1,
                0,
                TEXTURE_DIMENSION_2D << 9,
            ];
            let view = renderer.texture_words(&mut bus, words).unwrap();
            renderer.finish().unwrap();
            let crop = renderer
                .cropped
                .values()
                .find(|crop| crop.image.image == view.image)
                .expect("assembled 2:10:10:10 texture");
            assert_eq!(crop.image.format, PACKED);
            let bytes = renderer
                .context
                .read_image(&crop.image, crop.layout)
                .unwrap();
            let stride = (WIDTH * ROWS * 4) as usize;
            assert_eq!(bytes.len(), 3 * stride);
            for (index, expected) in [0xA612_345C, middle, 0].into_iter().enumerate() {
                for pixel in bytes[index * stride..(index + 1) * stride].chunks_exact(4) {
                    assert_eq!(
                        pixel,
                        expected.to_le_bytes(),
                        "fetch {format}, band {index} after clear {clear:08X}"
                    );
                }
            }
        }
    }
}

/// Predicated tiling side by side: two depth tiles of a narrow EDRAM surface resolved into
/// one destination twice as wide, the second a tile on (Far Cry 3's 1280-wide depth from an
/// 880-wide surface). Both land in one output, the second at its columns.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn depth_tiles_side_by_side_resolve_into_one_wide_output() {
    /// The EDRAM surface's width, one tile; the destination is two
    const SURFACE: u32 = 32;
    const DESTINATION_WIDTH: u32 = 2 * SURFACE;
    const ROWS: u32 = 32;
    const DESTINATION: u32 = 0x4000;
    /// One 32×32 tile of 4-byte elements
    const TILE_BYTES: u32 = 32 * 32 * 4;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = DepthBus::default();
    for (register, value) in [
        (reg::RB_SURFACE_INFO, SURFACE),
        (reg::RB_COLOR_INFO, 0),
        (reg::RB_DEPTH_INFO, DEPTH_FLOAT | 1),
        (reg::RB_COPY_CONTROL, (1 << 20) | 4),
        (reg::RB_COPY_DEST_BASE, DESTINATION),
        (reg::RB_COPY_DEST_PITCH, DESTINATION_WIDTH | (ROWS << 16)),
    ] {
        bus.registers.set(register, value);
    }
    let target = renderer.color_target(&mut bus).unwrap();
    let area = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: SURFACE,
            height: ROWS,
        },
    };
    bus.registers.set(reg::RB_DEPTH_CLEAR, 0xE000_00A5); // E4M20 .5
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
    bus.registers.set(reg::RB_DEPTH_CLEAR, 0xD000_005A); // E4M20 .25
    renderer
        .clear_rect(&mut bus, target, area, false, true)
        .unwrap();
    bus.registers
        .set(reg::RB_COPY_DEST_BASE, DESTINATION + TILE_BYTES);
    renderer.resolve_depth(&mut bus, area, [0, 0]).unwrap();
    assert!(!renderer.resolved.contains_key(&(DESTINATION + TILE_BYTES)));
    let output = &renderer.resolved[&DESTINATION];
    assert_eq!(output.image.width, DESTINATION_WIDTH);
    renderer.finish().unwrap();
    let output = &renderer.resolved[&DESTINATION];
    let bytes = renderer
        .context
        .read_image(&output.image, output.layout)
        .unwrap();
    for (index, texel) in bytes.chunks_exact(4).enumerate() {
        let x = index as u32 % DESTINATION_WIDTH;
        let depth = f32::from_le_bytes(texel.try_into().unwrap());
        let expected = if x < SURFACE { 0.5 } else { 0.25 };
        assert_eq!(
            depth,
            expected,
            "texel ({x}, {})",
            index as u32 / DESTINATION_WIDTH
        );
    }
}

#[test]
fn depth_only_draw_takes_the_open_pass_formats() {
    let scene = TargetKey {
        base: 0,
        pitch: 1120,
        format: 7,
        samples: 2,
        msaa: 0,
    };
    let open = [Some(scene), None, None, None];
    let (targets, count) = depth_only_targets(Some(open));
    assert!(targets == open);
    assert_eq!(count, 1);
    // Not VK_FORMAT_UNDEFINED for the pass's attachment (Turnip lost the colour drawn
    // after such a pipeline in Fable II's scene pass)
    assert_eq!(
        pipeline_attachment_formats(targets, GammaTargets::default())[0],
        vk::Format::R16G16B16A16_SFLOAT
    );
    let (targets, count) = depth_only_targets(None);
    assert!(targets == [None; MAX_TARGETS]);
    assert_eq!(count, 0);
}

/// RB_MODECONTROL DEPTH_ONLY writes no colour: RB_COLOR_INFO is not used (another place,
/// a format no target has), the draw goes into the open pass on its depth image, and
/// without one it opens a pass of depth alone, told apart by the depth's pitch
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn depth_only_draw_stays_in_the_open_pass_on_its_depth() {
    use super::coverage_tests::{constant_color_program, rectangle_bus, rectangle_draw};
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = rectangle_bus(32, 16);
    let pixel = constant_color_program();
    let draw = rectangle_draw(&pixel);
    const DEPTH_BASE: u32 = 100;
    // RB_DEPTHCONTROL ZFUNC (bits 4-6) ALWAYS
    const DEPTH_FUNC_ALWAYS: u32 = 7 << 4;
    // RB_COLOR_INFO left at another EDRAM place, with format 8 (no Vulkan image format)
    const UNUSED_COLOR_BASE: u32 = 200;
    const FORMAT_WITHOUT_IMAGE: u32 = 8;
    bus.registers.set(reg::RB_DEPTH_INFO, DEPTH_BASE);
    bus.registers.set(
        reg::RB_DEPTHCONTROL,
        DEPTH_ENABLE | DEPTH_WRITE | DEPTH_FUNC_ALWAYS,
    );
    renderer.draw(&mut bus, &draw).unwrap();
    let colour_pass = renderer.pass.expect("the colour draw opened a pass");
    let begun = renderer.passes_begun[0];

    // Depth-only, RB_COLOR_INFO at another place with format 8 (no Vulkan format)
    bus.registers.set(reg::RB_MODECONTROL, MODE_DEPTH_ONLY);
    bus.registers.set(
        reg::RB_COLOR_INFO,
        UNUSED_COLOR_BASE | (FORMAT_WITHOUT_IMAGE << 16),
    );
    renderer.draw(&mut bus, &draw).unwrap();
    assert!(
        renderer.pass == Some(colour_pass),
        "stays in the colour pass"
    );
    assert_eq!(renderer.passes_begun[0], begun);
    assert!(renderer
        .targets
        .keys()
        .all(|key| key.base != UNUSED_COLOR_BASE));

    // No open pass: a pass of the depth alone, then another for a depth of another pitch
    renderer.end_pass(PassEnd::Debugging);
    renderer.draw(&mut bus, &draw).unwrap();
    assert!(renderer.pass == Some(([None; MAX_TARGETS], DEPTH_BASE)));
    assert_eq!(renderer.pass_depth, DepthKey::new(DEPTH_BASE, 32, 1, 0));
    bus.registers.set(reg::RB_SURFACE_INFO, 64);
    renderer.draw(&mut bus, &draw).unwrap();
    assert_eq!(renderer.pass_depth, DepthKey::new(DEPTH_BASE, 64, 1, 0));
    assert_eq!(renderer.passes_begun[0], begun + 2);
    assert!(renderer.depth_targets.contains_key(&renderer.pass_depth));

    renderer.finish().unwrap();
}

/// Three copy rectangles are submitted during every tiled pass. The two rectangles
/// outside its scissor must not copy the colour that the active rectangle just cleared.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn tiled_resolve_keeps_scene_when_other_rectangles_are_scissored_out() {
    struct CopyBus {
        registers: frey_gpu::registers::Registers,
        vertices: [u8; 24],
    }
    impl GpuBus for CopyBus {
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
    // gpu-005's homebrew float2 pass-through shader, not game-derived microcode.
    const VERTEX_SHADER: [u32; 15] = [
        0x10011002, 0x00001200, 0xc4000000, 0, 0x1003c200, 0x22000000, 0x00080000, 0x00253b48, 2,
        0xc80f803e, 0, 0xc2000000, 0, 0, 0,
    ];
    const WIDTH: u32 = 32;
    const ROWS: u32 = 32;
    const DESTINATION: u32 = 0x4000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = CopyBus {
        registers: Default::default(),
        vertices: [0; 24],
    };
    for (register, value) in [
        (reg::RB_SURFACE_INFO, WIDTH),
        (reg::RB_COLOR_INFO, 0),
        (reg::RB_MODECONTROL, MODE_COPY),
        (reg::PA_SU_SC_MODE_CNTL, VTX_WINDOW_OFFSET_ENABLE),
        (reg::PA_CL_VTE_CNTL, 0x300),
        (reg::FETCH_CONSTANTS, 0x1003),
        (reg::FETCH_CONSTANTS + 1, (6 << 2) | 2),
        (reg::RB_COPY_CONTROL, (1 << 20) | (1 << 8)),
        (reg::RB_COPY_DEST_PITCH, WIDTH | ((3 * ROWS) << 16)),
        (reg::RB_COPY_DEST_INFO, FORMAT_8_8_8_8 << 7),
    ] {
        bus.registers.set(register, value);
    }
    let draw = Draw {
        opcode: 0,
        initiator: (3 << 16) | (SOURCE_AUTO << 6) | primitive::RECTANGLE_LIST,
        payload: &[],
        vertex_shader: &VERTEX_SHADER,
        pixel_shader: &[],
        vertex_hash: 0,
        pixel_hash: 0,
    };
    let target = renderer.color_target(&mut bus).unwrap();
    let source_rect = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: WIDTH,
            height: ROWS,
        },
    };
    let colors = [0xFF0000FF, 0xFF00FF00, 0xFFFF0000];
    for (pass, color) in colors.into_iter().enumerate() {
        bus.registers.set(reg::RB_COLOR_CLEAR, color);
        renderer
            .clear_rect(&mut bus, target, source_rect, true, false)
            .unwrap();
        bus.registers.set(reg::RB_COLOR_CLEAR, 0xFF000000);
        bus.registers
            .set(reg::PA_SC_WINDOW_SCISSOR_TL, (pass as u32 * ROWS) << 16);
        bus.registers.set(
            reg::PA_SC_WINDOW_SCISSOR_BR,
            (((pass + 1) as u32 * ROWS) << 16) | WIDTH,
        );
        bus.registers.set(
            reg::PA_SC_WINDOW_OFFSET,
            ((-(pass as i32 * ROWS as i32)) as u32 & 0x7FFF) << 16,
        );
        bus.registers.set(
            reg::RB_COPY_DEST_BASE,
            DESTINATION + pass as u32 * WIDTH * ROWS * 4,
        );
        for rectangle in 0..3 {
            let top = (rectangle * ROWS) as f32 - 0.5;
            let bottom = ((rectangle + 1) * ROWS) as f32 - 0.5;
            let coordinates = [
                -0.5,
                top,
                WIDTH as f32 - 0.5,
                top,
                WIDTH as f32 - 0.5,
                bottom,
            ];
            for (bytes, value) in bus.vertices.chunks_exact_mut(4).zip(coordinates) {
                bytes.copy_from_slice(&value.to_be_bytes());
            }
            renderer.draw(&mut bus, &draw).unwrap();
        }
        assert_eq!(
            renderer.resolves,
            pass as u64 + 1,
            "only this pass's rectangle resolves"
        );
    }
    let (width, height, pixels) = renderer.read_resolved(DESTINATION).unwrap();
    assert_eq!((width, height), (WIDTH, 3 * ROWS));
    for (pass, rgba) in [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]]
        .into_iter()
        .enumerate()
    {
        let start = pass * WIDTH as usize * ROWS as usize * 4;
        let end = start + WIDTH as usize * ROWS as usize * 4;
        assert!(
            pixels[start..end]
                .chunks_exact(4)
                .all(|pixel| pixel == rgba),
            "band {pass} keeps its scene colour"
        );
    }
}
/// The game's non-adaptive colour terrain draws one patch at a time and selects its
/// quarter using VGT_INDX_OFFSET. Rebuilding every draw from zero repeats quarter zero.
#[test]
fn quad_patch_expansion_keeps_the_draw_index_offset() {
    let mut bus = Bus {
        registers: Default::default(),
    };
    bus.registers.set(reg::VGT_HOS_CNTL, 1);
    let draw = Draw {
        opcode: 0,
        initiator: (1 << 16) | (SOURCE_AUTO << 6) | primitive::QUAD_PATCH,
        payload: &[],
        vertex_shader: &[],
        pixel_shader: &[],
        vertex_hash: 0,
        pixel_hash: 0,
    };
    for patch in 0..4 {
        bus.registers.set(reg::VGT_INDX_OFFSET, patch);
        let (mut scratch, mut source) = (Vec::new(), Vec::new());
        let (topology, maximum) =
            VulkanRenderer::indices(&mut bus, &draw, &mut scratch, &mut source).unwrap();
        assert_eq!(topology, vk::PrimitiveTopology::TRIANGLE_LIST);
        let v = |j, i| shader::quad_patch_vertex(patch, 1, j, i);
        assert_eq!(
            source,
            [v(0, 0), v(0, 1), v(1, 1), v(0, 0), v(1, 1), v(1, 0)]
        );
        assert_eq!(maximum, Some(v(1, 1)));
    }
}

/// Level 15.0 in continuous mode: 16 segments a side, (S + 1)² vertices a patch.
#[test]
fn continuous_quad_patches_are_tessellated_by_the_level() {
    let mut bus = Bus {
        registers: Default::default(),
    };
    bus.registers.set(reg::VGT_HOS_CNTL, 1);
    bus.registers
        .set(reg::VGT_HOS_MAX_TESS_LEVEL, 15.0f32.to_bits());
    bus.registers.set(reg::VGT_INDX_OFFSET, 2);
    let draw = Draw {
        opcode: 0,
        initiator: (1 << 16) | (SOURCE_AUTO << 6) | primitive::QUAD_PATCH,
        payload: &[],
        vertex_shader: &[],
        pixel_shader: &[],
        vertex_hash: 0,
        pixel_hash: 0,
    };
    let (mut scratch, mut source) = (Vec::new(), Vec::new());
    VulkanRenderer::indices(&mut bus, &draw, &mut scratch, &mut source).unwrap();
    assert_eq!(source.len(), 16 * 16 * 6);
    let v = |j, i| shader::quad_patch_vertex(2, 16, j, i);
    assert_eq!(
        source[..6],
        [v(0, 0), v(0, 1), v(1, 1), v(0, 0), v(1, 1), v(1, 0)]
    );
    assert_eq!(*source.iter().max().unwrap(), v(16, 16));
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn adaptive_triangle_cache_tracks_subdivision_changes() {
    const BASE: u32 = 0x4000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = frey_gpu::replay::ReplayBus::default();
    let r = bus.registers();
    r.set(reg::VGT_HOS_CNTL, TESS_MODE_ADAPTIVE);
    r.set(reg::VGT_HOS_MAX_TESS_LEVEL, 15f32.to_bits());
    r.set(reg::VGT_INDX_OFFSET, 7); // Does not apply to edge factors.
    let draw = Draw {
        opcode: 0,
        initiator: (6 << 16) | (1 << 11) | primitive::TRIANGLE_PATCH,
        payload: &[BASE, 0], // Two triples of little-endian f32 factors.
        vertex_shader: &[],
        pixel_shader: &[],
        vertex_hash: 0,
        pixel_hash: 0,
    };
    let (mut scratch, mut source) = (vec![u32::MAX; 32], Vec::new());
    // The second patch stays at one segment. Reuse both scratch buffers across draws.
    let mut prepare = |edge: f32| {
        bus.write_bytes(BASE, &edge.to_le_bytes());
        let list = renderer
            .prepared_indices(&mut bus, &draw, false, false, &mut scratch, &mut source)
            .unwrap();
        let range = list.range.expect("cached grid");
        (range.first_index, range.count)
    };
    let original = prepare(0.25);
    assert_eq!(original.1, 3 * (2 * 2 + 1));
    assert_eq!(prepare(1.0), original);
    assert_eq!(prepare(1.25).1, 3 * (3 * 3 + 1));
    assert_eq!(prepare(0.5), original);
    assert_eq!(renderer.index_cache.reused, 2);
}

/// Adaptive input supplies four edge factors per quad, not patch numbers.
#[test]
fn adaptive_quad_patch_expansion_counts_four_factors_per_patch() {
    let mut bus = Bus {
        registers: Default::default(),
    };
    bus.registers.set(reg::VGT_HOS_CNTL, TESS_MODE_ADAPTIVE);
    let draw = Draw {
        opcode: 0,
        initiator: (8 << 16) | (SOURCE_AUTO << 6) | primitive::QUAD_PATCH,
        payload: &[],
        vertex_shader: &[],
        pixel_shader: &[],
        vertex_hash: 0,
        pixel_hash: 0,
    };
    let (mut scratch, mut source) = (Vec::new(), Vec::new());
    VulkanRenderer::indices(&mut bus, &draw, &mut scratch, &mut source).unwrap();
    // Factors 0 clamp to the minimum level 0: one segment a side
    let v = |p, j, i| shader::quad_patch_vertex(p, 1, j, i);
    assert_eq!(
        source,
        [
            v(0, 0, 0),
            v(0, 0, 1),
            v(0, 1, 1),
            v(0, 0, 0),
            v(0, 1, 1),
            v(0, 1, 0),
            v(1, 0, 0),
            v(1, 0, 1),
            v(1, 1, 1),
            v(1, 0, 0),
            v(1, 1, 1),
            v(1, 1, 0)
        ]
    );
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn audit_frey_texture_dimension_is_part_of_cache_identity() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = Bus {
        registers: Default::default(),
    };
    let words = [
        FETCH_TYPE_TEXTURE,
        0x1000 | FORMAT_8_8_8_8,
        0,
        (1 << 3 | 2 << 6 | 3 << 9) << 1,
        0,
        1 << 9,
    ];
    for (index, word) in words.into_iter().enumerate() {
        bus.registers.set(reg::FETCH_CONSTANTS + index as u32, word);
    }
    let flat = renderer.texture(&mut bus, 0).unwrap();
    bus.registers
        .set(reg::FETCH_CONSTANTS + 5, TEXTURE_DIMENSION_3D << 9);
    let volume = renderer.texture(&mut bus, 0).unwrap();
    assert_ne!(
        flat, volume,
        "a 3D binding must not reuse the cached 2D image view"
    );
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn restore_float10_changes_the_draw_texture_stamp_and_view() {
    const BASE: u32 = 0x400_000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = frey_gpu::replay::ReplayBus::default();
    let image = renderer
        .context
        .image(
            8,
            8,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )
        .unwrap();
    let numeric = image.view;
    renderer.clear_new_image(image.image);
    let mut output = Resolved::new(
        image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        renderer.resolved_writes,
        Layout {
            base: BASE,
            pitch: 8,
            height: 8,
            texel_bytes: 4,
        },
    );
    output.float10_alias = true;
    renderer.resolved.insert(BASE, output);
    let words = [
        FETCH_TYPE_TEXTURE,
        BASE | FORMAT_2_10_10_10,
        7 | (7 << 13),
        0,
        0,
        TEXTURE_DIMENSION_2D << 9,
    ];
    for (index, word) in words.into_iter().enumerate() {
        bus.registers()
            .set(reg::FETCH_CONSTANTS + index as u32, word);
    }

    let bits = renderer.texture(&mut bus, 0).unwrap();
    let sampled = renderer.texture_stamp(&bus);
    assert_ne!(bits, numeric);
    renderer.float10_restoring = true;
    assert_ne!(renderer.texture_stamp(&bus), sampled);
    assert_eq!(renderer.texture(&mut bus, 0).unwrap(), numeric);
    renderer.float10_restoring = false;
    assert_eq!(renderer.texture_stamp(&bus), sampled);
    assert_eq!(renderer.texture(&mut bus, 0).unwrap(), bits);
    renderer.finish().unwrap();
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn converted_texture_cache_distinguishes_generated_mips() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = frey_gpu::replay::ReplayBus::default();
    for (format, bits) in [(frey_gpu::texture::FORMAT_8, 8), (FORMAT_16, 16)] {
        let target = crate::texture_sign::converted_format([bits; 4]);
        let can_blit = renderer
            .samplers
            .supports_linear_blit(&renderer.context.device, target);
        let mut words = [
            FETCH_TYPE_TEXTURE | (1 << 22) | (1 << 2), // signed red
            0x200_000 | format,
            31 | (31 << 13),
            0,
            0,
            TEXTURE_DIMENSION_2D << 9,
        ];
        let base = renderer.texture_words(&mut bus, words).unwrap();
        words[4] = 3 << 6;
        let chain = renderer.texture_words(&mut bus, words).unwrap();
        let image = renderer
            .textures
            .values()
            .find(|texture| texture.image.image == chain.image)
            .expect("cached image");
        assert_eq!(
            image.image.levels,
            if can_blit { 4 } else { 1 },
            "format {format}"
        );
        assert_eq!(chain.handle != base.handle, can_blit, "format {format}");
        words[4] = 0;
        assert_eq!(
            renderer.texture_words(&mut bus, words).unwrap().handle,
            base.handle
        );
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn memory_texture_memo_survives_unrelated_upload_but_not_guest_write() {
    const BASE: u32 = 0x200_000;
    const REWRITTEN: usize = 2;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = frey_gpu::replay::ReplayBus::default();
    let words = |address| {
        [
            FETCH_TYPE_TEXTURE | (1 << 22),
            address | FORMAT_8_8_8_8,
            31 | (31 << 13),
            (1 << 3 | 2 << 6 | 3 << 9) << 1,
            0,
            TEXTURE_DIMENSION_2D << 9,
        ]
    };
    let first = renderer.texture_words(&mut bus, words(BASE)).unwrap();
    renderer
        .texture_words(&mut bus, words(BASE + 0x10000))
        .unwrap();
    let again = renderer.texture_words(&mut bus, words(BASE)).unwrap();
    assert_eq!(again.handle, first.handle);
    assert_eq!(renderer.texture_memo_hits, 1);

    // Retirement of unrelated images invalidates descriptor sets, but this
    // texture's own image remains live until it is removed from the cache.
    renderer.view_generation += 1;
    renderer.texture_words(&mut bus, words(BASE)).unwrap();
    assert_eq!(renderer.texture_memo_hits, 2);
    renderer.texture_generation += 1;
    renderer.texture_words(&mut bus, words(BASE)).unwrap();
    assert_eq!(renderer.texture_memo_hits, 2);

    bus.write_physical(BASE, 0x1122_3344);
    renderer.texture_words(&mut bus, words(BASE)).unwrap();
    assert_eq!(renderer.texture_memo_hits, 2);
    assert_eq!(renderer.upload_reasons[REWRITTEN], 1);
    renderer.finish().unwrap();
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn memory_texture_memo_survives_only_nonoverlapping_resolves() {
    const BASE: u32 = 0x200_000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = frey_gpu::replay::ReplayBus::default();
    let words = [
        FETCH_TYPE_TEXTURE | (1 << 22),
        BASE | FORMAT_8_8_8_8,
        31 | (31 << 13),
        (1 << 3 | 2 << 6 | 3 << 9) << 1,
        0,
        TEXTURE_DIMENSION_2D << 9,
    ];
    let resolve = |renderer: &mut VulkanRenderer, address| {
        renderer
            .ensure_resolve_output(address, 32, 32, vk::Format::R8G8B8A8_UNORM, 4, false, false)
            .unwrap();
    };
    let memory = renderer.texture_words(&mut bus, words).unwrap();
    resolve(&mut renderer, BASE + 0x10000);
    let again = renderer.texture_words(&mut bus, words).unwrap();
    assert_eq!(again.handle, memory.handle);
    assert_eq!(renderer.texture_memo_hits, 1);

    resolve(&mut renderer, BASE);
    let output = renderer.texture_words(&mut bus, words).unwrap();
    assert_ne!(output.handle, memory.handle);
    assert_eq!(output.handle, renderer.resolved[&BASE].image.view);
    assert_eq!(renderer.texture_memo_hits, 1);
    renderer.finish().unwrap();
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn stacked_resolve_texture_does_not_reuse_a_flat_memoized_view() {
    const BASE: u32 = 0x200_000;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = frey_gpu::replay::ReplayBus::default();
    let image = renderer
        .context
        .image(
            8,
            4,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )
        .unwrap();
    renderer.clear_new_image(image.image);
    renderer.resolved.insert(
        BASE,
        Resolved::new(
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            renderer.resolved_writes,
            Layout {
                base: BASE,
                pitch: 8,
                height: 4,
                texel_bytes: 4,
            },
        ),
    );
    let words = [
        FETCH_TYPE_TEXTURE,
        BASE | FORMAT_8_8_8_8,
        7 | (1 << 13) | (1 << 26), // 8×2 per slice, two stacked slices
        0,
        0,
        TEXTURE_DIMENSION_2D << 9,
    ];
    for (index, word) in words.into_iter().enumerate() {
        bus.registers()
            .set(reg::FETCH_CONSTANTS + index as u32, word);
    }
    let flat = renderer.texture(&mut bus, 0).unwrap();
    assert_eq!(renderer.texture(&mut bus, 0).unwrap(), flat);
    assert_eq!(renderer.texture_memo_hits, 1);
    bus.registers()
        .set(reg::FETCH_CONSTANTS + 1, words[1] | TEXTURE_STACKED);
    let stacked = renderer.texture(&mut bus, 0).unwrap();
    assert_ne!(flat, stacked);
    assert_eq!(stacked, renderer.stacked[&BASE].image.view);
    renderer.finish().unwrap();
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn audit_frey_one_draw_uploads_cannot_switch_slots() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    // The draw's guard flushes only above half capacity, so this starting point is valid.
    renderer.reserve(UPLOAD_BYTES / 2).unwrap();
    let submission = renderer.submissions;
    let constants = renderer
        .reserve(u64::from(shader::UNIFORM_VECTORS) * 16)
        .unwrap();
    renderer.slot.upload.write(constants, &[1, 2, 3, 4]);
    // A texture of half capacity is accepted by texture(); constants already have an offset.
    renderer.preparing_draw = true;
    let result = renderer.reserve(UPLOAD_BYTES / 2);
    // The buffer may be submitted, but the draw holding the earlier offsets is told to
    // start over instead of binding them to the new buffer
    assert!(
        renderer.submissions == submission || (result.is_err() && renderer.restart_draw),
        "later upload switched buffers while earlier offsets still describe the same draw"
    );
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn audit_frey_large_volume_returns_error_without_integer_overflow() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let mut bus = Bus {
        registers: Default::default(),
    };
    let words = [
        FETCH_TYPE_TEXTURE,
        0x1000 | FORMAT_8_8_8_8,
        2047 | (2047 << 11) | (1023 << 22),
        0,
        0,
        TEXTURE_DIMENSION_3D << 9,
    ];
    let fetch = FetchConstant::decode(&words);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        renderer.texture_volume(&mut bus, 0x1000, &words, &fetch)
    }));
    assert!(
        matches!(result, Ok(Err(_))),
        "oversized guest texture must be rejected, not panic"
    );
}

/// Guest memory with one write count for all of it
struct CountedMemory {
    registers: frey_gpu::registers::Registers,
    bytes: Vec<u8>,
    version: u32,
}

impl CountedMemory {
    fn rewrite(&mut self, value: u8) {
        self.bytes.fill(value);
        self.version += 1;
    }
}

impl GpuBus for CountedMemory {
    fn read_physical(&mut self, _: u32) -> u32 {
        unreachable!("the memory is lent in place")
    }
    fn write_physical(&mut self, _: u32, _: u32) {}
    fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
        &mut self.registers
    }
    fn physical_bytes(&self, address: u32, length: usize) -> Option<&[u8]> {
        self.bytes.get(address as usize..address as usize + length)
    }
    fn read_bytes(&mut self, address: u32, out: &mut [u8]) {
        out.copy_from_slice(&self.bytes[address as usize..address as usize + out.len()]);
    }
    fn range_version(&self, _: u32, _: u32) -> Option<u32> {
        Some(self.version)
    }
}

/// Copies a texture, rewrites its memory, has the upload buffer fill during the second copy
/// (`RESTART_DRAW`) and counts the copies made of the rewritten memory, refused one included.
fn copies_after_a_refused_one(polled: bool) -> u64 {
    const ADDRESS: u32 = 0x1000;
    const REWRITTEN: usize = 2;
    /// Too little for the texture: 32x32x8 texels of 4 bytes
    const ROOM_LEFT: u64 = 4096;
    let words = [
        FETCH_TYPE_TEXTURE,
        ADDRESS | FORMAT_8_8_8_8,
        31 | (31 << 11) | (7 << 22),
        0,
        0,
        TEXTURE_DIMENSION_3D << 9,
    ];
    let fetch = FetchConstant::decode(&words);
    let mut bus = CountedMemory {
        registers: Default::default(),
        bytes: vec![0x11; 0x10_0000],
        version: 1,
    };
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");

    renderer
        .texture_volume(&mut bus, ADDRESS, &words, &fetch)
        .unwrap();
    if polled {
        for texture in renderer.textures.values_mut() {
            texture.volatility.volatile_until = u64::MAX;
        }
        // Its first copy as a polled texture takes the hash
        renderer
            .texture_volume(&mut bus, ADDRESS, &words, &fetch)
            .unwrap();
    }
    // A polled texture is looked at once a submission
    renderer.flush().unwrap();
    let before = renderer.upload_reasons[REWRITTEN];

    bus.rewrite(0x22);
    renderer.reserve(UPLOAD_BYTES - ROOM_LEFT).unwrap();
    renderer.preparing_draw = true;
    let refused = renderer.texture_volume(&mut bus, ADDRESS, &words, &fetch);
    assert!(refused.is_err() && renderer.restart_draw);

    // The second try copies it; after that it is current
    renderer
        .texture_volume(&mut bus, ADDRESS, &words, &fetch)
        .unwrap();
    renderer
        .texture_volume(&mut bus, ADDRESS, &words, &fetch)
        .unwrap();
    let copies = renderer.upload_reasons[REWRITTEN] - before;
    renderer.finish().unwrap();
    copies
}

/// The version, or a polled texture's hash, was once kept before the copy was made: with the
/// copy refused, the second try took the old image for current, and it stayed for good.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_texture_whose_copy_was_refused_is_copied_by_the_second_try() {
    assert_eq!(copies_after_a_refused_one(false), 2, "watched");
    assert_eq!(copies_after_a_refused_one(true), 2, "polled");
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_refused_volume_copy_cannot_reuse_a_hash_from_an_expired_polling_window() {
    const ADDRESS: u32 = 0x1000;
    const ORIGINAL: u8 = 0xAA;
    // 16 x 8 x 2 texels, with both row and slice padding.
    let words = [
        FETCH_TYPE_TEXTURE | (1 << 22),
        ADDRESS | FORMAT_8_8_8_8,
        15 | (7 << 11) | (1 << 22),
        0,
        0,
        TEXTURE_DIMENSION_3D << 9,
    ];
    let fetch = FetchConstant::decode(&words);
    let mut bus = CountedMemory {
        registers: Default::default(),
        bytes: vec![0; 0x4000],
        version: 1,
    };
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let upload = |renderer: &mut VulkanRenderer, bus: &mut CountedMemory| {
        renderer.texture_volume(bus, ADDRESS, &words, &fetch)
    };
    upload(&mut renderer, &mut bus).unwrap();
    for value in [1, 2, 3, ORIGINAL] {
        renderer.frames += 1;
        bus.rewrite(value);
        upload(&mut renderer, &mut bus).unwrap();
        renderer.flush().unwrap();
    }
    let history = renderer.textures.values().next().unwrap().volatility;
    assert!(history.is_polled(renderer.frames));
    renderer.frames = history.volatile_until;
    // Regular versioned uploads replace the image while polling is inactive.
    for value in [4, 5, 6] {
        bus.rewrite(value);
        upload(&mut renderer, &mut bus).unwrap();
        renderer.flush().unwrap();
        renderer.frames += 1;
    }
    // Polling resumes with the old bytes, but the upload cannot fit in this slot.
    bus.rewrite(ORIGINAL);
    renderer.reserve(UPLOAD_BYTES).unwrap();
    renderer.preparing_draw = true;
    let refused = upload(&mut renderer, &mut bus);
    assert!(refused.is_err() && renderer.restart_draw);
    renderer.preparing_draw = false;
    upload(&mut renderer, &mut bus).unwrap();
    renderer.finish().unwrap();
    let image = &renderer.textures.values().next().unwrap().image;
    let first_slice = renderer
        .context
        .read_image(image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .unwrap();
    assert_eq!(first_slice[0], ORIGINAL);
}

/// A palette can be rebound shorter than the copy already in the vertex cache.
#[test]
#[ignore = "requires an available headless Vulkan device"]
fn short_vertex_binding_never_reads_the_next_allocation() {
    struct Palette(Bus);
    impl GpuBus for Palette {
        fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
            self.0.registers()
        }
        fn read_physical(&mut self, address: u32) -> u32 {
            let size = self.registers().get(reg::FETCH_CONSTANTS + 1);
            assert!(address < (size & !3), "read past the current binding");
            1 + address / 4
        }
        fn write_physical(&mut self, _: u32, _: u32) {
            unreachable!()
        }
        fn range_version(&self, _: u32, _: u32) -> Option<u32> {
            Some(1)
        }
    }

    let mut renderer = VulkanRenderer::new().unwrap();
    let mut bus = Palette(Bus {
        registers: Default::default(),
    });
    let size = reg::FETCH_CONSTANTS + 1;
    bus.registers().set(size, (4 << 2) | 2);
    let mut full = || {
        renderer
            .upload_vertex_words(&mut bus, 0, 4, 0, true)
            .unwrap()
    };
    full();
    assert!(full().in_cache);

    bus.registers().set(size, (2 << 2) | 2);
    let dump = VulkanRenderer::vertex_words(&mut bus, 0, 4, true).unwrap();
    assert_eq!(dump, [1, 2, 0, 0]);
    for first in [0, 1, 3] {
        let slot = renderer
            .upload_vertex_words(&mut bus, 0, 4, first, true)
            .unwrap();
        assert!(!slot.in_cache);
        let start = slot.base.wrapping_add(first) as usize;
        let mapped = renderer.slot.upload.mapped().unwrap();
        // SAFETY: the upload just wrote first..4 in the current slot.
        let words = unsafe {
            std::slice::from_raw_parts(mapped.cast::<u32>().add(start), 4 - first as usize)
        };
        assert_eq!(words, &dump[first as usize..]);
    }
}
