// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::*;
use crate::context::{Buffer, Context};
use crate::xenos_formats::{pack_written_back_texel, FORMAT_4_4_4_4, FORMAT_5_6_5};

/// What memory holds outside the stored rectangle
const UNTOUCHED: u8 = 0xA5;
const FORMAT_1_5_5_5: u32 = 3;
const FORMAT_8_8_8_8: u32 = 6;

/// The rectangle stored by the CPU, texel by texel
fn stored_by_cpu(pass: Pass, texels: &[u8], memory: &mut [u8]) {
    let (image, guest) = (pass.image_bytes as usize, pass.guest_bytes as usize);
    let base = (pass.target_word * WORD_BYTES) as usize;
    frey_gpu::compressed::swap_endian(&mut memory[base..], pass.endian);
    for row in 0..pass.height {
        for column in 0..pass.width {
            let (x, y) = (pass.x + column, pass.y + row);
            let element = if pass.tiled {
                frey_gpu::tiling::tiled_offset(x, y, pass.pitch, pass.guest_bytes)
            } else {
                y * pass.pitch + x
            } as usize;
            let from = (row * pass.width + column) as usize * image;
            let to = base + element * guest;
            let out = &mut memory[to..to + guest];
            pack_written_back_texel(pass.format, pass.swap, &texels[from..from + image], out);
            if pass.swap && image == 4 && guest == 4 {
                out.swap(0, 2);
            }
        }
    }
    frey_gpu::compressed::swap_endian(&mut memory[base..], pass.endian);
}

fn mapped(buffer: &mut Buffer, bytes: usize) -> &mut [u8] {
    // SAFETY: a coherent mapping of `bytes` this test alone uses, between submissions
    unsafe { std::slice::from_raw_parts_mut(buffer.mapped.unwrap(), bytes) }
}

#[test]
#[ignore = "requires an available headless Vulkan device with compute"]
fn every_layout_matches_the_cpu_and_leaves_its_neighbours() {
    const MEMORY_BYTES: usize = 1 << 20;
    const SOURCE_BYTES: usize = 1 << 18;
    let context = Context::new().expect("headless Vulkan required");
    let mut store = ResolveStore::new(context.vk(), vk::PipelineCache::null()).unwrap();
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let mut source = context.buffer(SOURCE_BYTES as u64, usage, true).unwrap();
    let mut target = context.buffer(MEMORY_BYTES as u64, usage, true).unwrap();
    for (at, byte) in mapped(&mut source, SOURCE_BYTES).iter_mut().enumerate() {
        *byte = (at as u32).wrapping_mul(0x9E37_79B1).to_le_bytes()[3];
    }
    let formats = [
        (1, 1, 2),
        (2, 2, 24),
        (4, 1, 2),
        (4, 2, FORMAT_5_6_5),
        (4, 2, FORMAT_4_4_4_4),
        (4, 2, FORMAT_1_5_5_5),
        (4, 4, FORMAT_8_8_8_8),
        (8, 8, 26),
        (16, 16, 38),
    ];
    // Whole surface, a band, and edges inside a word
    let areas = [
        (0, 0, 64, 40, 64),
        (8, 16, 40, 8, 96),
        (3, 5, 30, 13, 64),
        (1, 0, 1, 1, 32),
    ];
    let mut checked = 0;
    for (image_bytes, guest_bytes, format) in formats {
        for (x, y, width, height, pitch) in areas {
            for options in 0..16 {
                let pass = Pass {
                    source_word: 4,
                    target_word: 1024,
                    x,
                    y,
                    width,
                    height,
                    pitch,
                    image_bytes,
                    guest_bytes,
                    format,
                    endian: options & 3,
                    tiled: options & 4 != 0,
                    swap: options & 8 != 0,
                };
                mapped(&mut target, MEMORY_BYTES).fill(UNTOUCHED);
                let whole = |buffer: &Buffer, range: usize| Region {
                    buffer: buffer.buffer,
                    offset: 0,
                    range: range as u64,
                };
                let record = store
                    .prepare(
                        context.vk(),
                        whole(&source, SOURCE_BYTES),
                        whole(&target, MEMORY_BYTES),
                        pass,
                    )
                    .unwrap();
                context
                    .submit_and_wait(|device, command| {
                        record(device, command);
                        let to_host = vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::HOST_READ);
                        // SAFETY: outside rendering
                        unsafe {
                            device.cmd_pipeline_barrier(
                                command,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::HOST,
                                vk::DependencyFlags::empty(),
                                &[to_host],
                                &[],
                                &[],
                            );
                        }
                    })
                    .unwrap();
                let mut expected = vec![UNTOUCHED; MEMORY_BYTES];
                let texels = &mapped(&mut source, SOURCE_BYTES)[(4 * WORD_BYTES) as usize..];
                stored_by_cpu(pass, texels, &mut expected);
                let wrong = mapped(&mut target, MEMORY_BYTES)
                    .iter()
                    .zip(&expected)
                    .position(|(stored, expected)| stored != expected);
                assert_eq!(wrong, None, "{pass:?}");
                checked += 1;
            }
        }
    }
    assert_eq!(checked, formats.len() * areas.len() * 16);
    store.destroy(context.vk());
    context.destroy_buffer(&source);
    context.destroy_buffer(&target);
}
