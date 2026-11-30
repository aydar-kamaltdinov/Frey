// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Debugging (env FREY_CHECK_MIPS=1, with FREY_CPU_TEXTURE_DECODE=1): checks where a DXT
//! texture's mip levels lie in guest memory before the renderer reads them for native BC
//! textures. Level n is read at SQ_TEX_5 MIP_ADDRESS (level 1) plus the sizes of the levels
//! before it, each level's width and height in blocks aligned to 32 and rounded up to a power
//! of two, its bytes aligned to 4 KiB (freedreno's a2xx layout: `fd2_layout_resource`,
//! `fdl2_pitch`; MIP_ADDRESS = level 1's offset in `fd2_emit.c`), tiled as the base level.
//! Each level is decoded and compared with the level before it shrunk 2×2: a right place gives
//! a small difference, a wrong one noise.

use frey_gpu::bus::GpuBus;
use frey_gpu::compressed;
use frey_gpu::tiling;

/// One level checked: level, width, height, mean absolute difference per channel (0-255)
pub(crate) type LevelCheck = (u32, u32, u32, f64);

/// Width or height in blocks of a level's place: aligned to 32 blocks, a power of two
pub(crate) fn place_blocks(texels: u32) -> u32 {
    texels
        .div_ceil(4)
        .max(1)
        .next_multiple_of(32)
        .next_power_of_two()
}

/// Bytes a level's place takes (`place_blocks` squared by the element, 4 KiB aligned)
pub(crate) fn level_bytes(width: u32, height: u32, element: u32) -> u32 {
    (place_blocks(width) * place_blocks(height) * element).next_multiple_of(4096)
}

/// Checks levels 1.. of a DXT texture whose base level `base` (RGBA, `width`×`height`) was
/// decoded; stops before the packed tail (levels of 16 texels and less) when PACKED_MIPS is set
pub(crate) fn check(
    bus: &mut dyn GpuBus,
    words: &[u32; 6],
    format: u32,
    endian: u32,
    tiled: bool,
    base: &[u8],
    width: u32,
    height: u32,
) -> Vec<LevelCheck> {
    let Some(element) = compressed::block_bytes(format) else {
        return Vec::new();
    };
    let mip_address = frey_gpu::bus::physical_address(words[5] & !0xFFF);
    let stored = (words[4] >> 6) & 0xF;
    let packed = words[5] & (1 << 11) != 0;
    // SQ_TEX_3 MIP_FILTER 2: base map only, the levels are never read (their address may be
    // anything: Forza's ground texture at 06736000 points at other data)
    let base_only = (words[3] >> 23) & 3 == 2;
    if mip_address == 0 || stored == 0 || base_only {
        return Vec::new();
    }
    let mut results = Vec::new();
    let (mut previous, mut pw, mut ph) = (base.to_vec(), width, height);
    let mut offset = 0u32;
    for level in 1..=stored {
        let (lw, lh) = ((width >> level).max(1), (height >> level).max(1));
        if packed && lw.min(lh) <= 16 {
            break;
        }
        let pitch = place_blocks(lw);
        let rows = place_blocks(lh);
        let mut bytes = vec![0u8; (pitch * rows * element) as usize];
        bus.read_bytes(mip_address + offset, &mut bytes);
        compressed::swap_endian(&mut bytes, endian);
        let (bx_count, by_count) = (lw.div_ceil(4), lh.div_ceil(4));
        let mut texels = vec![0u8; (lw * lh * 4) as usize];
        for by in 0..by_count {
            for bx in 0..bx_count {
                let index = if tiled {
                    tiling::tiled_offset(bx, by, pitch, element)
                } else {
                    by * pitch + bx
                } as usize;
                let Some(block) =
                    bytes.get(index * element as usize..(index + 1) * element as usize)
                else {
                    continue;
                };
                for (i, texel) in compressed::decode_block(format, block).iter().enumerate() {
                    let (x, y) = (bx * 4 + i as u32 % 4, by * 4 + i as u32 / 4);
                    if x < lw && y < lh {
                        let at = ((y * lw + x) * 4) as usize;
                        texels[at..at + 4].copy_from_slice(texel);
                    }
                }
            }
        }
        // The level before shrunk 2×2 (clamped at its edges)
        let mut total = 0u64;
        for y in 0..lh {
            for x in 0..lw {
                for c in 0..4 {
                    let mut sum = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (sx, sy) = ((2 * x + dx).min(pw - 1), (2 * y + dy).min(ph - 1));
                        sum += previous[((sy * pw + sx) * 4 + c) as usize] as u32;
                    }
                    let expected = (sum + 2) / 4;
                    total += (expected as i64 - texels[((y * lw + x) * 4 + c) as usize] as i64)
                        .unsigned_abs();
                }
            }
        }
        // Debugging (env FREY_CHECK_MIPS_DUMP=<dir>[,<hex address>]): the level found and the one
        // before it, as <address>-<level>-<w>x<h>-{found,before}.rgba
        if let Ok(spec) = std::env::var("FREY_CHECK_MIPS_DUMP") {
            let (directory, only) = spec
                .split_once(',')
                .map_or((spec.as_str(), None), |(d, a)| {
                    (d, u32::from_str_radix(a, 16).ok())
                });
            let base_address = frey_gpu::bus::physical_address(words[1] & !0xFFF);
            if only.is_none_or(|a| a == base_address) {
                let _ = std::fs::write(
                    format!("{directory}/{base_address:08x}-{level}-{lw}x{lh}-found.rgba"),
                    &texels,
                );
                let _ = std::fs::write(
                    format!("{directory}/{base_address:08x}-{level}-{pw}x{ph}-before.rgba"),
                    &previous,
                );
            }
        }
        results.push((level, lw, lh, total as f64 / (lw * lh * 4) as f64));
        offset += level_bytes(lw, lh, element);
        (previous, pw, ph) = (texels, lw, lh);
    }
    results
}
