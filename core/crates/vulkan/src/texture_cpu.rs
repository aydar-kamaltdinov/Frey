// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! CPU decoding of Xenos texture faces into RGBA8. Format constants and tiled offsets come
//! from Frey's `xenos_formats` and `frey_gpu` modules. The caller has already applied endian
//! swaps and checked the source and destination sizes. Each thread writes disjoint texel
//! rows, including a partial final block row, with no dependency on Vulkan object lifetime.

use frey_gpu::tiling;

use crate::xenos_formats::{
    FORMAT_1_5_5_5, FORMAT_24_8, FORMAT_2_10_10_10, FORMAT_4_4_4_4, FORMAT_5_6_5, FORMAT_8_8,
};

/// Texture decoding for large uploads on this many threads (env FREY_DECODE_THREADS)
const DECODE_THREADS: usize = 4;

fn decode_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("FREY_DECODE_THREADS")
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(DECODE_THREADS)
            .max(1)
    })
}
/// Blocks (or texels) from which a texture's decoding is split over threads
const PARALLEL_DECODE_BLOCKS: u32 = 16 * 1024;

/// Dimensions and addressing of one texture level, in source blocks and output texels.
pub(crate) struct Level {
    pub(crate) tiled: bool,
    pub(crate) format: u32,
    pub(crate) tail: (u32, u32),
    pub(crate) pitch_blocks: u32,
    pub(crate) element: u32,
    pub(crate) block: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) blocks_x: u32,
    pub(crate) blocks_y: u32,
}

impl Level {
    /// Writes consecutive faces to RGBA8 output. Source faces start `stride` bytes apart.
    pub(crate) fn decode_faces(&self, source: &[u8], stride: usize, texels: &mut [u8]) {
        let face_texels = (self.width * self.height * 4) as usize;
        debug_assert_eq!(texels.len() % face_texels, 0);
        let threads = if self.blocks_x * self.blocks_y >= PARALLEL_DECODE_BLOCKS {
            decode_threads().min(self.blocks_y as usize) as u32
        } else {
            1
        };
        for (face, texels) in texels.chunks_exact_mut(face_texels).enumerate() {
            self.decode_face(&source[face * stride..], texels, threads);
        }
    }

    fn decode_face(&self, source: &[u8], texels: &mut [u8], threads: u32) {
        if threads == 1 {
            self.decode_rows(source, texels, 0, self.blocks_y);
            return;
        }
        let per_thread = self.blocks_y.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut rest = texels;
            let mut first = 0;
            while first < self.blocks_y {
                let last = (first + per_thread).min(self.blocks_y);
                let pixel_rows = (last * self.block).min(self.height) - first * self.block;
                let bytes = (pixel_rows * self.width * 4) as usize;
                let (mine, after) = std::mem::take(&mut rest).split_at_mut(bytes);
                rest = after;
                scope.spawn(move || self.decode_rows(source, mine, first, last));
                first = last;
            }
        });
    }

    /// Decodes block rows `first..last` of `source` into `texels`, which starts at the first
    /// texel row of block row `first`
    fn decode_rows(&self, source: &[u8], texels: &mut [u8], first: u32, last: u32) {
        let Level {
            tiled,
            format,
            tail: (tail_x, tail_y),
            pitch_blocks,
            element,
            block,
            width,
            height,
            blocks_x,
            ..
        } = *self;
        let fetch_format = format;
        for by in first..last {
            for bx in 0..blocks_x {
                let index = if tiled {
                    tiling::tiled_offset(bx + tail_x, by + tail_y, pitch_blocks, element)
                } else {
                    by * pitch_blocks + bx
                } as usize;
                let data = &source[index * element as usize..(index + 1) * element as usize];
                if element == 1 {
                    // 8: its one channel in every component, before the fetch swizzle. Fable
                    // II's font (identity swizzle) is white with the glyphs in alpha this way,
                    // red on black boxes with the value in X alone; NFS MW's movie planes
                    // (XXX1) read the same either way
                    let at = (((by - first) * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[data[0]; 4]);
                    continue;
                }
                if fetch_format == FORMAT_8_8 {
                    // X in the low byte after the endian swap (component 0 lowest)
                    let at = (((by - first) * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[data[0], data[1], 0, 0xFF]);
                    continue;
                }
                if fetch_format == FORMAT_1_5_5_5 {
                    // X in the low five bits, as packed vertex formats; W the top bit
                    let value = u16::from_le_bytes([data[0], data[1]]) as u32;
                    let five = |shift: u32| (((value >> shift) & 31) * 255 / 31) as u8;
                    let at = (((by - first) * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[
                        five(0),
                        five(5),
                        five(10),
                        if value & 0x8000 != 0 { 255 } else { 0 },
                    ]);
                    continue;
                }
                if fetch_format == FORMAT_5_6_5 {
                    // X in the low five bits, Y the middle six, Z the top five: the channel
                    // order of 1:5:5:5 and 4:4:4:4 (component 0 lowest); no W, read as 1.
                    // DOOM 3 BFG's 128x128 tables in its lit passes
                    let value = u16::from_le_bytes([data[0], data[1]]) as u32;
                    let at = (((by - first) * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[
                        ((value & 31) * 255 / 31) as u8,
                        (((value >> 5) & 63) * 255 / 63) as u8,
                        (((value >> 11) & 31) * 255 / 31) as u8,
                        0xFF,
                    ]);
                    continue;
                }
                if fetch_format == FORMAT_4_4_4_4 {
                    // X in the low four bits, then Y and Z, W the top four: the channel order
                    // of 1:5:5:5 (Mesa's fd2_util.c gives both formats in component order)
                    let value = u16::from_le_bytes([data[0], data[1]]) as u32;
                    let four = |shift: u32| (((value >> shift) & 15) * 17) as u8;
                    let at = (((by - first) * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[four(0), four(4), four(8), four(12)]);
                    continue;
                }
                if fetch_format == FORMAT_2_10_10_10 {
                    // X in the low ten bits (component 0 lowest, as the vertex format), W the
                    // top two; kept to 8 bits a channel like every memory texture here
                    let value = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
                    let ten = |shift: u32| (((value >> shift) & 0x3FF) * 255 / 0x3FF) as u8;
                    let at = (((by - first) * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[
                        ten(0),
                        ten(10),
                        ten(20),
                        ((value >> 30) * 255 / 3) as u8,
                    ]);
                    continue;
                }
                if fetch_format == FORMAT_24_8 {
                    // Depth 24 (high bits) and stencil 8: depth is not emulated yet, so its top
                    // 8 bits stand for it in every channel (counted in the report)
                    let at = (((by - first) * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[data[0], data[0], data[0], 0xFF]);
                    continue;
                }
                if block == 1 {
                    // 8:8:8:8 after the endian swap: X in the least significant byte, as packed
                    // vertex formats (component 0 lowest); D3D's ARGB textures read it through
                    // a ZYXW fetch swizzle. NFS MW's car livery template is blue this way.
                    let at = (((by - first) * width + bx) * 4) as usize;
                    texels[at..at + 4].copy_from_slice(&[data[0], data[1], data[2], data[3]]);
                    continue;
                }
                let decoded = frey_gpu::compressed::decode_block(fetch_format, data);
                for (i, texel) in decoded.iter().enumerate() {
                    let (x, y) = (bx * 4 + i as u32 % 4, by * 4 + i as u32 / 4);
                    if x < width && y < height {
                        let at = (((y - first * 4) * width + x) * 4) as usize;
                        texels[at..at + 4].copy_from_slice(texel);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_gpu::compressed::FORMAT_DXT1;

    #[test]
    fn decoding_partial_block_rows_matches_the_serial_path() {
        let level = Level {
            tiled: false,
            format: FORMAT_DXT1,
            tail: (0, 0),
            pitch_blocks: 2,
            element: 8,
            block: 4,
            width: 7,
            height: 9,
            blocks_x: 2,
            blocks_y: 3,
        };
        // Two solid BC1 blocks in each row. Width and height truncate their right and bottom edges.
        let mut source = Vec::new();
        for endpoint in [0xf800u16, 0x001f, 0x07e0] {
            for _ in 0..2 {
                source.extend(endpoint.to_le_bytes());
                source.extend([0; 6]);
            }
        }
        let mut serial = vec![0; 7 * 9 * 4];
        let mut parallel = serial.clone();
        level.decode_faces(&source, source.len(), &mut serial);
        level.decode_face(&source, &mut parallel, 3);
        assert_eq!(parallel, serial);
        for (index, texel) in parallel.chunks_exact(4).enumerate() {
            let expected = match index / 7 {
                0..=3 => [255, 0, 0, 255],
                4..=7 => [0, 0, 255, 255],
                _ => [0, 255, 0, 255],
            };
            assert_eq!(texel, expected);
        }
    }
}
