// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! CPU decoding of Xenos texture faces into RGBA8. Format constants and tiled offsets come
//! from Frey's `xenos_formats` and `frey_gpu` modules. The caller has already applied endian
//! swaps and checked the source and destination sizes. Each thread writes disjoint texel
//! rows, including a partial final block row, with no dependency on Vulkan object lifetime.

pub(crate) mod texels;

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
/// Blocks (or texels) from which a texture's decoding is split over threads: below 256×256
/// uncompressed (or 1024×1024 compressed), spawning OS threads costs more than decoding inline.
const PARALLEL_DECODE_BLOCKS: u32 = 64 * 1024;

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
            // Decode the last band on the calling thread instead of parking it.
            let band = (per_thread * self.block * self.width * 4) as usize;
            for (i, mine) in texels.chunks_mut(band).enumerate() {
                let first = i as u32 * per_thread;
                let last = (first + per_thread).min(self.blocks_y);
                if last == self.blocks_y {
                    self.decode_rows(source, mine, first, last);
                } else {
                    scope.spawn(move || self.decode_rows(source, mine, first, last));
                }
            }
        });
    }

    /// Decodes block rows `first..last` of `source` into `texels`, which starts at the first
    /// texel row of block row `first`
    fn decode_rows(&self, source: &[u8], texels: &mut [u8], first: u32, last: u32) {
        let bytes = self.element as usize;
        if self.block == 1 && bytes == 4 && !matches!(self.format, FORMAT_2_10_10_10 | FORMAT_24_8)
        {
            self.decode_rgba8_rows(source, texels, first, last);
            return;
        }
        let stride = self.width as usize * 4;
        for by in first..last {
            let row = (by - first) as usize * self.block as usize * stride;
            for bx in 0..self.blocks_x {
                let index = if self.tiled {
                    tiling::tiled_offset(
                        bx + self.tail.0,
                        by + self.tail.1,
                        self.pitch_blocks,
                        self.element,
                    )
                } else {
                    (by + self.tail.1) * self.pitch_blocks + bx + self.tail.0
                } as usize;
                let data = &source[index * bytes..(index + 1) * bytes];
                if self.block == 1 {
                    let at = row + bx as usize * 4;
                    texels[at..at + 4].copy_from_slice(&self.rgba(data));
                } else {
                    let decoded = frey_gpu::compressed::decode_block(self.format, data);
                    let columns = (self.width - bx * 4).min(4) as usize;
                    let rows = (self.height - by * 4).min(4) as usize;
                    for (y, line) in decoded.as_chunks::<4>().0.iter().take(rows).enumerate() {
                        let at = row + y * stride + bx as usize * 16;
                        texels[at..at + columns * 4]
                            .copy_from_slice(line[..columns].as_flattened());
                    }
                }
            }
        }
    }

    /// X starts in the low bits after the endian swap. Keep integer truncation, including
    /// 5:6:5 (different rounding from a BC palette). Replicate 8-bit glyphs into alpha.
    fn rgba(&self, data: &[u8]) -> [u8; 4] {
        if data.len() == 1 {
            return [data[0]; 4];
        }
        let word = u16::from_le_bytes([data[0], data[1]]) as u32;
        let five = |shift: u32| (((word >> shift) & 31) * 255 / 31) as u8;
        match self.format {
            FORMAT_8_8 => [data[0], data[1], 0, 255],
            FORMAT_1_5_5_5 => [five(0), five(5), five(10), (word >> 15) as u8 * 255],
            FORMAT_5_6_5 => [
                five(0),
                (((word >> 5) & 63) * 255 / 63) as u8,
                five(11),
                255,
            ],
            FORMAT_4_4_4_4 => [0u32, 4, 8, 12].map(|shift| ((word >> shift) & 15) as u8 * 17),
            FORMAT_2_10_10_10 => {
                let value = u32::from_le_bytes(data[..4].try_into().unwrap());
                let ten = |shift: u32| (((value >> shift) & 1023) * 255 / 1023) as u8;
                [ten(0), ten(10), ten(20), (value >> 30) as u8 * 85]
            }
            // D24S8 arrives unswapped. Keep the existing high-byte depth approximation.
            FORMAT_24_8 => [data[0], data[0], data[0], 255],
            _ => data[..4].try_into().unwrap(),
        }
    }

    /// Fast path for 32-bit 8:8:8:8 texels (`block == 1, element == 4`). Linear rows copy in one
    /// slice; tiled rows exploit `tiled_offset_32`'s contiguous 4-texel (16-byte) micro-runs.
    fn decode_rgba8_rows(&self, source: &[u8], texels: &mut [u8], first: u32, last: u32) {
        if self.tiled {
            tiling::unpack_tiled_32_rows(
                source,
                texels,
                self.blocks_x,
                self.width,
                self.pitch_blocks,
                self.tail,
                first..last,
            );
            return;
        }
        let row_bytes = (self.blocks_x * 4) as usize;
        let dst_stride = (self.width * 4) as usize;
        let src_stride = (self.pitch_blocks * 4) as usize;
        let tail_at = (self.tail.1 * self.pitch_blocks + self.tail.0) as usize * 4;
        for by in first..last {
            let src_at = by as usize * src_stride + tail_at;
            let dst_at = (by - first) as usize * dst_stride;
            texels[dst_at..dst_at + row_bytes].copy_from_slice(&source[src_at..src_at + row_bytes]);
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

    #[test]
    fn tiled_rgba8_fast_path_matches_tiled_offset() {
        let (width, height, pitch, tail_x, tail_y) = (67u32, 39u32, 96u32, 3u32, 5u32);
        let source_bytes = tiling::tiled_extent(pitch + tail_x, height + tail_y, 4) as usize;
        let source: Vec<u8> = (0..source_bytes)
            .map(|i| (i.wrapping_mul(37) ^ (i >> 5)) as u8)
            .collect();
        let level = Level {
            tiled: true,
            format: 6,
            tail: (tail_x, tail_y),
            pitch_blocks: pitch,
            element: 4,
            block: 1,
            width,
            height,
            blocks_x: width,
            blocks_y: height,
        };
        let mut actual = vec![0u8; (width * height * 4) as usize];
        level.decode_faces(&source, source.len(), &mut actual);
        for y in 0..height {
            for x in 0..width {
                let idx = tiling::tiled_offset(x + tail_x, y + tail_y, pitch, 4) as usize * 4;
                let at = ((y * width + x) * 4) as usize;
                assert_eq!(&actual[at..at + 4], &source[idx..idx + 4], "({x}, {y})");
            }
        }
    }

    /// Gears of War 2's 16×16 8:8:8:8 lighting cube maps: linear, pitch 64, each face's base at
    /// (16, 0) of its 32-row block, faces 8 KB apart
    #[test]
    fn linear_cube_faces_read_their_base_in_the_packed_tail() {
        let (size, pitch, face_rows, tail) = (16u32, 64u32, 32u32, (16u32, 0u32));
        let stride = (pitch * face_rows * 4) as usize;
        let mut source = vec![0u8; stride * 6];
        for face in 0..6u32 {
            for y in 0..size {
                for x in 0..size {
                    let at =
                        face as usize * stride + (((y + tail.1) * pitch + x + tail.0) * 4) as usize;
                    source[at..at + 4].copy_from_slice(&[face as u8 + 1, x as u8, y as u8, 7]);
                }
            }
        }
        // 8:8:8:8: the fast path; 24:8: the general path (its first byte as grey)
        for format in [6, FORMAT_24_8] {
            let level = Level {
                tiled: false,
                format,
                tail,
                pitch_blocks: pitch,
                element: 4,
                block: 1,
                width: size,
                height: size,
                blocks_x: size,
                blocks_y: size,
            };
            let mut texels = vec![0u8; (size * size * 4 * 6) as usize];
            level.decode_faces(&source, stride, &mut texels);
            for (face, texels) in texels.chunks_exact((size * size * 4) as usize).enumerate() {
                for y in 0..size {
                    for x in 0..size {
                        let at = ((y * size + x) * 4) as usize;
                        let expected = if format == 6 {
                            [face as u8 + 1, x as u8, y as u8]
                        } else {
                            [face as u8 + 1; 3]
                        };
                        assert_eq!(
                            texels[at..at + 3],
                            expected,
                            "format {format} face {face} ({x}, {y})"
                        );
                    }
                }
            }
        }
    }
}
