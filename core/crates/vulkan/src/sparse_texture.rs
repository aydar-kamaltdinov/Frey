// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! False-sharing protection for tiled compressed textures and mip tails.
//!
//! Xenos tiles 4×4-block compressed surfaces in 32×32-block macrotiles (128×128 texels).
//! Levels smaller than 32 blocks in either dimension (`64×64`, `32×32`, ...) leave large
//! unused byte holes inside their 4 KiB pages. Some console engines (e.g. Far Cry 3's
//! Dunia engine) reclaim those holes for general CPU heap allocations, causing page-level
//! `mprotect` watches to trap continuously and force pointless texture re-uploads even
//! though zero actual texel blocks changed.
//!
//! A page write can leave every consumed block unchanged. Compare just
//! these blocks after each flush of the texture cache (`texture_flushes`)
//! until the next upload installs a fresh watch. Do not arm pages again merely because a draw reused the image:
//! a writer sharing the gaps would keep faulting on unrelated stores.

use crate::texture_flushes::{FlushMoment, TextureFlushes};
use frey_gpu::bus::GpuBus;
use frey_gpu::tiling;

/// One sparse compressed level inside a contiguous guest range.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SparseLevel {
    /// Byte offset from the owning `SparseRange::address`.
    pub offset: u32,
    pub blocks_x: u16,
    pub blocks_y: u16,
    pub pitch_blocks: u16,
    pub tail_x: u16,
    pub tail_y: u16,
    pub element: u8,
    pub tiled: bool,
}

/// Whether every byte in a level's 4 KiB-aligned tile storage holds real block data.
pub(crate) fn level_is_dense(
    blocks_x: u32,
    blocks_y: u32,
    pitch_blocks: u32,
    tail: (u32, u32),
    tiled: bool,
) -> bool {
    if tail != (0, 0) || blocks_x == 0 || blocks_y == 0 || blocks_x != pitch_blocks {
        return false;
    }
    if tiled {
        blocks_x % tiling::TILE == 0 && blocks_y % tiling::TILE == 0
    } else {
        true
    }
}

/// Visit contiguous byte runs relative to the level, in guest block order.
fn visit_runs(level: &SparseLevel, mut visit: impl FnMut(u32, u32)) {
    let element = u32::from(level.element);
    let pitch = u32::from(level.pitch_blocks);
    let (x, y) = (u32::from(level.tail_x), u32::from(level.tail_y));
    let (width, height) = (u32::from(level.blocks_x), u32::from(level.blocks_y));
    if !level.tiled {
        for row in y..y + height {
            visit((row * pitch + x) * element, width * element);
        }
        return;
    }
    // tiled_offset interleaves two rows in 16-byte chunks. A 64-byte run is
    // 4x2 BC1 blocks or 2x2 16-byte blocks. Keep partial groups exact.
    let columns = match element {
        8 => 4,
        16 => 2,
        _ => 1,
    };
    let aligned = columns > 1 && (x | width) % columns == 0 && (y | height) % 2 == 0;
    let (dx, dy) = if aligned { (columns, 2) } else { (1, 1) };
    for row in (y..y + height).step_by(dy as usize) {
        for col in (x..x + width).step_by(dx as usize) {
            let start = tiling::tiled_offset(col, row, pitch, element) * element;
            visit(start, dx * dy * element);
        }
    }
}

/// Exclusive byte offset immediately past the last used block in `level`.
pub(crate) fn level_used_end(level: &SparseLevel) -> u32 {
    if !level.tiled && level.blocks_y > 0 {
        let last_row = u32::from(level.tail_y) + u32::from(level.blocks_y) - 1;
        let row_end = u32::from(level.tail_x) + u32::from(level.blocks_x);
        return (last_row * u32::from(level.pitch_blocks) + row_end) * u32::from(level.element);
    }
    let mut end = 0;
    visit_runs(level, |start, bytes| end = end.max(start + bytes));
    end
}

#[inline(always)]
fn mix_u64(hash: u64, word: u64) -> u64 {
    (hash ^ word)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(27)
}

/// Computes sorted, merged contiguous `(start, end)` byte spans covering all used blocks
/// of `levels`. Built once per sparse texture so polled dirty checks never recompute tiling.
fn level_spans(levels: &[SparseLevel]) -> Vec<(u32, u32)> {
    let mut intervals: Vec<(u32, u32)> = Vec::new();
    for level in levels {
        visit_runs(level, |start, bytes| {
            let start = level.offset + start;
            intervals.push((start, start + bytes));
        });
    }
    intervals.sort_unstable_by_key(|&(start, _)| start);
    let mut merged: Vec<(u32, u32)> = Vec::new();
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        merged.push((start, end));
    }
    merged
}

/// Hashes precomputed `(start, end)` byte spans from `bytes`.
fn hash_spans_from_slice(bytes: &[u8], spans: &[(u32, u32)]) -> u64 {
    use crate::xenos_formats::{bytes_hash, HASH_BLOCK_BYTES};
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &(start, end) in spans {
        let Some(slice) = bytes.get(start as usize..end as usize) else {
            continue;
        };
        // Use all four hash lanes within a span. Feed short mip rows and
        // trailing words directly into the accumulator without reading padding.
        let (blocks, tail) = slice.as_chunks::<HASH_BLOCK_BYTES>();
        if !blocks.is_empty() {
            hash = mix_u64(hash, bytes_hash(blocks.as_flattened()));
        }
        let (words, tail) = tail.as_chunks();
        for &word in words {
            hash = mix_u64(hash, u64::from_ne_bytes(word));
        }
        for &byte in tail {
            hash = mix_u64(hash, u64::from(byte));
        }
    }
    hash
}

fn hash_spans(
    bus: &mut dyn GpuBus,
    address: u32,
    total_bytes: u32,
    spans: &[(u32, u32)],
    scratch: &mut Vec<u8>,
) -> u64 {
    if let Some(slice) = bus.physical_bytes(address, total_bytes as usize) {
        return hash_spans_from_slice(slice, spans);
    }
    scratch.resize(total_bytes as usize, 0);
    bus.read_bytes(address, scratch);
    hash_spans_from_slice(scratch, spans)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SparseWatch {
    /// Normal page-level `mprotect` watch (`GpuBus::range_version`).
    Watched(Option<u32>),
    /// No reliable watch. The next lookup must check the actual blocks.
    Polled,
}

/// A contiguous guest memory span holding one or more sparse compressed levels.
#[derive(Clone, Debug)]
pub(crate) struct SparseRange {
    pub address: u32,
    pub bytes: u32,
    spans: Vec<(u32, u32)>,
    pub hash: u64,
    pub watch: SparseWatch,
    /// When the bytes were last found equal to `hash`
    checked: Option<FlushMoment>,
    /// Independent CPU register writes do not pass through the PM4 parser.
    checked_mmio: u64,
}

impl SparseRange {
    pub(crate) fn new(
        address: u32,
        bytes: u32,
        levels: &[SparseLevel],
        initial_bytes: &[u8],
        watch: SparseWatch,
    ) -> Self {
        let spans = level_spans(levels);
        let hash = hash_spans_from_slice(initial_bytes, &spans);
        Self {
            address,
            bytes,
            spans,
            hash,
            watch,
            checked: None,
            checked_mmio: 0,
        }
    }

    pub(crate) fn is_polled(&self) -> bool {
        matches!(self.watch, SparseWatch::Polled)
    }

    /// A polled range is checked again once the title has emptied the texture cache of it.
    /// No page version can prove that unwatched bytes are stable.
    pub(crate) fn is_dirty(
        &mut self,
        bus: &mut dyn GpuBus,
        flushes: &TextureFlushes,
        scratch: &mut Vec<u8>,
    ) -> bool {
        if bus.has_gpu_read(self.address, self.bytes) {
            self.checked = None;
            return true;
        }
        if let SparseWatch::Watched(known) = self.watch {
            let changed = match bus.range_version(self.address, self.bytes) {
                Some(version) => known != Some(version),
                None => bus.take_dirty(self.address, self.bytes),
            };
            if !changed {
                return false;
            }
            // Only a successful upload can commit another watched snapshot.
            self.watch = SparseWatch::Polled;
        }
        // A concurrent MMIO invalidation during the hash must be visible
        // next time. Read the epoch before any bytes used for this check.
        let mmio = bus.registers().texture_mmio_epoch();
        let reusable = self.checked_mmio == mmio
            && self
                .checked
                .is_some_and(|checked| flushes.still_holds(checked, self.address, self.bytes));
        if reusable && !flushes.verify {
            flushes.observe(true, false, false);
            return false;
        }
        let same = hash_spans(bus, self.address, self.bytes, &self.spans, scratch) == self.hash;
        flushes.observe(reusable, reusable, !same);
        self.checked = same.then(|| flushes.moment());
        self.checked_mmio = mmio;
        !same
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_gpu::registers::Registers;

    #[test]
    fn sparse_hash_reads_every_used_byte_and_skips_padding() {
        let word = size_of::<u64>() as u32;
        let block = crate::xenos_formats::HASH_BLOCK_BYTES as u32;
        for width in [word, block - word, block, block + word, 2 * block + 1] {
            let stride = width + word;
            let spans = [(0, width), (stride, stride + width)];
            let mut bytes = vec![0; 2 * stride as usize];
            let hash = hash_spans_from_slice(&bytes, &spans);
            for offset in 0..2 * stride {
                bytes[offset as usize] = 1;
                assert_eq!(
                    hash_spans_from_slice(&bytes, &spans) != hash,
                    offset % stride < width,
                    "width {width}, offset {offset}"
                );
                bytes[offset as usize] = 0;
            }
        }
    }

    #[test]
    fn sparse_hash_distinguishes_swapped_spans() {
        let block = crate::xenos_formats::HASH_BLOCK_BYTES;
        let spans = [(0, block as u32), (2 * block as u32, 3 * block as u32)];
        let mut bytes = vec![0; 3 * block];
        bytes[..block].fill(1);
        let hash = hash_spans_from_slice(&bytes, &spans);
        bytes.rotate_left(block);
        assert_ne!(hash_spans_from_slice(&bytes, &spans), hash);
    }

    struct FakeBus {
        regs: Registers,
        ram: Vec<u8>,
        version: u32,
    }

    impl FakeBus {
        fn new(size: usize) -> Self {
            Self {
                regs: Registers::default(),
                ram: vec![0u8; size],
                version: 1,
            }
        }
    }

    impl GpuBus for FakeBus {
        fn registers(&mut self) -> &mut Registers {
            &mut self.regs
        }
        fn read_physical(&mut self, physical: u32) -> u32 {
            let start = physical as usize;
            u32::from_be_bytes(self.ram[start..start + 4].try_into().unwrap())
        }
        fn write_physical(&mut self, physical: u32, value: u32) {
            let start = physical as usize;
            self.ram[start..start + 4].copy_from_slice(&value.to_be_bytes());
        }
        fn read_bytes(&mut self, physical: u32, out: &mut [u8]) {
            let start = physical as usize;
            out.copy_from_slice(&self.ram[start..start + out.len()]);
        }
        fn physical_bytes(&self, physical: u32, length: usize) -> Option<&[u8]> {
            let start = physical as usize;
            self.ram.get(start..start + length)
        }
        fn write_bytes(&mut self, physical: u32, data: &[u8]) {
            let start = physical as usize;
            self.ram[start..start + data.len()].copy_from_slice(data);
        }
        fn range_version(&self, _physical: u32, _length: u32) -> Option<u32> {
            Some(self.version)
        }
    }

    #[test]
    fn tiled_32x32_bc1_used_end_excludes_empty_second_page() {
        let level = SparseLevel {
            offset: 0,
            blocks_x: 8,
            blocks_y: 8,
            pitch_blocks: 32,
            tail_x: 0,
            tail_y: 0,
            element: 8,
            tiled: true,
        };
        assert!(!level_is_dense(8, 8, 32, (0, 0), true));
        assert!(level_is_dense(32, 32, 32, (0, 0), true));
        assert_eq!(level_used_end(&level), 0x740);
    }

    #[test]
    fn hole_write_transitions_to_polled_without_false_dirty_and_detects_real_block_write() {
        let level = SparseLevel {
            offset: 0,
            blocks_x: 16,
            blocks_y: 16,
            pitch_blocks: 32,
            tail_x: 0,
            tail_y: 0,
            element: 16,
            tiled: true,
        };
        let used_end = level_used_end(&level);
        assert_eq!(used_end, 0x3800);

        let mut bus = FakeBus::new(0x4000);
        // Populate all used blocks with non-zero pattern
        for by in 0..16u32 {
            for bx in 0..16u32 {
                let off = tiling::tiled_offset(bx, by, 32, 16) as usize * 16;
                bus.ram[off..off + 16].fill(((bx + by) & 0xFF) as u8 ^ 0x5A);
            }
        }
        let mut range = SparseRange::new(
            0,
            used_end,
            &[level],
            &bus.ram[..used_end as usize],
            SparseWatch::Watched(Some(1)),
        );
        let mut scratch = Vec::new();

        // Unchanged version -> clean and still Watched
        assert!(!range.is_dirty(&mut bus, &TextureFlushes::default(), &mut scratch));
        assert!(!range.is_polled());

        // CPU writes to unused hole at 0x780..0x800 (Dunia heap!) and bumps page version
        bus.ram[0x780..0x800].fill(0xFE);
        bus.version = 2;
        assert!(!range.is_dirty(&mut bus, &TextureFlushes::default(), &mut scratch));
        assert!(range.is_polled());

        // Subsequent submission with more hole writes -> still clean
        bus.ram[0x780..0x800].fill(0xAB);
        assert!(!range.is_dirty(&mut bus, &TextureFlushes::default(), &mut scratch));

        // Genuine write to an actual texel block -> detected on next submission!
        let block_off = tiling::tiled_offset(5, 7, 32, 16) as usize * 16;
        bus.ram[block_off] ^= 0x01;
        assert!(range.is_dirty(&mut bus, &TextureFlushes::default(), &mut scratch));
    }

    #[test]
    fn a_checked_block_is_read_again_only_after_a_flush() {
        let level = SparseLevel {
            offset: 0,
            blocks_x: 16,
            blocks_y: 16,
            pitch_blocks: 32,
            tail_x: 0,
            tail_y: 0,
            element: 8,
            tiled: true,
        };
        let bytes = level_used_end(&level);
        let mut bus = FakeBus::new(bytes as usize);
        let mut range = SparseRange::new(0, bytes, &[level], &bus.ram, SparseWatch::Polled);
        let mut flushes = TextureFlushes::default();
        let mut scratch = Vec::new();
        // A separate audit must actually re-read even a reusable range.
        let mut audit = TextureFlushes::new(true);
        audit.flush_all();
        let mut probe = SparseRange::new(0, bytes, &[level], &bus.ram, SparseWatch::Polled);
        assert!(!probe.is_dirty(&mut bus, &audit, &mut scratch));
        bus.ram[0] = 1;
        assert!(probe.is_dirty(&mut bus, &audit, &mut scratch));
        assert_eq!(
            audit.report(),
            "sparse lookups 2, reusable 1, verified 1, missed changes 1"
        );
        bus.ram[0] = 0;

        flushes.flush_all();
        assert!(!range.is_dirty(&mut bus, &flushes, &mut scratch));
        bus.ram[0] = 1;
        assert!(!range.is_dirty(&mut bus, &flushes, &mut scratch));
        flushes.flush_range(0x10_0000, 0x1000);
        assert!(!range.is_dirty(&mut bus, &flushes, &mut scratch));
        flushes.flush_range(0, 0x1000);
        assert!(range.is_dirty(&mut bus, &flushes, &mut scratch));
        bus.ram[0] = 0;
        assert!(!range.is_dirty(&mut bus, &flushes, &mut scratch));
        bus.ram[0] = 1;
        bus.regs.write_guest(
            frey_gpu::registers::TC_CNTL_STATUS,
            frey_gpu::registers::TC_L2_INVALIDATE,
        );
        assert!(range.is_dirty(&mut bus, &flushes, &mut scratch));
        // Still different: a failed upload must not make it look clean.
        assert!(range.is_dirty(&mut bus, &flushes, &mut scratch));
    }

    #[test]
    fn a_hole_write_does_not_hide_a_bc1_block_write_in_the_same_submission() {
        let level = SparseLevel {
            offset: 0,
            blocks_x: 16,
            blocks_y: 16,
            pitch_blocks: 32,
            tail_x: 0,
            tail_y: 0,
            element: 8,
            tiled: true,
        };
        let bytes = level_used_end(&level);
        let mut bus = FakeBus::new(bytes as usize);
        let mut range = SparseRange::new(
            0,
            bytes,
            &[level],
            &bus.ram,
            SparseWatch::Watched(Some(bus.version)),
        );
        let mut scratch = Vec::new();
        let mut flushes = TextureFlushes::default();
        // At 64x64 the first 128 bytes are blocks, then 128 bytes of padding.
        bus.ram[128] = 1;
        bus.version += 1;
        assert!(!range.is_dirty(&mut bus, &flushes, &mut scratch));
        // A flush elsewhere must not make an older check trustworthy.
        flushes.flush_range(0x10_0000, 0x1000);
        // Even a bus that reports both stores must not return the old image.
        bus.ram[0] = 2;
        bus.version += 1;
        assert!(range.is_dirty(&mut bus, &flushes, &mut scratch));
    }

    #[test]
    fn sparse_spans_match_individual_blocks() {
        for tiled in [false, true] {
            for element in [8, 16] {
                let level = |offset, blocks_x, blocks_y, tail_x, tail_y| SparseLevel {
                    offset,
                    blocks_x,
                    blocks_y,
                    pitch_blocks: 96,
                    tail_x,
                    tail_y,
                    element,
                    tiled,
                };
                // Deliberately unordered offsets, including two overlapping tails.
                let levels = [
                    level(0x40000, 1, 1, 63, 31),
                    level(0, 64, 32, 0, 0),
                    level(0x50000, 12, 14, 4, 2),
                    level(0x60000, 2, 2, 6, 8),
                    level(0x20000, 35, 33, 31, 31),
                    level(0x20000, 3, 5, 63, 63),
                ];
                let bytes = u32::from(element);
                let mut expected = Vec::new();
                for l in &levels {
                    let mut end = 0;
                    let pitch = u32::from(l.pitch_blocks);
                    for y in l.tail_y..l.tail_y + l.blocks_y {
                        for x in l.tail_x..l.tail_x + l.blocks_x {
                            let (x, y) = (u32::from(x), u32::from(y));
                            let index = if tiled {
                                tiling::tiled_offset(x, y, pitch, bytes)
                            } else {
                                y * pitch + x
                            };
                            end = end.max((index + 1) * bytes);
                            let start = l.offset + index * bytes;
                            expected.extend(start..start + bytes);
                        }
                    }
                    assert_eq!(level_used_end(l), end, "{l:?}");
                }
                expected.sort_unstable();
                expected.dedup();
                let spans = level_spans(&levels);
                assert!(spans.iter().all(|&(start, end)| start < end));
                assert!(spans.windows(2).all(|pair| pair[0].1 < pair[1].0));
                assert!(spans
                    .iter()
                    .flat_map(|&(start, end)| start..end)
                    .eq(expected));
            }
        }
    }
}
