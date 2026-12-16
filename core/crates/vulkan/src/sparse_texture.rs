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
//! For any sparse level, we track the exact extent of its used blocks and hash only those
//! blocks. The range starts under a normal `mprotect` watch (zero overhead when no hole
//! sharing occurs). If a page write triggers with an identical block hash, false sharing is
//! proven: the range stops re-arming `mprotect` and verifies its block hash at most once
//! per submission, reverting to a normal watch if the texels ever genuinely change.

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

/// Exclusive byte offset immediately past the last used block in `level`.
pub(crate) fn level_used_end(level: &SparseLevel) -> u32 {
    let element = u32::from(level.element);
    let pitch = u32::from(level.pitch_blocks);
    let (bx0, by0) = (u32::from(level.tail_x), u32::from(level.tail_y));
    let (bx1, by1) = (bx0 + u32::from(level.blocks_x), by0 + u32::from(level.blocks_y));
    if !level.tiled {
        return ((by1 - 1) * pitch + bx1) * element;
    }
    let mut last = 0u32;
    for by in by0..by1 {
        for bx in bx0..bx1 {
            let index = tiling::tiled_offset(bx, by, pitch, element);
            if index > last {
                last = index;
            }
        }
    }
    (last + 1) * element
}

#[inline(always)]
fn mix_u64(hash: u64, word: u64) -> u64 {
    (hash ^ word).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(27)
}

/// Computes sorted, merged contiguous `(start, len)` byte spans covering all used blocks
/// of `levels`. Built once per sparse texture so polled dirty checks never recompute tiling.
fn level_spans(levels: &[SparseLevel]) -> Vec<(u32, u32)> {
    let mut intervals: Vec<(u32, u32)> = Vec::new();
    for level in levels {
        let base = level.offset;
        let element = u32::from(level.element);
        let pitch = u32::from(level.pitch_blocks);
        let (bx0, by0) = (u32::from(level.tail_x), u32::from(level.tail_y));
        let (bx1, by1) = (bx0 + u32::from(level.blocks_x), by0 + u32::from(level.blocks_y));
        if !level.tiled {
            let row_bytes = (bx1 - bx0) * element;
            for by in by0..by1 {
                let start = base + (by * pitch + bx0) * element;
                intervals.push((start, start + row_bytes));
            }
            continue;
        }
        for by in by0..by1 {
            for bx in bx0..bx1 {
                let start = base + tiling::tiled_offset(bx, by, pitch, element) * element;
                intervals.push((start, start + element));
            }
        }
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
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &(start, end) in spans {
        let Some(slice) = bytes.get(start as usize..end as usize) else {
            continue;
        };
        let mut chunks = slice.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_ne_bytes(chunk.try_into().unwrap());
            hash = mix_u64(hash, word);
        }
        for &byte in chunks.remainder() {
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
    /// Proven false sharing: unwatched, verified by block content hash at most once per
    /// submission.
    Polled { checked_submission: u64 },
}

/// A contiguous guest memory span holding one or more sparse compressed levels.
#[derive(Clone, Debug)]
pub(crate) struct SparseRange {
    pub address: u32,
    pub bytes: u32,
    spans: Vec<(u32, u32)>,
    pub hash: u64,
    pub watch: SparseWatch,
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
        }
    }

    pub(crate) fn is_polled(&self) -> bool {
        matches!(self.watch, SparseWatch::Polled { .. })
    }

    /// Returns whether any actual used block bytes in this range changed.
    /// Transitions a `Watched` range to `Polled` when a page write leaves all block bytes
    /// unchanged (false sharing).
    pub(crate) fn is_dirty(
        &mut self,
        bus: &mut dyn GpuBus,
        submission: u64,
        scratch: &mut Vec<u8>,
    ) -> bool {
        if bus.has_gpu_read(self.address, self.bytes) {
            return true;
        }
        match self.watch {
            SparseWatch::Watched(known) => {
                let page_changed = match bus.range_version(self.address, self.bytes) {
                    Some(version) => known != Some(version),
                    None => bus.take_dirty(self.address, self.bytes),
                };
                if !page_changed {
                    return false;
                }
                let new_hash = hash_spans(bus, self.address, self.bytes, &self.spans, scratch);
                if new_hash != self.hash {
                    return true;
                }
                self.watch = SparseWatch::Polled {
                    checked_submission: submission,
                };
                false
            }
            SparseWatch::Polled { checked_submission } => {
                if checked_submission == submission {
                    return false;
                }
                let new_hash = hash_spans(bus, self.address, self.bytes, &self.spans, scratch);
                if new_hash != self.hash {
                    return true;
                }
                self.watch = SparseWatch::Polled {
                    checked_submission: submission,
                };
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_gpu::registers::Registers;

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
        assert!(!range.is_dirty(&mut bus, 1, &mut scratch));
        assert!(!range.is_polled());

        // CPU writes to unused hole at 0x780..0x800 (Dunia heap!) and bumps page version
        bus.ram[0x780..0x800].fill(0xFE);
        bus.version = 2;
        assert!(!range.is_dirty(&mut bus, 1, &mut scratch));
        assert!(range.is_polled());

        // Subsequent submission with more hole writes -> still clean
        bus.ram[0x780..0x800].fill(0xAB);
        assert!(!range.is_dirty(&mut bus, 2, &mut scratch));

        // Genuine write to an actual texel block -> detected on next submission!
        let block_off = tiling::tiled_offset(5, 7, 32, 16) as usize * 16;
        bus.ram[block_off] ^= 0x01;
        assert!(range.is_dirty(&mut bus, 3, &mut scratch));
    }
}
