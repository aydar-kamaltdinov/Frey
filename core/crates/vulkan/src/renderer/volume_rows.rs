// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Padded linear RGBA8 volumes use the pitch and slice stride from
//! `texture_volume`. Once a volume is polled, the equality check and the
//! private upload must cover exactly the rows consumed by the Vulkan copy.

use super::{bytes_hash, texture_slice_rows, GpuBus};
use std::hash::{DefaultHasher, Hasher};

#[derive(Clone, Copy)]
pub(super) struct VolumeRows {
    run_bytes: u32,
    pitch_bytes: u32,
    runs: u32,
    slice_bytes: u32,
    depth: u32,
}

impl VolumeRows {
    /// The caller already checked the full guest extent against the upload limit.
    /// Combine consecutive rows when the only padding is between slices.
    pub(super) fn padded(width: u32, height: u32, depth: u32, pitch: u32) -> Option<Self> {
        let slice_rows = texture_slice_rows(height, depth);
        if pitch == width && height == slice_rows {
            return None;
        }
        let pitch_bytes = pitch * 4;
        let (run_bytes, runs) = if pitch == width {
            (pitch_bytes * height, 1)
        } else {
            (width * 4, height)
        };
        Some(Self {
            run_bytes,
            pitch_bytes,
            runs,
            slice_bytes: pitch_bytes * slice_rows,
            depth,
        })
    }

    pub(super) fn packed_bytes(self) -> usize {
        (self.run_bytes * self.runs * self.depth) as usize
    }

    fn offsets(self) -> impl Iterator<Item = u32> {
        (0..self.depth).flat_map(move |slice| {
            (0..self.runs).map(move |row| slice * self.slice_bytes + row * self.pitch_bytes)
        })
    }

    pub(super) fn guest_hash(self, memory: &[u8]) -> u64 {
        let mut hash = DefaultHasher::new();
        for offset in self.offsets() {
            let start = offset as usize;
            hash.write_u64(bytes_hash(&memory[start..start + self.run_bytes as usize]));
        }
        hash.finish()
    }

    /// A writer can race the lookup. Derive the committed hash from the
    /// staged texels, never from an earlier view of guest memory.
    pub(super) fn snapshot(self, bus: &mut dyn GpuBus, address: u32, dst: &mut [u8]) -> u64 {
        debug_assert_eq!(dst.len(), self.packed_bytes());
        let mut hash = DefaultHasher::new();
        for (offset, out) in self
            .offsets()
            .zip(dst.chunks_exact_mut(self.run_bytes as usize))
        {
            bus.read_bytes(address + offset, out);
            hash.write_u64(bytes_hash(out));
        }
        hash.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xenos_formats::linear_volume_bytes;

    #[test]
    fn tight_volumes_keep_the_original_copy_path() {
        assert!(VolumeRows::padded(64, 32, 8, 64).is_none());
        assert!(VolumeRows::padded(16, 7, 1, 16).is_none());
    }

    #[test]
    fn only_adjacent_rows_are_combined() {
        let rows = VolumeRows::padded(32, 16, 3, 32).unwrap();
        assert_eq!(rows.packed_bytes(), 32 * 16 * 3 * 4);
        assert_eq!(rows.offsets().collect::<Vec<_>>(), [0, 4096, 8192]);
        let rows = VolumeRows::padded(7, 2, 1, 32).unwrap();
        assert_eq!(rows.offsets().collect::<Vec<_>>(), [0, 128]);
    }

    #[test]
    fn packed_copy_matches_the_hash_and_order_of_the_original_rows() {
        let mut bus = frey_gpu::replay::ReplayBus::default();
        let rows = VolumeRows::padded(2, 2, 2, 4).unwrap();
        let mut src = vec![0xff; linear_volume_bytes(4, 2, 2) as usize];
        for (row, value) in [(0, 1), (1, 2), (32, 3), (33, 4)] {
            src[row * 16..row * 16 + 8].fill(value);
        }
        bus.write_bytes(0x1000, &src);
        let mut dst = [0; 32];
        let hash = rows.snapshot(&mut bus, 0x1000, &mut dst);
        assert_eq!(dst, [[1; 8], [2; 8], [3; 8], [4; 8]].concat().as_slice());
        assert_eq!(hash, rows.guest_hash(&src));
        src[0..8].fill(4);
        src[33 * 16..33 * 16 + 8].fill(1);
        assert_ne!(hash, rows.guest_hash(&src));
    }

    #[test]
    fn row_and_slice_padding_do_not_hide_a_last_texel_change() {
        let rows = VolumeRows::padded(96, 16, 96, 128).unwrap();
        let mut src = vec![0; linear_volume_bytes(128, 16, 96) as usize];
        assert_eq!(rows.packed_bytes(), 96 * 16 * 96 * 4);
        let hash = rows.guest_hash(&src);
        src[96 * 4] = 1;
        src[128 * 16 * 4] = 2;
        assert_eq!(hash, rows.guest_hash(&src));
        let last = src.len() - (128 - 96) * 4 - 1;
        src[last] = 3;
        assert_ne!(hash, rows.guest_hash(&src));
    }
}
