// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Bounds of packed vertex fields used as indices into another vertex buffer.

use super::FetchedField;
use frey_gpu::bus::{GpuBus, Watched};
use frey_gpu::fast_hash::FastMap;

const FIELD_RANGES_KEPT: usize = 8192;

type FieldBound = (FetchedField, (f32, f32));

/// Fields packed into one vertex word share the memory read and its write watch.
/// Cache their answers independently so different shaders can request different
/// subsets, component orders and interpretations of the same word.
#[derive(Default)]
pub struct FieldRanges {
    known: FastMap<(u32, u32, u32, FetchedField), (u32, (f32, f32))>,
    bounds: Vec<FieldBound>,
    pending: Vec<FieldBound>,
    scratch: Vec<u8>,
    pub read: u64,
    pub remembered: u64,
    pub version_checks: u64,
}

impl FieldRanges {
    pub fn begin_draw(&mut self) {
        self.bounds.clear();
    }

    pub fn get(&self, field: &FetchedField) -> Option<(f32, f32)> {
        self.bounds
            .iter()
            .find(|(f, _)| f == field)
            .map(|&(_, range)| range)
    }

    /// All fields belong to the same buffer slot. Unknown bounds fall back to
    /// the full representable range of the field in the index expression.
    pub fn read_slot(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        endian: u32,
        total: u32,
        indices: (u32, u32),
        fields: &[FetchedField],
    ) {
        for group in fields.chunk_by(|a, b| a.stride == b.stride && a.word == b.word) {
            let field = group[0];
            let Some((start, bytes)) = field.byte_range(address, total, indices) else {
                continue;
            };
            self.read_word(bus, start, bytes, endian, group);
        }
    }

    fn read_word(
        &mut self,
        bus: &mut dyn GpuBus,
        start: u32,
        bytes: u32,
        endian: u32,
        group: &[FetchedField],
    ) {
        // Sample before arming the watch: a store just after it must invalidate the copy.
        self.version_checks += 1;
        let version = bus.range_version(start, bytes);
        let key = |field| (start, bytes, endian, field);
        self.pending.clear();
        for &field in group {
            match self.known.get(&key(field)) {
                Some(&(at, range)) if Some(at) == version => {
                    self.bounds.push((field, range));
                    self.remembered += 1;
                }
                _ => self
                    .pending
                    .push((field, (f32::INFINITY, f32::NEG_INFINITY))),
            }
        }
        if self.pending.is_empty() {
            return;
        }
        self.scan_pending(bus, start, bytes, endian, group[0].stride);
        if let Some(version) = version {
            if self.known.len() + self.pending.len() > FIELD_RANGES_KEPT {
                self.known.clear();
            }
            for &(field, range) in &self.pending {
                self.known.insert(key(field), (version, range));
            }
        }
        self.read += self.pending.len() as u64;
        self.bounds.extend_from_slice(&self.pending);
    }

    fn scan_pending(
        &mut self,
        bus: &mut dyn GpuBus,
        start: u32,
        bytes: u32,
        endian: u32,
        stride: u32,
    ) {
        // Existing fields in this group are stamped with the earlier version.
        bus.watch_versioned(Watched::Vertices, start, bytes);
        let memory = match bus.read_physical_bytes(start, bytes as usize) {
            Some(memory) => memory,
            None => {
                self.scratch.resize(bytes as usize, 0);
                bus.read_bytes(start, &mut self.scratch);
                &self.scratch
            }
        };
        scan_fields(memory, stride, endian, &mut self.pending);
    }
}

impl FetchedField {
    fn byte_range(self, address: u32, total: u32, (low, high): (u32, u32)) -> Option<(u32, u32)> {
        let first = low.checked_mul(self.stride)?.checked_add(self.word)?;
        let last = high.checked_mul(self.stride)?.checked_add(self.word)?;
        if low > high || last >= total {
            return None;
        }
        let start = address.checked_add(first.checked_mul(4)?)?;
        Some((start, (last - first + 1).checked_mul(4)?))
    }
}

fn scan_fields(memory: &[u8], stride: u32, endian: u32, ranges: &mut [FieldBound]) {
    for element in memory.chunks(stride.max(1) as usize * 4) {
        let mut word = [0u32];
        crate::guest_data::copy_swapped_words(&element[..4], &mut word, endian);
        for (field, (low, high)) in ranges.iter_mut() {
            let value = field.decoded(word[0]);
            *low = low.min(value);
            *high = high.max(value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest_data::ENDIAN_8_IN_32;

    #[test]
    fn packed_indices_share_a_watch_but_keep_their_own_bounds() {
        let mut bus = frey_gpu::replay::ReplayBus::default();
        let mut ranges = FieldRanges::default();
        let x = FetchedField {
            slot: 0,
            stride: 2,
            word: 1,
            bit: 0,
            bits: 8,
            signed: false,
            integer: true,
        };
        let y = FetchedField { bit: 8, ..x };
        let base = 0x1000;
        bus.write_bytes(base + 4, &[0, 0, 8, 2, 255, 255, 255, 255, 0, 0, 3, 250]);
        let read = |ranges: &mut FieldRanges, bus: &mut dyn GpuBus, fields: &[FetchedField]| {
            ranges.begin_draw();
            ranges.read_slot(bus, base, ENDIAN_8_IN_32, 4, (0, 1), fields);
        };
        read(&mut ranges, &mut bus, &[x, y]);
        assert_eq!(ranges.get(&x), Some((2.0, 250.0)));
        assert_eq!(ranges.get(&y), Some((3.0, 8.0)));
        read(&mut ranges, &mut bus, &[x, y]);
        assert_eq!(
            (ranges.version_checks, ranges.read, ranges.remembered),
            (2, 2, 2)
        );

        let signed = FetchedField { signed: true, ..x };
        read(&mut ranges, &mut bus, &[signed, y]);
        assert_eq!(ranges.get(&signed), Some((-6.0, 2.0)));
        assert_eq!(ranges.get(&x), None);
        read(&mut ranges, &mut bus, &[y, x]);
        assert_eq!(
            ranges.read, 3,
            "changing layout must not evict the earlier fields"
        );
        bus.write_bytes(base + 12, &[0, 0, 12, 5]);
        read(&mut ranges, &mut bus, &[signed, y]);
        assert_eq!(ranges.get(&signed), Some((2.0, 5.0)));
        assert_eq!(ranges.get(&y), Some((8.0, 12.0)));

        let other_word = FetchedField { word: 0, ..x };
        ranges.begin_draw();
        ranges.read_slot(
            &mut bus,
            base,
            ENDIAN_8_IN_32,
            3,
            (0, 1),
            &[other_word, x, y],
        );
        assert_eq!(ranges.get(&other_word), Some((0.0, 255.0)));
        assert_eq!(ranges.get(&y), None);
    }
}
