// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Memory-export records (`shader::MEMEXPORT_SLOT`) taken in runs: records of one stream whose
//! elements lie one after another are packed in one loop and written at once. A title that moves
//! textures with exports writes more than a million records a frame (Halo: CE Anniversary: 8
//! bytes of texture each); every record on its own cost 20 ms and more a frame on the phone.
//!
//! eA as a stream constant (Fable II's C8): x the dword address (bits 0-29), y 2^23 + the
//! element index (a float, the index added to it), z 2^23 + bits: endian swap 0-1, format 8-13;
//! w 2^23 + the count (not used; the record holds n of eMn there). eMn's data is element
//! index + n, in that format.

use crate::shader::{MEMEXPORT_RECORD_WORDS, VS_CAPTURE_MARKER};
use crate::xenos_formats::{
    FORMAT_16_16, FORMAT_16_16_16_16, FORMAT_16_16_16_16_FLOAT, FORMAT_16_16_FLOAT,
    FORMAT_2_10_10_10, FORMAT_32_32_32_32_FLOAT_EXPORT, FORMAT_32_32_FLOAT_EXPORT, FORMAT_32_FLOAT,
};
use frey_gpu::texture::FORMAT_8_8_8_8;

use super::memory_export_words;

/// Most bytes one run packs
pub(super) const RUN_BYTES: usize = 4096;
const RECORD_BYTES: usize = MEMEXPORT_RECORD_WORDS as usize * 4;
/// Where the exported data starts in a record, after eA's x, y, z and n
const DATA_WORD: usize = 4;
const TWO_23: f32 = 8_388_608.0;
/// eA.x: the base in dwords, under 01 in the top bits (Fable II's 0x41450810; taken as a byte
/// address it overwrote CPU data)
const BASE_MASK: u32 = 0x3FFF_FFFF;

/// What the next records of a region are
pub(super) enum Export<'a> {
    Run(Run<'a>),
    /// A vertex position for FREY_VS_CAPTURE
    Capture {
        vertex: f32,
        position: [f32; 4],
    },
    /// So many records in a format Frey does not write
    UnknownFormat {
        format: u32,
        records: usize,
    },
    InvalidAddress,
}

/// Records of one stream, their elements one after another
pub(super) struct Run<'a> {
    pub base: u32,
    pub address: u32,
    pub format: u32,
    pub element: usize,
    pub first_index: i64,
    info: u32,
    records: &'a [[u8; RECORD_BYTES]],
}

impl Run<'_> {
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// The elements as they go to memory
    pub fn pack<'o>(&self, out: &'o mut [u8; RUN_BYTES]) -> &'o [u8] {
        let out = &mut out[..self.records.len() * self.element];
        match self.format {
            FORMAT_16_16 => self.pack_as::<FORMAT_16_16>(out),
            FORMAT_16_16_FLOAT => self.pack_as::<FORMAT_16_16_FLOAT>(out),
            FORMAT_16_16_16_16 => self.pack_as::<FORMAT_16_16_16_16>(out),
            FORMAT_16_16_16_16_FLOAT => self.pack_as::<FORMAT_16_16_16_16_FLOAT>(out),
            FORMAT_32_FLOAT => self.pack_as::<FORMAT_32_FLOAT>(out),
            FORMAT_32_32_FLOAT_EXPORT => self.pack_as::<FORMAT_32_32_FLOAT_EXPORT>(out),
            FORMAT_32_32_32_32_FLOAT_EXPORT => self.pack_as::<FORMAT_32_32_32_32_FLOAT_EXPORT>(out),
            FORMAT_2_10_10_10 => self.pack_as::<FORMAT_2_10_10_10>(out),
            FORMAT_8_8_8_8 => self.pack_as::<FORMAT_8_8_8_8>(out),
            format => unreachable!("run of export format {format}"),
        }
        frey_gpu::compressed::swap_endian(out, self.info & 3);
        out
    }

    /// One loop per format: the format's own work is all that is left in it
    fn pack_as<const FORMAT: u32>(&self, out: &mut [u8]) {
        for (record, element) in self.records.iter().zip(out.chunks_exact_mut(self.element)) {
            let data = std::array::from_fn(|k| word(record, DATA_WORD + k));
            let (words, _) = memory_export_words(data, FORMAT, self.info).expect("known format");
            for (bytes, word) in element.chunks_exact_mut(4).zip(words) {
                bytes.copy_from_slice(&word.to_le_bytes());
            }
        }
    }
}

/// The exports of a region in the order the shaders' records lie
pub(super) struct Exports<'a> {
    records: &'a [[u8; RECORD_BYTES]],
}

impl<'a> Exports<'a> {
    pub fn new(region: &'a [u8]) -> Self {
        Self {
            records: region.as_chunks().0,
        }
    }

    /// How many of the records from the first on continue its stream, `most` at most
    fn run_length(&self, first_index: i64, most: usize) -> usize {
        let stream = |record| (word(record, 0), word(record, 2));
        let first = stream(&self.records[0]);
        // The caller has already decoded and validated the first record.
        1 + self.records[1..]
            .iter()
            .take(most - 1)
            .zip(first_index + 1..)
            .take_while(|&(record, index)| {
                stream(record) == first && element_index(record) == index
            })
            .count()
    }

    fn take(&mut self, count: usize) -> &'a [[u8; RECORD_BYTES]] {
        let (taken, rest) = self.records.split_at(count);
        self.records = rest;
        taken
    }
}

impl<'a> Iterator for Exports<'a> {
    type Item = Export<'a>;

    fn next(&mut self) -> Option<Export<'a>> {
        // Records no shader run wrote stay zero
        let empty = self.records.iter().take_while(|r| word(r, 0) == 0).count();
        self.take(empty);
        let first = self.records.first()?;
        let (address, info_float) = (word(first, 0), f32::from_bits(word(first, 2)));
        if address == VS_CAPTURE_MARKER {
            let vertex = f32::from_bits(word(first, 1));
            let position = std::array::from_fn(|k| f32::from_bits(word(first, DATA_WORD + k)));
            self.take(1);
            return Some(Export::Capture { vertex, position });
        }
        let info = (info_float - TWO_23) as u32;
        let format = (info >> 8) & 0x3F;
        let first_index = element_index(first);
        if u32::try_from(first_index).is_err() {
            self.take(1);
            return Some(Export::InvalidAddress);
        }
        let Some((_, words)) = memory_export_words([0; 4], format, info) else {
            let records = self.run_length(first_index, usize::MAX);
            self.take(records);
            return Some(Export::UnknownFormat { format, records });
        };
        let element = words * 4;
        let base = (address & BASE_MASK) << 2;
        let start =
            u64::from(frey_gpu::bus::physical_address(base)) + first_index as u64 * element as u64;
        // Keep guest window aliases, but never wrap a run into the first bytes of RAM.
        let room = (u64::from(u32::MAX) + 1).saturating_sub(start);
        let most = room.min(RUN_BYTES as u64) as usize / element;
        if most == 0 {
            self.take(1);
            return Some(Export::InvalidAddress);
        }
        let length = self.run_length(first_index, most);
        Some(Export::Run(Run {
            base,
            address: start as u32,
            format,
            element,
            first_index,
            info,
            records: self.take(length),
        }))
    }
}

fn word(record: &[u8; RECORD_BYTES], at: usize) -> u32 {
    u32::from_le_bytes(record[4 * at..4 * at + 4].try_into().expect("4 bytes"))
}

/// eMn writes element n after eA's index (n in the record's fourth word: Gears of War 3 copies
/// four 8-byte elements with eM0-eM3 after one eA; all at the index, three of every four were
/// lost)
fn element_index(record: &[u8; RECORD_BYTES]) -> i64 {
    let biased = word(record, 1);
    let n = i64::from(word(record, 3));
    // In [2^23, 2^24) the mantissa is exactly the unbiased integer index.
    let integer = biased.wrapping_sub(TWO_23.to_bits());
    if integer < 1 << 23 {
        return i64::from(integer) + n;
    }
    let index = (f32::from_bits(biased) - TWO_23).round();
    if !index.is_finite() {
        return -1; // Invalid even with a positive n.
    }
    // A negative rounded index can still become valid after adding n.
    (index as i64).saturating_add(n)
}

#[cfg(test)]
#[path = "export_records_tests.rs"]
mod tests;
