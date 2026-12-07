// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Word → table row.
//!
//! Rows that can match the same word are nested (a test checks it), so the row with the most
//! fixed bits is the right one (dcbz128 over dcbz, classic VMX over `vsldoi128`, whose mask fixes
//! a single bit). To avoid scanning ~150 rows of primary opcode 31 per word, the decoder
//! precomputes, for every primary opcode and every value of the low 11 bits (where all extended
//! opcodes live), the short list of rows that can still match; a word then checks one to three
//! candidates. The immutable lookup tables are built once and shared by all decoders;
//! each interpreter keeps its own mutable instruction cache. Decoding needs no synchronization.

use super::{table, Opcode};
use std::sync::OnceLock;

const PRIMARY_COUNT: usize = 64;
const LOW_BITS: u32 = 11;
const LOW_VALUES: usize = 1 << LOW_BITS;
const LOW_MASK: u32 = (1 << LOW_BITS) - 1;
const PRIMARY_SHIFT: u32 = 26;

pub struct Decoder {
    rows: &'static [&'static Opcode],
    slots: &'static [(u32, u16)],
    candidates: &'static [u16],
}

struct DecodeTables {
    /// Every row in table order; a row's index is its position here
    rows: Vec<&'static Opcode>,
    /// `(start, length)` into `candidates`, per `primary << 11 | low bits`
    slots: Vec<(u32, u16)>,
    /// Row indices, most specific first within each slot
    candidates: Vec<u16>,
}

/// A decoded instruction: its row, the row's index in the table, and the word.
#[derive(Clone, Copy, Debug)]
pub struct Instruction {
    pub opcode: &'static Opcode,
    pub index: u16,
    pub word: u32,
}

impl Instruction {
    /// Full mnemonic with its variant suffixes (`addo.`, `bl`, `bcctrl`, `vcmpeqfp.`).
    pub fn mnemonic(&self) -> String {
        let variants = self.opcode.variants;
        let word = self.word;
        let mut name = self.opcode.mnemonic.to_string();
        if variants.overflow && word & 0x400 != 0 {
            name.push('o');
        }
        if variants.link && word & 0x1 != 0 {
            name.push('l');
        }
        if variants.absolute && word & 0x2 != 0 {
            name.push('a');
        }
        if (variants.record && word & 0x1 != 0) || (variants.vector_record && word & 0x400 != 0) {
            name.push('.');
        }
        name
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeTables {
    fn new() -> Self {
        let rows: Vec<&'static Opcode> = table::all().collect();
        let mut buckets: Vec<Vec<u16>> = vec![Vec::new(); PRIMARY_COUNT];
        for (index, opcode) in rows.iter().enumerate() {
            buckets[opcode.primary() as usize].push(index as u16);
        }
        for bucket in &mut buckets {
            bucket.sort_by_key(|&index| std::cmp::Reverse(rows[index as usize].mask.count_ones()));
        }
        let mut slots = Vec::with_capacity(PRIMARY_COUNT * LOW_VALUES);
        let mut candidates = Vec::new();
        for bucket in &buckets {
            for low in 0..LOW_VALUES as u32 {
                let start = candidates.len() as u32;
                for &index in bucket {
                    let row = rows[index as usize];
                    if (low ^ row.value) & row.mask & LOW_MASK == 0 {
                        candidates.push(index);
                    }
                }
                slots.push((start, (candidates.len() as u32 - start) as u16));
            }
        }
        Self {
            rows,
            slots,
            candidates,
        }
    }
}

impl Decoder {
    pub fn new() -> Self {
        static TABLES: OnceLock<DecodeTables> = OnceLock::new();
        let tables = TABLES.get_or_init(DecodeTables::new);
        Self {
            rows: &tables.rows,
            slots: &tables.slots,
            candidates: &tables.candidates,
        }
    }

    /// Number of rows; row indices are below this.
    pub fn row_count(&self) -> usize {
        self.rows.len()
    }

    pub fn row(&self, index: u16) -> &'static Opcode {
        self.rows[index as usize]
    }

    pub fn decode(&self, word: u32) -> Option<Instruction> {
        let slot = ((word >> PRIMARY_SHIFT) << LOW_BITS | (word & LOW_MASK)) as usize;
        let (start, length) = self.slots[slot];
        self.candidates[start as usize..start as usize + length as usize]
            .iter()
            .map(|&index| (index, self.rows[index as usize]))
            .find(|(_, opcode)| opcode.matches(word))
            .map(|(index, opcode)| Instruction {
                opcode,
                index,
                word,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(word: u32) -> String {
        Decoder::new()
            .decode(word)
            .map(|i| i.mnemonic())
            .unwrap_or_default()
    }

    #[test]
    fn concurrent_decoders_share_immutable_tables() {
        // Every interpreter and compiler sees the same row IDs without duplicating the
        // large dispatch tables, including when initialized on different host threads.
        let decoder = Decoder::new();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let expected = &decoder;
                scope.spawn(move || {
                    let other = Decoder::new();
                    assert!(std::ptr::eq(expected.rows, other.rows));
                    assert!(std::ptr::eq(expected.slots, other.slots));
                    assert!(std::ptr::eq(expected.candidates, other.candidates));
                    assert_eq!(other.decode(0x7C08_02A6).unwrap().mnemonic(), "mfspr");
                });
            }
        });
    }

    #[test]
    fn decodes_common_words() {
        assert_eq!(name(0x7C08_02A6), "mfspr"); // mflr r0
        assert_eq!(name(0x4E80_0020), "bclr"); // blr
        assert_eq!(name(0x4800_0001), "bl");
        assert_eq!(name(0x6000_0000), "ori"); // nop
        assert_eq!(name(0x7C63_1A15), "add.");
        assert_eq!(name(0x7C63_1E15), "addo.");
        assert_eq!(name(0x7C00_04AC), "sync");
        assert_eq!(name(0x7C20_07EC), "dcbz128");
        assert_eq!(name(0x7C00_07EC), "dcbz");
    }

    #[test]
    fn fast_lookup_agrees_with_a_full_scan() {
        let decoder = Decoder::new();
        let mut rows: Vec<_> = table::all().collect();
        rows.sort_by_key(|opcode| std::cmp::Reverse(opcode.mask.count_ones()));
        // A spread of words over every primary opcode and many extended opcodes
        let mut word = 0x1234_5678u32;
        for _ in 0..200_000 {
            word ^= word << 13;
            word ^= word >> 17;
            word ^= word << 5;
            let scanned = rows
                .iter()
                .find(|opcode| opcode.matches(word))
                .map(|o| o.mnemonic);
            let fast = decoder.decode(word).map(|i| i.opcode.mnemonic);
            assert_eq!(fast, scanned, "word {word:08X}");
        }
    }

    #[test]
    fn vector_compare_record_bit() {
        // vcmpequw. v0,v1,v2 = 4 | vD 0 | vA 1 | vB 2 | Rc | 134
        let word = (4 << 26) | (1 << 16) | (2 << 11) | 0x400 | 134;
        assert_eq!(name(word), "vcmpequw.");
    }

    #[test]
    fn vmx128_words() {
        // lvx128 v0,r3,r4 = VX128_1(4, 195)
        assert_eq!(name((4 << 26) | (3 << 16) | (4 << 11) | 195), "lvx128");
        // vmulfp128 = VX128(5, 144)
        assert_eq!(name((5 << 26) | 144), "vmulfp128");
        // vsldoi128 = VX128_5(4, 16): only bit 4 fixed
        assert_eq!(name((4 << 26) | 16 | (3 << 6)), "vsldoi128");
    }

    /// Two rows that can match the same word must be ordered by specificity: the narrower row's
    /// fixed bits include all of the broader row's fixed bits.
    #[test]
    fn overlapping_rows_are_nested() {
        let rows: Vec<_> = table::all().collect();
        let mut conflicts = Vec::new();
        for (i, a) in rows.iter().enumerate() {
            for b in &rows[i + 1..] {
                let common = a.mask & b.mask;
                if (a.value ^ b.value) & common != 0 {
                    continue;
                }
                let nested = (a.mask & b.mask == b.mask && a.mask != b.mask)
                    || (a.mask & b.mask == a.mask && a.mask != b.mask);
                if !nested {
                    conflicts.push(format!("{} / {}", a.mnemonic, b.mnemonic));
                }
            }
        }
        assert!(conflicts.is_empty(), "ambiguous rows: {conflicts:?}");
    }
}
