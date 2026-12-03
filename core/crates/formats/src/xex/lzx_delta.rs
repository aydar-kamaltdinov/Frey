// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! LZX with reference data, as XEX2 delta patches use it ([`super::patch`]): each changed
//! piece is an LZX stream of its own whose matches may reach back past its start into the
//! piece it replaces.
//!
//! The stream is a sequence of 16-bit little-endian words read from their high bit down:
//! - one bit: x86 call translation follows (never set for PowerPC images; refused);
//! - blocks: 3 bits of type, 24 bits of uncompressed size, then
//!   - verbatim: the main tree (256 literals, then 8 length headers for each position slot)
//!     and the length tree, each as code lengths coded against the previous block's with a
//!     20-symbol pretree; then the symbols;
//!   - aligned offset: an 8-symbol tree first (3 bits a length), then as verbatim; offsets
//!     with 3 or more extra bits take their low 3 bits from that tree;
//!   - uncompressed: padding to a word (a whole word when already there), the three recent
//!     offsets as u32 LE, the bytes, and one more byte when their number is odd.
//! - a match: main symbol 256 + slot * 8 + length header; header 7 adds a length tree symbol;
//!   lengths start at 2. Slots 0-2 name the three most recent offsets, the others a base plus
//!   extra bits (`Slot`), less 2.
//!
//! Two points differ from Microsoft's [MS-PATCH] "LZX DELTA", both settled on Gears of War
//! 3's title update 6, whose updated image has the page hashes its headers name only so:
//! - the longest match (257) is not followed by more length bits;
//! - a match may start before the reference data, where it reads zeros (the encoder's
//!   window is zeroed before the reference data goes in).
//!
//! The output of one stream is at most 64 KiB here (a patch record's u16 length), so it is
//! decoded into the caller's buffer with the reference data standing right before it: no
//! sliding window is kept.

use crate::error::{Error, Result};

const LITERALS: usize = 256;
const LENGTH_HEADERS: usize = 8;
/// The length header that says "plus a symbol of the length tree"
const LENGTH_IN_TREE: usize = LENGTH_HEADERS - 1;
const LENGTH_SYMBOLS: usize = 249;
const MIN_MATCH: usize = 2;
const PRETREE_SYMBOLS: usize = 20;
const PRETREE_LENGTH_BITS: u32 = 4;
const ALIGNED_SYMBOLS: usize = 8;
const ALIGNED_LENGTH_BITS: u32 = 3;
/// Code lengths are 0 (unused) to 16, coded as differences modulo 17
const CODE_LENGTHS: u8 = 17;
const MAX_CODE_LENGTH: usize = 16;
/// Pretree symbols past the 17 differences: runs of zeros (short, long) and of one length
const PRETREE_ZEROS: u16 = 17;
const PRETREE_MANY_ZEROS: u16 = 18;
const PRETREE_SAME: u16 = 19;
const ZEROS_BASE: usize = 4;
const ZEROS_BITS: u32 = 4;
const MANY_ZEROS_BASE: usize = 20;
const MANY_ZEROS_BITS: u32 = 5;
const SAME_BASE: usize = 4;
const SAME_BITS: u32 = 1;

const BLOCK_TYPE_BITS: u32 = 3;
const BLOCK_SIZE_BITS: u32 = 24;
const BLOCK_VERBATIM: u32 = 1;
const BLOCK_ALIGNED: u32 = 2;
const BLOCK_UNCOMPRESSED: u32 = 3;

/// Slots 0-2 are the recent offsets; a new offset becomes the most recent
const RECENT_OFFSETS: usize = 3;
/// Formatted offsets (base + extra bits) are the offset plus this
const OFFSET_BIAS: usize = 2;
/// Extra bits grow by one every two slots up to this many
const MAX_EXTRA_BITS: u32 = 17;
const WORD_BITS: u32 = 16;

/// Position slots of each window size, 32 KiB to 32 MiB
fn position_slots(window_size: u32) -> Result<usize> {
    Ok(match window_size {
        0x0000_8000 => 30,
        0x0001_0000 => 32,
        0x0002_0000 => 34,
        0x0004_0000 => 36,
        0x0008_0000 => 38,
        0x0010_0000 => 42,
        0x0020_0000 => 50,
        0x0040_0000 => 66,
        0x0080_0000 => 98,
        0x0100_0000 => 162,
        0x0200_0000 => 290,
        other => return Err(Error::unsupported(format!("LZX delta window {other:#x}"))),
    })
}

/// A position slot: offsets `base..base + (1 << extra_bits)`, formatted
#[derive(Clone, Copy)]
struct Slot {
    base: usize,
    extra_bits: u32,
}

fn slots(count: usize) -> Vec<Slot> {
    let mut base = 0;
    (0..count)
        .map(|index| {
            let extra_bits = (index.saturating_sub(2) as u32 / 2).min(MAX_EXTRA_BITS);
            let slot = Slot { base, extra_bits };
            base += 1 << extra_bits;
            slot
        })
        .collect()
}

/// The stream's bits. Words are taken as bits are asked for, so `at` is also where the raw
/// part of an uncompressed block starts once the words looked ahead are given back.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    held: u64,
    count: u32,
    /// How many of the held bits lie past the end of the data (zeros): a tree looks ahead
    /// its longest code, but taking such a bit is an error
    past_end: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            at: 0,
            held: 0,
            count: 0,
            past_end: 0,
        }
    }

    fn fetch_word(&mut self) {
        let word = match self.data.get(self.at..) {
            Some([low, high, ..]) => u16::from_le_bytes([*low, *high]),
            Some([low]) => u16::from(*low),
            _ => {
                self.past_end += WORD_BITS;
                0
            }
        };
        self.at += 2;
        self.held = self.held << WORD_BITS | u64::from(word);
        self.count += WORD_BITS;
    }

    /// The next `count` bits (at most 17), not taken
    fn peek(&mut self, count: u32) -> u32 {
        while self.count < count {
            self.fetch_word();
        }
        (self.held >> (self.count - count)) as u32 & ((1 << count) - 1)
    }

    fn take(&mut self, count: u32) -> Result<()> {
        self.count -= count;
        if self.count < self.past_end {
            return Err(Error::malformed("LZX stream ends inside a symbol"));
        }
        Ok(())
    }

    fn read(&mut self, count: u32) -> Result<u32> {
        let bits = self.peek(count);
        self.take(count)?;
        Ok(bits)
    }

    /// Before the raw part of an uncompressed block: the rest of the current word is
    /// padding, a whole word when the stream stands between words
    fn skip_padding(&mut self) {
        let words_ahead = (self.count / WORD_BITS) as usize;
        self.at -= 2 * words_ahead;
        if self.count % WORD_BITS == 0 {
            self.at += 2;
        }
        (self.held, self.count, self.past_end) = (0, 0, 0);
    }

    fn raw(&mut self, length: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(length);
        let bytes = end
            .and_then(|end| self.data.get(self.at..end))
            .ok_or_else(|| Error::malformed("LZX uncompressed block past the stream"))?;
        self.at += length;
        Ok(bytes)
    }

    fn raw_u32(&mut self) -> Result<u32> {
        let bytes = self.raw(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

/// A canonical Huffman code as a table by the next `bits` bits of the stream: the symbol and
/// its code length (0: no code starts so)
#[derive(Default)]
struct Tree {
    bits: u32,
    table: Vec<(u16, u8)>,
}

impl Tree {
    /// The code of these code lengths: shorter codes first, equal lengths in symbol order
    fn rebuild(&mut self, lengths: &[u8]) -> Result<()> {
        let mut symbols_of = [0usize; MAX_CODE_LENGTH + 1];
        for &length in lengths {
            symbols_of[length as usize] += 1;
        }
        let longest = (1..=MAX_CODE_LENGTH)
            .rev()
            .find(|&length| symbols_of[length] != 0)
            .unwrap_or(0);
        self.bits = longest as u32;
        self.table.clear();
        if longest == 0 {
            return Ok(());
        }
        // Where the codes of each length begin in the table
        let mut next = [0usize; MAX_CODE_LENGTH + 1];
        let mut end = 0;
        for length in 1..=longest {
            next[length] = end;
            end += symbols_of[length] << (longest - length);
        }
        if end > 1 << longest {
            return Err(Error::malformed("LZX code lengths name too many codes"));
        }
        self.table.resize(1 << longest, (0, 0));
        for (symbol, &length) in lengths.iter().enumerate() {
            if length == 0 {
                continue;
            }
            let span = 1 << (longest - length as usize);
            let start = next[length as usize];
            self.table[start..start + span].fill((symbol as u16, length));
            next[length as usize] += span;
        }
        Ok(())
    }

    fn decode(&self, bits: &mut Bits) -> Result<u16> {
        let entry = self.table.get(bits.peek(self.bits) as usize);
        match entry {
            Some(&(symbol, length)) if length != 0 => {
                bits.take(u32::from(length))?;
                Ok(symbol)
            }
            _ => Err(Error::malformed("LZX symbol of a code that is not there")),
        }
    }
}

/// Decodes LZX DELTA streams of one window size; holds the tables between streams
pub struct Decoder {
    slots: Vec<Slot>,
    /// Code lengths of the main and length trees, kept from block to block within a stream
    main_lengths: Vec<u8>,
    length_lengths: [u8; LENGTH_SYMBOLS],
    pretree: Tree,
    main: Tree,
    length: Tree,
    aligned: Tree,
}

impl Decoder {
    pub fn new(window_size: u32) -> Result<Self> {
        let slots = slots(position_slots(window_size)?);
        Ok(Self {
            main_lengths: vec![0; LITERALS + LENGTH_HEADERS * slots.len()],
            slots,
            length_lengths: [0; LENGTH_SYMBOLS],
            pretree: Tree::default(),
            main: Tree::default(),
            length: Tree::default(),
            aligned: Tree::default(),
        })
    }

    /// Decodes `stream` into the whole of `output`; its matches may reach back into
    /// `reference`, which stands right before the output (zeros before it).
    pub fn decode(&mut self, reference: &[u8], stream: &[u8], output: &mut [u8]) -> Result<()> {
        let mut bits = Bits::new(stream);
        if bits.read(1)? != 0 {
            return Err(Error::unsupported("LZX stream with x86 call translation"));
        }
        self.main_lengths.fill(0);
        self.length_lengths.fill(0);
        let mut recent = [1usize; RECENT_OFFSETS];
        let mut written = 0;
        while written < output.len() {
            let block_type = bits.read(BLOCK_TYPE_BITS)?;
            let size = bits.read(BLOCK_SIZE_BITS)? as usize;
            if size == 0 {
                return Err(Error::malformed("LZX block of no bytes"));
            }
            // The stream's last block may be cut short by the end of the output
            let end = output.len().min(written + size);
            match block_type {
                BLOCK_UNCOMPRESSED => {
                    bits.skip_padding();
                    for offset in &mut recent {
                        *offset = bits.raw_u32()? as usize;
                    }
                    output[written..end].copy_from_slice(bits.raw(end - written)?);
                    // An odd block is padded to a word when another block follows
                    if size % 2 != 0 && end < output.len() {
                        bits.raw(1)?;
                    }
                }
                BLOCK_VERBATIM | BLOCK_ALIGNED => {
                    let aligned = block_type == BLOCK_ALIGNED;
                    self.read_trees(&mut bits, aligned)?;
                    let block = Block {
                        aligned,
                        reference,
                        start: written,
                        end,
                    };
                    self.decode_symbols(&mut bits, &block, output, &mut recent)?;
                }
                other => return Err(Error::malformed(format!("LZX block type {other}"))),
            }
            written = end;
        }
        Ok(())
    }

    /// The trees at the start of a verbatim or aligned offset block
    fn read_trees(&mut self, bits: &mut Bits, aligned: bool) -> Result<()> {
        if aligned {
            let mut lengths = [0u8; ALIGNED_SYMBOLS];
            for length in &mut lengths {
                *length = bits.read(ALIGNED_LENGTH_BITS)? as u8;
            }
            self.aligned.rebuild(&lengths)?;
        }
        // The main tree's lengths come in two parts, each with a pretree of its own
        let (literals, matches) = self.main_lengths.split_at_mut(LITERALS);
        read_lengths(bits, &mut self.pretree, literals)?;
        read_lengths(bits, &mut self.pretree, matches)?;
        read_lengths(bits, &mut self.pretree, &mut self.length_lengths)?;
        self.main.rebuild(&self.main_lengths)?;
        self.length.rebuild(&self.length_lengths)
    }

    /// The literals and matches of a verbatim or aligned offset block
    fn decode_symbols(
        &self,
        bits: &mut Bits,
        block: &Block,
        output: &mut [u8],
        recent: &mut [usize; RECENT_OFFSETS],
    ) -> Result<()> {
        let mut at = block.start;
        while at < block.end {
            let symbol = self.main.decode(bits)? as usize;
            if symbol < LITERALS {
                output[at] = symbol as u8;
                at += 1;
                continue;
            }
            let (slot, header) = (
                (symbol - LITERALS) / LENGTH_HEADERS,
                (symbol - LITERALS) % LENGTH_HEADERS,
            );
            let mut length = MIN_MATCH + header;
            if header == LENGTH_IN_TREE {
                length += self.length.decode(bits)? as usize;
            }
            let offset = self.match_offset(bits, slot, block.aligned, recent)?;
            if offset == 0 || length > block.end - at {
                return Err(Error::malformed(format!(
                    "LZX match of {length} bytes from {offset} back, {} left in its block",
                    block.end - at
                )));
            }
            copy_match(output, block.reference, at, offset, length);
            at += length;
        }
        Ok(())
    }

    /// The offset slot `slot` names, made the most recent one
    fn match_offset(
        &self,
        bits: &mut Bits,
        slot: usize,
        aligned: bool,
        recent: &mut [usize; RECENT_OFFSETS],
    ) -> Result<usize> {
        if slot < RECENT_OFFSETS {
            recent.swap(0, slot);
            return Ok(recent[0]);
        }
        let Slot { base, extra_bits } = self.slots[slot];
        let extra = if aligned && extra_bits >= ALIGNED_LENGTH_BITS {
            let high = bits.read(extra_bits - ALIGNED_LENGTH_BITS)?;
            (high << ALIGNED_LENGTH_BITS | u32::from(self.aligned.decode(bits)?)) as usize
        } else {
            bits.read(extra_bits)? as usize
        };
        *recent = [base + extra - OFFSET_BIAS, recent[0], recent[1]];
        Ok(recent[0])
    }
}

/// Where a verbatim or aligned offset block writes
struct Block<'a> {
    aligned: bool,
    reference: &'a [u8],
    start: usize,
    end: usize,
}

/// Code lengths as differences from the ones `lengths` holds, coded with a pretree read first
fn read_lengths(bits: &mut Bits, pretree: &mut Tree, lengths: &mut [u8]) -> Result<()> {
    let mut pretree_lengths = [0u8; PRETREE_SYMBOLS];
    for length in &mut pretree_lengths {
        *length = bits.read(PRETREE_LENGTH_BITS)? as u8;
    }
    pretree.rebuild(&pretree_lengths)?;
    let changed = |old: u8, difference: u16| (old + CODE_LENGTHS - difference as u8) % CODE_LENGTHS;
    let mut at = 0;
    while at < lengths.len() {
        let symbol = pretree.decode(bits)?;
        let (run, length) = match symbol {
            PRETREE_ZEROS => (ZEROS_BASE + bits.read(ZEROS_BITS)? as usize, 0),
            PRETREE_MANY_ZEROS => (MANY_ZEROS_BASE + bits.read(MANY_ZEROS_BITS)? as usize, 0),
            PRETREE_SAME => {
                let run = SAME_BASE + bits.read(SAME_BITS)? as usize;
                match pretree.decode(bits)? {
                    difference if difference < u16::from(CODE_LENGTHS) => {
                        (run, changed(lengths[at], difference))
                    }
                    _ => return Err(Error::malformed("LZX run of code lengths without one")),
                }
            }
            difference => (1, changed(lengths[at], difference)),
        };
        let run = lengths
            .get_mut(at..at + run)
            .ok_or_else(|| Error::malformed("LZX run of code lengths past its tree"))?;
        run.fill(length);
        at += run.len();
    }
    Ok(())
}

/// Copies `length` bytes from `offset` back to `output[at..]`, byte by byte (a match may
/// overlap what it writes). Before the output stands `reference`, and zeros before that.
fn copy_match(output: &mut [u8], reference: &[u8], at: usize, offset: usize, length: usize) {
    for index in at..at + length {
        output[index] = match index.checked_sub(offset) {
            Some(source) => output[source],
            None => (reference.len() + index)
                .checked_sub(offset)
                .map_or(0, |source| reference[source]),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes bits high first into 16-bit little-endian words
    #[derive(Default)]
    struct Writer {
        bytes: Vec<u8>,
        word: u16,
        used: u32,
    }

    impl Writer {
        fn bits(&mut self, count: u32, value: u32) -> &mut Self {
            for bit in (0..count).rev() {
                self.word = self.word << 1 | (value >> bit & 1) as u16;
                self.used += 1;
                if self.used == WORD_BITS {
                    self.bytes.extend_from_slice(&self.word.to_le_bytes());
                    (self.word, self.used) = (0, 0);
                }
            }
            self
        }

        /// The stream so far, its last word padded with zeros
        fn finish(&mut self) -> Vec<u8> {
            if self.used != 0 {
                self.bits(WORD_BITS - self.used, 0);
            }
            std::mem::take(&mut self.bytes)
        }

        /// 20 pretree lengths giving `symbols` codes of `length` bits (in symbol order)
        fn pretree(&mut self, symbols: &[u16], length: u32) -> &mut Self {
            for symbol in 0..PRETREE_SYMBOLS as u16 {
                let used = symbols.contains(&symbol);
                self.bits(PRETREE_LENGTH_BITS, if used { length } else { 0 });
            }
            self
        }
    }

    #[test]
    fn slots_follow_the_format() {
        let slots = slots(42);
        let pairs: Vec<(usize, u32)> = slots.iter().map(|s| (s.base, s.extra_bits)).collect();
        assert_eq!(pairs[..6], [(0, 0), (1, 0), (2, 0), (3, 0), (4, 1), (6, 1)]);
        assert_eq!(pairs[36], (0x4_0000, 17));
        assert_eq!(pairs[38], (0x8_0000, 17));
        assert_eq!(pairs[41], (0xE_0000, 17));
    }

    #[test]
    fn canonical_codes_go_by_length_then_symbol() {
        let mut tree = Tree::default();
        tree.rebuild(&[2, 1, 0, 2]).unwrap();
        // Symbol 1: 0; symbol 0: 10; symbol 3: 11
        let stream = Writer::default().bits(5, 0b0_10_11).finish();
        let mut bits = Bits::new(&stream);
        let decoded: Vec<u16> = (0..3).map(|_| tree.decode(&mut bits).unwrap()).collect();
        assert_eq!(decoded, [1, 0, 3]);
        assert!(tree.rebuild(&[1, 1, 1]).is_err());
    }

    #[test]
    fn uncompressed_blocks_take_padding_recent_offsets_and_an_odd_byte() {
        let mut writer = Writer::default();
        // No call translation, an uncompressed block of 3 bytes: 28 bits, so 4 of padding
        writer.bits(1, 0).bits(3, BLOCK_UNCOMPRESSED).bits(24, 3);
        let mut stream = writer.finish();
        for offset in [1u32, 1, 1] {
            stream.extend_from_slice(&offset.to_le_bytes());
        }
        stream.extend_from_slice(b"abc\0");
        // A second block of 2 bytes, its header 27 bits: 5 of padding
        let mut writer = Writer::default();
        writer.bits(3, BLOCK_UNCOMPRESSED).bits(24, 2);
        stream.extend_from_slice(&writer.finish());
        stream.extend_from_slice(&[0; 12]);
        stream.extend_from_slice(b"de");
        let mut output = [0u8; 5];
        Decoder::new(0x8000)
            .unwrap()
            .decode(&[], &stream, &mut output)
            .unwrap();
        assert_eq!(&output, b"abcde");
    }

    /// Code lengths of `count` unused symbols, as pretree symbol 18 (code 1 in the pretrees
    /// below) and a run length of 20 to 51
    fn unused(writer: &mut Writer, mut count: usize) {
        const LONGEST: usize = MANY_ZEROS_BASE + 31;
        while count != 0 {
            let run = match count {
                0..=LONGEST => count,
                _ if count - LONGEST < MANY_ZEROS_BASE => count - MANY_ZEROS_BASE,
                _ => LONGEST,
            };
            writer
                .bits(1, 1)
                .bits(MANY_ZEROS_BITS, (run - MANY_ZEROS_BASE) as u32);
            count -= run;
        }
    }

    /// A verbatim block whose main tree has two codes of one bit: literal 'x' (0) and a match
    /// of the most recent offset with length 2 (1). Symbols: match, literal, match.
    #[test]
    fn matches_reach_into_the_reference_and_overlap_the_output() {
        // Pretree symbol 16 (code 0) turns a length of 0 into 1
        const ONE_BIT_OR_UNUSED: [u16; 2] = [16, PRETREE_MANY_ZEROS];
        let literal = usize::from(b'x');
        let mut writer = Writer::default();
        writer.bits(1, 0).bits(3, BLOCK_VERBATIM).bits(24, 5);
        writer.pretree(&ONE_BIT_OR_UNUSED, 1);
        unused(&mut writer, literal);
        writer.bits(1, 0);
        unused(&mut writer, LITERALS - literal - 1);
        writer.pretree(&ONE_BIT_OR_UNUSED, 1).bits(1, 0);
        unused(&mut writer, LENGTH_HEADERS * 30 - 1);
        writer.pretree(&ONE_BIT_OR_UNUSED, 1);
        unused(&mut writer, LENGTH_SYMBOLS);
        let stream = writer.bits(3, 0b101).finish();
        let mut decoder = Decoder::new(0x8000).unwrap();
        let mut output = [0u8; 5];
        // The first match starts in the reference's last byte and goes on in its own output
        decoder.decode(b"..r", &stream, &mut output).unwrap();
        assert_eq!(&output, b"rrxxx");
        // Without reference data the match starts in the zeros before the output
        decoder.decode(&[], &stream, &mut output).unwrap();
        assert_eq!(&output, b"\0\0xxx");
    }

    #[test]
    fn rejects_unknown_windows_and_truncated_streams() {
        assert!(Decoder::new(0x1234).is_err());
        let mut output = [0u8; 4];
        assert!(Decoder::new(0x8000)
            .unwrap()
            .decode(&[], &[], &mut output)
            .is_err());
    }
}
