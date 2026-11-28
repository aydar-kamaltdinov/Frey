// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The display controller's colour lookup table: the gamma ramp scanout puts every front-buffer
//! pixel through (games set brightness with it: Forza Horizon 2's brightness slider).
//!
//! Register names and the upload sequence (index once, then one 30-bit colour a write, the index
//! counting on) from AMD's AVIVO display block as the Linux radeon driver programs it
//! (`avivo_crtc_load_lut`). The D3D runtime uploads either table: 256 colours through
//! DC_LUT_30_COLOR (RW_MODE 0) or 128 piecewise-linear segments through DC_LUT_PWL_DATA
//! (RW_MODE 1), three writes (red, green, blue) a segment.

/// Byte offsets of the LUT registers in the MMIO window
pub const DC_LUT_RW_MODE: u32 = 0x6484;
pub const DC_LUT_RW_INDEX: u32 = 0x6488;
pub const DC_LUT_PWL_DATA: u32 = 0x6490;
pub const DC_LUT_30_COLOR: u32 = 0x6494;
pub const DC_LUT_WRITE_EN_MASK: u32 = 0x649C;
/// D1GRPH_CONTROL (dword index of byte 0x6104): the scanout surface's format in bits 8-10,
/// 1 = 2:10:10:10 (AVIVO, radeon's AVIVO_D1GRPH_CONTROL_32BPP_ARGB2101010)
pub const D1GRPH_CONTROL: u32 = 0x6104 / 4;
const GRPH_FORMAT_SHIFT: u32 = 8;
const GRPH_FORMAT_MASK: u32 = 0x7;
const GRPH_FORMAT_2101010: u32 = 1;

/// RW_MODE values: which table the data registers reach
const MODE_TABLE: u32 = 0;
const MODE_PWL: u32 = 1;

pub const TABLE_ENTRIES: usize = 256;
pub const PWL_SEGMENTS: usize = 128;
const CHANNELS: usize = 3;
/// 10 bits a channel in DC_LUT_30_COLOR: red at bit 20, green at 10, blue at 0
const CHANNEL_BITS: u32 = 10;
const CHANNEL_MAX: u32 = (1 << CHANNEL_BITS) - 1;
/// PWL data: segment base in the low half, its rise over the segment in the high half, both
/// 16-bit fractions of full scale. Unconfirmed: inferred from the ramp the D3D runtime uploads
/// (an identity ramp has bases k x 0x200 and rises up to 0x200; the last base 0xFE00 plus its
/// rise 0x1C0 ends at 0xFFC0, 1023 in the top 10 bits).
const PWL_HALF_BITS: u32 = 16;
const PWL_HALF_MASK: u32 = 0xFFFF;
/// 10-bit inputs a PWL segment covers (1024 / 128)
const PWL_SEGMENT_INPUTS: u32 = 8;
/// The write enable mask with every channel on
const ALL_CHANNELS: u32 = 0x7;

/// Fixed, versioned snapshot of both ramps and the write-port cursor for renderer replays.
/// Last register values cannot reconstruct repeated writes to the LUT's indexed data ports.
const GAMMA_SNAPSHOT_HEADER: usize = 10;
pub(crate) const GAMMA_SNAPSHOT_WORDS: usize =
    GAMMA_SNAPSHOT_HEADER + TABLE_ENTRIES + PWL_SEGMENTS * CHANNELS;
const GAMMA_SNAPSHOT_VERSION: u32 = 1;

/// Which table scanout uses
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LutKind {
    Table,
    Pwl,
}

#[derive(Clone, Debug)]
pub struct GammaLut {
    mode: u32,
    index: u32,
    /// The channel the next PWL write fills (red, green, blue, then the next segment)
    pwl_channel: usize,
    write_mask: u32,
    table: [u32; TABLE_ENTRIES],
    pwl: [[u32; CHANNELS]; PWL_SEGMENTS],
    /// The table written last (reports; scanout picks its table by the front buffer's format,
    /// see `for_front_buffer`)
    shown: LutKind,
    /// Counts data writes: a change means the ramp changed
    pub generation: u64,
    /// All recognized port writes, including cursor resets and ignored data writes. A replay
    /// must snapshot these too: sorted register deltas cannot reproduce the upload order.
    revision: u64,
}

impl Default for GammaLut {
    /// The identity ramp in both tables
    fn default() -> Self {
        let table = std::array::from_fn(|entry| {
            let value = (entry as u32) << 2 | (entry as u32) >> 6;
            value << (2 * CHANNEL_BITS) | value << CHANNEL_BITS | value
        });
        let pwl = std::array::from_fn(|segment| {
            let step = (1 << PWL_HALF_BITS) / PWL_SEGMENTS as u32;
            [step << PWL_HALF_BITS | segment as u32 * step; CHANNELS]
        });
        Self {
            mode: MODE_TABLE,
            index: 0,
            pwl_channel: 0,
            write_mask: ALL_CHANNELS,
            table,
            pwl,
            shown: LutKind::Table,
            generation: 0,
            revision: 0,
        }
    }
}

impl GammaLut {
    pub(crate) fn snapshot(&self) -> [u32; GAMMA_SNAPSHOT_WORDS] {
        let mut words = [0; GAMMA_SNAPSHOT_WORDS];
        words[..GAMMA_SNAPSHOT_HEADER].copy_from_slice(&[
            GAMMA_SNAPSHOT_VERSION,
            self.mode,
            self.index,
            self.pwl_channel as u32,
            self.write_mask,
            match self.shown {
                LutKind::Table => 0,
                LutKind::Pwl => 1,
            },
            self.generation as u32,
            (self.generation >> 32) as u32,
            self.revision as u32,
            (self.revision >> 32) as u32,
        ]);
        words[GAMMA_SNAPSHOT_HEADER..GAMMA_SNAPSHOT_HEADER + TABLE_ENTRIES]
            .copy_from_slice(&self.table);
        for (out, segment) in words[GAMMA_SNAPSHOT_HEADER + TABLE_ENTRIES..]
            .chunks_exact_mut(CHANNELS)
            .zip(&self.pwl)
        {
            out.copy_from_slice(segment);
        }
        words
    }

    pub(crate) fn from_snapshot(words: &[u32; GAMMA_SNAPSHOT_WORDS]) -> Result<Self, &'static str> {
        if words[0] != GAMMA_SNAPSHOT_VERSION {
            return Err("unsupported gamma snapshot version");
        }
        if words[3] >= CHANNELS as u32 {
            return Err("invalid gamma snapshot PWL channel");
        }
        let shown = match words[5] {
            0 => LutKind::Table,
            1 => LutKind::Pwl,
            _ => return Err("invalid gamma snapshot table selection"),
        };
        Ok(Self {
            mode: words[1],
            index: words[2],
            pwl_channel: words[3] as usize,
            write_mask: words[4],
            shown,
            generation: words[6] as u64 | (words[7] as u64) << 32,
            revision: words[8] as u64 | (words[9] as u64) << 32,
            table: std::array::from_fn(|i| words[GAMMA_SNAPSHOT_HEADER + i]),
            pwl: std::array::from_fn(|i| {
                std::array::from_fn(|channel| {
                    words[GAMMA_SNAPSHOT_HEADER + TABLE_ENTRIES + i * CHANNELS + channel]
                })
            }),
        })
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    /// A write of the LUT register at byte `offset`; false when it is none of them.
    pub fn write(&mut self, offset: u32, value: u32) -> bool {
        match offset {
            DC_LUT_RW_MODE => self.mode = value,
            DC_LUT_RW_INDEX => {
                self.index = value;
                self.pwl_channel = 0;
            }
            DC_LUT_WRITE_EN_MASK => self.write_mask = value,
            DC_LUT_30_COLOR if self.mode == MODE_TABLE => {
                let entry = self.index as usize % TABLE_ENTRIES;
                self.table[entry] = merge_channels(self.table[entry], value, self.write_mask);
                self.index += 1;
                self.shown = LutKind::Table;
                self.generation += 1;
                if self.index as usize == TABLE_ENTRIES {
                    self.log_upload(LutKind::Table);
                }
            }
            DC_LUT_PWL_DATA if self.mode == MODE_PWL => {
                let segment = self.index as usize % PWL_SEGMENTS;
                self.pwl[segment][self.pwl_channel] = value;
                self.pwl_channel += 1;
                if self.pwl_channel == CHANNELS {
                    self.pwl_channel = 0;
                    self.index += 1;
                    if self.index as usize == PWL_SEGMENTS {
                        self.log_upload(LutKind::Pwl);
                    }
                }
                self.shown = LutKind::Pwl;
                self.generation += 1;
            }
            DC_LUT_30_COLOR | DC_LUT_PWL_DATA => {}
            _ => return false,
        }
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// Debugging (env FREY_LOG_GAMMA): a finished upload's green channel at a few inputs
    fn log_upload(&self, kind: LutKind) {
        static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*LOG.get_or_init(|| std::env::var("FREY_LOG_GAMMA").is_ok()) {
            return;
        }
        let samples: Vec<String> = [0u32, 64, 128, 256, 512, 768, 1023]
            .iter()
            .map(|&input| format!("{input}:{}", self.output_of(kind, 1, input)))
            .collect();
        eprintln!("gamma upload {kind:?} (green): {}", samples.join(" "));
    }

    pub fn shown(&self) -> LutKind {
        self.shown
    }

    /// The output (0..=1023) of `channel` (0 red, 1 green, 2 blue) for a 10-bit input
    pub fn output(&self, channel: usize, input: u32) -> u32 {
        self.output_of(self.shown, channel, input)
    }

    /// `output` through the table of `kind`
    pub fn output_of(&self, kind: LutKind, channel: usize, input: u32) -> u32 {
        let input = input.min(CHANNEL_MAX);
        match kind {
            LutKind::Table => {
                let shift = CHANNEL_BITS * (CHANNELS - 1 - channel) as u32;
                self.table[(input >> 2) as usize] >> shift & CHANNEL_MAX
            }
            LutKind::Pwl => {
                let word = self.pwl[(input / PWL_SEGMENT_INPUTS) as usize][channel];
                let (base, rise) = (word & PWL_HALF_MASK, word >> PWL_HALF_BITS);
                let value = base + rise * (input % PWL_SEGMENT_INPUTS) / PWL_SEGMENT_INPUTS;
                (value >> (PWL_HALF_BITS - CHANNEL_BITS)).min(CHANNEL_MAX)
            }
        }
    }

    /// The table scanout uses, by D1GRPH_CONTROL (which the D3D runtime writes every frame):
    /// PWL for a 2:10:10:10 surface, the 256-entry table otherwise. Unconfirmed: inferred from
    /// the runtime, which writes D1GRPH_CONTROL 0x100 and DC_LUTA_CONTROL 3 before each PWL
    /// upload and 0 and 0 before each 256-entry one (Forza Horizon 2: PWL during its intros and
    /// while applying the brightness setting, the identity table in menus with videos).
    pub fn scanout_kind(grph_control: u32) -> LutKind {
        if grph_control >> GRPH_FORMAT_SHIFT & GRPH_FORMAT_MASK == GRPH_FORMAT_2101010 {
            LutKind::Pwl
        } else {
            LutKind::Table
        }
    }

    /// Per channel, the 8-bit output of `kind`'s table for each 8-bit input
    pub fn rgb8(&self, kind: LutKind) -> [[u8; 256]; CHANNELS] {
        std::array::from_fn(|channel| {
            std::array::from_fn(|input| {
                let wide = (input as u32) << 2 | (input as u32) >> 6;
                (self.output_of(kind, channel, wide) >> 2) as u8
            })
        })
    }

    /// Per 10-bit input, `kind`'s outputs as 16-bit fractions (red, green, blue, 1)
    pub fn rgb16(&self, kind: LutKind) -> Vec<[u16; 4]> {
        let widen = |value: u32| (value << 6 | value >> 4) as u16;
        (0..=CHANNEL_MAX)
            .map(|input| {
                let out = |channel| widen(self.output_of(kind, channel, input));
                [out(0), out(1), out(2), u16::MAX]
            })
            .collect()
    }

    /// Whether `kind`'s table maps every 8-bit input to itself
    pub fn is_identity(&self, kind: LutKind) -> bool {
        self.rgb8(kind).iter().all(|channel| {
            channel
                .iter()
                .enumerate()
                .all(|(input, &output)| input as u8 == output)
        })
    }
}

/// `value`'s channels the write enable mask lets through over `old`. Unconfirmed bit order:
/// bit 0 blue, 1 green, 2 red, as the channels lie in the colour word.
fn merge_channels(old: u32, value: u32, mask: u32) -> u32 {
    (0..CHANNELS as u32).fold(old, |colour, channel| {
        if mask & (1 << channel) == 0 {
            return colour;
        }
        let bits = CHANNEL_MAX << (CHANNEL_BITS * channel);
        colour & !bits | value & bits
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_ramp_is_identity() {
        let lut = GammaLut::default();
        assert!(lut.is_identity(LutKind::Table) && lut.is_identity(LutKind::Pwl));
        assert_eq!(lut.rgb16(LutKind::Table)[1023], [u16::MAX; 4]);
    }

    #[test]
    fn invalid_gamma_snapshot_metadata_is_rejected() {
        let mut words = GammaLut::default().snapshot();
        words[0] += 1;
        assert!(GammaLut::from_snapshot(&words).is_err());
        words = GammaLut::default().snapshot();
        words[3] = CHANNELS as u32;
        assert!(GammaLut::from_snapshot(&words).is_err());
    }

    #[test]
    fn table_upload_counts_the_index_on() {
        let mut lut = GammaLut::default();
        lut.write(DC_LUT_RW_MODE, MODE_TABLE);
        lut.write(DC_LUT_RW_INDEX, 0);
        for entry in 0..TABLE_ENTRIES as u32 {
            let half = entry * 2;
            lut.write(DC_LUT_30_COLOR, half << 20 | half << 10 | half);
        }
        assert_eq!(lut.output(0, 1020), 255 * 2);
        assert_eq!(lut.rgb8(LutKind::Table)[1][200], 100);
    }

    #[test]
    fn pwl_upload_fills_red_green_blue_a_segment() {
        let mut lut = GammaLut::default();
        lut.write(DC_LUT_RW_MODE, MODE_PWL);
        lut.write(DC_LUT_RW_INDEX, 0);
        for segment in 0..PWL_SEGMENTS as u32 {
            // Red at half brightness, green and blue as they were
            lut.write(DC_LUT_PWL_DATA, 0x100 << 16 | segment * 0x100);
            lut.write(DC_LUT_PWL_DATA, 0x200 << 16 | segment * 0x200);
            lut.write(DC_LUT_PWL_DATA, 0x200 << 16 | segment * 0x200);
        }
        assert_eq!(lut.shown(), LutKind::Pwl);
        assert_eq!(lut.rgb8(LutKind::Pwl)[0][254], 127);
        assert_eq!(lut.rgb8(LutKind::Pwl)[1][254], 254);
    }
}
