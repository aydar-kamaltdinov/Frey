// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Where a render target's samples lie in EDRAM: the one memory every colour and depth surface
//! of the Xenos is a reading of. A surface is a tile base (RB_COLOR_INFO / RB_DEPTH_INFO
//! COLOR_BASE / DEPTH_BASE), a pitch in pixels (RB_SURFACE_INFO SURFACE_PITCH), a sample count
//! (RB_SURFACE_INFO MSAA_SAMPLES) and a sample size (32 or 64 bits by its format). Two surfaces
//! over the same tiles read each other's bits: this module says which bits, so that colour
//! drawn as depth, depth read as colour, one format read as another, a 4x surface read as one
//! twice as wide all follow from one address function instead of a rule each.
//!
//! What is known and from where:
//! - 2048 tiles of 5120 bytes (10 MiB), a tile 80 × 16 samples of 32 bits or 40 × 16 of
//!   64 bits; bases count tiles; a surface's rows of tiles are its pitch in samples over the
//!   tile width, rounded up (the Xenos EDRAM layout the renderer has used since its start).
//! - 2x MSAA: a pixel's two samples one above the other (a tile 8 pixel rows tall); 4x: 2 × 2
//!   (a tile half as wide too). Which sample of a 4x pixel is where is not documented here:
//!   sample n at (n & 1, n >> 1) (`copy::SAMPLE_PLACES` names it in reports).
//! - Depth surfaces keep each tile's two halves (40 samples of 32 bits) the other way round from
//!   colour ones: Fallout: New Vegas's depth restored through colour came out in 40-pixel
//!   strips, each its neighbour's, until the halves were swapped (inferred from that title).
//! - Within a tile, samples row by row (inferred: every reading seen so far keeps the sample
//!   size, which this order cannot be told apart from; a reading that changes the sample size
//!   between 32 and 64 bits depends on it and is named in the report by its users).

pub mod format;
pub mod tiles;

/// Tiles in EDRAM
pub const TILES: u32 = 2048;
/// Bytes of a tile
pub const TILE_BYTES: u32 = 5120;
/// 32-bit words of a tile
pub const TILE_WORDS: u32 = TILE_BYTES / 4;
/// Rows of samples in a tile
pub const TILE_ROWS: u32 = 16;
/// 32-bit words in all of EDRAM
pub const WORDS: u32 = TILES * TILE_WORDS;

/// RB_SURFACE_INFO MSAA_SAMPLES
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Samples {
    One,
    Two,
    Four,
}

impl Samples {
    /// From RB_SURFACE_INFO bits 16-17 (0: 1x, 1: 2x, 2: 4x; 3 is not a sample count)
    pub fn from_field(field: u32) -> Option<Self> {
        match field {
            0 => Some(Samples::One),
            1 => Some(Samples::Two),
            2 => Some(Samples::Four),
            _ => None,
        }
    }

    /// Samples a pixel is across and down
    pub fn grid(self) -> (u32, u32) {
        match self {
            Samples::One => (1, 1),
            Samples::Two => (1, 2),
            Samples::Four => (2, 2),
        }
    }

    pub fn count(self) -> u32 {
        let (across, down) = self.grid();
        across * down
    }
}

/// A sample's size
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleSize {
    /// 8:8:8:8, 2:10:10:10 (fixed and 7e3), 16:16 (fixed and float), 32 float, depth D24S8
    Bits32,
    /// 16:16:16:16 (fixed and float), 32:32 float
    Bits64,
}

impl SampleSize {
    pub fn words(self) -> u32 {
        match self {
            SampleSize::Bits32 => 1,
            SampleSize::Bits64 => 2,
        }
    }

    /// Samples in a row of a tile
    pub fn tile_width(self) -> u32 {
        TILE_WORDS / TILE_ROWS / self.words()
    }
}

/// A rectangle of a surface's pixels
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// A colour or depth surface: where in EDRAM and how its samples are laid out
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Surface {
    /// First tile
    pub base: u32,
    /// Pixels a row
    pub pitch: u32,
    pub samples: Samples,
    pub size: SampleSize,
    /// A depth surface (each tile's halves swapped against colour)
    pub depth: bool,
}

impl Surface {
    /// Tiles in a row of tiles
    pub fn tiles_across(&self) -> u32 {
        let (across, _) = self.samples.grid();
        (self.pitch * across).div_ceil(self.size.tile_width())
    }

    /// Pixel rows in a row of tiles
    pub fn rows_per_tile(&self) -> u32 {
        let (_, down) = self.samples.grid();
        TILE_ROWS / down
    }

    /// Pixels across a tile
    pub fn pixels_per_tile(&self) -> u32 {
        let (across, _) = self.samples.grid();
        self.size.tile_width() / across
    }

    /// The tile (0..TILES) `tile_x` across and `tile_y` down from the surface's first: bases
    /// wrap round EDRAM
    pub fn tile(&self, tile_x: u32, tile_y: u32) -> u32 {
        (self.base + tile_y * self.tiles_across() + tile_x) % TILES
    }

    /// The first of the 32-bit words (`size.words()` of them) of sample `sample` of pixel
    /// (`x`, `y`)
    pub fn word(&self, x: u32, y: u32, sample: u32) -> u32 {
        let (across, down) = self.samples.grid();
        let width = self.size.tile_width();
        let sample_x = x * across + sample % across;
        let sample_y = y * down + sample / across;
        let mut inside_x = sample_x % width;
        if self.depth {
            inside_x = (inside_x + width / 2) % width;
        }
        let inside_y = sample_y % TILE_ROWS;
        let tile = self.tile(sample_x / width, sample_y / TILE_ROWS);
        tile * TILE_WORDS + (inside_y * width + inside_x) * self.size.words()
    }

    /// The other way from `word`: the pixel (x, y) a sample of which holds EDRAM word `word`,
    /// that sample, and which of the sample's words it is
    pub fn pixel_of(&self, word: u32) -> (u32, u32, u32, u32) {
        let (across, down) = self.samples.grid();
        let width = self.size.tile_width();
        let words = self.size.words();
        let inside = word % TILE_WORDS;
        let inside_sample = inside / words;
        let mut inside_x = inside_sample % width;
        if self.depth {
            // The halves swap back the way they were swapped (the width is even)
            inside_x = (inside_x + width / 2) % width;
        }
        let inside_y = inside_sample / width;
        let tile = (word / TILE_WORDS + TILES - self.base % TILES) % TILES;
        let tiles_across = self.tiles_across();
        let sample_x = (tile % tiles_across) * width + inside_x;
        let sample_y = (tile / tiles_across) * TILE_ROWS + inside_y;
        (
            sample_x / across,
            sample_y / down,
            sample_x % across + (sample_y % down) * across,
            inside % words,
        )
    }

    /// The pixel rectangles of the first `rows` rows over EDRAM tiles `tiles` (tiles it does
    /// not reach in those rows left out): neighbouring tiles of a row of tiles joined, and the
    /// same span in following rows of tiles joined downward
    pub fn tile_rects(&self, tiles: &[u32], rows: u32) -> Vec<Rect> {
        // Most loads are of tiles one after another: their rectangles follow from the two ends
        let index = |tile: u32| (tile % TILES + TILES - self.base % TILES) % TILES;
        let in_a_row = tiles
            .windows(2)
            .all(|pair| index(pair[1]) == index(pair[0]) + 1);
        match tiles.first() {
            Some(&first) if in_a_row => self.run_rects(index(first), tiles.len() as u32, rows),
            _ => self.scattered_rects(tiles, rows),
        }
    }

    /// `tile_rects` of the `count` tiles from the surface's tile `first` on
    fn run_rects(&self, first: u32, count: u32, rows: u32) -> Vec<Rect> {
        let across = self.tiles_across();
        let (wide, tall) = (self.pixels_per_tile(), self.rows_per_tile());
        let last = first + count - 1;
        let (top, bottom) = (first / across, last / across);
        let (left, right) = (first % across, last % across);
        // Rows of tiles `from..=to`, columns `columns`
        let mut rects = Vec::new();
        let mut block = |from: u32, to: u32, columns: std::ops::RangeInclusive<u32>| {
            let (x, y) = (columns.start() * wide, from * tall);
            if from > to || y >= rows || x >= self.pitch {
                return;
            }
            rects.push(Rect {
                x,
                y,
                width: ((columns.end() - columns.start() + 1) * wide).min(self.pitch - x),
                height: ((to - from + 1) * tall).min(rows - y),
            });
        };
        if top == bottom {
            block(top, top, left..=right);
            return rects;
        }
        // A first row begun past the left edge, whole rows, a last row ended before the right
        let whole_from = if left == 0 { top } else { top + 1 };
        let whole_to = if right == across - 1 {
            bottom
        } else {
            bottom - 1
        };
        if left != 0 {
            block(top, top, left..=across - 1);
        }
        block(whole_from, whole_to, 0..=across - 1);
        if right != across - 1 {
            block(bottom, bottom, 0..=right);
        }
        rects
    }

    /// `tile_rects` of tiles in any order
    fn scattered_rects(&self, tiles: &[u32], rows: u32) -> Vec<Rect> {
        let across = self.tiles_across();
        let (wide, tall) = (self.pixels_per_tile(), self.rows_per_tile());
        let mut places: Vec<(u32, u32)> = tiles
            .iter()
            .map(|&tile| {
                let index = (tile % TILES + TILES - self.base % TILES) % TILES;
                (index / across, index % across)
            })
            .filter(|&(row, column)| row * tall < rows && column * wide < self.pitch)
            .collect();
        places.sort_unstable();
        places.dedup();
        // Spans of neighbouring tiles in each row of tiles
        let mut spans: Vec<(u32, u32, u32)> = Vec::new();
        for (row, column) in places {
            match spans.last_mut() {
                Some((r, first, count)) if *r == row && *first + *count == column => *count += 1,
                _ => spans.push((row, column, 1)),
            }
        }
        let mut rects: Vec<Rect> = Vec::new();
        for (row, first, count) in spans {
            let x = first * wide;
            let width = (count * wide).min(self.pitch - x);
            let y = row * tall;
            let height = tall.min(rows - y);
            // Below the same span of the row of tiles above: one rectangle
            if let Some(above) = rects
                .iter_mut()
                .rev()
                .find(|r| r.x == x && r.width == width && r.y + r.height == y)
            {
                above.height += height;
            } else {
                rects.push(Rect {
                    x,
                    y,
                    width,
                    height,
                });
            }
        }
        rects
    }

    /// The tiles `rows` pixel rows of the surface cover, in order (a tile once even when the
    /// surface wraps round EDRAM onto itself)
    pub fn tiles(&self, rows: u32) -> impl Iterator<Item = u32> + '_ {
        let (first, count) = self.span(rows);
        (0..count).map(move |index| (first + index) % TILES)
    }

    /// The same tiles as their first one and their number (`tiles::Tiles::claim_span`)
    pub fn span(&self, rows: u32) -> (u32, u32) {
        let count = (rows.div_ceil(self.rows_per_tile()) * self.tiles_across()).min(TILES);
        (self.base % TILES, count)
    }

    /// The EDRAM tiles `rect` (clamped horizontally to `0..self.pitch`) touches, in scanline
    /// order, each tile at most once.
    pub fn rect_tiles(&self, rect: Rect) -> Vec<u32> {
        match self.tile_box(rect, false) {
            Some((tx0, tx1, ty0, ty1)) => self.collect_tile_box(tx0, tx1, ty0, ty1),
            None => Vec::new(),
        }
    }

    /// The EDRAM tiles every sample of which lies inside `rect` (and within `0..self.pitch`),
    /// in scanline order, each tile at most once.
    pub fn whole_tiles(&self, rect: Rect) -> Vec<u32> {
        match self.tile_box(rect, true) {
            Some((tx0, tx1, ty0, ty1)) => self.collect_tile_box(tx0, tx1, ty0, ty1),
            None => Vec::new(),
        }
    }

    /// `rect_tiles` as their first tile and their number, when they are one after another
    /// (the rectangle reaches every tile across, or lies in one row of tiles) and each comes
    /// once. Most resolves and clears are of whole surfaces: no list of tiles is made
    pub fn rect_span(&self, rect: Rect) -> Option<(u32, u32)> {
        self.box_span(self.tile_box(rect, false)?)
    }

    /// `whole_tiles` as their first tile and their number (see `rect_span`)
    pub fn whole_span(&self, rect: Rect) -> Option<(u32, u32)> {
        self.box_span(self.tile_box(rect, true)?)
    }

    /// Whether every tile `rect` touches lies wholly inside it, and there is one
    pub fn covers_whole_tiles(&self, rect: Rect) -> bool {
        let touched = self.tile_box(rect, false);
        touched.is_some() && touched == self.tile_box(rect, true)
    }

    /// Columns `.0...1` and rows `.2...3` of the tiles `rect` touches, or only those wholly
    /// inside it (`whole`); None when there are none
    fn tile_box(&self, rect: Rect, whole: bool) -> Option<(u32, u32, u32, u32)> {
        let right = rect.x.saturating_add(rect.width).min(self.pitch);
        let bottom = rect.y.saturating_add(rect.height);
        if right <= rect.x || bottom <= rect.y {
            return None;
        }
        let (wide, tall) = (self.pixels_per_tile(), self.rows_per_tile());
        let (tx0, tx1, ty0, ty1) = if whole {
            (
                rect.x.div_ceil(wide),
                right / wide,
                rect.y.div_ceil(tall),
                bottom / tall,
            )
        } else {
            (
                rect.x / wide,
                right.div_ceil(wide),
                rect.y / tall,
                bottom.div_ceil(tall),
            )
        };
        (tx1 > tx0 && ty1 > ty0).then_some((tx0, tx1, ty0, ty1))
    }

    fn box_span(&self, (tx0, tx1, ty0, ty1): (u32, u32, u32, u32)) -> Option<(u32, u32)> {
        let across = self.tiles_across();
        let one_row = ty1 - ty0 == 1;
        if !(one_row || (tx0 == 0 && tx1 == across)) {
            return None;
        }
        let count = (ty1 - ty0).checked_mul(tx1 - tx0)?;
        (count <= TILES).then(|| (self.tile(tx0, ty0), count))
    }

    fn collect_tile_box(&self, tx0: u32, tx1: u32, ty0: u32, ty1: u32) -> Vec<u32> {
        let mut seen = [false; TILES as usize];
        let mut out = Vec::new();
        for ty in ty0..ty1.min(ty0.saturating_add(TILES)) {
            for tx in tx0..tx1 {
                let tile = self.tile(tx, ty);
                if !seen[tile as usize] {
                    seen[tile as usize] = true;
                    out.push(tile);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn colour(base: u32, pitch: u32, samples: Samples) -> Surface {
        Surface {
            base,
            pitch,
            samples,
            size: SampleSize::Bits32,
            depth: false,
        }
    }

    #[test]
    fn edram_is_ten_mebibytes_of_tiles_of_80_by_16_words() {
        assert_eq!(WORDS * 4, 10 * 1024 * 1024);
        assert_eq!(SampleSize::Bits32.tile_width(), 80);
        assert_eq!(SampleSize::Bits64.tile_width(), 40);
    }

    #[test]
    fn a_1280_wide_surface_rows_its_tiles_sixteen_across() {
        let surface = colour(0, 1280, Samples::One);
        assert_eq!(surface.tiles_across(), 16);
        // Pixel (80, 16): the tile below-right of the first, its first word
        assert_eq!(surface.word(80, 16, 0), (16 + 1) * TILE_WORDS);
        // Pixel (3, 2) of the first tile: row 2, column 3
        assert_eq!(surface.word(3, 2, 0), 2 * 80 + 3);
        // An odd pitch rounds up (880: 11 tiles)
        assert_eq!(colour(0, 880, Samples::One).tiles_across(), 11);
        assert_eq!(colour(0, 881, Samples::One).tiles_across(), 12);
    }

    #[test]
    fn a_4x_surface_is_the_samples_of_one_twice_as_wide_and_tall() {
        let msaa = colour(0x540, 640, Samples::Four);
        let wide = colour(0x540, 1280, Samples::One);
        for (x, y) in [(0, 0), (39, 7), (40, 8), (319, 175), (639, 351)] {
            for sample in 0..4 {
                let (dx, dy) = (sample & 1, sample >> 1);
                assert_eq!(
                    msaa.word(x, y, sample),
                    wide.word(2 * x + dx, 2 * y + dy, 0),
                    "pixel ({x}, {y}) sample {sample}"
                );
            }
        }
        assert_eq!(msaa.rows_per_tile(), 8);
        assert_eq!(msaa.pixels_per_tile(), 40);
    }

    #[test]
    fn a_2x_surface_is_the_samples_of_one_twice_as_tall() {
        let msaa = colour(7, 1280, Samples::Two);
        let tall = colour(7, 1280, Samples::One);
        for (x, y) in [(0, 0), (79, 7), (80, 8), (1279, 359)] {
            for sample in 0..2 {
                assert_eq!(msaa.word(x, y, sample), tall.word(x, 2 * y + sample, 0));
            }
        }
    }

    #[test]
    fn depth_keeps_each_tiles_halves_the_other_way_round() {
        let depth = Surface {
            depth: true,
            ..colour(0x540, 1280, Samples::One)
        };
        let colour = colour(0x540, 1280, Samples::One);
        // Depth pixel x is colour pixel x ± 40 within its tile, the rows as they are
        assert_eq!(depth.word(0, 5, 0), colour.word(40, 5, 0));
        assert_eq!(depth.word(45, 5, 0), colour.word(5, 5, 0));
        assert_eq!(depth.word(80 + 39, 17, 0), colour.word(80 + 79, 17, 0));
    }

    #[test]
    fn a_64_bit_sample_takes_two_words_and_tiles_are_40_samples_wide() {
        let surface = Surface {
            size: SampleSize::Bits64,
            ..colour(0, 640, Samples::One)
        };
        assert_eq!(surface.tiles_across(), 16);
        assert_eq!(surface.word(1, 0, 0), 2);
        assert_eq!(surface.word(0, 1, 0), 80);
        assert_eq!(surface.word(40, 0, 0), TILE_WORDS);
    }

    #[test]
    fn bases_wrap_round_edram() {
        let surface = colour(TILES - 1, 1280, Samples::One);
        assert_eq!(surface.tile(0, 0), TILES - 1);
        assert_eq!(surface.tile(1, 0), 0);
        assert_eq!(surface.word(80, 0, 0), 0);
        let tiles: Vec<u32> = surface.tiles(16).collect();
        assert_eq!(tiles.len(), 16);
        assert_eq!(tiles[0], TILES - 1);
        assert_eq!(tiles[1], 0);
    }

    #[test]
    fn tiles_become_the_rectangles_of_pixels_they_hold() {
        let surface = colour(100, 200, Samples::One);
        // 3 tiles across (the last 40 pixels wide), 16 rows each
        let rect = |x, y, width, height| Rect {
            x,
            y,
            width,
            height,
        };
        // Tiles one after another come out as tiles in any order do
        for (base, pitch) in [(100, 200), (0, 1120), (1008, 560), (7, 80)] {
            let surface = colour(base, pitch, Samples::One);
            let across = surface.tiles_across();
            for first in 0..across + 2 {
                for count in 1..3 * across + 2 {
                    let tiles: Vec<u32> = (first..first + count).map(|i| base + i).collect();
                    for rows in [16, 40, 720] {
                        assert_eq!(
                            surface.run_rects(first, count, rows),
                            surface.scattered_rects(&tiles, rows),
                            "base {base} pitch {pitch} first {first} count {count} rows {rows}"
                        );
                    }
                }
            }
        }
        assert_eq!(surface.tile_rects(&[100], 720), [rect(0, 0, 80, 16)]);
        assert_eq!(surface.tile_rects(&[101, 102], 720), [rect(80, 0, 120, 16)]);
        // Whole rows of tiles join downward; the rows asked for bound the last
        assert_eq!(
            surface.tile_rects(&[100, 101, 102, 103, 104, 105, 106, 107, 108], 40),
            [rect(0, 0, 200, 40)]
        );
        // Tiles below the rows asked for, and before the base, are left out
        assert_eq!(surface.tile_rects(&[109, 99], 40), []);
        // A 4x surface's tile is 40 x 8 pixels
        let msaa = colour(0, 640, Samples::Four);
        assert_eq!(msaa.tile_rects(&[17], 720), [rect(40, 8, 40, 8)]);
        // Depth tiles hold the same pixels (their halves only swap within)
        let depth = Surface {
            depth: true,
            ..surface
        };
        assert_eq!(depth.tile_rects(&[104], 720), [rect(80, 16, 80, 16)]);
    }

    #[test]
    fn a_word_leads_back_to_the_sample_it_is_of() {
        let surfaces = [
            colour(0, 1280, Samples::One),
            colour(7, 640, Samples::Four),
            colour(2040, 320, Samples::Two),
            Surface {
                depth: true,
                ..colour(3, 560, Samples::One)
            },
            Surface {
                size: SampleSize::Bits64,
                ..colour(100, 200, Samples::Four)
            },
        ];
        for surface in surfaces {
            for (x, y) in [(0, 0), (39, 15), (40, 16), (199, 33), (123, 7)] {
                for sample in 0..surface.samples.count() {
                    for part in 0..surface.size.words() {
                        let word = surface.word(x, y, sample) + part;
                        assert_eq!(surface.pixel_of(word), (x, y, sample, part), "{surface:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn every_word_of_a_surface_is_its_own() {
        // No two samples of a surface share a word (720p, 4x and 2x, colour and depth)
        for surface in [
            colour(0, 1280, Samples::One),
            colour(0, 640, Samples::Four),
            colour(0, 1280, Samples::Two),
            Surface {
                depth: true,
                ..colour(0, 1280, Samples::One)
            },
        ] {
            let (across, down) = surface.samples.grid();
            let (width, height) = (surface.pitch, 720 / down);
            let mut seen = vec![false; WORDS as usize];
            for y in 0..height {
                for x in 0..width {
                    for sample in 0..across * down {
                        let word = surface.word(x, y, sample) as usize;
                        assert!(!seen[word], "{surface:?}: ({x}, {y}) {sample}");
                        seen[word] = true;
                    }
                }
            }
        }
    }

    /// The spans of a rectangle's tiles are its lists of tiles, when the tiles are one after
    /// another; whole tiles alone are told from tiles touched
    #[test]
    fn spans_of_rectangles_are_their_tiles_in_a_row() {
        let surface = Surface {
            base: 2040,
            pitch: 320,
            samples: Samples::One,
            size: SampleSize::Bits32,
            depth: false,
        };
        let (wide, tall) = (surface.pixels_per_tile(), surface.rows_per_tile());
        let across = surface.tiles_across();
        let rect = |x, y, width, height| Rect {
            x,
            y,
            width,
            height,
        };
        let listed = |(first, count): (u32, u32)| -> Vec<u32> {
            (0..count).map(|index| (first + index) % TILES).collect()
        };
        // The whole width, wrapping round EDRAM; a part of one row of tiles
        for r in [
            rect(0, 0, 320, 5 * tall),
            rect(0, tall, 320, 3 * tall),
            rect(wide, 2 * tall, 2 * wide, tall),
            rect(3, 5, 320, 2 * tall),
        ] {
            assert_eq!(
                surface.rect_span(r).map(listed),
                Some(surface.rect_tiles(r))
            );
        }
        let whole = rect(0, tall, 320, 2 * tall);
        assert_eq!(
            surface.whole_span(whole).map(listed),
            Some(surface.whole_tiles(whole))
        );
        assert!(surface.covers_whole_tiles(whole));
        // Some columns over several rows are not one after another
        assert_eq!(surface.rect_span(rect(wide, 0, wide, 2 * tall)), None);
        assert!(across > 2);
        // Half a tile row more touches tiles it does not cover
        assert!(!surface.covers_whole_tiles(rect(0, 0, 320, tall + tall / 2)));
        assert!(!surface.covers_whole_tiles(rect(0, 0, 0, tall)));
    }
}
