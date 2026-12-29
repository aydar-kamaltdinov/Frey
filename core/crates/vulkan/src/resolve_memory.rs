// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Resolve outputs as guest memory. A resolve writes a rectangle of EDRAM into memory in the
//! tiled layout of its destination (rows of `pitch` elements, `frey_gpu::tiling::tiled_offset`);
//! the renderer keeps the result as an image on the GPU instead of writing memory. These rules
//! keep those images a faithful cache of that memory.
//!
//! - The tiled layout keeps every band of `block_rows` rows (32 rows for elements of 4 bytes and
//!   more, 64 for 2, 128 for 1) in one block of memory, the blocks one after another: a surface's
//!   memory is `Layout::bytes`.
//! - Within a block the rows interleave, so which rows of a block hold what is not a byte
//!   range. Each output's rows are therefore kept on a row line: row `y` at `base + y × row`
//!   (`row` = the pitch × element size). Two layouts of the same pitch and element size whose
//!   bases lie whole blocks apart are the same surface seen from two places (`Layout::same_rows`):
//!   their row lines coincide, and a write of some rows in one is exactly those rows in the
//!   other. Between other layouts only whole blocks can be told apart (`Layout::blocks`).
//! - `Layout::place`: a destination inside an output is a place in it (a band) only where the
//!   layouts are the same rows (predicated tiling resolves its bands so: Alone in the Dark's
//!   069CA000 = 068E3000 + 224 rows). A surface starting inside a block of another one is not a
//!   rectangle of it: its rows run across the other's rows (memory reused for another surface).
//! - `Ranges`: the rows of an output's row line it does not hold as memory is now (never
//!   written into it, or written since by another output); a read takes each row from the
//!   output that holds it.

use frey_gpu::tiling::{tiled_offset, TILE};

/// Elements of this many bytes and more keep every 32 rows in one block of memory; smaller
/// ones pair rows of tiles (2 bytes: 64 rows, 1 byte: 128) (`frey_gpu::tiling::tiled_offset`;
/// checked by a test below)
const ROW_BLOCK_MIN_BYTES: u32 = 4;
const WATCH_PAGE_BYTES: u32 = 4096;

/// Where an output (or a texture) lies in memory
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub base: u32,
    /// Elements a row (the destination pitch)
    pub pitch: u32,
    /// Rows
    pub height: u32,
    /// Bytes an element takes in memory
    pub texel_bytes: u32,
}

impl Layout {
    /// Rows the layout keeps in one block of memory
    pub fn block_rows(&self) -> u32 {
        TILE * (ROW_BLOCK_MIN_BYTES / self.texel_bytes.clamp(1, ROW_BLOCK_MIN_BYTES))
    }

    /// Bytes of one block of rows
    pub fn block_bytes(&self) -> u32 {
        self.block_rows() * self.row()
    }

    /// Bytes a row takes in memory (its share of a block)
    pub fn row(&self) -> u32 {
        self.pitch.next_multiple_of(TILE) * self.texel_bytes
    }

    /// Rows `first..end` on the row line
    pub fn rows(&self, first: u32, end: u32) -> (u32, u32) {
        let row = self.row();
        (
            self.base.wrapping_add(first * row),
            self.base.wrapping_add(end.max(first) * row),
        )
    }

    /// All its rows on the row line
    pub fn line(&self) -> (u32, u32) {
        self.rows(0, self.height)
    }

    /// The memory the surface takes: whole blocks of rows
    pub fn bytes(&self) -> (u32, u32) {
        let block = self.block_bytes();
        (
            self.base,
            self.base
                .wrapping_add(self.height.div_ceil(self.block_rows()) * block),
        )
    }

    /// Upper bound of the actual texel writes, excluding untouched padding at the end.
    /// For narrow elements the last occupied byte can fall short of the last interleaved
    /// row block. For each coordinate's position within a tile, the tiled byte address
    /// increases with the tile index, so only the last 32 columns and rows can reach it.
    pub fn write_end(&self) -> u32 {
        if self.height == 0
            || self.height.is_multiple_of(self.block_rows())
            || self.texel_bytes >= ROW_BLOCK_MIN_BYTES
        {
            return self.bytes().1;
        }
        let width = self.pitch.next_multiple_of(TILE);
        let mut end = 0;
        for y in self.height.saturating_sub(TILE)..self.height {
            for x in width.saturating_sub(TILE)..width {
                let element = frey_gpu::tiling::tiled_offset(x, y, width, self.texel_bytes);
                end = end.max((element + 1) * self.texel_bytes);
            }
        }
        self.base.wrapping_add(end)
    }

    /// End of the guest-memory watch for a nonempty copy into this layout.
    /// Tiled destinations are page-aligned; the bus tracks writes at page granularity.
    pub fn copied_watch_end(
        &self,
        [x, y]: [u32; 2],
        [width, height]: [u32; 2],
        tiled: bool,
    ) -> u32 {
        let (last_x, last_y) = (x + width - 1, y + height - 1);
        if !tiled {
            return self.base + (last_y * self.pitch + last_x + 1) * self.texel_bytes;
        }
        let tile_y = last_y / TILE * TILE;
        // For 1, 2 and 4-byte texels the last tile determines the page. For wider
        // texels a tile spans several pages. Within it, the low four Y bits choose
        // the highest page touched; Y bit 4 interleaves texels within those pages.
        let page_y = if self.texel_bytes > 4 && y < tile_y + 16 && last_y >= tile_y + 16 {
            tile_y + 15
        } else {
            last_y
        };
        let last = frey_gpu::tiling::tiled_offset(last_x, page_y, self.pitch, self.texel_bytes);
        self.base + (last * self.texel_bytes + 1).next_multiple_of(WATCH_PAGE_BYTES)
    }

    /// Exact guest bytes written by this rectangle, including the endian transform
    /// of a partial word. Unwritten pixels and tile padding can belong to the CPU.
    pub fn copied_ranges(
        &self,
        [x, y]: [u32; 2],
        [width, height]: [u32; 2],
        tiled: bool,
        endian: u32,
    ) -> Ranges {
        if width == 0 || height == 0 {
            return Ranges::default();
        }
        let bytes = self.texel_bytes;
        let row = self.pitch * bytes;
        let whole_blocks =
            self.pitch.is_multiple_of(TILE) && (y | height).is_multiple_of(self.block_rows());
        if width == self.pitch && (!tiled || whole_blocks) && (endian == 0 || row.is_multiple_of(4))
        {
            return (self.base + y * row, self.base + (y + height) * row).into();
        }
        if !tiled {
            return self.copied_runs(x..x + width, y..y + height, false, endian);
        }

        // Each tile repeats the same swizzle at its own origin. For 1- and
        // 2-byte elements its two halves occupy separate lanes of a 4 KiB page.
        // Each lane is ordered across tiles, even when a page spans tile rows.
        let narrow = bytes < ROW_BLOCK_MIN_BYTES;
        let half = tiled_offset(0, TILE / 2, TILE, bytes) * bytes;
        let mut lower = Ranges::default();
        let mut upper = Ranges::default();
        let mut previous = None;
        let mut runs = Ranges::default();
        for ty in (y / TILE * TILE..y + height).step_by(TILE as usize) {
            let rows = y.saturating_sub(ty)..(y + height - ty).min(TILE);
            for tx in (x / TILE * TILE..x + width).step_by(TILE as usize) {
                let base = self.base + tiled_offset(tx, ty, self.pitch, bytes) * bytes;
                let cols = x.saturating_sub(tx)..(x + width - tx).min(TILE);
                if cols == (0..TILE) && rows == (0..TILE) {
                    let size = TILE * TILE * bytes;
                    if narrow {
                        lower.push((base, base + size / 2));
                        upper.push((base + half, base + half + size / 2));
                    } else {
                        lower.push((base, base + size));
                    }
                    continue;
                }
                // A clipped row of tiles usually repeats one edge many times.
                let shape = (cols, rows.clone());
                if previous.as_ref() != Some(&shape) {
                    runs = self.copied_runs(shape.0.clone(), shape.1.clone(), true, endian);
                    previous = Some(shape);
                }
                for (start, end) in runs.iter() {
                    let lane = if narrow && start >= half {
                        &mut upper
                    } else {
                        &mut lower
                    };
                    lane.push((base + start, base + end));
                }
            }
        }
        lower.union(upper);
        lower
    }

    /// A linear rectangle in guest memory, or one clipped tile relative to
    /// its origin. In a tile, each run ends at an 8-column or 16-byte boundary.
    fn copied_runs(
        &self,
        cols: std::ops::Range<u32>,
        rows: std::ops::Range<u32>,
        tiled: bool,
        endian: u32,
    ) -> Ranges {
        let bytes = self.texel_bytes;
        let stride = (16 / bytes).min(8);
        // Byte lane permutation in frey_gpu::compressed::swap_endian.
        let xor = match endian {
            1 => 1,
            2 => 3,
            3 => 2,
            _ => 0,
        };
        let mut runs = Vec::new();
        for y in rows {
            let mut x = cols.start;
            while x < cols.end {
                let (element, next) = if tiled {
                    (
                        tiled_offset(x, y, TILE, bytes),
                        (x + 1).next_multiple_of(stride).min(cols.end),
                    )
                } else {
                    (y * self.pitch + x, cols.end)
                };
                let mut start = element * bytes;
                let mut end = start + (next - x) * bytes;
                // Whole words stay whole. Only the two ends can change coverage.
                if xor != 0 {
                    while start < end && !start.is_multiple_of(4) {
                        let at = start ^ xor;
                        runs.push((at, at + 1));
                        start += 1;
                    }
                    while start < end && !end.is_multiple_of(4) {
                        end -= 1;
                        let at = end ^ xor;
                        runs.push((at, at + 1));
                    }
                }
                if start < end {
                    runs.push((start, end));
                }
                x = next;
            }
        }
        runs.sort_unstable_by_key(|r| r.0);
        let base = if tiled { 0 } else { self.base };
        let mut ranges = Ranges::default();
        for (start, end) in runs {
            ranges.push((base + start, base + end));
        }
        ranges
    }

    /// `range` of the row line widened to the whole blocks of memory it lies in
    pub fn blocks(&self, (start, end): (u32, u32)) -> (u32, u32) {
        let block = self.block_bytes();
        let first = start.wrapping_sub(self.base) / block;
        let last = end.wrapping_sub(self.base).div_ceil(block);
        (
            self.base.wrapping_add(first * block),
            self.base.wrapping_add(last * block),
        )
    }

    /// Whether `other` is the same surface seen from another place: same pitch and element
    /// size, bases whole blocks apart (their row lines coincide)
    pub fn same_rows(&self, other: &Layout) -> bool {
        self.pitch == other.pitch
            && self.texel_bytes == other.texel_bytes
            && self.base.abs_diff(other.base) % self.block_bytes() == 0
    }

    /// Where `inner`, a rectangle `width` elements wide written in the same pitch and element
    /// size at a later address, lies in this output as one of its bands: (x, y). Predicated
    /// tiling resolves its bands so. Stacked bands start whole blocks of rows on (Alone in the
    /// Dark's 069CA000 = 068E3000 + 224 rows); bands side by side start whole tiles on within a
    /// block of rows (Far Cry 3's 1280-wide scene: 864 columns, then 416 at 27 tiles × 4 KiB
    /// on). For elements of 4 bytes and more a tile's elements keep their places shifted by
    /// whole tiles (`frey_gpu::tiling::tiled_offset`; checked by a test below); smaller ones
    /// pair rows of tiles, so their bands are only stacked.
    pub fn place(&self, inner: &Layout, width: u32) -> Option<(u32, u32)> {
        if inner.base <= self.base
            || inner.pitch != self.pitch
            || inner.texel_bytes != self.texel_bytes
        {
            return None;
        }
        let offset = inner.base - self.base;
        let y = offset / self.block_bytes() * self.block_rows();
        let within_block = offset % self.block_bytes();
        let x = match within_block {
            0 => 0,
            // Beside another band: the same destination (its rows as tall as this output's),
            // whole tiles on. A shorter surface a whole number of tiles into a block of rows is
            // memory reused, not a band (Far Cry 3's 1024×384 targets at 06B21000, 06B23000…
            // inside a 1024×1024 output: placed there, their own images went stale)
            _ if self.texel_bytes >= ROW_BLOCK_MIN_BYTES
                && inner.height == self.height
                && within_block.is_multiple_of(self.tile_bytes()) =>
            {
                within_block / self.tile_bytes() * TILE
            }
            _ => return None,
        };
        let inside = x + width <= self.pitch && y + inner.height <= self.height;
        inside.then_some((x, y))
    }

    /// Where `inner`, a rectangle `width` elements wide of the same pitch and element size
    /// starting a whole number of tiles into this surface, lies in it: (x, y). For elements
    /// of 4 bytes and more the tiles lie one after another, row of tiles by row of tiles, each
    /// tile's elements in the same places (`frey_gpu::tiling::tiled_offset`; checked by a test
    /// below), so a resolve to the address of tile (tx, ty) with the surface's pitch writes
    /// the surface's own elements from (32 tx, 32 ty) on, as long as it stays left of the
    /// surface's right edge. Far Cry 3 fills a 1024×1024 map so, a 64×64 cell at a time.
    /// Only for a surface known as one texture (`texture_parts`): elsewhere such an address
    /// is memory reused (`place`).
    pub fn place_tiles(&self, inner: &Layout, width: u32) -> Option<(u32, u32)> {
        if inner.base < self.base
            || inner.pitch != self.pitch
            || inner.texel_bytes != self.texel_bytes
            || self.texel_bytes < ROW_BLOCK_MIN_BYTES
        {
            return None;
        }
        let tile_bytes = TILE * TILE * self.texel_bytes;
        let offset = inner.base - self.base;
        if !offset.is_multiple_of(tile_bytes) {
            return None;
        }
        let tiles_across = self.pitch.next_multiple_of(TILE) / TILE;
        let tile = offset / tile_bytes;
        let (x, y) = (tile % tiles_across * TILE, tile / tiles_across * TILE);
        let inside = x + width <= self.pitch && y + inner.height <= self.height;
        inside.then_some((x, y))
    }

    /// Bytes of one tile's column of a block of rows: TILE elements by `block_rows`
    fn tile_bytes(&self) -> u32 {
        TILE * self.block_rows() * self.texel_bytes
    }
}

/// Existing live resolve output eligible to absorb a resolve as a band or tile cell.
#[derive(Clone, Copy)]
pub(crate) struct BandCandidate {
    pub memory: Layout,
    pub version: u64,
    pub whole_texture: bool,
    pub full_extent: bool,
}

impl BandCandidate {
    /// Before the first texture fetch, a grid update must cover whole tiles
    /// and declare exactly the rows left in the full destination.
    fn place_cell(&self, cell: &Layout, width: u32, rows_left: u32) -> Option<(u32, u32)> {
        if self.whole_texture {
            return self.memory.place_tiles(cell, width);
        }
        if !self.full_extent
            || cell.base <= self.memory.base
            || width >= self.memory.pitch
            || !width.is_multiple_of(TILE)
            || !cell.height.is_multiple_of(TILE)
        {
            return None;
        }
        self.memory
            .place_tiles(cell, width)
            .filter(|&(_, y)| y + rows_left == self.memory.height)
    }
}

/// Pick the newest candidate whose memory contains `written` (`copy_end_x` wide, declared
/// destination height `dest_height`, `PA_SC_WINDOW_OFFSET` `window`) as a band (`Layout::place`)
/// or, when `allow_whole_texture`, as a tile cell (`Layout::place_tiles`).
///
/// For a band (`Layout::place`), either the declared destination height fits inside the
/// candidate's remaining rows (`y + dest_height <= candidate.height`), or the title kept the
/// parent surface's full height (`dest_height == candidate.height`, as D3D `EndTiling` does in
/// Beyond Good & Evil HD's three 1280×720 bands) with `PA_SC_WINDOW_OFFSET == (-x, -y)`.
/// A standalone surface starting part-way through an older surface of the same height with
/// `window == (0, 0)` (e.g. Far Cry 3's 640×352 targets 160 rows inside an older 640×352 output)
/// satisfies neither and stays its own output.
/// Candidates no newer than `exact_version` (an active output of the exact format and size at
/// `written.base`) are also excluded.
pub(crate) fn find_band(
    candidates: impl IntoIterator<Item = BandCandidate> + Clone,
    written: &Layout,
    copy_end_x: u32,
    dest_height: u32,
    window: (i32, i32),
    exact_version: Option<u64>,
    allow_whole_texture: bool,
) -> Option<(u32, u32, u32)> {
    let newer = |c: &BandCandidate| exact_version.is_none_or(|v| c.version > v);
    let place = candidates
        .clone()
        .into_iter()
        .filter(newer)
        .filter_map(|c| {
            c.memory
                .place(written, copy_end_x)
                .filter(|&(x, y)| {
                    y + dest_height <= c.memory.height
                        || (dest_height == c.memory.height && window == (-(x as i32), -(y as i32)))
                })
                .map(|(x, y)| (c.version, c.memory.base, x, y))
        })
        .max_by_key(|&(version, ..)| version)
        .map(|(_, base, x, y)| (base, x, y));
    if place.is_some() || !allow_whole_texture {
        return place;
    }
    candidates
        .into_iter()
        .filter(newer)
        .filter_map(|c| {
            c.place_cell(written, copy_end_x, dest_height)
                .map(|(x, y)| (c.version, c.memory.base, x, y))
        })
        .max_by_key(|&(version, ..)| version)
        .map(|(_, base, x, y)| (base, x, y))
}

/// Ranges `start..end` of a row line or guest bytes, kept sorted and disjoint
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Ranges(Vec<(u32, u32)>);

impl From<(u32, u32)> for Ranges {
    fn from(range: (u32, u32)) -> Self {
        let mut ranges = Self::default();
        ranges.add(range);
        ranges
    }
}

impl Ranges {
    /// Append a nonempty range in ascending order of start address.
    fn push(&mut self, (start, end): (u32, u32)) {
        if let Some(last) = self.0.last_mut() {
            debug_assert!(last.0 <= start);
            if start <= last.1 {
                last.1 = last.1.max(end);
                return;
            }
        }
        self.0.push((start, end));
    }

    /// Merge two ordered lists in one pass, including interleaved tile fragments.
    pub fn union(&mut self, other: Self) {
        if self.is_empty() {
            *self = other;
        } else if let [range] = other.0.as_slice() {
            self.add(*range);
        } else if !other.is_empty() {
            let mut left = std::mem::take(self).0.into_iter().peekable();
            self.0.reserve(left.len() + other.0.len());
            for right in other.0 {
                while let Some(range) = left.next_if(|r| r.0 <= right.0) {
                    self.push(range);
                }
                self.push(right);
            }
            for range in left {
                self.push(range);
            }
        }
    }

    pub fn add(&mut self, (start, end): (u32, u32)) {
        if start >= end {
            return;
        }
        let (mut start, mut end) = (start, end);
        self.0.retain(|&(s, e)| {
            if e < start || s > end {
                true
            } else {
                start = start.min(s);
                end = end.max(e);
                false
            }
        });
        let at = self.0.partition_point(|&(s, _)| s < start);
        self.0.insert(at, (start, end));
    }

    pub fn remove(&mut self, (start, end): (u32, u32)) {
        if start >= end {
            return;
        }
        let mut kept = Vec::with_capacity(self.0.len() + 1);
        for &(s, e) in &self.0 {
            if e <= start || s >= end {
                kept.push((s, e));
                continue;
            }
            if s < start {
                kept.push((s, start));
            }
            if e > end {
                kept.push((end, e));
            }
        }
        self.0 = kept;
    }

    /// Remove the texels claimed by a later resolve. Both lists are sorted,
    /// so even two interleaved sets of tile fragments take one pass.
    pub fn subtract(&mut self, newer: &Self) {
        let (Some(&(first, _)), Some(&(_, last))) = (newer.0.first(), newer.0.last()) else {
            return;
        };
        if self.is_empty() || !self.intersects((first, last)) {
            return;
        }
        if newer.0.len() == 1 && first <= self.0[0].0 && last >= self.0.last().unwrap().1 {
            self.0.clear();
            return;
        }
        let mut cuts = newer.iter().peekable();
        let mut kept = Vec::with_capacity(self.0.len());
        for &(mut start, end) in &self.0 {
            while let Some(&(from, to)) = cuts.peek() {
                if from >= end {
                    break;
                }
                if start < from {
                    kept.push((start, from));
                }
                start = start.max(to);
                if to >= end {
                    break;
                }
                cuts.next();
            }
            if start < end {
                kept.push((start, end));
            }
        }
        self.0 = kept;
    }

    pub fn intersects(&self, (start, end): (u32, u32)) -> bool {
        if start >= end {
            return false;
        }
        let at = self.0.partition_point(|&(_, e)| e <= start);
        self.0.get(at).is_some_and(|&(s, _)| s < end)
    }

    /// From `at`, outside these ranges: where the next range starts (`u32::MAX`: none); inside
    /// one: None
    pub fn clear_until(&self, at: u32) -> Option<u32> {
        let mut next = u32::MAX;
        for &(s, e) in &self.0 {
            if s <= at && at < e {
                return None;
            }
            if s > at {
                next = next.min(s);
            }
        }
        Some(next)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn as_slice(&self) -> &[(u32, u32)] {
        &self.0
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.0.iter().copied()
    }

    /// Whether every point in `start..end` lies inside these (sorted, merged) ranges.
    pub fn covers(&self, (start, end): (u32, u32)) -> bool {
        if start >= end {
            return true;
        }
        let at = self.0.partition_point(|&(_, e)| e < end);
        self.0.get(at).is_some_and(|&(s, _)| s <= start)
    }
}

/// The bytes two ranges share
pub(crate) fn overlap(a: (u32, u32), b: (u32, u32)) -> Option<(u32, u32)> {
    let (start, end) = (a.0.max(b.0), a.1.min(b.1));
    (start < end).then_some((start, end))
}

/// What a write of `written` (a range of the writer's row line) makes stale in another
/// output: exactly those rows when both are the same rows, else every block of the other's
/// that shares memory with the blocks written (rows within a block interleave in memory)
pub(crate) fn stale_after(
    writer: &Layout,
    written: (u32, u32),
    writer_end: u32,
    other: &Layout,
) -> Option<(u32, u32)> {
    if writer.same_rows(other) {
        return overlap(other.line(), written);
    }
    let (first, end) = writer.blocks(written);
    let common = overlap(other.bytes(), (first, end.min(writer_end)))?;
    overlap(other.line(), other.blocks(common))
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_gpu::bus::GpuBus;

    fn layout(base: u32, pitch: u32, height: u32) -> Layout {
        Layout {
            base,
            pitch,
            height,
            texel_bytes: 4,
        }
    }

    #[test]
    fn copied_ranges_match_the_bytes_packed_and_swapped() {
        for bytes in [1, 2, 4, 8, 16] {
            for (pitch, crop, extent) in [
                (5, [1, 0], [1, 5]),
                (7, [0, 1], [7, 3]),
                (32, [31, 31], [1, 1]),
                (45, [3, 5], [37, 86]),
                (96, [32, 32], [64, 64]),
                (96, [7, 17], [82, 64]),
                (128, [0, 0], [128, 128]),
                (128, [0, 32], [128, 16]),
                (160, [1, 1], [158, 65]),
            ] {
                let [x, y] = crop;
                let [width, height] = extent;
                let output = Layout {
                    texel_bytes: bytes,
                    ..layout(0x12000, pitch, y + height)
                };
                for tiled in [false, true] {
                    let capacity = frey_gpu::tiling::tiled_extent(pitch, output.height, bytes);
                    let mut mask = vec![0; capacity as usize];
                    for row in y..y + height {
                        for col in x..x + width {
                            let index = if tiled {
                                tiled_offset(col, row, pitch, bytes)
                            } else {
                                row * pitch + col
                            };
                            mask[(index * bytes) as usize..((index + 1) * bytes) as usize].fill(1);
                        }
                    }
                    for endian in 0..=3 {
                        let mut expected = mask.clone();
                        frey_gpu::compressed::swap_endian(&mut expected, endian);
                        let ranges = output.copied_ranges(crop, extent, tiled, endian);
                        let mut actual = vec![0; expected.len()];
                        let mut previous = None;
                        for (start, end) in ranges.iter() {
                            assert!(start < end && previous.is_none_or(|last| last < start));
                            previous = Some(end);
                            actual[(start - output.base) as usize..(end - output.base) as usize]
                                .fill(1);
                        }
                        assert!(
                            actual == expected,
                            "{output:?} {crop:?} {extent:?} {tiled} {endian}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn merging_ranges_bridges_adjacent_and_overlapping_fragments() {
        let mut ranges = Ranges::default();
        ranges.union(Ranges(vec![(2, 3), (5, 6), (8, 11), (15, 18)]));
        ranges.union(Ranges(vec![(1, 5), (8, 9), (10, 12), (20, 22)]));
        assert_eq!(ranges, Ranges(vec![(1, 6), (8, 12), (15, 18), (20, 22)]));
        ranges.union((6, 20).into());
        ranges.union((25, 25).into());
        assert_eq!(ranges, Ranges(vec![(1, 22)]));
    }

    #[test]
    fn narrow_resolve_padding_does_not_invalidate_the_following_depth_map() {
        let writer = Layout {
            base: 0x1000,
            pitch: 1120,
            height: 720,
            texel_bytes: 1,
        };
        let depth = layout(writer.base + 0xCA000, 1024, 1024);
        let written = writer.line();
        assert_eq!(
            stale_after(&writer, written, writer.bytes().1, &depth),
            Some(depth.rows(0, 32))
        );
        let last = (0..writer.height)
            .flat_map(|y| (0..writer.pitch).map(move |x| (x, y)))
            .map(|(x, y)| frey_gpu::tiling::tiled_offset(x, y, writer.pitch, 1))
            .max()
            .unwrap();
        assert_eq!(writer.write_end(), writer.base + last + 1);
        assert!(writer.write_end() <= depth.base);
        assert_eq!(
            stale_after(&writer, written, writer.write_end(), &depth),
            None
        );

        let overlapping = layout(writer.write_end() - 4096, 1024, 32);
        assert_eq!(
            stale_after(&writer, written, writer.write_end(), &overlapping),
            Some(overlapping.line())
        );
    }

    #[test]
    fn tiled_watch_ends_on_the_last_page_with_a_copied_texel() {
        for texel_bytes in [1, 2, 4, 8, 16] {
            for (pitch, origin, size) in [
                (8, [0, 0], [8, 64]),
                (45, [1, 2], [35, 86]),
                (96, [32, 13], [64, 8]),
                (96, [31, 33], [17, 20]),
                (96, [48, 50], [34, 8]),
                (1120, [0, 0], [1120, 720]),
            ] {
                let [x, y] = origin;
                let [width, height] = size;
                let output = Layout {
                    base: 0x1000,
                    pitch,
                    height: y + height,
                    texel_bytes,
                };
                let last = (y..y + height)
                    .flat_map(|y| (x..x + width).map(move |x| (x, y)))
                    .map(|(x, y)| frey_gpu::tiling::tiled_offset(x, y, pitch, texel_bytes))
                    .max()
                    .unwrap();
                assert_eq!(
                    output.copied_watch_end(origin, size, true),
                    output.base + (last * texel_bytes + 1).next_multiple_of(WATCH_PAGE_BYTES)
                );
                assert_eq!(
                    output.copied_watch_end(origin, size, false),
                    output.base + ((y + height - 1) * pitch + x + width) * texel_bytes
                );
            }
        }
    }

    #[test]
    fn a_cpu_write_in_the_tiled_tail_invalidates_the_resolve() {
        let output = layout(0x1000, 8, 64);
        let bytes = output.copied_watch_end([0, 0], [8, 64], true) - output.base;
        let last = output.base + frey_gpu::tiling::tiled_offset(7, 63, 8, 4) * 4;
        let compact_bytes = output.pitch * output.height * output.texel_bytes;
        assert!(last >= output.base + compact_bytes.next_multiple_of(WATCH_PAGE_BYTES));
        let mut bus = frey_gpu::replay::ReplayBus::default();
        bus.watch_for_textures(output.base, bytes);
        let version = bus.range_version(output.base, bytes);
        let epoch = bus.texture_epoch();
        bus.write_physical(last, 1);
        let tail_version = bus.range_version(output.base, bytes);
        let tail_epoch = bus.texture_epoch();
        assert_ne!(tail_version, version);
        assert_ne!(tail_epoch, epoch);
        assert_eq!(bus.range_version(output.base, compact_bytes), version);

        bus.write_physical(output.base + bytes, 2);
        assert_eq!(bus.range_version(output.base, bytes), tail_version);
        assert_eq!(bus.texture_epoch(), tail_epoch);
    }

    #[test]
    fn rows_of_a_block_are_one_block_of_memory_and_blocks_follow_one_another() {
        // What `bytes`, `blocks` and `same_rows` rely on, checked against the tiled layout
        for bytes in [1u32, 2, 4, 8, 16] {
            let width = 96;
            let rows = Layout {
                base: 0,
                pitch: width,
                height: 0,
                texel_bytes: bytes,
            }
            .block_rows();
            assert_eq!(rows, [128, 64, 32, 32, 32][bytes.trailing_zeros() as usize]);
            for block in 0..3u32 {
                let first = block * rows * width;
                for y in block * rows..(block + 1) * rows {
                    for x in 0..width {
                        let element = frey_gpu::tiling::tiled_offset(x, y, width, bytes);
                        assert!(
                            (first..first + rows * width).contains(&element),
                            "{bytes} {x} {y}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bands_of_predicated_tiling_are_places_in_their_output() {
        // Alone in the Dark's 1056-wide outputs: bands of 224 rows at base + 224 rows
        let output = layout(0x068E_3000, 1056, 600);
        assert_eq!(output.row(), 1056 * 4);
        assert_eq!(
            output.place(&layout(0x069C_A000, 1056, 224), 1056),
            Some((0, 224))
        );
        assert_eq!(
            output.place(&layout(0x06AB_1000, 1056, 152), 1056),
            Some((0, 448))
        );
        // Another pitch, another element size or its own base: no place
        assert_eq!(output.place(&layout(0x069C_A000, 1024, 224), 1024), None);
        assert_eq!(
            output.place(
                &Layout {
                    texel_bytes: 8,
                    ..layout(0x069C_A000, 1056, 224)
                },
                1056
            ),
            None
        );
        assert_eq!(output.place(&output, 1056), None);
    }

    #[test]
    fn bands_side_by_side_are_places_in_their_output() {
        // Far Cry 3's 1280×704 scene in two bands: 864 columns at 05435000, the other 416 at
        // 05450000, 27 tiles of 4 KiB on
        let scene = layout(0x0543_5000, 1280, 704);
        let right = layout(0x0545_0000, 1280, 704);
        assert_eq!(scene.place(&right, 416), Some((864, 0)));
        // Wider than the columns left: a surface of its own
        assert_eq!(scene.place(&right, 417), None);
        // Half a tile on: no band
        assert_eq!(scene.place(&layout(0x0545_0800, 1280, 704), 416), None);
        // 2-byte elements pair rows of tiles: only stacked bands
        let narrow = Layout {
            texel_bytes: 2,
            ..scene
        };
        assert_eq!(
            narrow.place(
                &Layout {
                    texel_bytes: 2,
                    ..right
                },
                416
            ),
            None
        );
    }

    #[test]
    fn a_shorter_surface_tiles_into_an_output_is_no_band() {
        // Far Cry 3: 1024-wide targets of 384 / 448 / 512 rows at 8 KiB steps were placed in
        // the 1024×1024 output at 068D3000 ("band at (576,640)"): each is a surface of its own
        let output = layout(0x068D_3000, 1024, 1024);
        for (base, height) in [(0x06B6_5000, 384), (0x06B2_7000, 448), (0x06AE_5000, 512)] {
            assert_eq!(
                output.place(&layout(base, 1024, height), 128),
                None,
                "{base:08X}"
            );
        }
        // The same destination declared again, a whole number of tiles on: a band beside
        let scene = layout(0x0543_5000, 1280, 704);
        assert_eq!(
            scene.place(&layout(0x0545_0000, 1280, 704), 416),
            Some((864, 0))
        );
    }

    #[test]
    fn a_band_side_by_side_keeps_every_element_in_place() {
        // A band k tiles to the right, written from its own base, puts each element where the
        // whole surface has it (the shift `place` relies on)
        for bytes in [4, 8, 16] {
            let pitch = 1280;
            for tiles in [1, 27] {
                let shift = tiles * TILE;
                let band_base = frey_gpu::tiling::tiled_offset(shift, 0, pitch, bytes);
                for y in (0..96).step_by(3) {
                    for x in (0..pitch - shift).step_by(7) {
                        assert_eq!(
                            frey_gpu::tiling::tiled_offset(x + shift, y, pitch, bytes),
                            band_base + frey_gpu::tiling::tiled_offset(x, y, pitch, bytes),
                            "{bytes} bytes, {tiles} tiles, ({x},{y})"
                        );
                    }
                }
            }
        }
    }

    /// Far Cry 3's map: 1024×1024 at 06893000, 64×64 cells resolved to their tiles' addresses
    /// with the map's pitch and the rows left below them
    #[test]
    fn a_resolve_at_whole_tiles_is_a_place_in_a_texture() {
        let map = layout(0x0689_3000, 1024, 1024);
        let cell = |base: u32| layout(base, 1024, 64);
        assert_eq!(map.place_tiles(&cell(0x0689_F000), 64), Some((384, 0)));
        assert_eq!(map.place_tiles(&cell(0x06B6_7000), 64), Some((640, 704)));
        assert_eq!(map.place_tiles(&cell(0x06A5_D000), 64), Some((320, 448)));
        // Not at a whole tile, another pitch, past the right edge or the last row: none
        assert_eq!(map.place_tiles(&cell(0x0689_F800), 64), None);
        assert_eq!(map.place_tiles(&layout(0x0689_F000, 512, 64), 64), None);
        assert_eq!(map.place_tiles(&cell(0x0689_3000 + 31 * 4096), 64), None);
        assert_eq!(
            map.place_tiles(&cell(0x0689_3000 + 31 * 32 * 4096), 64),
            None
        );
        // Elements of 2 bytes pair rows of tiles: no such places
        let narrow = Layout {
            texel_bytes: 2,
            ..map
        };
        let inner = Layout {
            texel_bytes: 2,
            ..cell(0x0689_F000)
        };
        assert_eq!(narrow.place_tiles(&inner, 64), None);
    }

    /// `place_tiles`: every element of a rectangle at whole tiles lies where the surface
    /// keeps it
    #[test]
    fn a_place_at_whole_tiles_keeps_every_element_in_place() {
        for bytes in [4, 8] {
            let pitch = 256;
            let surface = Layout {
                base: 0,
                pitch,
                height: 256,
                texel_bytes: bytes,
            };
            for (tile_x, tile_y) in [(1, 0), (3, 2), (7, 5)] {
                let (at_x, at_y) = (tile_x * TILE, tile_y * TILE);
                let base = frey_gpu::tiling::tiled_offset(at_x, at_y, pitch, bytes) * bytes;
                let inner = Layout {
                    base,
                    pitch,
                    height: 64,
                    texel_bytes: bytes,
                };
                if at_x + 64 > pitch {
                    assert_eq!(surface.place_tiles(&inner, 64), None);
                    continue;
                }
                assert_eq!(surface.place_tiles(&inner, 64), Some((at_x, at_y)));
                for y in 0..64 {
                    for x in 0..64 {
                        assert_eq!(
                            frey_gpu::tiling::tiled_offset(x + at_x, y + at_y, pitch, bytes),
                            base / bytes + frey_gpu::tiling::tiled_offset(x, y, pitch, bytes),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_surface_inside_a_block_of_rows_is_no_place() {
        // "band at (704,32)" in an earlier log: 06665000 starts 55 tiles into 0662E000, but
        // its 1056 columns do not fit beside column 704: memory reused, no band
        let output = layout(0x0662_E000, 1056, 672);
        assert_eq!(output.place(&layout(0x0666_5000, 1056, 224), 1056), None);
        // 2-byte elements: 32 rows in is inside a block of 64
        let narrow = Layout {
            texel_bytes: 2,
            ..layout(0x1000_0000, 1056, 600)
        };
        assert_eq!(
            narrow.place(
                &Layout {
                    base: 0x1000_0000 + 1056 * 32 * 2,
                    ..narrow
                },
                1056
            ),
            None
        );
        assert_eq!(
            narrow.place(
                &Layout {
                    base: 0x1000_0000 + 1056 * 64 * 2,
                    height: 64,
                    ..narrow
                },
                1056
            ),
            Some((0, 64))
        );
    }

    #[test]
    fn a_place_lies_inside_its_output() {
        // 224 rows on: past a 224-row output, inside it once it grew to 448. Forza Horizon 2's
        // 720-row scene starting at row 480 of a 720-row output is its own image
        let output = layout(0x06EF_1000, 1056, 224);
        assert_eq!(output.place(&layout(0x06FD_8000, 1056, 224), 1056), None);
        assert_eq!(
            layout(0x06EF_1000, 1056, 448).place(&layout(0x06FD_8000, 1056, 224), 1056),
            Some((0, 224))
        );
        let scene = layout(0x1000_0000, 1280, 720);
        assert_eq!(
            scene.place(&layout(0x1000_0000 + 480 * 1280 * 4, 1280, 720), 1280),
            None
        );
    }

    #[test]
    fn a_partial_write_of_the_same_rows_leaves_the_rest_of_its_block() {
        // Alone in the Dark writes a band of 152 rows where 224 were: rows 152-223 keep the
        // earlier band, though rows 128-159 share a block
        let earlier = layout(0x0677_9000, 1056, 448);
        let later = layout(0x0677_9000, 1056, 672);
        let written = later.rows(0, 152);
        assert_eq!(
            stale_after(&later, written, later.write_end(), &earlier),
            Some(earlier.rows(0, 152))
        );
    }

    #[test]
    fn a_write_in_another_layout_makes_whole_blocks_stale() {
        let output = layout(0x1000_0000, 1056, 600);
        // A 1024-wide surface 3 rows of `output` on, writing its rows 0-9
        let other = layout(0x1000_0000 + 3 * output.row(), 1024, 64);
        let stale = stale_after(&other, other.rows(0, 10), other.write_end(), &output).unwrap();
        // Its first block lies in output's first two blocks
        assert_eq!(stale, output.rows(0, 64));
        // Far away: nothing
        assert_eq!(
            stale_after(
                &layout(0x2000_0000, 1024, 64),
                (0x2000_0000, 0x2000_1000),
                0x2000_1000,
                &output
            ),
            None
        );
    }

    #[test]
    fn newer_fragments_replace_only_the_bytes_they_cover() {
        let mut older = Ranges(vec![(2, 5), (7, 10), (12, 15), (20, 32)]);
        older.subtract(&Ranges(vec![(0, 3), (4, 13), (15, 18), (21, 22), (23, 24)]));
        assert_eq!(older.0, [(3, 4), (13, 15), (20, 21), (22, 23), (24, 32)]);
        older.subtract(&Ranges::from((3, 32)));
        assert!(older.is_empty());
    }

    #[test]
    fn ranges_merge_split_and_answer() {
        let mut ranges = Ranges::default();
        ranges.add((10, 20));
        ranges.add((30, 40));
        ranges.add((20, 30));
        assert_eq!(ranges, Ranges(vec![(10, 40)]));
        assert!(ranges.covers((10, 40)));
        assert!(ranges.covers((12, 38)));
        assert!(ranges.covers((20, 20)));
        assert!(!ranges.covers((9, 40)));
        assert!(!ranges.covers((10, 41)));
        ranges.remove((15, 25));
        assert_eq!(ranges, Ranges(vec![(10, 15), (25, 40)]));
        assert!(ranges.covers((10, 15)));
        assert!(!ranges.covers((10, 40)));
        assert!(ranges.intersects((14, 16)));
        assert!(!ranges.intersects((15, 25)));
        assert_eq!(ranges.clear_until(15), Some(25));
        assert_eq!(ranges.clear_until(12), None);
        assert_eq!(ranges.clear_until(40), Some(u32::MAX));
        ranges.remove((0, 100));
        assert!(ranges.is_empty());
        assert_eq!(overlap((0, 10), (5, 20)), Some((5, 10)));
        assert_eq!(overlap((0, 10), (10, 20)), None);
    }

    #[test]
    fn a_grid_update_keeps_the_pitch_and_remaining_rows_of_its_parent() {
        let parent = BandCandidate {
            memory: layout(0x0400_0000, 768, 768),
            version: 1,
            whole_texture: false,
            full_extent: true,
        };
        for y in (0..768).step_by(64) {
            for x in (0..768).step_by(64) {
                let base = parent.memory.base + 4 * frey_gpu::tiling::tiled_offset_32(x, y, 768);
                let cell = layout(base, 768, 64);
                if base == parent.memory.base {
                    continue;
                }
                assert_eq!(parent.place_cell(&cell, 64, 768 - y), Some((x, y)));
                assert_eq!(parent.place_cell(&cell, 64, 768 - y + 32), None);
            }
        }
    }

    #[test]
    fn find_band_keeps_partial_resolve_in_live_exact_output() {
        // Far Cry 3's 052C1000 (640x352) starts 160 rows inside an older 0525D000 (640x352).
        // After a full resolve to 052C1000 (version 20), a partial resolve (170 rows) to
        // 052C1000 must stay in 052C1000 instead of being hijacked as a band of 0525D000.
        let older = BandCandidate {
            memory: layout(0x0525_D000, 640, 352),
            version: 10,
            whole_texture: false,
            full_extent: false,
        };
        let exact = BandCandidate {
            memory: layout(0x052C_1000, 640, 352),
            version: 20,
            whole_texture: false,
            full_extent: false,
        };
        let partial = layout(0x052C_1000, 640, 170);
        // Even before 052C1000 exists in `resolved` (exact_version = None), its declared
        // destination height is 352 rows (160 + 352 > 352) with window (0, 0), so it is NOT a
        // band of 0525D000.
        assert_eq!(
            find_band([older], &partial, 640, 352, (0, 0), None, true),
            None
        );
        assert_eq!(
            find_band(
                [older, exact],
                &partial,
                640,
                352,
                (0, 0),
                Some(exact.version),
                true
            ),
            None
        );

        // Conversely, a true stacked predicated-tiling band at row 160 either declares the
        // remaining 192 rows (160 + 192 == 352) or keeps the parent 720-row height with
        // PA_SC_WINDOW_OFFSET == (0, -y) (Beyond Good & Evil HD's 020CE000 / 0220E000 bands).
        let tiling_base = BandCandidate {
            memory: layout(0x0525_D000, 640, 352),
            version: 30,
            whole_texture: false,
            full_extent: false,
        };
        assert_eq!(
            find_band([tiling_base], &partial, 640, 192, (0, 0), Some(5), true),
            Some((0x0525_D000, 0, 160))
        );

        let bge_base = BandCandidate {
            memory: layout(0x01F8_E000, 1280, 720),
            version: 10,
            whole_texture: false,
            full_extent: false,
        };
        let bge_middle = layout(0x020C_E000, 1280, 256);
        let bge_bottom = layout(0x0220_E000, 1280, 208);
        assert_eq!(
            find_band([bge_base], &bge_middle, 1280, 720, (0, -256), None, true),
            Some((0x01F8_E000, 0, 256))
        );
        assert_eq!(
            find_band([bge_base], &bge_bottom, 1280, 720, (0, -512), None, true),
            Some((0x01F8_E000, 0, 512))
        );

        // Predicated-tiling side band (050E0000 -> 050C5000 at x=864, y=0, dest_height=720)
        // and whole-texture cell (068D3000) still match.
        let scene = BandCandidate {
            memory: layout(0x050C_5000, 1280, 720),
            version: 40,
            whole_texture: false,
            full_extent: false,
        };
        let right_band = layout(0x050C_5000 + 27 * 4096, 1280, 720);
        assert_eq!(
            find_band([scene], &right_band, 416, 720, (-864, 0), None, true),
            Some((0x050C_5000, 864, 0))
        );

        let whole = BandCandidate {
            memory: layout(0x068D_3000, 1024, 1024),
            version: 50,
            whole_texture: true,
            full_extent: true,
        };
        let cell = layout(0x068D_3000 + (32 * 2 + 4) * 4096, 1024, 64);
        assert_eq!(
            find_band([whole], &cell, 64, 960, (0, 0), None, true),
            Some((0x068D_3000, 128, 64))
        );
        // Full resolve to the whole texture itself stays direct (band = None).
        assert_eq!(
            find_band(
                [whole],
                &whole.memory,
                1024,
                1024,
                (0, 0),
                Some(whole.version),
                true
            ),
            None
        );
    }

    #[test]
    fn ranges_intersects_matches_half_open_boundaries() {
        let mut ranges = Ranges::default();
        assert!(!ranges.intersects((0, 10)));
        ranges.add((100, 200));
        ranges.add((300, 400));
        ranges.add((200, 250)); // merges with 100..200 -> 100..250
        assert!(!ranges.intersects((0, 0)));
        assert!(!ranges.intersects((150, 150)));
        assert!(!ranges.intersects((200, 100)));
        assert!(!ranges.intersects((0, 100)));
        assert!(!ranges.intersects((250, 300)));
        assert!(!ranges.intersects((400, 500)));
        assert!(ranges.intersects((99, 101)));
        assert!(ranges.intersects((249, 251)));
        assert!(ranges.intersects((250, 301)));
        assert!(ranges.intersects((0, 500)));
    }

    #[test]
    fn adopting_a_sub_block_tile_cell_clears_the_entire_stale_block_range() {
        // Reproduces Far Cry 3's 1024x1024 terrain/ambient map at 068D3000 when a 64x64 cell
        // at 06B65000 (tile (576, 640), 18 tiles into row-block 20) resolves before whole_texture
        // adoption: `mark_written` widens the stale range to the covering row blocks, and cell
        // adoption must clear that widened block range rather than `cell.rows(0, 64)` alone.
        let whole = layout(0x068D_3000, 1024, 1024);
        let cell = layout(0x06B6_5000, 1024, 384);
        assert_eq!(
            whole.place_tiles(&Layout { height: 64, ..cell }, 64),
            Some((576, 640))
        );

        let mut stale = Ranges::default();
        let cell_rows = cell.rows(0, 64);
        let marked =
            stale_after(&cell, cell_rows, cell.write_end(), &whole).expect("overlaps whole");
        stale.add(marked);
        assert!(stale.intersects(whole.line()));

        // Drawing the cell into `whole` clears rows 640..704; clearing `stale_after` removes the
        // remaining block padding (rows 704..736) that `mark_written` marked stale.
        stale.remove(whole.rows(640, 704));
        assert!(stale.intersects(whole.line()));
        stale.remove(marked);
        assert!(stale.is_empty());
    }
}
