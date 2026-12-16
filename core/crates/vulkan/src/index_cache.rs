// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The index cache: index lists prepared for drawing (read from guest memory, widened to 32
//! bits, quads and restart strips converted to triangle lists, the index offset added)
//! kept in one GPU buffer. Single-patch grid templates store their local indices as u16.
//! The cache spans submissions and frames, as `vertex_cache` does for vertex buffers. A draw
//! of the same indices binds the prepared list:
//! preparing them was 13 % of the GPU thread in Forza Horizon 2's level (3700 draws a frame).
//!
//! An entry is valid while the guest memory it was read from has its page version
//! (`GpuBus::range_version`); a changed buffer gets a new place. Index memory a title rewrites
//! again and again (`VOLATILE_REWRITES` times) is no longer cached: watching it costs a page
//! protection change per rewrite.

use std::num::NonZeroU32;

use ash::vk;

use crate::vertex_cache::{Entry, PageVolatility, PlaceCache};

/// Words of the index cache buffer (32 MiB)
pub const WORDS: u32 = 8 << 20;

/// What a prepared list depends on besides the guest bytes
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Key {
    /// Guest address of the first index
    pub base: u32,
    /// Indices the draw reads
    pub count: u32,
    /// Index size, endian swap and primitive type (`Key::state`)
    pub state: u32,
    /// VGT_INDX_OFFSET, added to every index
    pub offset: u32,
    /// The primitive restart index when restart is on
    pub reset: Option<u32>,
    /// Quad patches: VGT_HOS_CNTL's tessellation mode and the VGT_HOS_MIN/MAX_TESS_LEVEL
    /// words, which set each patch's grid (`geometry::indices`); zero for other primitives
    pub tessellation: [u32; 3],
    /// Quad patches read from guest memory: a hash of each patch's (number, segments), which
    /// alone shape the list (`geometry::patch_cells`); zero otherwise
    pub grid: u64,
}

impl Key {
    /// An immutable grid of local indices, shared by single-patch draws with this level.
    pub(crate) fn quad_grid_template(segments: u32) -> Self {
        const GRID_TEMPLATE: u32 = 1 << 30;
        Self {
            base: u32::MAX,
            count: 1,
            state: Self::state(false, 0, crate::geometry_state::primitive::QUAD_PATCH)
                | GRID_TEMPLATE,
            offset: 0,
            reset: None,
            tessellation: [0; 3],
            grid: u64::from(segments),
        }
    }

    /// Packs the draw state that shapes the list
    pub fn state(index_32: bool, swap: u32, primitive: u32) -> u32 {
        index_32 as u32 | swap << 1 | primitive << 8
    }
}

/// A draw's place in the index cache, with an offset applied by Vulkan to each index.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Range {
    /// Offset in elements of this range's index type, from the start of the cache buffer.
    pub first_index: u32,
    pub count: u32,
    pub vertex_offset: i32,
    pub index_type: vk::IndexType,
}

impl Range {
    pub(crate) fn new(offset: u32, count: u32) -> Self {
        Self {
            first_index: offset,
            count,
            vertex_offset: 0,
            index_type: vk::IndexType::UINT32,
        }
    }

    fn packed_u16(offset: u32, count: u32, vertex_offset: i32) -> Self {
        Self {
            first_index: offset * 2,
            count,
            vertex_offset,
            index_type: vk::IndexType::UINT16,
        }
    }
}

/// What is kept with a prepared list
#[derive(Clone, Copy, Debug)]
pub struct Prepared {
    pub topology: vk::PrimitiveTopology,
    /// The highest vertex index the list reaches
    pub maximum: Option<u32>,
    /// The lowest one (0 for an empty list and for patch grids, whose draws start from 0)
    pub minimum: u32,
    /// The memory epoch (`GpuBus::gpu_epoch`) at which the entry's version last matched its
    /// memory: while the epoch stays, no watched memory was written (`find`)
    pub checked: Option<u64>,
    /// Logical index count for UINT16 entries, independent of word alignment in the cache.
    pub packed_count: Option<NonZeroU32>,
}

impl Prepared {
    pub(crate) fn range(self, offset: u32, words: u32) -> Range {
        match self.packed_count {
            Some(count) => Range::packed_u16(offset, count.get(), 0),
            None => Range::new(offset, words),
        }
    }
}

pub(crate) enum Found {
    Hit(Entry<Prepared>),
    /// No memory version, or the bytes change too often to keep a prepared list.
    Unkept,
    /// Prepare the list from guest memory, then keep it if space is available.
    Miss(u32),
}

pub struct IndexCache {
    places: PlaceCache<Key, Prepared>,
    /// Per-physical-page volatility tracker (shared across offsets/keys on the same page).
    page_volatility: PageVolatility,
    /// Draws that bound a list made earlier, lists made, draws of rewritten buffers (report)
    pub reused: u64,
    pub made: u64,
    pub volatile: u64,
}

impl IndexCache {
    pub fn new() -> Self {
        Self {
            places: PlaceCache::with_words(WORDS),
            page_volatility: PageVolatility::new(),
            reused: 0,
            made: 0,
            volatile: 0,
        }
    }

    /// Reuses a compact grid or reserves its storage and calls `write` with its word offset.
    pub(crate) fn quad_grid_template(
        &mut self,
        segments: u32,
        vertex_offset: i32,
        submission: u64,
        retired: u64,
        write: impl FnOnce(u32),
    ) -> Option<Range> {
        let key = Key::quad_grid_template(segments);
        let entry = match self.lookup(key, 0, submission) {
            Some(entry) => entry,
            None => {
                // Each square has six u16 indices, so even the shortest list uses whole words.
                let words = 3 * segments * segments;
                let offset = self.place(key, words, retired)?;
                write(offset);
                let entry = Entry {
                    offset,
                    words,
                    version: 0,
                    last_used: submission,
                    data: Prepared {
                        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                        maximum: None,
                        minimum: 0,
                        checked: None,
                        packed_count: NonZeroU32::new(words * 2),
                    },
                };
                self.insert(key, entry);
                entry
            }
        };
        Some(Range {
            vertex_offset,
            ..entry.data.range(entry.offset, entry.words)
        })
    }

    /// The list made for `key` when its memory still has `version`; marks it read by
    /// `submission`
    pub fn lookup(&mut self, key: Key, version: u32, submission: u64) -> Option<Entry<Prepared>> {
        let entry = self
            .places
            .entry_mut(key)
            .filter(|entry| entry.version == version)?;
        entry.touch(submission);
        self.reused += 1;
        Some(*entry)
    }

    /// Looks up a list backed by guest memory. A matching checked epoch avoids
    /// the range version query. Otherwise the query and volatility check precede reuse.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find(
        &mut self,
        key: Key,
        start: u32,
        bytes: u32,
        frame: u64,
        epoch: Option<u64>,
        check_epoch: bool,
        submission: u64,
        version: impl FnOnce() -> Option<u32>,
    ) -> Found {
        self.page_volatility.expire(frame);
        if self.page_volatility.is_volatile(start, bytes, frame) {
            self.volatile += 1;
            return Found::Unkept;
        }
        let mut entry = self.places.entry_mut(key);
        if let Some(entry) = entry
            .as_deref_mut()
            .filter(|entry| check_epoch && epoch.is_some() && entry.data.checked == epoch)
        {
            let later_submission = entry.last_used < submission;
            entry.touch(submission);
            self.reused += 1;
            let hit = *entry;
            if later_submission {
                self.page_volatility.record_clean_hit(start, bytes, frame);
            }
            return Found::Hit(hit);
        }
        let Some(version) = version() else {
            return Found::Unkept;
        };
        let Some(entry) = entry.filter(|entry| entry.version == version) else {
            return Found::Miss(version);
        };
        let later_submission = entry.last_used < submission;
        entry.data.checked = epoch;
        entry.touch(submission);
        self.reused += 1;
        let hit = *entry;
        if later_submission {
            self.page_volatility.record_clean_hit(start, bytes, frame);
        }
        Found::Hit(hit)
    }

    /// Observes page versions before placing a watch on `[start, start + bytes)`.
    /// Returns `true` if any covered page is volatile (caller should keep the list unkept).
    pub(crate) fn observe_before_watch(
        &mut self,
        start: u32,
        bytes: u32,
        frame: u64,
        page_version: impl FnMut(u32) -> Option<u32>,
    ) -> bool {
        let volatile = self
            .page_volatility
            .observe_before_watch(start, bytes, frame, page_version);
        if volatile {
            self.volatile += 1;
        }
        volatile
    }

    /// A place for a list of `words` indices of `key` (none when the buffer is full of lists
    /// still read)
    pub fn place(&mut self, _key: Key, words: u32, retired: u64) -> Option<u32> {
        self.places.release(retired);
        self.places.allocate(words, retired)
    }

    pub fn insert(&mut self, key: Key, entry: Entry<Prepared>) {
        self.made += 1;
        self.places.insert(key, entry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_packed_range_uses_elements_and_excludes_alignment_padding() {
        let prepared = Prepared {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            maximum: Some(42),
            minimum: 0,
            checked: None,
            packed_count: NonZeroU32::new(5),
        };
        let range = prepared.range(21, 3);
        assert_eq!(range.first_index, 42);
        assert_eq!(range.count, 5);
        assert_eq!(range.index_type, vk::IndexType::UINT16);
    }

    fn key() -> Key {
        Key {
            base: 0x1000,
            count: 6,
            state: Key::state(false, 1, 4),
            offset: 0,
            reset: None,
            tessellation: [0; 3],
            grid: 0,
        }
    }

    fn entry(offset: u32, version: u32) -> Entry<Prepared> {
        let data = Prepared {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            maximum: Some(5),
            minimum: 0,
            checked: None,
            packed_count: None,
        };
        Entry {
            offset,
            words: 6,
            version,
            last_used: 0,
            data,
        }
    }

    #[test]
    fn a_list_is_reused_only_while_its_memory_is_unchanged() {
        let mut cache = IndexCache::new();
        let place = cache.place(key(), 6, 0).unwrap();
        cache.insert(key(), entry(place, 7));
        assert!(cache.lookup(key(), 7, 1).is_some());
        assert!(
            cache.lookup(key(), 8, 1).is_none(),
            "the memory was written"
        );
        let other = Key { offset: 3, ..key() };
        assert!(
            cache.lookup(other, 7, 1).is_none(),
            "another index offset is another list"
        );
    }

    #[test]
    fn checked_epoch_reuses_a_packed_list_and_disabled_epoch_checks_read_its_version() {
        let mut cache = IndexCache::new();
        let other = Key { offset: 3, ..key() };
        let prefix = cache.place(other, 6, 0).unwrap();
        cache.insert(other, entry(prefix, 7));
        let offset = cache.place(key(), 3, 0).unwrap();
        let mut packed = entry(offset, 7);
        packed.words = 3;
        packed.data.checked = Some(1);
        packed.data.packed_count = NonZeroU32::new(5);
        cache.insert(key(), packed);

        let Found::Hit(hit) = cache.find(
            key(),
            0x1000,
            12,
            1,
            Some(1),
            true,
            1,
            || panic!("epoch matched"),
        ) else {
            panic!("expected a cached list");
        };
        assert_eq!(hit.last_used, 1);
        let range = hit.data.range(hit.offset, hit.words);
        assert_eq!(range.first_index, offset * 2);
        assert_eq!(range.index_type, vk::IndexType::UINT16);
        assert_eq!(range.count, 5);

        assert!(matches!(
            cache.find(key(), 0x1000, 12, 1, Some(1), false, 2, || Some(8)),
            Found::Miss(8)
        ));
        assert!(matches!(
            cache.find(key(), 0x1000, 12, 1, None, true, 2, || None),
            Found::Unkept
        ));
        assert!(matches!(
            cache.find(key(), 0x1000, 12, 1, Some(2), false, 2, || Some(7)),
            Found::Hit(hit) if hit.last_used == 2 && hit.data.checked == Some(2)
        ));
        assert!(matches!(
            cache.find(key(), 0x1000, 12, 1, Some(2), true, 3, || panic!("new epoch was checked")),
            Found::Hit(hit) if hit.last_used == 3
        ));
        assert_eq!(cache.reused, 3);
        assert_eq!(cache.volatile, 0);
    }

    #[test]
    fn compact_grids_fit_in_words_and_use_halfword_draw_offsets() {
        let mut cache = IndexCache {
            places: PlaceCache::with_words(128),
            ..IndexCache::new()
        };
        let normal = cache.place(key(), 6, 0).unwrap();
        cache.insert(key(), entry(normal, 7));
        let range = cache
            .quad_grid_template(4, 0x10000, 1, 0, |offset| assert_eq!(offset, 64))
            .unwrap();
        assert_eq!(range.first_index, 128);
        assert_eq!(range.count, 96);
        assert_eq!(range.vertex_offset, 0x10000);
        assert_eq!(range.index_type, vk::IndexType::UINT16);
        let reused = cache
            .quad_grid_template(4, 0x20000, 2, 0, |_| panic!("cached grid already written"))
            .unwrap();
        assert_eq!(reused.first_index, range.first_index);
        assert_eq!(reused.vertex_offset, 0x20000);
        assert!(cache
            .quad_grid_template(1, 0, 2, 0, |_| panic!("both ranges in flight"))
            .is_none());
        let fallback = Range::new(normal, 6);
        assert_eq!(fallback.first_index, normal);
        assert_eq!(fallback.vertex_offset, 0);
        assert_eq!(fallback.index_type, vk::IndexType::UINT32);
    }

    #[test]
    fn a_buffer_rewritten_again_and_again_stops_being_cached() {
        let mut cache = IndexCache::new();
        for version in 0..=4u32 {
            let k = Key {
                base: 0x1000 + version * 16,
                ..key()
            };
            assert!(matches!(
                cache.find(k, k.base, 12, u64::from(version) + 1, None, false, 1, || Some(version)),
                Found::Miss(checked) if checked == version
            ));
            let volatile = cache.observe_before_watch(k.base, 12, u64::from(version) + 1, |_| {
                Some(version)
            });
            assert_eq!(volatile, version == 4);
            if !volatile {
                let place = cache.place(k, 6, u64::from(version)).unwrap();
                cache.insert(k, entry(place, version));
            }
        }
        assert_eq!(cache.volatile, 1);
        assert!(matches!(
            cache.find(key(), 0x1000, 12, 6, None, false, 1, || Some(5)),
            Found::Unkept
        ));
        assert_eq!(cache.volatile, 2);
    }
}
