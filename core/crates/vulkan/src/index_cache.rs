// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The index cache: index lists prepared for drawing (read from guest memory, widened to 32
//! bits, strips with primitive restart and quads made triangle lists, the index offset added)
//! kept in one GPU buffer across submissions and frames, as `vertex_cache` keeps vertex
//! buffers. A draw of the same indices binds the list made before instead of making it again:
//! preparing them was 13 % of the GPU thread in Forza Horizon 2's level (3700 draws a frame).
//!
//! An entry is valid while the guest memory it was read from has its page version
//! (`GpuBus::range_version`); a changed buffer gets a new place. Index memory a title rewrites
//! again and again (`VOLATILE_REWRITES` times) is no longer cached: watching it costs a page
//! protection change per rewrite.

/// Looked up for every draw: the fast hasher (`frey_gpu::fast_hash`)
type HashMap<K, V> = frey_gpu::fast_hash::FastMap<K, V>;

use ash::vk;

use crate::vertex_cache::{Entry, PlaceCache};

/// Words of the index cache buffer (32 MiB)
pub const WORDS: u32 = 8 << 20;
/// Rewrites of one index buffer after which it is prepared per draw again
const VOLATILE_REWRITES: u8 = 4;
/// Index buffers remembered as rewritten at most (all forgotten beyond)
const REWRITE_RECORDS: usize = 16384;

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
    /// Packs the draw state that shapes the list
    pub fn state(index_32: bool, swap: u32, primitive: u32) -> u32 {
        index_32 as u32 | swap << 1 | primitive << 8
    }
}

/// What is kept with a prepared list
#[derive(Clone, Copy, Debug)]
pub struct Prepared {
    pub topology: vk::PrimitiveTopology,
    /// The highest vertex index the list reaches
    pub maximum: Option<u32>,
    /// The memory epoch (`GpuBus::gpu_epoch`) at which the entry's version last matched its
    /// memory: while the epoch stays, no watched memory was written (`lookup_unchanged`)
    pub checked: Option<u64>,
}

pub struct IndexCache {
    places: PlaceCache<Key, Prepared>,
    /// Times each index buffer changed under its entry
    rewrites: HashMap<Key, u8>,
    /// Draws that bound a list made earlier, lists made, draws of rewritten buffers (report)
    pub reused: u64,
    pub made: u64,
    pub volatile: u64,
}

impl IndexCache {
    pub fn new() -> Self {
        Self {
            places: PlaceCache::with_words(WORDS),
            rewrites: HashMap::default(),
            reused: 0,
            made: 0,
            volatile: 0,
        }
    }

    /// The list made for `key` when its memory still has `version`; marks it read by
    /// `submission`
    pub fn lookup(&mut self, key: Key, version: u32, submission: u64) -> Option<Entry<Prepared>> {
        let entry = self
            .places
            .get(key)
            .filter(|entry| entry.version == version)?;
        self.places.touch(key, submission);
        self.reused += 1;
        Some(entry)
    }

    /// `key`'s entry when its memory was found unchanged at `epoch` (no version check needed)
    pub fn lookup_unchanged(
        &mut self,
        key: Key,
        epoch: u64,
        submission: u64,
    ) -> Option<Entry<Prepared>> {
        let entry = self
            .places
            .get(key)
            .filter(|entry| entry.data.checked == Some(epoch))?;
        self.places.touch(key, submission);
        self.reused += 1;
        Some(entry)
    }

    /// Notes `key`'s entry found unchanged at `epoch`
    pub fn mark_checked(&mut self, key: Key, epoch: Option<u64>) {
        if let Some(data) = self.places.data_mut(key) {
            data.checked = epoch;
        }
    }

    /// Whether `key`'s memory was rewritten too often to cache
    pub fn is_volatile(&mut self, key: Key) -> bool {
        let volatile = self
            .rewrites
            .get(&key)
            .is_some_and(|&count| count >= VOLATILE_REWRITES);
        self.volatile += volatile as u64;
        volatile
    }

    /// A place for a list of `words` indices of `key` (none when the buffer is full of lists
    /// still read); a list made before for other bytes counts as a rewrite
    pub fn place(&mut self, key: Key, words: u32, retired: u64) -> Option<u32> {
        if self.places.get(key).is_some() {
            if self.rewrites.len() >= REWRITE_RECORDS {
                self.rewrites.clear();
            }
            let count = self.rewrites.entry(key).or_default();
            *count = count.saturating_add(1);
        }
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
            checked: None,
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
    fn a_buffer_rewritten_again_and_again_stops_being_cached() {
        let mut cache = IndexCache::new();
        for version in 0..=u32::from(VOLATILE_REWRITES) {
            assert!(!cache.is_volatile(key()));
            let place = cache.place(key(), 6, u64::from(version)).unwrap();
            cache.insert(key(), entry(place, version));
        }
        assert!(cache.is_volatile(key()));
    }
}
