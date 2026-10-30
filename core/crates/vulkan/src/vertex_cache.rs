//! The vertex buffer cache: copies of guest vertex buffers kept in one GPU buffer across
//! submissions and frames, so a draw binds the copy instead of copying its buffer again.
//!
//! Entries are keyed by (guest address, endian swap) and hold their place in the buffer, the
//! word count copied, the guest memory's page version when copied (`GpuBus::range_version`)
//! and the last submission that read them. A changed buffer is copied to a new place (the
//! GPU may still read the old one): the old place is freed once that submission retired.
//! When the buffer is full, entries no submission in flight reads are evicted, least recently
//! used first.
//!
//! Places are word ranges, allocated first fit from a free list (`free`, by offset) and
//! merged with their neighbours when freed.

use std::collections::{BTreeMap, HashMap};

/// Words of the cache buffer (128 MiB)
pub const WORDS: u32 = 32 << 20;
/// Places start at multiples of this many words
const ALIGN_WORDS: u32 = 64;

/// A cached copy
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    /// Word offset in the cache buffer
    pub offset: u32,
    /// Words copied (from the buffer's start)
    pub words: u32,
    /// The guest memory's page version when copied
    pub version: u32,
    /// The last submission reading it
    pub last_used: u64,
}

#[derive(Default)]
pub struct VertexCache {
    entries: HashMap<(u32, u32), Entry>,
    /// Free places: offset → words
    free: BTreeMap<u32, u32>,
    /// Places to free once the submission retired: (submission, offset, words)
    pending: Vec<(u64, u32, u32)>,
    /// Entries evicted for room
    pub evicted: u64,
}

impl VertexCache {
    pub fn new() -> Self {
        let mut cache = Self::default();
        cache.free.insert(0, WORDS);
        cache
    }

    pub fn get(&self, key: (u32, u32)) -> Option<Entry> {
        self.entries.get(&key).copied()
    }

    /// Marks `key` read by `submission`
    pub fn touch(&mut self, key: (u32, u32), submission: u64) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used = submission;
        }
    }

    /// Places freed by submissions before `retired` go back to the free list
    pub fn release(&mut self, retired: u64) {
        let mut index = 0;
        while index < self.pending.len() {
            let (submission, offset, words) = self.pending[index];
            if submission < retired {
                self.pending.swap_remove(index);
                self.free_place(offset, words);
            } else {
                index += 1;
            }
        }
    }

    /// A place of `words`, evicting entries no submission from `retired` on reads when full
    pub fn allocate(&mut self, words: u32, retired: u64) -> Option<u32> {
        let words = words.div_ceil(ALIGN_WORDS) * ALIGN_WORDS;
        if words > WORDS {
            return None;
        }
        if let Some(offset) = self.first_fit(words) {
            return Some(offset);
        }
        let mut idle: Vec<((u32, u32), u64)> = self
            .entries
            .iter()
            .filter(|(_, entry)| entry.last_used < retired)
            .map(|(&key, entry)| (key, entry.last_used))
            .collect();
        idle.sort_by_key(|&(_, used)| used);
        for (key, _) in idle {
            let entry = self.entries.remove(&key).expect("listed");
            self.free_place(entry.offset, entry.words.div_ceil(ALIGN_WORDS) * ALIGN_WORDS);
            self.evicted += 1;
            if let Some(offset) = self.first_fit(words) {
                return Some(offset);
            }
        }
        None
    }

    /// Records `entry` for `key`; a previous entry's place is freed after its last reader
    pub fn insert(&mut self, key: (u32, u32), entry: Entry) {
        if let Some(old) = self.entries.insert(key, entry) {
            let words = old.words.div_ceil(ALIGN_WORDS) * ALIGN_WORDS;
            self.pending.push((old.last_used, old.offset, words));
        }
    }

    fn first_fit(&mut self, words: u32) -> Option<u32> {
        let (&offset, &size) = self.free.iter().find(|(_, &size)| size >= words)?;
        self.free.remove(&offset);
        if size > words {
            self.free.insert(offset + words, size - words);
        }
        Some(offset)
    }

    fn free_place(&mut self, mut offset: u32, mut words: u32) {
        if let Some((&before, &size)) = self.free.range(..offset).next_back() {
            if before + size == offset {
                self.free.remove(&before);
                offset = before;
                words += size;
            }
        }
        if let Some(&size) = self.free.get(&(offset + words)) {
            self.free.remove(&(offset + words));
            words += size;
        }
        self.free.insert(offset, words);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_buffer_moves_and_its_place_returns_after_retirement() {
        let mut cache = VertexCache::new();
        let a = cache.allocate(100, 0).unwrap();
        cache.insert((1, 0), Entry { offset: a, words: 100, version: 1, last_used: 5 });
        let b = cache.allocate(100, 0).unwrap();
        assert_ne!(a, b, "the old place is still read by submission 5");
        cache.insert((1, 0), Entry { offset: b, words: 100, version: 2, last_used: 6 });
        cache.release(5);
        assert!(cache.free.get(&a).is_none(), "submission 5 has not retired");
        cache.release(6);
        // The old place merged back with the free space before it
        assert_eq!(cache.allocate(64, 6), Some(0));
    }

    #[test]
    fn full_cache_evicts_idle_entries_oldest_first() {
        let mut cache = VertexCache::new();
        let half = WORDS / 2;
        let a = cache.allocate(half, 0).unwrap();
        cache.insert((1, 0), Entry { offset: a, words: half, version: 0, last_used: 1 });
        let b = cache.allocate(half, 0).unwrap();
        cache.insert((2, 0), Entry { offset: b, words: half, version: 0, last_used: 2 });
        assert_eq!(cache.allocate(64, 1), None, "both still in flight");
        assert_eq!(cache.allocate(64, 2), Some(a), "the older entry goes first");
        assert!(cache.get((1, 0)).is_none() && cache.get((2, 0)).is_some());
    }
}
