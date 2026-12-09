// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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

use std::collections::BTreeMap;

/// Looked up for every vertex buffer of every draw: the fast hasher (`frey_gpu::fast_hash`)
type HashMap<K, V> = frey_gpu::fast_hash::FastMap<K, V>;

/// Words of the cache buffer (256 MiB: avoids LRU thrashing on large open-world levels)
pub const WORDS: u32 = 64 << 20;
/// Places start at multiples of this many words
const ALIGN_WORDS: u32 = 64;

/// Whether an upload confined to one submission can serve this buffer's observed uses.
#[derive(Default)]
pub(crate) struct RewriteHistory {
    last_write_frame: u64,
    rewrite_streak: u32,
    volatile_until: u64,
    /// Words uploaded for single draws since the cached copy was found written over
    /// (`rents`)
    rented: u64,
}

impl RewriteHistory {
    /// Whether a draw that reads `part` words of a buffer whose cached copy was written over
    /// uploads just those, instead of a new copy of `price` words being made. Parts are
    /// uploaded until they have cost as much as the copy would have: never more than twice
    /// the cheaper of the two ways, whatever the title does next. Doom 3 appends a quad to a
    /// vertex buffer and draws it, six times a frame: each time the 11 000 words before the
    /// quad were copied again with it.
    pub(crate) fn rents(&mut self, part: u32, price: u32) -> bool {
        let rented = self.rented + u64::from(part);
        if rented >= u64::from(price) {
            return false;
        }
        self.rented = rented;
        true
    }

    /// Whether parts are being uploaded for a copy found written over: the requests that
    /// follow find the same stale copy, not a new rewrite (`is_volatile`)
    pub(crate) fn renting(&self) -> bool {
        self.rented > 0
    }

    /// A new copy went into the cache
    pub(crate) fn copied(&mut self) {
        self.rented = 0;
    }

    pub(crate) fn reused(&mut self, frame: u64, first_hit_in_frame: bool, later_submission: bool) {
        if later_submission || (first_hit_in_frame && self.last_write_frame != frame) {
            self.rewrite_streak = 0;
        }
    }

    pub(crate) fn is_volatile(&mut self, frame: u64, rewritten: bool) -> bool {
        const MAX_FRAME_GAP: u64 = 64;
        const REWRITES: u32 = 4;
        const RETRY_AFTER_FRAMES: u64 = 300;

        if rewritten && self.last_write_frame != frame {
            self.rewrite_streak = if frame.saturating_sub(self.last_write_frame) <= MAX_FRAME_GAP {
                self.rewrite_streak + 1
            } else {
                1
            };
            self.last_write_frame = frame;
            if self.rewrite_streak >= REWRITES {
                self.volatile_until = frame + RETRY_AFTER_FRAMES;
                self.rewrite_streak = 0;
            }
        }
        frame < self.volatile_until
    }
}

/// A cached copy; `data` is what its user keeps with it (nothing for vertex buffers)
#[derive(Clone, Copy, Debug)]
pub struct Entry<T = ()> {
    /// Word offset in the cache buffer
    pub offset: u32,
    /// Words copied (from the buffer's start)
    pub words: u32,
    /// The guest memory's page version when copied
    pub version: u32,
    /// The last submission reading it
    pub last_used: u64,
    pub data: T,
}

impl<T> Entry<T> {
    /// The eviction order is updated lazily when this entry reaches its front.
    pub(crate) fn touch(&mut self, submission: u64) {
        self.last_used = self.last_used.max(submission);
    }
}

/// Places in one GPU buffer of `words` words, by key `K` (`index_cache` keeps prepared index
/// lists the same way). Eviction is least recently used, exact and incremental: `order` keeps
/// the entries by the last submission that read them, so a full cache evicts the oldest
/// entries one by one until the place asked for exists, and no more.
pub struct PlaceCache<K, T = ()> {
    /// Entries with their sequence numbers (which order entries read by the same submission)
    /// and the use they are filed under in `order` (older than `last_used` after a touch)
    entries: HashMap<K, (Entry<T>, u64, u64)>,
    /// (last submission reading it, sequence number) → key, least recently used first
    order: BTreeMap<(u64, u64), K>,
    next_sequence: u64,
    /// Words of the buffer
    words: u32,
    /// Free places: offset → words
    free: BTreeMap<u32, u32>,
    /// Places to free once the submission retired: (submission, offset, words)
    pending: Vec<(u64, u32, u32)>,
    /// Entries evicted for room
    pub evicted: u64,
    /// Keys evicted for room since the caller last took them (`take_evicted`), for logs
    evicted_keys: Vec<K>,
}

/// Evicted keys kept for `take_evicted` between calls (more are only counted)
const EVICTED_KEYS_KEPT: usize = 64;

/// The vertex buffer cache, by (guest address, endian swap); each entry keeps the frame of
/// its last hit (`u32::MAX`: none yet)
pub type VertexCache = PlaceCache<(u32, u32), u32>;

/// Words a place of `words` takes
fn aligned(words: u32) -> u32 {
    words.div_ceil(ALIGN_WORDS) * ALIGN_WORDS
}

impl<K: std::hash::Hash + Eq + Copy, T: Copy> PlaceCache<K, T> {
    pub fn new() -> Self {
        Self::with_words(WORDS)
    }

    /// A cache over a buffer of `words` words
    pub fn with_words(words: u32) -> Self {
        let mut free = BTreeMap::new();
        free.insert(0, words);
        Self {
            entries: HashMap::default(),
            order: BTreeMap::new(),
            next_sequence: 0,
            words,
            free,
            pending: Vec::new(),
            evicted: 0,
            evicted_keys: Vec::new(),
        }
    }

    /// The keys evicted for room since the last call
    pub fn take_evicted(&mut self) -> Vec<K> {
        std::mem::take(&mut self.evicted_keys)
    }

    /// Lets a read update last use and metadata through the same lookup. Only the
    /// cache changes the place and size.
    pub(crate) fn entry_mut(&mut self, key: K) -> Option<&mut Entry<T>> {
        self.entries.get_mut(&key).map(|(entry, _, _)| entry)
    }

    /// The data kept with `key`'s entry.
    pub fn data_mut(&mut self, key: K) -> Option<&mut T> {
        self.entry_mut(key).map(|entry| &mut entry.data)
    }

    pub fn get(&self, key: K) -> Option<Entry<T>> {
        self.entries.get(&key).map(|(entry, _, _)| *entry)
    }

    /// Marks `key` read by `submission`. Only the entry changes: its place in the eviction
    /// order is brought up to date when eviction reaches it (`allocate`). Moving it in the
    /// order at every touch (a removal and an insertion in a tree) was ~5 % of the renderer
    /// with thousands of draws a frame and several submissions each
    pub fn touch(&mut self, key: K, submission: u64) {
        if let Some(entry) = self.entry_mut(key) {
            entry.touch(submission);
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

    /// A place of `words`; when none is free, the least recently used entries no submission
    /// from `retired` on reads are evicted, oldest first, until one is (None: the rest is in
    /// flight)
    pub fn allocate(&mut self, words: u32, retired: u64) -> Option<u32> {
        let words = aligned(words);
        if words > self.words {
            return None;
        }
        if let Some(offset) = self.first_fit(words) {
            return Some(offset);
        }
        loop {
            let (&(used, sequence), &key) = self.order.iter().next()?;
            // Ordered by use: this one and all after it are read by submissions in flight
            if used >= retired {
                return None;
            }
            self.order.remove(&(used, sequence));
            // Touched since it was ordered: back in at its last use, the next oldest is tried
            let filed = self.entries.get_mut(&key).expect("ordered entries exist");
            let last_used = filed.0.last_used;
            if last_used != used {
                filed.2 = last_used;
                self.order.insert((last_used, sequence), key);
                continue;
            }
            let (entry, _, _) = self.entries.remove(&key).expect("ordered entries exist");
            let (offset, size) = self.free_place(entry.offset, aligned(entry.words));
            self.evicted += 1;
            if self.evicted_keys.len() < EVICTED_KEYS_KEPT {
                self.evicted_keys.push(key);
            }
            if size >= words {
                self.take(offset, size, words);
                return Some(offset);
            }
        }
    }

    /// Records `entry` for `key`; a previous entry's place is freed after its last reader
    pub fn insert(&mut self, key: K, entry: Entry<T>) {
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        if let Some((old, old_sequence, old_filed)) =
            self.entries.insert(key, (entry, sequence, entry.last_used))
        {
            self.order.remove(&(old_filed, old_sequence));
            self.pending
                .push((old.last_used, old.offset, aligned(old.words)));
        }
        self.order.insert((entry.last_used, sequence), key);
    }

    fn first_fit(&mut self, words: u32) -> Option<u32> {
        let (&offset, &size) = self.free.iter().find(|(_, &size)| size >= words)?;
        self.take(offset, size, words);
        Some(offset)
    }

    /// Uses `words` from the start of the free place at `offset` (`size` words)
    fn take(&mut self, offset: u32, size: u32, words: u32) {
        self.free.remove(&offset);
        if size > words {
            self.free.insert(offset + words, size - words);
        }
    }

    /// Returns a place to the free list, merged with free neighbours; the merged place
    fn free_place(&mut self, mut offset: u32, mut words: u32) -> (u32, u32) {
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
        (offset, words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submission_local_reuse_and_cross_submission_reuse_have_different_lifetimes() {
        let mut local = RewriteHistory::default();
        let mut shared = RewriteHistory::default();
        for frame in 1..=4 {
            assert_eq!(local.is_volatile(frame, true), frame == 4);
            assert!(!shared.is_volatile(frame, true));
            // First hit since replacement, still in the writing submission.
            local.reused(frame, true, false);
            shared.reused(frame, true, false);
            // Only this copy is read again after a submission boundary.
            shared.reused(frame, false, true);
        }
        assert!(local.is_volatile(303, false));
        assert!(!local.is_volatile(304, false));
    }

    /// Parts are uploaded until they have cost a whole copy; a new copy starts the count
    /// again
    #[test]
    fn parts_of_a_stale_copy_are_uploaded_until_they_cost_a_copy() {
        let mut history = RewriteHistory::default();
        // A quad of 32 words appended to 11 000: 343 draws before a copy is due
        let rented = (0..1000).take_while(|_| history.rents(32, 11_000)).count();
        assert_eq!(rented, 343);
        assert!(!history.rents(32, 11_000));
        assert!(history.renting());
        history.copied();
        assert!(!history.renting());
        assert!(history.rents(32, 11_000));
        // A draw that reads most of the buffer takes the copy at once
        let mut whole = RewriteHistory::default();
        assert!(!whole.rents(11_000, 11_000));
    }

    #[test]
    fn changed_buffer_moves_and_its_place_returns_after_retirement() {
        let mut cache: PlaceCache<(u32, u32)> = PlaceCache::new();
        let a = cache.allocate(100, 0).unwrap();
        cache.insert(
            (1, 0),
            Entry {
                offset: a,
                words: 100,
                version: 1,
                last_used: 5,
                data: (),
            },
        );
        let b = cache.allocate(100, 0).unwrap();
        assert_ne!(a, b, "the old place is still read by submission 5");
        cache.insert(
            (1, 0),
            Entry {
                offset: b,
                words: 100,
                version: 2,
                last_used: 6,
                data: (),
            },
        );
        cache.release(5);
        assert!(cache.free.get(&a).is_none(), "submission 5 has not retired");
        cache.release(6);
        // The old place merged back with the free space before it
        assert_eq!(cache.allocate(64, 6), Some(0));
    }

    #[test]
    fn a_full_cache_evicts_only_the_least_recently_used_entries_it_needs() {
        let entries = 100u32;
        let mut cache: PlaceCache<(u32, u32)> = PlaceCache::with_words(ALIGN_WORDS * entries);
        for key in 0..entries {
            let offset = cache.allocate(ALIGN_WORDS, 0).unwrap();
            cache.insert(
                (key, 0),
                Entry {
                    offset,
                    words: ALIGN_WORDS,
                    version: 0,
                    last_used: 1,
                    data: (),
                },
            );
        }
        // Entry 0 read again by a later submission: no longer the oldest
        cache.touch((0, 0), 2);
        // One place needed: exactly one entry goes, the least recently used (entry 1)
        assert!(cache.allocate(ALIGN_WORDS, 3).is_some());
        assert_eq!(cache.evicted, 1);
        assert!(
            cache.get((0, 0)).is_some()
                && cache.get((1, 0)).is_none()
                && cache.get((2, 0)).is_some()
        );
        // Two places needed: the next two oldest, no more
        assert!(cache.allocate(2 * ALIGN_WORDS, 3).is_some());
        assert_eq!(cache.evicted, 3);
        // Entries read by submissions in flight are never evicted
        assert_eq!(cache.allocate(entries * ALIGN_WORDS, 1), None);
    }

    #[test]
    fn full_cache_evicts_idle_entries_oldest_first() {
        let mut cache: PlaceCache<(u32, u32)> = PlaceCache::new();
        let half = WORDS / 2;
        let a = cache.allocate(half, 0).unwrap();
        cache.insert(
            (1, 0),
            Entry {
                offset: a,
                words: half,
                version: 0,
                last_used: 1,
                data: (),
            },
        );
        let b = cache.allocate(half, 0).unwrap();
        cache.insert(
            (2, 0),
            Entry {
                offset: b,
                words: half,
                version: 0,
                last_used: 2,
                data: (),
            },
        );
        assert_eq!(cache.allocate(64, 1), None, "both still in flight");
        assert_eq!(cache.allocate(64, 2), Some(a), "the older entry goes first");
        assert!(cache.get((1, 0)).is_none() && cache.get((2, 0)).is_some());
    }

    #[test]
    fn a_touched_entry_is_evicted_after_untouched_ones() {
        // Touches only mark the entry; eviction files it again at its last use
        let mut cache: PlaceCache<(u32, u32)> = PlaceCache::new();
        let half = WORDS / 2;
        let entry = |offset, last_used| Entry {
            offset,
            words: half,
            version: 0,
            last_used,
            data: (),
        };
        let a = cache.allocate(half, 0).unwrap();
        cache.insert((1, 0), entry(a, 1));
        let b = cache.allocate(half, 0).unwrap();
        cache.insert((2, 0), entry(b, 2));
        // (1) read again by submission 5: (2) is the oldest now
        cache.touch((1, 0), 5);
        assert_eq!(
            cache.allocate(64, 3),
            Some(b),
            "the untouched entry goes first"
        );
        assert!(cache.get((1, 0)).is_some() && cache.get((2, 0)).is_none());
        // (1) is read by submission 5, still in flight at 5
        assert_eq!(cache.allocate(half, 5), None);
        // Replaced after its touch: the stale filing goes with it
        cache.insert((1, 0), entry(a, 6));
        assert_eq!(cache.get((1, 0)).map(|e| e.last_used), Some(6));
    }
}
