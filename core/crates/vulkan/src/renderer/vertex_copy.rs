// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Placement of vertex copies in the persistent cache or this submission.
//! Source: GpuBus watch and version contract. A persistent copy samples its
//! version before watching and reading. Unwatched uploads require a byte check.

use super::*;

const VERTEX_PAGE_BYTES: u32 = 4096;
const VERTEX_PAGE_WORDS: u32 = VERTEX_PAGE_BYTES / 4;

/// A write beside a pinned vertex range keeps faulting until the GPU retires
/// the whole page. Repeated faults can permanently slow an unrelated JIT store.
/// Snapshot buffers sharing either edge page instead of extending the pin.
fn whole_vertex_pages(address: u32, words: u32) -> bool {
    words != 0
        && address.is_multiple_of(VERTEX_PAGE_BYTES)
        && words.is_multiple_of(VERTEX_PAGE_WORDS)
}

/// How many words of a vertex buffer this draw copies. Up to 1024 words grow by powers of
/// two, so a later draw in the same page reuses the copy. A longer read rounds up to a
/// 4 KiB page. `grow_from` is a clean copy this draw reads past: it doubles, so ascending
/// submeshes reach the buffer geometrically instead of recopying the prefix each page.
fn vertex_copy_words(count: u32, total: u32, grow_from: Option<u32>) -> u32 {
    let base = if count <= VERTEX_PAGE_WORDS {
        count.next_power_of_two()
    } else {
        count.next_multiple_of(VERTEX_PAGE_WORDS)
    }
    .min(total);
    match grow_from {
        Some(old) => base.max(old.saturating_mul(2)).min(total),
        None => base,
    }
}

/// One failed lookup. Keep its original bounds for a partial upload even
/// when the cache would have rounded the copy up to a larger allocation.
struct VertexMiss {
    key: vertex_cache::VertexBufferKey,
    count: u32,
    total: u32,
    unread: u32,
    kind: VertexRequest,
    present: Option<vertex_cache::Entry<u32>>,
}

enum CopyPlan {
    Cache { words: u32, version: u32 },
    Upload(VertexRequest),
}

/// What the vertex cache held for one address.
enum VertexLookup {
    /// The copy covers this draw and its memory is unchanged.
    Hit(SlotBase, u32),
    Miss(VertexMiss),
}

impl VulkanRenderer {
    /// Format only the first events for the report unless full logging is enabled.
    fn vertex_event(&mut self, text: impl FnOnce() -> String) {
        static EVERY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let every =
            *EVERY.get_or_init(|| std::env::var("FREY_LOG_VERTICES").is_ok_and(|v| v == "1"));
        if !every && self.vertex_journal.len() >= VERTEX_JOURNAL_EVENTS {
            return;
        }
        let line = format!("frame {} draw {}: {}", self.frames, self.draws, text());
        if every {
            eprintln!("vertex cache: {line}");
        }
        if self.vertex_journal.len() < VERTEX_JOURNAL_EVENTS {
            self.vertex_journal.push(line);
        }
    }

    /// The cached copy of `key` when it still covers `count` words. A miss names whether
    /// the address was absent, short, or rewritten.
    fn lookup_vertex_copy(
        &mut self,
        bus: &mut dyn GpuBus,
        key: vertex_cache::VertexBufferKey,
        count: u32,
        total: u32,
        unread: u32,
    ) -> VertexLookup {
        use VertexRequest::{NoEntry, Rewritten, Short};
        let miss = |kind, present| {
            VertexLookup::Miss(VertexMiss {
                key,
                count,
                total,
                unread,
                kind,
                present,
            })
        };
        let Some(entry) = self.vertex_cache.entry_mut(key) else {
            return miss(NoEntry, None);
        };
        let vertex_cache::VertexBufferKey { address, endian } = key;
        let bytes = entry.words * 4;
        if self
            .vertex_page_volatility
            .is_volatile(address, bytes, self.frames)
            || bus.range_version(address, bytes) != Some(entry.version)
        {
            return miss(Rewritten, Some(*entry));
        }
        if entry.words < count {
            return miss(Short, Some(*entry));
        }

        entry.touch(self.submissions);
        let frame = self.frames as u32;
        let previous_frame = entry.data;
        entry.data = frame;
        let entry = *entry;
        self.vertex_copies_reused += 1;
        self.vertex_requests[VertexRequest::Hit as usize] += 1;
        if previous_frame != frame {
            self.vertex_page_volatility
                .record_clean_hit(address, bytes, self.frames);
            if let Some(history) = self.vertex_rewrites.get_mut(&key) {
                history.reused(self.frames, true);
            }
        }
        self.vertex_event(|| {
            format!(
                "asked {address:08X} endian {endian}: {count} of {total} words -> in the cache, bound again (place {}, {} words, version {})",
                entry.offset, entry.words, entry.version
            )
        });
        let answer = SlotBase {
            base: entry.offset,
            in_cache: true,
        };
        VertexLookup::Hit(answer, entry.words)
    }

    /// Decide once where the copy goes. A volatile range must stay unwatched,
    /// even if it is also a small, first-use buffer.
    fn plan_vertex_copy(
        &mut self,
        bus: &dyn GpuBus,
        miss: &VertexMiss,
        first_use: bool,
    ) -> CopyPlan {
        use VertexRequest::*;
        let address = miss.key.address;
        let history = self.vertex_rewrites.entry(miss.key).or_default();
        let stale = matches!(miss.kind, Rewritten);
        // Uploading disjoint pieces of one stale copy counts as a single rewrite.
        if history.is_volatile(self.frames, stale && !history.renting()) {
            return CopyPlan::Upload(Volatile);
        }
        let grow_from = match (miss.kind, miss.present) {
            (Short, Some(old)) => Some(old.words),
            _ => None,
        };
        let mut words = vertex_copy_words(miss.count, miss.total, grow_from);
        // Rounding up a copy must not read a still GPU-owned tail. Only
        // the words needed by this draw have been made readable.
        if words > miss.count
            && bus.has_gpu_read(
                address.wrapping_add(miss.count * 4),
                (words - miss.count) * 4,
            )
        {
            words = miss.count;
        }
        let bytes = words * 4;
        let pages = &mut self.vertex_page_volatility;
        if pages.is_volatile(address, bytes, self.frames) {
            return CopyPlan::Upload(Volatile);
        }
        // Avoid watching small ring-buffer allocations until they are reused.
        if first_use && miss.count <= 64 {
            return CopyPlan::Upload(NoEntry);
        }
        let part = miss.count.saturating_sub(miss.unread);
        if stale && part > 0 && history.rents(part, words) {
            return CopyPlan::Upload(Part);
        }
        if miss.count == 0 {
            return CopyPlan::Upload(NoVersion);
        }
        let Some(version) = bus.range_version(address, bytes) else {
            return CopyPlan::Upload(NoVersion);
        };
        if pages.observe_before_watch(address, bytes, self.frames, |page| {
            bus.range_version(page * VERTEX_PAGE_BYTES, VERTEX_PAGE_BYTES)
        }) {
            return CopyPlan::Upload(Volatile);
        }
        CopyPlan::Cache { words, version }
    }

    /// Return true on the first recorded miss. An untracked address is never
    /// assumed to be new, so it remains eligible for caching.
    fn record_vertex_miss(&mut self, miss: &VertexMiss) -> bool {
        let vertex_cache::VertexBufferKey { address, endian } = miss.key;
        self.vertex_requests[miss.kind as usize] += 1;
        self.vertex_event(|| {
            let request = format!(
                "asked {address:08X} endian {endian}: {} of {} words",
                miss.count, miss.total
            );
            match (miss.kind, miss.present) {
                (VertexRequest::Rewritten, Some(entry)) => format!(
                    "{request} -> in the cache but its memory was written since (place {}, {} words, version {})",
                    entry.offset, entry.words, entry.version
                ),
                (VertexRequest::Short, Some(entry)) => {
                    format!("{request} -> in the cache with {} words only", entry.words)
                }
                _ => format!("{request} -> not in the cache"),
            }
        });
        let requests = if self.vertex_addresses.len() < VERTEX_ADDRESSES_TRACKED {
            Some(self.vertex_addresses.entry(address).or_default())
        } else {
            self.vertex_addresses.get_mut(&address)
        };
        requests.is_some_and(|seen| {
            *seen += 1;
            *seen == 1
        })
    }

    /// The shader's slot base and, for a persistent cache entry, its covered words.
    /// The cache key is the address together with the endian swap.
    pub(super) fn upload_vertex_words_looked_up(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        endian: u32,
        total: u32,
        count: u32,
        unread: u32,
    ) -> Result<(SlotBase, Option<u32>), String> {
        let key = vertex_cache::VertexBufferKey { address, endian };
        let miss = match self.lookup_vertex_copy(bus, key, count, total, unread) {
            VertexLookup::Hit(base, words) => return Ok((base, Some(words))),
            VertexLookup::Miss(miss) => miss,
        };
        let first_use = self.record_vertex_miss(&miss);
        let reason = match self.plan_vertex_copy(bus, &miss, first_use) {
            CopyPlan::Cache { words, version } => {
                if let Some(base) = self.place_cached_vertex_words(bus, &miss, words, version) {
                    return Ok((base, Some(words)));
                }
                VertexRequest::NoRoom
            }
            CopyPlan::Upload(reason) => reason,
        };
        // First-use uploads were already counted as misses.
        if !matches!(reason, VertexRequest::NoEntry) {
            self.vertex_requests[reason as usize] += 1;
        }
        Ok((self.upload_vertex_range(bus, &miss, reason)?, None))
    }

    /// Only a covering slice in this submission can be reused. Volatile
    /// memory is unwatched, so compare every requested word before reuse.
    fn reuse_vertex_range(
        &mut self,
        bus: &mut dyn GpuBus,
        key: vertex_cache::VertexBufferKey,
        first_word: u32,
        end: u32,
        source_address: u32,
    ) -> Option<SlotBase> {
        let copy = self
            .volatile_copies
            .get(&key)?
            .find_covering(first_word, end)?;
        let copied = end - first_word;
        self.vertex_words_compared[0] += u64::from(copied);
        let mapped = self.slot.upload.mapped()?;
        let word = copy.base.wrapping_add(first_word) as usize;
        // SAFETY: `volatile_copies` holds copies of this submission only (cleared when it is
        // submitted), so the upload buffer still holds `copy.first_word..copy.end_word` at
        // word `copy.base + copy.first_word`, which contains `first_word..first_word + copied`.
        let uploaded =
            unsafe { std::slice::from_raw_parts(mapped.cast::<u32>().add(word), copied as usize) };
        let bytes = std::mem::size_of_val(uploaded);
        let source = match bus.read_physical_bytes(source_address, bytes) {
            Some(source) => source,
            None => {
                // Paged buses cannot lend a contiguous slice. Reuse the renderer's
                // staging memory and compare in place without a second endian pass.
                self.source_scratch.resize(bytes, 0);
                bus.read_bytes(source_address, &mut self.source_scratch);
                &self.source_scratch
            }
        };
        if !swapped_words_equal(source, uploaded, key.endian) {
            return None;
        }
        self.vertex_words_compared[1] += u64::from(copied);
        self.volatile_reused_words += u64::from(copied);
        Some(SlotBase {
            base: copy.base,
            in_cache: false,
        })
    }

    /// Copies the planned range into a new vertex-cache place. `None` when every place is still read
    /// by a submission in flight: the words are copied for this draw only.
    fn place_cached_vertex_words(
        &mut self,
        bus: &mut dyn GpuBus,
        miss: &VertexMiss,
        words: u32,
        version: u32,
    ) -> Option<SlotBase> {
        let key = miss.key;
        let vertex_cache::VertexBufferKey { address, endian } = key;
        self.vertex_cache.release(self.retired);
        let place = self.vertex_cache.allocate(words, self.retired);
        for evicted in self.vertex_cache.take_evicted() {
            self.vertex_event(|| {
                format!(
                    "evicted {:08X} endian {} for room",
                    evicted.address, evicted.endian
                )
            });
        }
        let Some(offset) = place else {
            self.vertex_event(|| {
                format!("no room for {words} words of {address:08X} (all in flight): copied for the draw only")
            });
            return None;
        };
        self.vertex_requests[VertexRequest::Cached as usize] += 1;
        let began = crate::frame_costs::now_nanos();
        let version = bus
            .watch_versioned(frey_gpu::bus::Watched::Vertices, address, words * 4)
            .unwrap_or(version);
        WATCH_NANOS[1].fetch_add(
            crate::frame_costs::now_nanos().saturating_sub(began),
            std::sync::atomic::Ordering::Relaxed,
        );
        if !whole_vertex_pages(address, words)
            || self
                .shared_vertices(bus, address, endian, words, offset)
                .is_none()
        {
            // SAFETY: the place lies inside the mapped cache buffer; no submission reads it
            // (new places only)
            let out = unsafe {
                std::slice::from_raw_parts_mut(
                    self.vertex_cache_buffer
                        .mapped
                        .expect("mapped")
                        .cast::<u32>()
                        .add(offset as usize),
                    words as usize,
                )
            };
            read_vertex_words(bus, address, out, endian);
        }
        self.vertex_words_copied += u64::from(words);
        self.vertex_rewrites.entry(key).or_default().copied();
        self.vertex_words_window[miss.kind as usize][VertexRequest::Cached as usize] +=
            u64::from(words);
        if let Some(old) = miss.present {
            self.vertex_event(|| {
                format!(
                    "replaced {address:08X}: place {}, {} words, version {}",
                    old.offset, old.words, old.version
                )
            });
        }
        self.vertex_event(|| {
            format!(
                "put {address:08X}: place {offset}, {words} words, version {version} (pages {:05X}..{:05X})",
                address >> 12,
                (address + words * 4 - 1) >> 12
            )
        });
        self.vertex_cache.insert(
            key,
            vertex_cache::Entry {
                offset,
                words,
                version,
                last_used: self.submissions,
                // No hit yet (the frame of the last hit, `upload_vertex_words_looked_up`)
                data: u32::MAX,
            },
        );
        Some(SlotBase {
            base: offset,
            in_cache: true,
        })
    }

    /// Copies the words this draw reads into the upload buffer. A volatile range reuses an
    /// earlier copy from this submission when those bytes are still the same.
    fn upload_vertex_range(
        &mut self,
        bus: &mut dyn GpuBus,
        miss: &VertexMiss,
        reason: VertexRequest,
    ) -> Result<SlotBase, String> {
        let key = miss.key;
        let vertex_cache::VertexBufferKey { address, endian } = key;
        let count = miss.count;
        // Words `first_word..count` of the buffer: the draw reads none before
        let first_word = miss.unread.min(count);
        let copied = count - first_word;
        let source_address = address.wrapping_add(4 * first_word);
        let reuse_upload = matches!(reason, VertexRequest::Volatile)
            && copied != 0
            && VOLATILE_REUSE.with(|on| *on);
        if reuse_upload {
            if let Some(base) = self.reuse_vertex_range(bus, key, first_word, count, source_address)
            {
                return Ok(base);
            }
        }
        self.vertex_words_copied += u64::from(copied);
        self.vertex_words_window[miss.kind as usize][reason as usize] += u64::from(copied);
        // A transient range deliberately avoids page watches. A DMA pin would
        // put protection back and force snapshots when the ring is rewritten.
        let (start, out) = self.reserve_vertex_words(copied)?;
        read_vertex_words(bus, source_address, out, endian);
        // The shader adds the element's word offset in the whole buffer.
        let base = start.wrapping_sub(first_word);
        if reuse_upload {
            self.volatile_copies
                .entry(key)
                .or_default()
                .insert(VolatileCopy {
                    base,
                    first_word,
                    end_word: count,
                });
        }
        Ok(SlotBase {
            base,
            in_cache: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{vertex_copy_words, whole_vertex_pages, VERTEX_PAGE_BYTES, VERTEX_PAGE_WORDS};

    #[test]
    fn direct_vertex_reads_keep_neighbouring_stores_off_the_pinned_pages() {
        let start = 3 * VERTEX_PAGE_BYTES;
        assert!(whole_vertex_pages(start, VERTEX_PAGE_WORDS));
        assert!(whole_vertex_pages(start, 3 * VERTEX_PAGE_WORDS));
        assert!(!whole_vertex_pages(start, 0));
        assert!(!whole_vertex_pages(start, VERTEX_PAGE_WORDS - 1));
        assert!(!whole_vertex_pages(start, VERTEX_PAGE_WORDS + 1));
        assert!(!whole_vertex_pages(start + 4, VERTEX_PAGE_WORDS));
        assert!(!whole_vertex_pages(start + 4, VERTEX_PAGE_WORDS - 1));
    }

    #[test]
    fn a_short_read_rounds_up_to_the_next_power_of_two() {
        assert_eq!(vertex_copy_words(3, 10_000, None), 4);
        assert_eq!(vertex_copy_words(1024, 10_000, None), 1024);
    }

    #[test]
    fn a_long_read_rounds_up_to_a_page_and_stops_at_the_buffer() {
        assert_eq!(vertex_copy_words(1025, 10_000, None), 2048);
        assert_eq!(vertex_copy_words(4097, 10_000, None), 5120);
        assert_eq!(vertex_copy_words(1025, 1500, None), 1500);
    }

    #[test]
    fn a_short_clean_copy_doubles_when_the_draw_reads_past_it() {
        assert_eq!(vertex_copy_words(3, 10_000, Some(100)), 200);
        assert_eq!(vertex_copy_words(1025, 10_000, Some(8_000)), 10_000);
    }
}
