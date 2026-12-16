// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Vertex words and indices for one draw, and the cached copies of vertex-fetch constants.

use super::*;

/// What each vertex slot reads: its fetch, and the index range the draw submits.
struct SlotReach<'a> {
    computed: &'a [Option<shader::ComputedFetch>],
    slots: &'a [u32],
    words: &'a [u32],
    strides: &'a [u32],
    range_strides: &'a [u32],
    index_range: Option<(u32, u32)>,
    patch_draw: bool,
    slot_count: usize,
}

/// The first and last word each vertex slot reads. A fetch of the vertex's own index starts
/// at the lowest index. A computed index is bounded by the field it reads, such as a bone
/// index. Any other fetch is read from word 0.
fn vertex_slot_reach(
    field_ranges: &mut crate::vertex_index_reach::FieldRanges,
    field_bounds: &mut Vec<(crate::vertex_index_reach::FetchedField, (f32, f32))>,
    bus: &mut dyn GpuBus,
    reach: SlotReach<'_>,
) -> [(u32, u32); shader::VERTEX_SLOTS] {
    let SlotReach {
        computed,
        slots,
        words,
        strides,
        range_strides,
        index_range,
        patch_draw,
        slot_count,
    } = reach;
    field_bounds.clear();
    if let (Some((lowest, highest)), false) = (index_range, patch_draw) {
        for fetch in computed.iter().take(slot_count).flatten() {
            for &field in &fetch.fields {
                let Some(&constant) = slots.get(field.slot) else {
                    continue;
                };
                let base = reg::FETCH_CONSTANTS + 2 * constant;
                let (first, second) = (bus.registers().get(base), bus.registers().get(base + 1));
                let range = field_ranges.range(
                    bus,
                    first & !3,
                    second & 3,
                    (second >> 2) & 0xFF_FFFF,
                    field,
                    lowest,
                    highest,
                );
                if let Some(range) = range {
                    field_bounds.push((field, range));
                }
            }
        }
    }
    let mut slot_reach = [(0u32, 0u32); shader::VERTEX_SLOTS];
    let fetched = |asked: &crate::vertex_index_reach::FetchedField| {
        field_bounds
            .iter()
            .find(|(field, _)| field == asked)
            .map(|&(_, range)| range)
    };
    let registers = bus.registers();
    let constant = |vector: u32, component: u32| {
        f32::from_bits(registers.get(reg::FLOAT_CONSTANTS + vector * 4 + component))
    };
    for (slot, reach) in slot_reach.iter_mut().enumerate().take(slot_count) {
        *reach = crate::vertex_index_reach::slot_words_with(
            computed[slot].as_ref(),
            range_strides[slot],
            words[slot].max(strides[slot]),
            index_range,
            patch_draw,
            &constant,
            &fetched,
        );
    }
    slot_reach
}

/// Indices, vertex words and fetch constants FREY_DUMP_DRAW may write for one draw.
struct DrawDump<'a> {
    draw: &'a Draw<'a>,
    indices: &'a [u32],
    vertex: u64,
    pixel: u64,
    slots: &'a [u32],
    strides: &'a [u32],
    words: &'a [Vec<u32>],
}

/// How many words of a vertex buffer this draw copies. Up to 1024 words grow by powers of
/// two, so a later draw in the same page reuses the copy. A longer read rounds up to a
/// 4 KiB page. `grow_from` is a clean copy this draw reads past: it doubles, so ascending
/// submeshes reach the buffer geometrically instead of recopying the prefix each page.
fn vertex_copy_words(count: u32, total: u32, grow_from: Option<u32>) -> u32 {
    let base = if count <= 1024 {
        count.next_power_of_two()
    } else {
        count.div_ceil(1024) * 1024
    }
    .min(total);
    match grow_from {
        Some(old) => base.max(old.saturating_mul(2)).min(total),
        None => base,
    }
}

/// Where a vertex range goes once the cache did not already cover it.
struct VertexCopyPlan {
    words: u32,
    volatile: bool,
    part: bool,
    one_shot: bool,
    cached: bool,
}

/// What [`VulkanRenderer::plan_vertex_copy`] reads about a cache miss.
struct VertexCopyQuery {
    key: vertex_cache::VertexBufferKey,
    address: u32,
    count: u32,
    total: u32,
    unread: u32,
    lookup: VertexRequest,
    present: Option<vertex_cache::Entry<u32>>,
    /// Times this address has been asked for, when that count is being kept.
    seen: Option<u32>,
}

/// What the vertex cache held for one address.
enum VertexLookup {
    /// The copy covers this draw and its memory is unchanged.
    Hit((SlotBase, Option<u32>)),
    /// No covering copy. `present` was too short or rewritten since it was stored.
    Miss {
        kind: VertexRequest,
        present: Option<vertex_cache::Entry<u32>>,
    },
}

/// Words copied into the upload buffer because they did not land in the vertex cache.
struct VertexUpload {
    key: vertex_cache::VertexBufferKey,
    address: u32,
    endian: u32,
    count: u32,
    unread: u32,
    /// Rewritten often enough that the cache would not keep the copy.
    volatile: bool,
    /// A rewritten copy whose unread tail is uploaded while the cache entry stays.
    part: bool,
    /// First sight of a buffer of at most 64 words.
    one_shot: bool,
    /// The cache was full, so this draw's copy is not kept.
    cache_full: bool,
    lookup: VertexRequest,
}

/// A vertex buffer about to be copied into the cache, and the copy it replaces.
struct VertexCacheFill {
    key: vertex_cache::VertexBufferKey,
    address: u32,
    endian: u32,
    words: u32,
    lookup: VertexRequest,
    previous: Option<vertex_cache::Entry<u32>>,
}

impl VulkanRenderer {
    /// A vertex cache event: printed with `FREY_LOG_VERTICES=1`, the first ones kept for the
    /// report
    pub(super) fn vertex_event(&mut self, text: impl FnOnce() -> String) {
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
    /// Copies the words of vertex fetch constant `constant`'s buffer the draw's vertices reach
    /// (`needed`, bounded by its size) into the upload buffer with their endianness applied,
    /// swapped while copying from guest memory when the bus lends it (no intermediate vector,
    /// no read of the mapped memory); returns their word offset in the upload buffer.
    /// Vertex fetch constant `constant`'s buffer, as far as `needed` words, for a draw: the
    /// push-constant slot base. From the vertex cache (`vertex_cache`) when the bus keeps page
    /// versions: copied there once and bound again while the memory is unchanged; else into
    /// the slot's upload buffer, leaving out the first `unread` words the draw does not read
    /// (`vertex_index_reach::slot_words`): the base then lies that many words before the copy.
    pub(super) fn upload_vertex_words(
        &mut self,
        bus: &mut dyn GpuBus,
        constant: u32,
        needed: u32,
        unread: u32,
    ) -> Result<SlotBase, String> {
        let base = reg::FETCH_CONSTANTS + 2 * constant;
        let (first, second) = (bus.registers().get(base), bus.registers().get(base + 1));
        let (address, endian) = (first & !3, second & 3);
        let total = (second >> 2) & 0xFF_FFFF;
        let count = total.min(needed);
        // The same fetch words as this constant's last answer from the cache, nothing written
        // or evicted since, the same submission: that answer (the cache's lookup, the
        // memory's version check and the touch are what they were then)
        let stamp = (bus.gpu_epoch(), self.submissions, self.vertex_cache.evicted);
        let slot = constant as usize;
        if stamp.0.is_some() && VERTEX_SLOT_MEMO.with(|on| *on) {
            if let Some(&Some((kept, covers, answer, at))) = self.vertex_slot_memo.get(slot) {
                if kept == (first, second) && at == stamp && count <= covers {
                    self.vertex_slots_reused += 1;
                    return Ok(answer);
                }
            }
        }
        let (answer, covers) =
            self.upload_vertex_words_looked_up(bus, address, endian, total, count, unread)?;
        if let (Some(memo), Some(covers)) = (self.vertex_slot_memo.get_mut(slot), covers) {
            // A copy's watch keeps this stamp current until the memory is written.
            *memo = Some(((first, second), covers, answer, stamp));
        }
        Ok(answer)
    }
    /// Copies `fill` into a new vertex-cache place. `None` when every place is still read
    /// by a submission in flight: the words are copied for this draw only.
    fn place_cached_vertex_words(
        &mut self,
        bus: &mut dyn GpuBus,
        fill: VertexCacheFill,
    ) -> Option<SlotBase> {
        let VertexCacheFill {
            key,
            address,
            endian,
            words,
            lookup,
            previous,
        } = fill;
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
            self.vertex_requests[VertexRequest::NoRoom as usize] += 1;
            self.vertex_event(|| {
                format!("no room for {words} words of {address:08X} (all in flight): copied for the draw only")
            });
            return None;
        };
        self.vertex_requests[VertexRequest::Cached as usize] += 1;
        // The version, then the watch, then the copy (`version_then_watch`)
        let version = bus.range_version(address, words * 4).unwrap_or(0);
        let began = crate::frame_costs::now_nanos();
        bus.watch_as(frey_gpu::bus::Watched::Vertices, address, words * 4);
        WATCH_NANOS[1].fetch_add(
            crate::frame_costs::now_nanos().saturating_sub(began),
            std::sync::atomic::Ordering::Relaxed,
        );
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
        match bus.read_physical_bytes(address, words as usize * 4) {
            Some(source) => copy_swapped_words(source, out, endian),
            None => out.copy_from_slice(&read_swapped_words(bus, address, words as usize, endian)),
        }
        self.vertex_words_copied += u64::from(words);
        self.vertex_rewrites.entry(key).or_default().copied();
        self.vertex_words_window[lookup as usize][VertexRequest::Cached as usize] +=
            u64::from(words);
        if let Some(old) = previous {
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
        upload: VertexUpload,
    ) -> Result<(SlotBase, Option<u32>), String> {
        let VertexUpload {
            key,
            address,
            endian,
            count,
            unread,
            volatile,
            part,
            one_shot,
            cache_full,
            lookup,
        } = upload;
        // Words `first_word..count` of the buffer: the draw reads none before
        let first_word = unread.min(count);
        let copied = count - first_word;
        let source_address = address.wrapping_add(4 * first_word);
        let reuse_upload = volatile && copied != 0 && VOLATILE_REUSE.with(|on| *on);
        if reuse_upload {
            if let Some(copy) = self
                .volatile_copies
                .get(&key)
                .and_then(|slices| slices.find_covering(first_word, count))
            {
                self.vertex_words_compared[0] += u64::from(copied);
                if self.volatile_copy_current(
                    bus,
                    copy,
                    source_address,
                    first_word,
                    copied,
                    endian,
                ) {
                    self.vertex_words_compared[1] += u64::from(copied);
                    self.volatile_reused_words += u64::from(copied);
                    let answer = SlotBase {
                        base: copy.base,
                        in_cache: false,
                    };
                    return Ok((answer, None));
                }
            }
        }
        self.vertex_words_copied += u64::from(copied);
        let went = if volatile {
            VertexRequest::Volatile
        } else if part {
            VertexRequest::Part
        } else if one_shot {
            VertexRequest::NoEntry
        } else if cache_full {
            VertexRequest::NoRoom
        } else {
            VertexRequest::NoVersion
        };
        self.vertex_words_window[lookup as usize][went as usize] += u64::from(copied);
        let bytes = copied * 4;
        let offset = self.reserve(u64::from(bytes))?;
        // SAFETY: reserved space inside the mapped buffer, 256-byte aligned; written only.
        let out = unsafe {
            std::slice::from_raw_parts_mut(
                self.slot
                    .upload
                    .mapped()
                    .expect("mapped")
                    .add(offset as usize)
                    .cast::<u32>(),
                copied as usize,
            )
        };
        match bus.read_physical_bytes(source_address, bytes as usize) {
            Some(source) => copy_swapped_words(source, out, endian),
            None => out.copy_from_slice(&read_swapped_words(
                bus,
                source_address,
                copied as usize,
                endian,
            )),
        }
        // The shader adds the element's word offset in the whole buffer
        let base = ((offset / 4) as u32).wrapping_sub(first_word);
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
        Ok((
            SlotBase {
                base,
                in_cache: false,
            },
            None,
        ))
    }
    /// The cached copy of `key` when it still covers `count` words. A miss names whether
    /// the address was absent, short, or rewritten.
    fn lookup_vertex_copy(
        &mut self,
        bus: &mut dyn GpuBus,
        key: vertex_cache::VertexBufferKey,
        count: u32,
        total: u32,
    ) -> VertexLookup {
        let address = key.address;
        let endian = key.endian;
        self.vertex_page_volatility.expire(self.frames);
        let entry = self.vertex_cache.entry_mut(key);
        let present = entry.as_deref().copied();
        let Some(entry) = entry else {
            return VertexLookup::Miss {
                kind: VertexRequest::NoEntry,
                present,
            };
        };
        let page_volatile =
            self.vertex_page_volatility
                .is_volatile(address, entry.words * 4, self.frames);
        let clean =
            !page_volatile && bus.range_version(address, entry.words * 4) == Some(entry.version);
        if clean && entry.words >= count {
            entry.touch(self.submissions);
            let frame = self.frames as u32;
            let previous_frame = entry.data;
            entry.data = frame;
            let entry = *entry;
            self.vertex_copies_reused += 1;
            self.vertex_requests[VertexRequest::Hit as usize] += 1;
            if previous_frame != frame {
                self.vertex_page_volatility.record_clean_hit(
                    address,
                    entry.words * 4,
                    self.frames,
                );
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
            return VertexLookup::Hit((answer, Some(entry.words)));
        }
        VertexLookup::Miss {
            kind: if clean {
                VertexRequest::Short
            } else {
                VertexRequest::Rewritten
            },
            present,
        }
    }
    /// How many words to copy, and whether they go into the cache, a partial upload, or
    /// the upload buffer. A buffer of at most 64 words skips the cache the first time it
    /// is seen. A rewritten copy can upload only the words this draw reads and leave the
    /// cache entry for later.
    fn plan_vertex_copy(&mut self, bus: &mut dyn GpuBus, query: VertexCopyQuery) -> VertexCopyPlan {
        let VertexCopyQuery {
            key,
            address,
            count,
            total,
            unread,
            lookup,
            present,
            seen,
        } = query;
        let history = self.vertex_rewrites.entry(key).or_default();
        // A copy whose parts are being uploaded stays as it was found: one rewrite
        let rewritten = matches!(lookup, VertexRequest::Rewritten) && !history.renting();
        let key_volatile = history.is_volatile(self.frames, rewritten);
        // Only the copied range is watched, so a write past it leaves the copy valid.
        // Copying whole buffers, up to 4 MiB, recopied Fable II's crowd every frame.
        let grow_from = match (lookup, present) {
            (VertexRequest::Short, Some(old)) => Some(old.words),
            _ => None,
        };
        let words = vertex_copy_words(count, total, grow_from);
        let mut volatile = key_volatile
            || self
                .vertex_page_volatility
                .is_volatile(address, words * 4, self.frames);
        if volatile {
            self.vertex_requests[VertexRequest::Volatile as usize] += 1;
        }
        // Small one-shot buffers (<= 64 words = 256 B, e.g. per-frame dynamic ring-buffer
        // draws) go straight to the upload buffer on first sight instead of thrashing the
        // vertex cache and placing PAGE_GPU watches on ring-buffer pages. If the same address
        // is requested again, it enters the cache normally.
        let one_shot = count <= 64 && seen.is_some_and(|times| times <= 1);
        let stale = matches!(lookup, VertexRequest::Rewritten);
        let part = stale
            && !volatile
            && count > unread
            && self
                .vertex_rewrites
                .get_mut(&key)
                .is_some_and(|history| history.rents(count - unread, words));
        if part {
            self.vertex_requests[VertexRequest::Part as usize] += 1;
        }
        let mut cached = !volatile
            && !one_shot
            && !part
            && count > 0
            && bus.range_version(address, words * 4).is_some();
        if !cached && !volatile && !one_shot && !part {
            self.vertex_requests[VertexRequest::NoVersion as usize] += 1;
        }
        if cached
            && self
                .vertex_page_volatility
                .observe_before_watch(address, words * 4, self.frames, |page| {
                    bus.range_version(page << 12, 4096)
                })
        {
            self.vertex_requests[VertexRequest::Volatile as usize] += 1;
            volatile = true;
            cached = false;
        }
        VertexCopyPlan {
            words,
            volatile,
            part,
            one_shot,
            cached,
        }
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
        // Made only when the journal is on (`vertex_event`): a format a draw was 3.6 % of the GPU thread
        let request = || format!("asked {address:08X} endian {endian}: {count} of {total} words");
        let (lookup, present) = match self.lookup_vertex_copy(bus, key, count, total) {
            VertexLookup::Hit(answer) => return Ok(answer),
            VertexLookup::Miss { kind, present } => (kind, present),
        };
        let requests = if self.vertex_addresses.len() < VERTEX_ADDRESSES_TRACKED {
            Some(self.vertex_addresses.entry(address).or_default())
        } else {
            self.vertex_addresses.get_mut(&address)
        };
        let address_requests = requests.map(|seen| {
            *seen += 1;
            *seen
        });
        self.vertex_requests[lookup as usize] += 1;
        match (lookup, present) {
            (VertexRequest::Rewritten, Some(entry)) => self.vertex_event(|| {
                format!("{} -> in the cache but its memory was written since (place {}, {} words, version {})", request(), entry.offset, entry.words, entry.version)
            }),
            (VertexRequest::Short, Some(entry)) => {
                self.vertex_event(|| format!("{} -> in the cache with {} words only", request(), entry.words));
            }
            _ => self.vertex_event(|| format!("{} -> not in the cache", request())),
        }
        let VertexCopyPlan {
            words,
            volatile,
            part,
            one_shot,
            cached,
        } = self.plan_vertex_copy(
            bus,
            VertexCopyQuery {
                key,
                address,
                count,
                total,
                unread,
                lookup,
                present,
                seen: address_requests,
            },
        );
        if cached {
            if let Some(answer) = self.place_cached_vertex_words(
                bus,
                VertexCacheFill {
                    key,
                    address,
                    endian,
                    words,
                    lookup,
                    previous: present,
                },
            ) {
                return Ok((answer, Some(words)));
            }
        }
        self.upload_vertex_range(
            bus,
            VertexUpload {
                key,
                address,
                endian,
                count,
                unread,
                volatile,
                part,
                one_shot,
                cache_full: cached,
                lookup,
            },
        )
    }
    /// Whether `copied` words from `first_word` of a volatile buffer (guest bytes at
    /// `source_address`) still equal their part of `copy` in this submission's upload buffer.
    /// Reads the upload buffer back: host buffers are in cached memory (`Context::buffer`).
    pub(super) fn volatile_copy_current(
        &self,
        bus: &mut dyn GpuBus,
        copy: VolatileCopy,
        source_address: u32,
        first_word: u32,
        copied: u32,
        endian: u32,
    ) -> bool {
        let Some(mapped) = self.slot.upload.mapped() else {
            return false;
        };
        let word = copy.base.wrapping_add(first_word) as usize;
        // SAFETY: `volatile_copies` holds copies of this submission only (cleared when it is
        // submitted), so the upload buffer still holds `copy.first_word..copy.end_word` at
        // word `copy.base + copy.first_word`, which contains `first_word..first_word + copied`.
        let uploaded =
            unsafe { std::slice::from_raw_parts(mapped.cast::<u32>().add(word), copied as usize) };
        match bus.read_physical_bytes(source_address, copied as usize * 4) {
            Some(source) => swapped_words_equal(source, uploaded, endian),
            // A bus that lends no memory (a replay) copies it out
            None => read_swapped_words(bus, source_address, copied as usize, endian) == uploaded,
        }
    }
    pub(super) fn vertex_words(bus: &mut dyn GpuBus, constant: u32, needed: u32) -> Result<Vec<u32>, String> {
        let base = reg::FETCH_CONSTANTS + 2 * constant;
        let (first, second) = (bus.registers().get(base), bus.registers().get(base + 1));
        let address = first & !3;
        let words = ((second >> 2) & 0xFF_FFFF).min(needed);
        let endian = second & 3;
        Ok(read_swapped_words(bus, address, words as usize, endian))
    }

    /// Writes the indices, vertex words and constants of a draw named by FREY_DUMP_DRAW.
    fn dump_prepared_draw(&mut self, bus: &mut dyn GpuBus, dump: DrawDump<'_>) {
        let DrawDump {
            draw,
            indices,
            vertex,
            pixel,
            slots: vertex_slots,
            strides,
            words: data,
        } = dump;
        // Debugging (env FREY_DUMP_DRAW=<pixel shader hash prefix>,<path>[,<first>-<last>]):
        // such draws' indices, vertex words per slot and vertex constants C0-C31 as text (only
        // draws numbered first..=last when given, as the frame draw log numbers them)
        if let Some(spec) = &debug().dump_draw {
            let mut parts = spec.splitn(3, ',');
            let (prefix, path) = (parts.next().unwrap_or(""), parts.next());
            let in_range = parts
                .next()
                .and_then(|r| r.split_once('-'))
                .is_none_or(|(a, b)| {
                    (a.parse().unwrap_or(0)..=b.parse().unwrap_or(u64::MAX)).contains(&self.draws)
                });
            if let Some(path) = path.filter(|_| in_range) {
                // Every such draw numbered in a ring of 400 files (`path` is a directory): the
                // last ones made are left
                static DUMPED: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(0);
                // The renderer's pixel shader hash (as FREY_SKIP_SHADER and the draw log)
                if format!("{:016x}", draw.pixel_hash).starts_with(prefix)
                    || format!("{:016x}", draw.vertex_hash).starts_with(prefix)
                {
                    let number = DUMPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 400;
                    let path = format!("{path}/draw-{number:04}.txt");
                    let path = path.as_str();
                    let mut text = format!(
                        "indices {:?}\nvs {:016x} t0 {:08X} window {:08X} frame {}\nviewport {:?} vte {:08X} surface {:08X} scissor {:08X} {:08X}\n",
                        indices,
                        draw.vertex_hash,
                        bus.registers().get(reg::FETCH_CONSTANTS + 1),
                        bus.registers().get(reg::PA_SC_WINDOW_OFFSET),
                        self.draws,
                        (0x210F..0x2115).map(|r| f32::from_bits(bus.registers().get(r))).collect::<Vec<_>>(),
                        bus.registers().get(reg::PA_CL_VTE_CNTL),
                        bus.registers().get(reg::RB_SURFACE_INFO),
                        bus.registers().get(reg::PA_SC_WINDOW_SCISSOR_TL),
                        bus.registers().get(reg::PA_SC_WINDOW_SCISSOR_BR),
                    );
                    for (slot, words) in data.iter().enumerate() {
                        let constant = vertex_slots[slot];
                        let base = reg::FETCH_CONSTANTS + (constant / 3) * 6 + (constant % 3) * 2;
                        text += &format!(
                            "slot {slot} fetch {constant} [{:08X} {:08X}] stride {} words {:?}\n",
                            bus.registers().get(base),
                            bus.registers().get(base + 1),
                            strides[slot],
                            words
                        );
                    }
                    text += &format!(
                        "index offset {:08X}\n",
                        bus.registers().get(reg::VGT_INDX_OFFSET)
                    );
                    // Every texture fetch constant the two shaders read
                    for (stage, key) in [("vs", vertex), ("ps", pixel)] {
                        if let Some(Ok(shader)) = self.shaders.get(&key) {
                            for &constant in &shader.translated.textures {
                                let base = reg::FETCH_CONSTANTS + 6 * constant;
                                let words: [u32; 6] =
                                    std::array::from_fn(|i| bus.registers().get(base + i as u32));
                                let f = FetchConstant::decode(&words);
                                text += &format!(
                                    "{stage} t{constant} fmt {} {}x{} at {:08X} words {:08X?}\n",
                                    f.format,
                                    f.width,
                                    f.height,
                                    frey_gpu::bus::physical_address(f.base),
                                    words
                                );
                            }
                        }
                    }
                    for constant in 0..512u32 {
                        let base = reg::FLOAT_CONSTANTS + 4 * constant;
                        let value: Vec<f32> = (0..4)
                            .map(|i| f32::from_bits(bus.registers().get(base + i)))
                            .collect();
                        text += &format!("c{constant} {value:?}\n");
                    }
                    let _ = std::fs::write(path, text);
                }
            }
        }
    }

    /// Uploads the words each slot reads. A direct draw copies them from guest memory and
    /// leaves out the words below the first element the shader fetches. Copying from the
    /// lowest index for every slot broke Fable II's characters, whose shaders compute
    /// indices below it. Rectangle lists and dumps upload the words already read into `data`.
    fn upload_draw_slots(
        &mut self,
        bus: &mut dyn GpuBus,
        constants: &[u32],
        reach: &[(u32, u32)],
        data: &[Vec<u32>],
        direct: bool,
    ) -> Result<([u32; shader::VERTEX_SLOTS], u32), String> {
        let mut slots = [0u32; shader::VERTEX_SLOTS];
        let mut slots_in_cache = 0u32;
        if direct {
            for (slot, &constant) in constants.iter().enumerate() {
                let (unread, needed) = reach[slot];
                let answer = self.upload_vertex_words(bus, constant, needed, unread)?;
                slots[slot] = answer.base;
                slots_in_cache |= u32::from(answer.in_cache) << slot;
            }
        } else {
            for (slot, words) in data.iter().enumerate() {
                let offset = self.upload(word_bytes(words))?;
                slots[slot] = (offset / 4) as u32;
            }
        }
        Ok((slots, slots_in_cache))
    }

    /// The index buffer a draw uses: a list kept in the index cache, or this draw's list
    /// uploaded as `u32` indices.
    fn place_draw_indices(
        &mut self,
        indices: &[u32],
        cached: Option<index_cache::Range>,
    ) -> Result<(vk::Buffer, vk::IndexType, crate::recorder::IndexedDraw, u32), String> {
        let (index_buffer, index_type, first, index_count, vertex_offset) = match cached {
            Some(range) => (
                self.index_cache_buffer.buffer,
                range.index_type,
                range.first_index,
                range.count,
                range.vertex_offset,
            ),
            None => {
                let offset = self.upload(word_bytes(indices))?;
                debug_assert_eq!(offset % 4, 0, "indices start at a word");
                (
                    self.slot.upload.handle(),
                    vk::IndexType::UINT32,
                    (offset / 4) as u32,
                    indices.len() as u32,
                    0,
                )
            }
        };
        Ok((
            index_buffer,
            index_type,
            crate::recorder::IndexedDraw {
                first,
                count: index_count,
                vertex_offset,
            },
            index_count,
        ))
    }

    /// Zeroed room for every vertex's memory-export records, bound in the export slot.
    /// `None` when the vertex shader does not export.
    fn reserve_draw_memexport(
        &mut self,
        vertex: u64,
        indices: &[u32],
        slots: &mut [u32; shader::VERTEX_SLOTS],
        slots_in_cache: &mut u32,
    ) -> Result<Option<(u64, usize)>, String> {
        let records = self.shaders[&vertex].as_ref().ok().and_then(|shader| {
            shader
                .translated
                .memexport
                .then_some(shader.translated.memexport_records)
        });
        let Some(records) = records else {
            return Ok(None);
        };
        let vertices = indices
            .iter()
            .copied()
            .max()
            .map_or(0, |highest| u64::from(highest) + 1);
        let bytes = vertices * u64::from(records * shader::MEMEXPORT_RECORD_WORDS * 4);
        if bytes > UPLOAD_BYTES / 4 {
            return Err(format!("memory export of {vertices} vertices too large"));
        }
        let bytes = bytes as usize;
        let offset = self.upload_zeroed(bytes)?;
        slots[shader::MEMEXPORT_SLOT] = (offset / 4) as u32;
        // The records lie in the upload buffer
        *slots_in_cache &= !(1 << shader::MEMEXPORT_SLOT);
        Ok(Some((offset, bytes)))
    }

    /// Uploads the vertex words and index list one draw reads, and reserves memory-export
    /// records when the vertex shader writes them.
    pub(super) fn prepare_draw_vertices<'a>(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        inputs: VertexUploadInputs<'a>,
    ) -> Result<PreparedVertices<'a>, String> {
        let VertexUploadInputs {
            indices,
            cached_indices,
            vertex,
            pixel,
            maximum_index,
            lowest_index,
            tessellated,
            rectangles,
        } = inputs;
        // The vertex layout in arrays (the shader map is borrowed again below)
        let translated = &self.shaders[&vertex].as_ref().expect("ok").translated;
        let slot_count = translated.vertex_slots.len().min(shader::VERTEX_SLOTS);
        let copy = |from: &[u32]| {
            let mut array = [0u32; shader::VERTEX_SLOTS];
            array[..slot_count].copy_from_slice(&from[..slot_count]);
            array
        };
        let (vertex_slots_array, vertex_words, strides_array, range_strides, position) = (
            copy(&translated.vertex_slots),
            copy(&translated.vertex_words),
            copy(&translated.vertex_strides),
            copy(&translated.vertex_range_strides),
            translated.position_fetch,
        );
        let (vertex_slots, strides) = (
            &vertex_slots_array[..slot_count],
            &strides_array[..slot_count],
        );
        let position_format = translated.position_format;
        let position_signed = translated.position_signed;
        let position_index_computed = translated.position_index_computed;
        let vertices = vertex_upload_count(maximum_index);
        let patch_draw = tessellated || draw.primitive() == primitive::QUAD_PATCH;
        let index_range = maximum_index.map(|highest| (lowest_index.min(highest), highest));
        let mut field_bounds = std::mem::take(&mut self.field_bounds);
        let slot_reach = vertex_slot_reach(
            &mut self.field_ranges,
            &mut field_bounds,
            bus,
            SlotReach {
                computed: &translated.vertex_computed,
                slots: vertex_slots,
                words: &vertex_words,
                strides,
                range_strides: &range_strides,
                index_range,
                patch_draw,
                slot_count,
            },
        );
        self.field_bounds = field_bounds;
        let needed = |slot: usize| slot_reach[slot].1;
        // Vertex words go straight from guest memory into the upload buffer, swapped on the
        // way (one copy); rectangle lists change them and draw dumps print them first
        let direct = !rectangles && debug().dump_draw.is_none();
        // Broken meshes show as positions that are not finite or far out: each vertex shader's
        // first draw is checked (its first vertices) and suspicious ones named in the report
        // (an index the shader computed reads elements the draw's vertex numbers do not name:
        // checking those read past the elements it uses)
        if let Some((slot, offset)) = position.filter(|_| !position_index_computed) {
            if slot < vertex_slots.len()
                && self
                    .positions_checked
                    .insert(draw.vertex_hash, ())
                    .is_none()
            {
                self.check_positions(
                    bus,
                    draw,
                    PositionStream {
                        constant: vertex_slots[slot],
                        stride: strides[slot],
                        offset,
                        format: position_format,
                        vertices,
                    },
                )?;
            }
        }
        let mut data = Vec::new();
        if !direct {
            data.reserve(vertex_slots.len());
            for (slot, &constant) in vertex_slots.iter().enumerate() {
                data.push(Self::vertex_words(bus, constant, needed(slot))?);
            }
        }
        self.dump_prepared_draw(
            bus,
            DrawDump {
                draw,
                indices,
                vertex,
                pixel,
                slots: vertex_slots,
                strides,
                words: &data,
            },
        );
        let indices: std::borrow::Cow<[u32]> = if rectangles {
            std::borrow::Cow::Owned(Self::expand_rectangles(
                indices,
                &mut data,
                strides,
                position,
                position_format,
                position_signed,
            )?)
        } else {
            std::borrow::Cow::Borrowed(indices)
        };
        // Word offsets in the whole upload buffer (the vertex binding covers all of it).
        // A bit per slot read from the vertex cache (`shader::SLOTS_IN_CACHE_SHIFT`).
        let (mut slots, mut slots_in_cache) =
            self.upload_draw_slots(bus, vertex_slots, &slot_reach, &data, direct)?;
        let (index_buffer, index_type, draw_indices, index_count) =
            self.place_draw_indices(&indices, cached_indices)?;
        // Memory export: room for every vertex's records, zeroed (eA 0: not written)
        let memexport_region =
            self.reserve_draw_memexport(vertex, &indices, &mut slots, &mut slots_in_cache)?;
        Ok(PreparedVertices {
            indices,
            slots,
            slots_in_cache,
            index_buffer,
            index_type,
            draw_indices,
            index_count,
            memexport_region,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::vertex_copy_words;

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
