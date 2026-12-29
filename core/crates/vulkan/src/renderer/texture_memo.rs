// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Reuse sampled views while the guest bytes and the relevant resolve outputs remain valid.
//! Draw and slot reuse are separate because they also depend on samplers and submissions.

use super::*;

/// `VulkanRenderer::texture_memo` entries at most (cleared when full)
const TEXTURE_MEMO_ENTRIES: usize = 4096;

#[derive(Clone, Copy)]
pub(super) struct TextureMemoEntry {
    epoch: u64,
    stamp: TextureMemoStamp,
    view: SampledView,
}

/// Maximum number of live resolve bands tracked inline in `TextureMemoStamp::CroppedResolve`
/// (predicated tiling splits EDRAM into at most 2–4 bands; larger composites use `Full`).
pub(super) const MAX_MEMO_RESOLVE_PARTS: usize = 4;

/// Per-entry validity stamp for `VulkanRenderer::texture_memo`.
///
/// Memory textures disjoint from resolve outputs do not depend on writes, format swaps, or
/// layout transitions of existing resolve outputs; whole, packed-depth, and fully covered
/// cropped live resolve outputs depend only on their own source outputs rather than every
/// unrelated resolve in the frame.
#[derive(Clone, Copy)]
enum TextureMemoStamp {
    // These views belong to the texture cache (or the permanent blank images).
    // Retiring a texture advances texture_generation before its view can be destroyed.
    Memory {
        texture_generation: u64,
        resolve_coverage_generation: u64,
        polled_submission: Option<u64>,
        footprint: TextureFootprint,
    },
    WholeResolve {
        address: u32,
        version: u64,
        stale_version: u64,
        view_generation: u64,
    },
    PackedDepth {
        address: u32,
        version: u64,
        swapped: bool,
        view_generation: u64,
    },
    CroppedResolve {
        sources: [(u32, u64, u64); MAX_MEMO_RESOLVE_PARTS],
        count: u8,
        resolved_generation: u64,
        view_generation: u64,
    },
    Full(TextureStamp, Option<u64>),
}

/// Guest bytes used by a cached texture. Mip levels can live far from the base image.
#[derive(Clone, Copy, Default)]
pub(super) struct TextureFootprint {
    base: (u32, u32),
    mips: Option<(u32, u32)>,
}

/// Classification returned by `texture_uncached` so `texture_words` stamps the memo narrowly.
#[derive(Clone, Copy)]
pub(super) enum TextureMemoKind {
    Unwatched,
    Memory {
        polled: bool,
        footprint: TextureFootprint,
    },
    WholeResolve(u32),
    PackedDepth(u32),
    CroppedResolve {
        sources: [u32; MAX_MEMO_RESOLVE_PARTS],
        count: u8,
    },
    Full {
        polled: bool,
    },
}

/// Native mip reads place the sparse tail immediately after the dense levels.
/// Both watches can be active, and a resolve over either one affects the view.
fn mip_span(dense: Option<(u32, u32)>, tail: Option<(u32, u32)>) -> Option<(u32, u32)> {
    let (start, _) = dense.or(tail)?;
    let (last, bytes) = tail.or(dense)?;
    Some((start, last.saturating_add(bytes)))
}

impl TextureFootprint {
    fn new(words: &[u32; 6], address: u32, bytes: u32, mips: Option<(u32, u32)>) -> Self {
        let mut end = address.saturating_add(bytes);
        // texture_parts can also read a resolve in the padding of the final tile row.
        let fetch = FetchConstant::decode(words);
        if fetch.tiled
            && (words[5] >> 9) & 3 != TEXTURE_DIMENSION_3D
            && resolve_format(fetch.format).is_some()
        {
            end = end.max(texture_bind::texture_layout(&fetch, address).bytes().1);
        }
        Self {
            base: (address, end),
            mips,
        }
    }

    fn overlaps(self, ranges: &Ranges) -> bool {
        ranges.intersects(self.base) || self.mips.is_some_and(|span| ranges.intersects(span))
    }
}

impl VulkanRenderer {
    /// Snapshot before lookup. Memory textures can ignore changes to existing
    /// resolves when their address ranges remain disjoint.
    pub(super) fn texture_stamp(&self, bus: &dyn GpuBus) -> TextureStamp {
        self.texture_stamp_with_epoch(bus.texture_epoch())
    }
    fn texture_stamp_with_epoch(&self, epoch: Option<u64>) -> TextureStamp {
        TextureStamp {
            epoch,
            texture_generation: self.texture_generation,
            view_generation: self.view_generation,
            resolved_generation: self.resolved_generation,
            resolve_coverage_generation: self.resolve_coverage_generation,
            resolved_writes: self.resolved_writes,
            resolved_states: self.resolved_states,
            float10_restoring: self.float10_restoring,
        }
    }
    /// Whether the texture of these fetch words is answered from the memos: all but a cube
    /// over resolve outputs (its faces copied again when one changes, which no stamp follows)
    pub(super) fn texture_memoizable(&self, words: &[u32; 6]) -> bool {
        let cube = (words[5] >> 9) & 3 == TEXTURE_DIMENSION_CUBE;
        if self.resolved_cubes.is_empty() && !cube {
            return true;
        }
        let address = frey_gpu::bus::physical_address(words[1] & 0xFFFF_F000);
        !self.resolved_cubes.contains_key(&address)
            && !(cube && self.resolved.contains_key(&address))
    }
    fn timed_texture_uncached(
        &mut self,
        bus: &mut dyn GpuBus,
        words: [u32; 6],
    ) -> Result<(SampledView, TextureMemoKind), String> {
        let began = crate::frame_costs::now_nanos();
        let uploads = self.upload_reasons.iter().sum::<u64>();
        let submission = self.rec.submission_wait_nanos();
        let fence = self.fence_wait_nanos;
        let result = self.texture_uncached(bus, words);
        if self.upload_reasons.iter().sum::<u64>() != uploads {
            let elapsed = crate::frame_costs::now_nanos() - began;
            self.texture_upload_nanos += elapsed;
            let costs = &mut self.frame_costs.uploads;
            costs.submit_wait += self.rec.submission_wait_nanos() - submission;
            costs.fence_wait += self.fence_wait_nanos - fence;
            if elapsed > costs.longest.0 {
                let fetch = FetchConstant::decode(&words);
                let (width, height) = if (words[5] >> 9) & 3 == TEXTURE_DIMENSION_3D {
                    ((words[2] & 0x7FF) + 1, ((words[2] >> 11) & 0x7FF) + 1)
                } else {
                    (fetch.width, fetch.height)
                };
                costs.longest = (elapsed, fetch.format, width, height);
            }
        }
        result
    }
    #[cfg(test)]
    pub(super) fn texture(
        &mut self,
        bus: &mut dyn GpuBus,
        constant: u32,
    ) -> Result<vk::ImageView, String> {
        let base = reg::FETCH_CONSTANTS + 6 * constant;
        let words = std::array::from_fn(|i| bus.registers().get(base + i as u32));
        self.texture_words(bus, words).map(|view| view.handle)
    }
    #[cfg(test)]
    pub(super) fn texture_words(
        &mut self,
        bus: &mut dyn GpuBus,
        words: [u32; 6],
    ) -> Result<SampledView, String> {
        self.texture_words_classified(bus, words)
            .map(|classified| classified.view)
    }

    /// Only a new resolve over the texture itself can replace a guest-memory view.
    /// Advance the stamp after checking so subsequent lookups stay constant time.
    fn recheck_texture_coverage(&mut self, key: &[u32; 6], footprint: TextureFootprint) -> bool {
        self.refresh_resolve_ranges();
        if footprint.overlaps(&self.resolve_ranges) {
            return false;
        }
        if let Some(TextureMemoStamp::Memory {
            resolve_coverage_generation,
            ..
        }) = self.texture_memo.get_mut(key).map(|entry| &mut entry.stamp)
        {
            *resolve_coverage_generation = self.resolve_coverage_generation;
        }
        true
    }

    /// Check the image dependencies after the common guest memory epoch check.
    fn texture_memo_current(
        &mut self,
        key: &[u32; 6],
        stamp: TextureMemoStamp,
        epoch: u64,
    ) -> bool {
        match stamp {
            TextureMemoStamp::Memory {
                texture_generation,
                resolve_coverage_generation,
                polled_submission,
                footprint,
            } => {
                texture_generation == self.texture_generation
                    && polled_submission.is_none_or(|sub| sub == self.submissions)
                    && (resolve_coverage_generation == self.resolve_coverage_generation
                        || self.recheck_texture_coverage(key, footprint))
            }
            TextureMemoStamp::WholeResolve {
                address,
                version,
                stale_version,
                view_generation,
            } => {
                view_generation == self.view_generation
                    && self.resolved.get(&address).is_some_and(|r| {
                        r.version == version
                            && r.stale_version == stale_version
                            && r.layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    })
            }
            TextureMemoStamp::PackedDepth {
                address,
                version,
                swapped,
                view_generation,
            } => {
                view_generation == self.view_generation
                    && self.resolved.get(&address).is_some_and(|r| {
                        r.image.format == vk::Format::R32_SFLOAT && r.version == version
                    })
                    && self.packed_depth.get(&address).is_some_and(|p| {
                        p.version == version
                            && p.swapped == swapped
                            && p.layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    })
            }
            TextureMemoStamp::CroppedResolve {
                sources,
                count,
                resolved_generation,
                view_generation,
            } => {
                view_generation == self.view_generation
                    && resolved_generation == self.resolved_generation
                    && sources[..usize::from(count)].iter().all(
                        |&(addr, version, stale_version)| {
                            self.resolved.get(&addr).is_some_and(|r| {
                                r.version == version && r.stale_version == stale_version
                            })
                        },
                    )
            }
            TextureMemoStamp::Full(at, polled_sub) => {
                at == self.texture_stamp_with_epoch(Some(epoch))
                    && polled_sub.is_none_or(|sub| sub == self.submissions)
            }
        }
    }

    /// The memo stamp for a texture looked up just now. A source that moved during the
    /// lookup is stamped as the whole frame.
    fn remembered_texture_stamp(
        &self,
        kind: TextureMemoKind,
        stamp: TextureStamp,
    ) -> Option<TextureMemoStamp> {
        Some(match kind {
            TextureMemoKind::Unwatched => return None,
            TextureMemoKind::Memory { polled, footprint } => TextureMemoStamp::Memory {
                footprint,
                texture_generation: stamp.texture_generation,
                resolve_coverage_generation: stamp.resolve_coverage_generation,
                polled_submission: polled.then_some(self.submissions),
            },
            TextureMemoKind::WholeResolve(address) => match self.resolved.get(&address) {
                Some(r) if r.layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => {
                    TextureMemoStamp::WholeResolve {
                        address,
                        version: r.version,
                        stale_version: r.stale_version,
                        view_generation: stamp.view_generation,
                    }
                }
                _ => TextureMemoStamp::Full(stamp, None),
            },
            TextureMemoKind::PackedDepth(address) => {
                match (self.resolved.get(&address), self.packed_depth.get(&address)) {
                    (Some(r), Some(p))
                        if r.image.format == vk::Format::R32_SFLOAT
                            && p.version == r.version
                            && p.layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL =>
                    {
                        TextureMemoStamp::PackedDepth {
                            address,
                            version: p.version,
                            swapped: p.swapped,
                            view_generation: stamp.view_generation,
                        }
                    }
                    _ => TextureMemoStamp::Full(stamp, None),
                }
            }
            TextureMemoKind::CroppedResolve { sources, count } => {
                let mut stamped = [(0u32, 0u64, 0u64); MAX_MEMO_RESOLVE_PARTS];
                for (slot, &addr) in stamped.iter_mut().zip(&sources[..usize::from(count)]) {
                    let Some(r) = self.resolved.get(&addr) else {
                        return Some(TextureMemoStamp::Full(stamp, None));
                    };
                    *slot = (addr, r.version, r.stale_version);
                }
                TextureMemoStamp::CroppedResolve {
                    sources: stamped,
                    count,
                    resolved_generation: stamp.resolved_generation,
                    view_generation: stamp.view_generation,
                }
            }
            TextureMemoKind::Full { polled } => {
                TextureMemoStamp::Full(stamp, polled.then_some(self.submissions))
            }
        })
    }

    pub(super) fn texture_words_classified(
        &mut self,
        bus: &mut dyn GpuBus,
        words: [u32; 6],
    ) -> Result<ClassifiedView, String> {
        // A cube assembled from resolve outputs and a numeric 7e3 restore bypass the memo.
        let epoch = bus.texture_epoch();
        let Some(epoch) =
            epoch.filter(|_| !self.float10_restoring && self.texture_memoizable(&words))
        else {
            if epoch.is_some() {
                self.texture_memo_misses[0] += 1;
            }
            let (view, kind) = self.timed_texture_uncached(bus, words)?;
            return Ok(ClassifiedView {
                view,
                reuse: kind.reuse(false),
            });
        };
        let memo_key = texture_memo_key(words);
        let previous = self.texture_memo.get(&memo_key).copied();
        if let Some(entry) = previous {
            if entry.epoch != epoch {
                self.texture_memo_misses[2] += 1;
            } else if self.texture_memo_current(&memo_key, entry.stamp, epoch) {
                self.texture_memo_hits += 1;
                return Ok(ClassifiedView {
                    view: entry.view,
                    reuse: if matches!(entry.stamp, TextureMemoStamp::Memory { .. }) {
                        TextureReuse::MemoryOnly
                    } else {
                        TextureReuse::FullStamp
                    },
                });
            } else {
                self.texture_memo_misses[3] += 1;
            }
        } else {
            self.texture_memo_misses[4] += 1;
        }
        let stamp = self.texture_stamp_with_epoch(Some(epoch));
        let (view, kind) = self.timed_texture_uncached(bus, words)?;
        let memoizable = self.texture_memoizable(&words);
        // Stored with the stamp from before the call: a write during it leaves it stale
        if memoizable {
            if let Some(stamp) = self.remembered_texture_stamp(kind, stamp) {
                if self.texture_memo.len() >= TEXTURE_MEMO_ENTRIES {
                    self.texture_memo.clear();
                }
                self.texture_memo
                    .insert(memo_key, TextureMemoEntry { epoch, stamp, view });
            } else if previous.is_some() {
                self.texture_memo.remove(&memo_key);
            }
        }
        Ok(ClassifiedView {
            view,
            reuse: kind.reuse(memoizable),
        })
    }

    pub(super) fn texture_memory_result(
        &mut self,
        view: SampledView,
        key: &crate::texture_cache_log::Key,
        words: &[u32; 6],
    ) -> (SampledView, TextureMemoKind) {
        self.refresh_resolve_ranges();
        let kind = self.textures[key].memo_kind(words, key.0, self.frames, &self.resolve_ranges);
        (view, kind)
    }
}

impl TextureMemoKind {
    fn reuse(self, memoizable: bool) -> TextureReuse {
        match self {
            Self::Unwatched => TextureReuse::Unwatched,
            Self::Memory { .. } if memoizable => TextureReuse::MemoryOnly,
            _ => TextureReuse::FullStamp,
        }
    }
}

impl Texture {
    pub(super) fn mip_span(&self) -> Option<(u32, u32)> {
        let dense = self.mips.map(|(address, bytes, _)| (address, bytes));
        let tail = self.sparse_mips.as_ref().map(|s| (s.address, s.bytes));
        mip_span(dense, tail)
    }

    pub(super) fn memo_kind(
        &self,
        words: &[u32; 6],
        address: u32,
        frame: u64,
        resolves: &Ranges,
    ) -> TextureMemoKind {
        // The epoch cannot validate a hash-only snapshot. Neither this
        // memo nor the slot or draw cache may hide the next comparison.
        if (self.volatility.is_polled(frame) && self.version.is_none()) || self.sparse_polled() {
            return TextureMemoKind::Unwatched;
        }
        let footprint = TextureFootprint::new(words, address, self.bytes, self.mip_span());
        let polled = self.is_polled(frame);
        if footprint.overlaps(resolves) {
            TextureMemoKind::Full { polled }
        } else {
            TextureMemoKind::Memory { polled, footprint }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_mip_span_includes_the_sparse_tail_after_dense_levels() {
        let dense = Some((0x4000, 0x2000));
        let tail = Some((0x6000, 0x100));
        assert_eq!(mip_span(None, None), None);
        assert_eq!(mip_span(dense, None), Some((0x4000, 0x6000)));
        assert_eq!(mip_span(None, tail), Some((0x6000, 0x6100)));
        assert_eq!(mip_span(dense, tail), Some((0x4000, 0x6100)));
    }

    #[test]
    fn memory_view_checks_mips_and_padded_tile_rows_separately() {
        let base = 0x20000;
        let mip = 0x40000;
        let mut words = [0; 6];
        words[1] = base | FORMAT_8_8_8_8;
        words[5] = TEXTURE_DIMENSION_2D << 9;
        let spans = |words: &[u32; 6]| TextureFootprint::new(words, base, 4, Some((mip, mip + 64)));
        let mut ranges = Ranges::default();
        ranges.add((base + 4, mip));
        assert!(!spans(&words).overlaps(&ranges));
        words[0] |= 1 << 31;
        assert!(spans(&words).overlaps(&ranges));
        ranges = Ranges::default();
        ranges.add((mip + 63, mip + 64));
        assert!(spans(&words).overlaps(&ranges));
    }
}
