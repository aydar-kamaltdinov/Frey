// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Readback of GPU resolve outputs into guest RAM when somebody reads them.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use ash::vk;
use frey_gpu::bus::GpuBus;

use super::{PassEnd, Resolved, VulkanRenderer};
use crate::context::{layers, texel_bytes, Buffer};
use crate::resolve_memory::Ranges;
use crate::xenos_formats::{pack_written_back_texel, RESOLVE_SWAP_RED_BLUE};

/// Follows an image when it is parked. A new version may reuse the same image
/// or guest address without publishing another resolve.
#[derive(Clone, Copy)]
pub(super) struct Publication {
    version: u64,
    at: Instant,
    submission: u64,
}

impl Publication {
    pub(super) fn new(version: u64, submission: u64) -> Self {
        Self {
            version,
            at: Instant::now(),
            submission,
        }
    }

    /// The first flush includes the producer. Zero means the read arrived
    /// while that batch was still open on the renderer thread.
    pub(super) fn lead(
        self,
        version: u64,
        at: Instant,
        submission: u64,
    ) -> Option<(Duration, u64)> {
        if version != self.version {
            return None;
        }
        Some((
            at.checked_duration_since(self.at)?,
            submission.checked_sub(self.submission)?,
        ))
    }
}

impl Resolved {
    fn trace_readback(&self, frame: u64, at: Instant, submission: u64) {
        match self
            .publication
            .and_then(|p| p.lead(self.version, at, submission))
        {
            Some((lead, flushes)) => eprintln!(
                "readback trace frame={frame} lead_us={} flushes={flushes}",
                lead.as_micros()
            ),
            None => eprintln!("readback trace frame={frame} unknown"),
        }
    }
}

/// Page latency begins when the renderer sees a request. Overlapping
/// requests share the first request's timer and are not independent stalls.
#[derive(Default)]
pub(super) struct CpuReads {
    waiting: Vec<(u32, Instant, ReadSource)>,
    queued: ReadTimes,
    immediate: ReadTimes,
    coalesced: u64,
    staged_bytes: u64,
}

#[derive(Clone, Copy)]
pub(super) enum ReadSource {
    Queued,
    Immediate,
}

#[derive(Default)]
struct ReadTimes {
    reads: u64,
    waited: Duration,
    longest: Duration,
}

impl CpuReads {
    pub(super) fn asked(&mut self, page: u32, source: ReadSource) {
        if self.waiting.iter().any(|&(waiting, ..)| waiting == page) {
            self.coalesced += 1;
        } else {
            self.waiting.push((page, Instant::now(), source));
        }
    }

    pub(super) fn answered(&mut self, bus: &dyn GpuBus) {
        self.waiting.retain(|&(page, since, source)| {
            if bus.has_gpu_read(page, PAGE_SIZE) {
                return true;
            }
            let waited = since.elapsed();
            let times = match source {
                ReadSource::Queued => &mut self.queued,
                ReadSource::Immediate => &mut self.immediate,
            };
            times.reads += 1;
            times.waited += waited;
            times.longest = times.longest.max(waited);
            false
        });
    }

    pub(super) fn report(&self) -> String {
        let reads = self.queued.reads + self.immediate.reads;
        let average =
            (self.queued.waited + self.immediate.waited).as_secs_f64() * 1e3 / reads.max(1) as f64;
        let latency = |s: &ReadTimes| {
            format!(
                "{} pages, {:.3} ms mean, {:.2} ms max",
                s.reads,
                s.waited.as_secs_f64() * 1e3 / s.reads.max(1) as f64,
                s.longest.as_secs_f64() * 1e3
            )
        };
        format!(
            "\n  resolve pages the title read: {reads}, each waited for {average:.2} ms on average, {:.1} ms at most\
             \n  readback service: queued {}, synchronous {}, {} coalesced; {} bytes staged",
            self.queued.longest.max(self.immediate.longest).as_secs_f64() * 1e3,
            latency(&self.queued), latency(&self.immediate), self.coalesced, self.staged_bytes,
        )
    }
}

/// Resolve parameters needed to materialize a `Resolved` output back into guest RAM.
#[derive(Clone, Copy)]
pub(super) struct ResolveWriteback {
    /// Candidate for a single GPU dispatch. Pending byte ranges decide
    /// whether this copy still represents the entire outstanding write.
    pub(super) area: vk::Rect2D,
    pub(super) info: u32,
    pub(super) guest_bytes: u32,
}

impl ResolveWriteback {
    pub(super) fn same_packing(self, info: u32) -> bool {
        // RB_COPY_DEST_INFO fields used by record_writeback_source. Exponent
        // bias and number conversion are already reflected in the image.
        const PACKING: u32 = 3 | (1 << 3) | (0x3f << 7) | RESOLVE_SWAP_RED_BLUE;
        (self.info ^ info) & PACKING == 0
    }
}

/// Identifies a live or parked resolve output for readback.
#[derive(Clone, Copy)]
pub(super) enum ReadbackSource {
    Live(u32),
    Parked((u32, vk::Format, u32, u32)),
}

/// A requested copy owns its guest ranges until the submission retires.
pub(super) struct Writeback {
    /// Absent when the compute pass writes directly to guest RAM.
    pub(super) staging: Option<Buffer>,
    pub(super) address: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) ranges: Ranges,
    pub(super) endian: u32,
    pub(super) tiled: bool,
    pub(super) texel_bytes: u32,
    pub(super) guest_bytes: u32,
    pub(super) swap: bool,
    /// The resolve's destination format, for images packed into 16 bits
    pub(super) format: u32,
}

impl Writeback {
    /// Convert the completed staging copy to guest layout. Return the exclusive end of
    /// the written texels, excluding trailing tile padding and endian alignment.
    pub(super) fn pack_into(&self, texels: &[u8], memory: &mut Vec<u8>) -> usize {
        let (width, height) = (self.width, self.height);
        let image_size = self.texel_bytes as usize;
        let size = self.guest_bytes as usize;
        let capacity = if self.tiled {
            frey_gpu::tiling::tiled_extent(width, height, size as u32) as usize
        } else {
            (width * height) as usize * size
        };
        memory.clear();
        memory.resize(capacity.next_multiple_of(4), 0);
        let rgba = size == 4 && image_size == 4;
        let end = if rgba && self.tiled {
            frey_gpu::tiling::pack_tiled_32(texels, memory, width, height)
        } else if rgba {
            memory[..capacity].copy_from_slice(texels);
            capacity
        } else {
            let mut end = 0;
            for y in 0..height {
                for x in 0..width {
                    let element = if self.tiled {
                        frey_gpu::tiling::tiled_offset(x, y, width, size as u32)
                    } else {
                        y * width + x
                    } as usize;
                    let at = (y * width + x) as usize * image_size;
                    let dst_end = (element + 1) * size;
                    let out = &mut memory[element * size..dst_end];
                    pack_written_back_texel(
                        self.format,
                        self.swap,
                        &texels[at..at + image_size],
                        out,
                    );
                    end = end.max(dst_end);
                }
            }
            end
        };
        // Swizzle contiguous words after tiling so swapped surfaces also use four-texel
        // runs. Padding is zero-filled. The guest endian transform must come last.
        if self.swap && rgba {
            for word in memory[..end].chunks_exact_mut(4) {
                word.swap(0, 2);
            }
        }
        let swap_end = end.next_multiple_of(4);
        frey_gpu::compressed::swap_endian(&mut memory[..swap_end], self.endian);
        end
    }
}

pub(super) const PAGE_SIZE: u32 = 4096;
const PAGE_MASK: u32 = PAGE_SIZE - 1;

pub(super) fn page_span(start: u32, length: u32) -> (u32, u32) {
    let page_start = start & !PAGE_MASK;
    let page_end =
        (start.saturating_add(length).saturating_sub(1) & !PAGE_MASK).saturating_add(PAGE_SIZE);
    (page_start, page_end)
}

/// Visit each protected page once, even if a partial resolve touches it
/// through many disjoint byte ranges. Never include a wholly untouched page.
pub(super) fn covered_pages(ranges: &Ranges) -> impl Iterator<Item = (u32, u32)> + '_ {
    page_groups(ranges).map(|(start, end, _)| (start, end))
}

/// The ownership unit is a page, but only the listed bytes may be written.
fn page_groups(ranges: &Ranges) -> impl Iterator<Item = (u32, u32, &[(u32, u32)])> {
    let mut rest = ranges.as_slice();
    std::iter::from_fn(move || {
        let &(first, limit) = rest.first()?;
        let (start, mut end) = page_span(first, limit - first);
        let mut count = 1;
        for &(at, limit) in &rest[1..] {
            let (next, next_end) = page_span(at, limit - at);
            if next > end {
                break;
            }
            end = next_end;
            count += 1;
        }
        let (group, tail) = rest.split_at(count);
        rest = tail;
        Some((start, end, group))
    })
}

/// Publish a claimed GPU store without hiding CPU writes to other pages of a resolve.
/// `range_version` sums page versions modulo 2^32. Replace only the contribution of
/// the claimed pages: the CPU can change any other page during publication.
pub(super) fn publish_writeback(
    resolve_memory: &mut super::HashMap<u32, (u32, Option<u32>)>,
    bus: &mut dyn GpuBus,
    (write_start, write_end): (u32, u32),
    replacement: Option<(u32, u32)>, // exact address and length, never page-rounded
    publish: impl FnOnce(&mut dyn GpuBus),
) {
    let mut updates = Vec::new();
    for (&addr, (bytes, version)) in resolve_memory {
        let start = addr.max(write_start);
        let end = addr.saturating_add(*bytes).min(write_end);
        if start >= end {
            continue;
        }
        let length = end - start;
        let other_pages = if replacement == Some((addr, *bytes)) {
            // The entire original resolve is ours. No pre-store query needed.
            0
        } else {
            let Some(previous) = *version else { continue };
            let Some(owned) = bus.range_version(start, length) else {
                continue;
            };
            previous.wrapping_sub(owned)
        };
        updates.push((version, start, length, other_pages));
    }

    publish(bus);
    for (version, start, length, other_pages) in updates {
        if let Some(owned) = bus.range_version(start, length) {
            *version = Some(other_pages.wrapping_add(owned));
        } else if version.is_none() {
            // Only the original, fully covered watch on an unversioned bus.
            bus.take_dirty(start, length);
        }
    }
}

fn writeback_overlaps(wb: &Writeback, start: u32, end: u32) -> bool {
    wb.ranges.intersects((start, end))
}

impl VulkanRenderer {
    /// One image has one packing description for all its deferred bytes.
    /// Finish the previous writes before a new rectangle changes that description.
    pub(super) fn prepare_resolve_write(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        info: u32,
        depth: bool,
    ) -> Result<(), String> {
        self.trim_parked(bus, super::PARKED_LIMIT)?;
        let output = &self.resolved[&address];
        let incompatible = !output.pending_readback.is_empty()
            && output.writeback.is_some_and(|previous| {
                let packed_depth = self
                    .packed_depth
                    .get(&address)
                    .is_some_and(|packed| packed.version == output.version);
                !previous.same_packing(info) || depth != packed_depth
            });
        if incompatible {
            self.materialize_gpu_range(bus, address, output.watched_bytes, true);
        }
        if let Some(error) = self.rec.error() {
            return Err(error);
        }
        if incompatible {
            // Pages recycled by the CPU require no copy. Their ranges must
            // not reappear under the new packing.
            self.resolved.get_mut(&address).unwrap().pending_readback = Ranges::default();
        }
        Ok(())
    }

    fn unmaterialized_outputs(&self) -> impl Iterator<Item = (u32, ReadbackSource, &Resolved)> {
        let live = self
            .resolved
            .iter()
            .map(|(&base, r)| (base, ReadbackSource::Live(base), r));
        let parked = self
            .parked
            .iter()
            .map(|(&key, r)| (key.0, ReadbackSource::Parked(key), r));
        live.chain(parked)
            .filter(|(_, _, r)| !r.pending_readback.is_empty())
    }

    fn pending_writeback_flight(&self, matches: impl Fn(&Writeback) -> bool) -> Option<u64> {
        self.in_flight
            .iter()
            .rev()
            .find(|flight| flight.writebacks.iter().any(&matches))
            .map(|flight| flight.number)
    }

    fn retire_writeback_flight(&mut self, target: u64) {
        let before = std::mem::replace(&mut self.wait_reason, "resolve readback");
        while self
            .in_flight
            .front()
            .is_some_and(|flight| flight.number <= target)
        {
            if let Err(error) = self.retire_oldest() {
                self.rec
                    .fail_readback(format!("resolve readback retirement: {error}"));
                break;
            }
        }
        self.wait_reason = before;
    }

    /// Wait for a submitted copy when the guest needs it. If the recorder is still
    /// building the submission, retire only completed copies. The GPU thread can
    /// then process new packets, and `results_pending` keeps it checking the rest.
    pub(super) fn wait_pending_writebacks(&mut self) {
        // A slot may have retired between requests. Let idle publish its pages
        // before waiting for a later submission.
        if !self.writebacks_ready.is_empty() {
            return;
        }
        // Publish the oldest requested result first. Blocking on the last
        // copy would keep unrelated CPU pages protected.
        match self
            .in_flight
            .iter()
            .find(|flight| flight.readback_requested)
        {
            Some(flight) if self.rec.is_submitted(flight.number) || self.rec.failed() => {
                self.retire_writeback_flight(flight.number)
            }
            _ => self.poll(),
        }
    }

    /// Lifts `PAGE_GPU_READ` on every 4 KiB page in `[address, address + bytes)` with no
    /// remaining unmaterialized resolve output or pending write-back.
    pub(super) fn unprotect_if_clear(&self, bus: &mut dyn GpuBus, address: u32, bytes: u32) {
        if bytes == 0 || self.rec.failed() {
            return;
        }
        let (start, end) = page_span(address, bytes);
        if !bus.has_gpu_read(start, end.saturating_sub(start)) {
            return;
        }
        let outputs = self
            .unmaterialized_outputs()
            .flat_map(|(_, _, r)| r.pending_readback.iter());
        let writebacks = self.outstanding_writebacks().flat_map(|w| w.ranges.iter());

        let mut clear = Ranges::default();
        clear.add((start, end));
        for (s, e) in outputs
            .chain(writebacks)
            .filter(|&(s, e)| s < end && e > start)
        {
            clear.remove(page_span(s, e.saturating_sub(s)));
            if clear.is_empty() {
                return;
            }
        }
        for (s, e) in clear.iter() {
            bus.unprotect_gpu_read(s, e.saturating_sub(s));
        }
    }

    /// Reprotecting a recycled page must not revive bytes from its previous
    /// owner. Direct writes hold a claim, so only staged copies can be cancelled.
    #[cold]
    pub(super) fn discard_recycled_pages(&mut self, discarded: &[(u32, u32)]) {
        let pending = self
            .resolved
            .values_mut()
            .chain(self.parked.values_mut())
            .map(|r| &mut r.pending_readback);
        let staged = self
            .writebacks_recorded
            .iter_mut()
            .chain(&mut self.writebacks_ready)
            .chain(self.in_flight.iter_mut().flat_map(|f| &mut f.writebacks))
            .filter(|w| w.staging.is_some())
            .map(|w| &mut w.ranges);
        for ranges in pending.chain(staged) {
            for &span in discarded {
                if ranges.intersects(span) {
                    ranges.remove(span);
                }
            }
        }
    }

    fn outstanding_writebacks(&self) -> impl Iterator<Item = &Writeback> {
        self.writebacks_recorded
            .iter()
            .chain(&self.writebacks_ready)
            .chain(self.in_flight.iter().flat_map(|f| &f.writebacks))
    }

    // A staged copy commits on the CPU after the fence. A later direct store
    // must not overtake that commit, even in the same submission.
    pub(super) fn staged_overlap(&self, start: u32, end: u32) -> bool {
        self.outstanding_writebacks()
            .any(|w| w.staging.is_some() && w.ranges.intersects((start, end)))
    }

    /// Geometry and memory copies need the latest guest bytes. A partial
    /// store must also follow any older resolve that could overwrite it.
    /// A queued copy can outlive its image.
    pub(super) fn prepare_ram_access(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        bytes: u32,
    ) -> Result<(), String> {
        let start = frey_gpu::bus::physical_address(address);
        // For a short access the page flags are cheaper than a range lookup.
        // Reject large disjoint buffers without scanning every guest page.
        if bytes <= PAGE_SIZE {
            if !bus.has_gpu_read(start, bytes) {
                return Ok(());
            }
        } else if !self.resolve_overlaps((start, start + bytes))
            && !self
                .outstanding_writebacks()
                .any(|w| writeback_overlaps(w, start, start + bytes))
        {
            return Ok(());
        }
        self.materialize_gpu_range(bus, start, bytes, true);
        if let Some(error) = self.rec.error() {
            return Err(error);
        }
        Ok(())
    }

    pub(super) fn record_writeback_source(
        &mut self,
        bus: &dyn GpuBus,
        source: ReadbackSource,
        address: u32,
        wb: ResolveWriteback,
    ) -> Result<(), String> {
        let (info, guest_bytes) = (wb.info, wb.guest_bytes);
        let (width, height, texel_bytes) = {
            let resolved = match source {
                ReadbackSource::Live(addr) => &self.resolved[&addr],
                ReadbackSource::Parked(key) => &self.parked[&key],
            };
            let image = &resolved.image;
            (image.width, image.height, texel_bytes(image.format))
        };
        let direct = match source {
            ReadbackSource::Live(_) => {
                self.store_resolve(bus, address, wb)
                    .unwrap_or_else(|error| {
                        self.log
                            .push(format!("direct resolve unavailable: {error}"));
                        false
                    })
            }
            ReadbackSource::Parked(_) => false,
        };
        let staging = if direct {
            None
        } else {
            let copy = self.stage_resolve(source, address, width, height, texel_bytes)?;
            self.cpu_reads.staged_bytes +=
                u64::from(width) * u64::from(height) * u64::from(texel_bytes);
            Some(copy)
        };
        let resolved = match source {
            ReadbackSource::Live(addr) => self.resolved.get_mut(&addr).expect("resolved"),
            ReadbackSource::Parked(key) => self.parked.get_mut(&key).expect("parked"),
        };
        self.writebacks_recorded.push(Writeback {
            staging,
            address,
            width,
            height,
            ranges: std::mem::take(&mut resolved.pending_readback),
            endian: info & 3,
            tiled: info & (1 << 3) == 0,
            texel_bytes,
            guest_bytes,
            swap: info & RESOLVE_SWAP_RED_BLUE != 0,
            format: (info >> 7) & 0x3F,
        });
        Ok(())
    }

    fn stage_resolve(
        &mut self,
        source: ReadbackSource,
        address: u32,
        width: u32,
        height: u32,
        texel_bytes: u32,
    ) -> Result<Buffer, String> {
        self.end_pass(PassEnd::Resolve);
        let buffer = self.pooled_buffer((width * height * texel_bytes) as u64)?;
        let resolved = match source {
            ReadbackSource::Live(addr) => self.resolved.get_mut(&addr).expect("resolved"),
            ReadbackSource::Parked(key) => self.parked.get_mut(&key).expect("parked"),
        };
        // The numeric depth image is for sampling. Guest RAM holds the original
        // packed 24:8 word. A later colour resolve can reuse the same address.
        let replaced = match source {
            ReadbackSource::Live(_) => None,
            ReadbackSource::Parked(key) => self.parked_depth.get_mut(&key),
        };
        let pixels = replaced
            .into_iter()
            .chain(self.packed_depth.get_mut(&address))
            .find(|packed| packed.version == resolved.version)
            .unwrap_or(resolved);
        let (image, aspect, target) = (pixels.image.image, pixels.image.aspect, buffer.buffer);
        self.rec.barrier(
            image,
            aspect,
            pixels.layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        self.resolved_states += 1;
        let copy = vk::BufferImageCopy::default()
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .image_subresource(layers(vk::ImageAspectFlags::COLOR));
        // SAFETY: `image` is in TRANSFER_SRC_OPTIMAL and `target` stays alive until written back.
        self.rec.commands(move |device, command| unsafe {
            device.cmd_copy_image_to_buffer(
                command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                target,
                &[copy],
            )
        });
        self.rec.barrier(
            image,
            aspect,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        pixels.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

        Ok(buffer)
    }

    /// Retires and commits any recorded or in-flight resolve write-backs overlapping the guest
    /// pages of `[address, address + bytes)` before a newer resolve overwrites that output.
    pub(super) fn drain_overlapping_writebacks(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        bytes: u32,
    ) {
        if bytes == 0 || self.rec.failed() {
            return;
        }
        let (page_start, page_end) = page_span(address, bytes);
        let recorded = self
            .writebacks_recorded
            .iter()
            .any(|w| writeback_overlaps(w, page_start, page_end));
        if recorded {
            if let Err(error) = self.finish_for("resolve readback") {
                return self.rec.fail_readback(format!("resolve readback: {error}"));
            }
        } else if let Some(target) =
            self.pending_writeback_flight(|w| writeback_overlaps(w, page_start, page_end))
        {
            self.poll();
            self.retire_writeback_flight(target);
        }
        if !self.writebacks_ready.is_empty() {
            self.write_back(bus);
        }
    }

    /// Materializes every GPU-resident resolve output overlapping `[start, start + length)` into
    /// guest RAM and lifts `PAGE_GPU_READ`.
    /// When `wait` is false, newly recorded copies are flushed asynchronously without stalling the
    /// GPU thread on in-flight fences; completion polling lifts `PAGE_GPU_READ` once retired.
    pub(super) fn materialize_gpu_range(
        &mut self,
        bus: &mut dyn GpuBus,
        start: u32,
        length: u32,
        wait: bool,
    ) {
        if length == 0 || self.rec.failed() {
            return;
        }
        let (page_start, page_end) = page_span(start, length);
        let page_len = page_end.saturating_sub(page_start);
        if !bus.has_gpu_read(page_start, page_len) {
            return;
        }
        // Synchronous materialization also serves GPU consumers. Only queued
        // CPU requests measure how much lead time a speculative copy would have.
        let request =
            (!wait && super::debug().trace_readback).then(|| (Instant::now(), self.submissions));
        self.poll();
        if !self.sample_writes.is_empty() || !self.writebacks_ready.is_empty() {
            self.write_back(bus);
            if !bus.has_gpu_read(page_start, page_len) {
                return;
            }
        }

        let mut sources: Vec<_> = self
            .unmaterialized_outputs()
            .filter_map(|(base, source, r)| {
                let wb = r.writeback?;
                if !r.pending_readback.intersects((page_start, page_end)) {
                    return None;
                }
                if let Some((at, submission)) = request {
                    r.trace_readback(self.frames, at, submission);
                }
                Some((r.version, base, source, wb))
            })
            .collect();
        sources.sort_by_key(|&(version, _, _, _)| version);

        for (_, base, source, wb) in sources {
            if let Err(error) = self.record_writeback_source(bus, source, base, wb) {
                return self
                    .rec
                    .fail_readback(format!("resolve readback record: {error}"));
            }
        }

        let overlaps = |w: &Writeback| writeback_overlaps(w, page_start, page_end);
        let need_flush = self.writebacks_recorded.iter().any(overlaps);
        if wait {
            if need_flush {
                if let Err(error) = self.finish_for("resolve readback") {
                    return self.rec.fail_readback(format!("resolve readback: {error}"));
                }
            } else if let Some(target) = self.pending_writeback_flight(overlaps) {
                self.retire_writeback_flight(target);
            }
            if !self.writebacks_ready.is_empty() {
                self.write_back(bus);
            }
            // An evicted output can leave a stale trap. A failed or outstanding
            // copy still owns the page and must keep its previous bytes hidden.
            self.unprotect_if_clear(bus, page_start, page_len);
            return;
        }

        if need_flush {
            if let Err(error) = self.flush() {
                return self
                    .rec
                    .fail_readback(format!("resolve readback flush: {error}"));
            }
            self.poll();
        }
        if !self.writebacks_ready.is_empty() {
            self.write_back(bus);
        }
        // A single page can overlap several versions. Waiting through its
        // last copy also retires earlier ones in queue order. The flag dies
        // with this flight, including when poll() retires it during a draw.
        if let Some(flight) = self.in_flight.iter_mut().rev().find(|flight| {
            flight
                .writebacks
                .iter()
                .any(|w| writeback_overlaps(w, page_start, page_end))
        }) {
            flight.readback_requested = true;
        } else {
            self.unprotect_if_clear(bus, page_start, page_len);
        }
    }

    /// Claim a whole group once. If a frame was recycled in flight, split
    /// at a page boundary and retry only the fragments on each side.
    pub(super) fn commit_staged(
        &mut self,
        bus: &mut dyn GpuBus,
        base: u32,
        start: u32,
        data: &[u8],
        fragments: &[(u32, u32)],
    ) {
        let bytes = data.len() as u32;
        let (first, end) = page_span(start, bytes);
        if !bus.claim_gpu_writeback(start, bytes) {
            if end - first > PAGE_SIZE && bus.has_gpu_read(start, bytes) {
                let middle = (first + (end - first) / 2) & !PAGE_MASK;
                let (left, right) = data.split_at((middle - start) as usize);
                let before = fragments.partition_point(|&(at, _)| at < middle);
                let after = fragments.partition_point(|&(_, limit)| limit <= middle);
                self.commit_staged(bus, base, start, left, &fragments[..before]);
                self.commit_staged(bus, base, middle, right, &fragments[after..]);
            }
            return;
        }
        // A gap may contain an older CPU write, even on a claimed page.
        let replacement = match fragments {
            &[(at, limit)] if at <= start && start + bytes <= limit => Some((start, bytes)),
            _ => None,
        };
        let tracked = self.resolve_memory.contains_key(&base);
        publish_writeback(
            &mut self.resolve_memory,
            bus,
            (first, end),
            replacement,
            |bus| {
                for &(at, limit) in fragments {
                    let at = at.max(start);
                    let limit = limit.min(start + bytes);
                    let slice = &data[(at - start) as usize..(limit - start) as usize];
                    if tracked && !self.cached_texture_ranges.intersects((at, limit)) {
                        bus.materialize_gpu_bytes(at, slice);
                    } else {
                        bus.write_bytes(at, slice);
                    }
                }
            },
        );
    }

    /// Commits all completed resolve write-backs into guest memory and lifts `PAGE_GPU_READ`.
    pub(super) fn write_back_resolves(&mut self, bus: &mut dyn GpuBus) {
        let ready = std::mem::take(&mut self.writebacks_ready);
        if ready.is_empty() {
            return;
        }
        let mut written_ranges = Vec::with_capacity(ready.len());
        for mut writeback in ready {
            let Some(buffer) = writeback.staging.take() else {
                // The GPU touched only the selected texels. The bus versions
                // pages, so notify it once per page even in a sparse tile.
                for (start, end, fragments) in page_groups(&writeback.ranges) {
                    let bytes = end - start;
                    let textures = self.cached_texture_ranges.intersects((start, end));
                    let replacement = match fragments {
                        &[(at, limit)] => Some((at, limit - at)),
                        _ => None,
                    };
                    publish_writeback(
                        &mut self.resolve_memory,
                        bus,
                        (start, end),
                        replacement,
                        |bus| {
                            bus.gpu_store_done(start, bytes, textures);
                        },
                    );
                    written_ranges.push((start, bytes));
                }
                continue;
            };
            if writeback.ranges.is_empty() {
                self.garbage.buffers.push(buffer);
                continue;
            }
            let Some(mapped) = buffer.mapped else {
                self.rec
                    .fail_readback("resolve readback: unmapped staging buffer".into());
                self.context.destroy_buffer(&buffer);
                continue;
            };
            let (width, height) = (writeback.width, writeback.height);
            let image_size = writeback.texel_bytes as usize;
            // SAFETY: the mapped staging buffer holds width × height texels the GPU finished.
            let texels = unsafe {
                std::slice::from_raw_parts(mapped, (width * height) as usize * image_size)
            };
            let mut memory = std::mem::take(&mut self.source_scratch);
            let end = writeback.pack_into(texels, &mut memory);
            // A subword store can move into dword padding during endian conversion.
            let end = if writeback.endian != 0 {
                end.next_multiple_of(4)
            } else {
                end
            };
            let base = writeback.address;
            for (first, limit, group) in page_groups(&writeback.ranges) {
                written_ranges.push((first, limit - first));
                let start = group[0].0;
                let from = (start - base) as usize;
                let to = end.min((group.last().unwrap().1 - base) as usize);
                if from < to {
                    let count = group.partition_point(|&(at, _)| ((at - base) as usize) < to);
                    self.commit_staged(bus, base, start, &memory[from..to], &group[..count]);
                }
            }
            self.source_scratch = memory;
            self.garbage.buffers.push(buffer);
        }
        // Order written-back texels before lifting `PAGE_GPU_READ` on weakly ordered hosts.
        std::sync::atomic::fence(Ordering::Release);
        for (address, bytes) in written_ranges {
            self.unprotect_if_clear(bus, address, bytes);
        }
        self.cpu_reads.answered(bus);
    }
}
