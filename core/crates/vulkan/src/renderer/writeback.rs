// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! On-demand and adaptive readback of GPU resolve outputs into guest RAM.

use std::sync::atomic::Ordering;

use ash::vk;
use frey_gpu::bus::GpuBus;

use super::{PassEnd, Resolved, VulkanRenderer};
use crate::context::{layers, texel_bytes, Buffer};
use crate::resolve_memory::Ranges;
use crate::xenos_formats::{pack_written_back_texel, RESOLVE_SWAP_RED_BLUE};

/// Colour resolve parameters needed to materialize a `Resolved` output back into guest RAM.
#[derive(Clone, Copy)]
pub(super) struct ResolveWriteback {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) info: u32,
    pub(super) guest_bytes: u32,
}

/// Identifies a live or parked resolve output for readback.
#[derive(Clone, Copy)]
pub(super) enum ReadbackSource {
    Live(u32),
    Parked((u32, vk::Format, u32, u32)),
}

/// A resolve output being copied from GPU image to host staging buffer for guest RAM write-back.
pub(super) struct Writeback {
    pub(super) buffer: Buffer,
    pub(super) address: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) version: u64,
    pub(super) watched_bytes: u32,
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

const PAGE_SIZE: u32 = 4096;
const PAGE_MASK: u32 = PAGE_SIZE - 1;

fn page_span(start: u32, length: u32) -> (u32, u32) {
    let page_start = start & !PAGE_MASK;
    let page_end =
        (start.saturating_add(length).saturating_sub(1) & !PAGE_MASK).saturating_add(PAGE_SIZE);
    (page_start, page_end)
}

/// Returns every watched resolve output sharing guest pages with `[writeback_address,
/// writeback_address + writeback_bytes)` whose page version is still clean before our store.
pub(crate) fn clean_overlapping_resolves(
    resolve_memory: &super::HashMap<u32, (u32, Option<u32>)>,
    bus: &dyn GpuBus,
    writeback_address: u32,
    writeback_bytes: u32,
) -> Vec<u32> {
    if writeback_bytes == 0 {
        return resolve_memory
            .contains_key(&writeback_address)
            .then_some(writeback_address)
            .into_iter()
            .collect();
    }
    let (write_start, write_end) = page_span(writeback_address, writeback_bytes);
    resolve_memory
        .iter()
        .filter(|&(&addr, &(bytes, version))| {
            if addr == writeback_address {
                return true;
            }
            if bytes == 0 {
                return false;
            }
            let (start, end) = page_span(addr, bytes);
            start < write_end
                && end > write_start
                && version.is_some_and(|v| bus.range_version(addr, bytes) == Some(v))
        })
        .map(|(&addr, _)| addr)
        .collect()
}

fn resolve_span(base: u32, resolved: &Resolved) -> Option<(u32, u32)> {
    resolved.writeback?;
    let bytes = resolved.watched_bytes;
    (bytes > 0).then(|| (base, base.saturating_add(bytes)))
}

fn writeback_overlaps(wb: &Writeback, start: u32, end: u32) -> bool {
    wb.address < end && wb.address.saturating_add(wb.watched_bytes) > start
}

impl VulkanRenderer {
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
            .filter(|(_, _, r)| r.materialized_version < r.version && !r.stale.covers(r.memory.line()))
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
                self.log.push(format!("resolve readback: {error}"));
                break;
            }
        }
        self.wait_reason = before;
    }

    /// Wait for a submitted copy when the guest needs it. If the recorder is still
    /// building the submission, retire only completed copies. The GPU thread can
    /// then process new packets, and `results_pending` keeps it checking the rest.
    pub(super) fn wait_pending_writebacks(&mut self) {
        // Publish the oldest requested result first. Blocking on the last
        // speculative copy would keep unrelated CPU pages protected.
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
        if bytes == 0 {
            return;
        }
        let (start, end) = page_span(address, bytes);
        if !bus.has_gpu_read(start, end.saturating_sub(start)) {
            return;
        }
        let outputs = self
            .unmaterialized_outputs()
            .filter_map(|(base, _, r)| resolve_span(base, r));
        let writebacks = self
            .writebacks_recorded
            .iter()
            .chain(&self.writebacks_ready)
            .chain(self.in_flight.iter().flat_map(|f| &f.writebacks))
            .map(|w| (w.address, w.address.saturating_add(w.watched_bytes)));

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

    /// Copies a resolve output into a host staging buffer for later RAM write-back.
    pub(super) fn record_writeback_source(
        &mut self,
        source: ReadbackSource,
        address: u32,
        version: u64,
        wb: ResolveWriteback,
    ) -> Result<(), String> {
        let (width, height, info, guest_bytes) = (wb.width, wb.height, wb.info, wb.guest_bytes);
        let (texel_bytes, watched_bytes) = {
            let resolved = match source {
                ReadbackSource::Live(addr) => &self.resolved[&addr],
                ReadbackSource::Parked(key) => &self.parked[&key],
            };
            (texel_bytes(resolved.image.format), resolved.watched_bytes)
        };
        // May be invoked mid-frame from a CPU read-trap while a render pass is open.
        self.end_pass(PassEnd::Resolve);
        let buffer = self.pooled_buffer((width * height * texel_bytes) as u64)?;
        let resolved = match source {
            ReadbackSource::Live(addr) => self.resolved.get_mut(&addr).expect("resolved"),
            ReadbackSource::Parked(key) => self.parked.get_mut(&key).expect("parked"),
        };
        let (image, aspect, target) = (resolved.image.image, resolved.image.aspect, buffer.buffer);
        self.rec.barrier(
            image,
            aspect,
            resolved.layout,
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
        resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

        // Supersede any earlier unflushed copy to the same address.
        let mut index = 0;
        while index < self.writebacks_recorded.len() {
            if self.writebacks_recorded[index].address == address {
                let superseded = self.writebacks_recorded.swap_remove(index);
                self.garbage.buffers.push(superseded.buffer);
            } else {
                index += 1;
            }
        }
        self.writebacks_recorded.push(Writeback {
            buffer,
            address,
            width,
            height,
            version,
            watched_bytes,
            endian: info & 3,
            tiled: info & (1 << 3) == 0,
            texel_bytes,
            guest_bytes,
            swap: info & RESOLVE_SWAP_RED_BLUE != 0,
            format: (info >> 7) & 0x3F,
        });
        Ok(())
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
                self.log.push(format!("resolve readback: {error}"));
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
    /// guest RAM and lifts `PAGE_GPU_READ`. When `learn_cpu_target` is true (CPU read/write trap),
    /// the next whole resolve to each live output can start its readback ahead of the CPU.
    /// When `wait` is false, newly recorded copies are flushed asynchronously without stalling the
    /// GPU thread on in-flight fences; completion polling lifts `PAGE_GPU_READ` once retired.
    pub(super) fn materialize_gpu_range(
        &mut self,
        bus: &mut dyn GpuBus,
        start: u32,
        length: u32,
        learn_cpu_target: bool,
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
                let (s, e) = resolve_span(base, r)?;
                (s < page_end && e > page_start).then_some((r.version, base, source, wb))
            })
            .collect();
        sources.sort_by_key(|&(version, _, _, _)| version);

        let mut need_flush = false;
        let mut wait_flight: Option<u64> = None;
        for (version, base, source, wb) in sources {
            if learn_cpu_target && matches!(source, ReadbackSource::Live(_)) {
                self.cpu_read_targets.insert(base);
            }
            let covers = |w: &Writeback| w.address == base && w.version >= version;
            if self.writebacks_ready.iter().any(covers) {
                continue;
            }
            if self.writebacks_recorded.iter().any(covers) {
                need_flush = true;
                continue;
            }
            if let Some(flight) = self.pending_writeback_flight(covers) {
                wait_flight = Some(wait_flight.map_or(flight, |n| n.max(flight)));
                continue;
            }
            if let Err(error) = self.record_writeback_source(source, base, version, wb) {
                self.log.push(format!("resolve readback record: {error}"));
                continue;
            }
            need_flush = true;
        }

        if !need_flush {
            if self
                .writebacks_recorded
                .iter()
                .any(|w| writeback_overlaps(w, page_start, page_end))
            {
                need_flush = true;
            } else if let Some(flight) =
                self.pending_writeback_flight(|w| writeback_overlaps(w, page_start, page_end))
            {
                wait_flight = Some(wait_flight.map_or(flight, |n| n.max(flight)));
            }
        }

        if wait {
            if need_flush {
                if let Err(error) = self.finish_for("resolve readback") {
                    self.log.push(format!("resolve readback: {error}"));
                }
            } else if let Some(target) = wait_flight {
                self.retire_writeback_flight(target);
            }
            if !self.writebacks_ready.is_empty() {
                self.write_back(bus);
            }
            // Guarantee the faulted pages are never left stuck under `PAGE_GPU_READ`.
            if bus.has_gpu_read(page_start, page_len) {
                bus.unprotect_gpu_read(page_start, page_len);
            }
            return;
        }

        if need_flush {
            if let Err(error) = self.flush() {
                self.log.push(format!("resolve readback flush: {error}"));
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
        } else if bus.has_gpu_read(page_start, page_len) {
            bus.unprotect_gpu_read(page_start, page_len);
        }
    }

    /// Commits all completed resolve write-backs into guest memory and lifts `PAGE_GPU_READ`.
    pub(super) fn write_back_resolves(&mut self, bus: &mut dyn GpuBus) {
        let ready = std::mem::take(&mut self.writebacks_ready);
        if ready.is_empty() {
            return;
        }
        let mut written_ranges = Vec::with_capacity(ready.len());
        for writeback in ready {
            let Some(mapped) = writeback.buffer.mapped else {
                self.context.destroy_buffer(&writeback.buffer);
                continue;
            };
            let (width, height) = (writeback.width, writeback.height);
            let image_size = writeback.texel_bytes as usize;
            // SAFETY: the mapped staging buffer holds width × height texels the GPU finished.
            let texels = unsafe {
                std::slice::from_raw_parts(mapped, (width * height) as usize * image_size)
            };
            let mut memory = std::mem::take(&mut self.source_scratch);
            // The staging image includes unwritten tiles. The page after the
            // last copied tile may already hold unrelated guest objects.
            let end = writeback
                .pack_into(texels, &mut memory)
                .min(writeback.watched_bytes as usize);
            let writeback_range = (
                writeback.address,
                writeback.address.saturating_add(end as u32),
            );
            // Any watched resolve output sharing guest pages with this writeback whose version was
            // still clean before our store is not a CPU overwrite either; refresh its watched
            // version alongside `writeback.address` after the store.
            let clean_overlapping = clean_overlapping_resolves(
                &self.resolve_memory,
                bus,
                writeback.address,
                end as u32,
            );
            if self.resolve_memory.contains_key(&writeback.address)
                && !self.cached_texture_ranges.intersects(writeback_range)
            {
                bus.materialize_gpu_bytes(writeback.address, &memory[..end]);
            } else {
                bus.write_bytes(writeback.address, &memory[..end]);
            }
            self.source_scratch = memory;
            for addr in clean_overlapping {
                if let Some((bytes, version)) = self.resolve_memory.get_mut(&addr) {
                    *version = bus.range_version(addr, *bytes);
                    bus.take_dirty(addr, *bytes);
                }
            }
            if let Some(resolved) = self.resolved.get_mut(&writeback.address) {
                resolved.materialized_version =
                    resolved.materialized_version.max(writeback.version);
            }
            for (&(base, ..), parked) in &mut self.parked {
                if base == writeback.address {
                    parked.materialized_version =
                        parked.materialized_version.max(writeback.version);
                }
            }
            let unprotect_bytes = self
                .resolve_memory
                .get(&writeback.address)
                .map(|&(bytes, _)| bytes)
                .unwrap_or(writeback.watched_bytes)
                .max(writeback.watched_bytes)
                .max(end as u32);
            written_ranges.push((writeback.address, unprotect_bytes));
            self.garbage.buffers.push(writeback.buffer);
        }
        // Order written-back texels before lifting `PAGE_GPU_READ` on weakly ordered hosts.
        std::sync::atomic::fence(Ordering::Release);
        for (address, bytes) in written_ranges {
            self.unprotect_if_clear(bus, address, bytes);
        }
    }
}
