// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Draw dependencies on pending MEMEXPORT records and publication of completed guest writes.
//! Consecutive exported elements can share a guest write while retaining GPU record order.

use frey_gpu::bus::{physical_address, GpuBus};
use frey_gpu::renderer::Draw;
use frey_gpu::texture::FetchConstant;

use crate::geometry_state::{primitive, reg, SOURCE_DMA, TESS_MODE_ADAPTIVE, TESS_MODE_MASK};
use crate::shader;

use super::{debug, memory_export_words, DrawStage, DrawStages, PassEnd, VulkanRenderer};

/// A readback region of memory-export records written by one submission.
pub(super) struct Pending {
    pub offset: u64,
    pub bytes: usize,
    pub submission: u64,
}

/// A sequence of adjacent exported elements, kept on the stack.
const BATCH_BYTES: usize = 1024;

pub(super) struct Writes {
    data: [u8; BATCH_BYTES],
    address: u32,
    len: usize,
}

impl Writes {
    pub(super) fn new() -> Self {
        Self {
            data: [0; BATCH_BYTES],
            address: 0,
            len: 0,
        }
    }

    pub(super) fn push(&mut self, bus: &mut dyn GpuBus, address: u32, bytes: &[u8]) {
        debug_assert!(!bytes.is_empty() && bytes.len() <= BATCH_BYTES);
        // Keep the bus's existing per-record address translation at physical window bounds.
        let canonical = address
            .checked_add(bytes.len() as u32 - 1)
            .is_some_and(|last| {
                address == physical_address(address) && last == physical_address(last)
            });
        if !canonical {
            self.flush(bus);
            bus.write_bytes(address, bytes);
            return;
        }
        if self.len != 0
            && (self.address + self.len as u32 != address
                || self.len + bytes.len() > self.data.len())
        {
            self.flush(bus);
        }
        if self.len == 0 {
            self.address = address;
        }
        self.data[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
    }

    pub(super) fn finish(mut self, bus: &mut dyn GpuBus) {
        self.flush(bus);
    }

    fn flush(&mut self, bus: &mut dyn GpuBus) {
        if self.len != 0 {
            bus.write_bytes(self.address, &self.data[..self.len]);
            self.len = 0;
        }
    }
}

impl VulkanRenderer {
    /// Memory-export records one vertex or pixel of shader `key` writes: 0 when it exports none.
    pub(super) fn exported_records(&self, key: u64) -> u32 {
        match &self.shaders[&key] {
            Ok(shader) if shader.translated.memexport => shader.translated.memexport_records,
            _ => 0,
        }
    }

    /// Makes earlier exports visible before reading guest inputs for this draw.
    pub(super) fn synchronize_draw_exports(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        (vertex, pixel): (u64, u64),
        exporting: bool,
        stages: &mut DrawStages,
    ) -> Result<(), String> {
        self.apply_ready_exports(bus);
        if !self.exports_pending.is_empty() {
            let last = if !exporting && self.reads_exported(bus, draw, vertex, pixel) {
                self.exports_pending.last().map(|record| record.submission)
            } else {
                None
            };
            stages.mark(DrawStage::ExportOverlap);
            if let Some(last) = last {
                self.settle_exports_through(bus, last)?;
                stages.mark(DrawStage::ExportWait);
            } else if !exporting {
                self.export_waits_skipped += 1;
                self.send_exports_ahead()?;
                stages.mark(DrawStage::ExportsSentAhead);
            }
        }
        if exporting && self.exports_pending.is_empty() && self.draws > self.draws_at_submit {
            // Separate earlier passes so the export submission can complete sooner.
            self.flush()?;
        }
        stages.mark(DrawStage::ExportsApplied);
        Ok(())
    }

    /// At idle and frame end, deliver already-completed records without waiting
    /// once the renderer has observed the title's export destinations.
    pub(super) fn publish_exports(&mut self, bus: &mut dyn GpuBus) -> Result<(), String> {
        if !self.exports_pending.is_empty() && self.export_ranges.is_empty() {
            return self.settle_exports(bus);
        }
        self.send_exports_ahead()?;
        if !self.exports_pending.is_empty() {
            self.poll();
        }
        self.apply_ready_exports(bus);
        Ok(())
    }

    /// If any export submission is already in flight, let it make progress before
    /// closing another command buffer just to send later records.
    pub(super) fn send_exports_ahead(&mut self) -> Result<(), String> {
        if self
            .exports_pending
            .first()
            .is_some_and(|record| record.submission == self.submissions)
        {
            self.submit_export_slot()?;
        }
        Ok(())
    }

    fn submit_export_slot(&mut self) -> Result<(), String> {
        self.end_pass(PassEnd::MemoryExports);
        self.flush()
    }

    /// Whether the draw may read memory exports wrote: its index buffer, vertex buffers and
    /// textures against `export_ranges`. True while no export was seen written (nothing known)
    fn reads_exported(&self, bus: &mut dyn GpuBus, draw: &Draw, vertex: u64, pixel: u64) -> bool {
        if self.export_ranges.is_empty() {
            return true;
        }
        let (export_min, export_max) = self.export_bounds;
        let ranges = &self.export_ranges;
        // The exported range starting last at or before the read's last byte reaches into it
        let touches = |start: u32, bytes: u32| {
            let start = frey_gpu::bus::physical_address(start);
            let end = start.saturating_add(bytes.max(1) - 1);
            if end < export_min || start > export_max {
                return false;
            }
            ranges
                .range(..=end)
                .next_back()
                .is_some_and(|(_, &last)| last >= start)
        };
        let r = bus.registers();
        // Adaptive quad patches read their index data as edge tessellation factors: those
        // only choose how finely each patch is cut, so they come from the exports finished so
        // far (the last frame's while this frame's are still on the GPU) instead of a wait.
        // Fable II computes its terrain's factors with exports ~120 draws before the terrain;
        // waiting there cost 29.1 -> 22.8 fps on the phone (~24 ms a frame on the GPU).
        // Debugging (env FREY_EXPORT_WAIT_PATCHES): wait for this frame's factors
        let factors_only = draw.primitive() == primitive::QUAD_PATCH
            && r.get(reg::VGT_HOS_CNTL) & TESS_MODE_MASK == TESS_MODE_ADAPTIVE
            && env_once!("FREY_EXPORT_WAIT_PATCHES").is_none();
        if draw.source_select() == SOURCE_DMA && !factors_only {
            let size = if draw.index_32() { 4 } else { 2 };
            if touches(
                draw.payload.first().copied().unwrap_or(0),
                draw.count() * size,
            ) {
                return true;
            }
        }
        let shader = |key: u64| self.shaders.get(&key).and_then(|s| s.as_ref().ok());
        if let Some(vs) = shader(vertex) {
            for &constant in &vs.translated.vertex_slots {
                let base = reg::FETCH_CONSTANTS + 2 * constant;
                let (address, size) = (r.get(base) & !3, (r.get(base + 1) >> 2) & 0xFF_FFFF);
                if touches(address, size * 4) {
                    if env_once!("FREY_LOG_EXPORT_READERS").is_some() {
                        eprintln!("  vertex fetch {constant} {address:08X} {} words", size);
                    }
                    return true;
                }
            }
        }
        for translated in [shader(vertex), shader(pixel)].into_iter().flatten() {
            for &constant in &translated.translated.textures {
                let base = reg::FETCH_CONSTANTS + 6 * constant;
                let w1 = r.get(base + 1) & 0xFFFF_F000;
                let w5 = r.get(base + 5) & 0xFFFF_F000;
                let addr1 = frey_gpu::bus::physical_address(w1);
                let addr5 = if w5 != 0 {
                    frey_gpu::bus::physical_address(w5)
                } else {
                    u32::MAX
                };
                if addr1 > export_max && addr5 > export_max {
                    continue;
                }
                let words: [u32; 6] = std::array::from_fn(|i| r.get(base + i as u32));
                let fetch = FetchConstant::decode(&words);
                let bytes = texture_memory_bytes(fetch.format, fetch.width, fetch.height);
                if touches(w1, bytes) || (w5 != 0 && touches(w5, bytes)) {
                    if env_once!("FREY_LOG_EXPORT_READERS").is_some() {
                        eprintln!(
                            "  texture {constant} {w1:08X} {}x{} mips {w5:08X}",
                            fetch.width, fetch.height
                        );
                    }
                    return true;
                }
            }
        }
        false
    }

    /// Publish all pending exports before an unclassified access.
    pub(super) fn settle_exports(&mut self, bus: &mut dyn GpuBus) -> Result<(), String> {
        if let Some(last) = self.exports_pending.last().map(|record| record.submission) {
            self.settle_exports_through(bus, last)
        } else {
            self.apply_ready_exports(bus);
            Ok(())
        }
    }

    pub(super) fn settle_exports_through(
        &mut self,
        bus: &mut dyn GpuBus,
        submission: u64,
    ) -> Result<(), String> {
        if submission == self.submissions {
            self.submit_export_slot()?;
        }
        self.poll();
        if self
            .exports_pending
            .first()
            .is_some_and(|record| record.submission <= submission)
        {
            self.export_waits += 1;
            let before = std::mem::replace(&mut self.wait_reason, "memory exports");
            let result = (|| {
                while self
                    .in_flight
                    .front()
                    .is_some_and(|flight| flight.number <= submission)
                {
                    self.retire_oldest()?;
                }
                Ok::<(), String>(())
            })();
            self.wait_reason = before;
            result?;
        }
        self.apply_ready_exports(bus);
        Ok(())
    }

    fn apply_ready_exports(&mut self, bus: &mut dyn GpuBus) {
        if self.exports_ready.is_empty() {
            return;
        }
        let mut writes = Writes::new();
        let mut ready = std::mem::take(&mut self.exports_ready);
        for region in ready.drain(..) {
            self.apply_memory_exports(bus, &region, &mut writes);
        }
        self.exports_ready = ready;
        writes.finish(bus);
    }

    /// Writes memory-export records (`shader::MEMEXPORT_SLOT`) into memory. eA as a stream
    /// constant (Fable II's C8): x the dword address (bits 0-29), y 2^23 + the element index (a float, the
    /// index added to it), z 2^23 + bits: endian swap 0-1, format 8-13; w 2^23 + the count
    /// (not used; the record holds n of eMn there). eMn's data is element index + n, in that
    /// format.
    fn apply_memory_exports(&mut self, bus: &mut dyn GpuBus, region: &[u8], writes: &mut Writes) {
        // Debugging (env FREY_NO_MEMEXPORT): the records are dropped, memory left as it was.
        if debug().no_memexport {
            return;
        }
        const TWO_23: f32 = 8_388_608.0;
        // Debugging (env FREY_LOG_MEMEXPORT_RANGES): the memory each batch of records wrote
        let debug_ranges = debug().log_memexport_ranges;
        let mut ranges: std::collections::BTreeMap<(u32, u32), (u32, u32, u32)> =
            Default::default();
        let word = |at: usize| u32::from_le_bytes(region[at..at + 4].try_into().unwrap());
        let record_bytes = shader::MEMEXPORT_RECORD_WORDS as usize * 4;
        for record in (0..region.len() / record_bytes).map(|r| r * record_bytes) {
            let (ea_x, ea_y, ea_z) = (word(record), word(record + 4), word(record + 8));
            // Debugging (env FREY_VS_CAPTURE): records of positions, printed
            if ea_x == shader::VS_CAPTURE_MARKER {
                let data: [f32; 4] =
                    std::array::from_fn(|k| f32::from_bits(word(record + 16 + 4 * k)));
                eprintln!(
                    "vs capture draw {} vertex {} {data:?}",
                    self.draws,
                    f32::from_bits(ea_y)
                );
                continue;
            }
            if ea_x == 0 {
                continue;
            }
            let data: [u32; 4] = std::array::from_fn(|k| word(record + 16 + 4 * k));
            // eMn writes element n after eA's index (n in the record's fourth word: Gears of
            // War 3 copies four 8-byte elements with eM0-eM3 after one eA; all at the index,
            // three of every four were lost)
            let index =
                (f32::from_bits(ea_y) - TWO_23).round() as i64 + i64::from(word(record + 12));
            let info = (f32::from_bits(ea_z) - TWO_23) as u32;
            let (endian, format) = (info & 3, (info >> 8) & 0x3F);
            let Some((packed, count)) = memory_export_words(data, format, info) else {
                self.ignored_note(&format!("memory export format {format}"));
                continue;
            };
            let words = &packed[..count];
            let element = words.len() as i64 * 4;
            // x: the base in dwords (bits 0-29) under 01 in the top bits (Fable II's
            // 0x41450810; taken as a byte address it overwrote CPU data)
            let base = (ea_x & 0x3FFF_FFFF) << 2;
            let address = frey_gpu::bus::physical_address(base) as i64 + index * element;
            if index < 0 || address < 0 {
                self.ignored_note("memory export record with a negative address skipped");
                continue;
            }
            let mut storage = [0u8; 16];
            let bytes = &mut storage[..count * 4];
            for (chunk, word) in bytes.chunks_exact_mut(4).zip(words) {
                chunk.copy_from_slice(&word.to_le_bytes());
            }
            frey_gpu::compressed::swap_endian(bytes, endian);
            writes.push(bus, address as u32, bytes);
            let first = frey_gpu::bus::physical_address(address as u32);
            let last = first + bytes.len() as u32 - 1;
            add_export_range(&mut self.export_ranges, first, last);
            self.export_bounds.0 = self.export_bounds.0.min(first);
            self.export_bounds.1 = self.export_bounds.1.max(last);
            // Debugging (env FREY_LOG_MEMEXPORT): every record written
            if debug().log_memexport {
                eprintln!(
                    "memexport frame {} {address:08X} format {format} index {index} data {:08X?}",
                    self.frames, words
                );
            }
            if debug_ranges {
                let range = ranges.entry((base, format)).or_insert((u32::MAX, 0, 0));
                range.0 = range.0.min(address as u32);
                range.1 = range.1.max(address as u32 + bytes.len() as u32);
                range.2 += 1;
            }
        }
        for ((base, format), (low, high, count)) in ranges {
            eprintln!(
                "memexport frame {} base {base:08X} format {format}: {count} records {low:08X}..{high:08X}",
                self.frames
            );
        }
    }
}

/// Adds bytes `first..=last` to merged ranges (start → last byte), joining overlapping and
/// adjacent ones (an export's records lie one after another: one range)
fn add_export_range(ranges: &mut std::collections::BTreeMap<u32, u32>, first: u32, last: u32) {
    let (mut start, mut end) = (first, last);
    if let Some((&before, &before_last)) = ranges.range(..=start).next_back() {
        if before_last >= end {
            return;
        }
        if before_last.saturating_add(1) >= start {
            start = before;
            end = end.max(before_last);
            ranges.remove(&before);
        }
    }
    while let Some((&next, &next_last)) = ranges.range(start..).next() {
        if next > end.saturating_add(1) {
            break;
        }
        end = end.max(next_last);
        ranges.remove(&next);
    }
    ranges.insert(start, end);
}

/// Memory a 2D texture of fetch `format` takes, tiled (base level; over-counting only makes
/// `reads_exported` wait more): 4×4 blocks of a compressed format, else its texel size
fn texture_memory_bytes(format: u32, width: u32, height: u32) -> u32 {
    if let Some(block) = frey_gpu::compressed::block_bytes(format) {
        return frey_gpu::tiling::tiled_size(width.div_ceil(4), height.div_ceil(4), block);
    }
    // Xenos texture formats by size: 32:32:32:32 (float), 32:32:32 float, the 64-bit
    // 16:16:16:16 and 32:32 kinds, the 16-bit and 8-bit ones; others 32-bit
    let texel = match format {
        35 | 38 => 16,
        57 => 12,
        26 | 29 | 32 | 34 | 37 => 8,
        3 | 4 | 5 | 10 | 15 | 24 | 27 | 30 => 2,
        2 | 8 | 9 => 1,
        _ => 4,
    };
    frey_gpu::tiling::tiled_size(width, height, texel)
}

#[cfg(test)]
pub(in crate::renderer) mod tests {
    use super::*;
    use frey_gpu::registers::Registers;

    #[derive(Default)]
    pub(in crate::renderer) struct Bus {
        pub writes: Vec<(u32, Vec<u8>)>,
        registers: Registers,
    }

    impl GpuBus for Bus {
        fn read_physical(&mut self, _: u32) -> u32 {
            0
        }
        fn write_physical(&mut self, _: u32, _: u32) {}
        fn registers(&mut self) -> &mut Registers {
            &mut self.registers
        }
        fn write_bytes(&mut self, address: u32, bytes: &[u8]) {
            self.writes.push((address, bytes.to_vec()));
        }
    }

    #[test]
    fn adjacent_exports_publish_together_and_overlapping_writes_keep_their_order() {
        let mut bus = Bus::default();
        let mut writes = Writes::new();
        writes.push(&mut bus, 0x100, &[1, 2, 3, 4]);
        writes.push(&mut bus, 0x104, &[5, 6, 7, 8]);
        writes.push(&mut bus, 0x104, &[9, 10, 11, 12]);
        writes.finish(&mut bus);
        assert_eq!(
            bus.writes,
            [
                (0x100, vec![1, 2, 3, 4, 5, 6, 7, 8]),
                (0x104, vec![9, 10, 11, 12]),
            ]
        );
    }

    #[test]
    fn writes_across_the_guest_address_boundary_are_kept_separate() {
        let mut bus = Bus::default();
        let mut writes = Writes::new();
        writes.push(&mut bus, 0x1fff_fff8, &[1; 4]);
        writes.push(&mut bus, 0x1fff_fffc, &[2; 8]);
        writes.push(&mut bus, 0x2000_0004, &[3; 4]);
        writes.finish(&mut bus);
        assert_eq!(
            bus.writes,
            [
                (0x1fff_fff8, vec![1; 4]),
                (0x1fff_fffc, vec![2; 8]),
                (0x2000_0004, vec![3; 4]),
            ]
        );
    }
}
