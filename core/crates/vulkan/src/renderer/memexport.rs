// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Draw dependencies on pending MEMEXPORT records and publication of completed guest writes.
//! Consecutive exported elements can share a guest write while retaining GPU record order.

use frey_gpu::bus::{physical_address, GpuBus};
use frey_gpu::renderer::Draw;
use frey_gpu::texture::FetchConstant;

use crate::geometry_state::{primitive, reg, SOURCE_DMA, TESS_MODE_ADAPTIVE, TESS_MODE_MASK};

use super::export_records::{Export, Exports, Run, RUN_BYTES};
use super::{debug, DrawStage, DrawStages, PassEnd, VulkanRenderer};

/// A readback region of memory-export records written by one submission.
pub(super) struct Pending {
    pub offset: u64,
    pub bytes: usize,
    pub submission: u64,
}

/// A sequence of adjacent exported elements, kept on the stack.
const BATCH_BYTES: usize = RUN_BYTES;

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
        if !is_canonical(address, bytes.len()) {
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
        // Adaptive patches read their index data as edge tessellation factors: those
        // only choose how finely each patch is cut, so they come from the exports finished so
        // far (the last frame's while this frame's are still on the GPU) instead of a wait.
        // Fable II computes its terrain's factors with exports ~120 draws before the terrain;
        // waiting there cost 29.1 -> 22.8 fps on the phone (~24 ms a frame on the GPU).
        // Debugging (env FREY_EXPORT_WAIT_PATCHES): wait for this frame's factors
        let factors_only = primitive::is_patch(draw.primitive())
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
            for &constant in &vs.interface().vertex_slots {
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
            for &constant in &translated.interface().textures {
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
                let bytes =
                    frey_gpu::texture::memory_bytes(fetch.format, fetch.width, fetch.height);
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

    pub(super) fn apply_ready_exports(&mut self, bus: &mut dyn GpuBus) {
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

    /// Writes a region's memory-export records into memory.
    fn apply_memory_exports(&mut self, bus: &mut dyn GpuBus, region: &[u8], writes: &mut Writes) {
        // Debugging (env FREY_NO_MEMEXPORT): the records are dropped, memory left as it was.
        if debug().no_memexport {
            return;
        }
        // Debugging (env FREY_LOG_MEMEXPORT_RANGES): the memory each batch of records wrote
        let mut ranges = debug().log_memexport_ranges.then(LoggedRanges::default);
        let mut packed = [0; RUN_BYTES];
        for export in Exports::new(region) {
            let run = match export {
                Export::Run(run) => run,
                Export::Capture { vertex, position } => {
                    let draw = self.draws;
                    eprintln!("vs capture draw {draw} vertex {vertex} {position:?}");
                    continue;
                }
                Export::UnknownFormat { format, records } => {
                    for _ in 0..records {
                        self.ignored_note(&format!("memory export format {format}"));
                    }
                    continue;
                }
                Export::NegativeAddress => {
                    self.ignored_note("memory export record with a negative address skipped");
                    continue;
                }
            };
            let bytes = run.pack(&mut packed);
            if is_canonical(run.address, bytes.len()) {
                self.write_export(bus, writes, run.address, bytes);
            } else {
                // The bus translates each element's address at physical window bounds
                for (element, bytes) in bytes.chunks_exact(run.element).enumerate() {
                    let address = run.address.wrapping_add((element * run.element) as u32);
                    self.write_export(bus, writes, address, bytes);
                }
            }
            // Debugging (env FREY_LOG_MEMEXPORT): every run written
            if debug().log_memexport {
                eprintln!(
                    "memexport frame {} {:08X} format {} index {} x{} data {bytes:02X?}",
                    self.frames,
                    run.address,
                    run.format,
                    run.first_index,
                    run.len()
                );
            }
            if let Some(ranges) = &mut ranges {
                ranges.add(&run, bytes.len() as u32);
            }
        }
        if let Some(ranges) = ranges {
            ranges.print(self.frames);
        }
    }

    fn write_export(
        &mut self,
        bus: &mut dyn GpuBus,
        writes: &mut Writes,
        address: u32,
        bytes: &[u8],
    ) {
        writes.push(bus, address, bytes);
        let first = physical_address(address);
        let last = first + bytes.len() as u32 - 1;
        add_export_range(&mut self.export_ranges, first, last);
        self.export_bounds.0 = self.export_bounds.0.min(first);
        self.export_bounds.1 = self.export_bounds.1.max(last);
    }
}

/// FREY_LOG_MEMEXPORT_RANGES: by base and format the lowest and highest address and the records
#[derive(Default)]
struct LoggedRanges(std::collections::BTreeMap<(u32, u32), (u32, u32, usize)>);

impl LoggedRanges {
    fn add(&mut self, run: &Run, bytes: u32) {
        let range = self
            .0
            .entry((run.base, run.format))
            .or_insert((u32::MAX, 0, 0));
        range.0 = range.0.min(run.address);
        range.1 = range.1.max(run.address.saturating_add(bytes));
        range.2 += run.len();
    }

    fn print(self, frame: u64) {
        for ((base, format), (low, high, count)) in self.0 {
            eprintln!(
                "memexport frame {frame} base {base:08X} format {format}: {count} records {low:08X}..{high:08X}"
            );
        }
    }
}

/// Whether every byte's address is already a physical one
fn is_canonical(address: u32, bytes: usize) -> bool {
    address
        .checked_add(bytes as u32 - 1)
        .is_some_and(|last| address == physical_address(address) && last == physical_address(last))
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
