// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Draw dependencies on pending MEMEXPORT records and publication of completed guest writes.
//! A producer's stream descriptors come from its own uploaded constants (eA in
//! `export_records`). After retirement its ranges can no longer block unrelated reads.
//! Consecutive exported elements can share a guest write while retaining GPU record order.

use std::collections::BTreeMap;

use frey_gpu::bus::{physical_address, GpuBus, PHYSICAL_MASK};
use frey_gpu::renderer::Draw;
use frey_gpu::texture;

use crate::geometry_state::{primitive, reg, SOURCE_DMA, TESS_MODE_ADAPTIVE, TESS_MODE_MASK};

use super::export_records::{Export, Exports, Run, RUN_BYTES};
use super::{debug, DrawShaders, DrawStage, DrawStages, PassEnd, VulkanRenderer};

mod streams;
pub(super) use streams::Streams;

/// One submission owns both its readback regions and its possible destinations.
/// A missing map means a producer can write anywhere in physical memory.
pub(super) struct Pending {
    pub submission: u64,
    regions: Vec<(u64, usize)>,
    ranges: Option<BTreeMap<u32, u32>>,
}

/// The slot can be reused before publication. Keep only the exported bytes,
/// with the original draw boundaries so a run never crosses into another draw.
pub(super) struct Ready {
    data: Vec<u8>,
    regions: Vec<(u64, usize)>,
}

impl Ready {
    fn regions(&self) -> impl Iterator<Item = &[u8]> {
        self.regions.iter().map(|&(offset, bytes)| {
            let start = offset as usize;
            &self.data[start..start + bytes]
        })
    }
}

impl Pending {
    fn new(submission: u64) -> Self {
        Self {
            submission,
            regions: Vec::new(),
            ranges: Some(BTreeMap::new()),
        }
    }

    fn record(
        &mut self,
        offset: u64,
        bytes: usize,
        streams: Option<&Streams>,
        constants: &[u32],
        indices: Option<(u32, u32)>,
    ) {
        self.regions.push((offset, bytes));
        if let Some(ranges) = &mut self.ranges {
            if streams
                .and_then(|s| s.add_ranges(constants, indices, ranges))
                .is_none()
            {
                self.ranges = None;
            }
        }
    }

    fn touches(&self, start: u32, bytes: u32) -> bool {
        let Some(ranges) = &self.ranges else {
            return true;
        };
        let start = physical_address(start);
        let end = start.saturating_add(bytes.max(1) - 1);
        // Ranges are merged. Only the one starting last at or before the
        // read's last byte can overlap it. A wrapped read is unclassified.
        end > PHYSICAL_MASK
            || ranges
                .range(..=end)
                .next_back()
                .is_some_and(|(_, &last)| last >= start)
    }

    /// Reuse the region list, rebasing its offsets from the slot to the packed copy.
    pub(super) fn copy_completed<'a>(self, read: impl Fn(u64, usize) -> &'a [u8]) -> Ready {
        let mut regions = self.regions;
        let mut data = Vec::with_capacity(regions.iter().map(|&(_, bytes)| bytes).sum());
        for (offset, bytes) in &mut regions {
            let source = read(*offset, *bytes);
            *offset = data.len() as u64;
            data.extend_from_slice(source);
        }
        Ready { data, regions }
    }

    #[cfg(test)]
    pub(super) fn unknown(submission: u64, offset: u64, bytes: usize) -> Self {
        Self {
            submission,
            regions: vec![(offset, bytes)],
            ranges: None,
        }
    }
}

/// A sequence of adjacent exported elements, kept on the stack.
const BATCH_BYTES: usize = RUN_BYTES;

struct Writes {
    data: [u8; BATCH_BYTES],
    address: u32,
    len: usize,
}

impl Writes {
    fn new() -> Self {
        Self {
            data: [0; BATCH_BYTES],
            address: 0,
            len: 0,
        }
    }

    fn push(
        &mut self,
        address: u32,
        bytes: &[u8],
        mut write: impl FnMut(u32, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        debug_assert!(!bytes.is_empty() && bytes.len() <= BATCH_BYTES);
        // Keep the bus's existing per-record address translation at physical window bounds.
        if !is_canonical(address, bytes.len()) {
            self.flush(&mut write)?;
            return write(address, bytes);
        }
        if self.len != 0
            && (self.address + self.len as u32 != address
                || self.len + bytes.len() > self.data.len())
        {
            self.flush(write)?;
        }
        if self.len == 0 {
            self.address = address;
        }
        self.data[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
        Ok(())
    }

    fn flush(
        &mut self,
        write: impl FnOnce(u32, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.len != 0 {
            write(self.address, &self.data[..self.len])?;
            self.len = 0;
        }
        Ok(())
    }
}

impl VulkanRenderer {
    pub(super) fn record_exports(
        &mut self,
        shaders: &DrawShaders,
        offset: u64,
        bytes: usize,
        indices: Option<(u32, u32)>,
    ) {
        let constants = self.last_constants.as_ref().expect("bound draw constants");
        let (key, block) = if shaders.vertex.export_records != 0 {
            (shaders.vertex.key, &constants.vertex)
        } else {
            (shaders.pixel.key, &constants.pixel)
        };
        let streams = self.shaders[&key]
            .as_ref()
            .ok()
            .and_then(|s| s.export_streams.as_ref());
        if self
            .exports_pending
            .last()
            .is_none_or(|p| p.submission != self.submissions)
        {
            self.exports_pending.push(Pending::new(self.submissions));
        }
        self.exports_pending.last_mut().unwrap().record(
            offset,
            bytes,
            streams,
            &block.data,
            indices,
        );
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
        self.apply_ready_exports(bus)?;
        // An exporting shader can itself fetch previous results. Batch disjoint
        // producers, but publish overlapping inputs before the vertex upload.
        if !self.exports_pending.is_empty() {
            let last = self
                .exports_pending
                .iter()
                .rev()
                .find(|pending| self.reads_exported(bus, draw, vertex, pixel, pending))
                .map(|pending| pending.submission);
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

    /// Send known streams ahead. For unclassified accesses, finish through
    /// the latest producer whose destination cannot be bounded.
    pub(super) fn publish_exports(&mut self, bus: &mut dyn GpuBus) -> Result<(), String> {
        if let Some(pending) = self
            .exports_pending
            .iter()
            .rev()
            .find(|p| p.ranges.is_none())
        {
            self.settle_exports_through(bus, pending.submission)?;
        }
        self.send_exports_ahead()?;
        if !self.exports_pending.is_empty() {
            self.poll();
        }
        self.apply_ready_exports(bus)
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

    /// Only the live submissions matter. Explicit PM4 waits are handled
    /// before the draw and remain independent of stream classification.
    fn reads_exported(
        &self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        vertex: u64,
        pixel: u64,
        pending: &Pending,
    ) -> bool {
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
            let indices = crate::geometry::DmaIndices::from_draw(draw);
            if pending.touches(indices.start, indices.bytes) {
                return true;
            }
        }
        let shader = |key: u64| self.shaders.get(&key).and_then(|s| s.as_ref().ok());
        if let Some(vs) = shader(vertex) {
            if vs
                .vertex_plan
                .reads(r, draw, |start, bytes| pending.touches(start, bytes))
            {
                return true;
            }
        }
        for translated in [shader(vertex), shader(pixel)].into_iter().flatten() {
            for &constant in &translated.interface().textures {
                if texture_reads_exported(r, constant, |start, bytes| pending.touches(start, bytes))
                {
                    return true;
                }
            }
        }
        false
    }

    /// A resolve reads its vertices from RAM and replaces the previous image
    /// at its destination. Both accesses must follow overlapping exports.
    pub(super) fn settle_exports_in(
        &mut self,
        bus: &mut dyn GpuBus,
        (start, end): (u32, u32),
    ) -> Result<(), String> {
        self.settle_exports_at(bus, &[start], end.wrapping_sub(start))
    }

    /// Wait once through the last submission that can write any of these
    /// equally sized ranges. Retired records still precede the guest access.
    pub(super) fn settle_exports_at(
        &mut self,
        bus: &mut dyn GpuBus,
        starts: &[u32],
        bytes: u32,
    ) -> Result<(), String> {
        if let Some(pending) = self
            .exports_pending
            .iter()
            .rev()
            .find(|p| starts.iter().any(|&start| p.touches(start, bytes)))
        {
            self.settle_exports_through(bus, pending.submission)
        } else {
            self.apply_ready_exports(bus)
        }
    }

    /// Publish all pending exports when a test inspects RAM directly.
    #[cfg(test)]
    pub(super) fn settle_exports(&mut self, bus: &mut dyn GpuBus) -> Result<(), String> {
        if let Some(last) = self.exports_pending.last().map(|record| record.submission) {
            self.settle_exports_through(bus, last)
        } else {
            self.apply_ready_exports(bus)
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
        self.apply_ready_exports(bus)
    }

    pub(super) fn apply_ready_exports(&mut self, bus: &mut dyn GpuBus) -> Result<(), String> {
        if self.exports_ready.is_empty() {
            return Ok(());
        }
        let mut writes = Writes::new();
        loop {
            let mut ready = std::mem::take(&mut self.exports_ready);
            for submission in ready.drain(..) {
                for region in submission.regions() {
                    self.apply_memory_exports(bus, region, &mut writes)?;
                }
            }
            writes.flush(|at, data| self.publish_export(bus, at, data))?;
            // Reading an older resolve can retire more submissions. Publish
            // their records next, in queue order, before completing any ticket.
            if self.exports_ready.is_empty() {
                self.exports_ready = ready;
                break;
            }
        }
        Ok(())
    }

    /// Preserve the rest of an older resolve and keep a later readback
    /// from undoing this export. Check once per batch of adjacent records.
    fn publish_export(&mut self, bus: &mut dyn GpuBus, at: u32, data: &[u8]) -> Result<(), String> {
        self.prepare_ram_access(bus, at, data.len() as u32)?;
        bus.write_bytes(at, data);
        Ok(())
    }

    /// Writes a region's memory-export records into memory.
    fn apply_memory_exports(
        &mut self,
        bus: &mut dyn GpuBus,
        region: &[u8],
        writes: &mut Writes,
    ) -> Result<(), String> {
        // Debugging (env FREY_NO_MEMEXPORT): the records are dropped, memory left as it was.
        if debug().no_memexport {
            return Ok(());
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
                Export::InvalidAddress => {
                    self.ignored_note("memory export record with an invalid address skipped");
                    continue;
                }
            };
            let bytes = run.pack(&mut packed);
            let mut write = |at, data: &[u8]| self.publish_export(bus, at, data);
            if is_canonical(run.address, bytes.len()) {
                writes.push(run.address, bytes, write)?;
            } else {
                // The bus translates each element's address at physical window bounds
                for (element, bytes) in bytes.chunks_exact(run.element).enumerate() {
                    let address = run.address.wrapping_add((element * run.element) as u32);
                    writes.push(address, bytes, &mut write)?;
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
        Ok(())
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

fn texture_reads_exported(
    registers: &frey_gpu::registers::Registers,
    constant: u32,
    touches: impl Fn(u32, u32) -> bool,
) -> bool {
    let base = reg::FETCH_CONSTANTS + texture::WORDS as u32 * constant;
    let words = registers.block(base);
    if !texture::fetch_overlaps(&words, touches) {
        return false;
    }
    if env_once!("FREY_LOG_EXPORT_READERS").is_some() {
        let fetch = texture::FetchConstant::decode(&words);
        let (w1, w5) = (words[1] & !0xFFF, words[5] & !0xFFF);
        eprintln!(
            "  texture {constant} {w1:08X} {}x{} mips {w5:08X}",
            fetch.width, fetch.height
        );
    }
    true
}

/// Adds bytes `first..=last` to merged ranges (start → last byte), joining overlapping and
/// adjacent ones (an export's records lie one after another: one range)
fn add_export_range(ranges: &mut BTreeMap<u32, u32>, first: u32, last: u32) {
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
    use crate::shader::{EXPORT_ADDRESS, EXPORT_DATA_FIRST};
    use frey_gpu::registers::Registers;
    use frey_gpu::shader::disasm::Stage;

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
    fn completed_exports_keep_draw_boundaries_and_skip_upload_gaps() {
        let mut slot = [0xcc; 192];
        slot[32..64].fill(1);
        slot[128..].fill(2);
        let mut pending = Pending::unknown(0, 32, 32);
        pending.record(128, 64, None, &[], None);
        let ready = pending.copy_completed(|offset, bytes| {
            let start = offset as usize;
            &slot[start..start + bytes]
        });
        slot.fill(0);
        assert_eq!(ready.data.len(), 96);
        let mut regions = ready.regions();
        assert_eq!(regions.next().unwrap(), &[1; 32]);
        assert_eq!(regions.next().unwrap(), &[2; 64]);
        assert!(regions.next().is_none());
    }

    // EXEC_END with two eA copies from C0 and C1.
    const ADDRESS: u32 = (63 << 26) | (15 << 16) | (1 << 15) | EXPORT_ADDRESS;
    const MAX: u32 = 2 << 24;
    const TWO_STREAMS: [u32; 9] = [
        1 | (2 << 12),
        2 << 12,
        0,
        ADDRESS,
        0,
        MAX,
        ADDRESS,
        0,
        MAX | (1 << 16) | (1 << 8),
    ];

    #[test]
    fn pixel_records_require_a_single_dominating_address() {
        let mut code = TWO_STREAMS;
        assert!(Streams::for_shader(&code, Stage::Pixel).is_none());
        code[6] = (ADDRESS & !0x3f) | EXPORT_DATA_FIRST;
        assert!(Streams::for_shader(&code, Stage::Pixel).is_some());
        code[4] |= 1 << 28;
        assert!(Streams::for_shader(&code, Stage::Pixel).is_none());
        code[4] = 0;
        code.swap(3, 6);
        assert!(Streams::for_shader(&code, Stage::Pixel).is_none());
    }

    #[test]
    fn streams_follow_their_own_indices_and_leave_the_gap_free() {
        const BIAS: u32 = 0x4b00_0000;
        const FORMAT: u32 = BIAS | (super::super::FORMAT_32_32_32_32_FLOAT_EXPORT << 8);
        let streams = Streams::for_shader(&TWO_STREAMS, Stage::Vertex).unwrap();
        let mut constants = [
            0x4000_0000 | (0x1000 >> 2),
            BIAS + 3,
            FORMAT,
            BIAS + 1,
            0x4000_0000 | (0x3000 >> 2),
            BIAS,
            FORMAT,
            BIAS + 2,
        ];
        let mut pending = Pending::new(7);
        pending.record(0, 64, Some(&streams), &constants, None);
        assert!(pending.touches(0x1030, 16));
        assert!(!pending.touches(0x1040, 1));
        assert!(pending.touches(0x2fff, 2));
        assert!(!pending.touches(0x3010, 1));
        constants[4] = 0x4000_0000 | (0x5000 >> 2);
        pending.record(64, 64, Some(&streams), &constants, None);
        assert!(pending.touches(0x3000, 4));
        assert!(pending.touches(0x5000, 4));
        assert!(!pending.touches(0x4000, 4));

        // A single unknown stream overrides all earlier and later bounds.
        constants[4] = 0x4000_0000 | (PHYSICAL_MASK >> 2);
        pending.record(128, 64, Some(&streams), &constants, None);
        assert!(pending.touches(0x4000, 4));
    }

    #[test]
    fn xy_streams_cover_exactly_one_word_at_each_index() {
        use crate::xenos_formats::{FORMAT_16_16, FORMAT_16_16_FLOAT};
        const BIAS: u32 = 0x4b00_0000;
        let streams = Streams::for_shader(&TWO_STREAMS, Stage::Vertex).unwrap();
        let constants = [
            0x4000_0400,
            BIAS + 3,
            BIAS | (FORMAT_16_16 << 8),
            BIAS + 1,
            0x4000_0400,
            BIAS + 5,
            BIAS | (FORMAT_16_16_FLOAT << 8),
            BIAS + 1,
        ];
        let mut pending = Pending::new(0);
        pending.record(0, 64, Some(&streams), &constants, None);
        for first in [0x100c, 0x1014] {
            assert!(!pending.touches(first - 1, 1));
            assert!(pending.touches(first, 1));
            assert!(pending.touches(first + 3, 1));
            assert!(!pending.touches(first + 4, 1));
        }
    }

    #[test]
    fn indexed_export_uses_the_draw_maximum_even_past_the_declared_count() {
        // eA = R0.xxxx * C2.xyxx + C0, followed by eM1.
        let mut code = TWO_STREAMS;
        code[4] = (0x6c << 16) | (0x60 << 8);
        code[5] = (1 << 31) | (11 << 24) | (2 << 8);
        code[6] = (ADDRESS & !0x3f) | (EXPORT_DATA_FIRST + 1);
        let streams = Streams::for_shader(&code, Stage::Vertex).unwrap();
        const BIAS: u32 = 0x4b00_0000;
        const FORMAT: u32 = BIAS | (super::super::FORMAT_32_32_32_32_FLOAT_EXPORT << 8);
        let mut constants = [
            0x4000_0000 | (0x1000 >> 2),
            BIAS + 3,
            FORMAT,
            BIAS + 1,
            0,
            0,
            0,
            0,
            0,
            1f32.to_bits(),
            0,
            0,
        ];
        let record = |constants: &[u32], maximum: Option<u32>| {
            let mut pending = Pending::new(1);
            pending.record(
                0,
                64,
                Some(&streams),
                constants,
                maximum.map(|high| (0, high)),
            );
            pending
        };
        let indexed = record(&constants, Some(7));
        assert!(!indexed.touches(0x102f, 1));
        assert!(indexed.touches(0x1030, 1));
        assert!(indexed.touches(0x10bf, 1)); // (3 + 7 + 1) * 16 + last byte
        assert!(!indexed.touches(0x10c0, 1));
        assert!(record(&constants, None).ranges.is_none());
        assert!(record(&constants, Some(1 << 23)).ranges.is_none());
        let mut nonfinite = constants;
        nonfinite[0] = f32::NAN.to_bits();
        assert!(record(&nonfinite, Some(7)).ranges.is_none());
        constants[8] = 1f32.to_bits();
        assert!(record(&constants, Some(7)).ranges.is_none());

        // A write to R0.x anywhere prevents this proof, even in another clause.
        code[6] = 1 << 16;
        assert!(Streams::for_shader(&code, Stage::Vertex).is_none());
        code[6] = 1 << 20;
        assert!(Streams::for_shader(&code, Stage::Vertex).is_none());
        code[0] |= 1 << 18; // second instruction is a fetch into R0
        code[6] = 0;
        assert!(Streams::for_shader(&code, Stage::Vertex).is_none());
    }

    // R0.y = trunc(vertex * C1.x + C1.y), eA = R0.y * C2.xyxx + C0, eM1.
    const LINEAR: [u32; 15] = [
        1 | (4 << 12),
        2 << 12,
        0,
        (50 << 26) | (2 << 16),
        (0x6c << 16) | (0x6c << 8) | 0xb1,
        (1 << 31) | (11 << 24) | (1 << 8) | 1,
        (12 << 26) | (2 << 20),
        0xb1,
        0xe200_0000,
        ADDRESS,
        (0xb1 << 16) | (0x60 << 8),
        (1 << 31) | (11 << 24) | (2 << 8),
        (ADDRESS & !0x3f) | (EXPORT_DATA_FIRST + 1),
        0,
        MAX,
    ];

    #[test]
    fn trailing_addresses_without_data_leave_the_written_range_intact() {
        // A linear eA/eM1 pair, then two computed eA values without eM.
        let mut code = LINEAR.to_vec();
        code[0] = 1 | (6 << 12);
        let computed = [ADDRESS, 0, 11 << 24]; // MULADD from constants
        code.extend(computed);
        code.extend(computed);
        let streams = Streams::for_shader(&code, Stage::Vertex).unwrap();
        const BIAS: u32 = 0x4b00_0000;
        let constants = [
            0x4000_0400,
            BIAS,
            BIAS | (super::super::FORMAT_32_FLOAT << 8),
            BIAS + 1,
            5f32.to_bits(),
            2f32.to_bits(),
            0,
            0,
            0,
            1f32.to_bits(),
            0,
            0,
        ];
        let mut pending = Pending::new(0);
        pending.record(0, 64, Some(&streams), &constants, Some((7, 9)));
        // Elements 7 * 5 + 2 through 9 * 5 + 2 + 1, inclusive.
        assert!(!pending.touches(0x1000, 37 * 4));
        assert!(pending.touches(0x1000 + 37 * 4, 1));
        assert!(pending.touches(0x1000 + 49 * 4 - 1, 1));
        assert!(!pending.touches(0x1000 + 49 * 4, 1));

        // The same unknown address matters if there is another data write.
        code[18] = (ADDRESS & !0x3f) | EXPORT_DATA_FIRST;
        assert!(Streams::for_shader(&code, Stage::Vertex).is_none());
    }

    #[test]
    fn an_unknown_address_before_a_back_edge_is_not_a_dead_write() {
        let mut code = TWO_STREAMS.to_vec();
        code[0] = 1 | (3 << 12);
        code[6] = (ADDRESS & !0x3f) | EXPORT_DATA_FIRST;
        code.extend([ADDRESS, 0, 11 << 24]);
        assert!(Streams::for_shader(&code, Stage::Vertex).is_some());
        assert!(Streams::for_shader(&code, Stage::Pixel).is_none());
        code[1] = 1 << 12; // EXEC followed by COND_JMP to the first clause.
        code[2] = 11 << 28;
        assert!(Streams::for_shader(&code, Stage::Vertex).is_none());
    }

    #[test]
    fn interleaved_exports_use_both_ends_of_the_actual_index_list() {
        const BIAS: u32 = 0x4b00_0000;
        let streams = Streams::for_shader(&LINEAR, Stage::Vertex).unwrap();
        let record = |scale: f32, offset: f32, indices| {
            let constants = [
                0x4000_0400,
                BIAS + 3,
                BIAS | (super::super::FORMAT_32_32_32_32_FLOAT_EXPORT << 8),
                BIAS + 1,
                scale.to_bits(),
                offset.to_bits(),
                0,
                0,
                0,
                1f32.to_bits(),
                0,
                0,
            ];
            let mut pending = Pending::new(0);
            pending.record(0, 64, Some(&streams), &constants, indices);
            pending
        };
        let list = Some((7, 9));
        let pending = record(5., 2., list);
        // Elements 3 + (7 * 5 + 2) through 3 + (9 * 5 + 2) + 1 inclusive.
        let first = 0x1000 + 40 * 16;
        let end = 0x1000 + 52 * 16;
        assert!(!pending.touches(0x1000, first - 0x1000));
        assert!(pending.touches(first, 1));
        assert!(pending.touches(end - 1, 1));
        assert!(!pending.touches(end, 1));

        for (scale, offset) in [(1.5, 0.), (-1., 0.), (1., -2.), (1., f32::NAN), (1e6, 0.)] {
            assert!(record(scale, offset, list).ranges.is_none());
        }
        assert!(record(5., 2., None).ranges.is_none());
        assert!(record(5., 2., Some((10, 9))).ranges.is_none());
    }

    #[test]
    fn conditional_or_clobbered_indices_are_unbounded() {
        for (word, bit) in [
            (3, 1 << 24), // saturated multiply-add
            (4, 1 << 28), // predicated assignment
            (6, 1 << 25), // saturated truncation
            (6, 1 << 14), // relative scalar destination
            (7, 1 << 28), // predicated truncation
            (0, 1 << 18), // fetch in place of the truncation
        ] {
            let mut code = LINEAR;
            code[word] |= bit;
            assert!(
                Streams::for_shader(&code, Stage::Vertex).is_none(),
                "word {word}, bit {bit:x}"
            );
        }
        // A conditional jump can bypass the first EXEC and land at eA.
        let mut code = vec![
            2,
            11 << 12 | (2 | (2 << 12)) << 16,
            1 << 28,
            4 | (2 << 12),
            2 << 12,
            0,
        ];
        code.extend_from_slice(&LINEAR[3..]);
        assert!(Streams::for_shader(&code, Stage::Vertex).is_none());
        // With a NOP instead, the same producer and eA are on a single path.
        code[1] &= 0xffff_0000;
        assert!(Streams::for_shader(&code, Stage::Vertex).is_some());
    }

    #[test]
    fn relative_or_computed_addresses_have_no_static_bound() {
        let mut indirect = TWO_STREAMS;
        indirect[7] |= 1 << 31;
        assert!(Streams::for_shader(&indirect, Stage::Vertex).is_none());
        let mut dynamic = TWO_STREAMS;
        dynamic[8] = (1 << 31) | (11 << 24) | (2 << 8); // R0 * C2 + C0
        assert!(Streams::for_shader(&dynamic, Stage::Vertex).is_none());
    }

    #[test]
    fn bc_mip_exports_follow_each_aligned_level() {
        const MIPS: u32 = 0x10000;
        let mut registers = Registers::default();
        let words = [
            2 | (4 << 22) | (1 << 31),
            0x100000 | frey_gpu::compressed::FORMAT_DXT1,
            127 | (127 << 13),
            1 << 23,
            7 << 6,
            MIPS | (1 << 9) | (1 << 11),
        ];
        registers.set_run(reg::FETCH_CONSTANTS, &words, false);
        let reads = |address| {
            texture_reads_exported(&registers, 0, |start, bytes| {
                (start..start + bytes).contains(&address)
            })
        };
        let tile = 32 * 32 * 8;
        assert!(reads(MIPS + tile));
        assert!(!reads(MIPS + 2 * tile));
    }

    fn batches(elements: &[(u32, &[u8])]) -> Vec<(u32, Vec<u8>)> {
        let mut result = Vec::new();
        let mut write = |address, bytes: &[u8]| {
            result.push((address, bytes.to_vec()));
            Ok(())
        };
        let mut writes = Writes::new();
        for &(address, bytes) in elements {
            writes.push(address, bytes, &mut write).unwrap();
        }
        writes.flush(write).unwrap();
        result
    }

    #[test]
    fn adjacent_exports_publish_together_and_overlapping_writes_keep_their_order() {
        assert_eq!(
            batches(&[
                (0x100, &[1, 2, 3, 4]),
                (0x104, &[5, 6, 7, 8]),
                (0x104, &[9, 10, 11, 12]),
            ]),
            [
                (0x100, vec![1, 2, 3, 4, 5, 6, 7, 8]),
                (0x104, vec![9, 10, 11, 12]),
            ]
        );
    }

    #[test]
    fn writes_across_the_guest_address_boundary_are_kept_separate() {
        assert_eq!(
            batches(&[
                (0x1fff_fff8, &[1; 4]),
                (0x1fff_fffc, &[2; 8]),
                (0x2000_0004, &[3; 4]),
            ]),
            [
                (0x1fff_fff8, vec![1; 4]),
                (0x1fff_fffc, vec![2; 8]),
                (0x2000_0004, vec![3; 4]),
            ]
        );
    }
}
