// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Draws that only move guest memory (`crate::memory_copy`), made as a copy on the GPU thread.
//!
//! Everything recorded before such a draw has taken its vertices, indices and textures from
//! memory already. Earlier exports to either range must reach memory first so that the copy
//! reads the latest source and is the last writer of its destination.

use std::time::{Duration, Instant};

use frey_gpu::bus::GpuBus;
use frey_gpu::fast_hash::FastMap;
use frey_gpu::renderer::Draw;

use crate::geometry_state::{primitive, reg, SOURCE_AUTO};
use crate::memory_copy::{MemoryCopy, Mover};

use super::VulkanRenderer;

/// Bytes copied at a time: two such buffers stay in a core's second level cache
const CHUNK_BYTES: usize = 64 << 10;

#[derive(Default)]
pub(super) struct DrawCopies {
    /// Vertex shaders of point lists by hash; None: never a copy
    movers: FastMap<u64, Option<Mover>>,
    chunk: Vec<u8>,
    draws: u64,
    bytes: u64,
    time: Duration,
}

impl DrawCopies {
    fn of_draw(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Option<MemoryCopy> {
        let mover = self
            .movers
            .entry(draw.vertex_hash)
            .or_insert_with(|| Mover::new(draw.vertex_shader))
            .as_ref()?;
        let registers = bus.registers();
        let first = registers.get(reg::VGT_INDX_OFFSET);
        mover.copy(first, draw.count(), &|register| registers.get(register))
    }

    fn perform(&mut self, bus: &mut dyn GpuBus, copy: MemoryCopy) {
        let started = Instant::now();
        self.draws += 1;
        self.bytes += u64::from(copy.bytes);
        if !bus.try_copy_bytes(copy.source, copy.destination, copy.bytes) {
            self.copy_in_chunks(bus, copy);
        }
        self.time += started.elapsed();
    }

    fn copy_in_chunks(&mut self, bus: &mut dyn GpuBus, copy: MemoryCopy) {
        self.chunk.resize(CHUNK_BYTES, 0);
        let mut chunk = |at: usize| {
            let bytes = &mut self.chunk[..CHUNK_BYTES.min(copy.bytes as usize - at)];
            bus.read_bytes(copy.source + at as u32, bytes);
            bus.write_bytes(copy.destination + at as u32, bytes);
        };
        // The places may overlap: no chunk is written over before it was read
        let starts = (0..copy.bytes as usize).step_by(CHUNK_BYTES);
        if copy.destination <= copy.source {
            starts.for_each(&mut chunk);
        } else {
            starts.rev().for_each(&mut chunk);
        }
    }

    pub(super) fn report(&self) -> String {
        format!(
            "\n  draws made as memory copies: {}, {} MiB in {:.1} ms",
            self.draws,
            self.bytes >> 20,
            self.time.as_secs_f64() * 1e3
        )
    }
}

impl VulkanRenderer {
    /// Makes the draw as a memory copy when that is all it does; false: draw it.
    pub(super) fn copy_instead_of_draw(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
    ) -> Result<bool, String> {
        let point_list =
            draw.primitive() == primitive::POINT_LIST && draw.source_select() == SOURCE_AUTO;
        // Debugging (env FREY_NO_DRAW_COPIES): such draws go through memory export records
        if !point_list || env_once!("FREY_NO_DRAW_COPIES").is_some() {
            return Ok(false);
        }
        let Some(copy) = self.draw_copies.of_draw(bus, draw) else {
            return Ok(false);
        };
        self.perform_draw_copy(bus, copy)?;
        Ok(true)
    }

    /// Both ranges must be resident in RAM before the copy. A deferred
    /// resolve at the destination could otherwise overwrite the new bytes.
    pub(super) fn perform_draw_copy(
        &mut self,
        bus: &mut dyn GpuBus,
        copy: MemoryCopy,
    ) -> Result<(), String> {
        let starts = [copy.source, copy.destination];
        self.settle_exports_at(bus, &starts, copy.bytes)?;
        for start in starts {
            self.prepare_ram_access(bus, start, copy.bytes)?;
        }
        let texture = self.prepare_texture_move(bus, copy);
        self.draw_copies.perform(bus, copy);
        if let Some(moved) = texture {
            self.finish_texture_move(bus, moved);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{coverage_tests, memexport, texture_gain_tests::export_to};
    use super::*;
    use frey_gpu::registers::Registers;

    struct Memory {
        bytes: Vec<u8>,
        registers: Registers,
    }

    impl GpuBus for Memory {
        fn read_physical(&mut self, at: u32) -> u32 {
            let at = at as usize;
            u32::from_be_bytes(self.bytes[at..at + 4].try_into().unwrap())
        }
        fn write_physical(&mut self, at: u32, value: u32) {
            let at = at as usize;
            self.bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
        }
        fn registers(&mut self) -> &mut Registers {
            &mut self.registers
        }
    }

    const COPY: MemoryCopy = MemoryCopy {
        source: 0x6000,
        destination: 0x6020,
        bytes: 16,
    };
    const GAP: u32 = COPY.source + COPY.bytes;

    fn fixture() -> (VulkanRenderer, Memory) {
        let mut setup = coverage_tests::rectangle_bus(32, 16);
        let mut bytes = vec![0; 0x8000];
        setup.read_bytes(0x1000, &mut bytes[0x1000..0x1018]);
        (
            VulkanRenderer::new().unwrap(),
            Memory {
                bytes,
                registers: setup.registers,
            },
        )
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn a_copy_skips_an_export_in_the_gap_but_publishes_retired_records() {
        let (mut renderer, mut bus) = fixture();
        bus.write_physical(COPY.source, 42);
        export_to(&mut renderer, &mut bus, GAP, [1.0; 4]);
        let before = renderer.submissions;
        renderer.perform_draw_copy(&mut bus, COPY).unwrap();
        assert_eq!(renderer.submissions, before);
        assert!(!renderer.exports_pending.is_empty());
        assert_eq!(bus.read_physical(COPY.destination), 42);
        assert_eq!(bus.read_physical(GAP), 0);

        // The fence has retired, but no one has applied its records to RAM yet.
        renderer.finish().unwrap();
        assert!(renderer.exports_pending.is_empty());
        assert!(!renderer.exports_ready.is_empty());
        let next = MemoryCopy {
            source: GAP,
            ..COPY
        };
        renderer.perform_draw_copy(&mut bus, next).unwrap();
        assert_eq!(
            bus.read_physical(COPY.destination),
            1f32.to_bits().swap_bytes()
        );
        assert!(renderer.exports_ready.is_empty());
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn a_copy_waits_for_the_last_writer_of_either_range() {
        let (mut renderer, mut bus) = fixture();
        // The first export overlaps only the last word read by the copy.
        let last = COPY.bytes - 4;
        export_to(&mut renderer, &mut bus, COPY.source + last, [0.25; 4]);
        renderer.perform_draw_copy(&mut bus, COPY).unwrap();
        assert_eq!(
            bus.read_physical(COPY.destination + last),
            0.25f32.to_bits().swap_bytes()
        );

        export_to(&mut renderer, &mut bus, COPY.source + last, [0.75; 4]);
        renderer.flush().unwrap();
        // This export must not be published over the copy afterwards.
        export_to(&mut renderer, &mut bus, COPY.destination, [0.5; 4]);
        renderer.perform_draw_copy(&mut bus, COPY).unwrap();
        assert!(renderer.exports_pending.is_empty());
        assert!(renderer.exports_ready.is_empty());
        assert_eq!(bus.read_physical(COPY.destination), 0);
        assert_eq!(
            bus.read_physical(COPY.destination + last),
            0.75f32.to_bits().swap_bytes()
        );
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn a_copy_waits_for_an_unclassified_export() {
        let (mut renderer, mut bus) = fixture();
        let bytes = [0; crate::shader::MEMEXPORT_RECORD_WORDS as usize * 4];
        let offset = renderer.upload(&bytes).unwrap();
        renderer.exports_pending.push(memexport::Pending::unknown(
            renderer.submissions,
            offset,
            bytes.len(),
        ));
        renderer.perform_draw_copy(&mut bus, COPY).unwrap();
        assert!(renderer.exports_pending.is_empty());
        assert!(renderer.exports_ready.is_empty());
    }

    #[test]
    fn overlapping_places_keep_the_source_in_both_directions() {
        let bytes = 3 * CHUNK_BYTES + 64;
        let low = 0x1000;
        for distance in [64, CHUNK_BYTES - 64, CHUNK_BYTES + 64] {
            for down in [true, false] {
                let (source, destination) = if down {
                    (low + distance, low)
                } else {
                    (low, low + distance)
                };
                let before: Vec<u8> = (0..low + distance + bytes + 64)
                    .map(|at| (at * 7 + (at >> 8) * 13) as u8)
                    .collect();
                let mut expected = before.clone();
                expected.copy_within(source..source + bytes, destination);
                let mut memory = Memory {
                    bytes: before,
                    registers: Registers::default(),
                };
                let copy = MemoryCopy {
                    source: source as u32,
                    destination: destination as u32,
                    bytes: bytes as u32,
                };
                DrawCopies::default().perform(&mut memory, copy);
                assert!(memory.bytes == expected, "distance {distance} down {down}");
            }
        }
    }
}
