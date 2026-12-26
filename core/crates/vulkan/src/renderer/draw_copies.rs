// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Draws that only move guest memory (`crate::memory_copy`), made as a copy on the GPU thread.
//!
//! Everything recorded before such a draw has taken its vertices, indices and textures from
//! memory already, and exports still on the GPU are put into memory first, so the copy sees and
//! leaves memory as the draw would in its place.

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
        self.settle_exports(bus)?;
        for start in [copy.source, copy.destination] {
            if bus.has_gpu_read(start, copy.bytes) {
                self.materialize_gpu_range(bus, start, copy.bytes, true);
            }
        }
        let texture = self.prepare_texture_move(bus, copy);
        self.draw_copies.perform(bus, copy);
        if let Some(moved) = texture {
            self.finish_texture_move(bus, moved);
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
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
