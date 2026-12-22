// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Reuses geometry bounds across draws while the guest index and position bytes are unchanged.

use ash::vk;
use frey_gpu::bus::{physical_address, GpuBus, PHYSICAL_MASK};
use frey_gpu::fast_hash::FastMap;
use frey_gpu::registers::Registers;
use frey_gpu::renderer::Draw;

use crate::geometry_state::{primitive, reg, MULTI_PRIM_IB_ENABLE, SOURCE_DMA};
use crate::guest_data::copy_swapped_words;

use super::program::{PositionFetch, PositionProgram};
use super::ObjectBounds;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Input {
    fetch: PositionFetch,
    vertex_base: u32,
    vertex_info: u32,
    index_base: u32,
    index_size: u32,
    index_swap: u32,
    index_count: u32,
    index_offset: u32,
    index_reset: Option<u32>,
}

impl Input {
    fn draw(registers: &Registers, draw: &Draw<'_>, fetch: PositionFetch) -> Option<Self> {
        if draw.source_select() != SOURCE_DMA
            || !matches!(
                draw.primitive(),
                primitive::TRIANGLE_LIST | primitive::TRIANGLE_STRIP | primitive::TRIANGLE_FAN
            )
            || draw.count() < 3
        {
            return None;
        }
        let slot = reg::FETCH_CONSTANTS + fetch.constant * 2;
        let first = registers.get(slot);
        if first & 3 != 3 {
            return None;
        }
        let index_size = if draw.index_32() { 4 } else { 2 };
        let index_base = *draw.payload.first()? & !(index_size - 1);
        let index_swap = *draw.payload.get(1)? >> 30;
        let has_restart = draw.primitive() != primitive::TRIANGLE_LIST
            && registers.get(reg::PA_SU_SC_MODE_CNTL) & MULTI_PRIM_IB_ENABLE != 0;
        Some(Self {
            fetch,
            vertex_base: physical_address(first & !3),
            vertex_info: registers.get(slot + 1),
            index_base,
            index_size,
            index_swap,
            index_count: draw.count(),
            index_offset: registers.get(reg::VGT_INDX_OFFSET),
            index_reset: has_restart.then(|| registers.get(reg::VGT_MULTI_PRIM_IB_RESET_INDEX)),
        })
    }

    fn indices(self) -> ByteRange {
        ByteRange {
            start: self.index_base & !3,
            bytes: ((self.index_base & 3) + self.index_size * self.index_count).next_multiple_of(4),
        }
    }

    fn vertex_index(self, raw: u32) -> u32 {
        raw.wrapping_add(self.index_offset)
    }

    fn vertices(self, min_index: u32, max_index: u32) -> Option<ByteRange> {
        // The vertex prologue converts a signed Vulkan VertexIndex to float. Skip indices
        // that cannot be represented exactly before the vertex fetch converts them back.
        if max_index >= 1 << 24 {
            return None;
        }
        let first = min_index
            .checked_mul(self.fetch.stride)?
            .checked_add(self.fetch.offset)?;
        let last = max_index
            .checked_mul(self.fetch.stride)?
            .checked_add(self.fetch.offset + self.fetch.words)?;
        if last > (self.vertex_info >> 2) & 0xff_ffff {
            return None;
        }
        let range = ByteRange {
            start: self.vertex_base.checked_add(first * 4)?,
            bytes: (last - first) * 4,
        };
        // Bound the cold scan and its scratch fallback, even for very sparse index buffers.
        (range.valid() && range.bytes <= 4 << 20).then_some(range)
    }

    fn decode_bounds(self, bytes: &[u8], first: u32, indices: &[u32]) -> Option<ObjectBounds> {
        let mut vertices = bounds_indices(indices).map(|index| {
            let start = ((index - first) * self.fetch.stride * 4) as usize;
            let mut words = [0; 4];
            let end = start + self.fetch.words as usize * 4;
            copy_swapped_words(&bytes[start..end], &mut words, self.vertex_info & 3);
            self.fetch.decode(&words)
        });
        let mut bounds = ObjectBounds::from_vertex(vertices.next()??);
        for vertex in vertices {
            bounds.include(vertex?);
        }
        Some(bounds)
    }
}

/// Shared vertices cannot extend the bounds twice. A slot collision only
/// causes another decode, since we compare the full index before skipping.
fn bounds_indices(indices: &[u32]) -> impl Iterator<Item = u32> + '_ {
    let mut recent = [u32::MAX; 64]; // Input::vertices requires indices below 2^24.
    indices.iter().copied().filter(move |&index| {
        let slot = &mut recent[index as usize % 64];
        std::mem::replace(slot, index) != index
    })
}

#[derive(Clone, Copy)]
struct ByteRange {
    start: u32,
    bytes: u32,
}

impl ByteRange {
    fn valid(self) -> bool {
        u64::from(self.start) + u64::from(self.bytes) <= u64::from(PHYSICAL_MASK) + 1
    }

    fn version(self, bus: &dyn GpuBus) -> Option<u32> {
        bus.tracked_range_version(self.start, self.bytes)
    }
}

#[derive(Clone, Copy)]
struct CachedBounds {
    index_version: u32,
    vertex_range: ByteRange,
    vertex_version: u32,
    bounds: ObjectBounds,
}

/// Bounds are reusable across draws with different shaders, matrices, and EDRAM windows if
/// those shaders read the same positional input. Cache only real write-versioned guest ranges.
#[derive(Default)]
pub(crate) struct Cache {
    programs: FastMap<u64, Option<PositionProgram>>,
    bounds: FastMap<Input, CachedBounds>,
    index_words: Vec<u32>,
    indices: Vec<u32>,
    vertex_bytes: Vec<u8>,
}

impl Cache {
    pub(crate) fn misses(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw<'_>,
        viewport: vk::Viewport,
        snap: [f32; 8],
        x_sign: f32,
        scissor: vk::Rect2D,
    ) -> bool {
        let Some(program) = self.program(draw) else {
            return false;
        };
        let registers = bus.registers();
        let Some(input) = Input::draw(registers, draw, program.fetch) else {
            return false;
        };
        let matrix = program.matrix(registers);
        self.object_bounds(bus, draw, input)
            .and_then(|object| object.project(matrix, viewport, snap, x_sign))
            .is_some_and(|screen| screen.misses(scissor))
    }

    fn program(&mut self, draw: &Draw<'_>) -> Option<PositionProgram> {
        const PROGRAM_LIMIT: usize = 4096;
        if let Some(&program) = self.programs.get(&draw.vertex_hash) {
            return program;
        }
        if self.programs.len() >= PROGRAM_LIMIT {
            self.programs.clear();
        }
        let program = PositionProgram::recognize(draw.vertex_shader);
        self.programs.insert(draw.vertex_hash, program);
        program
    }

    fn object_bounds(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw<'_>,
        input: Input,
    ) -> Option<ObjectBounds> {
        let index_range = input.indices();
        if !index_range.valid() {
            return None;
        }
        let index_version = index_range.version(bus)?;
        if let Some(entry) = self.bounds.get(&input) {
            if entry.index_version == index_version
                && entry.vertex_range.version(bus) == Some(entry.vertex_version)
            {
                return Some(entry.bounds);
            }
        }
        let index_version = index_range.version(bus)?;
        crate::geometry::read_indices(bus, draw, &mut self.index_words, &mut self.indices).ok()?;
        self.indices.retain(|&i| Some(i) != input.index_reset);
        self.indices
            .iter_mut()
            .for_each(|i| *i = input.vertex_index(*i));
        let (first, last) = self
            .indices
            .iter()
            .fold((u32::MAX, 0), |(low, high), &i| (low.min(i), high.max(i)));
        if self.indices.is_empty() {
            return None;
        }
        let vertex_range = input.vertices(first, last)?;
        let vertex_version = vertex_range.version(bus)?;
        let bytes = match bus.read_physical_bytes(vertex_range.start, vertex_range.bytes as usize) {
            Some(bytes) => bytes,
            None => {
                self.vertex_bytes.resize(vertex_range.bytes as usize, 0);
                bus.read_bytes(vertex_range.start, &mut self.vertex_bytes);
                &self.vertex_bytes
            }
        };
        let bounds = input.decode_bounds(bytes, first, &self.indices)?;
        if vertex_range.version(bus) != Some(vertex_version)
            || index_range.version(bus) != Some(index_version)
        {
            return None;
        }
        const BOUNDS_LIMIT: usize = 16_384;
        if self.bounds.len() >= BOUNDS_LIMIT {
            self.bounds.clear();
        }
        self.bounds.insert(
            input,
            CachedBounds {
                index_version,
                vertex_range,
                vertex_version,
                bounds,
            },
        );
        Some(bounds)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn shared_vertices_are_skipped_but_colliding_indices_are_kept() {
        let indices = [1, 2, 3, 3, 2, 4, 65, 1, 65];
        let kept = super::bounds_indices(&indices).collect::<Vec<_>>();
        assert_eq!(kept, [1, 2, 3, 4, 65, 1, 65]);
    }
}
