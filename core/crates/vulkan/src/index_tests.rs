// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Index preparation regressions using synthetic packets and memory only. The emitted
//! lists are explicit fixtures for the renderer's existing restart/winding convention;
//! maximum metadata must describe those final lists, after offsets and dropped runs.

use super::*;
use crate::geometry_state::reg;
use crate::guest_data::ENDIAN_8_IN_32;

struct IndexBus {
    registers: frey_gpu::registers::Registers,
    bytes: Vec<u8>,
    lend: bool,
}

impl IndexBus {
    fn new(reset: Option<u32>, offset: u32) -> Self {
        let mut registers = frey_gpu::registers::Registers::default();
        registers.set(reg::VGT_INDX_OFFSET, offset);
        if let Some(reset) = reset {
            registers.set(reg::PA_SU_SC_MODE_CNTL, MULTI_PRIM_IB_ENABLE);
            registers.set(reg::VGT_MULTI_PRIM_IB_RESET_INDEX, reset);
        }
        Self {
            registers,
            bytes: Vec::new(),
            lend: true,
        }
    }
}

impl GpuBus for IndexBus {
    fn read_physical(&mut self, address: u32) -> u32 {
        let mut bytes = [0; 4];
        self.read_bytes(address, &mut bytes);
        u32::from_be_bytes(bytes)
    }

    fn write_physical(&mut self, _: u32, _: u32) {}

    fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
        &mut self.registers
    }

    fn read_bytes(&mut self, address: u32, out: &mut [u8]) {
        let start = address.saturating_sub(0x1000) as usize;
        out.fill(0);
        if let Some(bytes) = self.bytes.get(start..) {
            let count = bytes.len().min(out.len());
            out[..count].copy_from_slice(&bytes[..count]);
        }
    }

    fn physical_bytes(&self, address: u32, length: usize) -> Option<&[u8]> {
        let start = address.checked_sub(0x1000)? as usize;
        self.lend
            .then(|| self.bytes.get(start..start + length))
            .flatten()
    }
}

fn prepare(
    bus: &mut IndexBus,
    primitive: u32,
    source: u32,
    wide: bool,
    count: u32,
    payload: &[u32],
) -> (vk::PrimitiveTopology, Option<u32>, Vec<u32>) {
    let draw = Draw {
        opcode: 0,
        initiator: count << 16 | u32::from(wide) << 11 | source << 6 | primitive,
        payload,
        vertex_shader: &[],
        pixel_shader: &[],
        vertex_hash: 0,
        pixel_hash: 0,
    };
    let (mut scratch, mut indices) = (Vec::new(), Vec::new());
    let (topology, maximum) =
        VulkanRenderer::indices(bus, &draw, &mut scratch, &mut indices).unwrap();
    assert_eq!(
        maximum,
        indices.iter().copied().max(),
        "metadata describes emitted indices"
    );
    (topology, maximum, indices)
}

fn immediate(
    primitive: u32,
    indices: &[u32],
    reset: Option<u32>,
    offset: u32,
) -> (vk::PrimitiveTopology, Option<u32>, Vec<u32>) {
    prepare(
        &mut IndexBus::new(reset, offset),
        primitive,
        SOURCE_IMMEDIATE,
        true,
        indices.len() as u32,
        indices,
    )
}

#[test]
fn restarted_strip_keeps_winding_and_resets_parity_per_run() {
    let (topology, maximum, indices) = immediate(
        primitive::TRIANGLE_STRIP,
        &[1, 3, 2, 5, 4, 99, 8, 10, 9, 11],
        Some(99),
        0,
    );
    assert_eq!(topology, vk::PrimitiveTopology::TRIANGLE_LIST);
    assert_eq!(indices, [1, 3, 2, 2, 3, 5, 2, 5, 4, 8, 10, 9, 9, 10, 11]);
    assert_eq!(maximum, Some(11));
}

#[test]
fn restarted_fans_and_lines_keep_each_run() {
    let (topology, maximum, indices) = immediate(
        primitive::TRIANGLE_FAN,
        &[3, 1, 2, 4, 99, 8, 7, 6],
        Some(99),
        0,
    );
    assert_eq!(topology, vk::PrimitiveTopology::TRIANGLE_LIST);
    assert_eq!(indices, [3, 1, 2, 3, 2, 4, 8, 7, 6]);
    assert_eq!(maximum, Some(8));
    let (topology, maximum, indices) =
        immediate(primitive::LINE_STRIP, &[3, 1, 2, 99, 8, 7], Some(99), 0);
    assert_eq!(topology, vk::PrimitiveTopology::LINE_LIST);
    assert_eq!(indices, [3, 1, 1, 2, 8, 7]);
    assert_eq!(maximum, Some(8));
}

#[test]
fn empty_and_short_runs_do_not_contribute_unused_vertices() {
    for primitive in [primitive::TRIANGLE_STRIP, primitive::TRIANGLE_FAN] {
        let (_, maximum, indices) = immediate(
            primitive,
            &[
                99,
                u32::MAX,
                99,
                99,
                1,
                2,
                3,
                99,
                u32::MAX - 1,
                u32::MAX - 2,
                99,
            ],
            Some(99),
            0,
        );
        assert_eq!(indices, [1, 2, 3]);
        assert_eq!(maximum, Some(3));
        let (_, maximum, indices) = immediate(primitive, &[99, 1, 2, 99, 99], Some(99), 0);
        assert!(indices.is_empty());
        assert_eq!(maximum, None);
    }
    let (_, maximum, indices) = immediate(
        primitive::LINE_STRIP,
        &[u32::MAX, 99, 2, 3, 99, u32::MAX - 1],
        Some(99),
        0,
    );
    assert_eq!(indices, [2, 3]);
    assert_eq!(maximum, Some(3));
}

#[test]
fn offset_wraps_after_raw_reset_detection_and_maximum_uses_final_values() {
    for primitive in [primitive::TRIANGLE_STRIP, primitive::TRIANGLE_FAN] {
        let (_, maximum, indices) =
            immediate(primitive, &[u32::MAX - 1, 5, 1, 7, 9, 10, 11], Some(7), 2);
        assert_eq!(indices, [0, 7, 3, 11, 12, 13]);
        assert_eq!(maximum, Some(13));
        let (_, maximum, indices) = immediate(primitive, &[u32::MAX - 1, 1, 2, 7], Some(7), 1);
        assert_eq!(indices, [u32::MAX, 2, 3]);
        assert_eq!(maximum, Some(u32::MAX));
    }
    let (_, maximum, indices) = immediate(primitive::LINE_STRIP, &[5, 1, 7], Some(7), 2);
    assert_eq!(indices, [7, 3]);
    assert_eq!(maximum, Some(7));
}

#[test]
fn restart_is_only_applied_when_enabled_and_present() {
    let (topology, maximum, indices) = immediate(primitive::TRIANGLE_STRIP, &[1, 99, 2], None, 0);
    assert_eq!(topology, vk::PrimitiveTopology::TRIANGLE_STRIP);
    assert_eq!(indices, [1, 99, 2]);
    assert_eq!(maximum, Some(99));
    let (topology, _, indices) = immediate(primitive::TRIANGLE_FAN, &[1, 2, 3, 4], Some(99), 4);
    assert_eq!(topology, vk::PrimitiveTopology::TRIANGLE_LIST);
    assert_eq!(indices, [5, 6, 7, 5, 7, 8]);
}

#[test]
fn immediate_16_and_32_bit_sources_produce_identical_restart_lists() {
    let mut bus = IndexBus::new(Some(99), 3);
    let narrow = [1 | 2 << 16, 3 | 99 << 16, 4 | 5 << 16, 6 | 0xFFFF << 16];
    let result = prepare(
        &mut bus,
        primitive::TRIANGLE_STRIP,
        SOURCE_IMMEDIATE,
        false,
        7,
        &narrow,
    );
    assert_eq!(
        result,
        immediate(
            primitive::TRIANGLE_STRIP,
            &[1, 2, 3, 99, 4, 5, 6],
            Some(99),
            3
        )
    );
    assert_eq!(result.2, [4, 5, 6, 7, 8, 9]);
}

#[test]
fn dma_endian_and_halfword_alignment_keep_the_existing_index_order() {
    let expected16 = [
        [0x200, 0x300, 0x400],
        [2, 3, 4],
        [1, 4, 3],
        [0x100, 0x400, 0x300],
    ];
    let expected32 = [
        [0x02000100, 0x04000300],
        [0x00020001, 0x00040003],
        [0x00010002, 0x00030004],
        [0x01000200, 0x03000400],
    ];
    for lend in [false, true] {
        for endian in 0..4 {
            let mut bus = IndexBus::new(None, 0);
            bus.bytes = vec![0, 1, 0, 2, 0, 3, 0, 4];
            bus.lend = lend;
            let (_, _, indices) = prepare(
                &mut bus,
                primitive::POINT_LIST,
                SOURCE_DMA,
                false,
                3,
                &[0x1002, endian << 30],
            );
            assert_eq!(indices, expected16[endian as usize]);
            let (_, _, indices) = prepare(
                &mut bus,
                primitive::POINT_LIST,
                SOURCE_DMA,
                true,
                2,
                &[0x1000, endian << 30],
            );
            assert_eq!(indices, expected32[endian as usize]);
        }
        let mut bus = IndexBus::new(Some(99), 3);
        bus.lend = lend;
        bus.bytes = [1u32, 2, 3, 99, 4, 5, 6]
            .into_iter()
            .flat_map(u32::to_be_bytes)
            .collect();
        let (_, maximum, indices) = prepare(
            &mut bus,
            primitive::TRIANGLE_STRIP,
            SOURCE_DMA,
            true,
            7,
            &[0x1000, ENDIAN_8_IN_32 << 30],
        );
        assert_eq!(indices, [4, 5, 6, 7, 8, 9]);
        assert_eq!(maximum, Some(9));
    }
}

#[test]
fn other_topologies_keep_final_list_maximum_including_quad_truncation() {
    let (topology, maximum, indices) = prepare(
        &mut IndexBus::new(None, 5),
        primitive::POINT_LIST,
        SOURCE_AUTO,
        false,
        4,
        &[],
    );
    assert_eq!(topology, vk::PrimitiveTopology::POINT_LIST);
    assert_eq!(indices, [5, 6, 7, 8]);
    assert_eq!(maximum, Some(8));
    let (topology, maximum, indices) =
        immediate(primitive::QUAD_LIST, &[4, 1, 9, 2, u32::MAX], None, 0);
    assert_eq!(topology, vk::PrimitiveTopology::TRIANGLE_LIST);
    assert_eq!(indices, [4, 1, 9, 4, 9, 2]);
    assert_eq!(maximum, Some(9));
    let (topology, maximum, indices) = immediate(primitive::RECTANGLE_LIST, &[3, 1, 2], None, 4);
    assert_eq!(topology, vk::PrimitiveTopology::PATCH_LIST);
    assert_eq!(indices, [7, 5, 6]);
    assert_eq!(maximum, Some(7));
    let (_, maximum, indices) = immediate(primitive::POINT_LIST, &[], None, 0);
    assert!(indices.is_empty());
    assert_eq!(maximum, None);
}

#[test]
fn narrow_dma_matches_paged_reads_without_staging_borrowed_words() {
    let mut bus = IndexBus::new(None, 0);
    bus.bytes = (1..=12).collect();
    for swap in 0..4 {
        for base in [0x1000, 0x1002] {
            for count in 1..=5 {
                let draw = Draw {
                    opcode: 0,
                    initiator: count << 16 | SOURCE_DMA << 6 | primitive::POINT_LIST,
                    payload: &[base, swap << 30],
                    vertex_shader: &[],
                    pixel_shader: &[],
                    vertex_hash: 0,
                    pixel_hash: 0,
                };
                let mut scratch = Vec::new();
                let mut output = Vec::new();
                bus.lend = true;
                crate::geometry::read_indices(&mut bus, &draw, &mut scratch, &mut output).unwrap();
                assert!(scratch.is_empty());
                bus.lend = false;
                let mut staged = Vec::new();
                crate::geometry::read_indices(&mut bus, &draw, &mut scratch, &mut staged).unwrap();
                assert_eq!(output, staged);
                assert_eq!(output.len(), count as usize);
            }
        }
    }
}

#[test]
fn wide_dma_decodes_into_the_reserved_output_without_touching_scratch() {
    for lend in [false, true] {
        let mut bus = IndexBus::new(None, 0);
        bus.lend = lend;
        bus.bytes = vec![0, 0, 0, 11, 0, 0, 0, 13];
        let draw = Draw {
            opcode: 0,
            initiator: 2 << 16 | 1 << 11 | SOURCE_DMA << 6 | primitive::LINE_LIST,
            payload: &[0x1000, ENDIAN_8_IN_32 << 30],
            vertex_shader: &[],
            pixel_shader: &[],
            vertex_hash: 0,
            pixel_hash: 0,
        };
        let mut scratch = vec![99];
        let mut output = Vec::with_capacity(64);
        let allocation = output.as_ptr();
        crate::geometry::read_indices(&mut bus, &draw, &mut scratch, &mut output).unwrap();
        assert_eq!(output, [11, 13]);
        assert_eq!(output.as_ptr(), allocation);
        assert_eq!(scratch, [99]);
    }
}

#[test]
fn highest_emitted_index_cannot_wrap_the_upload_span_to_zero() {
    // An ordinary index plus VGT_INDX_OFFSET can reach u32::MAX without restart.
    let (_, maximum, indices) = immediate(primitive::TRIANGLE_LIST, &[0, 1, 2], None, u32::MAX);
    assert_eq!(indices, [u32::MAX, 0, 1]);
    assert_eq!(vertex_upload_count(maximum), u32::MAX);
    assert_eq!(vertex_upload_count(Some(0)), 1);
    assert_eq!(vertex_upload_count(None), 0);
}
