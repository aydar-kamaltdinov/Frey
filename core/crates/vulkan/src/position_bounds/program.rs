// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Recognizes indexed position fetches followed by a complete homogeneous matrix transform.

use frey_gpu::registers::Registers;
use frey_gpu::shader::disasm::slots;
use frey_gpu::shader::ucode::{cf_pair, AllocBuffer, Alu, CfOpcode, Fetch, FETCH_VERTEX};

use crate::geometry_state::reg;
use crate::guest_data::half_to_f32;
use crate::shader::{format, VERTEX_FETCH_MINI_BIT};

pub(super) const POSITION: u32 = 62;
pub(super) const DOT4: u32 = 15;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct PositionFetch {
    pub constant: u32,
    pub stride: u32,
    pub offset: u32,
    pub words: u32,
    format: u32,
    swizzle: [u32; 4],
}

impl PositionFetch {
    fn recognize(fetch: Fetch) -> Option<Self> {
        let format = fetch.vertex_format();
        let (lanes, words) = match format {
            format::K_16_16_FLOAT => (2, 1),
            format::K_16_16_16_16_FLOAT => (4, 2),
            format::K_32_32_FLOAT => (2, 2),
            format::K_32_32_32_FLOAT => (3, 3),
            format::K_32_32_32_32_FLOAT => (4, 4),
            _ => return None,
        };
        let swizzle = std::array::from_fn(|lane| (fetch.dest_swizzle() >> (3 * lane)) & 7);
        let stride = fetch.vertex_stride();
        let offset = fetch.vertex_offset();
        if fetch.0.bit(VERTEX_FETCH_MINI_BIT)
            || fetch.predicate_select()
            || fetch.source_register() != 0
            || fetch.vertex_source_swizzle() != 0
            || fetch.vertex_exponent_adjust() != 0
            || fetch.vertex_constant() >= 96
            || offset + words > stride
            || swizzle.iter().any(|&s| s >= lanes && !matches!(s, 4 | 5))
        {
            return None;
        }
        Some(Self {
            constant: fetch.vertex_constant(),
            stride,
            offset,
            words,
            format,
            swizzle,
        })
    }

    /// Reuses the draw path's byte-order conversion. Returns the four actual temporary lanes.
    pub(crate) fn decode(self, words: &[u32]) -> Option<[f32; 4]> {
        if words.len() < self.words as usize {
            return None;
        }
        let half = matches!(
            self.format,
            format::K_16_16_FLOAT | format::K_16_16_16_16_FLOAT
        );
        let values = self.swizzle.map(|s| match s {
            4 => 0.0,
            5 => 1.0,
            s if half => half_to_f32((words[s as usize / 2] >> (16 * (s % 2))) as u16),
            s => f32::from_bits(words[s as usize]),
        });
        values.iter().all(|x| x.is_finite()).then_some(values)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Dot {
    constant: u32,
    source: [u32; 4],
    rows: [u32; 4],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PositionProgram {
    pub fetch: PositionFetch,
    rows: [Dot; 4],
}

impl PositionProgram {
    /// Recognizes only straight-line shaders whose complete position export is four DOT4
    /// results from the same indexed vertex fetch. Unrelated interpolant calculations may follow
    /// or interleave. A write to a temporary, even if predicated, invalidates its reaching fetch.
    pub(crate) fn recognize(words: &[u32]) -> Option<Self> {
        let slots = slots(words);
        let mut first_instruction = slots.len();
        let mut intact_vertex_id = true;
        let mut fetched = [None; 64];
        let mut position_fetch = None;
        let mut rows = [None; 4];

        for (index, slot) in slots.iter().enumerate() {
            if index >= first_instruction {
                break;
            }
            for clause in cf_pair(*slot) {
                match clause.opcode() {
                    CfOpcode::Alloc if clause.alloc_buffer() != AllocBuffer::Memory => continue,
                    CfOpcode::Nop | CfOpcode::MarkVsFetchDone => continue,
                    CfOpcode::Exec | CfOpcode::ExecEnd => {}
                    _ => return None,
                }
                let address = clause.exec_address() as usize;
                let count = clause.exec_count() as usize;
                first_instruction = first_instruction.min(address);
                for (i, &slot) in slots.get(address..address + count)?.iter().enumerate() {
                    if (clause.exec_sequence() >> (2 * i)) & 1 != 0 {
                        let fetch = Fetch(slot);
                        let dest = fetch.dest_register() as usize;
                        fetched[dest] = if intact_vertex_id && fetch.opcode() == FETCH_VERTEX {
                            PositionFetch::recognize(fetch)
                        } else {
                            None
                        };
                        intact_vertex_id &= dest != 0 || fetch.dest_swizzle() & 7 == 7;
                        continue;
                    }
                    let alu = Alu(slot);
                    if !alu.export() {
                        for (dest, mask, relative) in [
                            (
                                alu.vector_dest(),
                                alu.vector_write_mask(),
                                alu.vector_dest_relative(),
                            ),
                            (
                                alu.scalar_dest(),
                                alu.scalar_write_mask(),
                                alu.scalar_dest_relative(),
                            ),
                        ] {
                            if mask != 0 {
                                if relative {
                                    return None;
                                }
                                fetched[dest as usize] = None;
                                intact_vertex_id &= dest != 0 || mask & 1 == 0;
                            }
                        }
                        continue;
                    }
                    let dest = alu.vector_dest();
                    // Export 32..=61 is reserved for memory export or stage-specific output.
                    if (32..POSITION).contains(&dest) {
                        return None;
                    }
                    if dest != POSITION {
                        continue;
                    }
                    let mask = alu.vector_write_mask();
                    if !mask.is_power_of_two()
                        || alu.vector_opcode() != DOT4
                        || alu.scalar_write_mask() != 0
                        || alu.vector_clamp()
                        || alu.vector_dest_relative()
                        || alu.scalar_dest_relative()
                        || alu.has_relative_constant()
                        || alu.predicate_select() >= 2
                    {
                        return None;
                    }
                    let (a, b) = (alu.source(1), alu.source(2));
                    if a.temporary == b.temporary
                        || a.absolute
                        || b.absolute
                        || a.negate
                        || b.negate
                    {
                        return None;
                    }
                    let (v, c) = if a.temporary { (a, b) } else { (b, a) };
                    let fetch = fetched[v.index as usize]?;
                    if position_fetch.is_some_and(|previous| previous != fetch) {
                        return None;
                    }
                    position_fetch = Some(fetch);
                    let source = v.channels();
                    if source.iter().fold(0, |mask, &i| mask | (1 << i)) != 15 {
                        return None;
                    }
                    let dot = Dot {
                        constant: c.index,
                        source,
                        rows: c.channels(),
                    };
                    if rows[mask.trailing_zeros() as usize].replace(dot).is_some() {
                        return None;
                    }
                }
                if clause.opcode().is_end() {
                    let [a, b, c, d] = rows;
                    return Some(Self {
                        fetch: position_fetch?,
                        rows: [a?, b?, c?, d?],
                    });
                }
            }
        }
        None
    }

    /// The draw path currently reads the vertex-stage constants from bank zero.
    pub(crate) fn matrix(self, registers: &Registers) -> [[f32; 4]; 4] {
        self.rows.map(|row| {
            let mut coefficients = [0.0; 4];
            // DOT4 can repeat a temporary lane. This recognizer accepts permutations only.
            for (source, channel) in row.source.into_iter().zip(row.rows) {
                coefficients[source as usize] = f32::from_bits(
                    registers.get(reg::FLOAT_CONSTANTS + 4 * row.constant + channel),
                );
            }
            coefficients
        })
    }
}
