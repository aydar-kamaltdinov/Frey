// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Prove possible MEMEXPORT destinations from guest microcode and the producer's
//! bound constants. A missing proof leaves the entire submission unclassified.

use std::collections::BTreeMap;

use frey_gpu::bus::{physical_address, PHYSICAL_MASK};
use frey_gpu::shader::disasm::Stage;
use frey_gpu::shader::ucode::{control_flow, Alu, AluSource, Cf, CfOpcode, Fetch, SELECT_KEEP};

use crate::shader::{EXPORT_ADDRESS, EXPORT_DATA_FIRST, EXPORT_DATA_LAST};

const MAX: u32 = 2;
const MULADD: u32 = 11;
const TRUNC: u32 = 12;
const BIAS: u32 = 8_388_608f32.to_bits();
const MANTISSA: u32 = (1 << 23) - 1;

#[derive(Clone, Copy)]
enum Index {
    Vertex,
    /// Constant lanes for vertex * scale + offset, optionally truncated.
    Linear {
        scale: usize,
        offset: usize,
    },
}

impl Index {
    fn bounds(self, constants: &[u32], (low, high): (u32, u32)) -> Option<(u32, u32)> {
        if low > high || high > MANTISSA {
            return None;
        }
        let Self::Linear { scale, offset } = self else {
            return Some((low, high));
        };
        let integer = |lane: usize| {
            let value = f32::from_bits(constants[lane]);
            (value <= MANTISSA as f32 && value == (value as u32) as f32).then_some(value as u32)
        };
        // Every intermediate must be an exactly representable integer. In
        // particular TRUNC cannot change the value or hide a rounding error.
        let (scale, offset) = (integer(scale)?, integer(offset)?);
        let end = high.checked_mul(scale)?.checked_add(offset)?;
        (end <= MANTISSA).then_some((low * scale + offset, end))
    }
}

fn r0(source: AluSource) -> bool {
    source.temporary && source.index == 0 && !source.negate && !source.absolute
}

/// Only propagate computed values through a tail with a single entry. A jump
/// or a zero-trip loop could otherwise skip the assignment feeding an eA.
fn linear_tail(clauses: &[Cf]) -> usize {
    use CfOpcode::*;
    let mut start = 0;
    for (i, clause) in clauses.iter().enumerate() {
        let target = match clause.opcode() {
            CondJmp => clause.jump_address(),
            LoopStart | LoopEnd => clause.loop_address(),
            CondCall | Return => return clauses.len(),
            _ => continue,
        };
        start = start.max(i + 1).max(target as usize);
    }
    start
}

struct R0([Option<Index>; 4]);

impl R0 {
    fn write(&mut self, alu: Alu, unconditional: bool) {
        let vector = alu.vector_write_mask();
        let scalar = alu.scalar_write_mask();
        let previous = self.0;
        for (lane, value) in self.0.iter_mut().enumerate() {
            if (alu.vector_dest() == 0 || alu.vector_dest_relative()) && vector & (1 << lane) != 0
                || (alu.scalar_dest() == 0 || alu.scalar_dest_relative())
                    && scalar & (1 << lane) != 0
            {
                *value = None;
            }
        }
        if !unconditional || alu.predicate().is_some() || alu.has_relative_constant() {
            return;
        }
        let [a, b, c] = [alu.source(1), alu.source(2), alu.source(3)];
        if alu.vector_opcode() == MULADD
            && alu.vector_dest() == 0
            && !alu.vector_dest_relative()
            && !alu.vector_clamp()
            && vector.is_power_of_two()
            && scalar == 0
            && r0(a)
            && !b.temporary
            && !b.negate
            && !c.temporary
            && !c.negate
        {
            let lane = vector.trailing_zeros() as usize;
            if matches!(previous[a.channels()[lane] as usize], Some(Index::Vertex)) {
                self.0[lane] = Some(Index::Linear {
                    scale: (4 * b.index + b.channels()[lane]) as usize,
                    offset: (4 * c.index + c.channels()[lane]) as usize,
                });
            }
        } else if alu.scalar_opcode() == TRUNC
            && alu.scalar_dest() == 0
            && !alu.scalar_dest_relative()
            && !alu.scalar_clamp()
            && scalar.is_power_of_two()
            && vector == 0
            && r0(c)
        {
            self.0[scalar.trailing_zeros() as usize] = previous[c.channels()[3] as usize];
        }
    }
}

struct Address {
    base: usize,
    indexed: Option<(Index, [usize; 3])>,
}

impl Address {
    fn decode(alu: Alu, values: &R0) -> Option<Self> {
        if alu.vector_write_mask() != 0xf
            || alu.scalar_write_mask() != 0
            || alu.has_relative_constant()
            || alu.vector_clamp()
        {
            return None;
        }
        let [a, b, c] = [alu.source(1), alu.source(2), alu.source(3)];
        let (base, indexed) = match alu.vector_opcode() {
            MAX if a == b => (a, None),
            MULADD if r0(a) && !b.temporary && !b.negate => {
                let lane = a.channels()[0];
                if a.channels() != [lane; 4] {
                    return None;
                }
                let scale = std::array::from_fn(|i| (4 * b.index + b.channels()[i]) as usize);
                (c, Some((values.0[lane as usize]?, scale)))
            }
            _ => return None,
        };
        (!base.temporary && base.swizzle == 0 && !base.negate).then_some(Self {
            base: 4 * base.index as usize,
            indexed,
        })
    }
}

pub(in crate::renderer) struct Streams {
    addresses: Box<[Address]>,
    last_element: u32,
}

impl Streams {
    pub(in crate::renderer) fn for_shader(words: &[u32], stage: Stage) -> Option<Self> {
        let slots = frey_gpu::shader::disasm::slots(words);
        let clauses = control_flow(&slots);
        let tail = linear_tail(&clauses);
        let mut addresses = Vec::new();
        let mut last_element = 0;
        let mut wrote_data = false;
        let mut unresolved_tail_address = false;
        let mut values = R0([Some(Index::Vertex), None, None, None]);
        for (i, clause) in clauses.iter().enumerate() {
            let propagate =
                i >= tail && matches!(clause.opcode(), CfOpcode::Exec | CfOpcode::ExecEnd);
            for (at, fetch) in clause.exec_instructions() {
                let slot = *slots.get(at)?;
                if fetch {
                    let fetch = Fetch(slot);
                    if fetch.dest_register() == 0 {
                        for (lane, channel) in fetch.dest_channels().into_iter().enumerate() {
                            if channel != SELECT_KEEP {
                                values.0[lane] = None;
                            }
                        }
                    }
                    continue;
                }
                let alu = Alu(slot);
                if !alu.export() {
                    values.write(alu, propagate);
                    continue;
                }
                match alu.vector_dest() {
                    EXPORT_ADDRESS => {
                        // Multiple fragments at the same pixel can write the same
                        // record word by word. Require a single, unconditional
                        // address so a mixture cannot point outside the proof.
                        if stage == Stage::Pixel
                            && (!addresses.is_empty() || !propagate || alu.predicate().is_some())
                        {
                            return None;
                        }
                        if let Some(address) = Address::decode(alu, &values) {
                            addresses.push(address);
                        } else if stage == Stage::Vertex && i >= tail && wrote_data {
                            // eA only sets a private register. Halo 3 ends with
                            // two computed addresses after the final eM. With
                            // no back edge they cannot affect an earlier record.
                            unresolved_tail_address = true;
                        } else {
                            return None;
                        }
                    }
                    // Branches may pair any eA with any eMn.
                    dest @ EXPORT_DATA_FIRST..=EXPORT_DATA_LAST => {
                        if unresolved_tail_address
                            || (stage == Stage::Pixel && addresses.is_empty())
                        {
                            return None;
                        }
                        wrote_data = true;
                        last_element = last_element.max(dest - EXPORT_DATA_FIRST);
                    }
                    _ => {}
                }
            }
        }
        // A back edge could change a direct R0.x input on the next iteration.
        if !matches!(values.0[0], Some(Index::Vertex))
            && addresses
                .iter()
                .any(|a| matches!(a.indexed, Some((Index::Vertex, _))))
        {
            return None;
        }
        (!addresses.is_empty()).then(|| Self {
            addresses: addresses.into_boxed_slice(),
            last_element,
        })
    }

    /// eMn adds n to the computed element index. Publication does not clamp
    /// that index to the declared count in eA.w.
    pub(super) fn add_ranges(
        &self,
        constants: &[u32],
        indices: Option<(u32, u32)>,
        ranges: &mut BTreeMap<u32, u32>,
    ) -> Option<()> {
        for address in &self.addresses {
            let [base, index, format] = std::array::from_fn(|i| constants[address.base + i]);
            if base >> 30 != 1
                || !f32::from_bits(base).is_finite()
                || index & !MANTISSA != BIAS
                || format & !MANTISSA != BIAS
            {
                return None;
            }
            let (low, high) = if let Some((source, lanes)) = address.indexed {
                // Index * (0, 1, 0) + C preserves the base and format.
                if lanes.map(|i| constants[i]) != [0, 1f32.to_bits(), 0] {
                    return None;
                }
                source.bounds(constants, indices?)?
            } else {
                (0, 0)
            };
            let index = index & MANTISSA;
            if high > MANTISSA - index {
                return None;
            }
            let info = format & MANTISSA;
            let (_, words) = super::super::memory_export_words([0; 4], (info >> 8) & 0x3f, info)?;
            let stride = 4 * words as u32;
            let base = physical_address(base << 2);
            let first = base + (index + low) * stride;
            let last = base + (index + high + self.last_element + 1) * stride - 1;
            if last > PHYSICAL_MASK {
                return None;
            }
            super::add_export_range(ranges, first, last);
        }
        Some(())
    }
}
