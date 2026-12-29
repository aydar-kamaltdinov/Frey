// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Draws that only copy memory: point lists whose vertex shader fetches integers and exports
//! them unchanged to another place. Halo: CE Anniversary compacts its texture heap this way,
//! 11-16 MB a frame. As memory exports every 8 bytes became a 32-byte record, written by the
//! GPU, read back and put into memory by the GPU thread; as a copy there are no records.
//!
//! The shader is not matched against known ones. Its instructions run here once per draw with
//! the draw's constants, on values that hold for every vertex at once ([`Value`]): a straight
//! line over the vertex index, or 16 bits of memory fetched with the index. An instruction this
//! does not know gives [`Value::Unknown`]; a draw is a copy only when everything it writes is
//! known: all exported data comes from memory unchanged, the pieces of a vertex lie side by side
//! in the same order in both places, the vertices follow each other without gaps, and the point
//! itself has position (0, 0, 0, 0), which no pixel covers.

use frey_gpu::bus::physical_address;
use frey_gpu::compressed::swap_endian;
use frey_gpu::shader::disasm::slots;
use frey_gpu::shader::ucode::{
    Alu, AluSource, Cf, CfOpcode, Fetch, Slot, FETCH_VERTEX, SELECT_ONE, SELECT_ZERO,
};

use crate::geometry_state::reg;
use crate::renderer::memory_export_words;
use crate::shader::{
    vertex_binding, EXPORT_ADDRESS, EXPORT_DATA_FIRST, EXPORT_DATA_LAST, EXPORT_POSITION,
};
use crate::shader_analysis::control_flow;
use crate::xenos_formats::FORMAT_16_16_16_16;

const REGISTERS: usize = 64;
/// Whole numbers up to 2^24 are exact in single precision: no operation on them rounds
const EXACT_LIMIT: f64 = 16_777_216.0;
/// The bias of an export's element index and format (`renderer::export_records`)
const EXPORT_BIAS: f64 = 8_388_608.0;
const EXPORT_BASE_MASK: u32 = 0x3FFF_FFFF;
/// Bytes of one 16:16:16:16 element
const ELEMENT_BYTES: usize = 8;
/// Bits 16-17 of an export's format word for 16:16:16:16: whole numbers, unsigned
const EXPORT_NUMBER_MASK: u32 = 3 << 16;
const EXPORT_UNSIGNED_INTEGER: u32 = 1 << 17;

mod vector {
    pub const ADD: u32 = 0;
    pub const MULTIPLY: u32 = 1;
    pub const MAXIMUM: u32 = 2;
    pub const SET_GREATER: u32 = 5;
    pub const MULTIPLY_ADD: u32 = 11;
}

mod scalar {
    pub const MULTIPLY_CONSTANT: [u32; 2] = [42, 43];
    pub const ADD_CONSTANT: [u32; 2] = [44, 45];
    pub const RETAIN_PREVIOUS: u32 = 50;
}

/// A register's channel, for every vertex of the draw
#[derive(Clone, Copy, Debug, PartialEq)]
enum Value {
    Unknown,
    /// slope × vertex index + offset, exact in single precision for all the draw's vertices
    Line {
        slope: f64,
        offset: f64,
    },
    /// 16 bits of memory as an unsigned whole number
    Memory(Half),
}

/// Half `half` (0 low) of word `word` of the vertex's element in the buffer of `constant`
#[derive(Clone, Copy, Debug, PartialEq)]
struct Half {
    constant: u32,
    stride: u32,
    word: u32,
    half: u32,
}

const ZERO: Value = Value::Line {
    slope: 0.0,
    offset: 0.0,
};

/// The draw's vertices: the lowest and the highest index
#[derive(Clone, Copy)]
struct Vertices {
    first: f64,
    last: f64,
}

impl Vertices {
    /// The line when all its values are whole and small enough that nothing rounds
    fn exact(self, slope: f64, offset: f64) -> Value {
        let ends = [self.first, self.last].map(|index| slope * index + offset);
        let whole = slope.fract() == 0.0 && offset.fract() == 0.0;
        if whole && ends.iter().all(|end| end.abs() <= EXACT_LIMIT) {
            Value::Line { slope, offset }
        } else {
            Value::Unknown
        }
    }

    fn add(self, a: Value, b: Value) -> Value {
        match (a, b) {
            // Exact whatever the other is: bits of an address, a fraction
            (a, ZERO) => a.number(),
            (ZERO, b) => b.number(),
            (
                Value::Line { slope, offset },
                Value::Line {
                    slope: other_slope,
                    offset: other_offset,
                },
            ) => self.exact(slope + other_slope, offset + other_offset),
            _ => Value::Unknown,
        }
    }

    /// 0 times anything is 0 on Xenos
    fn multiply(self, a: Value, b: Value) -> Value {
        match (a, b) {
            (ZERO, _) | (_, ZERO) => ZERO,
            (
                Value::Line { slope, offset },
                Value::Line {
                    slope: 0.0,
                    offset: factor,
                },
            )
            | (
                Value::Line {
                    slope: 0.0,
                    offset: factor,
                },
                Value::Line { slope, offset },
            ) if factor.fract() == 0.0 && slope.fract() == 0.0 && offset.fract() == 0.0 => {
                self.exact(slope * factor, offset * factor)
            }
            _ => Value::Unknown,
        }
    }

    /// 1 where `a` is greater than `b`, else 0, when it is the same for every vertex
    fn set_greater(self, a: Value, b: Value) -> Value {
        let (Some(a), Some(b)) = (self.ends(a), self.ends(b)) else {
            return Value::Unknown;
        };
        let above = [a[0] > b[0], a[1] > b[1]];
        match above {
            [true, true] => Value::constant(1.0),
            [false, false] => ZERO,
            _ => Value::Unknown,
        }
    }

    fn ends(self, value: Value) -> Option<[f64; 2]> {
        match value {
            Value::Line { slope, offset } => {
                Some([self.first, self.last].map(|index| slope * index + offset))
            }
            _ => None,
        }
    }

    /// -|a|, |a|, -a: |a| only where the line does not cross 0
    fn modified(self, value: Value, source: AluSource) -> Value {
        let mut value = value;
        if source.absolute {
            value = match self.ends(value) {
                Some([a, b]) if a >= 0.0 && b >= 0.0 => value,
                Some([a, b]) if a <= 0.0 && b <= 0.0 => value.negated(),
                _ => return Value::Unknown,
            };
        }
        if source.negate {
            value = value.negated();
        }
        value
    }
}

impl Value {
    fn constant(value: f32) -> Self {
        if value.is_finite() {
            Value::Line {
                slope: 0.0,
                offset: f64::from(value),
            }
        } else {
            Value::Unknown
        }
    }

    /// Itself as an arithmetic result: memory taken through an addition is not followed
    fn number(self) -> Self {
        match self {
            Value::Memory(_) => Value::Unknown,
            value => value,
        }
    }

    fn negated(self) -> Self {
        match self {
            Value::Line { slope, offset } => Value::Line {
                slope: -slope,
                offset: -offset,
            },
            _ => Value::Unknown,
        }
    }

    /// The float every vertex has
    fn same(self) -> Option<f32> {
        match self {
            Value::Line { slope: 0.0, offset } => Some(offset as f32),
            _ => None,
        }
    }
}

/// A vertex shader without branches that exports to memory: its instructions in order
pub struct Mover {
    instructions: Vec<(Slot, bool)>,
}

/// Physical memory a draw copies, as if all of it were read before the first write
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryCopy {
    pub source: u32,
    pub destination: u32,
    pub bytes: u32,
}

/// One eMn write: 8 bytes from the vertex's element to an element of the export stream
struct Piece {
    constant: u32,
    stride: u32,
    word: u32,
    base: u32,
    index: (f64, f64),
}

impl Mover {
    /// None for a shader that can never be a copy, whatever its constants
    pub fn new(words: &[u32]) -> Option<Self> {
        let slots = slots(words);
        let mut instructions = Vec::new();
        for clause in control_flow(&slots) {
            match clause.opcode() {
                CfOpcode::Exec | CfOpcode::ExecEnd => {
                    for (at, fetch) in clause.exec_instructions() {
                        instructions.push((*slots.get(at)?, fetch));
                    }
                }
                CfOpcode::Alloc | CfOpcode::Nop | CfOpcode::MarkVsFetchDone => {}
                _ => return None,
            }
            if Cf::opcode(clause).is_end() {
                break;
            }
        }
        let unconditional = |&(slot, fetch): &(Slot, bool)| {
            if fetch {
                let fetch = Fetch(slot);
                fetch.opcode() == FETCH_VERTEX && !fetch.predicate_select()
            } else {
                let alu = Alu(slot);
                alu.predicate().is_none()
                    && !alu.has_relative_constant()
                    && !alu.vector_dest_relative()
                    && !alu.scalar_dest_relative()
            }
        };
        let exports_memory = instructions.iter().any(|&(slot, fetch)| {
            !fetch && Alu(slot).export() && Alu(slot).vector_dest() == EXPORT_DATA_FIRST
        });
        (exports_memory && instructions.iter().all(unconditional)).then_some(Self { instructions })
    }

    /// What a point list of vertices `first..first + count` copies; None when it does
    /// anything else, or something not understood here
    pub fn copy(
        &self,
        first: u32,
        count: u32,
        register: &dyn Fn(u32) -> u32,
    ) -> Option<MemoryCopy> {
        let last = first.checked_add(count.checked_sub(1)?)?;
        let vertices = Vertices {
            first: f64::from(first),
            last: f64::from(last),
        };
        if vertices.last > EXACT_LIMIT {
            return None;
        }
        let mut run = Run {
            vertices,
            register,
            registers: [[ZERO; 4]; REGISTERS],
            binding: None,
            own_index: false,
            address: None,
            pieces: Vec::new(),
            position: None,
        };
        run.registers[0][0] = Value::Line {
            slope: 1.0,
            offset: 0.0,
        };
        for &(slot, fetch) in &self.instructions {
            if fetch {
                run.fetch(Fetch(slot));
            } else {
                run.alu(Alu(slot))?;
            }
        }
        if run.position? != [Some(0.0); 4] {
            return None;
        }
        whole_copy(&run.pieces, first, count, register)
    }
}

/// A shader's state after the instructions so far
struct Run<'a> {
    vertices: Vertices,
    register: &'a dyn Fn(u32) -> u32,
    registers: [[Value; 4]; REGISTERS],
    binding: Option<(u32, u32)>,
    /// Whether the full fetch used the unmodified incoming vertex index.
    own_index: bool,
    /// eA: the base's bits, the element index's line, the format word
    address: Option<(u32, (f64, f64), u32)>,
    pieces: Vec<Piece>,
    position: Option<[Option<f32>; 4]>,
}

impl Run<'_> {
    fn constant(&self, vector: u32, channel: u32) -> Value {
        let bits = (self.register)(reg::FLOAT_CONSTANTS + 4 * vector + channel);
        Value::constant(f32::from_bits(bits))
    }

    fn fetch(&mut self, fetch: Fetch) {
        let (constant, stride, reuse_index) = vertex_binding(fetch, &mut self.binding);
        if !reuse_index {
            let index = self.registers[fetch.source_register() as usize]
                [fetch.vertex_source_swizzle() as usize];
            self.own_index = index
                == Value::Line {
                    slope: 1.0,
                    offset: 0.0,
                };
        }
        let plain = self.own_index
            && fetch.vertex_format() == FORMAT_16_16_16_16
            && fetch.vertex_integer()
            && !fetch.vertex_signed()
            && fetch.vertex_exponent_adjust() == 0;
        let lanes = fetch.dest_channels();
        let dest = &mut self.registers[fetch.dest_register() as usize];
        for (value, lane) in dest.iter_mut().zip(lanes) {
            *value = match lane {
                0..=3 if plain => Value::Memory(Half {
                    constant,
                    stride,
                    word: fetch.vertex_offset() + lane / 2,
                    half: lane % 2,
                }),
                0..=3 => Value::Unknown,
                SELECT_ZERO => ZERO,
                SELECT_ONE => Value::constant(1.0),
                _ => *value,
            };
        }
    }

    fn source(&self, alu: Alu, number: u32, channel: usize) -> Value {
        let source = alu.source(number);
        let from = source.channels()[channel];
        let value = if source.temporary {
            self.registers[source.index as usize][from as usize]
        } else {
            self.constant(source.index, from)
        };
        if source.absolute || source.negate {
            self.vertices.modified(value, source)
        } else {
            value
        }
    }

    fn vector_channel(&self, alu: Alu, channel: usize) -> Value {
        let source = |number| self.source(alu, number, channel);
        if alu.vector_clamp() {
            return Value::Unknown;
        }
        match alu.vector_opcode() {
            vector::ADD => self.vertices.add(source(1), source(2)),
            vector::MULTIPLY => self.vertices.multiply(source(1), source(2)),
            vector::MAXIMUM if source(1) == source(2) => source(1),
            vector::SET_GREATER => self.vertices.set_greater(source(1), source(2)),
            vector::MULTIPLY_ADD => {
                let product = self.vertices.multiply(source(1), source(2));
                self.vertices.add(product, source(3))
            }
            _ => Value::Unknown,
        }
    }

    fn scalar(&self, alu: Alu) -> Value {
        let opcode = alu.scalar_opcode();
        if alu.scalar_clamp() {
            return Value::Unknown;
        }
        if opcode == scalar::RETAIN_PREVIOUS {
            return self.source(alu, 3, 3);
        }
        let operands = alu.constant_scalar_operands();
        let register =
            self.registers[operands.register as usize][operands.register_channel as usize];
        let constant = self.constant(operands.constant, operands.constant_channel);
        // Negation belongs to the constant; nothing here needs it
        if operands.negate {
            Value::Unknown
        } else if scalar::MULTIPLY_CONSTANT.contains(&opcode) {
            self.vertices.multiply(constant, register)
        } else if scalar::ADD_CONSTANT.contains(&opcode) {
            self.vertices.add(constant, register)
        } else {
            Value::Unknown
        }
    }

    /// None when it exports something a copy does not
    fn alu(&mut self, alu: Alu) -> Option<()> {
        // Both units read the registers as they were before the instruction
        let mask = alu.vector_write_mask();
        let vector: [Value; 4] = std::array::from_fn(|channel| {
            if mask & 1 << channel != 0 {
                self.vector_channel(alu, channel)
            } else {
                Value::Unknown
            }
        });
        let scalar = self.scalar(alu);
        if alu.export() {
            if mask != 0xF || alu.scalar_write_mask() != 0 {
                return None;
            }
            return self.export(alu.vector_dest(), vector);
        }
        let masks = [
            (alu.vector_dest(), mask, vector),
            (alu.scalar_dest(), alu.scalar_write_mask(), [scalar; 4]),
        ];
        for (dest, mask, values) in masks {
            for channel in (0..4).filter(|channel| mask & 1 << channel != 0) {
                self.registers[dest as usize][channel] = values[channel];
            }
        }
        Some(())
    }

    fn export(&mut self, dest: u32, values: [Value; 4]) -> Option<()> {
        match dest {
            EXPORT_ADDRESS => {
                let [base, index, format, _] = values;
                let Value::Line { slope, offset } = index else {
                    return None;
                };
                let format = f64::from(format.same()?) - EXPORT_BIAS;
                self.address = Some((
                    base.same()?.to_bits(),
                    (slope, offset - EXPORT_BIAS),
                    format as u32,
                ));
            }
            EXPORT_DATA_FIRST..=EXPORT_DATA_LAST => {
                let (base, (slope, offset), info) = self.address?;
                let element = f64::from(dest - EXPORT_DATA_FIRST);
                let (constant, stride, word) = self.unchanged(values, info)?;
                self.pieces.push(Piece {
                    constant,
                    stride,
                    word,
                    base: (base & EXPORT_BASE_MASK) << 2,
                    index: (slope, offset + element),
                });
            }
            EXPORT_POSITION => {
                self.position = Some(values.map(Value::same));
            }
            _ => return None,
        }
        Some(())
    }

    /// The element of memory whose 8 bytes the exported data gives back in their order
    fn unchanged(&self, values: [Value; 4], info: u32) -> Option<(u32, u32, u32)> {
        let mut halves = [None; 4];
        for (half, value) in halves.iter_mut().zip(values) {
            let Value::Memory(memory) = value else {
                return None;
            };
            *half = Some(memory);
        }
        let halves = halves.map(|half| half.expect("all four are memory"));
        let word = halves.iter().map(|half| half.word).min()?;
        let one_element = halves.iter().all(|half| {
            half.constant == halves[0].constant
                && half.stride == halves[0].stride
                && half.word <= word + 1
        });
        let format = info >> 8 & 0x3F;
        if !one_element
            || format != FORMAT_16_16_16_16
            || info & EXPORT_NUMBER_MASK != EXPORT_UNSIGNED_INTEGER
        {
            return None;
        }
        // 16-bit whole numbers pass through unchanged: only their places can differ. Eight
        // different bytes taken the shader's way must come back as they were
        let bytes: [u8; ELEMENT_BYTES] = [0xF1, 0x02, 0xD3, 0x04, 0xB5, 0x06, 0x97, 0x08];
        let mut fetched = bytes;
        let size = (self.register)(reg::FETCH_CONSTANTS + 2 * halves[0].constant + 1);
        swap_endian(&mut fetched, size & 3);
        let words: [u32; 2] = std::array::from_fn(|at| {
            u32::from_le_bytes(fetched[4 * at..4 * at + 4].try_into().expect("4 bytes"))
        });
        let data = halves.map(|half| {
            let taken = words[(half.word - word) as usize] >> (16 * half.half) & 0xFFFF;
            (taken as f32).to_bits()
        });
        let (packed, _) = memory_export_words(data, format, info)?;
        let mut exported = [0; ELEMENT_BYTES];
        for (place, word) in exported.chunks_exact_mut(4).zip(packed) {
            place.copy_from_slice(&word.to_le_bytes());
        }
        swap_endian(&mut exported, info & 3);
        (exported == bytes).then_some((halves[0].constant, halves[0].stride, word))
    }
}

/// The pieces of all vertices as one copy
fn whole_copy(
    pieces: &[Piece],
    first: u32,
    count: u32,
    register: &dyn Fn(u32) -> u32,
) -> Option<MemoryCopy> {
    let any = pieces.first()?;
    let vertex_bytes = (pieces.len() * ELEMENT_BYTES) as f64;
    let element = ELEMENT_BYTES as f64;
    // Where the first vertex's pieces come from and go to
    let mut places = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let same_buffer =
            piece.constant == any.constant && piece.stride == any.stride && piece.base == any.base;
        let (slope, offset) = piece.index;
        let dense = f64::from(4 * piece.stride) == vertex_bytes && slope * element == vertex_bytes;
        if !same_buffer || !dense {
            return None;
        }
        let index = slope * f64::from(first) + offset;
        if index < 0.0 || index.fract() != 0.0 {
            return None;
        }
        places.push((index as u64 * ELEMENT_BYTES as u64, 4 * piece.word));
    }
    places.sort_unstable();
    let (destination, source) = places[0];
    let in_order = places.iter().enumerate().all(|(at, &place)| {
        let bytes = (at * ELEMENT_BYTES) as u32;
        place == (destination + u64::from(bytes), source + bytes)
    });
    if !in_order || source != 0 {
        return None;
    }
    let fetch = reg::FETCH_CONSTANTS + 2 * any.constant;
    let (address, size) = (register(fetch) & !3, register(fetch + 1));
    let buffer_bytes = u64::from(size >> 2 & 0xFF_FFFF) * 4;
    let vertex_bytes = vertex_bytes as u64;
    let (start, bytes) = (
        u64::from(first) * vertex_bytes,
        u64::from(count) * vertex_bytes,
    );
    // The GPU reads zeroes past the buffer's end
    if start + bytes > buffer_bytes {
        return None;
    }
    let place = |base: u32, offset: u64| -> Option<u32> {
        let start = u32::try_from(u64::from(physical_address(base)) + offset).ok()?;
        let end = u32::try_from(u64::from(start) + bytes - 1).ok()?;
        (physical_address(start) == start && physical_address(end) == end).then_some(start)
    };
    Some(MemoryCopy {
        source: place(address, start)?,
        destination: place(any.base, destination)?,
        bytes: u32::try_from(bytes).ok()?,
    })
}

#[cfg(test)]
#[path = "memory_copy_tests.rs"]
mod tests;
