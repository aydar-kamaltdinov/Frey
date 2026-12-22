// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Which elements of a vertex buffer a draw reads when its shader computes the fetch index.
//!
//! A vertex fetch reads element `floor(R[n].c)`. When the register holds the vertex's own
//! index the draw's lowest and highest index bound the elements. A shader may compute the
//! index instead: Fable II's particles fetch element `(index + C255.x) / trunc(C48.x)` (one
//! element for the vertices of a sprite), Gears of War 3's quads `C252.x + index * C253.x`.
//! Doom 3's skinned models fetch the matrices of bone `weight index × C255.x`, the index a
//! normalized byte of the vertex itself: the draw's own vertices say which bones it reads
//! ([`FieldRanges`]). The buffer of matrices is written between draws, one model's bones
//! after another's, and a draw that took more than its own was copied again each time.
//! With nothing known about such an index the draw needs the whole buffer, and a buffer the
//! game rewrites between draws is then copied whole for every draw: Fable II drew 48 vertices
//! of a 64 KiB particle ring some 280 times a frame, each time with its own 64 KiB copy.
//!
//! Here the index is kept as an expression of the vertex index and the stage's float
//! constants ([`Expr`]), read back from the translated function's own instructions
//! ([`Definitions::scalar`]). A draw evaluates it over the interval of its indices
//! ([`Expr::elements`]): interval arithmetic bounds every value the shader can compute, so
//! the bound needs no assumption about the expression's shape. An instruction the reader
//! does not know gives no expression, and the draw takes the whole buffer as before
//! ([`slot_words`]).
//!
//! Invariant: the bound never leaves out an element the GPU fetches. The expression's
//! operations are those of the instructions it was read from (IEEE single precision on both
//! sides); where the GPU may round otherwise (a multiply fused into the add after it, a
//! division within 2.5 ULP) every interval is widened by [`RELATIVE_ERROR`] of its operands'
//! magnitude, and [`ELEMENT_MARGIN`] covers an element's edge after the floor.

use frey_gpu::fast_hash::FastMap;

use crate::shader::ComputedFetch;
use crate::spirv::{glsl, op, Id};

/// Elements added on each side of the computed bound
const ELEMENT_MARGIN: u32 = 1;
/// Instructions followed from one fetch index before giving up (the particle index takes 9)
const NODES: u32 = 64;
/// The highest element a bound may name, and the highest vertex index it starts from: up to
/// 2^24 every integer is exact in single precision; above it the draw takes the whole buffer
const ELEMENT_LIMIT: f32 = 16_777_216.0;
/// How far, relative to its operands, a GPU result may lie from the host's correctly rounded
/// one: half a ULP of a product a driver fuses into the following add (Vulkan lets it
/// contract unless told not to), 2.5 ULP for a division (Vulkan's precision rules). 2^-20
/// is above both (2^-24 and 2.5 x 2^-23).
const RELATIVE_ERROR: f32 = 1.0 / 1_048_576.0;

/// A fetch index as the shader computes it
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// The vertex's own index
    Index,
    /// Component `component` of the stage's float constant `vector`
    Constant {
        vector: u32,
        component: u32,
    },
    Literal(f32),
    Add(Box<Expr>, Box<Expr>),
    Subtract(Box<Expr>, Box<Expr>),
    Multiply(Box<Expr>, Box<Expr>),
    Divide(Box<Expr>, Box<Expr>),
    /// Either of two values (a conditional selection, independent of its condition)
    Select(Box<Expr>, Box<Expr>),
    Negate(Box<Expr>),
    Floor(Box<Expr>),
    Truncate(Box<Expr>),
    /// The value kept between two literals
    Clamp(Box<Expr>, f32, f32),
    /// A value of which only the two ends are known (an integer made a float)
    Between(f32, f32),
    /// A field of the vertex's own element of one of the draw's buffers
    Fetched(FetchedField),
}

/// A field of a vertex buffer's element as a fetch with the vertex's own index decodes it
/// (packed integer formats)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FetchedField {
    /// The buffer's slot (`Translated::vertex_slots`)
    pub slot: usize,
    /// Words per element, and the field's word in the element
    pub stride: u32,
    pub word: u32,
    /// The field's lowest bit in the word and its width
    pub bit: u32,
    pub bits: u32,
    pub signed: bool,
    /// Taken as the integer it is; else normalized (to -1..=1 signed, 0..=1 unsigned)
    pub integer: bool,
}

impl FetchedField {
    /// The float the fetch makes of the element's word `word` (the shader's own steps:
    /// `Builder::vertex_fetch_batch`)
    pub fn decoded(&self, word: u32) -> f32 {
        let raw = if self.bits >= 32 {
            word
        } else {
            (word >> self.bit) & ((1 << self.bits) - 1)
        };
        let value = if self.signed {
            let unused = 32 - self.bits.min(32);
            (((raw << unused) as i32) >> unused) as f32
        } else {
            raw as f32
        };
        if self.integer {
            return value;
        }
        let range = if self.signed {
            ((1u64 << (self.bits - 1)) - 1) as f32
        } else {
            ((1u64 << self.bits) - 1) as f32
        };
        (value * (1.0 / range)).clamp(-1.0, 1.0)
    }

    /// The lowest and highest value any element gives
    fn range(&self) -> (f32, f32) {
        let ends = match (self.signed, self.bits.min(32)) {
            (false, 32) => (0, u32::MAX),
            (false, bits) => (0, (1 << bits) - 1),
            (true, bits) => (1 << (bits - 1), (1 << (bits - 1)) - 1),
        };
        (
            self.decoded(ends.0 << self.bit.min(31)),
            self.decoded(ends.1 << self.bit.min(31)),
        )
    }
}

/// Every value an expression takes: `low..=high`
#[derive(Clone, Copy, Debug, PartialEq)]
struct Interval {
    low: f32,
    high: f32,
}

impl Interval {
    fn point(value: f32) -> Option<Self> {
        Self::of(&[value])
    }

    /// The interval that holds `values`; None when one is not finite
    fn of(values: &[f32]) -> Option<Self> {
        let mut interval = Interval {
            low: f32::INFINITY,
            high: f32::NEG_INFINITY,
        };
        for &value in values {
            if !value.is_finite() {
                return None;
            }
            interval.low = interval.low.min(value);
            interval.high = interval.high.max(value);
        }
        Some(interval)
    }

    /// The largest magnitude in it
    fn magnitude(self) -> f32 {
        self.low.abs().max(self.high.abs())
    }

    /// The interval of `values`, widened by `RELATIVE_ERROR` of `magnitude` on each side
    fn rounded(values: &[f32], magnitude: f32) -> Option<Self> {
        let exact = Self::of(values)?;
        let slack = magnitude * RELATIVE_ERROR;
        Self::of(&[exact.low - slack, exact.high + slack])
    }
}

impl Expr {
    /// The elements a draw of vertex indices `lowest..=highest` fetches, first and last, with
    /// `constant(vector, component)` the stage's float constants as the draw has them; None
    /// when they cannot be bounded (a division by an interval that holds 0, a value that is
    /// not finite, an index or element out of range)
    pub fn elements(
        &self,
        lowest: u32,
        highest: u32,
        constant: &dyn Fn(u32, u32) -> f32,
    ) -> Option<(u32, u32)> {
        self.elements_with(lowest, highest, constant, &|_| None)
    }

    /// `elements`, with `fetched(field)` the lowest and highest value of a fetched field
    /// over the draw's vertices where the caller knows them ([`FieldRanges`]); None: any
    /// value of the field's format
    pub fn elements_with(
        &self,
        lowest: u32,
        highest: u32,
        constant: &dyn Fn(u32, u32) -> f32,
        fetched: &dyn Fn(&FetchedField) -> Option<(f32, f32)>,
    ) -> Option<(u32, u32)> {
        if lowest > highest || highest as f32 > ELEMENT_LIMIT {
            return None;
        }
        // An unsigned integer field used directly as an index has no arithmetic
        // to round. Adding a spare element here would put a full palette past
        // its binding and force a padded upload even for an in-range draw.
        if let Expr::Fetched(field) = self {
            if field.integer && !field.signed && field.bits <= f32::MANTISSA_DIGITS {
                let (low, high) = fetched(field).unwrap_or_else(|| field.range());
                return Some((low as u32, high as u32));
            }
        }
        let index = Interval::of(&[lowest as f32, highest as f32])?;
        let reach = self.interval(index, constant, fetched)?;
        if reach.high < 0.0 || reach.high > ELEMENT_LIMIT {
            return None;
        }
        let first = (reach.low.floor().max(0.0) as u32).saturating_sub(ELEMENT_MARGIN);
        let last = reach.high.floor() as u32 + ELEMENT_MARGIN;
        Some((first, last))
    }

    /// The fetched fields in it, each once
    pub fn fields(&self, found: &mut Vec<FetchedField>) {
        match self {
            Expr::Fetched(field) => {
                if !found.contains(field) {
                    found.push(*field);
                }
            }
            Expr::Add(a, b)
            | Expr::Subtract(a, b)
            | Expr::Multiply(a, b)
            | Expr::Divide(a, b)
            | Expr::Select(a, b) => {
                a.fields(found);
                b.fields(found);
            }
            Expr::Negate(a) | Expr::Floor(a) | Expr::Truncate(a) | Expr::Clamp(a, _, _) => {
                a.fields(found);
            }
            Expr::Index | Expr::Constant { .. } | Expr::Literal(_) | Expr::Between(_, _) => {}
        }
    }

    fn interval(
        &self,
        index: Interval,
        constant: &dyn Fn(u32, u32) -> f32,
        fetched: &dyn Fn(&FetchedField) -> Option<(f32, f32)>,
    ) -> Option<Interval> {
        let of = |expr: &Expr| expr.interval(index, constant, fetched);
        match self {
            Expr::Index => Some(index),
            &Expr::Constant { vector, component } => Interval::point(constant(vector, component)),
            &Expr::Literal(value) => Interval::point(value),
            Expr::Add(a, b) => {
                let (a, b) = (of(a)?, of(b)?);
                let magnitude = a.magnitude().max(b.magnitude());
                Interval::rounded(&[a.low + b.low, a.high + b.high], magnitude)
            }
            Expr::Subtract(a, b) => {
                let (a, b) = (of(a)?, of(b)?);
                let magnitude = a.magnitude().max(b.magnitude());
                Interval::rounded(&[a.low - b.high, a.high - b.low], magnitude)
            }
            Expr::Multiply(a, b) => {
                let (a, b) = (of(a)?, of(b)?);
                let corners = [
                    a.low * b.low,
                    a.low * b.high,
                    a.high * b.low,
                    a.high * b.high,
                ];
                Interval::rounded(&corners, Interval::of(&corners)?.magnitude())
            }
            Expr::Divide(a, b) => {
                let (a, b) = (of(a)?, of(b)?);
                if b.low <= 0.0 && b.high >= 0.0 {
                    return None;
                }
                let corners = [
                    a.low / b.low,
                    a.low / b.high,
                    a.high / b.low,
                    a.high / b.high,
                ];
                Interval::rounded(&corners, Interval::of(&corners)?.magnitude())
            }
            Expr::Select(a, b) => {
                let (a, b) = (of(a)?, of(b)?);
                Interval::of(&[a.low, a.high, b.low, b.high])
            }
            Expr::Negate(a) => {
                let a = of(a)?;
                Interval::of(&[-a.high, -a.low])
            }
            Expr::Floor(a) => {
                let a = of(a)?;
                Interval::of(&[a.low.floor(), a.high.floor()])
            }
            Expr::Truncate(a) => {
                let a = of(a)?;
                Interval::of(&[a.low.trunc(), a.high.trunc()])
            }
            &Expr::Between(low, high) => Interval::of(&[low, high]),
            // The host decodes as the shader does; the GPU's own rounding is allowed for
            Expr::Fetched(field) => {
                let (low, high) = fetched(field).unwrap_or_else(|| field.range());
                Interval::rounded(&[low, high], low.abs().max(high.abs()))
            }
            &Expr::Clamp(ref a, low, high) => {
                let a = of(a)?;
                Interval::of(&[a.low.clamp(low, high), a.high.clamp(low, high)])
            }
        }
    }
}

/// The words of a vertex buffer a draw reads through one slot, `(first, end)`: from the
/// first word on, `end` the word after the last (`u32::MAX` and more saturate: the whole
/// buffer, cut to the fetch constant's size by the caller).
///
/// - `computed`: the slot's computed fetch index (`Translated::vertex_computed`), bounded
///   over the draw's indices when it can be;
/// - otherwise `per_vertex` words for every index up to the highest (`WHOLE_BUFFER` for a
///   computed index that cannot be bounded), from `lowest × range_stride` on
///   (`Translated::vertex_range_strides`, 0 when the slot's fetches may read below);
/// - `indices`: the draw's lowest and highest vertex index, None for a draw without any;
/// - `patch`: patch and tessellated draws start with other values in R0, so nothing is left
///   out below.
#[cfg(test)]
pub(crate) fn slot_words(
    computed: Option<&ComputedFetch>,
    range_stride: u32,
    per_vertex: u32,
    indices: Option<(u32, u32)>,
    patch: bool,
    constant: &dyn Fn(u32, u32) -> f32,
) -> (u32, u32) {
    slot_words_with(
        computed,
        range_stride,
        per_vertex,
        indices,
        patch,
        constant,
        &|_| None,
    )
}

/// `slot_words`, with the ranges of fetched fields the caller knows (`Expr::elements_with`)
pub(crate) fn slot_words_with(
    computed: Option<&ComputedFetch>,
    range_stride: u32,
    per_vertex: u32,
    indices: Option<(u32, u32)>,
    patch: bool,
    constant: &dyn Fn(u32, u32) -> f32,
    fetched: &dyn Fn(&FetchedField) -> Option<(f32, f32)>,
) -> (u32, u32) {
    let Some((lowest, highest)) = indices else {
        return (0, 0);
    };
    // The first and last element over all the slot's indices; None when one has no bound
    let bounded = computed.filter(|_| !patch).and_then(|fetch| {
        let mut reach: Option<(u32, u32)> = None;
        for index in &fetch.indices {
            let (first, last) = index.elements_with(lowest, highest, constant, fetched)?;
            reach = Some(match reach {
                Some((low, high)) => (low.min(first), high.max(last)),
                None => (first, last),
            });
        }
        Some((fetch, reach?))
    });
    if let Some((fetch, (first, last))) = bounded {
        let start = first.saturating_mul(fetch.stride);
        let end = last
            .saturating_mul(fetch.stride)
            .saturating_add(fetch.words);
        return (start, end);
    }
    let vertices = highest.saturating_add(1);
    let first = if patch {
        0
    } else {
        lowest.saturating_mul(range_stride)
    };
    (first, vertices.saturating_mul(per_vertex))
}

pub type FetchedFields = FastMap<Id, FetchedField>;

/// The operands of a result, without the result type or ID.
pub trait InstructionLookup {
    fn expression(&self, id: Id) -> Option<(u16, &[u32])>;
}

impl InstructionLookup for FastMap<Id, (u16, &[u32])> {
    fn expression(&self, id: Id) -> Option<(u16, &[u32])> {
        let &(opcode, words) = self.get(&id)?;
        Some((opcode, words.get(2..)?))
    }
}

/// Sparse definitions for standalone analysis. Instruction words include the result type and ID.
pub type Definitions<'a> = IndexSources<'a, FastMap<Id, (u16, &'a [u32])>>;

/// Inputs for reading a fetch index back as an [`Expr`].
#[derive(Default)]
pub struct IndexSources<'a, I> {
    pub instructions: I,
    /// Float constants of the module
    pub literals: FastMap<Id, f32>,
    /// Composite constants of the module: their constituents
    pub composites: FastMap<Id, &'a [Id]>,
    /// Loaded float constants of the stage: the load's id → the constant vector's number
    pub constants: FastMap<Id, u32>,
    /// The value register 0 starts with when it is (vertex index, 0, 0, 0)
    pub index_register: Option<Id>,
    /// The GLSL.std.450 import's id
    pub glsl: Option<Id>,
    /// Values that are a field fetched with the vertex's own index
    pub fetched: FetchedFields,
}

/// Field ranges remembered before they are all dropped (one per skinned mesh and field)
const FIELD_RANGES_KEPT: usize = 8192;

/// The lowest and highest value of fetched fields over the vertices of draws, remembered
/// while the vertices' memory is not written (meshes are drawn again every frame)
#[derive(Default)]
pub struct FieldRanges {
    /// (buffer address, endian, field, lowest and highest index) → the memory's version
    /// when read (`GpuBus::range_version`) and the range
    known: FastMap<(u32, u32, FetchedField, u32, u32), (u32, (f32, f32))>,
    /// Ranges read from memory, and those answered from `known`
    pub read: u64,
    pub remembered: u64,
}

impl FieldRanges {
    /// The range of `field` over elements `lowest..=highest` of the buffer at `address`
    /// (`total` words, read with `endian`); None when the buffer does not hold them
    #[allow(clippy::too_many_arguments)]
    pub fn range(
        &mut self,
        bus: &mut dyn frey_gpu::bus::GpuBus,
        address: u32,
        endian: u32,
        total: u32,
        field: FetchedField,
        lowest: u32,
        highest: u32,
    ) -> Option<(f32, f32)> {
        let first = lowest.checked_mul(field.stride)?.checked_add(field.word)?;
        let last = highest.checked_mul(field.stride)?.checked_add(field.word)?;
        if lowest > highest || last >= total {
            return None;
        }
        let start = address.checked_add(first.checked_mul(4)?)?;
        let bytes = (last - first + 1).checked_mul(4)?;
        let key = (address, endian, field, lowest, highest);
        let version = bus.range_version(start, bytes);
        if let (Some(version), Some(&(at, range))) = (version, self.known.get(&key)) {
            if at == version {
                self.remembered += 1;
                return Some(range);
            }
        }
        // The version, then the watch, then the read: a store between the watch and a
        // version read after it would be in the version kept and stop the watch for good
        let version = bus.range_version(start, bytes);
        bus.watch_as(frey_gpu::bus::Watched::Vertices, start, bytes);
        let scan = |memory: &[u8]| {
            let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
            for element in memory.chunks(field.stride.max(1) as usize * 4) {
                let mut word = [0u32];
                crate::guest_data::copy_swapped_words(&element[..4], &mut word, endian);
                let value = field.decoded(word[0]);
                low = low.min(value);
                high = high.max(value);
            }
            (low, high)
        };
        let (low, high) = match bus.read_physical_bytes(start, bytes as usize) {
            Some(memory) => scan(memory),
            // A bus that lends no memory (a replay) copies it out
            None => {
                let mut memory = vec![0u8; bytes as usize];
                bus.read_bytes(start, &mut memory);
                scan(&memory)
            }
        };
        self.read += 1;
        if let Some(version) = version {
            if self.known.len() >= FIELD_RANGES_KEPT {
                self.known.clear();
            }
            self.known.insert(key, (version, (low, high)));
        }
        Some((low, high))
    }
}

impl<I: InstructionLookup> IndexSources<'_, I> {
    /// Float value `id` as an expression; None when an instruction on the way is not one
    /// of those read here
    pub fn scalar(&self, id: Id) -> Option<Expr> {
        let mut left = NODES;
        self.scalar_within(id, &mut left)
    }

    fn scalar_within(&self, id: Id, left: &mut u32) -> Option<Expr> {
        *left = left.checked_sub(1)?;
        if let Some(&value) = self.literals.get(&id) {
            return Some(Expr::Literal(value));
        }
        if let Some(&field) = self.fetched.get(&id) {
            return Some(Expr::Fetched(field));
        }
        let (opcode, operands) = self.instructions.expression(id)?;
        let scalar = |at: usize, left: &mut u32| -> Option<Box<Expr>> {
            Some(Box::new(self.scalar_within(*operands.get(at)?, left)?))
        };
        Some(match opcode {
            op::COMPOSITE_EXTRACT if operands.len() == 2 => {
                return self.component_within(operands[0], operands[1], left)
            }
            op::SELECT if operands.len() == 3 => Expr::Select(scalar(1, left)?, scalar(2, left)?),
            op::F_ADD => Expr::Add(scalar(0, left)?, scalar(1, left)?),
            op::F_SUB => Expr::Subtract(scalar(0, left)?, scalar(1, left)?),
            op::F_MUL => Expr::Multiply(scalar(0, left)?, scalar(1, left)?),
            op::F_DIV => Expr::Divide(scalar(0, left)?, scalar(1, left)?),
            op::F_NEGATE => Expr::Negate(scalar(0, left)?),
            // An integer of 32 bits (what it was taken from is not read: a fetched word)
            op::CONVERT_U_TO_F => Expr::Between(0.0, u32::MAX as f32),
            op::CONVERT_S_TO_F => Expr::Between(i32::MIN as f32, i32::MAX as f32),
            op::EXT_INST if Some(*operands.first()?) == self.glsl => match *operands.get(1)? {
                glsl::FLOOR => Expr::Floor(scalar(2, left)?),
                glsl::TRUNC => Expr::Truncate(scalar(2, left)?),
                glsl::N_CLAMP | glsl::F_CLAMP => {
                    let low = *self.literals.get(operands.get(3)?)?;
                    let high = *self.literals.get(operands.get(4)?)?;
                    if !(low <= high) {
                        return None;
                    }
                    Expr::Clamp(scalar(2, left)?, low, high)
                }
                _ => return None,
            },
            _ => return None,
        })
    }

    /// Component `component` of vector value `id`
    fn component_within(&self, id: Id, component: u32, left: &mut u32) -> Option<Expr> {
        *left = left.checked_sub(1)?;
        if self.index_register == Some(id) {
            return Some(match component {
                0 => Expr::Index,
                _ => Expr::Literal(0.0),
            });
        }
        if let Some(&vector) = self.constants.get(&id) {
            return Some(Expr::Constant { vector, component });
        }
        if let Some(parts) = self.composites.get(&id) {
            return self.scalar_within(*parts.get(component as usize)?, left);
        }
        let (opcode, operands) = self.instructions.expression(id)?;
        let both = |make: fn(Box<Expr>, Box<Expr>) -> Expr, left: &mut u32| -> Option<Expr> {
            let a = self.component_within(*operands.first()?, component, left)?;
            let b = self.component_within(*operands.get(1)?, component, left)?;
            Some(make(Box::new(a), Box::new(b)))
        };
        match opcode {
            // Object, composite, index
            op::COMPOSITE_INSERT if operands.len() == 3 => match operands[2] == component {
                true => self.scalar_within(operands[0], left),
                false => self.component_within(operands[1], component, left),
            },
            // Four scalars (a vec4 made of narrower vectors has fewer operands)
            op::COMPOSITE_CONSTRUCT if operands.len() == 4 => {
                self.scalar_within(*operands.get(component as usize)?, left)
            }
            op::VECTOR_SHUFFLE if operands.len() == 6 => {
                match *operands.get(2 + component as usize)? {
                    from @ 0..=3 => self.component_within(operands[0], from, left),
                    from @ 4..=7 => self.component_within(operands[1], from - 4, left),
                    _ => None,
                }
            }
            op::SELECT if operands.len() == 3 => {
                let a = self.component_within(operands[1], component, left)?;
                let b = self.component_within(operands[2], component, left)?;
                Some(Expr::Select(Box::new(a), Box::new(b)))
            }
            op::F_ADD => both(Expr::Add, left),
            op::F_SUB => both(Expr::Subtract, left),
            op::F_MUL => both(Expr::Multiply, left),
            op::F_DIV => both(Expr::Divide, left),
            op::F_NEGATE => Some(Expr::Negate(Box::new(self.component_within(
                *operands.first()?,
                component,
                left,
            )?))),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::WHOLE_BUFFER;

    fn boxed(expr: Expr) -> Box<Expr> {
        Box::new(expr)
    }

    fn constant(vector: u32) -> Expr {
        Expr::Constant {
            vector,
            component: 0,
        }
    }

    fn particle_index() -> Expr {
        Expr::Multiply(
            boxed(Expr::Add(boxed(Expr::Index), boxed(constant(255)))),
            boxed(Expr::Clamp(
                boxed(Expr::Divide(
                    boxed(Expr::Literal(1.0)),
                    boxed(Expr::Truncate(boxed(constant(48)))),
                )),
                f32::MIN,
                f32::MAX,
            )),
        )
    }

    fn none(_: u32, _: u32) -> f32 {
        0.0
    }

    #[test]
    fn a_draw_of_sprites_reads_its_own_elements_and_the_margin() {
        let constant = |vector: u32, _: u32| match vector {
            48 => 6.0,
            _ => 0.0,
        };
        // 4848 / 6 = 808 exactly: the widened interval reaches below it, so one more
        assert_eq!(
            particle_index().elements(4848, 4895, &constant),
            Some((806, 816))
        );
        assert_eq!(particle_index().elements(0, 47, &constant), Some((0, 8)));
    }

    #[test]
    fn an_index_that_cannot_be_bounded_gives_none() {
        assert_eq!(particle_index().elements(0, 47, &none), None);
        let not_a_number = |_: u32, _: u32| f32::NAN;
        assert_eq!(particle_index().elements(0, 47, &not_a_number), None);
        let negative = Expr::Subtract(boxed(Expr::Index), boxed(Expr::Literal(1000.0)));
        assert_eq!(negative.elements(0, 47, &none), None);
        let huge = Expr::Multiply(boxed(Expr::Index), boxed(Expr::Literal(1.0e9)));
        assert_eq!(huge.elements(0, 47, &none), None);
        assert_eq!(Expr::Index.elements(0, u32::MAX, &none), None);
    }

    #[test]
    fn a_division_by_an_interval_holding_zero_gives_none() {
        // 1 / (index - 5) over 0..=10: the divisor runs from -5 to 5
        let around_zero = Expr::Divide(
            boxed(Expr::Literal(1.0)),
            boxed(Expr::Subtract(
                boxed(Expr::Index),
                boxed(Expr::Literal(5.0)),
            )),
        );
        assert_eq!(around_zero.elements(0, 10, &none), None);
        // Ending at 0: index / (5 - index) over 0..=5
        let ending_at_zero = Expr::Divide(
            boxed(Expr::Index),
            boxed(Expr::Subtract(
                boxed(Expr::Literal(5.0)),
                boxed(Expr::Index),
            )),
        );
        assert_eq!(ending_at_zero.elements(0, 5, &none), None);
        // One index short of it the divisor is 1..=5: bounded
        assert!(ending_at_zero.elements(0, 4, &none).is_some());
    }

    #[test]
    fn values_running_through_zero_keep_both_ends() {
        // (index - 5) / 2 over 0..=10: -2.5..=2.5, nothing below element 0
        let halved = Expr::Divide(
            boxed(Expr::Subtract(
                boxed(Expr::Index),
                boxed(Expr::Literal(5.0)),
            )),
            boxed(Expr::Literal(2.0)),
        );
        assert_eq!(halved.elements(0, 10, &none), Some((0, 3)));
        // (index - 5) x -2 over 0..=10: -10..=10, the sign turns the ends around
        let turned = Expr::Multiply(
            boxed(Expr::Subtract(
                boxed(Expr::Index),
                boxed(Expr::Literal(5.0)),
            )),
            boxed(Expr::Literal(-2.0)),
        );
        assert_eq!(turned.elements(0, 10, &none), Some((0, 11)));
        // A negative divisor: (index + 10) / -2 + 20 over 0..=10 is 10..=15
        let negative_divisor = Expr::Add(
            boxed(Expr::Divide(
                boxed(Expr::Add(boxed(Expr::Index), boxed(Expr::Literal(10.0)))),
                boxed(Expr::Literal(-2.0)),
            )),
            boxed(Expr::Literal(20.0)),
        );
        assert_eq!(negative_divisor.elements(0, 10, &none), Some((8, 16)));
    }

    #[test]
    fn a_falling_index_is_bounded_from_both_ends() {
        let falling = Expr::Subtract(
            boxed(constant(0)),
            boxed(Expr::Multiply(boxed(Expr::Index), boxed(constant(1)))),
        );
        let constant = |vector: u32, _: u32| if vector == 0 { 100.0 } else { 2.0 };
        assert_eq!(falling.elements(10, 20, &constant), Some((58, 81)));
    }

    #[test]
    fn a_fused_multiply_add_stays_inside_the_bound() {
        // index x 3 + 0.1 - 0.1 rounds differently with the multiply and add fused
        let expr = Expr::Subtract(
            boxed(Expr::Add(
                boxed(Expr::Multiply(
                    boxed(Expr::Index),
                    boxed(Expr::Literal(3.0)),
                )),
                boxed(Expr::Literal(0.1)),
            )),
            boxed(Expr::Literal(0.1)),
        );
        let (first, last) = expr.elements(1000, 2000, &none).unwrap();
        for index in [1000u32, 1500, 2000] {
            let fused = (index as f32).mul_add(3.0, 0.1) - 0.1;
            let element = fused.floor() as u32;
            assert!(
                first <= element && element <= last,
                "{element} in {first}..={last}"
            );
        }
    }

    #[test]
    fn the_index_is_read_back_from_the_instructions() {
        let (float, vec4, glsl_import) = (1, 2, 3);
        let (one, low, high) = (4, 5, 6);
        let words: Vec<(u16, Vec<u32>)> = vec![
            (op::COMPOSITE_EXTRACT, vec![float, 20, 12, 0]),
            (op::EXT_INST, vec![float, 21, glsl_import, glsl::TRUNC, 20]),
            (op::COMPOSITE_INSERT, vec![vec4, 22, 21, 10, 1]),
            (op::COMPOSITE_EXTRACT, vec![float, 23, 22, 0]),
            (op::COMPOSITE_EXTRACT, vec![float, 24, 11, 0]),
            (op::F_ADD, vec![float, 25, 23, 24]),
            (op::F_DIV, vec![float, 26, one, 21]),
            (
                op::EXT_INST,
                vec![float, 27, glsl_import, glsl::N_CLAMP, 26, low, high],
            ),
            (op::F_MUL, vec![float, 28, 25, 27]),
        ];
        let mut definitions = Definitions {
            index_register: Some(10),
            glsl: Some(glsl_import),
            ..Definitions::default()
        };
        for (opcode, words) in &words {
            definitions.instructions.insert(words[1], (*opcode, words));
        }
        definitions.literals.insert(one, 1.0);
        definitions.literals.insert(low, f32::MIN);
        definitions.literals.insert(high, f32::MAX);
        definitions.constants.insert(11, 255);
        definitions.constants.insert(12, 48);
        assert_eq!(definitions.scalar(28), Some(particle_index()));
        assert_eq!(definitions.scalar(99), None);
    }

    #[test]
    fn an_unknown_instruction_gives_no_expression() {
        let (float, glsl_import) = (1, 3);
        let words: Vec<(u16, Vec<u32>)> = vec![
            (op::COMPOSITE_EXTRACT, vec![float, 20, 10, 0]),
            // An instruction the reader does not know (a dot product) on the way
            (op::DOT, vec![float, 21, 20, 30]),
            (op::F_ADD, vec![float, 22, 21, 20]),
            // A GLSL instruction it does not know (a fused multiply-add)
            (
                op::EXT_INST,
                vec![float, 23, glsl_import, glsl::FMA, 20, 30, 30],
            ),
            // An instruction of another import
            (op::EXT_INST, vec![float, 24, 77, glsl::FLOOR, 20]),
        ];
        let mut definitions = Definitions {
            index_register: Some(10),
            glsl: Some(glsl_import),
            ..Definitions::default()
        };
        for (opcode, words) in &words {
            definitions.instructions.insert(words[1], (*opcode, words));
        }
        definitions.literals.insert(30, 2.0);
        assert_eq!(definitions.scalar(20), Some(Expr::Index));
        for id in [21, 22, 23, 24] {
            assert_eq!(definitions.scalar(id), None, "id {id}");
        }
    }

    #[test]
    fn a_slot_without_a_bounded_index_takes_the_whole_buffer() {
        // No expression (an unknown instruction): the slot's words are `WHOLE_BUFFER` per
        // vertex and its range stride 0, so from word 0 to the end of the buffer
        assert_eq!(
            slot_words(None, 0, WHOLE_BUFFER, Some((100, 200)), false, &none),
            (0, u32::MAX)
        );
        // An expression the draw's constants leave unbounded (a division by 0)
        let fetch = ComputedFetch {
            indices: vec![particle_index()],
            fields: Vec::new(),
            stride: 4,
            words: 4,
        };
        assert_eq!(
            slot_words(
                Some(&fetch),
                0,
                WHOLE_BUFFER,
                Some((100, 200)),
                false,
                &none
            ),
            (0, u32::MAX)
        );
        // A patch draw never bounds a computed index
        let six = |vector: u32, _: u32| if vector == 48 { 6.0 } else { 0.0 };
        assert_eq!(
            slot_words(Some(&fetch), 0, WHOLE_BUFFER, Some((100, 200)), true, &six),
            (0, u32::MAX)
        );
    }

    #[test]
    fn a_slot_reads_from_its_lowest_index_or_its_bounded_elements() {
        // The vertex's own index with stride 3, 4 words per vertex: from index 10 to 20
        assert_eq!(
            slot_words(None, 3, 4, Some((10, 20)), false, &none),
            (30, 84)
        );
        // The same in a patch draw: from word 0
        assert_eq!(slot_words(None, 3, 4, Some((10, 20)), true, &none), (0, 84));
        // A computed index: elements 0..=8 of 4 words, 6 read of the last
        let fetch = ComputedFetch {
            indices: vec![particle_index()],
            fields: Vec::new(),
            stride: 4,
            words: 6,
        };
        let six = |vector: u32, _: u32| if vector == 48 { 6.0 } else { 0.0 };
        assert_eq!(
            slot_words(Some(&fetch), 0, WHOLE_BUFFER, Some((0, 47)), false, &six),
            (0, 38)
        );
        // A draw without indices reads nothing
        assert_eq!(slot_words(None, 3, 4, None, false, &none), (0, 0));
    }

    /// A normalized byte of the vertex times a constant (a bone index): the clamp of an
    /// integer made a float bounds it, whatever the integer was
    #[test]
    fn an_index_from_a_fetched_normalized_value_is_bounded_by_its_clamp() {
        let byte = Expr::Clamp(
            boxed(Expr::Multiply(
                boxed(Expr::Between(0.0, u32::MAX as f32)),
                boxed(Expr::Literal(1.0 / 255.0)),
            )),
            -1.0,
            1.0,
        );
        let index = Expr::Multiply(boxed(byte), boxed(constant(255)));
        let scale = |vector: u32, _: u32| if vector == 255 { 255.0 } else { 0.0 };
        // Elements 0..=255 and the margin, for any vertices
        assert_eq!(index.elements(1000, 5000, &scale), Some((0, 256)));
        let fetch = ComputedFetch {
            indices: vec![index.clone(), index],
            fields: Vec::new(),
            stride: 12,
            words: 12,
        };
        assert_eq!(
            slot_words(
                Some(&fetch),
                0,
                WHOLE_BUFFER,
                Some((1000, 5000)),
                false,
                &scale
            ),
            (0, 256 * 12 + 12)
        );
    }

    /// A slot fetched with several indices reads from the lowest of their elements to the
    /// highest; one without a bound leaves the slot the whole buffer
    #[test]
    fn a_slot_with_several_indices_reads_all_their_elements() {
        let shifted = |by: f32| Expr::Add(boxed(Expr::Index), boxed(Expr::Literal(by)));
        let fetch = ComputedFetch {
            indices: vec![shifted(10.0), shifted(100.0)],
            fields: Vec::new(),
            stride: 2,
            words: 2,
        };
        assert_eq!(
            slot_words(Some(&fetch), 0, WHOLE_BUFFER, Some((5, 6)), false, &none),
            // Elements 15..=106, a margin of one each way and of the sum's rounding below
            (13 * 2, 107 * 2 + 2)
        );
        let fetch = ComputedFetch {
            indices: vec![
                shifted(10.0),
                Expr::Divide(boxed(Expr::Index), boxed(Expr::Literal(0.0))),
            ],
            fields: Vec::new(),
            stride: 2,
            words: 2,
        };
        assert_eq!(
            slot_words(Some(&fetch), 0, WHOLE_BUFFER, Some((5, 6)), false, &none),
            (0, u32::MAX)
        );
    }

    /// A bone index read from the draw's own vertices bounds the bones the draw fetches;
    /// without the vertices, the field's format does
    #[test]
    fn an_index_from_a_fetched_field_takes_the_range_of_the_vertices() {
        let field = FetchedField {
            slot: 0,
            stride: 8,
            word: 6,
            bit: 8,
            bits: 8,
            signed: false,
            integer: false,
        };
        assert_eq!(field.decoded(0x0000_FF00), 1.0);
        assert_eq!(field.decoded(0xFFFF_00FF), 0.0);
        assert_eq!(field.range(), (0.0, 1.0));
        let signed = FetchedField {
            signed: true,
            integer: true,
            ..field
        };
        assert_eq!(signed.decoded(0x0000_8000), -128.0);
        assert_eq!(signed.range(), (-128.0, 127.0));
        let index = Expr::Multiply(boxed(Expr::Fetched(field)), boxed(constant(255)));
        let scale = |vector: u32, _: u32| if vector == 255 { 255.0 } else { 0.0 };
        assert_eq!(index.elements(0, 100, &scale), Some((0, 256)));
        // Bones 10..=20 in the vertices
        let known = |asked: &FetchedField| {
            (asked == &field).then_some((field.decoded(10 << 8), field.decoded(20 << 8)))
        };
        assert_eq!(index.elements_with(0, 100, &scale, &known), Some((8, 21)));
        let mut fields = Vec::new();
        Expr::Add(boxed(index.clone()), boxed(index)).fields(&mut fields);
        assert_eq!(fields, vec![field]);
    }

    #[test]
    fn raw_unsigned_indices_end_at_the_last_palette_entry() {
        let field = FetchedField {
            slot: 0,
            stride: 7,
            word: 3,
            bit: 0,
            bits: 8,
            signed: false,
            integer: true,
        };
        let index = Expr::Fetched(field);
        let known = |_: &FetchedField| Some((2.0, 34.0));
        assert_eq!(index.elements_with(0, 100, &none, &known), Some((2, 34)));
        assert_eq!(index.elements(0, 100, &none), Some((0, 255)));
    }

    #[test]
    fn a_selected_index_covers_both_branches() {
        let (float, vec4) = (1, 2);
        let (zero, one, cond, vec_cond) = (3, 4, 5, 6);
        let words: Vec<(u16, Vec<u32>)> = vec![
            (op::SELECT, vec![float, 20, cond, one, zero]),
            (op::COMPOSITE_CONSTRUCT, vec![vec4, 21, one, zero, zero, zero]),
            (op::COMPOSITE_CONSTRUCT, vec![vec4, 22, zero, one, zero, zero]),
            (op::SELECT, vec![vec4, 23, vec_cond, 21, 22]),
            (op::COMPOSITE_EXTRACT, vec![float, 24, 23, 0]),
        ];
        let mut definitions = Definitions::default();
        for (opcode, words) in &words {
            definitions.instructions.insert(words[1], (*opcode, words));
        }
        definitions.literals.insert(zero, 0.0);
        definitions.literals.insert(one, 1.0);
        for id in [20, 24] {
            let expr = definitions.scalar(id).expect("select expression");
            assert_eq!(expr.elements(0, 1000, &none), Some((0, 2)));
        }
    }
}
