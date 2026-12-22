// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Vector instructions: classic VMX (32 registers) and VMX128 (128 registers).
//!
//! The operations are pure functions of register values (`integer`, `float`, `permute`,
//! `compare`, `load_store`, `multiply_sum`); the handlers below only read operands from the right fields and
//! write the result. Classic forms use VD/VA/VB/VC in the usual fields; VMX128 forms use the
//! split fields of `isa::fields::{vd128, va128, vb128}`.
//!
//! VMX128 specifics whose semantics are not in a document we hold (vrlimi128, vpermwi128,
//! vmsum3fp128/vmsum4fp128, the scaled conversions) follow their names and use in games, and
//! are marked where implemented; vpkd3d128/vupkd3d128 (D3D format packing) implement the
//! formats titles reached, each derived from the code that feeds them.

mod compare;
mod float;
mod integer;
pub(super) mod lanes;
mod load_store;
mod multiply_sum;
mod permute;

use super::{Core, ExecResult, Exit, Flow};
use crate::isa::fields::{bit21, field, ra, rb, rc, rt, sign_extend, va128, vb128, vd128};
use crate::memory::{Memory, MemoryFault};

/// VSCR bits (AltiVec PEM 2.3.2)
const VSCR_NON_JAVA: u32 = 1 << 16;
const VSCR_SATURATED: u32 = 1;

/// CR field of vector record forms
const RECORD_FIELD: u32 = 6;
/// Record bit of the VMX128 compares, part of their extended opcode
const VMX128_RECORD: u32 = 0x40;

/// Per-instruction modes and sticky flags.
#[derive(Clone, Copy, Debug, Default)]
pub struct Context {
    pub non_java: bool,
    pub saturated: bool,
}

/// Live vector results of a skipped rectangle test, including the unused Z/W lanes.
/// The caller checked the permutation and the zero comparison operand.
pub(crate) fn scan_result(
    point: u128,
    low: u128,
    high: u128,
    control: u128,
    vscr: u32,
) -> (u128, u128) {
    let mut context = Context {
        non_java: vscr & VSCR_NON_JAVA != 0,
        saturated: false,
    };
    let lo = float::subtract(point, low, &mut context);
    let hi = float::subtract(high, point, &mut context);
    let differences = permute::permute(lo, hi, control);
    (
        compare::greater_float(context.flush_lanes(differences), 0),
        hi,
    )
}

type Binary = fn(u128, u128, &mut Context) -> u128;
type Unary = fn(u128, &mut Context) -> u128;
type Ternary = fn(u128, u128, u128, &mut Context) -> u128;

impl<M: Memory> Core<'_, M> {
    fn vector_context(&self) -> Context {
        Context {
            non_java: self.state.vscr & VSCR_NON_JAVA != 0,
            saturated: false,
        }
    }

    fn finish_vector(&mut self, destination: usize, value: u128, context: Context) -> ExecResult {
        self.state.vr[destination] = value;
        if context.saturated {
            self.state.vscr |= VSCR_SATURATED;
        }
        Ok(Flow::Next)
    }

    fn binary(&mut self, (d, a, b): (usize, usize, usize), operation: Binary) -> ExecResult {
        let mut context = self.vector_context();
        let value = operation(self.state.vr[a], self.state.vr[b], &mut context);
        self.finish_vector(d, value, context)
    }

    /// VA forms: vD from vA, vB and vC
    fn ternary(&mut self, word: u32, operation: Ternary) -> ExecResult {
        let mut context = self.vector_context();
        let vr = &self.state.vr;
        let value = operation(vr[ra(word)], vr[rb(word)], vr[rc(word)], &mut context);
        self.finish_vector(rt(word), value, context)
    }

    fn unary(&mut self, (d, b): (usize, usize), operation: Unary) -> ExecResult {
        let mut context = self.vector_context();
        let value = operation(self.state.vr[b], &mut context);
        self.finish_vector(d, value, context)
    }

    fn vector_compare(
        &mut self,
        d: usize,
        a: usize,
        b: usize,
        record: bool,
        test: fn(u128, u128) -> u128,
    ) -> ExecResult {
        self.compare_values(d, self.state.vr[a], self.state.vr[b], record, test)
    }

    /// A float compare: its operands as non-Java mode reads them (`Context::flush_lanes`)
    fn vector_float_compare(
        &mut self,
        d: usize,
        a: usize,
        b: usize,
        record: bool,
        test: fn(u128, u128) -> u128,
    ) -> ExecResult {
        let context = self.vector_context();
        let (a, b) = (
            context.flush_lanes(self.state.vr[a]),
            context.flush_lanes(self.state.vr[b]),
        );
        self.compare_values(d, a, b, record, test)
    }

    fn compare_values(
        &mut self,
        d: usize,
        a: u128,
        b: u128,
        record: bool,
        test: fn(u128, u128) -> u128,
    ) -> ExecResult {
        let value = test(a, b);
        self.state.vr[d] = value;
        if record {
            self.state
                .set_cr_field(RECORD_FIELD, compare::summary(value));
        }
        Ok(Flow::Next)
    }

    #[inline(always)]
    fn vector_load(
        &mut self,
        word: u32,
        d: usize,
        load: fn(&mut Core<M>, u32) -> Result<u128, Exit>,
    ) -> ExecResult {
        let address = self.vector_address(word);
        let value = load(self, address)?;
        self.state.vr[d] = value;
        Ok(Flow::Next)
    }

    #[inline(always)]
    fn vector_store(
        &mut self,
        word: u32,
        s: usize,
        store: fn(&mut Core<M>, u32, u128) -> Result<(), MemoryFault>,
    ) -> ExecResult {
        let address = self.vector_address(word);
        store(self, address, self.state.vr[s])?;
        Ok(Flow::Next)
    }
}

/// Classic register fields
fn dab(word: u32) -> (usize, usize, usize) {
    (rt(word), ra(word), rb(word))
}

fn db(word: u32) -> (usize, usize) {
    (rt(word), rb(word))
}

/// VMX128 register fields
fn dab128(word: u32) -> (usize, usize, usize) {
    (
        vd128(word) as usize,
        va128(word) as usize,
        vb128(word) as usize,
    )
}

fn db128(word: u32) -> (usize, usize) {
    (vd128(word) as usize, vb128(word) as usize)
}

/// UIMM / SIMM of VX forms: IBM bits 11-15
fn uimm5(word: u32) -> u32 {
    field(word, 16, 5)
}

fn simm5(word: u32) -> i32 {
    sign_extend(field(word, 16, 5), 5)
}

macro_rules! binary_handlers {
    ($fields:ident: $($name:ident => $operation:path;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                core.binary($fields(word), $operation)
            }
        )*
    };
}

macro_rules! ternary_handlers {
    ($($name:ident => $operation:path;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                core.ternary(word, $operation)
            }
        )*
    };
}

// VA forms of the integer multiply-add and multiply-sum operations
ternary_handlers! {
    vmhaddshs => multiply_sum::multiply_high_add_i16;
    vmhraddshs => multiply_sum::multiply_high_round_add_i16;
    vmladduhm => multiply_sum::multiply_low_add_u16;
    vmsumubm => multiply_sum::multiply_sum_u8;
    vmsummbm => multiply_sum::multiply_sum_mixed_u8;
    vmsumuhm => multiply_sum::multiply_sum_u16;
    vmsumuhs => multiply_sum::multiply_sum_saturate_u16;
    vmsumshm => multiply_sum::multiply_sum_i16;
    vmsumshs => multiply_sum::multiply_sum_saturate_i16;
}

macro_rules! unary_handlers {
    ($fields:ident: $($name:ident => $operation:path;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                core.unary($fields(word), $operation)
            }
        )*
    };
}

binary_handlers! { dab:
    vaddubm => integer::add_u8;
    vadduhm => integer::add_u16;
    vadduwm => integer::add_u32;
    vaddcuw => integer::add_carry_u32;
    vaddubs => integer::add_saturate_u8;
    vadduhs => integer::add_saturate_u16;
    vadduws => integer::add_saturate_u32;
    vaddsbs => integer::add_saturate_i8;
    vaddshs => integer::add_saturate_i16;
    vaddsws => integer::add_saturate_i32;
    vsububm => integer::sub_u8;
    vsubuhm => integer::sub_u16;
    vsubuwm => integer::sub_u32;
    vsubcuw => integer::sub_carry_u32;
    vsububs => integer::sub_saturate_u8;
    vsubuhs => integer::sub_saturate_u16;
    vsubuws => integer::sub_saturate_u32;
    vsubsbs => integer::sub_saturate_i8;
    vsubshs => integer::sub_saturate_i16;
    vsubsws => integer::sub_saturate_i32;
    vmaxub => integer::max_u8;
    vmaxuh => integer::max_u16;
    vmaxuw => integer::max_u32;
    vmaxsb => integer::max_i8;
    vmaxsh => integer::max_i16;
    vmaxsw => integer::max_i32;
    vminub => integer::min_u8;
    vminuh => integer::min_u16;
    vminuw => integer::min_u32;
    vminsb => integer::min_i8;
    vminsh => integer::min_i16;
    vminsw => integer::min_i32;
    vavgub => integer::average_u8;
    vavguh => integer::average_u16;
    vavguw => integer::average_u32;
    vavgsb => integer::average_i8;
    vavgsh => integer::average_i16;
    vavgsw => integer::average_i32;
    vrlb => integer::rotate_u8;
    vrlh => integer::rotate_u16;
    vrlw => integer::rotate_u32;
    vslb => integer::shift_left_u8;
    vslh => integer::shift_left_u16;
    vslw => integer::shift_left_u32;
    vsrb => integer::shift_right_u8;
    vsrh => integer::shift_right_u16;
    vsrw => integer::shift_right_u32;
    vsrab => integer::shift_right_i8;
    vsrah => integer::shift_right_i16;
    vsraw => integer::shift_right_i32;
    vsl => integer::shift_left_bits;
    vsr => integer::shift_right_bits;
    vslo => integer::shift_left_octets;
    vsro => integer::shift_right_octets;
    vand => integer::and;
    vandc => integer::and_complement;
    vor => integer::or;
    vnor => integer::nor;
    vxor => integer::xor;
    vmuleub => integer::multiply_even_u8;
    vmuloub => integer::multiply_odd_u8;
    vmulesb => integer::multiply_even_i8;
    vmulosb => integer::multiply_odd_i8;
    vmuleuh => integer::multiply_even_u16;
    vmulouh => integer::multiply_odd_u16;
    vmulesh => integer::multiply_even_i16;
    vmulosh => integer::multiply_odd_i16;
    vmrghb => permute::merge_high_u8;
    vmrglb => permute::merge_low_u8;
    vmrghh => permute::merge_high_u16;
    vmrglh => permute::merge_low_u16;
    vmrghw => permute::merge_high_u32;
    vmrglw => permute::merge_low_u32;
    vpkuhum => permute::pack_u16_modulo;
    vpkuwum => permute::pack_u32_modulo;
    vpkuhus => permute::pack_u16_unsigned_saturate;
    vpkuwus => permute::pack_u32_unsigned_saturate;
    vpkshus => permute::pack_i16_unsigned_saturate;
    vpkswus => permute::pack_i32_unsigned_saturate;
    vpkshss => permute::pack_i16_signed_saturate;
    vpkswss => permute::pack_i32_signed_saturate;
    vpkpx => permute::pack_pixel_words;
    vsum4ubs => multiply_sum::sum4_u8;
    vsum4sbs => multiply_sum::sum4_i8;
    vsum4shs => multiply_sum::sum4_i16;
    vsum2sws => multiply_sum::sum2_i32;
    vsumsws => multiply_sum::sum_i32;
    vaddfp => float::add;
    vsubfp => float::subtract;
    vmaxfp => float::maximum;
    vminfp => float::minimum;
}

binary_handlers! { dab128:
    vand128 => integer::and;
    vandc128 => integer::and_complement;
    vor128 => integer::or;
    vnor128 => integer::nor;
    vxor128 => integer::xor;
    vslo128 => integer::shift_left_octets;
    vsro128 => integer::shift_right_octets;
    vrlw128 => integer::rotate_u32;
    vslw128 => integer::shift_left_u32;
    vsrw128 => integer::shift_right_u32;
    vsraw128 => integer::shift_right_i32;
    vmrghw128 => permute::merge_high_u32;
    vmrglw128 => permute::merge_low_u32;
    vpkuhum128 => permute::pack_u16_modulo;
    vpkuwum128 => permute::pack_u32_modulo;
    vpkuhus128 => permute::pack_u16_unsigned_saturate;
    vpkuwus128 => permute::pack_u32_unsigned_saturate;
    vpkshus128 => permute::pack_i16_unsigned_saturate;
    vpkswus128 => permute::pack_i32_unsigned_saturate;
    vpkshss128 => permute::pack_i16_signed_saturate;
    vpkswss128 => permute::pack_i32_signed_saturate;
    vaddfp128 => float::add;
    vsubfp128 => float::subtract;
    vmulfp128 => float::multiply;
    vmaxfp128 => float::maximum;
    vminfp128 => float::minimum;
    vmsum3fp128 => float::dot3;
    vmsum4fp128 => float::dot4;
}

fn unpack_high_i8(b: u128, _: &mut Context) -> u128 {
    permute::unpack_high_i8(b)
}

fn unpack_low_i8(b: u128, _: &mut Context) -> u128 {
    permute::unpack_low_i8(b)
}

fn unpack_high_i16(b: u128, _: &mut Context) -> u128 {
    permute::unpack_high_i16(b)
}

fn unpack_low_i16(b: u128, _: &mut Context) -> u128 {
    permute::unpack_low_i16(b)
}

fn unpack_high_pixels(b: u128, _: &mut Context) -> u128 {
    permute::unpack_high_pixels(b)
}

fn unpack_low_pixels(b: u128, _: &mut Context) -> u128 {
    permute::unpack_low_pixels(b)
}

unary_handlers! { db:
    vupkhsb => unpack_high_i8;
    vupklsb => unpack_low_i8;
    vupkhsh => unpack_high_i16;
    vupklsh => unpack_low_i16;
    vupkhpx => unpack_high_pixels;
    vupklpx => unpack_low_pixels;
    vrefp => float::reciprocal_estimate;
    vrsqrtefp => float::reciprocal_square_root_estimate;
    vexptefp => float::exp2_estimate;
    vlogefp => float::log2_estimate;
    vrfin => float::round_nearest;
    vrfiz => float::round_zero;
    vrfip => float::round_positive;
    vrfim => float::round_negative;
}

unary_handlers! { db128:
    vupkhsb128 => unpack_high_i8;
    vupklsb128 => unpack_low_i8;
    // XAudio converts 16-bit samples with these, then `vcsxwfp128 ..,15`. Far Cry 4 widens
    // byte indices with `vupkhsb128` followed by `vupkhsh128` (838A1B58, 838A1B6C)
    vupkhsh128 => unpack_high_i16;
    vupklsh128 => unpack_low_i16;
    vrefp128 => float::reciprocal_estimate;
    vrsqrtefp128 => float::reciprocal_square_root_estimate;
    vexptefp128 => float::exp2_estimate;
    vlogefp128 => float::log2_estimate;
    vrfin128 => float::round_nearest;
    vrfiz128 => float::round_zero;
    vrfip128 => float::round_positive;
    vrfim128 => float::round_negative;
}

// VA forms

pub fn vmaddfp<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let context = core.vector_context();
    let vr = &core.state.vr;
    let value = float::multiply_add(vr[ra(word)], vr[rc(word)], vr[rb(word)], &context);
    core.finish_vector(rt(word), value, context)
}

pub fn vnmsubfp<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let context = core.vector_context();
    let vr = &core.state.vr;
    let value =
        float::negative_multiply_subtract(vr[ra(word)], vr[rc(word)], vr[rb(word)], &context);
    core.finish_vector(rt(word), value, context)
}

pub fn vsel<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let vr = &core.state.vr;
    let value = permute::select(vr[ra(word)], vr[rb(word)], vr[rc(word)]);
    core.finish_vector(rt(word), value, Context::default())
}

pub fn vperm<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let vr = &core.state.vr;
    let value = permute::permute(vr[ra(word)], vr[rb(word)], vr[rc(word)]);
    core.finish_vector(rt(word), value, Context::default())
}

/// vsldoi shift: IBM bits 22-25
fn shb(word: u32) -> u32 {
    field(word, 6, 4)
}

pub fn vsldoi<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let vr = &core.state.vr;
    let value = permute::shift_left_double(vr[ra(word)], vr[rb(word)], shb(word));
    core.finish_vector(rt(word), value, Context::default())
}

// Splats and conversions with an immediate

fn immediate_unary<M: Memory>(
    core: &mut Core<M>,
    (d, b): (usize, usize),
    value: impl FnOnce(u128, &mut Context) -> u128,
) -> ExecResult {
    let mut context = core.vector_context();
    let value = value(core.state.vr[b], &mut context);
    core.finish_vector(d, value, context)
}

pub fn vspltb<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db(word), |b, _| permute::splat_u8(b, uimm5(word)))
}

pub fn vsplth<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db(word), |b, _| permute::splat_u16(b, uimm5(word)))
}

pub fn vspltw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db(word), |b, _| permute::splat_u32(b, uimm5(word)))
}

pub fn vspltisb<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db(word), |_, _| {
        permute::splat_immediate_i8(simm5(word))
    })
}

pub fn vspltish<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db(word), |_, _| {
        permute::splat_immediate_i16(simm5(word))
    })
}

pub fn vspltisw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db(word), |_, _| {
        permute::splat_immediate_i32(simm5(word))
    })
}

pub fn vcfsx<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db(word), |b, context| {
        float::from_signed(b, uimm5(word) as i32, context)
    })
}

pub fn vcfux<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db(word), |b, context| {
        float::from_unsigned(b, uimm5(word) as i32, context)
    })
}

pub fn vctsxs<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db(word), |b, context| {
        float::to_signed(b, uimm5(word) as i32, context)
    })
}

pub fn vctuxs<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db(word), |b, context| {
        float::to_unsigned(b, uimm5(word) as i32, context)
    })
}

// Compares (classic: Rc in bit 21)

macro_rules! compare_handlers {
    ($($name:ident => $test:path;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                let (d, a, b) = dab(word);
                core.vector_compare(d, a, b, bit21(word), $test)
            }
        )*
    };
}

compare_handlers! {
    vcmpequb => compare::equal_u8;
    vcmpequh => compare::equal_u16;
    vcmpequw => compare::equal_u32;
    vcmpgtub => compare::greater_u8;
    vcmpgtuh => compare::greater_u16;
    vcmpgtuw => compare::greater_u32;
    vcmpgtsb => compare::greater_i8;
    vcmpgtsh => compare::greater_i16;
    vcmpgtsw => compare::greater_i32;
}

macro_rules! float_compare_handlers {
    ($($name:ident => $test:path;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                let (d, a, b) = dab(word);
                core.vector_float_compare(d, a, b, bit21(word), $test)
            }
        )*
    };
}

float_compare_handlers! {
    vcmpeqfp => compare::equal_float;
    vcmpgefp => compare::greater_equal_float;
    vcmpgtfp => compare::greater_float;
}

/// vcmpbfp: its record form reports "all in bounds" instead of all/none true
fn bounds<M: Memory>(core: &mut Core<M>, d: usize, a: usize, b: usize, record: bool) -> ExecResult {
    let context = core.vector_context();
    let value = compare::bounds_float(
        context.flush_lanes(core.state.vr[a]),
        context.flush_lanes(core.state.vr[b]),
    );
    core.state.vr[d] = value;
    if record {
        let field = if value == 0 {
            compare::ALL_IN_BOUNDS
        } else {
            0
        };
        core.state.set_cr_field(RECORD_FIELD, field);
    }
    Ok(Flow::Next)
}

pub fn vcmpbfp<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (d, a, b) = dab(word);
    bounds(core, d, a, b, bit21(word))
}

// Compares (VMX128: the record form is its own row)

macro_rules! compare128_handlers {
    ($($name:ident, $record_name:ident => $compare:ident $test:path;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                let (d, a, b) = dab128(word);
                core.$compare(d, a, b, word & VMX128_RECORD != 0, $test)
            }

            pub fn $record_name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                $name(core, word)
            }
        )*
    };
}

compare128_handlers! {
    vcmpeqfp128, vcmpeqfp128_record => vector_float_compare compare::equal_float;
    vcmpgefp128, vcmpgefp128_record => vector_float_compare compare::greater_equal_float;
    vcmpgtfp128, vcmpgtfp128_record => vector_float_compare compare::greater_float;
    vcmpequw128, vcmpequw128_record => vector_compare compare::equal_u32;
}

pub fn vcmpbfp128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (d, a, b) = dab128(word);
    bounds(core, d, a, b, word & VMX128_RECORD != 0)
}

pub fn vcmpbfp128_record<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    vcmpbfp128(core, word)
}

// Status register

pub fn mfvscr<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.state.vr[rt(word)] = core.state.vscr as u128;
    Ok(Flow::Next)
}

pub fn mtvscr<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.state.vscr = (core.state.vr[rb(word)] as u32) & (VSCR_NON_JAVA | VSCR_SATURATED);
    Ok(Flow::Next)
}

/// Data stream touches are cache hints
pub fn data_stream<M: Memory>(_core: &mut Core<M>, _word: u32) -> ExecResult {
    Ok(Flow::Next)
}

// Loads and stores

macro_rules! vector_loads {
    ($($name:ident => $register:expr, $load:path;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                let register: fn(u32) -> usize = $register;
                core.vector_load(word, register(word), $load)
            }
        )*
    };
}

macro_rules! vector_stores {
    ($($name:ident => $register:expr, $store:path;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                let register: fn(u32) -> usize = $register;
                core.vector_store(word, register(word), $store)
            }
        )*
    };
}

fn vd128_index(word: u32) -> usize {
    vd128(word) as usize
}

fn lvsl_load<M: Memory>(_: &mut Core<M>, address: u32) -> Result<u128, Exit> {
    Ok(load_store::shift_left_control(address))
}

fn lvsr_load<M: Memory>(_: &mut Core<M>, address: u32) -> Result<u128, Exit> {
    Ok(load_store::shift_right_control(address))
}

fn store_byte<M: Memory>(core: &mut Core<M>, address: u32, value: u128) -> Result<(), MemoryFault> {
    load_store::store_element(core, address, value, 1)
}

fn store_half<M: Memory>(core: &mut Core<M>, address: u32, value: u128) -> Result<(), MemoryFault> {
    load_store::store_element(core, address, value, 2)
}

fn store_word<M: Memory>(core: &mut Core<M>, address: u32, value: u128) -> Result<(), MemoryFault> {
    load_store::store_element(core, address, value, 4)
}

vector_loads! {
    lvx => rt, load_store::load;
    lvxl => rt, load_store::load;
    lvebx => rt, load_store::load_element;
    lvehx => rt, load_store::load_element;
    lvewx => rt, load_store::load_element;
    lvsl => rt, lvsl_load;
    lvsr => rt, lvsr_load;
    lvlx => rt, load_store::load_left;
    lvlxl => rt, load_store::load_left;
    lvrx => rt, load_store::load_right;
    lvrxl => rt, load_store::load_right;
    lvx128 => vd128_index, load_store::load;
    lvxl128 => vd128_index, load_store::load;
    lvewx128 => vd128_index, load_store::load_element;
    lvsl128 => vd128_index, lvsl_load;
    lvsr128 => vd128_index, lvsr_load;
    lvlx128 => vd128_index, load_store::load_left;
    lvlxl128 => vd128_index, load_store::load_left;
    lvrx128 => vd128_index, load_store::load_right;
    lvrxl128 => vd128_index, load_store::load_right;
}

vector_stores! {
    stvx => rt, load_store::store;
    stvxl => rt, load_store::store;
    stvebx => rt, store_byte;
    stvehx => rt, store_half;
    stvewx => rt, store_word;
    stvlx => rt, load_store::store_left;
    stvlxl => rt, load_store::store_left;
    stvrx => rt, load_store::store_right;
    stvrxl => rt, load_store::store_right;
    stvx128 => vd128_index, load_store::store;
    stvxl128 => vd128_index, load_store::store;
    stvewx128 => vd128_index, store_word;
    stvlx128 => vd128_index, load_store::store_left;
    stvlxl128 => vd128_index, load_store::store_left;
    stvrx128 => vd128_index, load_store::store_right;
    stvrxl128 => vd128_index, load_store::store_right;
}

// VMX128 with VD as a source (VS128 is the same field)

pub fn vmaddfp128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (d, a, b) = dab128(word);
    let context = core.vector_context();
    let vr = &core.state.vr;
    let value = float::multiply_add(vr[a], vr[b], vr[d], &context);
    core.finish_vector(d, value, context)
}

pub fn vmaddcfp128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (d, a, b) = dab128(word);
    let context = core.vector_context();
    let vr = &core.state.vr;
    let value = float::multiply_add(vr[a], vr[d], vr[b], &context);
    core.finish_vector(d, value, context)
}

pub fn vnmsubfp128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (d, a, b) = dab128(word);
    let context = core.vector_context();
    let vr = &core.state.vr;
    let value = float::negative_multiply_subtract(vr[a], vr[b], vr[d], &context);
    core.finish_vector(d, value, context)
}

pub fn vsel128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (d, a, b) = dab128(word);
    let vr = &core.state.vr;
    let value = permute::select(vr[a], vr[b], vr[d]);
    core.finish_vector(d, value, Context::default())
}

/// vperm128: the control register is v0-v7 (IBM bits 23-25)
pub fn vperm128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (d, a, b) = dab128(word);
    let control = field(word, 6, 3) as usize;
    let vr = &core.state.vr;
    let value = permute::permute(vr[a], vr[b], vr[control]);
    core.finish_vector(d, value, Context::default())
}

pub fn vsldoi128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (d, a, b) = dab128(word);
    let vr = &core.state.vr;
    let value = permute::shift_left_double(vr[a], vr[b], shb(word));
    core.finish_vector(d, value, Context::default())
}

pub fn vpermwi128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let control = crate::isa::fields::vperm128(word) as u32;
    immediate_unary(core, db128(word), |b, _| {
        permute::permute_words_immediate(b, control)
    })
}

/// vrlimi128 vD,vB,mask,rotate: mask in the UIMM field, rotate in IBM bits 24-25
pub fn vrlimi128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (d, b) = db128(word);
    let rotate = field(word, 6, 2);
    let value =
        permute::rotate_left_insert_words(core.state.vr[d], core.state.vr[b], uimm5(word), rotate);
    core.finish_vector(d, value, Context::default())
}

pub fn vspltw128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db128(word), |b, _| permute::splat_u32(b, uimm5(word)))
}

pub fn vspltisw128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db128(word), |_, _| {
        permute::splat_immediate_i32(simm5(word))
    })
}

/// The scale of all four VMX128 conversions is an unsigned 5-bit power of two, whatever the
/// binutils table calls it (SIMM for the signed two): as AltiVec's UIM, and 31 is everywhere in
/// the games' signed conversions, a sensible 2^-31 and a senseless "-1". As signed, Forza
/// Horizon 2's camera (fixed point, 829BD6FC, field 17) was 2^32 times too far from its car.
pub fn vcsxwfp128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db128(word), |b, context| {
        float::from_signed(b, uimm5(word) as i32, context)
    })
}

pub fn vcuxwfp128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db128(word), |b, context| {
        float::from_unsigned(b, uimm5(word) as i32, context)
    })
}

pub fn vcfpsxws128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db128(word), |b, context| {
        float::to_signed(b, uimm5(word) as i32, context)
    })
}

pub fn vcfpuxws128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    immediate_unary(core, db128(word), |b, context| {
        float::to_unsigned(b, uimm5(word) as i32, context)
    })
}

// D3D format packing (VMX128)

/// vupkd3d128 immediate 0: D3DCOLOR. Representation from XNA Math's unpack constants
/// (XM_UNPACK_FACTOR_UNSIGNED = 2^23, scale 2^23/(2^bits-1), offset -scale): an unsigned field n
/// unpacks to the float with the bits of 1.0 plus n in the low mantissa, 0x3F800000 | n, so that
/// `v * scale + offset = n / (2^bits - 1)`: NFS 8245D7A0 (a clear color) turns the result into
/// n / 255 with `v0 - v * v0`, v0 = -2^23/255 (0xC7008081) in every element. Unconfirmed: the
/// source is VB's last word (0xAARRGGBB), the result order (R, G, B, A).
const VUPKD3D_D3DCOLOR: u32 = 0;
/// vupkd3d128 immediate 4: NORMSHORT2 (4 = 1 << 2, as 12 and 20 are types 3 and 5), the inverse
/// of vpkd3d128 type 1: the two signed 16-bit halves of word 3 (high first) biased into 3.0's
/// low mantissa, `3.0 + n * 2^-22`, z = 0, w = 1. XNA Math's IdentityR3 comes from a zero this
/// way: Fable II 821A20D8 unpacks zero to (3, 3, 0, 1) and permutes it with vpermwi128 171 to
/// (z, z, z, w) = (0, 0, 0, 1), its projection matrices' last row (taken as D3DCOLOR it was
/// (1, 1, 1, 1): the occlusion pass collapsed to a point and culled the ground). Most uses
/// (Fable II 8217F168, NFS 82635760) splat w for 1.0.
const VUPKD3D_NORMSHORT2: u32 = 4;
/// vupkd3d128 immediate 16: NORMSHORT4 (16 = 4 << 2), the inverse of vpkd3d128 type 4: the four
/// signed halves of words 2 and 3 (high first), each as `3.0 + n * 2^-22`. NHL Legacy Edition
/// 83729174 unpacks zero for 3.0 in every element: the 3 of `t * t * (3 - 2 * t)` (83729258)
const VUPKD3D_NORMSHORT4: u32 = 16;
const ONE_BITS: u32 = 0x3F80_0000;
/// vupkd3d128 immediate 20: FLOAT16_4, the four halves of words 2 and 3 (high half first) to
/// (x, y, z, w) as floats — the inverse of vpkd3d128 type 5 pack 2 (20 = 5 << 2). Fable II
/// 82AAE89C unpacks a splatted half and reads word 1 back with lfs as a float; 82AAE894 loads
/// the four halves into words 2-3 (vsldoi by 8) before unpacking. Halves have no
/// infinities or NaNs (`half_to_float`).
const VUPKD3D_FLOAT16_4: u32 = 20;
/// vupkd3d128 immediate 12: FLOAT16_2, the two halves of word 3 (high half first) to x and y
/// (12 = 3 << 2, the inverse of vpkd3d128 type 3). Fable II 82A1BD08 rotates one half into
/// word 3 and reads x back as a float. z = 0 and w = 1 are assumed (Direct3D's fill of
/// two-component formats)
const VUPKD3D_FLOAT16_2: u32 = 12;
const ZERO_BITS: u32 = 0;

pub fn vupkd3d128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (d, b) = db128(word);
    let kind = uimm5(word);
    let value = match kind {
        VUPKD3D_D3DCOLOR => {
            let color = lanes::words(core.state.vr[b])[3];
            let [a, r, g, bl] = color.to_be_bytes();
            lanes::from_words([r, g, bl, a].map(|byte| ONE_BITS | byte as u32))
        }
        VUPKD3D_NORMSHORT2 => lanes::from_words(normshort2(lanes::words(core.state.vr[b])[3])),
        VUPKD3D_NORMSHORT4 => {
            let [_, _, first, second] = lanes::words(core.state.vr[b]);
            lanes::from_words([first >> 16, first, second >> 16, second].map(biased_half))
        }
        VUPKD3D_FLOAT16_2 => {
            let word = lanes::words(core.state.vr[b])[3];
            lanes::from_words([
                half_to_float((word >> 16) as u16),
                half_to_float(word as u16),
                ZERO_BITS,
                ONE_BITS,
            ])
        }
        VUPKD3D_FLOAT16_4 => {
            let [_, _, first, second] = lanes::words(core.state.vr[b]);
            lanes::from_words(
                [first >> 16, first, second >> 16, second].map(|half| half_to_float(half as u16)),
            )
        }
        _ => {
            return Err(crate::interpreter::Exit::Unimplemented {
                mnemonic: &VUPKD3D_TYPE_NAMES[kind as usize & 0x1F],
                word,
            })
        }
    };
    core.finish_vector(d, value, Context::default())
}

/// The signed low half n of `word` as `3.0 + n * 2^-22`
fn biased_half(word: u32) -> u32 {
    THREE_BITS.wrapping_add(word as u16 as i16 as i32) as u32
}

/// vupkd3d128 NORMSHORT2: `word`'s halves (high first) as `3.0 + n * 2^-22`, then 0 and 1
fn normshort2(word: u32) -> [u32; 4] {
    [
        biased_half(word >> 16),
        biased_half(word),
        ZERO_BITS,
        ONE_BITS,
    ]
}

/// vpkd3d128 data types. Derived from NFS MW's code around each use:
/// - 4 (NORMSHORT4): 8245CD8C feeds `3.0 + n * 2^-22`, n = a unit normal times 32767
///   (constant 0xBBFFFE00 = -32767 * 2^-22 in vnmsubfp with 3.0), so a field is the low
///   bits of the word: `bits - 0x40400000`, a signed 16-bit value;
/// - 0 (D3DCOLOR): 826E7CE8 feeds `3.0 + c * 255 * 2^-22` (0xB87F0000), an 8-bit field the
///   same way; byte order 0xAARRGGBB from (R, G, B, A) as vupkd3d128 unpacks it (unconfirmed);
/// - 3 (FLOAT16_2) and 5 (FLOAT16_4): 82592358 / 8263480C feed plain floats (a float read
///   from memory, no bias) and read 16-bit halves back, so a field is the float as a half
///   without infinities and NaNs (`half_to_float`);
/// - 1 (NORMSHORT2): by analogy with 4, not seen yet;
/// - 2 (NORMPACKED32): Forza Horizon 2 82F05058 feeds `3.0 + n * 2^-22` with scales
///   (-511, -511, -511, -3) (constant 82249410), so x, y and z are signed 10-bit fields and w
///   a 2-bit one; the word goes into a vertex buffer, so the fields sit as the GPU's 2:10:10:10
///   vertex format reads them, x in the low bits (unconfirmed: the order).
const VPKD3D_D3DCOLOR: u32 = 0;
const VPKD3D_NORMSHORT2: u32 = 1;
const VPKD3D_NORMPACKED32: u32 = 2;
const VPKD3D_FLOAT16_2: u32 = 3;
const VPKD3D_NORMSHORT4: u32 = 4;
const VPKD3D_FLOAT16_4: u32 = 5;
/// vpkd3d128 pack 3: with a 64-bit type, two words (`vpkd3d128`)
const VPKD3D_PACK_64_HIGH: u32 = 3;
/// 3.0: its mantissa step is 2^-22, so `3.0 + n * 2^-22` holds n in the low bits
const THREE_BITS: i32 = 0x4040_0000;

/// The field biased into the low mantissa bits of 3.0, clamped to `min..=max`.
fn biased_field(word: u32, min: i32, max: i32) -> u32 {
    (word as i32).wrapping_sub(THREE_BITS).clamp(min, max) as u32
}

/// What a type packs to: the words (the second unused for 32-bit types) and how many
type PackedWords = ([u32; 2], usize);

/// A 32-bit type's result (D3DCOLOR, NORMSHORT2, NORMPACKED32, FLOAT16_2). Its upper word is
/// zero when a 64-bit pack (pack 2 or 3) inserts two words.
fn one_word(word: u32) -> PackedWords {
    ([0, word], 1)
}

/// A 64-bit type's result (NORMSHORT4, FLOAT16_4)
fn two_words(first: u32, second: u32) -> PackedWords {
    ([first, second], 2)
}

/// D3DCOLOR: four unsigned 8-bit fields, 0xAARRGGBB from (R, G, B, A) = (x, y, z, w)
fn d3dcolor_word(x: u32, y: u32, z: u32, w: u32) -> u32 {
    let byte = |word| biased_field(word, 0, u8::MAX as i32);
    byte(w) << 24 | byte(x) << 16 | byte(y) << 8 | byte(z)
}

/// NORMPACKED32: x, y and z as signed 10-bit fields from the low bits up, w as an unsigned
/// 2-bit field on top (the GPU's 2:10:10:10 vertex format)
fn packed_10_10_10_2_word(x: u32, y: u32, z: u32, w: u32) -> u32 {
    let ten = |word| biased_field(word, -511, 511) & 0x3FF;
    biased_field(w, 0, 3) << 30 | ten(z) << 20 | ten(y) << 10 | ten(x)
}

fn short_pair(first: u32, second: u32) -> u32 {
    let field = |word| biased_field(word, -i16::MAX as i32, i16::MAX as i32) & 0xFFFF;
    field(first) << 16 | field(second)
}

fn half_pair(first: u32, second: u32) -> u32 {
    (float_to_half(first) as u32) << 16 | float_to_half(second) as u32
}

/// A FLOAT16 half to IEEE single (exact). The top exponent (31) is an ordinary one, not
/// infinities and NaNs: 0x7FFF is the largest half, 131008.0. Measured on Forza Horizon 2: the
/// sea plane (bounds beyond +-196 km) keeps its extents as halves saturated to 0x7FFF; read as
/// NaN (0x7FFFE000 stood in the model's records) every visibility compare failed and no water
/// was ever drawn. XNA Math's own conversions (xnamathconvert.inl) treat the exponent the same.
fn half_to_float(half: u16) -> u32 {
    let sign = ((half & 0x8000) as u32) << 16;
    let exponent = ((half >> 10) & 0x1F) as u32;
    let mantissa = (half & 0x3FF) as u32;
    match exponent {
        0 if mantissa == 0 => sign,
        // Subnormal: normalize (value = mantissa * 2^-24)
        0 => {
            let shift = mantissa.leading_zeros() - 21;
            sign | (113 - shift) << 23 | ((mantissa << shift) & 0x3FF) << 13
        }
        _ => sign | (exponent + 112) << 23 | mantissa << 13,
    }
}

/// Largest magnitude of a FLOAT16 half (131008.0): what anything beyond it packs to
const HALF_MAX: u16 = 0x7FFF;

/// IEEE single to a FLOAT16 half, rounding to nearest even; values past the largest half
/// (infinities and NaNs with them) saturate to it, as the format has no specials
/// (`half_to_float`).
fn float_to_half(bits: u32) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x7F_FFFF;
    if exponent == 0xFF {
        return sign | HALF_MAX;
    }
    let round = |value: u32, shift: u32| {
        let (kept, rest, halfway) = (value >> shift, value & ((1 << shift) - 1), 1 << (shift - 1));
        kept + (rest > halfway || (rest == halfway && kept & 1 == 1)) as u32
    };
    let biased = exponent - 127 + 15;
    if biased > 0x1F {
        return sign | HALF_MAX;
    }
    if biased <= 0 {
        // A subnormal half: units of 2^-24
        if biased < -10 {
            return sign;
        }
        return sign | round(mantissa | 0x80_0000, (14 - biased) as u32) as u16;
    }
    // A carry out of the mantissa steps the exponent; past the top one it saturates
    sign | round((biased as u32) << 23 | mantissa, 13).min(HALF_MAX as u32) as u16
}

/// vpkd3d128 vD,vB,type,pack,shift: packs vB into `pack` words (1: 32 bits, 2 or 3: 64 bits),
/// put at the end of a vector, rotated left by `shift` words and inserted into vD. NFS MW uses
/// pack 1 shift 3 and pack 2 shift 2, then reads words 0 (and 1), which fixes this placement
/// for them. Pack 3 places two words the same way: Fallout: New Vegas turns floats into halves
/// eight at a time (824596F4), `5,2,2` of the first four then `5,3,0` of the next four into
/// the same register, so the second pair is words 2 and 3. Red Dead Redemption uses D3DCOLOR
/// (a 32-bit type) with pack 2 shift 2 (82942578) and pack 3 shift 0 (8239939C) on `-1` to
/// zero two words of an all-ones vector mask (`[0, 0, -1, -1]` and `[-1, -1, 0, 0]`), where
/// the 32-bit packed word sits in the lower word of the 64-bit pair with zero above it.
pub fn vpkd3d128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (d, b) = db128(word);
    let (kind, pack, shift) = (field(word, 18, 3), field(word, 16, 2), field(word, 6, 2));
    let [x, y, z, w] = lanes::words(core.state.vr[b]);
    let (packed, len) = match kind {
        VPKD3D_D3DCOLOR => one_word(d3dcolor_word(x, y, z, w)),
        VPKD3D_NORMSHORT2 => one_word(short_pair(x, y)),
        VPKD3D_NORMPACKED32 => one_word(packed_10_10_10_2_word(x, y, z, w)),
        VPKD3D_FLOAT16_2 => one_word(half_pair(x, y)),
        VPKD3D_NORMSHORT4 => two_words(short_pair(x, y), short_pair(z, w)),
        VPKD3D_FLOAT16_4 => two_words(half_pair(x, y), half_pair(z, w)),
        _ => {
            return Err(crate::interpreter::Exit::Unimplemented {
                mnemonic: &VPKD3D_TYPE_NAMES[kind as usize],
                word,
            })
        }
    };
    let words_written = match pack {
        1 if len == 1 => 1,
        2 | VPKD3D_PACK_64_HIGH => 2,
        _ => {
            return Err(crate::interpreter::Exit::Unimplemented {
                mnemonic: &"vpkd3d128 pack size other than the type's",
                word,
            });
        }
    };
    let mut value = lanes::words(core.state.vr[d]);
    let start = 4 - words_written;
    let slice = &packed[2 - words_written..];
    for (index, &packed_word) in slice.iter().enumerate() {
        value[(start + index + 4 - shift as usize) % 4] = packed_word;
    }
    core.finish_vector(d, lanes::from_words(value), Context::default())
}

static VPKD3D_TYPE_NAMES: [&str; 8] = [
    "vpkd3d128 type 0",
    "vpkd3d128 type 1",
    "vpkd3d128 type 2",
    "vpkd3d128 type 3",
    "vpkd3d128 type 4",
    "vpkd3d128 type 5",
    "vpkd3d128 type 6",
    "vpkd3d128 type 7",
];

/// Names reported for unpack types without an implementation yet
static VUPKD3D_TYPE_NAMES: [&str; 32] = [
    "vupkd3d128 type 0",
    "vupkd3d128 type 1",
    "vupkd3d128 type 2",
    "vupkd3d128 type 3",
    "vupkd3d128 type 4",
    "vupkd3d128 type 5",
    "vupkd3d128 type 6",
    "vupkd3d128 type 7",
    "vupkd3d128 type 8",
    "vupkd3d128 type 9",
    "vupkd3d128 type 10",
    "vupkd3d128 type 11",
    "vupkd3d128 type 12",
    "vupkd3d128 type 13",
    "vupkd3d128 type 14",
    "vupkd3d128 type 15",
    "vupkd3d128 type 16",
    "vupkd3d128 type 17",
    "vupkd3d128 type 18",
    "vupkd3d128 type 19",
    "vupkd3d128 type 20",
    "vupkd3d128 type 21",
    "vupkd3d128 type 22",
    "vupkd3d128 type 23",
    "vupkd3d128 type 24",
    "vupkd3d128 type 25",
    "vupkd3d128 type 26",
    "vupkd3d128 type 27",
    "vupkd3d128 type 28",
    "vupkd3d128 type 29",
    "vupkd3d128 type 30",
    "vupkd3d128 type 31",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_round_to_nearest_even() {
        assert_eq!(float_to_half(1.0f32.to_bits()), 0x3C00);
        assert_eq!(float_to_half((-2.5f32).to_bits()), 0xC100);
        assert_eq!(float_to_half(65504.0f32.to_bits()), 0x7BFF);
        assert_eq!(float_to_half(65520.0f32.to_bits()), 0x7C00);
        assert_eq!(float_to_half(2f32.powi(-24).to_bits()), 0x0001);
        assert_eq!(float_to_half(2f32.powi(-14).to_bits()), 0x0400);
        assert_eq!(float_to_half((1.0f32 + 2f32.powi(-11)).to_bits()), 0x3C00);
        assert_eq!(float_to_half(f32::NAN.to_bits()) & 0x7C00, 0x7C00);
    }

    #[test]
    fn halves_unpack_exactly() {
        assert_eq!(f32::from_bits(half_to_float(0x3C00)), 1.0);
        assert_eq!(f32::from_bits(half_to_float(0xC100)), -2.5);
        assert_eq!(f32::from_bits(half_to_float(0x0001)), 2f32.powi(-24));
        // The top exponent is an ordinary one: no infinities or NaNs
        assert_eq!(f32::from_bits(half_to_float(0x7C00)), 65536.0);
        assert_eq!(f32::from_bits(half_to_float(0x7FFF)), 131008.0);
        assert_eq!(f32::from_bits(half_to_float(0xFFFF)), -131008.0);
        // Every half survives the round trip
        for half in 0..=u16::MAX {
            assert_eq!(float_to_half(half_to_float(half)), half, "{half:#06x}");
        }
        // Beyond the largest half, infinities and NaNs: saturated
        assert_eq!(float_to_half(200_000f32.to_bits()), 0x7FFF);
        assert_eq!(float_to_half((-200_000f32).to_bits()), 0xFFFF);
        assert_eq!(float_to_half(131_072f32.to_bits()), 0x7FFF);
        assert_eq!(float_to_half(f32::INFINITY.to_bits()), 0x7FFF);
        assert_eq!(float_to_half(f32::NAN.to_bits()) & 0x7FFF, 0x7FFF);
    }

    #[test]
    fn normshort4_takes_the_fields_from_three_plus_n_steps() {
        // NFS 8245CD8C: 3.0 + n * 2^-22 for n = 32767, -32767, 0, 1 (and one out of range)
        let biased = |n: i32| (0x4040_0000 + n) as u32;
        assert_eq!(short_pair(biased(32767), biased(-32767)), 0x7FFF_8001);
        assert_eq!(short_pair(biased(0), biased(1)), 0x0000_0001);
        assert_eq!(short_pair(biased(40000), biased(-40000)), 0x7FFF_8001);
        assert_eq!(biased_field(biased(300), 0, 255), 255);
    }
    #[test]
    fn normshort2_of_zero_is_identity_row_material() {
        // Fable II 821A20D8: zero unpacks to (3, 3, 0, 1); (z, z, z, w) is (0, 0, 0, 1)
        let values = normshort2(0).map(f32::from_bits);
        assert_eq!(values, [3.0, 3.0, 0.0, 1.0]);
        // The inverse of vpkd3d128's NORMSHORT2 fields
        let unpacked = normshort2(0x7FFF_8001);
        assert_eq!(short_pair(unpacked[0], unpacked[1]), 0x7FFF_8001);
    }
    use crate::isa::fields::vb128;

    #[test]
    fn d3dcolor_unpacks_into_the_mantissa_of_one() {
        assert_eq!(f32::from_bits(ONE_BITS), 1.0);
        let unpacked = lanes::words(lanes::from_words([
            ONE_BITS | 0xFF,
            ONE_BITS,
            ONE_BITS,
            ONE_BITS,
        ]));
        // 1.0 + 255 * 2^-23, scaled by 2^23/255 and offset back, is 1.0 (XNA Math)
        let scale = (1u32 << 23) as f32 / 255.0;
        let value = f32::from_bits(unpacked[0]) * scale - scale;
        assert!((value - 1.0).abs() < 1e-3);
    }

    #[test]
    fn vmx128_fields_reach_high_registers() {
        // VD = 100 (0b11_00100): low bits in 21-25, high bits in 2-3
        let word = (4 << 21) | (0b11 << 2) | (5 << 11) | 0b11;
        assert_eq!(vd128(word), 100);
        assert_eq!(vb128(word), 0x65);
    }
}
