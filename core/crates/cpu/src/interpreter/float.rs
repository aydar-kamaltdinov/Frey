//! Floating point (PowerPC Book I v2.02, chapter 4) on host f64.
//!
//! Exact where the host gives the same IEEE result: add, subtract, multiply, divide, square root,
//! fused multiply-add (`f64::mul_add`), conversions. Known gaps, kept deliberately small for now:
//! - FPSCR exception and FPRF bits are not tracked; FPCC is set by compares, RN is honoured by
//!   the integer conversions; record forms copy FPSCR[0:3] to CR1 as specified.
//! - Single-precision arithmetic rounds the double result to single (double rounding can differ
//!   from the hardware in the last bit for inputs that are not single values).
//! - Reciprocal estimates (fre, fres, frsqrte) return the exact value, which is within the
//!   architected error bound but not bit-identical to Xenon's tables.

use super::{Core, ExecResult, Flow};
use crate::isa::fields::{bit31, crfd, crfs, field, ra, rb, rc, rt, simm16};
use crate::memory::Memory;
use crate::state::cr;

/// FPSCR fields (IBM bit numbers of the 32-bit register)
mod fpscr {
    /// FPCC: FL, FG, FE, FU (bits 16-19)
    pub const FPCC_SHIFT: u32 = 12;
    pub const FPCC_MASK: u32 = 0xF << FPCC_SHIFT;
    /// Rounding mode RN (bits 30-31)
    pub const RN_MASK: u32 = 0x3;
    pub const RN_NEAREST: u32 = 0;
    pub const RN_ZERO: u32 = 1;
    pub const RN_POSITIVE: u32 = 2;
    pub const RN_NEGATIVE: u32 = 3;
    /// FX, FEX, VX, OX: what a record form copies to CR1
    pub const SUMMARY_SHIFT: u32 = 28;
    /// Field count and width for mtfsf / mtfsfi / mcrfs
    pub const FIELDS: u32 = 8;
    pub const FIELD_BITS: u32 = 4;
}

/// CR field that floating-point record forms set
const RECORD_FIELD: u32 = 1;
/// mtfsf field mask: IBM bits 7-14
const FM_SHIFT: u32 = 17;
const FM_WIDTH: u32 = 8;
/// mtfsfi immediate: IBM bits 16-19
const U_SHIFT: u32 = 12;
const U_WIDTH: u32 = 4;

impl<M: Memory> Core<'_, M> {
    fn fpr(&self, index: usize) -> f64 {
        self.state.fpr[index]
    }

    fn finish_float(&mut self, word: u32, value: f64) -> ExecResult {
        self.state.fpr[rt(word)] = value;
        if bit31(word) {
            let summary = self.state.fpscr >> fpscr::SUMMARY_SHIFT;
            self.state.set_cr_field(RECORD_FIELD, summary);
        }
        Ok(Flow::Next)
    }

    fn rounding_mode(&self) -> u32 {
        self.state.fpscr & fpscr::RN_MASK
    }

    fn effective_address_d(&self, word: u32) -> u32 {
        self.effective_address(self.gpr_or_zero(ra(word)).wrapping_add(simm16(word) as u64))
    }

    fn effective_address_x(&self, word: u32) -> u32 {
        self.effective_address(self.gpr_or_zero(ra(word)).wrapping_add(self.gpr(rb(word))))
    }
}

fn single(value: f64) -> f64 {
    value as f32 as f64
}

/// The first NaN of `operands` in operand order (frA, frB, frC), quieted: what an arithmetic
/// instruction with NaN operands returns (Book I 4.3.6). Explicit, as host instructions order
/// NaNs their own way (ARM: signaling first, an FMADD's addend first) and compilers commute
/// operands.
fn first_nan(operands: &[f64]) -> Option<f64> {
    const QUIET: u64 = 1 << 51;
    operands
        .iter()
        .find(|value| value.is_nan())
        .map(|value| f64::from_bits(value.to_bits() | QUIET))
}

/// `operation` unless an operand is a NaN (operands in frA, frB, frC order)
fn propagate(operands: &[f64], operation: impl FnOnce() -> f64) -> f64 {
    first_nan(operands).unwrap_or_else(operation)
}

/// fnmadd / fnmsub: the result negated, but a NaN passes with its sign as it is (Book I:
/// "QNaNs propagate with no effect on their sign bit"). Negating with Rust's `-` left the
/// NaN's sign to the compiler's choice of instruction (FNMADD negates NaN operands).
fn negate_unless_nan(value: f64) -> f64 {
    if value.is_nan() {
        value
    } else {
        -value
    }
}

// Loads and stores

fn load_single<M: Memory>(core: &mut Core<M>, word: u32, address: u32, update: bool) -> ExecResult {
    let bits = core.memory.read_u32(address)?;
    core.state.fpr[rt(word)] = f32::from_bits(bits) as f64;
    if update {
        core.set_gpr(ra(word), address as u64);
    }
    Ok(Flow::Next)
}

fn load_double<M: Memory>(core: &mut Core<M>, word: u32, address: u32, update: bool) -> ExecResult {
    let bits = core.memory.read_u64(address)?;
    core.state.fpr[rt(word)] = f64::from_bits(bits);
    if update {
        core.set_gpr(ra(word), address as u64);
    }
    Ok(Flow::Next)
}

fn store_single<M: Memory>(
    core: &mut Core<M>,
    word: u32,
    address: u32,
    update: bool,
) -> ExecResult {
    let bits = (core.fpr(rt(word)) as f32).to_bits();
    core.memory.write_u32(address, bits)?;
    if update {
        core.set_gpr(ra(word), address as u64);
    }
    Ok(Flow::Next)
}

fn store_double<M: Memory>(
    core: &mut Core<M>,
    word: u32,
    address: u32,
    update: bool,
) -> ExecResult {
    core.memory
        .write_u64(address, core.fpr(rt(word)).to_bits())?;
    if update {
        core.set_gpr(ra(word), address as u64);
    }
    Ok(Flow::Next)
}

macro_rules! float_accesses {
    ($($name:ident => $access:ident, $address:ident, $update:literal;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                let address = core.$address(word);
                $access(core, word, address, $update)
            }
        )*
    };
}

float_accesses! {
    lfs => load_single, effective_address_d, false;
    lfsu => load_single, effective_address_d, true;
    lfd => load_double, effective_address_d, false;
    lfdu => load_double, effective_address_d, true;
    stfs => store_single, effective_address_d, false;
    stfsu => store_single, effective_address_d, true;
    stfd => store_double, effective_address_d, false;
    stfdu => store_double, effective_address_d, true;
    lfsx => load_single, effective_address_x, false;
    lfsux => load_single, effective_address_x, true;
    lfdx => load_double, effective_address_x, false;
    lfdux => load_double, effective_address_x, true;
    stfsx => store_single, effective_address_x, false;
    stfsux => store_single, effective_address_x, true;
    stfdx => store_double, effective_address_x, false;
    stfdux => store_double, effective_address_x, true;
}

/// Stores the low word of the FPR bits (the result of fctiw).
pub fn stfiwx<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let address = core.effective_address_x(word);
    core.memory
        .write_u32(address, core.fpr(rt(word)).to_bits() as u32)?;
    Ok(Flow::Next)
}

// Arithmetic

macro_rules! binary {
    ($($name:ident => |$a:ident, $b:ident| $body:expr;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                let $a = core.fpr(ra(word));
                let $b = core.fpr(rb(word));
                core.finish_float(word, $body)
            }
        )*
    };
}

binary! {
    fadd => |a, b| propagate(&[a, b], || a + b);
    fsub => |a, b| propagate(&[a, b], || a - b);
    fdiv => |a, b| propagate(&[a, b], || a / b);
    fadds => |a, b| single(propagate(&[a, b], || a + b));
    fsubs => |a, b| single(propagate(&[a, b], || a - b));
    fdivs => |a, b| single(propagate(&[a, b], || a / b));
}

/// Multiplies take FRA and FRC
pub fn fmul<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (a, c) = (core.fpr(ra(word)), core.fpr(rc(word)));
    core.finish_float(word, propagate(&[a, c], || a * c))
}

pub fn fmuls<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (a, c) = (core.fpr(ra(word)), core.fpr(rc(word)));
    core.finish_float(word, single(propagate(&[a, c], || a * c)))
}

macro_rules! fused {
    ($($name:ident => |$a:ident, $c:ident, $b:ident| $body:expr;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                let $a = core.fpr(ra(word));
                let $c = core.fpr(rc(word));
                let $b = core.fpr(rb(word));
                core.finish_float(word, $body)
            }
        )*
    };
}

fused! {
    fmadd => |a, c, b| propagate(&[a, b, c], || a.mul_add(c, b));
    fmsub => |a, c, b| propagate(&[a, b, c], || a.mul_add(c, -b));
    fnmadd => |a, c, b| negate_unless_nan(propagate(&[a, b, c], || a.mul_add(c, b)));
    fnmsub => |a, c, b| negate_unless_nan(propagate(&[a, b, c], || a.mul_add(c, -b)));
    fmadds => |a, c, b| single(propagate(&[a, b, c], || a.mul_add(c, b)));
    fmsubs => |a, c, b| single(propagate(&[a, b, c], || a.mul_add(c, -b)));
    fnmadds => |a, c, b| single(negate_unless_nan(propagate(&[a, b, c], || a.mul_add(c, b))));
    fnmsubs => |a, c, b| single(negate_unless_nan(propagate(&[a, b, c], || a.mul_add(c, -b))));
    fsel => |a, c, b| if a >= 0.0 { c } else { b };
}

macro_rules! unary {
    ($($name:ident => |$b:ident| $body:expr;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                let $b = core.fpr(rb(word));
                core.finish_float(word, $body)
            }
        )*
    };
}

unary! {
    fsqrt => |b| b.sqrt();
    fsqrts => |b| single(b.sqrt());
    fre => |b| 1.0 / b;
    fres => |b| single(1.0 / b);
    frsqrte => |b| 1.0 / b.sqrt();
    frsqrtes => |b| single(1.0 / b.sqrt());
    frsp => |b| single(b);
    fmr => |b| b;
    fneg => |b| f64::from_bits(b.to_bits() ^ (1 << 63));
    fabs => |b| f64::from_bits(b.to_bits() & !(1 << 63));
    fnabs => |b| f64::from_bits(b.to_bits() | (1 << 63));
    fcfid => |b| b.to_bits() as i64 as f64;
}

// Conversions to integer

/// Rounds by the FPSCR mode (or toward zero), saturating; NaN converts to the minimum.
fn round(value: f64, mode: u32) -> f64 {
    match mode {
        fpscr::RN_ZERO => value.trunc(),
        fpscr::RN_POSITIVE => value.ceil(),
        fpscr::RN_NEGATIVE => value.floor(),
        fpscr::RN_NEAREST => value.round_ties_even(),
        _ => unreachable!("RN is two bits"),
    }
}

fn to_word(value: f64, mode: u32) -> u64 {
    if value.is_nan() {
        return i32::MIN as u32 as u64;
    }
    // `as` saturates, which is the architected result for out-of-range values
    round(value, mode) as i32 as u32 as u64
}

fn to_doubleword(value: f64, mode: u32) -> u64 {
    if value.is_nan() {
        return i64::MIN as u64;
    }
    round(value, mode) as i64 as u64
}

pub fn fctiw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let bits = to_word(core.fpr(rb(word)), core.rounding_mode());
    core.finish_float(word, f64::from_bits(bits))
}

pub fn fctiwz<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let bits = to_word(core.fpr(rb(word)), fpscr::RN_ZERO);
    core.finish_float(word, f64::from_bits(bits))
}

pub fn fctid<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let bits = to_doubleword(core.fpr(rb(word)), core.rounding_mode());
    core.finish_float(word, f64::from_bits(bits))
}

pub fn fctidz<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let bits = to_doubleword(core.fpr(rb(word)), fpscr::RN_ZERO);
    core.finish_float(word, f64::from_bits(bits))
}

// Compare and status

fn compare<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let a = core.fpr(ra(word));
    let b = core.fpr(rb(word));
    let value = match a.partial_cmp(&b) {
        Some(std::cmp::Ordering::Less) => cr::LT,
        Some(std::cmp::Ordering::Greater) => cr::GT,
        Some(std::cmp::Ordering::Equal) => cr::EQ,
        None => cr::UN,
    };
    core.state.set_cr_field(crfd(word), value);
    core.state.fpscr = (core.state.fpscr & !fpscr::FPCC_MASK) | (value << fpscr::FPCC_SHIFT);
    Ok(Flow::Next)
}

pub fn fcmpu<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    compare(core, word)
}

pub fn fcmpo<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    compare(core, word)
}

pub fn mffs<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let value = f64::from_bits(core.state.fpscr as u64);
    core.finish_float(word, value)
}

fn field_shift(field_index: u32) -> u32 {
    (fpscr::FIELDS - 1 - field_index) * fpscr::FIELD_BITS
}

pub fn mtfsf<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let fields = field(word, FM_SHIFT, FM_WIDTH);
    let source = core.fpr(rb(word)).to_bits() as u32;
    let mask = (0..fpscr::FIELDS)
        .filter(|index| fields & (0x80 >> index) != 0)
        .fold(0u32, |mask, index| mask | (0xF << field_shift(index)));
    core.state.fpscr = (core.state.fpscr & !mask) | (source & mask);
    if bit31(word) {
        core.state
            .set_cr_field(RECORD_FIELD, core.state.fpscr >> fpscr::SUMMARY_SHIFT);
    }
    Ok(Flow::Next)
}

pub fn mtfsfi<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let shift = field_shift(crfd(word));
    let value = field(word, U_SHIFT, U_WIDTH);
    core.state.fpscr = (core.state.fpscr & !(0xF << shift)) | (value << shift);
    if bit31(word) {
        core.state
            .set_cr_field(RECORD_FIELD, core.state.fpscr >> fpscr::SUMMARY_SHIFT);
    }
    Ok(Flow::Next)
}

fn set_fpscr_bit<M: Memory>(core: &mut Core<M>, word: u32, value: bool) -> ExecResult {
    let mask = 1u32 << (31 - field(word, 21, 5));
    if value {
        core.state.fpscr |= mask;
    } else {
        core.state.fpscr &= !mask;
    }
    if bit31(word) {
        core.state
            .set_cr_field(RECORD_FIELD, core.state.fpscr >> fpscr::SUMMARY_SHIFT);
    }
    Ok(Flow::Next)
}

pub fn mtfsb0<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    set_fpscr_bit(core, word, false)
}

pub fn mtfsb1<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    set_fpscr_bit(core, word, true)
}

/// Copies an FPSCR field to a CR field (exception bits are not tracked, so none to clear).
pub fn mcrfs<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let value = (core.state.fpscr >> field_shift(crfs(word))) & 0xF;
    core.state.set_cr_field(crfd(word), value);
    Ok(Flow::Next)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_conversion_rounds_by_mode_and_saturates() {
        assert_eq!(to_word(2.5, fpscr::RN_NEAREST), 2);
        assert_eq!(to_word(-2.5, fpscr::RN_NEGATIVE) as u32, (-3i32) as u32);
        assert_eq!(to_word(3e10, fpscr::RN_ZERO), 0x7FFF_FFFF);
        assert_eq!(to_word(f64::NAN, fpscr::RN_ZERO), 0x8000_0000);
    }
}
