// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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
pub(crate) mod fpscr {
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

const DOUBLE_FRACTION_BITS: u32 = 52;
const DOUBLE_EXPONENT_MASK: u64 = 0x7FF;
const SINGLE_FRACTION_MASK: u32 = 0x7F_FFFF;
/// The fraction lies 29 bits higher in a double than in a single
const FRACTION_WIDTH_DIFFERENCE: u32 = 29;

/// lfs: the single's bits widened as the book says (Book I 4.6.2). The same value, and a NaN
/// keeps its quiet bit: the host's conversion makes a signaling NaN quiet, which changed data
/// games copy through FPRs with lfs and stfs (any word 7F800001-7FBFFFFF, FF800001-FFBFFFFF).
pub(crate) fn single_bits_to_double(bits: u32) -> f64 {
    let value = f32::from_bits(bits);
    if !value.is_nan() {
        return value as f64;
    }
    let sign = u64::from(bits >> 31) << 63;
    let exponent = DOUBLE_EXPONENT_MASK << DOUBLE_FRACTION_BITS;
    let fraction = u64::from(bits & SINGLE_FRACTION_MASK) << FRACTION_WIDTH_DIFFERENCE;
    f64::from_bits(sign | exponent | fraction)
}

/// stfs: a NaN narrowed by selection (Book I 4.6.3): sign, the exponent's top bit and the next
/// 30 bits, so a signaling NaN stays signaling (the host's conversion makes it quiet, which
/// changed data games copy through FPRs). Other values are rounded to single in the FPSCR
/// mode, as the JIT's FCVT does. The book selects bits for them too (truncating), which differs
/// only for doubles a single cannot hold, stored without frsp first: rare in game code (7 of
/// 48,000 stfs in NHL), and exact selection made every stfs in the JIT about twice as costly.
pub(crate) fn double_to_single_bits(value: f64, mode: u32) -> u32 {
    if value.is_nan() {
        let bits = value.to_bits();
        let top = (bits >> 32) as u32 & 0xC000_0000;
        return top | ((bits >> FRACTION_WIDTH_DIFFERENCE) as u32 & 0x3FFF_FFFF);
    }
    (single_rounded(value, mode) as f32).to_bits()
}

fn load_single<M: Memory>(core: &mut Core<M>, word: u32, address: u32, update: bool) -> ExecResult {
    let bits = u32::from_be_bytes(core.memory.load_array(address)?);
    core.state.fpr[rt(word)] = single_bits_to_double(bits);
    if update {
        core.set_gpr(ra(word), address as u64);
    }
    Ok(Flow::Next)
}

fn load_double<M: Memory>(core: &mut Core<M>, word: u32, address: u32, update: bool) -> ExecResult {
    let bits = u64::from_be_bytes(core.memory.load_array(address)?);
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
    let bits = double_to_single_bits(core.fpr(rt(word)), core.rounding_mode());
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
    ($($name:ident => |$core:ident, $a:ident, $b:ident| $body:expr;)*) => {
        $(
            pub fn $name<M: Memory>($core: &mut Core<M>, word: u32) -> ExecResult {
                let $a = $core.fpr(ra(word));
                let $b = $core.fpr(rb(word));
                let value = $body;
                $core.finish_float(word, value)
            }
        )*
    };
}

// The arithmetic rounds as FPSCR[RN] says (Book I 4.6.5.1): rounded to nearest by the host,
// then moved one step by the sign of the exact error when the mode is directed. Fused
// multiply-adds still round to nearest (their error is not exact in f64).

binary! {
    fadd => |core, a, b| propagate(&[a, b], || rounded_add(a, b, core.rounding_mode()));
    fsub => |core, a, b| propagate(&[a, b], || rounded_add(a, -b, core.rounding_mode()));
    fdiv => |core, a, b| propagate(&[a, b], || rounded_divide(a, b, core.rounding_mode()));
    fadds => |core, a, b| single_rounded(propagate(&[a, b], || rounded_add(a, b, core.rounding_mode())), core.rounding_mode());
    fsubs => |core, a, b| single_rounded(propagate(&[a, b], || rounded_add(a, -b, core.rounding_mode())), core.rounding_mode());
    fdivs => |core, a, b| single_rounded(propagate(&[a, b], || rounded_divide(a, b, core.rounding_mode())), core.rounding_mode());
}

/// Multiplies take FRA and FRC
pub fn fmul<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (a, c) = (core.fpr(ra(word)), core.fpr(rc(word)));
    let mode = core.rounding_mode();
    core.finish_float(word, propagate(&[a, c], || rounded_multiply(a, c, mode)))
}

pub fn fmuls<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let (a, c) = (core.fpr(ra(word)), core.fpr(rc(word)));
    let mode = core.rounding_mode();
    core.finish_float(
        word,
        single_rounded(propagate(&[a, c], || rounded_multiply(a, c, mode)), mode),
    )
}

/// FPSCR[RN]
const ROUND_NEAREST: u32 = 0;
const ROUND_TOWARD_ZERO: u32 = 1;
const ROUND_UP: u32 = 2;
const ROUND_DOWN: u32 = 3;

/// `nearest` (an operation on finite operands rounded to nearest) in rounding mode `mode`,
/// given `error`, a value with the sign of (exact result - nearest)
fn directed(nearest: f64, error: f64, mode: u32) -> f64 {
    if mode == ROUND_NEAREST || nearest.is_nan() {
        return nearest;
    }
    if nearest.is_infinite() {
        // Overflow: directed modes stop at the largest finite value on their side
        let largest = f64::MAX.copysign(nearest);
        return match mode {
            ROUND_TOWARD_ZERO => largest,
            ROUND_UP if nearest < 0.0 => largest,
            ROUND_DOWN if nearest > 0.0 => largest,
            _ => nearest,
        };
    }
    match mode {
        ROUND_UP if error > 0.0 => nearest.next_up(),
        ROUND_DOWN if error < 0.0 => nearest.next_down(),
        ROUND_TOWARD_ZERO if nearest != 0.0 && error != 0.0 && (error < 0.0) != (nearest < 0.0) => {
            if nearest > 0.0 {
                nearest.next_down()
            } else {
                nearest.next_up()
            }
        }
        _ => nearest,
    }
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_part = sum - a;
    let error = (a - (sum - b_part)) + (b - b_part);
    (sum, error)
}

fn rounded_add(a: f64, b: f64, mode: u32) -> f64 {
    let sum = a + b;
    if mode == ROUND_NEAREST || !a.is_finite() || !b.is_finite() {
        return sum;
    }
    if sum == 0.0 && mode == ROUND_DOWN && a.is_sign_negative() != b.is_sign_negative() {
        return -0.0;
    }
    // TwoSum: the exact error of the rounded sum
    let error = if sum.is_finite() {
        two_sum(a, b).1
    } else {
        0.0
    };
    directed(sum, error, mode)
}

/// Sign of the exact difference a*c - (high + low), where high is the rounded
/// sum and low its exact residual. Only the sign matters to directed rounding.
fn product_error(a: f64, c: f64, high: f64, low: f64) -> f64 {
    // A 106-bit product can have bits below the subnormal range only in the
    // first 53 normal binades or below. Outside that range a tie is exact.
    const TINY_LIMIT: f64 = f64::MIN_POSITIVE * (1u64 << f64::MANTISSA_DIGITS) as f64;
    const SCALE: f64 = (1u128 << (2 * f64::MANTISSA_DIGITS)) as f64;
    let difference = a.mul_add(c, -high);
    if difference != low || high.abs() > TINY_LIMIT {
        return difference - low;
    }
    // A nonzero product may be smaller than even half a subnormal. A zero
    // high part means the entire sum is zero (both addends are representable).
    if high == 0.0 {
        return if a == 0.0 || c == 0.0 {
            0.0
        } else {
            a.signum() * c.signum()
        };
    }
    // Near cancellation the product has at most 106 significant bits. Its
    // difference from high can underflow before the comparison to low. Scale
    // all terms exactly to expose those bits. Here a*c is close to high and
    // neither factor can exceed 2^105 even with a minimum subnormal partner.
    (a * SCALE).mul_add(c, -(high * SCALE)) - low * SCALE
}

fn rounded_multiply(a: f64, b: f64, mode: u32) -> f64 {
    let product = a * b;
    if mode == ROUND_NEAREST || !a.is_finite() || !b.is_finite() {
        return product;
    }
    let error = if product.is_finite() {
        product_error(a, b, product, 0.0)
    } else {
        0.0
    };
    directed(product, error, mode)
}

fn rounded_divide(a: f64, b: f64, mode: u32) -> f64 {
    let quotient = a / b;
    if mode == ROUND_NEAREST || !a.is_finite() || !b.is_finite() || b == 0.0 {
        return quotient;
    }
    // The sign of (a - q*b) divided by the sign of b is the error's sign.
    let remainder = if quotient.is_finite() {
        product_error(-quotient, b, -a, 0.0)
    } else {
        0.0
    };
    directed(quotient, remainder * b.signum(), mode)
}

fn rounded_sqrt(b: f64, mode: u32) -> f64 {
    let root = b.sqrt();
    if mode == ROUND_NEAREST || !root.is_finite() || root == 0.0 {
        return root;
    }
    directed(root, product_error(-root, root, -b, 0.0), mode)
}

/// To single precision in rounding mode `mode`. A directed double result rounded again the
/// same way is the directed single result (it lies between the exact value and it)
fn single_rounded(value: f64, mode: u32) -> f64 {
    let nearest = value as f32;
    if mode == ROUND_NEAREST || value.is_nan() || nearest as f64 == value {
        return nearest as f64;
    }
    if nearest.is_infinite() && value.is_finite() {
        let largest = f32::MAX.copysign(nearest);
        return match mode {
            ROUND_TOWARD_ZERO => largest,
            ROUND_UP if nearest < 0.0 => largest,
            ROUND_DOWN if nearest > 0.0 => largest,
            _ => nearest,
        } as f64;
    }
    let error = value - nearest as f64;
    let result = match mode {
        ROUND_UP if error > 0.0 => nearest.next_up(),
        ROUND_DOWN if error < 0.0 => nearest.next_down(),
        ROUND_TOWARD_ZERO if (error < 0.0) != (nearest < 0.0) && nearest != 0.0 => {
            if nearest > 0.0 {
                nearest.next_down()
            } else {
                nearest.next_up()
            }
        }
        _ => nearest,
    };
    result as f64
}

macro_rules! fused {
    ($($name:ident => |$core:ident, $a:ident, $c:ident, $b:ident| $body:expr;)*) => {
        $(
            pub fn $name<M: Memory>($core: &mut Core<M>, word: u32) -> ExecResult {
                let $a = $core.fpr(ra(word));
                let $c = $core.fpr(rc(word));
                let $b = $core.fpr(rb(word));
                let value = $body;
                $core.finish_float(word, value)
            }
        )*
    };
}

fn rounded_fma(a: f64, c: f64, b: f64, mode: u32) -> f64 {
    let nearest = a.mul_add(c, b);
    if mode == ROUND_NEAREST || !a.is_finite() || !c.is_finite() || !b.is_finite() {
        return nearest;
    }
    if !nearest.is_finite() {
        return directed(nearest, 0.0, mode);
    }
    // Compare a*c with the exact difference nearest - b. If this difference
    // overflows, all three terms are large enough to halve without losing bits.
    let (high, low) = two_sum(nearest, -b);
    let error = if high.is_finite() {
        product_error(a, c, high, low)
    } else {
        let (high, low) = two_sum(nearest * 0.5, -b * 0.5);
        product_error(a * 0.5, c, high, low)
    };
    // Only an exact cancellation gets the sign chosen by round-down.
    if nearest == 0.0
        && error == 0.0
        && mode == ROUND_DOWN
        && (a.is_sign_negative() ^ c.is_sign_negative()) != b.is_sign_negative()
    {
        return -0.0;
    }
    directed(nearest, error, mode)
}

fn rounded_fcfid(value: i64, mode: u32) -> f64 {
    let nearest = value as f64;
    if mode == ROUND_NEAREST {
        return nearest;
    }
    // If `value` rounded up to 2^63, `nearest as i64` saturates to i64::MAX, so exact < nearest.
    let error = if nearest == 9_223_372_036_854_775_808.0 {
        -1.0
    } else {
        (value as i128 - (nearest as i64) as i128) as f64
    };
    directed(nearest, error, mode)
}

fused! {
    fmadd => |core, a, c, b| propagate(&[a, b, c], || rounded_fma(a, c, b, core.rounding_mode()));
    fmsub => |core, a, c, b| propagate(&[a, b, c], || rounded_fma(a, c, -b, core.rounding_mode()));
    fnmadd => |core, a, c, b| negate_unless_nan(propagate(&[a, b, c], || rounded_fma(a, c, b, core.rounding_mode())));
    fnmsub => |core, a, c, b| negate_unless_nan(propagate(&[a, b, c], || rounded_fma(a, c, -b, core.rounding_mode())));
    fmadds => |core, a, c, b| single_rounded(propagate(&[a, b, c], || rounded_fma(a, c, b, core.rounding_mode())), core.rounding_mode());
    fmsubs => |core, a, c, b| single_rounded(propagate(&[a, b, c], || rounded_fma(a, c, -b, core.rounding_mode())), core.rounding_mode());
    fnmadds => |core, a, c, b| single_rounded(negate_unless_nan(propagate(&[a, b, c], || rounded_fma(a, c, b, core.rounding_mode()))), core.rounding_mode());
    fnmsubs => |core, a, c, b| single_rounded(negate_unless_nan(propagate(&[a, b, c], || rounded_fma(a, c, -b, core.rounding_mode()))), core.rounding_mode());
    fsel => |_core, a, c, b| if a >= 0.0 { c } else { b };
}

macro_rules! unary {
    ($($name:ident => |$core:ident, $b:ident| $body:expr;)*) => {
        $(
            pub fn $name<M: Memory>($core: &mut Core<M>, word: u32) -> ExecResult {
                let $b = $core.fpr(rb(word));
                let value = $body;
                $core.finish_float(word, value)
            }
        )*
    };
}

unary! {
    fsqrt => |core, b| rounded_sqrt(b, core.rounding_mode());
    fsqrts => |core, b| single_rounded(rounded_sqrt(b, core.rounding_mode()), core.rounding_mode());
    fre => |_core, b| 1.0 / b;
    fres => |_core, b| single(1.0 / b);
    frsqrte => |_core, b| 1.0 / b.sqrt();
    frsqrtes => |_core, b| single(1.0 / b.sqrt());
    frsp => |core, b| single_rounded(b, core.rounding_mode());
    fmr => |_core, b| b;
    fneg => |_core, b| f64::from_bits(b.to_bits() ^ (1 << 63));
    fabs => |_core, b| f64::from_bits(b.to_bits() & !(1 << 63));
    fnabs => |_core, b| f64::from_bits(b.to_bits() | (1 << 63));
    fcfid => |core, b| rounded_fcfid(b.to_bits() as i64, core.rounding_mode());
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

/// The word sign-extended to the register's 64 bits. The architecture leaves the high half
/// undefined, but the console's compiler converts it back with `fcfid`, which reads all 64 bits
/// (angles wrapped to one turn: fctiwz, fcfid), so a negative word must stay negative.
fn to_word(value: f64, mode: u32) -> u64 {
    if value.is_nan() {
        return i32::MIN as i64 as u64;
    }
    // `as` saturates, which is the architected result for out-of-range values
    round(value, mode) as i32 as i64 as u64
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
        assert_eq!(to_word(f64::NAN, fpscr::RN_ZERO), 0xFFFF_FFFF_8000_0000);
    }

    #[test]
    fn single_loads_and_stores_move_bits_as_the_book_says() {
        // A signaling NaN stays signaling both ways, with its payload and sign
        let narrow = |value| double_to_single_bits(value, ROUND_NEAREST);
        // A signaling NaN stays signaling both ways, with its payload and sign
        for bits in [
            0x7F80_0001u32,
            0xFFBF_FFFF,
            0x7FC0_0001,
            0x7F80_0000,
            0x0000_0001,
            0x8000_0000,
        ] {
            assert_eq!(narrow(single_bits_to_double(bits)), bits, "{bits:08x}");
        }
        assert_eq!(
            single_bits_to_double(0x7F80_0001).to_bits(),
            0x7FF0_0000_2000_0000
        );
        assert_eq!(single_bits_to_double(0x3FC0_0000), 1.5);
        // Every single comes back as it went in
        for bits in (0..=u32::MAX).step_by(65_537) {
            assert_eq!(narrow(single_bits_to_double(bits)), bits, "{bits:08x}");
        }
        // A double NaN keeps the selected bits: its payload below them is dropped
        assert_eq!(narrow(f64::from_bits(0x7FF4_0000_0000_0001)), 0x7FA0_0000);
        // Other values round by the mode
        let above_half = 1.0 + 2f64.powi(-24) + 2f64.powi(-30);
        assert_eq!(narrow(above_half), 1.0f32.next_up().to_bits());
        assert_eq!(
            double_to_single_bits(above_half, ROUND_TOWARD_ZERO),
            1.0f32.to_bits()
        );
    }

    #[test]
    fn directed_rounding_keeps_the_sign_of_tiny_residuals() {
        let tiny = f64::from_bits(1);
        assert_eq!(rounded_multiply(tiny, 0.5, ROUND_UP), tiny);
        assert_eq!(rounded_multiply(-tiny, 0.5, ROUND_DOWN), -tiny);
        assert_eq!(
            rounded_divide(-tiny, 2.0, ROUND_TOWARD_ZERO).to_bits(),
            (-0.0f64).to_bits()
        );
        assert_eq!(rounded_fma(tiny, tiny, -0.0, ROUND_DOWN).to_bits(), 0);
        assert_eq!(
            rounded_fma(-tiny, tiny, 1.0, ROUND_DOWN),
            1.0f64.next_down()
        );
        assert_eq!(rounded_fma(tiny, tiny, 1.0, ROUND_UP), 1.0f64.next_up());
        assert_eq!(
            rounded_sqrt(tiny * 2.0, ROUND_DOWN).next_up(),
            rounded_sqrt(tiny * 2.0, ROUND_UP)
        );
    }

    #[test]
    fn arithmetic_follows_the_rounding_mode() {
        let third = |mode| rounded_divide(1.0, 3.0, mode);
        // 1/3 is between two doubles: up and down differ by one step, nearest is one of them
        assert_eq!(third(ROUND_UP), third(ROUND_DOWN).next_up());
        assert_eq!(third(ROUND_TOWARD_ZERO), third(ROUND_DOWN));
        assert_eq!(
            rounded_divide(-1.0, 3.0, ROUND_TOWARD_ZERO),
            -third(ROUND_DOWN)
        );
        // Exact results do not move
        assert_eq!(rounded_multiply(1.5, 2.0, ROUND_UP), 3.0);
        assert_eq!(rounded_sqrt(4.0, ROUND_DOWN), 2.0);
        let root = |mode| rounded_sqrt(2.0, mode);
        assert_eq!(root(ROUND_UP), root(ROUND_DOWN).next_up());
        // 0.1 * 3 in each direction brackets the exact product
        let up = rounded_multiply(0.1, 3.0, ROUND_UP);
        let down = rounded_multiply(0.1, 3.0, ROUND_DOWN);
        assert_eq!(up, down.next_up());
        // Overflow stops at the largest finite value toward zero
        assert_eq!(rounded_add(f64::MAX, f64::MAX, ROUND_TOWARD_ZERO), f64::MAX);
        assert_eq!(rounded_add(f64::MAX, f64::MAX, ROUND_UP), f64::INFINITY);
        // Single precision: one third rounded up and down are neighbouring floats
        let single_up = single_rounded(third(ROUND_UP), ROUND_UP) as f32;
        let single_down = single_rounded(third(ROUND_DOWN), ROUND_DOWN) as f32;
        assert_eq!(single_up, single_down.next_up());
        assert_eq!(single_rounded(f64::MAX, ROUND_TOWARD_ZERO), f32::MAX as f64);
        // FMA and fcfid follow the rounding mode too
        assert_eq!(
            rounded_fma(1.0, 1.0 / 3.0, 3.0, ROUND_UP),
            rounded_fma(1.0, 1.0 / 3.0, 3.0, ROUND_DOWN).next_up()
        );
        assert_eq!(
            rounded_fma(1.0, 1.0 / 3.0, 3.0, ROUND_TOWARD_ZERO),
            rounded_fma(1.0, 1.0 / 3.0, 3.0, ROUND_DOWN)
        );
        let big = (1i64 << 60) + 1;
        assert_eq!(
            rounded_fcfid(big, ROUND_UP),
            rounded_fcfid(big, ROUND_DOWN).next_up()
        );
        assert_eq!(
            rounded_fcfid(i64::MAX, ROUND_TOWARD_ZERO),
            (9_223_372_036_854_775_808.0f64).next_down()
        );
        // Exact cancellation of opposite signs yields -0.0 in ROUND_DOWN (IEEE-754)
        assert!(rounded_add(1.0, -1.0, ROUND_DOWN).is_sign_negative());
        assert!(rounded_fma(1.0, 2.0, -2.0, ROUND_DOWN).is_sign_negative());
    }
}
