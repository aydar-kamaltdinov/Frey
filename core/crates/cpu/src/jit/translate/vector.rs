// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! VMX → Advanced SIMD (NEON).
//!
//! A guest vector register is a u128 holding its 16 bytes big-endian (`ThreadState::vr`); on
//! the little-endian host its memory is the guest vector with all 16 bytes reversed. Loaded
//! into a NEON register, guest element `i` of `n` lanes is host lane `n - 1 - i`, with its
//! value intact (the reversal also swaps the bytes inside each element). So:
//! - lane-wise operations are the NEON instruction of the same lane size;
//! - operations that move elements map their indices: merges are ZIP of (B, A), vsldoi is EXT
//!   of (B, A), vperm is TBL over {B, A} with index 31 - (control & 31), packs put B in the
//!   lower half and A in the upper, splats take lane `n - 1 - index`;
//! - full-vector loads and stores reverse the 16 bytes (REV64 + EXT #8) between guest memory
//!   order and the register.
//!
//! Semantics are the interpreter's (`interpreter::vector`), checked by differential tests;
//! saturating operations set VSCR[SAT] as it does. Memory accesses take the page table fast
//! path; the slow path is the interpreter's handler (its address computation is the same).

use super::{arm64, host, vr, Emitter};
use crate::isa::fields::{field, ra, rb, rc, rt, sign_extend, va128, vb128, vd128};
use crate::state::ThreadState;
use arm64::{simd, Narrow, Reg};
use std::mem::offset_of;

/// XZR as the index register of a register-offset access: no offset
const ZERO: Reg = 31;

/// Host vector registers (caller-saved, free between guest instructions). TBL takes B and A
/// as a consecutive pair: B in `TABLE`, A in `TABLE + 1`.
const RESULT: Reg = 0;
const TABLE: Reg = 1;
const SECOND: Reg = 2;
const THIRD: Reg = 3;
const TEMP: Reg = 4;
const WRAPPED: Reg = 5;
/// Non-Java flush: `FLUSH_MASK` is 0x7FFFFFFF in each lane when VSCR[NJ] is set (else 0),
/// `SMALLEST_NORMAL` 0x00800000
const FLUSH_MASK: Reg = 6;
const SMALLEST_NORMAL: Reg = 7;

/// VSCR[NJ] (bit 16 of the word)
pub(super) const VSCR_NON_JAVA_BIT: u32 = 16;

/// Host lane i holds i (TBL indices for lvlx/lvrx: guest element 15 - i)
static ASCENDING: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
/// TBL indices of vpermwi128 by its 8-bit control: guest word i takes source word
/// (control >> (6 - 2i)) & 3; host word lane j is guest word 3 - j
fn permute_words_table() -> &'static [[u8; 16]; 256] {
    static TABLE: std::sync::OnceLock<Box<[[u8; 16]; 256]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        Box::new(std::array::from_fn(|control| {
            std::array::from_fn(|byte| {
                let (lane, within) = (byte / 4, byte % 4);
                let guest = 3 - lane;
                let source = (control >> (6 - 2 * guest)) & 3;
                (4 * (3 - source) + within) as u8
            })
        }))
    })
}

/// vrlimi128 by (mask, rotate): TBL indices of the rotated source (guest word i takes word
/// (i + rotate) % 4), and the byte mask of the words inserted (mask bit 3 = guest word 0)
fn rotate_insert_table() -> &'static [[([u8; 16], [u8; 16]); 4]; 16] {
    static TABLE: std::sync::OnceLock<Box<[[([u8; 16], [u8; 16]); 4]; 16]>> =
        std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        Box::new(std::array::from_fn(|mask| {
            std::array::from_fn(|rotate| {
                let indices = std::array::from_fn(|byte| {
                    let (lane, within) = (byte / 4, byte % 4);
                    let source = (3 - lane + rotate) % 4;
                    (4 * (3 - source) + within) as u8
                });
                let select = std::array::from_fn(|byte| {
                    let guest = 3 - byte / 4;
                    if mask & (0b1000 >> guest) != 0 {
                        0xFF
                    } else {
                        0
                    }
                });
                (indices, select)
            })
        }))
    })
}

/// NEON integer/element lane-size encodings (`size`: `1 << size` bytes per lane).
const LANE_BYTE: u32 = 0;
const LANE_HALF: u32 = 1;
/// 32-bit word / single-precision IEEE-754 float lane (`4S`).
const LANE_WORD: u32 = 2;

/// Integer vector compares: NEON op (operands as given or swapped) and lane size
fn compare(mnemonic: &str) -> Option<(u32, u32)> {
    Some(match mnemonic.trim_end_matches('.') {
        "vcmpequb" => (simd::CMEQ, LANE_BYTE),
        "vcmpequh" => (simd::CMEQ, LANE_HALF),
        "vcmpequw" => (simd::CMEQ, LANE_WORD),
        "vcmpgtub" => (simd::CMHI, LANE_BYTE),
        "vcmpgtuh" => (simd::CMHI, LANE_HALF),
        "vcmpgtuw" => (simd::CMHI, LANE_WORD),
        "vcmpgtsb" => (simd::CMGT, LANE_BYTE),
        "vcmpgtsh" => (simd::CMGT, LANE_HALF),
        "vcmpgtsw" => (simd::CMGT, LANE_WORD),
        "vcmpequw128" => (simd::CMEQ, LANE_WORD),
        // Floats: false where either is NaN, as the interpreter's `compare_floats`; operands
        // flushed in non-Java mode (the compare's emission)
        "vcmpeqfp" | "vcmpeqfp128" => (simd::FCMEQ, 0),
        "vcmpgefp" | "vcmpgefp128" => (simd::FCMGE, 0),
        "vcmpgtfp" | "vcmpgtfp128" => (simd::FCMGT, 0),
        _ => return None,
    })
}

/// vupkd3d128 kinds translated natively (interpreter `vupkd3d128`); the others go to its handler
const UNPACK_D3DCOLOR: u32 = 0;
const UNPACK_NORMSHORT2: u32 = 4;
const UNPACK_FLOAT16_2: u32 = 12;
const UNPACK_NORMSHORT4: u32 = 16;
const UNPACK_FLOAT16_4: u32 = 20;
/// Byte indices putting FLOAT16_2's halves from host lane 0 (the guest's last word, high half
/// first) into the low halves of host lanes 3 and 2, lanes 1 and 0 zero
static FLOAT16_2_HALVES: [u8; 16] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 1, 0xFF, 0xFF, 2, 3, 0xFF, 0xFF,
];
/// 1.0 in host lane 0 (FLOAT16_2's w), the other lanes 0
static ONE_IN_LAST: [u8; 16] = [0x00, 0x00, 0x80, 0x3F, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
/// A FLOAT16 half's fields: the sign bit and the smallest normal magnitude (exponent 1)
const HALF_SIGN_BYTE: u32 = 0x80;
const HALF_NORMAL_BYTE: u32 = 0x04;
/// Shifts of a half's magnitude into a single: mantissa 10 -> 23 bits, sign bit 15 -> 31
const HALF_TO_SINGLE_MANTISSA: u32 = 13;
const HALF_TO_SINGLE_SIGN: u32 = 16;
/// Exponent bias difference single - half (127 - 15) in the exponent field: 112 << 23
const HALF_TO_SINGLE_BIAS_BYTE: u32 = 0x38;
/// A subnormal half is its mantissa times 2^-24: fixed point with 24 fraction bits
const HALF_SUBNORMAL_FRACTION_BITS: u32 = 24;
/// Byte indices (TBL; 0xFF gives 0) taking D3DCOLOR's bytes from host lane 0 (the guest's last
/// element, 0xAARRGGBB) into the low byte of each lane: guest elements R, G, B, A are host
/// lanes 3, 2, 1, 0
static D3DCOLOR_BYTES: [u8; 16] = [
    3, 0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 1, 0xFF, 0xFF, 0xFF, 2, 0xFF, 0xFF, 0xFF,
];
/// Byte indices putting NORMSHORT2's halves from host lane 0 into the top halves of host lanes
/// 3 (the high half, guest element 0) and 2 (the low half), lanes 1 and 0 zero
static NORMSHORT2_HALVES: [u8; 16] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 1, 0xFF, 0xFF, 2, 3,
];
/// What NORMSHORT2's lanes add (host lanes 0-3, little-endian): 1.0, 0, and 3.0 under the two
/// signed halves (3.0 + n * 2^-22 as the bits 0x40400000 + n)
static NORMSHORT2_BIAS: [u8; 16] = [
    0x00, 0x00, 0x80, 0x3F, 0, 0, 0, 0, 0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x40, 0x40,
];
/// 3.0 in every lane: what NORMSHORT4's signed halves are added to
static THREES: [u8; 16] = [
    0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x40, 0x40,
];
/// Bits of a half word (NORMSHORT2's fields)
const HALF_BITS: u32 = 16;

/// vcmpbfp's out-of-bounds bits, the top byte of each word: above (bit 31), below (bit 30)
const BOUND_ABOVE_BYTE: u32 = 0x80;
const BOUND_BELOW_BYTE: u32 = 0x40;

/// Host lane i holds 15 - i (lvsl/lvsr: guest element j holds j)
static DESCENDING: [u8; 16] = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];

/// VSCR[SAT] (AltiVec PEM 2.3.2)
const VSCR_SATURATED: u64 = 1;
/// Bytes of a vector; full-vector accesses ignore the low four address bits
const VECTOR_BYTES: u32 = 16;

pub(super) fn vscr() -> u32 {
    offset_of!(ThreadState, vscr) as u32
}

/// Register fields of the two encodings.
fn classic(word: u32) -> (usize, usize, usize) {
    (rt(word), ra(word), rb(word))
}

fn vmx128(word: u32) -> (usize, usize, usize) {
    (
        vd128(word) as usize,
        va128(word) as usize,
        vb128(word) as usize,
    )
}

/// A lane-wise operation; `wrapped` is the modulo operation whose result differs from the
/// saturating one exactly when it saturated.
struct Lanes {
    op: u32,
    size: u32,
    wrapped: Option<u32>,
}

fn lanes(mnemonic: &str) -> Option<Lanes> {
    use simd::*;
    let (op, size, wrapped) = match mnemonic {
        "vaddubm" => (ADD, 0, None),
        "vadduhm" => (ADD, 1, None),
        "vadduwm" => (ADD, 2, None),
        "vsububm" => (SUB, 0, None),
        "vsubuhm" => (SUB, 1, None),
        "vsubuwm" => (SUB, 2, None),
        "vaddubs" => (UQADD, 0, Some(ADD)),
        "vadduhs" => (UQADD, 1, Some(ADD)),
        "vadduws" => (UQADD, 2, Some(ADD)),
        "vaddsbs" => (SQADD, 0, Some(ADD)),
        "vaddshs" => (SQADD, 1, Some(ADD)),
        "vaddsws" => (SQADD, 2, Some(ADD)),
        "vsububs" => (UQSUB, 0, Some(SUB)),
        "vsubuhs" => (UQSUB, 1, Some(SUB)),
        "vsubuws" => (UQSUB, 2, Some(SUB)),
        "vsubsbs" => (SQSUB, 0, Some(SUB)),
        "vsubshs" => (SQSUB, 1, Some(SUB)),
        "vsubsws" => (SQSUB, 2, Some(SUB)),
        "vmaxub" => (UMAX, 0, None),
        "vmaxuh" => (UMAX, 1, None),
        "vmaxuw" => (UMAX, 2, None),
        "vmaxsb" => (SMAX, 0, None),
        "vmaxsh" => (SMAX, 1, None),
        "vmaxsw" => (SMAX, 2, None),
        "vminub" => (UMIN, 0, None),
        "vminuh" => (UMIN, 1, None),
        "vminuw" => (UMIN, 2, None),
        "vminsb" => (SMIN, 0, None),
        "vminsh" => (SMIN, 1, None),
        "vminsw" => (SMIN, 2, None),
        "vavgub" => (URHADD, 0, None),
        "vavguh" => (URHADD, 1, None),
        "vavguw" => (URHADD, 2, None),
        "vavgsb" => (SRHADD, 0, None),
        "vavgsh" => (SRHADD, 1, None),
        "vavgsw" => (SRHADD, 2, None),
        _ => return None,
    };
    Some(Lanes { op, size, wrapped })
}

/// Logic operations, classic and VMX128 (the same semantics).
fn logic(mnemonic: &str) -> Option<(u32, bool)> {
    Some(match mnemonic.trim_end_matches("128") {
        "vand" => (simd::AND, false),
        "vandc" => (simd::BIC, false),
        "vor" => (simd::ORR, false),
        "vxor" => (simd::EOR, false),
        "vnor" => (simd::ORR, true),
        _ => return None,
    })
}

#[derive(Clone, Copy)]
enum Shift {
    Left,
    Right,
    RightArithmetic,
}

/// Element shifts by the low bits of B's element: (kind, lane size).
fn shift(mnemonic: &str) -> Option<(Shift, u32)> {
    use Shift::*;
    Some(match mnemonic.trim_end_matches("128") {
        "vslb" => (Left, 0),
        "vslh" => (Left, 1),
        "vslw" => (Left, 2),
        "vsrb" => (Right, 0),
        "vsrh" => (Right, 1),
        "vsrw" => (Right, 2),
        "vsrab" => (RightArithmetic, 0),
        "vsrah" => (RightArithmetic, 1),
        "vsraw" => (RightArithmetic, 2),
        _ => return None,
    })
}

/// Packs: (narrowing, wide lane size − 1 = narrow lane size).
fn pack(mnemonic: &str) -> Option<(Narrow, u32)> {
    use Narrow::*;
    Some(match mnemonic.trim_end_matches("128") {
        "vpkuhum" => (Truncate, 0),
        "vpkuwum" => (Truncate, 1),
        "vpkshss" => (SignedSaturate, 0),
        "vpkswss" => (SignedSaturate, 1),
        "vpkuhus" => (UnsignedSaturate, 0),
        "vpkuwus" => (UnsignedSaturate, 1),
        "vpkshus" => (SignedToUnsignedSaturate, 0),
        "vpkswus" => (SignedToUnsignedSaturate, 1),
        _ => return None,
    })
}

/// Full-vector and element accesses: (store, element bytes or 16, VMX128 register field).
fn access(mnemonic: &str) -> Option<(bool, u32, bool)> {
    Some(match mnemonic {
        // lvebx / lvehx / lvewx load the whole aligned vector as lvx (interpreter
        // `load_element`): the element at the address is in place, the others are undefined
        "lvx" | "lvxl" | "lvebx" | "lvehx" | "lvewx" => (false, VECTOR_BYTES, false),
        "lvx128" | "lvxl128" | "lvewx128" => (false, VECTOR_BYTES, true),
        "stvx" | "stvxl" => (true, VECTOR_BYTES, false),
        "stvx128" | "stvxl128" => (true, VECTOR_BYTES, true),
        "stvebx" => (true, 1, false),
        "stvehx" => (true, 2, false),
        "stvewx" => (true, 4, false),
        "stvewx128" => (true, 4, true),
        _ => return None,
    })
}

/// Single-precision exponent field: shift, width and the all-ones value of infinities and NaNs
const SINGLE_EXPONENT_SHIFT: u32 = 23;
const SINGLE_EXPONENT_BITS: u32 = 8;
const SINGLE_EXPONENT_MAX: u32 = 255;
/// Single-precision quiet-NaN bit (`0x0040_0000 = 0x40 << 16`, `MOVI Vd.4S, #0x40, LSL #16`).
const SINGLE_QUIET_NAN_BYTE: u32 = 0x40;
const SINGLE_QUIET_NAN_SHIFT: u32 = 16;

/// A single-precision lane operation and its operand order: d = op(a, b), or a fused
/// multiply-add d = x * y + z with (x, y, z) as register indices
enum FloatOp {
    Binary(u32, usize, usize),
    MultiplyAdd(usize, usize, usize),
    /// d = -(x * y - z), one rounding (vnmsubfp)
    NegativeMultiplySubtract(usize, usize, usize),
    /// d = op(x) of one operand (interpreter `map1`: no NaN ordering to keep)
    Unary(Unary, usize),
    /// vmsum3fp128 / vmsum4fp128: products of the first `count` elements summed in element
    /// order (interpreter `dot3` / `dot4`), in every element
    Dot(u32, usize, usize),
}

/// One-operand single-precision operations as the interpreter computes them: the same host
/// instructions give the same bits
#[derive(Clone, Copy)]
enum Unary {
    /// FRINTN / FRINTM / FRINTZ / FRINTP
    Round(u32),
    /// 1 / x (vrefp: the interpreter's estimate is the exact quotient)
    Reciprocal,
    /// 1 / sqrt(x), rounded twice as the interpreter's
    ReciprocalSquareRoot,
}

fn unary(mnemonic: &str) -> Option<Unary> {
    Some(match mnemonic.trim_end_matches("128") {
        "vrfin" => Unary::Round(simd::FRINTN),
        "vrfim" => Unary::Round(simd::FRINTM),
        "vrfiz" => Unary::Round(simd::FRINTZ),
        "vrfip" => Unary::Round(simd::FRINTP),
        "vrefp" => Unary::Reciprocal,
        "vrsqrtefp" => Unary::ReciprocalSquareRoot,
        _ => return None,
    })
}

/// Single-precision operations (`interpreter::vector::float`): the register fields decide
/// the operands. VMX128 multiply-adds use VD as an operand.
fn float_op(mnemonic: &str, word: u32) -> Option<(usize, FloatOp)> {
    let (cd, ca, cb) = classic(word);
    let (d, a, b) = vmx128(word);
    Some(match mnemonic {
        "vaddfp" => (cd, FloatOp::Binary(simd::FADD, ca, cb)),
        "vsubfp" => (cd, FloatOp::Binary(simd::FSUB, ca, cb)),
        "vaddfp128" => (d, FloatOp::Binary(simd::FADD, a, b)),
        "vsubfp128" => (d, FloatOp::Binary(simd::FSUB, a, b)),
        "vmulfp128" => (d, FloatOp::Binary(simd::FMUL, a, b)),
        "vmaxfp" => (cd, FloatOp::Binary(simd::FMAX, ca, cb)),
        "vminfp" => (cd, FloatOp::Binary(simd::FMIN, ca, cb)),
        "vmaxfp128" => (d, FloatOp::Binary(simd::FMAX, a, b)),
        "vminfp128" => (d, FloatOp::Binary(simd::FMIN, a, b)),
        "vmsum3fp128" => (d, FloatOp::Dot(3, a, b)),
        "vmsum4fp128" => (d, FloatOp::Dot(4, a, b)),
        // vD = vA * vC + vB
        "vmaddfp" => (cd, FloatOp::MultiplyAdd(ca, rc(word), cb)),
        "vmaddfp128" => (d, FloatOp::MultiplyAdd(a, b, d)),
        "vmaddcfp128" => (d, FloatOp::MultiplyAdd(a, d, b)),
        // vD = -(vA * vC - vB); the VMX128 form -(vA * vB - vD)
        "vnmsubfp" => (cd, FloatOp::NegativeMultiplySubtract(ca, rc(word), cb)),
        "vnmsubfp128" => (d, FloatOp::NegativeMultiplySubtract(a, b, d)),
        _ => match unary(mnemonic) {
            Some(operation) if mnemonic.ends_with("128") => (d, FloatOp::Unary(operation, b)),
            Some(operation) => (cd, FloatOp::Unary(operation, cb)),
            None => return None,
        },
    })
}

/// Whether a vector mnemonic depends on `FPCR[24:22]` (`FZ` / `RMode`) or `VSCR[NJ]`.
/// Integer, logical, permute, splat, and vector load/store instructions never consult `FPCR`.
pub(super) fn uses_vector_fpcr(mnemonic: &str, word: u32) -> bool {
    if float_op(mnemonic, word).is_some() {
        return true;
    }
    if compare(mnemonic)
        .is_some_and(|(op, _)| matches!(op, simd::FCMEQ | simd::FCMGE | simd::FCMGT))
    {
        return true;
    }
    if mnemonic == "vupkd3d128" {
        return !matches!(
            ra(word) as u32,
            UNPACK_D3DCOLOR
                | UNPACK_NORMSHORT2
                | UNPACK_NORMSHORT4
                | UNPACK_FLOAT16_2
                | UNPACK_FLOAT16_4
        );
    }
    matches!(
        mnemonic.trim_end_matches('.'),
        "vcfsx"
            | "vcfux"
            | "vcsxwfp128"
            | "vcuxwfp128"
            | "vctsxs"
            | "vctuxs"
            | "vcfpsxws128"
            | "vcfpuxws128"
            | "vexptefp"
            | "vexptefp128"
            | "vlogefp"
            | "vlogefp128"
            | "vcmpbfp"
            | "vcmpbfp128"
            | "vpkd3d128"
            | "mtvscr"
    )
}

impl Emitter<'_> {
    /// vmsum3fp128 / vmsum4fp128 with one rounding (interpreter `dot`): with the stepwise sum
    /// of the factors TABLE × SECOND in RESULT, replaces it by the products and their sum in
    /// double precision rounded once to single, unless the stepwise sum is not finite (its NaN
    /// and overflow rules stand). Clobbers THIRD, TEMP, WRAPPED, A, B.
    fn exact_dot(&mut self, count: u32) {
        use host::*;
        // Guest elements 0 and 1 sit in host lanes 3 and 2 (upper half): widen and multiply
        // both in parallel in f64, then add `p0 + p1` (exact f64 addition is commutative).
        self.emit(arm64::fcvtl_single_to_double(true, TEMP, TABLE));
        self.emit(arm64::fcvtl_single_to_double(true, WRAPPED, SECOND));
        self.emit(arm64::simd3(simd::FMUL, 1, THIRD, TEMP, WRAPPED));
        self.emit(arm64::faddp_double_pair(THIRD, THIRD));
        if count == 3 {
            // Guest element 2 sits in host lane 1; leave host lane 0 (unused element 3) untouched.
            self.emit(arm64::dup_scalar_word(TEMP, TABLE, 1));
            self.emit(arm64::fcvt_single_to_double(TEMP, TEMP));
            self.emit(arm64::dup_scalar_word(WRAPPED, SECOND, 1));
            self.emit(arm64::fcvt_single_to_double(WRAPPED, WRAPPED));
            self.emit(arm64::fp3(arm64::fp::FMUL, TEMP, TEMP, WRAPPED));
            self.emit(arm64::fp3(arm64::fp::FADD, THIRD, THIRD, TEMP));
        } else {
            // Guest elements 2 and 3 sit in host lanes 1 and 0 (lower half): widen and multiply
            // both in parallel, then accumulate `+ p2` (lane 1) followed by `+ p3` (lane 0).
            self.emit(arm64::fcvtl_single_to_double(false, TEMP, TABLE));
            self.emit(arm64::fcvtl_single_to_double(false, WRAPPED, SECOND));
            self.emit(arm64::simd3(simd::FMUL, 1, TEMP, TEMP, WRAPPED));
            self.emit(arm64::dup_scalar_double(WRAPPED, TEMP, 1));
            self.emit(arm64::fp3(arm64::fp::FADD, THIRD, THIRD, WRAPPED));
            self.emit(arm64::fp3(arm64::fp::FADD, THIRD, THIRD, TEMP));
        }
        self.emit(arm64::fcvt_double_to_single(THIRD, THIRD));
        // Exponent 255: the stepwise sum is an infinity or a NaN, keep it
        self.emit(arm64::fmov_to_general(A, RESULT));
        self.emit(arm64::ubfx(
            false,
            A,
            A,
            SINGLE_EXPONENT_SHIFT,
            SINGLE_EXPONENT_BITS,
        ));
        self.emit(arm64::cmp_imm(false, A, SINGLE_EXPONENT_MAX));
        self.emit(arm64::fmov_to_general(A, RESULT));
        self.emit(arm64::fmov_to_general(B, THIRD));
        self.emit(arm64::csel(false, A, A, B, arm64::cond::EQ));
        self.emit(arm64::fmov_from_general(RESULT, A));
    }

    /// Reverses the 16 bytes of `src` into `dst` (guest memory order ↔ register).
    fn reverse_vector_into(&mut self, dst: Reg, src: Reg) {
        self.emit(arm64::simd2(simd::REV64, 0, dst, src));
        self.emit(arm64::ext(dst, dst, dst, 8));
    }

    /// Reverses the 16 bytes of `v` in place (guest memory order ↔ register).
    fn reverse_vector(&mut self, v: Reg) {
        self.reverse_vector_into(v, v);
    }

    /// VSCR[SAT] |= (RESULT != WRAPPED) (clobbers WRAPPED, A, B).
    fn saturation(&mut self) {
        self.emit(arm64::simd3(simd::EOR, 0, WRAPPED, WRAPPED, RESULT));
        self.saturated_if_nonzero();
    }

    /// VSCR[SAT] |= (WRAPPED != 0) (clobbers WRAPPED, A, B).
    fn saturated_if_nonzero(&mut self) {
        use host::*;
        let done = self.begin_conditional();
        self.emit(arm64::umaxv_bytes(WRAPPED, WRAPPED));
        self.emit(arm64::fmov_to_general(A, WRAPPED));
        let known = self.asm.snapshot();
        self.asm.compare_zero_to(A, false, false, done);
        self.emit(arm64::ldr_w(A, STATE, vscr()));
        self.asm.load_constant(false, B, VSCR_SATURATED);
        self.emit(arm64::logic_reg(false, arm64::Logic::Orr, false, A, A, B));
        self.emit(arm64::str_w(A, STATE, vscr()));
        self.end_conditional(done);
        let known: Vec<_> = known.into_iter().filter(|k| !k.covers(vscr(), 4)).collect();
        self.asm.restore(known, &[(false, A), (false, B)]);
    }

    /// Translates a vector instruction natively; false when it is not one of those.
    pub(super) fn vector(
        &mut self,
        handler: u64,
        mnemonic: &str,
        word: u32,
        pc: u32,
        index: usize,
    ) -> bool {
        // VMX128 record forms are instructions of their own, named with a '.'
        let fields = if mnemonic.trim_end_matches('.').ends_with("128") {
            vmx128(word)
        } else {
            classic(word)
        };
        let (d, a, b) = fields;
        if let Some(lanes) = lanes(mnemonic) {
            let va = self.src_vr(a, TABLE);
            let vb = self.src_vr(b, SECOND);
            if let Some(wrapped) = lanes.wrapped {
                self.emit(arm64::simd3(lanes.op, lanes.size, RESULT, va, vb));
                self.emit(arm64::simd3(wrapped, lanes.size, WRAPPED, va, vb));
                self.saturation();
                let vd = self.dst_vr(d, RESULT);
                self.move_vr(vd, RESULT);
                self.commit_vr(vd, d);
            } else {
                let vd = self.dst_vr(d, RESULT);
                self.emit(arm64::simd3(lanes.op, lanes.size, vd, va, vb));
                self.commit_vr(vd, d);
            }
            return true;
        }
        if let Some((op, invert)) = logic(mnemonic) {
            let va = self.src_vr(a, TABLE);
            let vb = if b == a { va } else { self.src_vr(b, SECOND) };
            let vd = self.dst_vr(d, RESULT);
            let copy = op == simd::ORR && !invert && va == vb;
            if copy {
                self.move_vr(vd, va);
            } else {
                self.emit(arm64::simd3(op, 0, vd, va, vb));
                if invert {
                    self.emit(arm64::simd2(simd::NOT, 0, vd, vd));
                }
            }
            let flushed = copy && self.all_flushed(&[a]);
            let quiet = copy && self.all_quiet(&[a]);
            self.commit_vr(vd, d);
            self.mark_flushed_if(d, flushed);
            self.mark_quiet_if(d, quiet);
            return true;
        }
        if let Some((kind, size)) = shift(mnemonic) {
            // The count is the element's low log2(bits) bits; NEON shifts right by negative
            // counts (of the lane's low byte)
            let va = self.src_vr(a, TABLE);
            let vb = self.src_vr(b, SECOND);
            self.emit(arm64::movi(size, TEMP, (8 << size) - 1));
            self.emit(arm64::simd3(simd::AND, 0, SECOND, vb, TEMP));
            let op = match kind {
                Shift::Left => simd::USHL,
                Shift::Right => {
                    self.emit(arm64::simd2(simd::NEG, size, SECOND, SECOND));
                    simd::USHL
                }
                Shift::RightArithmetic => {
                    self.emit(arm64::simd2(simd::NEG, size, SECOND, SECOND));
                    simd::SSHL
                }
            };
            let vd = self.dst_vr(d, RESULT);
            self.emit(arm64::simd3(op, size, vd, va, SECOND));
            self.commit_vr(vd, d);
            return true;
        }
        if let Some((op, size)) = compare(mnemonic) {
            // All ones where true; the record form sets CR6: 8 all true, 2 none
            let is_float_cmp = matches!(op, simd::FCMEQ | simd::FCMGE | simd::FCMGT);
            let (mut va, mut vb) = if is_float_cmp {
                (self.src_float_vr(a, TABLE), self.src_float_vr(b, SECOND))
            } else {
                (self.src_vr(a, TABLE), self.src_vr(b, SECOND))
            };
            if is_float_cmp {
                // Float compares read denormals as zero in non-Java mode, as every VMX
                // float instruction does (AltiVec PEM 3.2.1)
                self.flush_constants();
                va = self.flushed_operand(TABLE, va, a);
                vb = self.flushed_operand(SECOND, vb, b);
            }
            let vd = self.dst_vr(d, RESULT);
            self.emit(arm64::simd3(op, size, vd, va, vb));
            self.commit_vr(vd, d);
            let record = if mnemonic.trim_end_matches('.').ends_with("128") {
                mnemonic.ends_with('.')
            } else {
                crate::isa::fields::bit21(word)
            };
            if record {
                use host::*;
                self.emit(arm64::uminv_bytes(TEMP, vd));
                self.emit(arm64::fmov_to_general(A, TEMP));
                self.emit(arm64::umaxv_bytes(TEMP, vd));
                self.emit(arm64::fmov_to_general(B, TEMP));
                // all: min byte 0xFF; none: max byte 0
                self.emit(arm64::cmp_imm(false, A, 0xFF));
                self.emit(arm64::cset(C, arm64::cond::EQ));
                self.emit(arm64::lsl(false, C, C, 3));
                self.emit(arm64::cmp_imm(false, B, 0));
                self.emit(arm64::cset(E, arm64::cond::EQ));
                self.emit(arm64::add_reg(false, C, C, E, 1));
                self.set_cr_field(6, C);
            }
            return true;
        }
        if matches!(mnemonic.trim_end_matches('.'), "vcmpbfp" | "vcmpbfp128") {
            // Word bit 31 where not a <= b, bit 30 where not a >= -b (NaNs are out of bounds;
            // interpreter `bounds_float`); denormals read as zero in non-Java mode. The record
            // form sets CR6 to 2 when every word is in bounds, else 0.
            let (va, vb) = (self.src_float_vr(a, TABLE), self.src_float_vr(b, SECOND));
            self.flush_constants();
            let va = self.flushed_operand(TABLE, va, a);
            let vb = self.flushed_operand(SECOND, vb, b);
            self.emit(arm64::simd2(simd::FNEG, 0, THIRD, vb));
            self.emit(arm64::simd3(simd::FCMGE, 0, RESULT, vb, va));
            self.emit(arm64::simd3(simd::FCMGE, 0, THIRD, va, THIRD));
            self.emit(arm64::movi_words_shifted(TEMP, BOUND_ABOVE_BYTE, 24));
            self.emit(arm64::simd3(simd::BIC, 0, RESULT, TEMP, RESULT));
            self.emit(arm64::movi_words_shifted(TEMP, BOUND_BELOW_BYTE, 24));
            self.emit(arm64::simd3(simd::BIC, 0, THIRD, TEMP, THIRD));
            let vd = self.dst_vr(d, RESULT);
            self.emit(arm64::simd3(simd::ORR, 0, vd, RESULT, THIRD));
            self.commit_vr(vd, d);
            let record = if mnemonic.trim_end_matches('.').ends_with("128") {
                mnemonic.ends_with('.')
            } else {
                crate::isa::fields::bit21(word)
            };
            if record {
                use host::*;
                self.emit(arm64::umaxv_bytes(TEMP, vd));
                self.emit(arm64::fmov_to_general(A, TEMP));
                self.emit(arm64::cmp_imm(false, A, 0));
                self.emit(arm64::cset(C, arm64::cond::EQ));
                self.emit(arm64::lsl(false, C, C, 1));
                self.set_cr_field(6, C);
            }
            return true;
        }
        if let Some((destination, op)) = float_op(mnemonic, word) {
            self.flush_constants();
            let mut wrote_vd = None;
            match op {
                FloatOp::Binary(op, x, y) => {
                    let vx = self.src_float_vr(x, TABLE);
                    let vy = self.src_float_vr(y, SECOND);
                    let fx = self.flushed_operand(TABLE, vx, x);
                    let fy = self.flushed_operand(SECOND, vy, y);
                    // On AArch64 (`FPCR.DN = 0`), FADD/FSUB/FMUL/FMIN/FMAX only differ from
                    // PowerPC NaN priority when operand 1 is QNaN and operand 2 is SNaN in the
                    // same lane. Quieting any NaN lane of operand 2 makes the hardware
                    // instruction bit-for-bit exact without cross-lane FMAXV/FCMP or branches.
                    let rhs = if !self.in_stub && (x == y || self.quiet_vrs.holds(y)) {
                        fy
                    } else {
                        self.quiet_nan_lanes(SECOND, fy);
                        SECOND
                    };
                    let vd = self.dst_vr(destination, RESULT);
                    self.emit(arm64::simd3(op, 0, vd, fx, rhs));
                    if op != simd::FMIN && op != simd::FMAX {
                        self.flush(vd);
                    }
                    wrote_vd = Some(vd);
                }
                FloatOp::MultiplyAdd(x, y, z) => {
                    let vx = self.src_float_vr(x, TABLE);
                    let vy = self.src_float_vr(y, SECOND);
                    let vz = self.src_float_vr(z, THIRD);
                    let fx = self.flushed_operand(TABLE, vx, x);
                    let fy = self.flushed_operand(SECOND, vy, y);
                    let fz = self.flushed_operand(THIRD, vz, z);
                    self.emit(arm64::simd3(simd::ORR, 0, RESULT, fz, fz));
                    self.emit(arm64::simd3(simd::FMLA, 0, RESULT, fx, fy));
                    self.flush(RESULT);
                    // NaNs in VMX operand order: the first factor, the addend, the second factor
                    self.vector_nan_priority(&[fy, fz, fx]);
                }
                FloatOp::NegativeMultiplySubtract(x, y, z) => {
                    // -(x * y + (-z)): negating the fused result (not z - x * y) keeps the
                    // interpreter's zero sign, -0 for an exact zero
                    let vx = self.src_float_vr(x, TABLE);
                    let vy = self.src_float_vr(y, SECOND);
                    let vz = self.src_float_vr(z, THIRD);
                    let fx = self.flushed_operand(TABLE, vx, x);
                    let fy = self.flushed_operand(SECOND, vy, y);
                    let fz = self.flushed_operand(THIRD, vz, z);
                    self.emit(arm64::simd2(simd::FNEG, 0, RESULT, fz));
                    self.emit(arm64::simd3(simd::FMLA, 0, RESULT, fx, fy));
                    self.emit(arm64::simd2(simd::FNEG, 0, RESULT, RESULT));
                    self.flush(RESULT);
                    // NaNs in VMX operand order: the first factor, the subtrahend, the second
                    self.vector_nan_priority(&[fy, fz, fx]);
                }
                FloatOp::Unary(operation, x) => {
                    let vx = self.src_float_vr(x, TABLE);
                    self.flushed_input(TABLE, vx, x);
                    match operation {
                        Unary::Round(op) => self.emit(arm64::simd2(op, 0, RESULT, TABLE)),
                        Unary::Reciprocal => {
                            self.emit(arm64::one_single_lanes(RESULT));
                            self.emit(arm64::simd3(simd::FDIV, 0, RESULT, RESULT, TABLE));
                        }
                        Unary::ReciprocalSquareRoot => {
                            self.emit(arm64::simd2(simd::FSQRT, 0, TABLE, TABLE));
                            self.emit(arm64::one_single_lanes(RESULT));
                            self.emit(arm64::simd3(simd::FDIV, 0, RESULT, RESULT, TABLE));
                        }
                    }
                    self.flush(RESULT);
                }
                FloatOp::Dot(count, x, y) => {
                    // Flushed factors, products rounded each, summed element 0 first (host
                    // lane 3: elements are stored from the top lane down), the sum flushed
                    let vx = self.src_float_vr(x, TABLE);
                    let vy = self.src_float_vr(y, SECOND);
                    self.flushed_input(TABLE, vx, x);
                    self.flushed_input(SECOND, vy, y);
                    // Products in RESULT
                    self.emit(arm64::simd3(simd::FMUL, 0, RESULT, TABLE, SECOND));
                    // (p - p) == (p - p) is true in every lane iff all 4 products are finite
                    // (no NaN operands, no 0 * Inf, no finite * finite overflow to ±Inf).
                    self.emit(arm64::simd3(simd::FSUB, 0, THIRD, RESULT, RESULT));
                    self.emit(arm64::simd3(simd::FCMEQ, 0, THIRD, THIRD, THIRD));
                    self.emit(arm64::uminv_bytes(TEMP, THIRD));
                    self.emit(arm64::fmov_to_general(host::A, TEMP));
                    self.emit(arm64::simd3(simd::ORR, 0, THIRD, RESULT, RESULT));
                    let entry = self.asm.label();
                    let join = self.asm.label();
                    let known = self.asm.snapshot();
                    self.asm.compare_zero_to(host::A, false, false, entry);
                    self.asm.bind(join);
                    self.slow.push(super::Slow::DotNanOverflow { entry, join });
                    self.asm.restore(
                        known,
                        &[(true, RESULT), (true, THIRD), (true, TEMP), (true, WRAPPED)],
                    );
                    // FADD of quiet NaNs keeps the first (the sum so far)
                    self.emit(arm64::dup_scalar_word(RESULT, THIRD, 3));
                    for element in 1..count {
                        self.emit(arm64::dup_scalar_word(TEMP, THIRD, 3 - element));
                        self.emit(arm64::fadd_single(RESULT, RESULT, TEMP));
                    }
                    self.exact_dot(count);
                    self.flush(RESULT);
                    self.emit(arm64::dup_element(2, RESULT, RESULT, 0));
                }
            }
            let vd = match wrote_vd {
                Some(vd) => vd,
                None => {
                    let vd = self.dst_vr(destination, RESULT);
                    self.move_vr(vd, RESULT);
                    vd
                }
            };
            self.commit_vr(vd, destination);
            // Its result is flushed and SNaN-free: later float ops need not flush or repair it
            if !self.in_stub {
                self.flushed_vrs.mark(destination);
                self.quiet_vrs.mark(destination);
            }
            return true;
        }
        if let Some((op, size)) = pack(mnemonic) {
            // Guest: A's elements then B's; host lanes reversed: B narrowed into the lower half
            let va = self.src_vr(a, TABLE);
            let vb = self.src_vr(b, SECOND);
            self.emit(arm64::narrow(op, false, size, RESULT, vb));
            self.emit(arm64::narrow(op, true, size, RESULT, va));
            if op != Narrow::Truncate {
                self.pack_saturation(op, size, va, vb);
            }
            let vd = self.dst_vr(d, RESULT);
            self.move_vr(vd, RESULT);
            self.commit_vr(vd, d);
            return true;
        }
        match mnemonic {
            "vsel" | "vsel128" => {
                // vD = (A & !C) | (B & C); VMX128's mask is VD
                let mask = if mnemonic == "vsel" { rc(word) } else { d };
                let vmask = self.src_vr(mask, RESULT);
                let va = self.src_vr(a, TABLE);
                let vb = self.src_vr(b, SECOND);
                let vd = self.dst_vr(d, RESULT);
                if vd == vmask {
                    self.emit(arm64::simd3(simd::BSL, 0, vd, vb, va));
                } else if vd == va && vd != vb {
                    self.emit(arm64::simd3(simd::BIT, 0, vd, vb, vmask));
                } else if vd == vb && vd != va {
                    self.emit(arm64::simd3(simd::BIF, 0, vd, va, vmask));
                } else if vd != va && vd != vb {
                    self.move_vr(vd, vmask);
                    self.emit(arm64::simd3(simd::BSL, 0, vd, vb, va));
                } else {
                    self.move_vr(vd, va);
                }
                self.commit_vr(vd, d);
            }
            "vperm" | "vperm128" => {
                let control = if mnemonic == "vperm" {
                    rc(word)
                } else {
                    field(word, 6, 3) as usize
                };
                let vb = self.src_vr(b, TABLE);
                let va = self.src_vr(a, TABLE + 1);
                let vc = self.src_vr(control, THIRD);
                self.move_vr(TABLE, vb);
                self.move_vr(TABLE + 1, va);
                self.emit(arm64::movi(0, TEMP, 31));
                self.emit(arm64::simd3(simd::BIC, 0, THIRD, TEMP, vc));
                let vd = self.dst_vr(d, RESULT);
                self.emit(arm64::tbl2(vd, TABLE, THIRD));
                self.commit_vr(vd, d);
            }
            "vsldoi" | "vsldoi128" => {
                let shift = field(word, 6, 4);
                let va = self.src_vr(a, TABLE);
                if shift == 0 {
                    let vd = self.dst_vr(d, RESULT);
                    self.move_vr(vd, va);
                    self.commit_vr(vd, d);
                } else {
                    let vb = self.src_vr(b, SECOND);
                    let vd = self.dst_vr(d, RESULT);
                    self.emit(arm64::ext(vd, vb, va, VECTOR_BYTES - shift));
                    self.commit_vr(vd, d);
                }
            }
            "vmrghb" | "vmrghh" | "vmrghw" | "vmrghw128" | "vmrglb" | "vmrglh" | "vmrglw"
            | "vmrglw128" => {
                let base = mnemonic.trim_end_matches("128");
                let size = match base.as_bytes()[base.len() - 1] {
                    b'b' => LANE_BYTE,
                    b'h' => LANE_HALF,
                    _ => LANE_WORD,
                };
                let op = if base.starts_with("vmrgh") {
                    simd::ZIP2
                } else {
                    simd::ZIP1
                };
                let va = self.src_vr(a, TABLE);
                let vb = self.src_vr(b, SECOND);
                let vd = self.dst_vr(d, RESULT);
                self.emit(arm64::simd3(op, size, vd, vb, va));
                let whole_floats = size == LANE_WORD;
                let flushed = whole_floats && self.all_flushed(&[a, b]);
                let quiet = whole_floats && self.all_quiet(&[a, b]);
                self.commit_vr(vd, d);
                self.mark_flushed_if(d, flushed);
                self.mark_quiet_if(d, quiet);
            }
            "vupkhsb" | "vupkhsb128" | "vupklsb" | "vupklsb128" | "vupkhsh" | "vupkhsh128"
            | "vupklsh" | "vupklsh128" => {
                // Guest high elements are the host's upper half
                let size = if mnemonic.contains("sh") { 1 } else { 0 };
                let upper = mnemonic.starts_with("vupkh");
                let (d, b) = if mnemonic.ends_with("128") {
                    (vd128(word) as usize, vb128(word) as usize)
                } else {
                    (rt(word), rb(word))
                };
                let vb = self.src_vr(b, SECOND);
                let vd = self.dst_vr(d, RESULT);
                self.emit(arm64::sign_extend_long(upper, size, vd, vb));
                self.commit_vr(vd, d);
            }
            "vspltb" | "vsplth" | "vspltw" | "vspltw128" => {
                let size = match mnemonic.trim_end_matches("128") {
                    "vspltb" => LANE_BYTE,
                    "vsplth" => LANE_HALF,
                    _ => LANE_WORD,
                };
                let count = 16 >> size;
                let (d, b) = if mnemonic.ends_with("128") {
                    (vd128(word) as usize, vb128(word) as usize)
                } else {
                    (rt(word), rb(word))
                };
                let element = field(word, 16, 5) & (count - 1);
                let vb = self.src_vr(b, SECOND);
                let vd = self.dst_vr(d, RESULT);
                self.emit(arm64::dup_element(size, vd, vb, count - 1 - element));
                let whole_floats = size == LANE_WORD;
                let flushed = whole_floats && self.all_flushed(&[b]);
                let quiet = whole_floats && self.all_quiet(&[b]);
                self.commit_vr(vd, d);
                self.mark_flushed_if(d, flushed);
                self.mark_quiet_if(d, quiet);
            }
            "vspltisb" | "vspltish" | "vspltisw" | "vspltisw128" => {
                let size = match mnemonic.trim_end_matches("128") {
                    "vspltisb" => LANE_BYTE,
                    "vspltish" => LANE_HALF,
                    _ => LANE_WORD,
                };
                let d = if mnemonic.ends_with("128") {
                    vd128(word) as usize
                } else {
                    rt(word)
                };
                let value = sign_extend(field(word, 16, 5), 5) as u32;
                self.asm.load_constant(false, host::A, value as u64);
                let vd = self.dst_vr(d, RESULT);
                self.emit(arm64::dup_general(size, vd, host::A));
                self.commit_vr(vd, d);
                // Sign-extended 5-bit immediates (-16..=15) as 32-bit words have exponent 0 or
                // all-ones with bit 22 set (QNaN), never SNaN.
                self.mark_quiet_if(d, size == LANE_WORD && !self.in_stub);
            }
            "vpermwi128" => {
                let control = crate::isa::fields::vperm128(word) as usize;
                let vb = self.src_vr(b, TABLE);
                self.load_constant_vector(THIRD, &permute_words_table()[control]);
                let vd = self.dst_vr(d, RESULT);
                self.emit(arm64::tbl1(vd, vb, THIRD));
                let flushed = self.all_flushed(&[b]);
                let quiet = self.all_quiet(&[b]);
                self.commit_vr(vd, d);
                self.mark_flushed_if(d, flushed);
                self.mark_quiet_if(d, quiet);
            }
            "vrlimi128" => {
                let (mask, rotate) = (ra(word) & 0xF, field(word, 6, 2) as usize);
                let (indices, select) = &rotate_insert_table()[mask][rotate];
                let vb = self.src_vr(b, TABLE);
                let vd_old = self.src_vr(d, RESULT);
                self.load_constant_vector(THIRD, indices);
                self.emit(arm64::tbl1(SECOND, vb, THIRD));
                self.load_constant_vector(TEMP, select);
                // TEMP = select ? rotated : d
                self.emit(arm64::simd3(simd::BSL, 0, TEMP, SECOND, vd_old));
                let vd = self.dst_vr(d, RESULT);
                self.move_vr(vd, TEMP);
                self.commit_vr(vd, d);
            }
            "stvlx" | "stvlxl" | "stvrx" | "stvrxl" | "stvlx128" | "stvlxl128" | "stvrx128"
            | "stvrxl128" => {
                let left = mnemonic.starts_with("stvl");
                self.vector_shifted_store(handler, left, d, word, pc, index);
            }
            "vupkd3d128" if ra(word) as u32 == UNPACK_D3DCOLOR => {
                // Each byte of the color as 1.0's bits with the byte in the low mantissa
                let vb = self.src_vr(b, SECOND);
                self.load_constant_vector(TABLE, &D3DCOLOR_BYTES);
                self.emit(arm64::tbl1(RESULT, vb, TABLE));
                self.emit(arm64::one_single_lanes(TEMP));
                let vd = self.dst_vr(d, RESULT);
                self.emit(arm64::simd3(simd::ORR, 0, vd, RESULT, TEMP));
                self.commit_vr(vd, d);
            }
            "vupkd3d128" if ra(word) as u32 == UNPACK_NORMSHORT2 => {
                // The signed halves added to 3.0's bits, then 0 and 1.0
                let vb = self.src_vr(b, SECOND);
                self.load_constant_vector(TABLE, &NORMSHORT2_HALVES);
                self.emit(arm64::tbl1(RESULT, vb, TABLE));
                self.emit(arm64::sshr_words(RESULT, RESULT, HALF_BITS));
                self.load_constant_vector(TEMP, &NORMSHORT2_BIAS);
                let vd = self.dst_vr(d, RESULT);
                self.emit(arm64::simd3(simd::ADD, 2, vd, RESULT, TEMP));
                self.commit_vr(vd, d);
            }
            "vupkd3d128" if ra(word) as u32 == UNPACK_NORMSHORT4 => {
                // The guest's words 2 and 3 are host lanes 1 and 0, so host lane i takes
                // halfword i, sign-extended and added to 3.0's bits
                let vb = self.src_vr(b, SECOND);
                self.emit(arm64::sxtl_halves(RESULT, vb));
                self.load_constant_vector(TEMP, &THREES);
                let vd = self.dst_vr(d, RESULT);
                self.emit(arm64::simd3(simd::ADD, 2, vd, RESULT, TEMP));
                self.commit_vr(vd, d);
            }
            "vupkd3d128" if matches!(ra(word) as u32, UNPACK_FLOAT16_2 | UNPACK_FLOAT16_4) => {
                // FLOAT16_4: the guest's words 2 and 3 are host lanes 1 and 0, so host lane i
                // takes halfword i; FLOAT16_2: the halves of word 3 into lanes 3 and 2
                let vb = self.src_vr(b, SECOND);
                let four = ra(word) as u32 == UNPACK_FLOAT16_4;
                if four {
                    self.emit(arm64::uxtl_halves(RESULT, vb));
                } else {
                    self.load_constant_vector(TABLE, &FLOAT16_2_HALVES);
                    self.emit(arm64::tbl1(RESULT, vb, TABLE));
                }
                self.unpack_halves(RESULT);
                let vd = self.dst_vr(d, RESULT);
                if four {
                    self.emit(arm64::simd3(simd::ORR, 0, vd, RESULT, RESULT));
                } else {
                    // z = 0 (the zero lane converted), w = 1.0
                    self.load_constant_vector(TEMP, &ONE_IN_LAST);
                    self.emit(arm64::simd3(simd::ORR, 0, vd, RESULT, TEMP));
                }
                self.commit_vr(vd, d);
                // No NaNs, and nothing below 2^-24: never a single denormal
                if !self.in_stub {
                    self.flushed_vrs.mark(d);
                    self.quiet_vrs.mark(d);
                }
            }
            "vcfsx" | "vcsxwfp128" | "vcfux" | "vcuxwfp128" => {
                // Signed or unsigned words / 2^UIMM, rounded once as SCVTF/UCVTF fixed point.
                let scale = ra(word) as u32;
                let signed = matches!(mnemonic, "vcfsx" | "vcsxwfp128");
                let vb = self.src_vr(b, TABLE);
                let vd = self.dst_vr(d, RESULT);
                self.emit(if signed {
                    arm64::scvtf_vector(vd, vb, scale)
                } else {
                    arm64::ucvtf_vector(vd, vb, scale)
                });
                self.commit_vr(vd, d);
                if !self.in_stub {
                    self.flushed_vrs.mark(d);
                    self.quiet_vrs.mark(d);
                }
            }
            "vctsxs" | "vcfpsxws128" | "vctuxs" | "vcfpuxws128" => {
                // Floats × 2^UIMM truncated and saturated (FCVTZS/FCVTZU; NaN gives 0); VSCR[SAT]
                // where NaN or outside [-2^31, 2^31) (signed) / (-2^-s, 2^(32-s)) (unsigned).
                let scale = ra(word) as u32;
                let signed = matches!(mnemonic, "vctsxs" | "vcfpsxws128");
                let vb = self.src_vr(b, TABLE);
                let (upper, lower, lower_cmp) = if signed {
                    let limit = ((127 + 31 - scale) << 23) as u64;
                    (limit, limit | (1 << 31), simd::FCMGE)
                } else {
                    (
                        ((127 + 32 - scale) << 23) as u64,
                        (((127 - scale) << 23) | (1 << 31)) as u64,
                        simd::FCMGT,
                    )
                };
                self.asm.load_constant(false, host::A, upper);
                self.emit(arm64::dup_general(2, SECOND, host::A));
                self.asm.load_constant(false, host::A, lower);
                self.emit(arm64::dup_general(2, THIRD, host::A));
                self.emit(arm64::simd3(lower_cmp, 0, TEMP, vb, THIRD));
                self.emit(arm64::simd3(simd::FCMGT, 0, WRAPPED, SECOND, vb));
                self.emit(arm64::simd3(simd::AND, 0, WRAPPED, WRAPPED, TEMP));
                self.emit(arm64::simd2(simd::NOT, 0, WRAPPED, WRAPPED));
                self.saturated_if_nonzero();
                let vd = self.dst_vr(d, RESULT);
                self.emit(if signed {
                    arm64::fcvtzs_vector(vd, vb, scale)
                } else {
                    arm64::fcvtzu_vector(vd, vb, scale)
                });
                self.commit_vr(vd, d);
            }
            "lvsl" | "lvsr" | "lvsl128" | "lvsr128" => {
                // Guest element j: sh + j (lvsl) or 16 - sh + j (lvsr); host lane i is
                // element 15 - i: DESCENDING + the splatted base
                use host::*;
                self.effective_address(super::Form::Indexed, word);
                self.emit(arm64::ubfx(false, A, ADDRESS, 0, 4));
                if mnemonic.starts_with("lvsr") {
                    self.asm.load_constant(false, B, 16);
                    self.emit(arm64::sub_reg(false, A, B, A));
                }
                self.emit(arm64::dup_general(0, SECOND, A));
                self.load_constant_vector(TABLE, &DESCENDING);
                let vd = self.dst_vr(d, RESULT);
                self.emit(arm64::simd3(simd::ADD, 0, vd, TABLE, SECOND));
                self.commit_vr(vd, d);
            }
            "lvlx" | "lvlxl" | "lvrx" | "lvrxl" | "lvlx128" | "lvlxl128" | "lvrx128"
            | "lvrxl128" => {
                let left = mnemonic.starts_with("lvl");
                self.vector_shifted_load(handler, left, d, word, pc, index);
            }
            _ => match access(mnemonic) {
                Some((store, bytes, wide_field)) => {
                    let register = if wide_field {
                        vd128(word) as usize
                    } else {
                        rt(word)
                    };
                    self.vector_access(handler, store, bytes, register, word, pc, index);
                }
                None => return false,
            },
        }
        true
    }

    /// VSCR[SAT] for packs: a lane saturated exactly when widening its result back (with the
    /// result's signedness) does not give the source element (clobbers TEMP, WRAPPED).
    fn pack_saturation(&mut self, op: Narrow, size: u32, va: Reg, vb: Reg) {
        let signed = op == Narrow::SignedSaturate;
        // Lower half from B (vb), upper half from A (va)
        self.widen(signed, false, size, TEMP, RESULT);
        self.emit(arm64::simd3(simd::EOR, 0, TEMP, TEMP, vb));
        self.widen(signed, true, size, WRAPPED, RESULT);
        self.emit(arm64::simd3(simd::EOR, 0, WRAPPED, WRAPPED, va));
        self.emit(arm64::simd3(simd::ORR, 0, WRAPPED, WRAPPED, TEMP));
        self.saturated_if_nonzero();
    }

    /// SXTL/UXTL of a half of `n` (narrow lane size `size`).
    fn widen(&mut self, signed: bool, upper: bool, size: u32, d: Reg, n: Reg) {
        let word = arm64::sign_extend_long(upper, size, d, n);
        // UXTL is USHLL: the U bit (29) set
        self.emit(if signed { word } else { word | 1 << 29 });
    }

    /// `FLUSH_MASK` and `SMALLEST_NORMAL` from `VSCR[NJ]`, always emitted (VSCR[NJ] read now:
    /// mtvscr may change it)
    pub(super) fn emit_flush_constants(&mut self) {
        use host::*;
        self.emit(arm64::ldr_w(A, STATE, vscr()));
        self.emit(arm64::ubfx(false, A, A, VSCR_NON_JAVA_BIT, 1));
        // 0 or all ones, then the magnitude bits
        self.emit(arm64::sub_reg(false, A, 31, A));
        self.asm.load_constant(false, B, 0x7FFF_FFFF);
        self.emit(arm64::logic_reg(false, arm64::Logic::And, false, A, A, B));
        self.emit(arm64::dup_general(2, FLUSH_MASK, A));
        self.asm.load_constant(false, A, 0x0080_0000);
        self.emit(arm64::dup_general(2, SMALLEST_NORMAL, A));
    }

    /// `FLUSH_MASK` and `SMALLEST_NORMAL` for `flush`, cached across consecutive VMX float ops
    /// in the block until a helper call (`mtvscr`) or loop head
    fn flush_constants(&mut self) {
        // FPCR.FZ flushes (`FloatMode::VectorHardware`): no constants
        if self.float_mode == super::FloatMode::VectorHardware
            || !self.in_stub && self.vscr_flush_ready
        {
            return;
        }
        self.emit_flush_constants();
        if !self.in_stub {
            self.vscr_flush_ready = true;
        }
    }

    /// Non-Java mode: copies `src` to `dst` with denormal lanes flushed to signed zero
    /// (clobbers TEMP; leaves `src` intact when `dst != src`)
    fn flush_to(&mut self, dst: Reg, src: Reg) {
        debug_assert_ne!(self.float_mode, super::FloatMode::VectorHardware);
        // Lanes with |src| below the smallest normal (zero included: unchanged by clearing;
        // NaN compares false). FPCR.FZ is clear in software-flushing blocks, so the absolute
        // compare sees denormals as they are
        self.emit(arm64::simd3(simd::FACGT, 0, TEMP, SMALLEST_NORMAL, src));
        self.emit(arm64::simd3(simd::AND, 0, TEMP, TEMP, FLUSH_MASK));
        self.emit(arm64::simd3(simd::BIC, 0, dst, src, TEMP));
    }

    /// A float operation's operand: guest VR `register`, held in `src`, copied to `dst`
    /// flushed. A value this block's float operations made is flushed already
    /// (`flushed_vrs`): it is only moved (in a slow path nothing is assumed)
    fn flushed_input(&mut self, dst: Reg, src: Reg, register: usize) {
        if self.reads_flushed(register) {
            self.move_vr(dst, src);
        } else {
            self.flush_to(dst, src);
        }
    }

    /// A float operation's operand that the operation only reads: guest VR `register`, held in
    /// `src`, flushed into `scratch`, or `src` itself when this block's float operations made
    /// it (flushed already, `flushed_vrs`): no copy then
    fn flushed_operand(&mut self, scratch: Reg, src: Reg, register: usize) -> Reg {
        if self.reads_flushed(register) {
            src
        } else {
            self.flush_to(scratch, src);
            scratch
        }
    }

    /// Whether every one of `registers` holds a flushed value (`flushed_vrs`; nothing is
    /// assumed in a slow path). An operation moving whole words of them makes one too
    fn all_flushed(&self, registers: &[usize]) -> bool {
        !self.in_stub && registers.iter().all(|&r| self.flushed_vrs.holds(r))
    }

    /// After `commit_vr`: `register` holds a flushed value when `flushed` (whole words of
    /// flushed values: copies, word splats, merges and permutes)
    fn mark_flushed_if(&mut self, register: usize, flushed: bool) {
        if flushed {
            self.flushed_vrs.mark(register);
        }
    }

    /// Whether every one of `registers` is known free of signaling NaNs (`quiet_vrs`).
    /// Operations moving whole 32-bit float words (`LANE_WORD`) preserve this property;
    /// byte or halfword shuffles can splice pieces of two floats into an SNaN bit pattern.
    fn all_quiet(&self, registers: &[usize]) -> bool {
        !self.in_stub && registers.iter().all(|&r| self.quiet_vrs.holds(r))
    }

    fn mark_quiet_if(&mut self, register: usize, quiet: bool) {
        if quiet {
            self.quiet_vrs.mark(register);
        }
    }

    /// Non-Java mode: denormal lanes of `v` become zero of their sign (clobbers TEMP)
    fn flush(&mut self, v: Reg) {
        if self.float_mode != super::FloatMode::VectorHardware {
            self.flush_to(v, v);
        }
    }

    /// Whether a float operation reads guest VR `register` flushed as it is: the host flushes
    /// (FPCR.FZ, `FloatMode::VectorHardware`), or this block's float operations made its value
    /// (`flushed_vrs`; nothing is assumed in a slow path)
    fn reads_flushed(&self, register: usize) -> bool {
        self.float_mode == super::FloatMode::VectorHardware
            || !self.in_stub && self.flushed_vrs.holds(register)
    }

    /// The propagating binary/FMLA operations can have no NaN operands when every result
    /// lane is numeric. Only a result containing a NaN needs the operand-priority repair.
    /// FMAXV makes one NaN lane give a NaN, which compares unordered; flushing above
    /// preserves NaN classification.
    fn vector_nan_priority(&mut self, operands: &[Reg]) {
        self.emit(arm64::fmaxv_single(TEMP, RESULT));
        self.emit(arm64::fcmp_single(TEMP, TEMP));
        let known = self.asm.snapshot();
        let entry = self.asm.label();
        let join = self.asm.label();
        self.asm.b_cond_to(arm64::cond::VS, entry);
        self.asm.bind(join);
        self.slow.push(super::Slow::NanRepair {
            entry,
            join,
            operands: operands.to_vec(),
        });
        // The repair writes RESULT and its scratch registers; it only reads the operands
        // (cache registers among them, `flushed_operand`). A state load known in those it
        // writes is invalid on one way into this join
        let changed = [(true, RESULT), (true, TEMP), (true, WRAPPED)];
        self.asm.restore(known, &changed);
    }

    /// Copies `src` to `dst` with any signaling NaN lanes quieted (`| 0x0040_0000`), leaving
    /// finite, infinite, and quiet-NaN lanes bit-for-bit unchanged (clobbers TEMP, WRAPPED).
    pub(super) fn quiet_nan_lanes(&mut self, dst: Reg, src: Reg) {
        self.emit(arm64::simd3(simd::FCMEQ, 0, TEMP, src, src));
        self.emit(arm64::movi_words_shifted(
            WRAPPED,
            SINGLE_QUIET_NAN_BYTE,
            SINGLE_QUIET_NAN_SHIFT,
        ));
        self.emit(arm64::simd3(simd::BIC, 0, TEMP, WRAPPED, TEMP));
        self.emit(arm64::simd3(simd::ORR, 0, dst, src, TEMP));
    }

    /// Cold path for `vmsum3fp128` / `vmsum4fp128` when any lane product `RESULT = TABLE * SECOND`
    /// is NaN or ±Inf: repairs finite-factor overflow to default QNaN and applies VMX operand NaN
    /// priority into `THIRD` (preserving `TABLE` and `SECOND` for `exact_dot`).
    pub(super) fn emit_dot_nan_overflow_repair(&mut self) {
        self.emit(arm64::simd3(simd::FSUB, 0, THIRD, RESULT, RESULT));
        self.emit(arm64::simd3(simd::FCMEQ, 0, THIRD, THIRD, THIRD));
        self.emit(arm64::simd2(simd::NOT, 0, THIRD, THIRD));
        for factor in [TABLE, SECOND] {
            self.emit(arm64::simd3(simd::FSUB, 0, TEMP, factor, factor));
            self.emit(arm64::simd3(simd::FCMEQ, 0, TEMP, TEMP, TEMP));
            self.emit(arm64::simd3(simd::AND, 0, THIRD, THIRD, TEMP));
        }
        // Default QNaN 0x7FC0_0000 = (0x7F << 24) | (0xC0 << 16).
        self.emit(arm64::movi_words_shifted(TEMP, 0x7F, 24));
        self.emit(arm64::movi_words_shifted(WRAPPED, 0xC0, 16));
        self.emit(arm64::simd3(simd::ORR, 0, WRAPPED, TEMP, WRAPPED));
        self.emit(arm64::simd3(simd::BSL, 0, THIRD, WRAPPED, RESULT));
        self.emit(arm64::simd3(simd::ORR, 0, RESULT, THIRD, THIRD));
        self.nan_override(SECOND);
        self.nan_override(TABLE);
        self.emit(arm64::simd3(simd::ORR, 0, THIRD, RESULT, RESULT));
    }

    /// RESULT = v quieted in the lanes where `v` is a NaN (applied from the lowest-priority
    /// operand up, so the first NaN in operand order wins; clobbers TEMP, WRAPPED)
    pub(super) fn nan_override(&mut self, v: Reg) {
        // TEMP = lanes that are NaN (not equal to themselves)
        self.emit(arm64::simd3(simd::FCMEQ, 0, TEMP, v, v));
        self.emit(arm64::simd2(simd::NOT, 0, TEMP, TEMP));
        self.emit(arm64::movi_words_shifted(
            WRAPPED,
            SINGLE_QUIET_NAN_BYTE,
            SINGLE_QUIET_NAN_SHIFT,
        ));
        // The quieted NaNs in WRAPPED: `v` itself stays (vmsum's one rounding reads it again)
        self.emit(arm64::simd3(simd::ORR, 0, WRAPPED, v, WRAPPED));
        self.emit(arm64::simd3(simd::BSL, 0, TEMP, WRAPPED, RESULT));
        self.emit(arm64::simd3(simd::ORR, 0, RESULT, TEMP, TEMP));
    }

    /// Loads a 16-byte table into `v` (its address as a constant; clobbers CONSTANT only, so
    /// the address registers of an access stay intact).
    /// Words of `v` holding FLOAT16 halves (zero-extended) to singles, as the interpreter's
    /// `half_to_float`: the format has no infinities or NaNs, so exponent 31 is a number
    /// (2^16 and up) where FCVTL would make them; integer work, exact under any FPCR.
    /// Clobbers TABLE, THIRD, TEMP, WRAPPED.
    fn unpack_halves(&mut self, v: Reg) {
        // THIRD = magnitude, v = sign moved to bit 31
        self.emit(arm64::mvni_words_shifted(TEMP, HALF_SIGN_BYTE, 8));
        self.emit(arm64::simd3(simd::AND, 0, THIRD, v, TEMP));
        self.emit(arm64::simd3(simd::EOR, 0, v, v, THIRD));
        self.emit(arm64::shl_words(v, v, HALF_TO_SINGLE_SIGN));
        // Normal: magnitude << 13 plus the exponent bias difference
        self.emit(arm64::shl_words(TEMP, THIRD, HALF_TO_SINGLE_MANTISSA));
        self.emit(arm64::movi_words_shifted(
            WRAPPED,
            HALF_TO_SINGLE_BIAS_BYTE,
            24,
        ));
        self.emit(arm64::simd3(simd::ADD, 2, TEMP, TEMP, WRAPPED));
        // Zero and subnormal (magnitude below 0x400): mantissa * 2^-24, exact
        self.emit(arm64::ucvtf_vector(
            WRAPPED,
            THIRD,
            HALF_SUBNORMAL_FRACTION_BITS,
        ));
        self.emit(arm64::movi_words_shifted(TABLE, HALF_NORMAL_BYTE, 8));
        self.emit(arm64::simd3(simd::CMHI, 2, TABLE, TABLE, THIRD));
        self.emit(arm64::simd3(simd::BSL, 0, TABLE, WRAPPED, TEMP));
        self.emit(arm64::simd3(simd::ORR, 0, v, v, TABLE));
    }

    fn load_constant_vector(&mut self, v: Reg, bytes: &'static [u8; 16]) {
        self.asm
            .load_constant(true, host::CONSTANT, bytes.as_ptr() as u64);
        self.emit(arm64::ldr_q(v, host::CONSTANT, 0));
    }

    /// lvlx / lvrx: the aligned 16 bytes holding the address, shifted by its offset sh
    /// (`interpreter::vector::load_store`). With host lane i = guest element 15 - i of the
    /// loaded block, result lane i is block lane i - sh (lvlx) or i + 16 - sh (lvrx); TBL
    /// gives 0 for indices past 15 (the zero fill).
    fn vector_shifted_load(
        &mut self,
        handler: u64,
        left: bool,
        register: usize,
        word: u32,
        pc: u32,
        index: usize,
    ) {
        use host::*;
        if !self.fast {
            self.fallback_handler(handler, word, pc, index);
            return;
        }
        self.effective_address(super::Form::Indexed, word);
        self.emit(arm64::ubfx(false, VALUE, ADDRESS, 0, 4));
        self.emit(arm64::lsr(false, ADDRESS, ADDRESS, 4));
        self.emit(arm64::lsl(false, ADDRESS, ADDRESS, 4));
        let entry = self.slow_entry();
        let join = self.asm.label();
        let base = if self.fastmem {
            self.emit(arm64::mov(B, ADDRESS));
            self.fault_sites.push((self.asm.code.len(), entry));
            SPARE
        } else {
            self.translate_page_table([A, B, C, D], false, 1, entry);
            PHYSICAL
        };
        self.emit(arm64::ldr_q_reg(TABLE, base, B));
        self.reverse_vector(TABLE);
        if left {
            // i - sh
            self.emit(arm64::dup_general(0, SECOND, VALUE));
            self.load_constant_vector(THIRD, &ASCENDING);
            self.emit(arm64::simd3(simd::SUB, 0, THIRD, THIRD, SECOND));
        } else {
            // i + 16 - sh
            self.asm.load_constant(false, A, 16);
            self.emit(arm64::sub_reg(false, A, A, VALUE));
            self.emit(arm64::dup_general(0, SECOND, A));
            self.load_constant_vector(THIRD, &ASCENDING);
            self.emit(arm64::simd3(simd::ADD, 0, THIRD, THIRD, SECOND));
        }
        self.emit(arm64::tbl1(RESULT, TABLE, THIRD));
        self.bind_join(join);
        let vd = self.dst_vr(register, RESULT);
        self.move_vr(vd, RESULT);
        self.commit_vr(vd, register);
        self.push_handler_slow(
            entry,
            join,
            handler,
            word,
            pc,
            index,
            Vec::new(),
            Some(vr(register)),
        );
    }

    /// stvlx / stvrx: the register's bytes from the start (stvlx: to the address's block
    /// end) or its end (stvrx: the block's bytes before the address), merged into the aligned
    /// block by a byte mask. With host lane i = guest element 15 - i: block lane i takes
    /// register lane i + sh (stvlx, where i < 16 - sh) or i + sh - 16 (stvrx, where
    /// i >= 16 - sh).
    fn vector_shifted_store(
        &mut self,
        handler: u64,
        left: bool,
        register: usize,
        word: u32,
        pc: u32,
        index: usize,
    ) {
        use host::*;
        // 16-byte vector stores are bulk data writes, never lock releases; a later
        // 32/64-bit store still orders them.
        if !self.fast {
            self.fallback_handler(handler, word, pc, index);
            return;
        }
        self.effective_address(super::Form::Indexed, word);
        let vsrc = self.src_vr(register, TABLE);
        self.emit(arm64::ubfx(false, VALUE, ADDRESS, 0, 4));
        self.emit(arm64::lsr(false, ADDRESS, ADDRESS, 4));
        self.emit(arm64::lsl(false, ADDRESS, ADDRESS, 4));
        let entry = self.slow_entry();
        let join = self.asm.label();
        let base = if self.fastmem {
            self.emit(arm64::mov(B, ADDRESS));
            SPARE
        } else {
            self.translate_page_table([A, B, C, D], true, 1, entry);
            PHYSICAL
        };
        self.load_constant_vector(THIRD, &ASCENDING);
        // TBL indices: lane + sh (- 16 for stvrx)
        self.emit(arm64::dup_general(0, SECOND, VALUE));
        self.emit(arm64::simd3(simd::ADD, 0, SECOND, THIRD, SECOND));
        if !left {
            self.emit(arm64::movi(0, TEMP, 16));
            self.emit(arm64::simd3(simd::SUB, 0, SECOND, SECOND, TEMP));
        }
        self.emit(arm64::tbl1(RESULT, vsrc, SECOND));
        // Only the bytes the instruction covers are stored: [sh, 16) of the block for stvlx,
        // [0, sh) for stvrx (none when sh = 0), as the interpreter. Loading the whole block,
        // merging and storing it back undid other threads' stores to the rest of the block
        // between the load and the store (Fable II's heap: string bytes over map nodes and
        // free lists, only with guest threads on several cores)
        self.reverse_vector(RESULT);
        self.emit(arm64::str_q(RESULT, CONTEXT, super::CONTEXT_SCRATCH));
        // C: the first covered byte in the scratch, D: in guest memory, VALUE: their count
        self.emit(arm64::add_imm(true, C, CONTEXT, super::CONTEXT_SCRATCH));
        self.emit(arm64::add_reg(true, D, base, B, 0));
        if left {
            self.emit(arm64::add_reg(true, C, C, VALUE, 0));
            self.emit(arm64::add_reg(true, D, D, VALUE, 0));
            self.asm.load_constant(false, A, 16);
            self.emit(arm64::sub_reg(false, VALUE, A, VALUE));
        }
        // By the count's bits: 16, 8, 4, 2, 1 bytes (16 only when the block is whole)
        for (bit, bytes) in [(4u32, 16u32), (3, 8), (2, 4), (1, 2), (0, 1)] {
            let skip = self.begin_conditional();
            self.emit(arm64::ubfx(false, A, VALUE, bit, 1));
            self.asm.compare_zero_to(A, false, false, skip);
            if bytes == 16 {
                self.emit(arm64::ldr_q_reg(TEMP, C, ZERO));
                if self.fastmem {
                    self.fault_sites.push((self.asm.code.len(), entry));
                }
                self.emit(arm64::str_q_reg(TEMP, D, ZERO));
            } else {
                self.emit(arm64::load_store_register(bytes, true, E, C, ZERO, false));
                if self.fastmem {
                    self.fault_sites.push((self.asm.code.len(), entry));
                }
                self.emit(arm64::load_store_register(bytes, false, E, D, ZERO, false));
            }
            if bit != 0 {
                self.emit(arm64::add_imm(true, C, C, bytes));
                self.emit(arm64::add_imm(true, D, D, bytes));
            }
            self.end_conditional(skip);
        }
        self.bind_join(join);
        self.push_handler_slow(entry, join, handler, word, pc, index, Vec::new(), None);
    }

    /// lvx/stvx (aligned 16 bytes) and stvebx/stvehx/stvewx (the element at the address).
    #[allow(clippy::too_many_arguments)]
    fn vector_access(
        &mut self,
        handler: u64,
        store: bool,
        bytes: u32,
        register: usize,
        word: u32,
        pc: u32,
        index: usize,
    ) {
        use host::*;
        // Vector element/unaligned stores are bulk data writes, never lock releases.
        if !self.fast {
            self.fallback_handler(handler, word, pc, index);
            return;
        }
        // Effective address (32 bits) aligned to the access: it never crosses a page. A byte
        // needs no alignment, and AND with no bits cleared has no encoding: a 32-bit move
        let align = |d: Reg, n: Reg| match bytes.trailing_zeros() {
            0 => arm64::logic_reg(false, arm64::Logic::Orr, false, d, arm64::ZR, n),
            bits => arm64::clear_low_bits(d, n, bits),
        };
        if ra(word) == 0 {
            let b = self.src(rb(word), B);
            self.emit(align(ADDRESS, b));
        } else {
            self.effective_address(super::Form::Indexed, word);
            self.emit(align(ADDRESS, ADDRESS));
        }
        let store_vr_src = store.then(|| self.src_vr(register, RESULT));
        let load_vr_dst = (!store).then(|| self.dst_vr(register, RESULT));
        let entry = self.slow_entry();
        let join = self.asm.label();
        // Registers either way changes; what else is known survives (the slow path reloads it)
        let target_vr = load_vr_dst.unwrap_or(RESULT);
        let changed: Vec<(bool, Reg)> = [T0, T1, T2, T3, E, VALUE]
            .map(|register| (false, register))
            .into_iter()
            .chain([(true, RESULT), (true, target_vr)])
            .collect();
        let known: Vec<arm64::Known> = self
            .asm
            .snapshot()
            .into_iter()
            .filter(|known| !changed.contains(&(known.vector, known.register)))
            .collect();
        let (base, offset_reg) = if self.fastmem {
            (SPARE, ADDRESS)
        } else {
            self.translate_page_table([T0, T1, T2, T3], store, 1, entry);
            (PHYSICAL, T1)
        };
        if let Some(vsrc) = store_vr_src {
            self.reverse_vector_into(RESULT, vsrc);
            if bytes == VECTOR_BYTES {
                if self.fastmem {
                    self.fault_sites.push((self.asm.code.len(), entry));
                }
                self.emit(arm64::str_q_reg(RESULT, base, offset_reg));
            } else {
                // The element's bytes in guest order, through the context's scratch. E, not
                // T2: with fastmem T0 and T2 hold cached guest GPRs (`FASTMEM_CACHE_REGISTERS`)
                self.emit(arm64::str_q(RESULT, CONTEXT, super::CONTEXT_SCRATCH));
                self.emit(arm64::ubfx(false, E, ADDRESS, 0, 4));
                self.emit(arm64::add_imm(true, T3, CONTEXT, super::CONTEXT_SCRATCH));
                self.emit(arm64::load_store_register(bytes, true, VALUE, T3, E, false));
                if self.fastmem {
                    self.fault_sites.push((self.asm.code.len(), entry));
                }
                self.emit(arm64::load_store_register(
                    bytes, false, VALUE, base, offset_reg, false,
                ));
            }
        } else {
            if self.fastmem {
                self.fault_sites.push((self.asm.code.len(), entry));
            }
            self.emit(arm64::ldr_q_reg(target_vr, base, offset_reg));
            self.reverse_vector(target_vr);
        }
        self.bind_join(join);
        self.asm.restore(known.clone(), &[]);
        if let Some(vd) = load_vr_dst {
            self.commit_vr(vd, register);
        }
        self.push_handler_slow(
            entry,
            join,
            handler,
            word,
            pc,
            index,
            // The handler wrote the destination: what was known of it is old
            known
                .into_iter()
                .filter(|known| store || !known.covers(vr(register), VECTOR_BYTES))
                .collect(),
            (load_vr_dst == Some(RESULT)).then(|| vr(register)),
        );
    }
}
