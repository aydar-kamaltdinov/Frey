// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A small AArch64 assembler for the JIT: each function returns the encoding of one host
//! instruction (ARM ARM C6), and [`Assembler`] collects them with labels that may be bound
//! before or after the branches to them. Only what the translator emits is here.

/// Host registers by number; 31 is XZR or SP depending on the instruction.
/// DMB ISH: a full data memory barrier, inner shareable (all cores)
pub const DMB_ISH: u32 = 0xD503_3BBF;
/// DMB ISHST: stores before ordered before stores after
pub const DMB_ISHST: u32 = 0xD503_3ABF;
/// DMB ISHLD: loads before ordered before loads and stores after
pub const DMB_ISHLD: u32 = 0xD503_39BF;

pub type Reg = u32;
pub const ZR: Reg = 31;
pub const SP: Reg = 31;
pub const FP: Reg = 29;
pub const LR: Reg = 30;

pub const INSTRUCTION_BYTES: usize = 4;

/// Condition codes (B.cond, CSEL, CSET).
#[allow(dead_code)]
pub mod cond {
    pub const EQ: u32 = 0;
    pub const NE: u32 = 1;
    /// Unsigned higher or same / lower
    pub const HS: u32 = 2;
    pub const LO: u32 = 3;
    /// Unsigned higher / lower or same
    pub const HI: u32 = 8;
    pub const LS: u32 = 9;
    pub const GE: u32 = 10;
    pub const LT: u32 = 11;
    pub const GT: u32 = 12;
    pub const LE: u32 = 13;
    /// Negative (after FCMP: less than) / overflow set and clear (after FCMP: unordered)
    pub const MI: u32 = 4;
    pub const VS: u32 = 6;
    pub const VC: u32 = 7;

    /// Negates a condition code (EQ ↔ NE, LT ↔ GE, LO ↔ HS, GT ↔ LE, HI ↔ LS).
    pub const fn invert(condition: u32) -> u32 {
        condition ^ 1
    }
}

/// Scalar double-precision data processing (ARM ARM C7.2): FADD/FSUB/FMUL Dd, Dn, Dm
pub mod fp {
    pub const FADD: u32 = 0x1E60_2800;
    pub const FSUB: u32 = 0x1E60_3800;
    pub const FMUL: u32 = 0x1E60_0800;
    pub const FDIV: u32 = 0x1E60_1800;
}

pub fn fp3(op: u32, d: Reg, n: Reg, m: Reg) -> u32 {
    op | (m << 16) | (n << 5) | d
}

/// FMADD Dd, Dn, Dm, Da: Da + Dn × Dm, one rounding
pub fn fmadd(d: Reg, n: Reg, m: Reg, a: Reg) -> u32 {
    0x1F40_0000 | (m << 16) | (a << 10) | (n << 5) | d
}

/// FNMSUB Dd, Dn, Dm, Da: Dn × Dm - Da, one rounding
pub fn fnmsub(d: Reg, n: Reg, m: Reg, a: Reg) -> u32 {
    0x1F60_8000 | (m << 16) | (a << 10) | (n << 5) | d
}

/// FSQRT Dd, Dn
pub fn fsqrt_d(d: Reg, n: Reg) -> u32 {
    0x1E61_C000 | (n << 5) | d
}

/// FNEG Dd, Dn
pub fn fneg_d(d: Reg, n: Reg) -> u32 {
    0x1E61_4000 | (n << 5) | d
}

/// FABS Dd, Dn (the sign bit alone: a NaN keeps its payload)
pub fn fabs_d(d: Reg, n: Reg) -> u32 {
    0x1E60_C000 | (n << 5) | d
}

/// CLZ Xd, Xn
pub fn clz_x(d: Reg, n: Reg) -> u32 {
    0xDAC0_1000 | (n << 5) | d
}

/// FCMP Dn, Dm
pub fn fcmp(n: Reg, m: Reg) -> u32 {
    0x1E60_2000 | (m << 16) | (n << 5)
}

/// FCMP Dn, #0.0
pub fn fcmp_zero(n: Reg) -> u32 {
    0x1E60_2008 | (n << 5)
}

/// FCSEL Dd, Dn, Dm, cond: the bits of Dn if `condition` holds, else of Dm
pub fn fcsel_d(d: Reg, n: Reg, m: Reg, condition: u32) -> u32 {
    0x1E60_0C00 | (m << 16) | (condition << 12) | (n << 5) | d
}

/// SCVTF Dd, Xn
pub fn scvtf_double(d: Reg, n: Reg) -> u32 {
    0x9E62_0000 | (n << 5) | d
}

/// FCVTZS Wd, Dn (saturating; NaN gives 0)
pub fn fcvtzs_word(d: Reg, n: Reg) -> u32 {
    0x1E78_0000 | (n << 5) | d
}

/// FCVTZS Xd, Dn (toward zero) and FCVTNS Xd, Dn (to nearest, ties to even): saturating; NaN
/// gives 0
pub fn fcvtzs_doubleword(d: Reg, n: Reg) -> u32 {
    0x9E78_0000 | (n << 5) | d
}
pub fn fcvtns_doubleword(d: Reg, n: Reg) -> u32 {
    0x9E60_0000 | (n << 5) | d
}
/// FRINTI Dd, Dn: round double to integral value using current FPCR.RMode
pub fn frinti_double(d: Reg, n: Reg) -> u32 {
    0x1E67_C000 | (n << 5) | d
}

/// FMOV Xd, Dn and FMOV Dd, Xn
pub fn fmov_double_to_general(d: Reg, n: Reg) -> u32 {
    0x9E66_0000 | (n << 5) | d
}
pub fn fmov_general_to_double(d: Reg, n: Reg) -> u32 {
    0x9E67_0000 | (n << 5) | d
}

// Loads and stores, unsigned scaled offset

/// LDR/STR of `bytes` (1, 2, 4, 8) at [Xn, #offset]; `offset` a multiple of `bytes`.
pub fn load_store_offset(bytes: u32, load: bool, t: Reg, n: Reg, offset: u32) -> u32 {
    debug_assert!(offset % bytes == 0 && offset / bytes < 4096);
    let size = bytes.trailing_zeros();
    (size << 30) | 0x3900_0000 | ((load as u32) << 22) | ((offset / bytes) << 10) | (n << 5) | t
}

pub fn ldr_x(t: Reg, n: Reg, offset: u32) -> u32 {
    load_store_offset(8, true, t, n, offset)
}

/// LDR Xt, label (PC-relative literal load, signed byte `offset` in ±1 MiB, multiple of 4).
pub fn ldr_x_literal(t: Reg, offset: i32) -> u32 {
    debug_assert!(offset % 4 == 0 && (-(1 << 20)..(1 << 20)).contains(&offset));
    0x5800_0000 | ((((offset / 4) as u32) & 0x7ffff) << 5) | t
}
/// CASAL Ws/Xs, Wt/Xt, [Xn] (LSE): if [Xn] equals s, stores t; s gets the old value.
/// Acquire and release.
pub fn casal(wide: bool, s: Reg, t: Reg, n: Reg) -> u32 {
    (if wide { 0xC8E0_FC00 } else { 0x88E0_FC00 }) | (s << 16) | (n << 5) | t
}

/// LDAR Wt/Xt, [Xn]: a load with acquire.
pub fn ldar(wide: bool, t: Reg, n: Reg) -> u32 {
    (if wide { 0xC8DF_FC00 } else { 0x88DF_FC00 }) | (n << 5) | t
}

/// LDAPR (`rcpc`, FEAT_LRCPC) or LDAR of `bytes` at [Xn], aligned: later loads and stores are
/// seen after it. LDAR also waits for this thread's earlier STLR
pub fn load_acquire(bytes: u32, rcpc: bool, t: Reg, n: Reg) -> u32 {
    let size = bytes.trailing_zeros() << 30;
    let load = if rcpc { 0x38BF_C000 } else { 0x08DF_FC00 };
    load | size | (n << 5) | t
}

/// STLR Wt/Xt, [Xn]: an aligned store with release.
pub fn stlr(wide: bool, t: Reg, n: Reg) -> u32 {
    (if wide { 0xC89F_FC00 } else { 0x889F_FC00 }) | (n << 5) | t
}

pub fn str_x(t: Reg, n: Reg, offset: u32) -> u32 {
    load_store_offset(8, false, t, n, offset)
}
pub fn ldr_w(t: Reg, n: Reg, offset: u32) -> u32 {
    load_store_offset(4, true, t, n, offset)
}
pub fn str_w(t: Reg, n: Reg, offset: u32) -> u32 {
    load_store_offset(4, false, t, n, offset)
}
pub fn ldrb(t: Reg, n: Reg, offset: u32) -> u32 {
    load_store_offset(1, true, t, n, offset)
}

/// LDR/STR of `bytes` at [Xn, Xm] (`scaled`: Xm LSL log2(bytes)).
pub fn load_store_register(bytes: u32, load: bool, t: Reg, n: Reg, m: Reg, scaled: bool) -> u32 {
    let size = bytes.trailing_zeros();
    // option 011 = LSL/UXTX
    (size << 30)
        | 0x3820_6800
        | ((load as u32) << 22)
        | (m << 16)
        | ((scaled as u32) << 12)
        | (n << 5)
        | t
}

/// LDR/STR at [Xn, Wm, UXTW] (option 010 instead of 011).
pub fn load_store_uxtw(bytes: u32, load: bool, t: Reg, n: Reg, m: Reg) -> u32 {
    load_store_register(bytes, load, t, n, m, false) & !(1 << 13)
}

/// STP / LDP Xa, Xb, [SP, #offset]! / [SP], #offset / [SP, #offset].
pub fn stp_pre(a: Reg, b: Reg, offset: i32) -> u32 {
    0xA980_0000 | ((((offset / 8) as u32) & 0x7f) << 15) | (b << 10) | (SP << 5) | a
}
pub fn ldp_post(a: Reg, b: Reg, offset: i32) -> u32 {
    0xA8C0_0000 | ((((offset / 8) as u32) & 0x7f) << 15) | (b << 10) | (SP << 5) | a
}
pub fn stp(a: Reg, b: Reg, offset: i32) -> u32 {
    0xA900_0000 | ((((offset / 8) as u32) & 0x7f) << 15) | (b << 10) | (SP << 5) | a
}
pub fn ldp(a: Reg, b: Reg, offset: i32) -> u32 {
    0xA940_0000 | ((((offset / 8) as u32) & 0x7f) << 15) | (b << 10) | (SP << 5) | a
}
/// STP Da, Db, [SP, #offset] (signed offset, multiple of 8)
pub fn stp_double(a: Reg, b: Reg, offset: i32) -> u32 {
    0x6D00_0000 | ((((offset / 8) as u32) & 0x7f) << 15) | (b << 10) | (SP << 5) | a
}
/// LDP Da, Db, [SP, #offset]
pub fn ldp_double(a: Reg, b: Reg, offset: i32) -> u32 {
    0x6D40_0000 | ((((offset / 8) as u32) & 0x7f) << 15) | (b << 10) | (SP << 5) | a
}
/// LDP Xa, Xb, [Xbase, #offset] (signed offset, multiple of 8)
pub fn ldp_from(a: Reg, b: Reg, base: Reg, offset: i32) -> u32 {
    0xA940_0000 | ((((offset / 8) as u32) & 0x7f) << 15) | (b << 10) | (base << 5) | a
}

// Arithmetic. `wide` selects X (64-bit) over W (32-bit) registers.

fn sf(wide: bool) -> u32 {
    (wide as u32) << 31
}

/// ADD / SUB Xd|SP, Xn|SP, #imm12.
pub fn add_imm(wide: bool, d: Reg, n: Reg, imm: u32) -> u32 {
    debug_assert!(imm < 4096);
    sf(wide) | 0x1100_0000 | (imm << 10) | (n << 5) | d
}
pub fn sub_imm(wide: bool, d: Reg, n: Reg, imm: u32) -> u32 {
    debug_assert!(imm < 4096);
    sf(wide) | 0x5100_0000 | (imm << 10) | (n << 5) | d
}
/// SUBS Rd, Rn, #imm12. LS holds when the subtraction borrows or yields zero.
pub fn subs_imm(wide: bool, d: Reg, n: Reg, imm: u32) -> u32 {
    debug_assert!(imm < 4096);
    sf(wide) | 0x7100_0000 | (imm << 10) | (n << 5) | d
}
/// CMP Rn, #imm12 (SUBS ZR).
pub fn cmp_imm(wide: bool, n: Reg, imm: u32) -> u32 {
    subs_imm(wide, ZR, n, imm)
}

/// CMN Rn, #imm12 (ADDS ZR, Rn, #imm): compares with -imm.
pub fn cmn_imm(wide: bool, n: Reg, imm: u32) -> u32 {
    debug_assert!(imm < 4096);
    sf(wide) | 0x3100_001F | (imm << 10) | (n << 5)
}

/// CCMN Rn, #imm5, #0, cond. Clear NZCV when the condition is false.
pub fn ccmn_imm(wide: bool, n: Reg, imm: u32, condition: u32) -> u32 {
    debug_assert!(imm < 32 && condition < 16);
    sf(wide) | 0x3A40_0800 | (imm << 16) | (condition << 12) | (n << 5)
}

/// CCMP Xn, Xm, #0, cond. A false condition leaves Z clear.
pub fn ccmp_x(n: Reg, m: Reg, condition: u32) -> u32 {
    debug_assert!(condition < 16);
    0xFA40_0000 | (m << 16) | (condition << 12) | (n << 5)
}

/// ADD / SUB Rd, Rn, Rm, LSL #shift.
pub fn add_reg(wide: bool, d: Reg, n: Reg, m: Reg, shift: u32) -> u32 {
    sf(wide) | 0x0B00_0000 | (m << 16) | (shift << 10) | (n << 5) | d
}
pub fn sub_reg(wide: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    sf(wide) | 0x4B00_0000 | (m << 16) | (n << 5) | d
}
/// CMP Rn, Rm (SUBS ZR).
pub fn cmp_reg(wide: bool, n: Reg, m: Reg) -> u32 {
    sf(wide) | 0x6B00_001F | (m << 16) | (n << 5)
}
/// UDIV Rd, Rn, Rm (a zero divisor gives 0)
pub fn udiv(wide: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    sf(wide) | 0x1AC0_0800 | (m << 16) | (n << 5) | d
}
/// SDIV Rd, Rn, Rm (a zero divisor gives 0; MIN / -1 gives MIN)
pub fn sdiv(wide: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    sf(wide) | 0x1AC0_0C00 | (m << 16) | (n << 5) | d
}
/// SMULL Xd, Wn, Wm (signed 32 × 32 → 64)
pub fn smull(d: Reg, n: Reg, m: Reg) -> u32 {
    0x9B20_7C00 | (m << 16) | (n << 5) | d
}
/// UMULL Xd, Wn, Wm (unsigned 32 × 32 → 64)
pub fn umull(d: Reg, n: Reg, m: Reg) -> u32 {
    0x9BA0_7C00 | (m << 16) | (n << 5) | d
}
/// SMULH Xd, Xn, Xm (high doubleword of the signed 64 × 64 product)
pub fn smulh(d: Reg, n: Reg, m: Reg) -> u32 {
    0x9B40_7C00 | (m << 16) | (n << 5) | d
}
/// MUL Rd, Rn, Rm (MADD with ZR).
pub fn mul(wide: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    sf(wide) | 0x1B00_7C00 | (m << 16) | (n << 5) | d
}
/// UMULH Xd, Xn, Xm (unsigned 64 × 64 → high 64).
pub fn umulh(d: Reg, n: Reg, m: Reg) -> u32 {
    0x9BC0_7C00 | (m << 16) | (n << 5) | d
}
/// MRS Xt, CNTVCT_EL0.
pub fn mrs_cntvct(t: Reg) -> u32 {
    0xD53B_E040 | t
}

/// Logical shifted register: AND, ORR, EOR, ANDS, and their inverted-operand forms.
#[derive(Clone, Copy)]
pub enum Logic {
    And = 0,
    Orr = 1,
    Eor = 2,
    Ands = 3,
}

/// AND / ORR / EOR / ANDS Rd, Rn, #value when `value` is a bitmask immediate (a rotated run of ones
/// repeated in elements of 2-64 bits, ARMv8 DecodeBitMasks); None otherwise. Masks of rlwinm
/// and many andi./ori operands are: one instruction instead of a constant built in a register.
pub fn logic_imm(wide: bool, op: Logic, d: Reg, n: Reg, value: u64) -> Option<u32> {
    let (big_n, immr, imms) = bitmask_immediate(value, wide)?;
    Some(
        sf(wide)
            | ((op as u32) << 29)
            | 0x1200_0000
            | (big_n << 22)
            | (immr << 16)
            | (imms << 10)
            | (n << 5)
            | d,
    )
}

/// The (N, immr, imms) fields encoding `value` as a bitmask immediate in 32 or 64 bits
pub fn bitmask_immediate(value: u64, wide: bool) -> Option<(u32, u32, u32)> {
    let width = if wide { 64 } else { 32 };
    let value = if wide { value } else { value & 0xFFFF_FFFF };
    if value == 0 || (wide && value == u64::MAX) || (!wide && value == 0xFFFF_FFFF) {
        return None;
    }
    // The smallest element size the value repeats in
    let mut size = width;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if (value & mask) != ((value >> half) & mask) {
            break;
        }
        size = half;
    }
    let mask = if size == 64 {
        u64::MAX
    } else {
        (1u64 << size) - 1
    };
    let element = value & mask;
    let ones = element.count_ones();
    if ones == 0 || ones == size {
        return None;
    }
    // Rotate right until the ones sit at the bottom as one run
    let rotate_right = |x: u64, r: u32| -> u64 {
        if r == 0 {
            x
        } else {
            ((x >> r) | (x << (size - r))) & mask
        }
    };
    let run = (1u64 << ones) - 1;
    let rotation = (0..size).find(|&r| rotate_right(element, r) == run)?;
    // immr: the right rotation that takes the run back to the element
    let immr = (size - rotation) % size;
    let imms = ((!(size - 1) << 1) | (ones - 1)) & 0x3F;
    let big_n = (size == 64) as u32;
    Some((big_n, immr, imms))
}

/// ROR Rd, Rn, #shift (EXTR Rd, Rn, Rn).
pub fn ror(wide: bool, d: Reg, n: Reg, shift: u32) -> u32 {
    sf(wide) | ((wide as u32) << 22) | 0x1380_0000 | (n << 16) | (shift << 10) | (n << 5) | d
}

/// <op> Rd, Rn, Rm (`invert`: BIC / ORN / EON — Rm inverted).
pub fn logic_reg(wide: bool, op: Logic, invert: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    sf(wide)
        | 0x0A00_0000
        | ((op as u32) << 29)
        | ((invert as u32) << 21)
        | (m << 16)
        | (n << 5)
        | d
}

/// AND Wd, Wn, #~(2^bits - 1) (bits 1-31): the low `bits` bits cleared, one instruction
/// (bitmask immediate: 32 - bits ones rotated right by 32 - bits).
pub fn clear_low_bits(d: Reg, n: Reg, bits: u32) -> u32 {
    debug_assert!((1..32).contains(&bits));
    let ones = 32 - bits;
    0x1200_0000 | (((32 - bits) % 32) << 16) | ((ones - 1) << 10) | (n << 5) | d
}

/// MOV Xd, Xm.
pub fn mov(d: Reg, m: Reg) -> u32 {
    logic_reg(true, Logic::Orr, false, d, ZR, m)
}
/// MOV Xd, SP / MOV SP, Xn (ADD #0).
pub fn mov_sp(d: Reg, n: Reg) -> u32 {
    add_imm(true, d, n, 0)
}

/// MOVZ / MOVK / MOVN Rd, #imm16, LSL #(16 * hw).
pub fn movz(wide: bool, d: Reg, imm: u32, hw: u32) -> u32 {
    sf(wide) | 0x5280_0000 | (hw << 21) | ((imm & 0xffff) << 5) | d
}
pub fn movk(wide: bool, d: Reg, imm: u32, hw: u32) -> u32 {
    sf(wide) | 0x7280_0000 | (hw << 21) | ((imm & 0xffff) << 5) | d
}
pub fn movn(wide: bool, d: Reg, imm: u32, hw: u32) -> u32 {
    sf(wide) | 0x1280_0000 | (hw << 21) | ((imm & 0xffff) << 5) | d
}

/// Bitfield moves (UBFM / SBFM / BFM).
pub fn ubfm(wide: bool, d: Reg, n: Reg, immr: u32, imms: u32) -> u32 {
    sf(wide) | 0x5300_0000 | ((wide as u32) << 22) | (immr << 16) | (imms << 10) | (n << 5) | d
}
pub fn sbfm(wide: bool, d: Reg, n: Reg, immr: u32, imms: u32) -> u32 {
    sf(wide) | 0x1300_0000 | ((wide as u32) << 22) | (immr << 16) | (imms << 10) | (n << 5) | d
}
pub fn bfm(wide: bool, d: Reg, n: Reg, immr: u32, imms: u32) -> u32 {
    sf(wide) | 0x3300_0000 | ((wide as u32) << 22) | (immr << 16) | (imms << 10) | (n << 5) | d
}

fn width(wide: bool) -> u32 {
    if wide {
        64
    } else {
        32
    }
}

/// LSR / LSL Rd, Rn, #shift.
pub fn lsr(wide: bool, d: Reg, n: Reg, shift: u32) -> u32 {
    ubfm(wide, d, n, shift, width(wide) - 1)
}
pub fn lsl(wide: bool, d: Reg, n: Reg, shift: u32) -> u32 {
    let bits = width(wide);
    ubfm(wide, d, n, (bits - shift) % bits, bits - 1 - shift)
}
/// UBFX Rd, Rn, #lsb, #width.
pub fn ubfx(wide: bool, d: Reg, n: Reg, lsb: u32, bits: u32) -> u32 {
    ubfm(wide, d, n, lsb, lsb + bits - 1)
}
/// One instruction for a left rotate and contiguous mask when it is an extraction,
/// insertion into a zero word, or whole-word rotate.
pub fn rotate_mask(wide: bool, d: Reg, n: Reg, rotate: u32, low: u32, bits: u32) -> Option<u32> {
    let size = width(wide);
    let source_low = low.wrapping_sub(rotate) & (size - 1);
    if low == 0 && source_low + bits <= size {
        Some(ubfx(wide, d, n, source_low, bits))
    } else if source_low == 0 {
        Some(ubfm(wide, d, n, size - low, bits - 1))
    } else if bits == size {
        Some(ror(wide, d, n, size - rotate))
    } else {
        None
    }
}

#[test]
fn rotate_and_mask_word_encodings_select_the_same_bits() {
    for rotate in 0..32 {
        for low in 0..32 {
            for len in 1..=32 - low {
                let Some(op) = rotate_mask(false, 0, 1, rotate, low, len) else {
                    continue;
                };
                let mask = (((1u64 << len) - 1) << low) as u32;
                for bit in 0..32 {
                    let input = 1u32 << bit;
                    let actual = if op & 0x7f80_0000 == 0x5300_0000 {
                        let r = (op >> 16) & 31;
                        let end = (op >> 10) & 31;
                        if r <= end {
                            (input >> r) & (((1u64 << (end - r + 1)) - 1) as u32)
                        } else {
                            (input & (((1u64 << (end + 1)) - 1) as u32)) << (32 - r)
                        }
                    } else {
                        assert_eq!(op & 0x7f80_0000, 0x1380_0000);
                        input.rotate_right((op >> 10) & 31)
                    };
                    assert_eq!(actual, input.rotate_left(rotate) & mask);
                }
            }
        }
    }
}

/// BFI Rd, Rn, #lsb, #width.
pub fn bfi(wide: bool, d: Reg, n: Reg, lsb: u32, bits: u32) -> u32 {
    let total = width(wide);
    bfm(wide, d, n, (total - lsb) % total, bits - 1)
}
/// SXTB / SXTH / SXTW Xd, Wn: sign extension of the low `bits` to 64 bits.
pub fn sign_extend(d: Reg, n: Reg, bits: u32) -> u32 {
    sbfm(true, d, n, 0, bits - 1)
}
/// REV of the low `bytes` (2, 4, 8): REV16 W, REV W, REV X.
pub fn rev(bytes: u32, d: Reg, n: Reg) -> u32 {
    match bytes {
        2 => 0x5AC0_0400 | (n << 5) | d,
        4 => 0x5AC0_0800 | (n << 5) | d,
        _ => 0xDAC0_0C00 | (n << 5) | d,
    }
}

/// EOR Wd, Wn, #1.
pub fn eor_one(d: Reg, n: Reg) -> u32 {
    0x5200_0000 | (n << 5) | d
}

/// CSET Wd, cond (CSINC Wd, WZR, WZR, !cond).
pub fn cset(d: Reg, condition: u32) -> u32 {
    0x1A9F_07E0 | ((condition ^ 1) << 12) | d
}

/// CINC Rd, Rn, condition: conditional increment without changing NZCV.
pub fn cinc(wide: bool, d: Reg, n: Reg, condition: u32) -> u32 {
    sf(wide) | 0x1A80_0400 | (n << 16) | ((condition ^ 1) << 12) | (n << 5) | d
}
/// CSEL Rd, Rn, Rm, cond.
pub fn csel(wide: bool, d: Reg, n: Reg, m: Reg, condition: u32) -> u32 {
    sf(wide) | 0x1A80_0000 | (m << 16) | (condition << 12) | (n << 5) | d
}

// Control flow

pub fn br(n: Reg) -> u32 {
    0xD61F_0000 | (n << 5)
}

pub fn blr(n: Reg) -> u32 {
    0xD63F_0000 | (n << 5)
}
pub fn ret() -> u32 {
    0xD65F_03C0
}

/// TST Wn, #mask, a contiguous field of 1-31 bits.
pub fn tst_w(n: Reg, low: u32, bits: u32) -> u32 {
    debug_assert!((1..32).contains(&bits) && low + bits <= 32);
    0x7200_001F | (((32 - low) & 31) << 16) | ((bits - 1) << 10) | (n << 5)
}

/// Variable shifts take the amount modulo the register width.
pub fn lslv(wide: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    sf(wide) | 0x1AC0_2000 | (m << 16) | (n << 5) | d
}
/// RORV Xd, Xn, Xm: rotated right by Xm modulo 64
pub fn rorv(d: Reg, n: Reg, m: Reg) -> u32 {
    0x9AC0_2C00 | (m << 16) | (n << 5) | d
}
pub fn lsrv(wide: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    sf(wide) | 0x1AC0_2400 | (m << 16) | (n << 5) | d
}
pub fn asrv(d: Reg, n: Reg, m: Reg) -> u32 {
    0x9AC0_2800 | (m << 16) | (n << 5) | d
}
pub fn asr_x(d: Reg, n: Reg, shift: u32) -> u32 {
    sbfm(true, d, n, shift, 63)
}

/// ADDS/SUBS Wd, Wn, Wm (32-bit, flags)
pub fn adds_w(d: Reg, n: Reg, m: Reg) -> u32 {
    0x2B00_0000 | (m << 16) | (n << 5) | d
}
pub fn subs_w(d: Reg, n: Reg, m: Reg) -> u32 {
    0x6B00_0000 | (m << 16) | (n << 5) | d
}

/// ADC / ADCS / SBC / SBCS (with carry in from the host C flag; S sets the flags):
/// Rd = Rn + Rm + C, Rn - Rm - !C
pub fn adc(sf: bool, set_flags: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    (sf as u32) << 31 | (set_flags as u32) << 29 | 0x1A00_0000 | (m << 16) | (n << 5) | d
}
pub fn sbc(sf: bool, set_flags: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    (sf as u32) << 31 | 1 << 30 | (set_flags as u32) << 29 | 0x1A00_0000 | (m << 16) | (n << 5) | d
}

/// CLZ Wd, Wn
pub fn clz_w(d: Reg, n: Reg) -> u32 {
    0x5AC0_1000 | (n << 5) | d
}

/// STRB Wt, [Xn, #offset]
pub fn strb(t: Reg, n: Reg, offset: u32) -> u32 {
    load_store_offset(1, false, t, n, offset)
}

/// LDR/STR Dt, [Xn, #offset]; `offset` a multiple of 8.
pub fn ldr_d(t: Reg, n: Reg, offset: u32) -> u32 {
    debug_assert!(offset % 8 == 0 && offset / 8 < 4096);
    0xFD40_0000 | ((offset / 8) << 10) | (n << 5) | t
}
pub fn str_d(t: Reg, n: Reg, offset: u32) -> u32 {
    debug_assert!(offset % 8 == 0 && offset / 8 < 4096);
    0xFD00_0000 | ((offset / 8) << 10) | (n << 5) | t
}

/// FMOV Sd, Wn
pub fn fmov_from_general(d: Reg, n: Reg) -> u32 {
    0x1E27_0000 | (n << 5) | d
}

/// FCVT Dd, Sn / FCVT Sd, Dn
pub fn fcvt_single_to_double(d: Reg, n: Reg) -> u32 {
    0x1E22_C000 | (n << 5) | d
}
pub fn fcvt_double_to_single(d: Reg, n: Reg) -> u32 {
    0x1E62_4000 | (n << 5) | d
}

// Advanced SIMD (128-bit vectors, ARM ARM C7). `size` is the lane size: 0 = 16 bytes,
// 1 = 8 halfwords, 2 = 4 words, 3 = 2 doublewords.

/// LDR/STR Qt, [Xn, #offset]; `offset` a multiple of 16.
pub fn ldr_q(t: Reg, n: Reg, offset: u32) -> u32 {
    debug_assert!(offset % 16 == 0 && offset / 16 < 4096);
    0x3DC0_0000 | ((offset / 16) << 10) | (n << 5) | t
}
pub fn str_q(t: Reg, n: Reg, offset: u32) -> u32 {
    debug_assert!(offset % 16 == 0 && offset / 16 < 4096);
    0x3D80_0000 | ((offset / 16) << 10) | (n << 5) | t
}
/// LDR/STR Qt, [Xn, Xm]
pub fn ldr_q_reg(t: Reg, n: Reg, m: Reg) -> u32 {
    0x3CE0_6800 | (m << 16) | (n << 5) | t
}
pub fn str_q_reg(t: Reg, n: Reg, m: Reg) -> u32 {
    0x3CA0_6800 | (m << 16) | (n << 5) | t
}

/// Three registers of the same arrangement (`op` one of `simd::*`).
pub fn simd3(op: u32, size: u32, d: Reg, n: Reg, m: Reg) -> u32 {
    op | (size << 22) | (m << 16) | (n << 5) | d
}

/// Two registers, same arrangement (`op` one of `simd::NEG`, `NOT`, `REV64`).
pub fn simd2(op: u32, size: u32, d: Reg, n: Reg) -> u32 {
    op | (size << 22) | (n << 5) | d
}

/// Opcodes for [`simd3`] and [`simd2`] (Q = 1).
pub mod simd {
    pub const ADD: u32 = 0x4E20_8400;
    pub const SUB: u32 = 0x6E20_8400;
    pub const SQADD: u32 = 0x4E20_0C00;
    pub const UQADD: u32 = 0x6E20_0C00;
    pub const SQSUB: u32 = 0x4E20_2C00;
    pub const UQSUB: u32 = 0x6E20_2C00;
    pub const SSHL: u32 = 0x4E20_4400;
    pub const USHL: u32 = 0x6E20_4400;
    pub const SMAX: u32 = 0x4E20_6400;
    pub const UMAX: u32 = 0x6E20_6400;
    pub const SMIN: u32 = 0x4E20_6C00;
    pub const UMIN: u32 = 0x6E20_6C00;
    pub const SRHADD: u32 = 0x4E20_1400;
    pub const URHADD: u32 = 0x6E20_1400;
    pub const ZIP1: u32 = 0x4E00_3800;
    pub const ZIP2: u32 = 0x4E00_7800;
    /// Logic: the size field is part of the opcode (use size 0)
    pub const AND: u32 = 0x4E20_1C00;
    pub const BIC: u32 = 0x4E60_1C00;
    pub const ORR: u32 = 0x4EA0_1C00;
    pub const EOR: u32 = 0x6E20_1C00;
    /// Vd = (Vd & Vn) | (!Vd & Vm)
    pub const BSL: u32 = 0x6E60_1C00;
    /// Vd = (Vm & Vn) | (!Vm & Vd)
    pub const BIT: u32 = 0x6EA0_1C00;
    /// Vd = (!Vm & Vn) | (Vm & Vd)
    pub const BIF: u32 = 0x6EE0_1C00;
    pub const NEG: u32 = 0x6E20_B800;
    pub const NOT: u32 = 0x6E20_5800;
    pub const REV64: u32 = 0x4E20_0800;
    /// Single-precision (4S; use size 0): FADD, FSUB, FMUL, FMLA (Vd += Vn * Vm), FCMGE,
    /// FCMGT; CMHI (unsigned higher, with a lane size)
    pub const FADD: u32 = 0x4E20_D400;
    pub const FSUB: u32 = 0x4EA0_D400;
    pub const FMUL: u32 = 0x6E20_DC00;
    pub const FMLA: u32 = 0x4E20_CC00;
    pub const FCMGE: u32 = 0x6E20_E400;
    pub const FCMGT: u32 = 0x6EA0_E400;
    /// FACGT Vd.4S: |n| > |m| per lane (absolute compare)
    pub const FACGT: u32 = 0x6EA0_EC00;
    pub const CMHI: u32 = 0x6E20_3400;
    pub const FCMEQ: u32 = 0x4E20_E400;
    /// FMAX / FMIN (4S): NaNs propagate as FADD's, +0 above -0
    pub const FMAX: u32 = 0x4E20_F400;
    pub const FMIN: u32 = 0x4EA0_F400;
    /// Integer lane compares (with a lane size): equal, signed greater
    pub const CMEQ: u32 = 0x6E20_8C00;
    pub const CMGT: u32 = 0x4E20_3400;
    /// Single-precision lanes (size 0): divide, square root, negate
    pub const FDIV: u32 = 0x6E20_FC00;
    pub const FSQRT: u32 = 0x6EA1_F800;
    pub const FNEG: u32 = 0x6EA0_F800;
    /// Round to an integral value: to nearest (ties to even), toward minus infinity, toward
    /// zero, toward plus infinity
    pub const FRINTN: u32 = 0x4E21_8800;
    pub const FRINTM: u32 = 0x4E21_9800;
    pub const FRINTZ: u32 = 0x4EA1_9800;
    pub const FRINTP: u32 = 0x4EA1_8800;
}

/// SSHR Vd.4S, Vn.4S, #shift (1-32): words shifted right, filling with the sign
pub fn sshr_words(d: Reg, n: Reg, shift: u32) -> u32 {
    /// immh:immb of 32-bit lanes: 64 - shift
    const WORD_LANES: u32 = 64;
    debug_assert!((1..=32).contains(&shift));
    0x4F00_0400 | ((WORD_LANES - shift) << 16) | (n << 5) | d
}

/// URSHR Vd.4S, Vn.4S, #shift (1-32): unsigned words rounded before shifting.
pub fn urshr_words(d: Reg, n: Reg, shift: u32) -> u32 {
    debug_assert!((1..=32).contains(&shift));
    0x6F00_2400 | ((64 - shift) << 16) | (n << 5) | d
}

/// SHL Vd.4S, Vn.4S, #shift (0-31): words shifted left
pub fn shl_words(d: Reg, n: Reg, shift: u32) -> u32 {
    /// immh:immb of 32-bit lanes: 32 + shift
    const WORD_LANES: u32 = 32;
    debug_assert!(shift < 32);
    0x4F00_5400 | ((WORD_LANES + shift) << 16) | (n << 5) | d
}

/// UXTL Vd.4S, Vn.4H (USHLL #0): the four low halfwords zero-extended to words
pub fn uxtl_halves(d: Reg, n: Reg) -> u32 {
    0x2F10_A400 | (n << 5) | d
}

/// SXTL Vd.4S, Vn.4H (SSHLL #0): the four low halfwords sign-extended to words
pub fn sxtl_halves(d: Reg, n: Reg) -> u32 {
    0x0F10_A400 | (n << 5) | d
}

/// MVNI Vd.4S, #imm8, LSL #shift (`shift` in `{0, 8, 16, 24}`): every word !(imm8 << shift)
pub fn mvni_words_shifted(d: Reg, imm8: u32, shift: u32) -> u32 {
    /// The op bit turning MOVI into MVNI
    const INVERT: u32 = 1 << 29;
    movi_words_shifted(d, imm8, shift) | INVERT
}

/// FMOV Vd.4S, #1.0
pub fn one_single_lanes(d: Reg) -> u32 {
    0x4F03_F600 | d
}

/// TBL Vd.16B, {Vn.16B}, Vm.16B (out-of-range indices give 0)
pub fn tbl1(d: Reg, n: Reg, m: Reg) -> u32 {
    0x4E00_0000 | (m << 16) | (n << 5) | d
}

/// SCVTF Vd.4S, Vn.4S (with `fbits` fraction bits: fixed point, 0..=32)
/// UCVTF Vd.4S, Vn.4S (unsigned; `fbits` fraction bits: fixed point)
pub fn ucvtf_vector(d: Reg, n: Reg, fbits: u32) -> u32 {
    if fbits == 0 {
        0x6E21_D800 | (n << 5) | d
    } else {
        0x6F00_E400 | ((64 - fbits) << 16) | (n << 5) | d
    }
}

/// DUP Sd, Vn.S[index] (one lane as a scalar, the rest of Vd cleared)
pub fn dup_scalar_word(d: Reg, n: Reg, index: u32) -> u32 {
    0x5E00_0400 | (((index << 3) | 0b100) << 16) | (n << 5) | d
}

/// FADD Sd, Sn, Sm (single precision)
pub fn fadd_single(d: Reg, n: Reg, m: Reg) -> u32 {
    0x1E20_2800 | (m << 16) | (n << 5) | d
}

pub fn scvtf_vector(d: Reg, n: Reg, fbits: u32) -> u32 {
    if fbits == 0 {
        0x4E21_D800 | (n << 5) | d
    } else {
        0x4F00_E400 | ((64 - fbits) << 16) | (n << 5) | d
    }
}

/// FCVTZS / FCVTZU Vd.4S, Vn.4S (with `fbits` fraction bits: fixed point, 0..=32), saturating
pub fn fcvtzs_vector(d: Reg, n: Reg, fbits: u32) -> u32 {
    if fbits == 0 {
        0x4EA1_B800 | (n << 5) | d
    } else {
        0x4F00_FC00 | ((64 - fbits) << 16) | (n << 5) | d
    }
}
pub fn fcvtzu_vector(d: Reg, n: Reg, fbits: u32) -> u32 {
    if fbits == 0 {
        0x6EA1_B800 | (n << 5) | d
    } else {
        0x6F00_FC00 | ((64 - fbits) << 16) | (n << 5) | d
    }
}

/// Narrowing to the lower half (`upper` false, the upper half zeroed) or the upper half
/// (`upper`, the "2" form); `size` is the narrow lane size (0 bytes, 1 halfwords).
pub fn narrow(op: Narrow, upper: bool, size: u32, d: Reg, n: Reg) -> u32 {
    let base = match op {
        Narrow::Truncate => 0x0E21_2800,
        Narrow::SignedSaturate => 0x0E21_4800,
        Narrow::UnsignedSaturate => 0x2E21_4800,
        Narrow::SignedToUnsignedSaturate => 0x2E21_2800,
    };
    base | ((upper as u32) << 30) | (size << 22) | (n << 5) | d
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Narrow {
    /// XTN
    Truncate,
    /// SQXTN
    SignedSaturate,
    /// UQXTN
    UnsignedSaturate,
    /// SQXTUN
    SignedToUnsignedSaturate,
}

/// SXTL (SSHLL #0) of the lower or upper half; `size` is the source lane size (0, 1).
pub fn sign_extend_long(upper: bool, size: u32, d: Reg, n: Reg) -> u32 {
    0x0F00_A400 | ((upper as u32) << 30) | ((1 << (3 + size)) << 16) | (n << 5) | d
}

/// EXT Vd.16B, Vn.16B, Vm.16B, #imm: bytes imm.. of Vn then Vm.
pub fn ext(d: Reg, n: Reg, m: Reg, imm: u32) -> u32 {
    debug_assert!(imm < 16);
    0x6E00_0000 | (m << 16) | (imm << 11) | (n << 5) | d
}

/// TBL Vd.16B, {Vn.16B, Vn+1.16B}, Vm.16B
pub fn tbl2(d: Reg, n: Reg, m: Reg) -> u32 {
    0x4E00_2000 | (m << 16) | (n << 5) | d
}

/// DUP Vd.<size>, Wn
pub fn dup_general(size: u32, d: Reg, n: Reg) -> u32 {
    0x4E00_0C00 | ((1 << size) << 16) | (n << 5) | d
}

/// DUP Vd.<size>, Vn.<size>[index]
pub fn dup_element(size: u32, d: Reg, n: Reg, index: u32) -> u32 {
    let imm5 = (index << (size + 1)) | (1 << size);
    0x4E00_0400 | (imm5 << 16) | (n << 5) | d
}

/// MOVI Vd.<size>, #imm8 (size 0, 1 or 2; no shift)
pub fn movi(size: u32, d: Reg, imm8: u32) -> u32 {
    let cmode = match size {
        0 => 0xE,
        1 => 0x8,
        _ => 0x0,
    };
    0x4F00_0400 | ((imm8 >> 5) << 16) | (cmode << 12) | ((imm8 & 0x1F) << 5) | d
}

/// MOVI Vd.4S, #imm8, LSL #shift (`shift` in `{0, 8, 16, 24}`).
pub fn movi_words_shifted(d: Reg, imm8: u32, shift: u32) -> u32 {
    debug_assert!(imm8 <= 0xFF && matches!(shift, 0 | 8 | 16 | 24));
    let cmode = (shift / 8) << 1;
    0x4F00_0400 | ((imm8 >> 5) << 16) | (cmode << 12) | ((imm8 & 0x1F) << 5) | d
}

/// FCVTL / FCVTL2 Vd.2D, Vn.2S/4S (`upper`: `FCVTL2` widening lanes 2..3).
pub fn fcvtl_single_to_double(upper: bool, d: Reg, n: Reg) -> u32 {
    0x0E61_7800 | ((upper as u32) << 30) | (n << 5) | d
}

/// FADDP Dd, Vn.2D: scalar sum of the two double-precision lanes of `Vn`.
pub fn faddp_double_pair(d: Reg, n: Reg) -> u32 {
    0x7E70_D800 | (n << 5) | d
}

/// DUP Dd, Vn.D[index] (scalar double lane extraction, `index` in `0..=1`).
pub fn dup_scalar_double(d: Reg, n: Reg, index: u32) -> u32 {
    debug_assert!(index < 2);
    0x5E00_0400 | (((index << 4) | 0b1000) << 16) | (n << 5) | d
}

/// UMAXV Bd, Vn.16B
pub fn umaxv_bytes(d: Reg, n: Reg) -> u32 {
    0x6E30_A800 | (n << 5) | d
}

/// FMAXV Sd, Vn.4S: the largest lane, NaN when any lane is one
pub fn fmaxv_single(d: Reg, n: Reg) -> u32 {
    0x6E30_F800 | (n << 5) | d
}

/// FCMP Sn, Sm (unordered, V set, when either is NaN)
pub fn fcmp_single(n: Reg, m: Reg) -> u32 {
    0x1E20_2000 | (m << 16) | (n << 5)
}

/// UMINV Bd, Vn.16B
pub fn uminv_bytes(d: Reg, n: Reg) -> u32 {
    0x6E31_A800 | (n << 5) | d
}

/// FMOV Wd, Sn
pub fn fmov_to_general(d: Reg, n: Reg) -> u32 {
    0x1E26_0000 | (n << 5) | d
}

/// MRS Xt, FPCR
pub fn mrs_fpcr(t: Reg) -> u32 {
    0xD53B_4400 | t
}

/// MSR FPCR, Xt (a serializing write: ~30 ns on the phone, even of the same value)
pub fn msr_fpcr(t: Reg) -> u32 {
    0xD51B_4400 | t
}

/// FPCR[24:22]: bit 24 = FZ (flush-to-zero), bits 23:22 = RMode (rounding mode: 00=RN,
/// 01=RP, 10=RM, 11=RZ).
pub const FPCR_MODE_SHIFT: u32 = 22;
pub const FPCR_MODE_WIDTH: u32 = 3;
pub const FPCR_MODE_MASK: u64 = 0b111 << FPCR_MODE_SHIFT;

/// B by `offset` instructions
pub fn b(offset: i32) -> u32 {
    0x1400_0000 | ((offset as u32) & 0x03ff_ffff)
}

pub fn bl(offset: i32) -> u32 {
    b(offset) | 0x8000_0000
}

fn b_cond(condition: u32, offset: i32) -> u32 {
    0x5400_0000 | (((offset as u32) & 0x7ffff) << 5) | condition
}
/// CBZ / CBNZ of Wt or Xt.
fn compare_zero(t: Reg, wide: bool, nonzero: bool, offset: i32) -> u32 {
    sf(wide) | 0x3400_0000 | ((nonzero as u32) << 24) | (((offset as u32) & 0x7ffff) << 5) | t
}

/// A label branch's kind (`Assembler::finish_split`)
#[derive(Clone, Copy, Debug)]
pub enum Branch {
    /// B: ±128 MiB
    Always,
    /// B.cond: ±1 MiB
    Condition(u32),
    /// CBZ / CBNZ: ±1 MiB
    CompareZero(Reg, bool, bool),
    /// TBZ / TBNZ of a W register: ±32 KiB.
    TestBit(Reg, u32, bool),
}

impl Branch {
    /// The instruction branching `offset` instructions on, or None out of its range
    pub fn encode(self, offset: i64) -> Option<u32> {
        match self {
            Branch::Always => (-(1i64 << 25)..(1i64 << 25))
                .contains(&offset)
                .then(|| b(offset as i32)),
            Branch::Condition(condition) => (-(1i64 << 18)..(1i64 << 18))
                .contains(&offset)
                .then(|| b_cond(condition, offset as i32)),
            Branch::CompareZero(t, wide, nonzero) => (-(1i64 << 18)..(1i64 << 18))
                .contains(&offset)
                .then(|| compare_zero(t, wide, nonzero, offset as i32)),
            Branch::TestBit(t, bit, set) => {
                (bit < 32 && (-8192..8192).contains(&offset)).then(|| {
                    0x3600_0000
                        | ((set as u32) << 24)
                        | (bit << 19)
                        | (((offset as u32) & 0x3fff) << 5)
                        | t
                })
            }
        }
    }
}

/// A branch target: an index into the assembler's labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

#[derive(Default)]
pub struct Assembler {
    pub code: Vec<u32>,
    /// Where each label was bound (instruction index)
    labels: Vec<Option<usize>>,
    /// (instruction, label index, kind). Finishing replaces label indices with positions.
    sites: Vec<(usize, usize, Branch)>,
    /// Store-to-load forwarding (`forward_state`): the base registers of the guest state,
    /// guest memory, and optional JIT context, and which host registers hold which state bytes
    state: Option<(Reg, Reg, Option<Reg>)>,
    known: Vec<Known>,
    /// Loads of state bytes a register already held: dropped or made a register move
    pub forwarded: u64,
}

/// A host register (`vector`: a SIMD/FP one) holding `bytes` state bytes from `offset`, as
/// written by a store or read by a load since nothing changed either.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Known {
    pub vector: bool,
    pub register: Reg,
    offset: u32,
    bytes: u32,
}

impl Known {
    /// A W move also extracts the low word of an X register on a little-endian host.
    fn can_supply(self, load: Self) -> bool {
        self.vector == load.vector
            && self.offset == load.offset
            && (self.bytes == load.bytes || (!self.vector && self.bytes == 8 && load.bytes == 4))
    }

    /// Whether it holds any of the state bytes `offset..offset + bytes`
    pub fn covers(&self, offset: u32, bytes: u32) -> bool {
        self.offset < offset + bytes && offset < self.offset + self.bytes
    }

    /// The load that puts the known bytes into the register again from the state at `base`
    pub fn reload(&self, base: Reg) -> u32 {
        match (self.vector, self.bytes) {
            (true, 16) => ldr_q(self.register, base, self.offset),
            (true, _) => ldr_d(self.register, base, self.offset),
            (false, 8) => ldr_x(self.register, base, self.offset),
            (false, 1) => ldrb(self.register, base, self.offset),
            (false, _) => ldr_w(self.register, base, self.offset),
        }
    }
}

/// An unsigned-offset load or store of the guest state (LDR/STR Xt, Wt, Bt, Dt, Qt, [base, #imm])
enum StateAccess {
    Load(Known),
    Store(Known),
}

/// The load/store unsigned-offset class: size(31-30) 111 V(26) 01 opc(23-22) imm12 Rn Rt
fn unsigned_offset_access(word: u32) -> Option<(u32, bool, u32, Reg, Reg, u32)> {
    (word & 0x3B00_0000 == 0x3900_0000).then(|| {
        let (size, vector, opc) = (word >> 30, word & (1 << 26) != 0, (word >> 22) & 3);
        let bytes = if vector && size == 0 && opc >= 2 {
            16
        } else {
            1 << size
        };
        let offset = ((word >> 10) & 0xFFF) * bytes;
        (size, vector, opc, (word >> 5) & 31, word & 31, offset)
    })
}

/// Loads and stores (ARM ARM C4.1: op0 x1x0)
const LOAD_STORE_MASK: u32 = 0x0A00_0000;
const LOAD_STORE: u32 = 0x0800_0000;
/// The load bit of the register-offset, pair and most other load/store forms (L or opc<0>)
const LOAD_BIT: u32 = 1 << 22;
/// STR Wt/Xt (and STRB/STRH), [Xn, Xm{, extend}] (`load_store_register` stores)
const REGISTER_OFFSET_STORE_MASK: u32 = 0x3FE0_0C00;
const REGISTER_OFFSET_STORE: u32 = 0x3820_0800;
/// LDR/STR Qt, [Xn, Xm, LSL #4] (`ldr_q_reg` / `str_q_reg`)
const REGISTER_OFFSET_Q_MASK: u32 = 0xFFA0_FC00;
const REGISTER_OFFSET_Q: u32 = 0x3CA0_6800;
/// LDP/STP of general registers, every addressing form (`stp`, `ldp`, `stp_pre`, ...)
const GENERAL_PAIR_MASK: u32 = 0x7C00_0000;
const GENERAL_PAIR: u32 = 0x2800_0000;
/// Pre- and post-indexed pairs write the base back
const PAIR_WRITE_BACK_BIT: u32 = 1 << 23;
/// RET (X30) and NOP
const RET: u32 = 0xD65F_03C0;
const NOP: u32 = 0xD503_201F;

/// The register file an instruction other than a load, store or call writes through its
/// first register field (`Assembler::track`)
enum Written {
    Nothing,
    General,
    Vector,
    /// Not one of the listed encodings: either file
    Either,
}

/// Only the encodings listed here forget one register file; anything unmatched forgets both
/// (ARM ARM C4.1 encoding groups)
fn written_register_file(word: u32) -> Written {
    // Branches, barriers and FCMP change no register: B, B.cond, CBZ/CBNZ, BR, RET, DMB, NOP
    let no_register = word & 0xFC00_0000 == 0x1400_0000
        || word & 0xFF00_0010 == 0x5400_0000
        || word & 0x7E00_0000 == 0x3400_0000
        || word & 0xFFFF_FC1F == 0xD61F_0000
        || matches!(word, RET | NOP | DMB_ISH | DMB_ISHST | DMB_ISHLD)
        || word & 0xFFE0_FC1F == fcmp(0, 0)
        || word & 0xFFFF_FC1F == fcmp_zero(0);
    if no_register {
        return Written::Nothing;
    }
    // Data processing, immediate (op0 100x) and register (op0 x101): general registers only
    if word & 0x1C00_0000 == 0x1000_0000 || word & 0x0E00_0000 == 0x0A00_0000 {
        return Written::General;
    }
    // Floating-point to general register moves and conversions this assembler emits
    let to_general = [
        fmov_to_general(0, 0),
        fmov_double_to_general(0, 0),
        fcvtzs_word(0, 0),
        fcvtzs_doubleword(0, 0),
        fcvtns_doubleword(0, 0),
    ];
    if to_general.contains(&(word & 0xFFFF_FC00)) {
        return Written::General;
    }
    // Scalar floating-point and Advanced SIMD data processing (op0 x111) write a vector
    // register, except the groups that may write a general one: conversions between
    // floating-point and integer or fixed-point, and the Advanced SIMD copies (UMOV, SMOV)
    let simd_data_processing = word & 0x0E00_0000 == 0x0E00_0000;
    let float_integer_conversion = word & 0x5F20_FC00 == 0x1E20_0000;
    let float_fixed_conversion = word & 0x5F20_0000 == 0x1E00_0000;
    let simd_copy = word & 0x9FE0_8400 == 0x0E00_0400;
    if simd_data_processing && !float_integer_conversion && !float_fixed_conversion && !simd_copy {
        return Written::Vector;
    }
    Written::Either
}

impl Assembler {
    /// Discard a loop analysis or repair pass, retaining only allocation capacity.
    pub(super) fn restart(&mut self) {
        self.code.clear();
        self.labels.clear();
        self.sites.clear();
        self.known.clear();
        self.state = None;
        self.forwarded = 0;
    }

    /// The guest state access `word` is, if it is a plain one of 1, 4, 8 or 16 bytes from `state`
    fn state_access(word: u32, state: Reg) -> Option<StateAccess> {
        let (size, vector, opc, base, register, offset) = unsigned_offset_access(word)?;
        if base != state {
            return None;
        }
        let (load, bytes) = match (vector, size, opc) {
            (false, 0 | 2 | 3, 0) => (false, 1 << size),
            (false, 0 | 2 | 3, 1) => (true, 1 << size),
            (true, 3, 0) => (false, 8),
            (true, 3, 1) => (true, 8),
            (true, 0, 2) => (false, 16),
            (true, 0, 3) => (true, 16),
            _ => return None,
        };
        let field = Known {
            vector,
            register,
            offset,
            bytes,
        };
        Some(if load {
            StateAccess::Load(field)
        } else {
            StateAccess::Store(field)
        })
    }

    /// Turns on store-to-load forwarding for the guest state at `base`: a load of state bytes a
    /// host register holds since a store or load of them becomes a register move (or nothing).
    /// Stores are all kept (the state stays current for exits, helpers and faults).
    /// `context`: a further base register whose stores never hit the state (the JIT context)
    pub fn forward_state(&mut self, base: Reg, guest_memory: Reg, context: Option<Reg>) {
        self.state = Some((base, guest_memory, context));
        self.known.clear();
    }

    /// What is known now, for `restore` at a join whose other ways in only changed some
    /// registers
    pub fn snapshot(&self) -> Vec<Known> {
        self.known.clone()
    }

    /// Keep the same register facts for a fast path and the fault stub emitted
    /// later. The caller owns the backing storage for the entire translation.
    pub(super) fn save_matching(
        &self,
        out: &mut Vec<Known>,
        keep: impl Fn(&Known) -> bool,
    ) -> std::ops::Range<usize> {
        let start = out.len();
        out.extend(self.known.iter().copied().filter(keep));
        start..out.len()
    }

    /// At a label just bound (`bind` forgot everything): what was known at `snapshot`, but
    /// for the (`vector`, register) pairs in `changed`. Only right when every way into the
    /// label starts from the snapshot's point and changes nothing else.
    pub fn restore(&mut self, known: Vec<Known>, changed: &[(bool, Reg)]) {
        self.known = known
            .into_iter()
            .filter(|k| !changed.contains(&(k.vector, k.register)))
            .collect();
    }

    fn forget_register(&mut self, register: Reg) {
        self.known.retain(|known| known.register != register);
    }

    fn forget_typed(&mut self, vector: bool, register: Reg) {
        self.known
            .retain(|known| !(known.vector == vector && known.register == register));
    }

    fn track_store(&mut self, field: Known) {
        self.known.retain(|k| !k.covers(field.offset, field.bytes));
        // A narrow store leaves the register's upper bits untouched. A load clears them.
        let full = if field.vector { 16 } else { 8 };
        if field.bytes == full && (field.vector || field.register != ZR) {
            self.known.push(field);
        }
    }

    fn forward_load(&mut self, word: u32, field: Known) -> Option<u32> {
        let dst = field.register;
        // Look for a source while invalidating the old destination. An exact
        // match wins over any other register holding the same bytes.
        let mut source = None;
        self.known.retain(|held| {
            if held.can_supply(field) && (source.is_none() || *held == field) {
                source = Some(*held);
            }
            held.vector != field.vector || held.register != dst
        });
        if field.vector || dst != ZR {
            self.known.push(field);
        }
        let Some(held) = source else {
            return Some(word);
        };
        self.forwarded += 1;
        if held == field {
            return None;
        }
        let src = held.register;
        Some(match (field.vector, field.bytes) {
            (true, _) => simd3(simd::ORR, 0, dst, src, src),
            (false, 8) => mov(dst, src),
            (false, _) => logic_reg(false, Logic::Orr, false, dst, ZR, src),
        })
    }

    /// Update register facts and return the instruction to emit, if any.
    fn track(&mut self, word: u32) -> Option<u32> {
        let Some((state, guest_memory, context)) = self.state else {
            return Some(word);
        };
        match Self::state_access(word, state) {
            Some(StateAccess::Load(field)) => return self.forward_load(word, field),
            Some(StateAccess::Store(field)) => {
                self.track_store(field);
                return Some(word);
            }
            None => {}
        }
        // Calls (BL, BLR): helpers may change any state and scratch register
        if word & 0xFC00_0000 == 0x9400_0000 || word & 0xFFFF_FC1F == 0xD63F_0000 {
            self.known.clear();
            return Some(word);
        }
        let non_aliasing_base =
            |base: Reg| base == guest_memory || base == SP || context == Some(base);
        if word & LOAD_STORE_MASK == LOAD_STORE {
            self.track_memory_access(word, non_aliasing_base);
            return Some(word);
        }
        // Anything else may write its first register field (Rd / Rt): in the file its
        // encoding names, or in both when it is not one of the listed groups
        let destination = word & 31;
        match written_register_file(word) {
            Written::Nothing => {}
            Written::General => self.forget_typed(false, destination),
            Written::Vector => self.forget_typed(true, destination),
            Written::Either => self.forget_register(destination),
        }
        Some(word)
    }

    /// A load or store other than a plain guest state access (`track`): what it loads is
    /// forgotten, and a store through anything but guest memory, the stack or the context
    /// may hit the state
    fn track_memory_access(&mut self, word: u32, non_aliasing_base: impl Fn(Reg) -> bool) {
        let base = (word >> 5) & 31;
        let first = word & 31;
        if let Some((_, vector, opc, base, rt, _)) = unsigned_offset_access(word) {
            let load = if vector { opc & 1 != 0 } else { opc != 0 };
            self.track_single_access(load, vector, rt, base, &non_aliasing_base);
            return;
        }
        if word & REGISTER_OFFSET_STORE_MASK == REGISTER_OFFSET_STORE {
            self.track_single_access(false, false, first, base, &non_aliasing_base);
            return;
        }
        if word & REGISTER_OFFSET_Q_MASK == REGISTER_OFFSET_Q {
            let load = word & LOAD_BIT != 0;
            self.track_single_access(load, true, first, base, &non_aliasing_base);
            return;
        }
        if word & GENERAL_PAIR_MASK == GENERAL_PAIR {
            if word & PAIR_WRITE_BACK_BIT != 0 {
                self.forget_typed(false, base);
            }
            if word & LOAD_BIT != 0 {
                self.forget_typed(false, first);
                self.forget_typed(false, (word >> 10) & 31);
            } else if !non_aliasing_base(base) {
                self.known.clear();
            }
            return;
        }
        // Any other form (register-offset loads, write-back, SIMD structures, exclusives,
        // atomics): every register field it has may be written, in either register file
        for field in [0, 5, 10, 16] {
            self.forget_register((word >> field) & 31);
        }
        // Bit 22 is set for loads in every form used (L, or opc's low bit); signed loads
        // without it count as stores, which only forgets more
        if word & LOAD_BIT == 0 && !non_aliasing_base(base) {
            self.known.clear();
        }
    }

    /// One register loaded or stored (`track_memory_access`)
    fn track_single_access(
        &mut self,
        load: bool,
        vector: bool,
        register: Reg,
        base: Reg,
        non_aliasing_base: &impl Fn(Reg) -> bool,
    ) {
        if load {
            self.forget_typed(vector, register);
        } else if !non_aliasing_base(base) {
            self.known.clear();
        }
    }

    pub fn emit(&mut self, word: u32) {
        if let Some(instruction) = self.track(word) {
            self.code.push(instruction);
        }
    }

    /// Where `label` was bound (instruction index), once it is
    pub fn position(&self, label: Label) -> Option<usize> {
        self.labels[label.0]
    }

    pub fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    /// Places `label` at the next instruction (other paths join here: nothing is known).
    pub fn bind(&mut self, label: Label) {
        self.known.clear();
        debug_assert!(self.labels[label.0].is_none());
        self.labels[label.0] = Some(self.code.len());
    }

    /// Both paths guarantee exactly these register facts at the join.
    pub(super) fn join_with(&mut self, saved: &[Known]) -> Label {
        let label = self.label();
        self.bind(label);
        self.known.extend_from_slice(saved);
        label
    }

    /// Return point immediately after a branch to out-of-line repair code.
    /// The branch preserves the current facts. Only the registers written by
    /// the repair can differ on return, so no snapshot or copy is needed.
    pub(super) fn repair_join(&mut self, changed: &[(bool, Reg)]) -> Label {
        self.known
            .retain(|k| !changed.contains(&(k.vector, k.register)));
        let label = Label(self.labels.len());
        self.labels.push(Some(self.code.len()));
        label
    }

    fn branch_to(&mut self, label: Label, branch: Branch) {
        self.sites.push((self.code.len(), label.0, branch));
        self.code.push(0);
    }

    pub fn b_to(&mut self, label: Label) {
        self.branch_to(label, Branch::Always);
    }

    pub fn b_cond_to(&mut self, condition: u32, label: Label) {
        self.branch_to(label, Branch::Condition(condition));
    }

    /// CBZ / CBNZ (`nonzero`) of Wt (`wide` false) or Xt.
    pub fn compare_zero_to(&mut self, t: Reg, wide: bool, nonzero: bool, label: Label) {
        self.branch_to(label, Branch::CompareZero(t, wide, nonzero));
    }

    /// Short skips within one path only. Cold paths may be relocated out of reach.
    pub fn branch_on_bit(&mut self, t: Reg, bit: u32, set: bool, label: Label) {
        self.branch_to(label, Branch::TestBit(t, bit, set));
    }

    /// Loads a constant into Wd / Xd in as few instructions as it takes: one ORR for a bitmask
    /// immediate, else MOVZ or MOVN and a MOVK for every 16-bit part they leave wrong.
    pub fn load_constant(&mut self, wide: bool, d: Reg, value: u64) {
        debug_assert_ne!(d, ZR, "31 is SP in ORR with an immediate");
        // A W write clears the upper half of X. This also makes MOVN W and repeated
        // 32-bit bitmasks available for zero-extended guest constants.
        let wide = wide && value > u32::MAX as u64;
        if value <= u16::MAX as u64 {
            return self.emit(movz(false, d, value as u32, 0));
        }
        if value >= u64::MAX - u16::MAX as u64 {
            return self.emit(movn(wide, d, !value as u32, 0));
        }
        let parts: [u32; 4] = std::array::from_fn(|hw| (value >> (16 * hw)) as u32 & 0xffff);
        let parts = &parts[..if wide { 4 } else { 2 }];
        let count = |wanted: u32| parts.iter().filter(|&&part| part == wanted).count();

        // MOVZ fills the parts it does not set with zeros, MOVN with ones
        let zeros = count(0);
        let ones = count(0xffff);
        let inverted = ones > zeros;
        let filler = if inverted { 0xffff } else { 0 };
        let needed = parts.len() - zeros.max(ones);
        if needed > 1 {
            if let Some(single) = logic_imm(wide, Logic::Orr, d, ZR, value) {
                self.emit(single);
                return;
            }
        }

        let mut set = (0..parts.len()).filter(|&hw| parts[hw] != filler);
        let first = set.next().unwrap_or(0);
        self.emit(if inverted {
            movn(wide, d, !parts[first], first as u32)
        } else {
            movz(wide, d, parts[first], first as u32)
        });
        for hw in set {
            self.emit(movk(wide, d, parts[hw], hw as u32));
        }
    }

    /// Encode local branches now. Only branches crossing the split need the final
    /// addresses of both paths, so keep just those relocations (site, target, kind).
    pub fn finish_split(&mut self, split: usize) -> (Vec<u32>, Vec<(usize, usize, Branch)>) {
        self.sites.retain_mut(|(at, target, branch)| {
            *target = self.labels[*target].expect("branch to an unbound label");
            if (*at < split) != (*target < split) {
                return true;
            }
            self.code[*at] = branch
                .encode(*target as i64 - *at as i64)
                .expect("branch to a local label out of range");
            false
        });
        // The installed block owns its code and relocations. Keep label and
        // forwarding storage, but never carry their contents into the next block.
        let result = (
            std::mem::take(&mut self.code),
            std::mem::take(&mut self.sites),
        );
        self.restart();
        result
    }

    /// The code with every branch resolved.
    pub fn finish(mut self) -> Vec<u32> {
        self.finish_split(0).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restarting_a_pass_discards_branches_and_forwarding_facts() {
        let mut asm = Assembler::default();
        let load = ldr_x(2, 19, 0);
        asm.forward_state(19, 26, None);
        asm.emit(load);
        asm.emit(load);
        assert_eq!(asm.forwarded, 1);
        let abandoned = asm.label();
        asm.b_to(abandoned);
        let capacity = asm.code.capacity();

        asm.restart();
        assert_eq!(asm.code.capacity(), capacity);
        assert_eq!(asm.forwarded, 0);
        assert!(asm.labels.is_empty() && asm.known.is_empty());
        asm.emit(load);
        asm.emit(load);
        assert_eq!(asm.finish(), [load, load]);
    }

    #[test]
    fn finishing_a_block_transfers_its_code_but_no_register_facts() {
        let mut asm = Assembler::default();
        let load = ldr_x(2, 19, 0);
        asm.forward_state(19, 26, None);
        let label = asm.label();
        asm.b_to(label);
        asm.bind(label);
        asm.emit(load);
        asm.emit(load);
        let (code, sites) = asm.finish_split(0);

        assert_eq!(asm.label(), Label(0));
        asm.emit(load);
        asm.emit(load);
        assert_eq!(asm.finish(), [load, load]);
        assert_eq!(code, [b(1), load]);
        assert!(sites.is_empty());
    }

    #[test]
    fn word_bit_branches_check_their_short_range() {
        let clear = Branch::TestBit(3, 0, false);
        let set = Branch::TestBit(7, 31, true);
        assert_eq!(clear.encode(-8192), Some(0x3604_0003));
        assert_eq!(set.encode(8191), Some(0x37FB_FFE7));
        assert_eq!(clear.encode(-8193), None);
        assert_eq!(set.encode(8192), None);
        assert_eq!(Branch::TestBit(0, 32, true).encode(1), None);
    }

    #[test]
    fn relocation_targets_are_positions_even_for_shared_and_backward_labels() {
        let mut asm = Assembler::default();
        let end = asm.label();
        let start = asm.label();
        asm.bind(start);
        asm.b_cond_to(cond::EQ, end);
        asm.compare_zero_to(3, true, true, end);
        asm.b_to(start);
        asm.bind(end);
        asm.b_to(start);
        asm.b_to(end);
        let (words, branches) = asm.finish_split(3);
        assert_eq!(words, [0, 0, b(-2), 0, b(-1)]);
        assert!(matches!(
            branches.as_slice(),
            [
                (0, 3, Branch::Condition(cond::EQ)),
                (1, 3, Branch::CompareZero(3, true, true)),
                (3, 0, Branch::Always),
            ]
        ));
    }

    #[test]
    fn repair_join_forgets_only_the_clobbered_register_file() {
        let mut asm = Assembler::default();
        asm.forward_state(19, 26, None);
        let repair = asm.label();
        let scalar = ldr_x(2, 19, 0);
        let vector = ldr_q(2, 19, 16);
        asm.emit(scalar);
        asm.emit(vector);
        asm.b_cond_to(cond::VS, repair);
        let join = asm.repair_join(&[(true, 2)]);
        asm.emit(scalar);
        asm.emit(vector);
        assert_eq!(asm.forwarded, 1);
        assert_eq!(asm.code, [scalar, vector, 0, vector]);
        asm.bind(repair);
        asm.b_to(join);
        assert_eq!(asm.finish()[4], b(-1));
    }

    #[test]
    fn reloading_a_second_copy_needs_no_move_back_to_itself() {
        let mut asm = Assembler::default();
        asm.forward_state(19, 22, None);
        let first = ldr_x(9, 19, 0);
        let second = ldr_x(10, 19, 0);
        for word in [first, second, second, first] {
            asm.emit(word);
        }
        assert_eq!(asm.code, [first, mov(10, 9)]);
    }

    #[test]
    fn narrow_stores_do_not_clear_the_source_registers_upper_bits() {
        // A subsequent narrow load must clear the upper half, even into the same register.
        for (wide, store, narrow) in [
            (ldr_x(9, 19, 0), str_w(9, 19, 32), ldr_w(9, 19, 32)),
            (ldr_q(9, 19, 0), str_d(9, 19, 32), ldr_d(9, 19, 32)),
        ] {
            let mut asm = Assembler::default();
            asm.forward_state(19, 22, None);
            for word in [wide, store, narrow, wide] {
                asm.emit(word);
            }
            assert_eq!(asm.code, [wide, store, narrow, wide]);
        }
    }

    #[test]
    fn state_copy_stores_preserve_the_source_for_later_loads() {
        // GPR words/doublewords, scalar FP and VMX register copies all leave their source
        // unchanged. Loading the original field after its copy needs no second state read.
        for (load, store, copy) in [
            (
                ldr_w as fn(Reg, Reg, u32) -> u32,
                str_w as fn(Reg, Reg, u32) -> u32,
                logic_reg(false, Logic::Orr, false, 10, ZR, 9),
            ),
            (ldr_x, str_x, mov(10, 9)),
            (ldr_d, str_d, simd3(simd::ORR, 0, 10, 9, 9)),
            (ldr_q, str_q, simd3(simd::ORR, 0, 10, 9, 9)),
        ] {
            let mut asm = Assembler::default();
            asm.forward_state(19, 22, None);
            let original = load(9, 19, 0);
            let copied = store(9, 19, 32);
            asm.emit(original);
            asm.emit(copied);
            asm.emit(load(10, 19, 0));
            assert_eq!(asm.forwarded, 1);
            assert_eq!(asm.code, [original, copied, copy]);
        }
    }

    #[test]
    fn gp_and_simd_register_files_and_branches_do_not_clobber_each_other() {
        let mut asm = Assembler::default();
        asm.forward_state(19, 26, Some(20));
        asm.emit(ldr_x(0, 19, 0));
        asm.emit(ldr_q(0, 19, 64));
        // SIMD write to v0, FCMP, STRB to state carry, and STR_Q to CONTEXT scratch must
        // preserve GP x0; GP write to x1 and branch placeholders must preserve both x0 and v1.
        asm.emit(ldr_q(1, 19, 80));
        asm.emit(simd3(simd::ADD, 2, 0, 1, 1));
        asm.emit(fcmp(1, 1));
        asm.emit(strb(11, 19, 0x105));
        asm.emit(str_q(0, 20, 48));
        asm.emit(add_imm(true, 1, 1, 1));
        let skip = asm.label();
        asm.b_cond_to(cond::EQ, skip);
        asm.emit(ldr_x(9, 19, 0));
        asm.emit(ldr_q(2, 19, 80));
        assert_eq!(asm.forwarded, 2);
        asm.bind(skip);
        let _ = asm.finish();
    }

    #[test]
    fn overwriting_a_source_register_invalidates_all_its_state_aliases() {
        let mut asm = Assembler::default();
        asm.forward_state(19, 22, None);
        asm.emit(ldr_x(9, 19, 0));
        asm.emit(str_x(9, 19, 8));
        asm.emit(add_imm(true, 9, 9, 1));
        let original = ldr_x(10, 19, 0);
        let copied = ldr_x(11, 19, 8);
        asm.emit(original);
        asm.emit(copied);
        assert_eq!(asm.forwarded, 0);
        assert_eq!(&asm.code[3..], [original, copied]);
    }

    #[test]
    fn overwriting_a_state_alias_preserves_only_the_unchanged_source() {
        let mut asm = Assembler::default();
        asm.forward_state(19, 22, None);
        asm.emit(ldr_x(9, 19, 0));
        asm.emit(str_x(9, 19, 8));
        asm.emit(ldr_x(10, 19, 16));
        asm.emit(str_x(10, 19, 8));
        asm.emit(ldr_x(11, 19, 0));
        asm.emit(ldr_x(12, 19, 8));
        assert_eq!(asm.forwarded, 2);
        assert_eq!(&asm.code[4..], [mov(11, 9), mov(12, 10)]);
    }

    #[test]
    fn repeated_stores_to_a_state_alias_do_not_grow_the_known_set() {
        let mut asm = Assembler::default();
        asm.forward_state(19, 22, None);
        asm.emit(ldr_x(9, 19, 0));
        for _ in 0..100 {
            asm.emit(str_x(9, 19, 8));
        }
        assert_eq!(asm.snapshot().len(), 2);
        asm.emit(ldr_x(10, 19, 0));
        assert_eq!(asm.forwarded, 1);
    }

    // Expected words from the system assembler (clang, arm64)
    #[test]
    fn encodings_match_the_assembler() {
        assert_eq!(ldr_x(9, 19, 0x10), 0xf9400a69); // ldr x9, [x19, #16]
        assert_eq!(str_w(9, 19, 0x8), 0xb9000a69); // str w9, [x19, #8]
        assert_eq!(ldrb(10, 19, 0x101), 0x3944066a); // ldrb w10, [x19, #257]
        assert_eq!(stp_pre(FP, LR, -64), 0xa9bc7bfd); // stp x29, x30, [sp, #-64]!
        assert_eq!(ldp_post(FP, LR, 64), 0xa8c47bfd); // ldp x29, x30, [sp], #64
        assert_eq!(movz(true, 9, 0x1234, 1), 0xd2a24689); // mov x9, #0x12340000
        assert_eq!(movk(true, 9, 0xbeef, 3), 0xf2f7dde9); // movk x9, #0xbeef, lsl #48
        assert_eq!(mov(0, 20), 0xaa1403e0); // mov x0, x20
        assert_eq!(blr(16), 0xd63f0200);
    }
}

#[cfg(test)]
mod system_assembler {
    use super::*;

    /// Every encoder against the system assembler, when one is installed (macOS with Xcode
    /// tools): `cargo test -p frey-cpu encodings_against_clang -- --nocapture`.
    #[test]
    fn encodings_against_clang() {
        let cases: Vec<(u32, &str)> = vec![
            (ldr_w(9, 19, 0x24), "ldr w9, [x19, #0x24]"),
            (ldr_x_literal(16, 8), "ldr x16, #8"),
            (movn(true, 9, 0x1234, 1), "movn x9, #0x1234, lsl #16"),
            (movn(false, 9, 0, 0), "movn w9, #0"),
            (fabs_d(3, 17), "fabs d3, d17"),
            (fcmp_zero(17), "fcmp d17, #0.0"),
            (fcsel_d(3, 17, 30, cond::GE), "fcsel d3, d17, d30, ge"),
            (clear_low_bits(24, 24, 4), "and w24, w24, #0xfffffff0"),
            (clear_low_bits(3, 9, 12), "and w3, w9, #0xfffff000"),
            (load_store_offset(2, true, 3, 4, 6), "ldrh w3, [x4, #6]"),
            (load_store_offset(8, false, 3, 4, 16), "str x3, [x4, #16]"),
            (
                load_store_register(4, true, 10, 21, 9, true),
                "ldr w10, [x21, x9, lsl #2]",
            ),
            (
                load_store_register(1, true, 12, 22, 10, false),
                "ldrb w12, [x22, x10]",
            ),
            (
                load_store_register(2, false, 13, 22, 10, false),
                "strh w13, [x22, x10]",
            ),
            (
                load_store_register(8, true, 12, 22, 10, false),
                "ldr x12, [x22, x10]",
            ),
            (
                load_store_register(4, false, 13, 22, 10, false),
                "str w13, [x22, x10]",
            ),
            (
                load_store_uxtw(8, true, 9, 26, 9),
                "ldr x9, [x26, w9, uxtw]",
            ),
            (
                load_store_uxtw(4, false, 6, 26, 3),
                "str w6, [x26, w3, uxtw]",
            ),
            (stp(19, 20, 16), "stp x19, x20, [sp, #16]"),
            (ldp(23, 24, 48), "ldp x23, x24, [sp, #48]"),
            (add_imm(false, 24, 9, 0x7ff), "add w24, w9, #0x7ff"),
            (sub_imm(true, 9, 9, 1), "sub x9, x9, #1"),
            (cmp_imm(false, 11, 0xffc), "cmp w11, #0xffc"),
            (add_reg(true, 10, 11, 10, 12), "add x10, x11, x10, lsl #12"),
            (add_reg(false, 24, 9, 10, 0), "add w24, w9, w10"),
            (sub_reg(true, 9, 10, 11), "sub x9, x10, x11"),
            (cmp_reg(false, 9, 10), "cmp w9, w10"),
            (mul(false, 9, 10, 11), "mul w9, w10, w11"),
            (umulh(9, 10, 11), "umulh x9, x10, x11"),
            (mrs_cntvct(9), "mrs x9, cntvct_el0"),
            (
                logic_reg(true, Logic::And, false, 9, 10, 11),
                "and x9, x10, x11",
            ),
            (
                logic_reg(true, Logic::Orr, true, 9, 10, 11),
                "orn x9, x10, x11",
            ),
            (
                logic_reg(true, Logic::And, true, 9, 10, 11),
                "bic x9, x10, x11",
            ),
            (
                logic_reg(true, Logic::Eor, false, 9, 10, 11),
                "eor x9, x10, x11",
            ),
            (
                logic_reg(false, Logic::Orr, false, 9, 10, 11),
                "orr w9, w10, w11",
            ),
            (mov_sp(FP, SP), "mov x29, sp"),
            (movz(false, 9, 0xabcd, 1), "mov w9, #0xabcd0000"),
            (movk(false, 9, 0x1234, 0), "movk w9, #0x1234"),
            (lsr(false, 9, 24, 12), "lsr w9, w24, #12"),
            (lsl(true, 9, 9, 2), "lsl x9, x9, #2"),
            (lsr(true, 9, 9, 2), "lsr x9, x9, #2"),
            (ubfx(false, 10, 10, 5, 1), "ubfx w10, w10, #5, #1"),
            (ubfx(false, 11, 24, 0, 12), "ubfx w11, w24, #0, #12"),
            (bfi(false, 13, 11, 28, 4), "bfi w13, w11, #28, #4"),
            (bfi(false, 13, 11, 0, 4), "bfi w13, w11, #0, #4"),
            (bfi(true, 9, 9, 32, 32), "bfi x9, x9, #32, #32"),
            (sign_extend(9, 9, 16), "sxth x9, w9"),
            (sign_extend(9, 9, 32), "sxtw x9, w9"),
            (sign_extend(9, 9, 8), "sxtb x9, w9"),
            (ror(true, 9, 9, 60), "ror x9, x9, #60"),
            (rev(2, 13, 12), "rev16 w13, w12"),
            (rev(4, 13, 12), "rev w13, w12"),
            (rev(8, 13, 12), "rev x13, x12"),
            (eor_one(10, 10), "eor w10, w10, #1"),
            (ccmn_imm(false, 3, 1, cond::EQ), "ccmn w3, #1, #0, eq"),
            (ccmn_imm(true, 12, 31, cond::NE), "ccmn x12, #31, #0, ne"),
            (ccmp_x(13, 11, cond::HI), "ccmp x13, x11, #0, hi"),
            (ccmp_x(13, 11, cond::LO), "ccmp x13, x11, #0, lo"),
            (cset(11, cond::LT), "cset w11, lt"),
            (cset(11, cond::HI), "cset w11, hi"),
            (cinc(true, 11, 20, cond::LT), "cinc x11, x20, lt"),
            (csel(false, 12, 12, 13, cond::NE), "csel w12, w12, w13, ne"),
            (csel(true, 12, 12, 13, cond::EQ), "csel x12, x12, x13, eq"),
            (ret(), "ret"),
            (br(14), "br x14"),
            (cmp_reg(true, 13, 11), "cmp x13, x11"),
            (ubfx(false, 12, 11, 2, 16), "ubfx w12, w11, #2, #16"),
            (tst_w(10, 0, 31), "tst w10, #0x7fffffff"),
            (tst_w(10, 6, 1), "tst w10, #64"),
            (lslv(false, 9, 10, 11), "lsl w9, w10, w11"),
            (lsrv(false, 9, 10, 11), "lsr w9, w10, w11"),
            (lslv(true, 9, 10, 11), "lsl x9, x10, x11"),
            (lsrv(true, 9, 10, 11), "lsr x9, x10, x11"),
            (asr_x(9, 9, 7), "asr x9, x9, #7"),
            (adds_w(11, 9, 10), "adds w11, w9, w10"),
            (subs_w(11, 10, 9), "subs w11, w10, w9"),
            (clz_w(9, 9), "clz w9, w9"),
            (strb(11, 19, 0x105), "strb w11, [x19, #0x105]"),
            (ldr_d(0, 19, 0x108), "ldr d0, [x19, #0x108]"),
            (str_d(0, 19, 0x1f8), "str d0, [x19, #0x1f8]"),
            (fmov_from_general(0, 12), "fmov s0, w12"),
            (fcvt_single_to_double(0, 0), "fcvt d0, s0"),
            (fcvt_double_to_single(0, 0), "fcvt s0, d0"),
            (ldr_q(0, 19, 0x200), "ldr q0, [x19, #0x200]"),
            (str_q(5, 19, 0x7f0), "str q5, [x19, #0x7f0]"),
            (ldr_q_reg(1, 22, 10), "ldr q1, [x22, x10]"),
            (str_q_reg(1, 22, 10), "str q1, [x22, x10]"),
            (simd3(simd::ADD, 1, 0, 1, 2), "add v0.8h, v1.8h, v2.8h"),
            (simd3(simd::SUB, 2, 0, 1, 2), "sub v0.4s, v1.4s, v2.4s"),
            (simd3(simd::SQADD, 1, 0, 1, 2), "sqadd v0.8h, v1.8h, v2.8h"),
            (
                simd3(simd::UQADD, 0, 0, 1, 2),
                "uqadd v0.16b, v1.16b, v2.16b",
            ),
            (simd3(simd::SQSUB, 2, 3, 4, 5), "sqsub v3.4s, v4.4s, v5.4s"),
            (simd3(simd::UQSUB, 1, 3, 4, 5), "uqsub v3.8h, v4.8h, v5.8h"),
            (simd3(simd::SSHL, 1, 0, 1, 3), "sshl v0.8h, v1.8h, v3.8h"),
            (simd3(simd::USHL, 2, 0, 1, 3), "ushl v0.4s, v1.4s, v3.4s"),
            (urshr_words(0, 1, 11), "urshr v0.4s, v1.4s, #11"),
            (simd3(simd::SMAX, 1, 0, 1, 2), "smax v0.8h, v1.8h, v2.8h"),
            (simd3(simd::UMAX, 0, 0, 1, 2), "umax v0.16b, v1.16b, v2.16b"),
            (simd3(simd::SMIN, 2, 0, 1, 2), "smin v0.4s, v1.4s, v2.4s"),
            (simd3(simd::UMIN, 1, 0, 1, 2), "umin v0.8h, v1.8h, v2.8h"),
            (
                simd3(simd::SRHADD, 0, 0, 1, 2),
                "srhadd v0.16b, v1.16b, v2.16b",
            ),
            (
                simd3(simd::URHADD, 2, 0, 1, 2),
                "urhadd v0.4s, v1.4s, v2.4s",
            ),
            (simd3(simd::ZIP1, 1, 0, 2, 1), "zip1 v0.8h, v2.8h, v1.8h"),
            (simd3(simd::ZIP2, 2, 0, 2, 1), "zip2 v0.4s, v2.4s, v1.4s"),
            (simd3(simd::AND, 0, 0, 1, 2), "and v0.16b, v1.16b, v2.16b"),
            (simd3(simd::BIC, 0, 3, 4, 3), "bic v3.16b, v4.16b, v3.16b"),
            (simd3(simd::ORR, 0, 0, 1, 2), "orr v0.16b, v1.16b, v2.16b"),
            (simd3(simd::EOR, 0, 5, 5, 0), "eor v5.16b, v5.16b, v0.16b"),
            (simd3(simd::BSL, 0, 0, 2, 1), "bsl v0.16b, v2.16b, v1.16b"),
            (simd3(simd::BIT, 0, 0, 2, 1), "bit v0.16b, v2.16b, v1.16b"),
            (simd3(simd::BIF, 0, 0, 2, 1), "bif v0.16b, v2.16b, v1.16b"),
            (simd2(simd::NEG, 1, 3, 3), "neg v3.8h, v3.8h"),
            (simd2(simd::NOT, 0, 0, 0), "mvn v0.16b, v0.16b"),
            (simd2(simd::REV64, 0, 0, 0), "rev64 v0.16b, v0.16b"),
            (narrow(Narrow::Truncate, false, 0, 0, 2), "xtn v0.8b, v2.8h"),
            (narrow(Narrow::Truncate, true, 1, 0, 1), "xtn2 v0.8h, v1.4s"),
            (
                narrow(Narrow::SignedSaturate, false, 0, 0, 2),
                "sqxtn v0.8b, v2.8h",
            ),
            (
                narrow(Narrow::SignedSaturate, true, 1, 0, 1),
                "sqxtn2 v0.8h, v1.4s",
            ),
            (
                narrow(Narrow::UnsignedSaturate, false, 1, 0, 2),
                "uqxtn v0.4h, v2.4s",
            ),
            (
                narrow(Narrow::UnsignedSaturate, true, 0, 0, 1),
                "uqxtn2 v0.16b, v1.8h",
            ),
            (
                narrow(Narrow::SignedToUnsignedSaturate, false, 0, 0, 2),
                "sqxtun v0.8b, v2.8h",
            ),
            (
                narrow(Narrow::SignedToUnsignedSaturate, true, 0, 0, 1),
                "sqxtun2 v0.16b, v1.8h",
            ),
            (sign_extend_long(false, 0, 0, 1), "sxtl v0.8h, v1.8b"),
            (sign_extend_long(true, 0, 0, 1), "sxtl2 v0.8h, v1.16b"),
            (sign_extend_long(false, 1, 0, 1), "sxtl v0.4s, v1.4h"),
            (sign_extend_long(true, 1, 0, 1), "sxtl2 v0.4s, v1.8h"),
            (ext(0, 1, 2, 12), "ext v0.16b, v1.16b, v2.16b, #12"),
            (ext(0, 0, 0, 8), "ext v0.16b, v0.16b, v0.16b, #8"),
            (tbl2(0, 1, 3), "tbl v0.16b, { v1.16b, v2.16b }, v3.16b"),
            (dup_general(0, 0, 9), "dup v0.16b, w9"),
            (dup_general(1, 0, 9), "dup v0.8h, w9"),
            (dup_general(2, 0, 9), "dup v0.4s, w9"),
            (dup_element(0, 0, 1, 13), "dup v0.16b, v1.b[13]"),
            (dup_element(1, 0, 1, 5), "dup v0.8h, v1.h[5]"),
            (dup_element(2, 0, 1, 3), "dup v0.4s, v1.s[3]"),
            (movi(0, 4, 31), "movi v4.16b, #31"),
            (movi(1, 4, 15), "movi v4.8h, #15"),
            (movi(2, 4, 0xe1), "movi v4.4s, #0xe1"),
            (umaxv_bytes(5, 5), "umaxv b5, v5.16b"),
            (fmov_to_general(9, 5), "fmov w9, s5"),
        ];
        let dir = std::env::temp_dir().join(format!("frey-arm64-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("cases.s");
        let text: String = cases.iter().map(|(_, asm)| format!("{asm}\n")).collect();
        std::fs::write(&source, text).unwrap();
        let object = dir.join("cases.o");
        let Ok(status) = std::process::Command::new("clang")
            .args(["-c", "-arch", "arm64", "-o"])
            .arg(&object)
            .arg(&source)
            .status()
        else {
            return;
        };
        assert!(status.success());
        let output = std::process::Command::new("objdump")
            .arg("-d")
            .arg(&object)
            .output()
            .unwrap();
        let listing = String::from_utf8_lossy(&output.stdout);
        // "       c: b8697aaa     	ldr	w10, [x21, x9, lsl #2]"
        let words: Vec<u32> = listing
            .lines()
            .filter_map(|line| {
                let (_, rest) = line.split_once(": ")?;
                let hex = rest.split_whitespace().next()?;
                (hex.len() == 8)
                    .then(|| u32::from_str_radix(hex, 16).ok())
                    .flatten()
            })
            .collect();
        assert_eq!(words.len(), cases.len(), "{listing}");
        let mut wrong = Vec::new();
        for ((ours, asm), theirs) in cases.iter().zip(&words) {
            if ours != theirs {
                wrong.push(format!("{asm}: ours {ours:08x}, assembler {theirs:08x}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}

#[cfg(test)]
mod fpcr_tests {
    use super::*;

    /// Words from clang's assembler (`mrs x16, fpcr`, `msr fpcr, x16`, `frinti d0, d1`,
    /// `frinti d3, d2`)
    #[test]
    fn fpcr_access_and_rounding_encode_as_the_assembler_does() {
        assert_eq!(mrs_fpcr(16), 0xD53B_4410);
        assert_eq!(msr_fpcr(16), 0xD51B_4410);
        assert_eq!(frinti_double(0, 1), 0x1E67_C020);
        assert_eq!(frinti_double(3, 2), 0x1E67_C043);
        assert_eq!(fcvtzu_vector(0, 1, 0), 0x6EA1_B820);
        assert_eq!(fcvtzu_vector(0, 1, 1), 0x6F3F_FC20);
        assert_eq!(fcvtzu_vector(0, 1, 31), 0x6F21_FC20);
    }
}

#[cfg(test)]
mod bitmask_tests {
    use super::*;

    /// ARMv8 DecodeBitMasks, the reference the encoder must invert
    fn decode(big_n: u32, immr: u32, imms: u32, wide: bool) -> u64 {
        let combined = (big_n << 6) | (!imms & 0x3F);
        let len = 31 - combined.leading_zeros();
        let size = 1u32 << len;
        let levels = size - 1;
        let s = imms & levels;
        let r = immr & levels;
        let mask = if size == 64 {
            u64::MAX
        } else {
            (1u64 << size) - 1
        };
        let welem = (1u64 << (s + 1)) - 1;
        let element = if r == 0 {
            welem
        } else {
            ((welem >> r) | (welem << (size - r))) & mask
        };
        let width = if wide { 64 } else { 32 };
        let mut value = 0u64;
        let mut at = 0;
        while at < width {
            value |= element << at;
            at += size;
        }
        if wide {
            value
        } else {
            value & 0xFFFF_FFFF
        }
    }

    /// The register after MOVZ, MOVN, MOVK or ORR (immediate) `word`, which found `value` in it
    fn after_move(value: u64, word: u32) -> u64 {
        let wide = word >> 31 != 0;
        const ORR_IMMEDIATE: u32 = 0b01_100100;
        const MOVN: u32 = 0b00_100101;
        const MOVZ: u32 = 0b10_100101;
        const MOVK: u32 = 0b11_100101;
        let shift = 16 * ((word >> 21) & 3);
        let part = u64::from((word >> 5) & 0xffff) << shift;
        let result = match (word >> 23) & 0xff {
            ORR_IMMEDIATE => decode((word >> 22) & 1, (word >> 16) & 63, (word >> 10) & 63, wide),
            MOVN => !part,
            MOVZ => part,
            MOVK => value & !(0xffff << shift) | part,
            _ => panic!("{word:08x} is no move of a constant"),
        };
        if wide {
            result
        } else {
            result & 0xFFFF_FFFF
        }
    }

    fn constant_code(value: u64, wide: bool) -> Vec<u32> {
        let mut asm = Assembler::default();
        asm.load_constant(wide, 9, value);
        asm.code
    }

    fn assert_loads(value: u64, wide: bool) {
        let width_mask = if wide { u64::MAX } else { 0xFFFF_FFFF };
        let loaded = constant_code(value, wide).into_iter().fold(0, after_move);
        assert_eq!(loaded & width_mask, value & width_mask, "{value:#x}");
    }

    #[test]
    fn every_mix_of_constant_parts_loads_whole() {
        const PARTS: [u64; 7] = [0, 1, 0x7fff, 0x8000, 0xfffe, 0xffff, 0x00ff];
        for high in PARTS.iter().flat_map(|a| PARTS.map(|b| a << 48 | b << 32)) {
            for low in PARTS.iter().flat_map(|a| PARTS.map(|b| a << 16 | b)) {
                assert_loads(high | low, true);
                assert_loads(high | low, false);
            }
        }
    }

    #[test]
    fn common_constants_take_few_instructions() {
        let minus_one = u64::MAX;
        let high_half = -0x8000_0000i64 as u64;
        let sign_bit = 1 << 63;
        let word_mask = 0xFFFF_FFFF;
        for value in [0, minus_one, high_half, sign_bit, word_mask] {
            assert_eq!(constant_code(value, true).len(), 1, "{value:#x}");
        }
        for value in [0xFFFF_1234, 0x1234_FFFF, 0x00FF_00FF, 0x5555_5555] {
            assert_loads(value, true);
            assert_eq!(constant_code(value, true).len(), 1, "{value:#x}");
        }
        let guest_address = 0x8234_5678;
        assert_eq!(constant_code(guest_address, false).len(), 2);
        let host_address = 0x7A51_1234_5678;
        assert_eq!(constant_code(host_address, true).len(), 3);
    }

    #[test]
    fn bitmask_immediates_round_trip() {
        let mut values: Vec<(u64, bool)> = Vec::new();
        for mb in 0..32u32 {
            for me in 0..32u32 {
                // rlwinm masks (wrapping too), in 32 bits
                let mut m = 0u64;
                let mut b = mb;
                loop {
                    m |= 1u64 << (31 - b);
                    if b == me {
                        break;
                    }
                    b = (b + 1) % 32;
                }
                values.push((m, false));
                values.push((m, true));
            }
        }
        values.extend([
            (0x5555_5555_5555_5555, true),
            (0x00FF_00FF_00FF_00FF, true),
            (0xF0F0_F0F0, false),
            (0x1234, false),
            (0xFFFF, false),
        ]);
        for (value, wide) in values {
            if let Some((n, r, s)) = bitmask_immediate(value, wide) {
                assert_eq!(
                    decode(n, r, s, wide),
                    if wide { value } else { value & 0xFFFF_FFFF },
                    "{value:#x} wide {wide}"
                );
            }
        }
        // Contiguous runs always encode
        assert!(bitmask_immediate(0x0000_FFF0, false).is_some());
        assert!(bitmask_immediate(0x8000_0001, false).is_some());
        assert!(bitmask_immediate(0x1234, false).is_none());
    }
}
