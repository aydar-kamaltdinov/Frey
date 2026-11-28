// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Instruction fields, shared by the operand table, the interpreter and (later) the JIT.
//!
//! Shifts count from the least significant bit; the doc comments give IBM's bit numbers.
//! VMX128 register numbers (0-127) are split over several fields as in the binutils patch
//! (`extract_vds128`, `extract_va128`, `extract_vb128`, `extract_vperm`).

/// `width` bits of `word` starting at `shift`.
pub const fn field(word: u32, shift: u32, width: u32) -> u32 {
    (word >> shift) & ((1 << width) - 1)
}

pub const fn sign_extend(value: u32, width: u32) -> i32 {
    let unused = 32 - width;
    ((value << unused) as i32) >> unused
}

/// VD128/VS128: bits 21-25 low, bits 2-3 high
pub const fn vd128(word: u32) -> u8 {
    (((word << 3) & 0x60) | ((word >> 21) & 0x1F)) as u8
}

/// VA128: bits 16-20 low, bit 5 and bit 10 high
pub const fn va128(word: u32) -> u8 {
    (((word >> 4) & 0x40) | (word & 0x20) | ((word >> 16) & 0x1F)) as u8
}

/// VB128: bits 11-15 low, bits 0-1 high
pub const fn vb128(word: u32) -> u8 {
    (((word << 5) & 0x60) | ((word >> 11) & 0x1F)) as u8
}

/// vpermwi128 control: bits 16-20 low, bits 6-8 high
pub const fn vperm128(word: u32) -> u8 {
    (((word >> 1) & 0xE0) | ((word >> 16) & 0x1F)) as u8
}

/// The 6-bit MB/ME of MD forms: field bits 5-10 with the low bit as the high bit
pub const fn mb6(word: u32) -> u32 {
    let raw = field(word, 5, 6);
    ((raw & 1) << 5) | (raw >> 1)
}

/// The 6-bit SH of MD/XS forms: bits 11-15 low, bit 1 high
pub const fn sh6(word: u32) -> u32 {
    field(word, 11, 5) | (field(word, 1, 1) << 5)
}

/// SPR numbers are stored with their two 5-bit halves swapped
pub const fn spr(word: u32) -> u16 {
    (field(word, 16, 5) | (field(word, 11, 5) << 5)) as u16
}

/// RT/RS/FRT/VD: IBM bits 6-10
pub const fn rt(word: u32) -> usize {
    field(word, 21, 5) as usize
}

/// RA/FRA/VA: IBM bits 11-15
pub const fn ra(word: u32) -> usize {
    field(word, 16, 5) as usize
}

/// RB/FRB/VB: IBM bits 16-20
pub const fn rb(word: u32) -> usize {
    field(word, 11, 5) as usize
}

/// FRC/VC: IBM bits 21-25
pub const fn rc(word: u32) -> usize {
    field(word, 6, 5) as usize
}

/// Signed 16-bit immediate / displacement, IBM bits 16-31
pub const fn simm16(word: u32) -> i64 {
    sign_extend(field(word, 0, 16), 16) as i64
}

/// Unsigned 16-bit immediate
pub const fn uimm16(word: u32) -> u64 {
    field(word, 0, 16) as u64
}

/// DS-form displacement: 14 bits scaled by 4
pub const fn ds14(word: u32) -> i64 {
    sign_extend(field(word, 0, 16) & !0x3, 16) as i64
}

/// Rc / LK: IBM bit 31
pub const fn bit31(word: u32) -> bool {
    word & 0x1 != 0
}

/// AA: IBM bit 30
pub const fn bit30(word: u32) -> bool {
    word & 0x2 != 0
}

/// OE (XO form) / Rc (vector compares): IBM bit 21
pub const fn bit21(word: u32) -> bool {
    word & 0x400 != 0
}

/// BO: IBM bits 6-10
pub const fn bo(word: u32) -> u32 {
    field(word, 21, 5)
}

/// BI / CR bit A: IBM bits 11-15
pub const fn bi(word: u32) -> u32 {
    field(word, 16, 5)
}

/// Destination CR field: IBM bits 6-8
pub const fn crfd(word: u32) -> u32 {
    field(word, 23, 3)
}

/// Source CR field: IBM bits 11-13
pub const fn crfs(word: u32) -> u32 {
    field(word, 18, 3)
}

/// Branch displacement of B form (14 bits scaled by 4)
pub const fn bd(word: u32) -> i64 {
    sign_extend(field(word, 0, 16) & !0x3, 16) as i64
}

/// Branch displacement of I form (24 bits scaled by 4)
pub const fn li(word: u32) -> i64 {
    sign_extend(field(word, 0, 26) & !0x3, 26) as i64
}

/// SH/MB/ME of M forms: IBM bits 16-20, 21-25, 26-30
pub const fn sh5(word: u32) -> u32 {
    field(word, 11, 5)
}

pub const fn mb5(word: u32) -> u32 {
    field(word, 6, 5)
}

pub const fn me5(word: u32) -> u32 {
    field(word, 1, 5)
}
