// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Instruction operands: where each field sits and how it reads.
//!
//! Positions are given as (shift from the least significant bit, width). VMX128 register
//! numbers (0-127) are split over several fields; their extraction follows the binutils patch
//! (`extract_vds128`, `extract_va128`, `extract_vb128`, `extract_vperm`).

use super::fields::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    // General-purpose registers
    Rt,
    Rs,
    Ra,
    /// RA where 0 means the value 0, not r0 (addressing, addi)
    Ra0,
    Rb,
    // Floating-point registers
    Frt,
    Frs,
    Fra,
    Frb,
    Frc,
    // Vector registers 0-31
    Vd,
    Vs,
    Va,
    Vb,
    Vc,
    // VMX128 vector registers 0-127
    Vd128,
    Vs128,
    Va128,
    Vb128,
    /// vperm128 control register: v0-v7
    Vc128,
    // Immediates
    Simm16,
    Uimm16,
    /// Signed 16-bit displacement of D-form loads/stores, printed as `d(ra)`
    D16,
    /// Signed 14-bit word displacement of DS-form loads/stores
    Ds14,
    // Branches
    /// 14-bit conditional branch displacement
    Bd,
    /// 24-bit branch displacement
    Li,
    Bo,
    Bi,
    Bh,
    // Condition register
    /// Destination CR field (bits 6-8)
    Crfd,
    /// Source CR field (bits 11-13)
    Crfs,
    /// Compare operand size: 0 word, 1 doubleword
    L,
    Crbd,
    Crba,
    Crbb,
    // Rotates and shifts
    Sh5,
    Mb5,
    Me5,
    /// 6-bit shift of MD/XS forms (bit 30 is the high bit)
    Sh6,
    /// 6-bit mask begin/end of MD/MDS forms (bit 26 is the high bit)
    Mb6,
    // Special registers and fields
    Spr,
    Tbr,
    /// mtcrf field mask
    Crm,
    /// mtfsf field mask
    Fm,
    To,
    Nb,
    /// mtfsfi immediate
    U4,
    /// sync / mtmsrd L field
    SyncL,
    MsrL,
    /// dst stream id
    Strm,
    // Vector immediates
    Simm5,
    Uimm5,
    /// vsldoi shift
    Shb,
    // VMX128 immediates
    /// vpermwi128 8-bit permute control
    Vperm128,
    /// vpkd3d128 data type (bits 18-20)
    D3dType,
    /// vpkd3d128 pack mask (bits 16-17)
    D3dMask,
    /// vpkd3d128 / vrlimi128 shift (bits 6-7)
    D3dShift,
}

/// A decoded operand value, typed for printing and for the interpreter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    Gpr(u8),
    /// RA0 equal to 0: the literal zero
    Zero,
    Fpr(u8),
    Vr(u8),
    CrField(u8),
    CrBit(u8),
    Signed(i32),
    Unsigned(u32),
    /// Branch displacement in bytes
    Displacement(i32),
    Spr(u16),
}

impl Operand {
    pub fn extract(self, word: u32) -> Value {
        use Operand::*;
        use Value::*;
        let reg = |shift| field(word, shift, 5) as u8;
        match self {
            Rt | Rs => Gpr(reg(21)),
            Ra => Gpr(reg(16)),
            Ra0 => match reg(16) {
                0 => Zero,
                register => Gpr(register),
            },
            Rb => Gpr(reg(11)),
            Frt | Frs => Fpr(reg(21)),
            Fra => Fpr(reg(16)),
            Frb => Fpr(reg(11)),
            Frc => Fpr(reg(6)),
            Vd | Vs => Vr(reg(21)),
            Va => Vr(reg(16)),
            Vb => Vr(reg(11)),
            Vc => Vr(reg(6)),
            Vd128 | Vs128 => Vr(vd128(word)),
            Va128 => Vr(va128(word)),
            Vb128 => Vr(vb128(word)),
            Vc128 => Vr(field(word, 6, 3) as u8),
            Simm16 | D16 => Signed(sign_extend(field(word, 0, 16), 16)),
            Uimm16 => Unsigned(field(word, 0, 16)),
            Ds14 => Signed(sign_extend(field(word, 0, 16) & !0x3, 16)),
            Bd => Displacement(sign_extend(field(word, 0, 16) & !0x3, 16)),
            Li => Displacement(sign_extend(field(word, 0, 26) & !0x3, 26)),
            Bo => Unsigned(field(word, 21, 5)),
            Bi => CrBit(reg(16)),
            Bh => Unsigned(field(word, 11, 2)),
            Crfd => CrField(field(word, 23, 3) as u8),
            Crfs => CrField(field(word, 18, 3) as u8),
            L => Unsigned(field(word, 21, 1)),
            Crbd => CrBit(reg(21)),
            Crba => CrBit(reg(16)),
            Crbb => CrBit(reg(11)),
            Sh5 => Unsigned(field(word, 11, 5)),
            Mb5 => Unsigned(field(word, 6, 5)),
            Me5 => Unsigned(field(word, 1, 5)),
            Sh6 => Unsigned(sh6(word)),
            Mb6 => Unsigned(mb6(word)),
            Operand::Spr | Tbr => Value::Spr(spr(word)),
            Crm => Unsigned(field(word, 12, 8)),
            Fm => Unsigned(field(word, 17, 8)),
            To => Unsigned(field(word, 21, 5)),
            Nb => Unsigned(field(word, 11, 5)),
            U4 => Unsigned(field(word, 12, 4)),
            SyncL => Unsigned(field(word, 21, 2)),
            MsrL => Unsigned(field(word, 16, 1)),
            Strm => Unsigned(field(word, 21, 2)),
            Simm5 => Signed(sign_extend(field(word, 16, 5), 5)),
            Uimm5 => Unsigned(field(word, 16, 5)),
            Shb => Unsigned(field(word, 6, 4)),
            Vperm128 => Unsigned(vperm128(word) as u32),
            D3dType => Unsigned(field(word, 18, 3)),
            D3dMask => Unsigned(field(word, 16, 2)),
            D3dShift => Unsigned(field(word, 6, 2)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vmx128_registers_combine_split_fields() {
        // VD128 = 0b11_00101: low bits in 21-25, high bits in 2-3
        let word = (0b00101 << 21) | (0b11 << 2);
        assert_eq!(vd128(word), 0b110_0101);
        // VA128 = 127: low 5 bits, bit 5 (0x20) and bit 10 (0x400)
        assert_eq!(va128((0x1F << 16) | 0x20 | 0x400), 127);
        // VB128 = 0x41: low bits 11-15, high bits 0-1
        assert_eq!(vb128((0x01 << 11) | 0b10), 0x41);
    }

    #[test]
    fn displacements_are_sign_extended() {
        assert_eq!(Operand::D16.extract(0xFFF8), Value::Signed(-8));
        assert_eq!(Operand::Ds14.extract(0xFFF9), Value::Signed(-8));
        assert_eq!(Operand::Li.extract(0x03FF_FFFC), Value::Displacement(-4));
        assert_eq!(Operand::Bd.extract(0x0010), Value::Displacement(16));
    }

    #[test]
    fn spr_halves_are_swapped() {
        // mflr r0 = 0x7C0802A6: SPR 8 (LR)
        assert_eq!(spr(0x7C08_02A6), 8);
    }

    #[test]
    fn md_form_six_bit_fields() {
        // rldicl r3,r4,63,1: sh=63 (sh5=31, sh high bit 30), mb=1
        let word = (30 << 26) | (4 << 21) | (3 << 16) | (31 << 11) | (1 << 6) | (1 << 1);
        assert_eq!(sh6(word), 63);
        assert_eq!(mb6(word), 1);
        // mb = 32: only the high bit (field bit 5) is set
        assert_eq!(mb6(1 << 5), 32);
    }
}
