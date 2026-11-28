// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Instruction forms: fixed bits and allowed variable bits, as the table writes them.
//!
//! Each constructor takes the primary opcode and the extended opcode exactly as the documents
//! print them (decimal in IBM's tables) and places them. Forms after IBM PowerPC Book I v2.02
//! chapter 1.7, the AltiVec PEM chapter 4, and the VMX128 forms of the binutils patch
//! (`VX128`, `VX128_1` ... `VX128_P`: the patch's extended opcode masks are kept verbatim).

use super::Variants;

#[derive(Clone, Copy, Debug)]
pub struct Encoding {
    pub value: u32,
    pub mask: u32,
    pub variants: Variants,
}

const PRIMARY_SHIFT: u32 = 26;
const PRIMARY_MASK: u32 = 0x3F << PRIMARY_SHIFT;
/// Bit 31 in IBM numbering: Rc / LK
const BIT_31: u32 = 0x1;
/// Bit 30: AA for branches
const BIT_30: u32 = 0x2;
/// Bit 21: OE for XO form, Rc for vector compares
const BIT_21: u32 = 0x400;

const fn primary(op: u32) -> u32 {
    op << PRIMARY_SHIFT
}

const fn fixed(value: u32, mask: u32) -> Encoding {
    Encoding {
        value,
        mask,
        variants: Variants::NONE,
    }
}

const fn record(value: u32, mask: u32) -> Encoding {
    Encoding {
        value,
        mask,
        variants: Variants {
            record: true,
            ..Variants::NONE
        },
    }
}

/// D form: primary opcode only (addi, lwz, ...)
pub const fn d(op: u32) -> Encoding {
    fixed(primary(op), PRIMARY_MASK)
}

/// DS form: 2-bit extended opcode in bits 30-31 (ld, std, lwa)
pub const fn ds(op: u32, xo: u32) -> Encoding {
    fixed(primary(op) | xo, PRIMARY_MASK | 0x3)
}

/// X form with bit 31 reserved (zero)
pub const fn x(op: u32, xo: u32) -> Encoding {
    fixed(primary(op) | xo << 1, PRIMARY_MASK | 0x7FF)
}

/// X form whose bit 31 is Rc
pub const fn x_rc(op: u32, xo: u32) -> Encoding {
    record(primary(op) | xo << 1, PRIMARY_MASK | 0x7FE)
}

/// X form that only exists with Rc = 1 (stwcx., stdcx.)
pub const fn x_rc_set(op: u32, xo: u32) -> Encoding {
    fixed(primary(op) | xo << 1 | BIT_31, PRIMARY_MASK | 0x7FF)
}

/// XO form: 9-bit extended opcode, OE and Rc both allowed
pub const fn xo(op: u32, xo: u32) -> Encoding {
    Encoding {
        value: primary(op) | xo << 1,
        mask: PRIMARY_MASK | (0x7FE & !BIT_21),
        variants: Variants {
            record: true,
            overflow: true,
            ..Variants::NONE
        },
    }
}

/// XO form without OE (mulhw, mulhd: bit 21 reserved)
pub const fn xo_rc(op: u32, xo: u32) -> Encoding {
    record(primary(op) | xo << 1, PRIMARY_MASK | 0x7FE)
}

/// XL form with bit 31 reserved (isync, cr logical)
pub const fn xl(op: u32, xo: u32) -> Encoding {
    x(op, xo)
}

/// XL form whose bit 31 is LK (bclr, bcctr)
pub const fn xl_lk(op: u32, xo: u32) -> Encoding {
    Encoding {
        value: primary(op) | xo << 1,
        mask: PRIMARY_MASK | 0x7FE,
        variants: Variants {
            link: true,
            ..Variants::NONE
        },
    }
}

/// XFX form (mfspr, mtspr, mtcrf)
pub const fn xfx(op: u32, xo: u32) -> Encoding {
    x(op, xo)
}

/// XFL form (mtfsf): Rc allowed
pub const fn xfl(op: u32, xo: u32) -> Encoding {
    x_rc(op, xo)
}

/// A form: 5-bit extended opcode in bits 26-30, Rc allowed (floating point)
pub const fn a(op: u32, xo: u32) -> Encoding {
    record(primary(op) | xo << 1, PRIMARY_MASK | 0x3E)
}

/// M form: primary opcode only, Rc allowed (rlwinm)
pub const fn m(op: u32) -> Encoding {
    record(primary(op), PRIMARY_MASK)
}

/// MD form: 3-bit extended opcode in bits 27-29, Rc allowed (rldicl)
pub const fn md(op: u32, xo: u32) -> Encoding {
    record(primary(op) | xo << 2, PRIMARY_MASK | 0x1C)
}

/// MDS form: 4-bit extended opcode in bits 27-30, Rc allowed (rldcl)
pub const fn mds(op: u32, xo: u32) -> Encoding {
    record(primary(op) | xo << 1, PRIMARY_MASK | 0x1E)
}

/// XS form: 9-bit extended opcode in bits 21-29, sh5 in bit 30, Rc allowed (sradi)
pub const fn xs(op: u32, xo: u32) -> Encoding {
    record(primary(op) | xo << 2, PRIMARY_MASK | 0x7FC)
}

/// I and B forms: AA and LK both allowed (b, bc)
pub const fn branch(op: u32) -> Encoding {
    Encoding {
        value: primary(op),
        mask: PRIMARY_MASK,
        variants: Variants {
            link: true,
            absolute: true,
            ..Variants::NONE
        },
    }
}

/// SC form: bit 30 set
pub const fn sc(op: u32) -> Encoding {
    fixed(primary(op) | BIT_30, PRIMARY_MASK | BIT_30 | BIT_31)
}

/// VA form: 6-bit extended opcode in bits 26-31
pub const fn va(op: u32, xo: u32) -> Encoding {
    fixed(primary(op) | xo, PRIMARY_MASK | 0x3F)
}

/// VX form: 11-bit extended opcode in bits 21-31
pub const fn vx(op: u32, xo: u32) -> Encoding {
    fixed(primary(op) | xo, PRIMARY_MASK | 0x7FF)
}

/// VXR form: 10-bit extended opcode in bits 22-31, Rc in bit 21 (vector compares)
pub const fn vxr(op: u32, xo: u32) -> Encoding {
    Encoding {
        value: primary(op) | xo,
        mask: PRIMARY_MASK | 0x3FF,
        variants: Variants {
            vector_record: true,
            ..Variants::NONE
        },
    }
}

const fn vx128_masked(op: u32, xo: u32, mask: u32) -> Encoding {
    fixed(primary(op) | (xo & mask), PRIMARY_MASK | mask)
}

/// binutils VX128: arithmetic with three 128-register operands
pub const fn vx128(op: u32, xo: u32) -> Encoding {
    vx128_masked(op, xo, 0x3D0)
}

/// binutils VX128_1: loads and stores
pub const fn vx128_1(op: u32, xo: u32) -> Encoding {
    vx128_masked(op, xo, 0x7F3)
}

/// binutils VX128_2: vperm128 (VC in bits 23-25)
pub const fn vx128_2(op: u32, xo: u32) -> Encoding {
    vx128_masked(op, xo, 0x210)
}

/// binutils VX128_3: two operands plus an immediate
pub const fn vx128_3(op: u32, xo: u32) -> Encoding {
    vx128_masked(op, xo, 0x7F0)
}

/// binutils VX128_4: vpkd3d128, vrlimi128
pub const fn vx128_4(op: u32, xo: u32) -> Encoding {
    vx128_masked(op, xo, 0x730)
}

/// binutils VX128_5: vsldoi128
pub const fn vx128_5(op: u32, xo: u32) -> Encoding {
    vx128_masked(op, xo, 0x10)
}

/// binutils VX128_P: vpermwi128 (8-bit split permute control)
pub const fn vx128_p(op: u32, xo: u32) -> Encoding {
    vx128_masked(op, xo, 0x630)
}

/// Pins more fixed bits of an encoding (sync L field, mtocrf bit, dcbz L bit).
pub const fn pin(encoding: Encoding, value: u32, mask: u32) -> Encoding {
    Encoding {
        value: encoding.value | value,
        mask: encoding.mask | mask,
        variants: encoding.variants,
    }
}
