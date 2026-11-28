// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Fixed-point arithmetic, compare, logical, rotate and shift. Source: PowerPC Book I v2.02,
//! chapter 3.3 (64-bit implementation: doubleword forms included).

use super::row;
use crate::isa::encoding::*;
use crate::isa::Group::{Compare, Integer, Logical, Rotate, Shift, Trap};
use crate::isa::Opcode;
use crate::isa::Operand::*;
use crate::isa::Source::PowerPcBook1;

const RT_RA_RB: &[crate::isa::Operand] = &[Rt, Ra, Rb];
const RT_RA: &[crate::isa::Operand] = &[Rt, Ra];
const RA_RS_RB: &[crate::isa::Operand] = &[Ra, Rs, Rb];
const RA_RS: &[crate::isa::Operand] = &[Ra, Rs];

pub const TABLE: &[Opcode] = &[
    // Arithmetic, immediate
    row("addi", d(14), &[Rt, Ra0, Simm16], Integer, PowerPcBook1),
    row("addis", d(15), &[Rt, Ra0, Simm16], Integer, PowerPcBook1),
    row("addic", d(12), &[Rt, Ra, Simm16], Integer, PowerPcBook1),
    row("addic.", d(13), &[Rt, Ra, Simm16], Integer, PowerPcBook1),
    row("subfic", d(8), &[Rt, Ra, Simm16], Integer, PowerPcBook1),
    row("mulli", d(7), &[Rt, Ra, Simm16], Integer, PowerPcBook1),
    // Arithmetic, register (XO form: o and . variants)
    row("add", xo(31, 266), RT_RA_RB, Integer, PowerPcBook1),
    row("addc", xo(31, 10), RT_RA_RB, Integer, PowerPcBook1),
    row("adde", xo(31, 138), RT_RA_RB, Integer, PowerPcBook1),
    row("addme", xo(31, 234), RT_RA, Integer, PowerPcBook1),
    row("addze", xo(31, 202), RT_RA, Integer, PowerPcBook1),
    row("subf", xo(31, 40), RT_RA_RB, Integer, PowerPcBook1),
    row("subfc", xo(31, 8), RT_RA_RB, Integer, PowerPcBook1),
    row("subfe", xo(31, 136), RT_RA_RB, Integer, PowerPcBook1),
    row("subfme", xo(31, 232), RT_RA, Integer, PowerPcBook1),
    row("subfze", xo(31, 200), RT_RA, Integer, PowerPcBook1),
    row("neg", xo(31, 104), RT_RA, Integer, PowerPcBook1),
    row("mullw", xo(31, 235), RT_RA_RB, Integer, PowerPcBook1),
    row("mulld", xo(31, 233), RT_RA_RB, Integer, PowerPcBook1),
    row("mulhw", xo_rc(31, 75), RT_RA_RB, Integer, PowerPcBook1),
    row("mulhwu", xo_rc(31, 11), RT_RA_RB, Integer, PowerPcBook1),
    row("mulhd", xo_rc(31, 73), RT_RA_RB, Integer, PowerPcBook1),
    row("mulhdu", xo_rc(31, 9), RT_RA_RB, Integer, PowerPcBook1),
    row("divw", xo(31, 491), RT_RA_RB, Integer, PowerPcBook1),
    row("divwu", xo(31, 459), RT_RA_RB, Integer, PowerPcBook1),
    row("divd", xo(31, 489), RT_RA_RB, Integer, PowerPcBook1),
    row("divdu", xo(31, 457), RT_RA_RB, Integer, PowerPcBook1),
    // Compare
    row("cmpi", d(11), &[Crfd, L, Ra, Simm16], Compare, PowerPcBook1),
    row(
        "cmpli",
        d(10),
        &[Crfd, L, Ra, Uimm16],
        Compare,
        PowerPcBook1,
    ),
    row("cmp", x(31, 0), &[Crfd, L, Ra, Rb], Compare, PowerPcBook1),
    row("cmpl", x(31, 32), &[Crfd, L, Ra, Rb], Compare, PowerPcBook1),
    // Trap
    row("twi", d(3), &[To, Ra, Simm16], Trap, PowerPcBook1),
    row("tdi", d(2), &[To, Ra, Simm16], Trap, PowerPcBook1),
    row("tw", x(31, 4), &[To, Ra, Rb], Trap, PowerPcBook1),
    row("td", x(31, 68), &[To, Ra, Rb], Trap, PowerPcBook1),
    // Logical, immediate
    row("andi.", d(28), &[Ra, Rs, Uimm16], Logical, PowerPcBook1),
    row("andis.", d(29), &[Ra, Rs, Uimm16], Logical, PowerPcBook1),
    row("ori", d(24), &[Ra, Rs, Uimm16], Logical, PowerPcBook1),
    row("oris", d(25), &[Ra, Rs, Uimm16], Logical, PowerPcBook1),
    row("xori", d(26), &[Ra, Rs, Uimm16], Logical, PowerPcBook1),
    row("xoris", d(27), &[Ra, Rs, Uimm16], Logical, PowerPcBook1),
    // Logical, register
    row("and", x_rc(31, 28), RA_RS_RB, Logical, PowerPcBook1),
    row("andc", x_rc(31, 60), RA_RS_RB, Logical, PowerPcBook1),
    row("or", x_rc(31, 444), RA_RS_RB, Logical, PowerPcBook1),
    row("orc", x_rc(31, 412), RA_RS_RB, Logical, PowerPcBook1),
    row("xor", x_rc(31, 316), RA_RS_RB, Logical, PowerPcBook1),
    row("nand", x_rc(31, 476), RA_RS_RB, Logical, PowerPcBook1),
    row("nor", x_rc(31, 124), RA_RS_RB, Logical, PowerPcBook1),
    row("eqv", x_rc(31, 284), RA_RS_RB, Logical, PowerPcBook1),
    row("extsb", x_rc(31, 954), RA_RS, Logical, PowerPcBook1),
    row("extsh", x_rc(31, 922), RA_RS, Logical, PowerPcBook1),
    row("extsw", x_rc(31, 986), RA_RS, Logical, PowerPcBook1),
    row("cntlzw", x_rc(31, 26), RA_RS, Logical, PowerPcBook1),
    row("cntlzd", x_rc(31, 58), RA_RS, Logical, PowerPcBook1),
    row("popcntb", x(31, 122), RA_RS, Logical, PowerPcBook1),
    // Rotate
    row(
        "rlwinm",
        m(21),
        &[Ra, Rs, Sh5, Mb5, Me5],
        Rotate,
        PowerPcBook1,
    ),
    row(
        "rlwnm",
        m(23),
        &[Ra, Rs, Rb, Mb5, Me5],
        Rotate,
        PowerPcBook1,
    ),
    row(
        "rlwimi",
        m(20),
        &[Ra, Rs, Sh5, Mb5, Me5],
        Rotate,
        PowerPcBook1,
    ),
    row(
        "rldicl",
        md(30, 0),
        &[Ra, Rs, Sh6, Mb6],
        Rotate,
        PowerPcBook1,
    ),
    row(
        "rldicr",
        md(30, 1),
        &[Ra, Rs, Sh6, Mb6],
        Rotate,
        PowerPcBook1,
    ),
    row(
        "rldic",
        md(30, 2),
        &[Ra, Rs, Sh6, Mb6],
        Rotate,
        PowerPcBook1,
    ),
    row(
        "rldimi",
        md(30, 3),
        &[Ra, Rs, Sh6, Mb6],
        Rotate,
        PowerPcBook1,
    ),
    row(
        "rldcl",
        mds(30, 8),
        &[Ra, Rs, Rb, Mb6],
        Rotate,
        PowerPcBook1,
    ),
    row(
        "rldcr",
        mds(30, 9),
        &[Ra, Rs, Rb, Mb6],
        Rotate,
        PowerPcBook1,
    ),
    // Shift
    row("slw", x_rc(31, 24), RA_RS_RB, Shift, PowerPcBook1),
    row("srw", x_rc(31, 536), RA_RS_RB, Shift, PowerPcBook1),
    row("sraw", x_rc(31, 792), RA_RS_RB, Shift, PowerPcBook1),
    row("srawi", x_rc(31, 824), &[Ra, Rs, Sh5], Shift, PowerPcBook1),
    row("sld", x_rc(31, 27), RA_RS_RB, Shift, PowerPcBook1),
    row("srd", x_rc(31, 539), RA_RS_RB, Shift, PowerPcBook1),
    row("srad", x_rc(31, 794), RA_RS_RB, Shift, PowerPcBook1),
    row("sradi", xs(31, 413), &[Ra, Rs, Sh6], Shift, PowerPcBook1),
];
