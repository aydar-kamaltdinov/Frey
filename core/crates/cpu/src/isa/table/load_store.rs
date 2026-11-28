// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Fixed-point loads and stores, byte-reversed, multiple and string forms, and the atomic
//! reservation pair. Sources: PowerPC Book I v2.02 chapter 3.3; lwarx/stwcx. family from
//! Book II chapter 3.

use super::row;
use crate::isa::encoding::*;
use crate::isa::Group::{Atomic, Load, Store};
use crate::isa::Opcode;
use crate::isa::Operand::*;
use crate::isa::Source::{PowerPcBook1, PowerPcBook2, Unconfirmed};

const D_FORM: &[crate::isa::Operand] = &[Rt, D16, Ra0];
const D_STORE: &[crate::isa::Operand] = &[Rs, D16, Ra0];
const DS_FORM: &[crate::isa::Operand] = &[Rt, Ds14, Ra0];
const DS_STORE: &[crate::isa::Operand] = &[Rs, Ds14, Ra0];
const INDEXED: &[crate::isa::Operand] = &[Rt, Ra0, Rb];
const INDEXED_STORE: &[crate::isa::Operand] = &[Rs, Ra0, Rb];

pub const TABLE: &[Opcode] = &[
    // Loads, displacement
    row("lbz", d(34), D_FORM, Load, PowerPcBook1),
    row("lbzu", d(35), D_FORM, Load, PowerPcBook1),
    row("lhz", d(40), D_FORM, Load, PowerPcBook1),
    row("lhzu", d(41), D_FORM, Load, PowerPcBook1),
    row("lha", d(42), D_FORM, Load, PowerPcBook1),
    row("lhau", d(43), D_FORM, Load, PowerPcBook1),
    row("lwz", d(32), D_FORM, Load, PowerPcBook1),
    row("lwzu", d(33), D_FORM, Load, PowerPcBook1),
    row("ld", ds(58, 0), DS_FORM, Load, PowerPcBook1),
    row("ldu", ds(58, 1), DS_FORM, Load, PowerPcBook1),
    row("lwa", ds(58, 2), DS_FORM, Load, PowerPcBook1),
    row("lmw", d(46), D_FORM, Load, PowerPcBook1),
    // Loads, indexed
    row("lbzx", x(31, 87), INDEXED, Load, PowerPcBook1),
    row("lbzux", x(31, 119), INDEXED, Load, PowerPcBook1),
    row("lhzx", x(31, 279), INDEXED, Load, PowerPcBook1),
    row("lhzux", x(31, 311), INDEXED, Load, PowerPcBook1),
    row("lhax", x(31, 343), INDEXED, Load, PowerPcBook1),
    row("lhaux", x(31, 375), INDEXED, Load, PowerPcBook1),
    row("lwzx", x(31, 23), INDEXED, Load, PowerPcBook1),
    row("lwzux", x(31, 55), INDEXED, Load, PowerPcBook1),
    row("lwax", x(31, 341), INDEXED, Load, PowerPcBook1),
    row("lwaux", x(31, 373), INDEXED, Load, PowerPcBook1),
    row("ldx", x(31, 21), INDEXED, Load, PowerPcBook1),
    row("ldux", x(31, 53), INDEXED, Load, PowerPcBook1),
    row("lhbrx", x(31, 790), INDEXED, Load, PowerPcBook1),
    row("lwbrx", x(31, 534), INDEXED, Load, PowerPcBook1),
    // ldbrx/stdbrx are defined from ISA 2.06 on; listed so code scans can tell if Xenon uses them
    row("ldbrx", x(31, 532), INDEXED, Load, Unconfirmed),
    row("lswi", x(31, 597), &[Rt, Ra0, Nb], Load, PowerPcBook1),
    row("lswx", x(31, 533), INDEXED, Load, PowerPcBook1),
    // Stores, displacement
    row("stb", d(38), D_STORE, Store, PowerPcBook1),
    row("stbu", d(39), D_STORE, Store, PowerPcBook1),
    row("sth", d(44), D_STORE, Store, PowerPcBook1),
    row("sthu", d(45), D_STORE, Store, PowerPcBook1),
    row("stw", d(36), D_STORE, Store, PowerPcBook1),
    row("stwu", d(37), D_STORE, Store, PowerPcBook1),
    row("std", ds(62, 0), DS_STORE, Store, PowerPcBook1),
    row("stdu", ds(62, 1), DS_STORE, Store, PowerPcBook1),
    row("stmw", d(47), D_STORE, Store, PowerPcBook1),
    // Stores, indexed
    row("stbx", x(31, 215), INDEXED_STORE, Store, PowerPcBook1),
    row("stbux", x(31, 247), INDEXED_STORE, Store, PowerPcBook1),
    row("sthx", x(31, 407), INDEXED_STORE, Store, PowerPcBook1),
    row("sthux", x(31, 439), INDEXED_STORE, Store, PowerPcBook1),
    row("stwx", x(31, 151), INDEXED_STORE, Store, PowerPcBook1),
    row("stwux", x(31, 183), INDEXED_STORE, Store, PowerPcBook1),
    row("stdx", x(31, 149), INDEXED_STORE, Store, PowerPcBook1),
    row("stdux", x(31, 181), INDEXED_STORE, Store, PowerPcBook1),
    row("sthbrx", x(31, 918), INDEXED_STORE, Store, PowerPcBook1),
    row("stwbrx", x(31, 662), INDEXED_STORE, Store, PowerPcBook1),
    row("stdbrx", x(31, 660), INDEXED_STORE, Store, Unconfirmed),
    row("stswi", x(31, 725), &[Rs, Ra0, Nb], Store, PowerPcBook1),
    row("stswx", x(31, 661), INDEXED_STORE, Store, PowerPcBook1),
    // Reservations
    row("lwarx", x(31, 20), INDEXED, Atomic, PowerPcBook2),
    row("ldarx", x(31, 84), INDEXED, Atomic, PowerPcBook2),
    row(
        "stwcx.",
        x_rc_set(31, 150),
        INDEXED_STORE,
        Atomic,
        PowerPcBook2,
    ),
    row(
        "stdcx.",
        x_rc_set(31, 214),
        INDEXED_STORE,
        Atomic,
        PowerPcBook2,
    ),
];
