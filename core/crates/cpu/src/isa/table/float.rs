// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Floating point: loads/stores, arithmetic (double: primary 63, single: primary 59),
//! conversions and FPSCR. Source: PowerPC Book I v2.02, chapter 4.

use super::row;
use crate::isa::encoding::*;
use crate::isa::Group::{Float, FloatLoadStore, FloatStatus};
use crate::isa::Opcode;
use crate::isa::Operand::*;
use crate::isa::Source::PowerPcBook1;

const LOAD: &[crate::isa::Operand] = &[Frt, D16, Ra0];
const STORE: &[crate::isa::Operand] = &[Frs, D16, Ra0];
const LOAD_X: &[crate::isa::Operand] = &[Frt, Ra0, Rb];
const STORE_X: &[crate::isa::Operand] = &[Frs, Ra0, Rb];
const AB: &[crate::isa::Operand] = &[Frt, Fra, Frb];
const AC: &[crate::isa::Operand] = &[Frt, Fra, Frc];
const ACB: &[crate::isa::Operand] = &[Frt, Fra, Frc, Frb];
const B: &[crate::isa::Operand] = &[Frt, Frb];

pub const TABLE: &[Opcode] = &[
    // Loads and stores
    row("lfs", d(48), LOAD, FloatLoadStore, PowerPcBook1),
    row("lfsu", d(49), LOAD, FloatLoadStore, PowerPcBook1),
    row("lfd", d(50), LOAD, FloatLoadStore, PowerPcBook1),
    row("lfdu", d(51), LOAD, FloatLoadStore, PowerPcBook1),
    row("stfs", d(52), STORE, FloatLoadStore, PowerPcBook1),
    row("stfsu", d(53), STORE, FloatLoadStore, PowerPcBook1),
    row("stfd", d(54), STORE, FloatLoadStore, PowerPcBook1),
    row("stfdu", d(55), STORE, FloatLoadStore, PowerPcBook1),
    row("lfsx", x(31, 535), LOAD_X, FloatLoadStore, PowerPcBook1),
    row("lfsux", x(31, 567), LOAD_X, FloatLoadStore, PowerPcBook1),
    row("lfdx", x(31, 599), LOAD_X, FloatLoadStore, PowerPcBook1),
    row("lfdux", x(31, 631), LOAD_X, FloatLoadStore, PowerPcBook1),
    row("stfsx", x(31, 663), STORE_X, FloatLoadStore, PowerPcBook1),
    row("stfsux", x(31, 695), STORE_X, FloatLoadStore, PowerPcBook1),
    row("stfdx", x(31, 727), STORE_X, FloatLoadStore, PowerPcBook1),
    row("stfdux", x(31, 759), STORE_X, FloatLoadStore, PowerPcBook1),
    row("stfiwx", x(31, 983), STORE_X, FloatLoadStore, PowerPcBook1),
    // Double precision arithmetic (A form)
    row("fdiv", a(63, 18), AB, Float, PowerPcBook1),
    row("fsub", a(63, 20), AB, Float, PowerPcBook1),
    row("fadd", a(63, 21), AB, Float, PowerPcBook1),
    row("fsqrt", a(63, 22), B, Float, PowerPcBook1),
    row("fsel", a(63, 23), ACB, Float, PowerPcBook1),
    row("fre", a(63, 24), B, Float, PowerPcBook1),
    row("fmul", a(63, 25), AC, Float, PowerPcBook1),
    row("frsqrte", a(63, 26), B, Float, PowerPcBook1),
    row("fmsub", a(63, 28), ACB, Float, PowerPcBook1),
    row("fmadd", a(63, 29), ACB, Float, PowerPcBook1),
    row("fnmsub", a(63, 30), ACB, Float, PowerPcBook1),
    row("fnmadd", a(63, 31), ACB, Float, PowerPcBook1),
    // Single precision arithmetic
    row("fdivs", a(59, 18), AB, Float, PowerPcBook1),
    row("fsubs", a(59, 20), AB, Float, PowerPcBook1),
    row("fadds", a(59, 21), AB, Float, PowerPcBook1),
    row("fsqrts", a(59, 22), B, Float, PowerPcBook1),
    row("fres", a(59, 24), B, Float, PowerPcBook1),
    row("fmuls", a(59, 25), AC, Float, PowerPcBook1),
    row("frsqrtes", a(59, 26), B, Float, PowerPcBook1),
    row("fmsubs", a(59, 28), ACB, Float, PowerPcBook1),
    row("fmadds", a(59, 29), ACB, Float, PowerPcBook1),
    row("fnmsubs", a(59, 30), ACB, Float, PowerPcBook1),
    row("fnmadds", a(59, 31), ACB, Float, PowerPcBook1),
    // Move, compare, round, convert (X form)
    row("fcmpu", x(63, 0), &[Crfd, Fra, Frb], Float, PowerPcBook1),
    row("fcmpo", x(63, 32), &[Crfd, Fra, Frb], Float, PowerPcBook1),
    row("frsp", x_rc(63, 12), B, Float, PowerPcBook1),
    row("fctiw", x_rc(63, 14), B, Float, PowerPcBook1),
    row("fctiwz", x_rc(63, 15), B, Float, PowerPcBook1),
    row("fctid", x_rc(63, 814), B, Float, PowerPcBook1),
    row("fctidz", x_rc(63, 815), B, Float, PowerPcBook1),
    row("fcfid", x_rc(63, 846), B, Float, PowerPcBook1),
    row("fneg", x_rc(63, 40), B, Float, PowerPcBook1),
    row("fmr", x_rc(63, 72), B, Float, PowerPcBook1),
    row("fnabs", x_rc(63, 136), B, Float, PowerPcBook1),
    row("fabs", x_rc(63, 264), B, Float, PowerPcBook1),
    // FPSCR
    row("mffs", x_rc(63, 583), &[Frt], FloatStatus, PowerPcBook1),
    row("mtfsf", xfl(63, 711), &[Fm, Frb], FloatStatus, PowerPcBook1),
    row(
        "mtfsfi",
        x_rc(63, 134),
        &[Crfd, U4],
        FloatStatus,
        PowerPcBook1,
    ),
    row("mtfsb0", x_rc(63, 70), &[Crbd], FloatStatus, PowerPcBook1),
    row("mtfsb1", x_rc(63, 38), &[Crbd], FloatStatus, PowerPcBook1),
    row("mcrfs", x(63, 64), &[Crfd, Crfs], FloatStatus, PowerPcBook1),
];
