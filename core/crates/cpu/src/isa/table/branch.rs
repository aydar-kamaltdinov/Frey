// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Branches and condition register logic. Source: PowerPC Book I v2.02, chapter 2.

use super::row;
use crate::isa::encoding::*;
use crate::isa::Group::{Branch, ConditionRegister};
use crate::isa::Opcode;
use crate::isa::Operand::*;
use crate::isa::Source::PowerPcBook1;

pub const TABLE: &[Opcode] = &[
    row("b", branch(18), &[Li], Branch, PowerPcBook1),
    row("bc", branch(16), &[Bo, Bi, Bd], Branch, PowerPcBook1),
    row("bclr", xl_lk(19, 16), &[Bo, Bi, Bh], Branch, PowerPcBook1),
    row("bcctr", xl_lk(19, 528), &[Bo, Bi, Bh], Branch, PowerPcBook1),
    row(
        "crand",
        xl(19, 257),
        &[Crbd, Crba, Crbb],
        ConditionRegister,
        PowerPcBook1,
    ),
    row(
        "cror",
        xl(19, 449),
        &[Crbd, Crba, Crbb],
        ConditionRegister,
        PowerPcBook1,
    ),
    row(
        "crxor",
        xl(19, 193),
        &[Crbd, Crba, Crbb],
        ConditionRegister,
        PowerPcBook1,
    ),
    row(
        "crnand",
        xl(19, 225),
        &[Crbd, Crba, Crbb],
        ConditionRegister,
        PowerPcBook1,
    ),
    row(
        "crnor",
        xl(19, 33),
        &[Crbd, Crba, Crbb],
        ConditionRegister,
        PowerPcBook1,
    ),
    row(
        "creqv",
        xl(19, 289),
        &[Crbd, Crba, Crbb],
        ConditionRegister,
        PowerPcBook1,
    ),
    row(
        "crandc",
        xl(19, 129),
        &[Crbd, Crba, Crbb],
        ConditionRegister,
        PowerPcBook1,
    ),
    row(
        "crorc",
        xl(19, 417),
        &[Crbd, Crba, Crbb],
        ConditionRegister,
        PowerPcBook1,
    ),
    row(
        "mcrf",
        xl(19, 0),
        &[Crfd, Crfs],
        ConditionRegister,
        PowerPcBook1,
    ),
];
