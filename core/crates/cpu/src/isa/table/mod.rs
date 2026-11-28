// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The instruction table, one file per family. Every row names its source document.
//!
//! The table is the union of what the documents describe; whether Xenon implements every
//! classic VMX row is checked against real code (coverage report), not assumed.

mod branch;
mod float;
mod integer;
mod load_store;
mod system;
mod vector;
mod vector128;

use super::encoding::Encoding;
use super::{Group, Opcode, Operand, Source};

pub(crate) const fn row(
    mnemonic: &'static str,
    encoding: Encoding,
    operands: &'static [Operand],
    group: Group,
    source: Source,
) -> Opcode {
    Opcode {
        mnemonic,
        value: encoding.value,
        mask: encoding.mask,
        operands,
        variants: encoding.variants,
        group,
        source,
    }
}

/// Every family table.
pub const FAMILIES: &[&[Opcode]] = &[
    branch::TABLE,
    integer::TABLE,
    load_store::TABLE,
    system::TABLE,
    float::TABLE,
    vector::TABLE,
    vector128::TABLE,
];

/// Every instruction, in table order.
pub fn all() -> impl Iterator<Item = &'static Opcode> {
    FAMILIES.iter().flat_map(|family| family.iter())
}
