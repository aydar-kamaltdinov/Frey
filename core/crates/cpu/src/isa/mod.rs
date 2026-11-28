// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The Xenon instruction set as data (decision F6).
//!
//! Every instruction is one [`Opcode`] row in [`table`]: mnemonic, the fixed bits that identify
//! it (`value` under `mask`), its operands, which variable bits it allows (record `.`, overflow
//! `o`, link `l`, absolute `a`), a group, and the public document it comes from. The decoder,
//! the disassembler and the coverage report are all derived from that table, so an instruction
//! is added in exactly one place.
//!
//! Bit numbering: PowerPC documents number bits 0 (most significant) to 31; code here uses
//! shifts from the least significant bit. `encoding` converts the documents' extended opcode
//! positions into masks once.

pub mod decode;
pub mod disasm;
pub mod encoding;
pub mod fields;
pub mod operand;
pub mod table;

pub use decode::Decoder;
pub use operand::Operand;

/// Variable bits an instruction may carry on top of its fixed encoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Variants {
    /// Rc (bit 31): record form, mnemonic gets `.`
    pub record: bool,
    /// OE (bit 21): overflow form, mnemonic gets `o`
    pub overflow: bool,
    /// LK (bit 31): branch and link, mnemonic gets `l`
    pub link: bool,
    /// AA (bit 30): absolute address, mnemonic gets `a`
    pub absolute: bool,
    /// Vector compare Rc (bit 21): record form, mnemonic gets `.`
    pub vector_record: bool,
}

impl Variants {
    pub const NONE: Self = Self {
        record: false,
        overflow: false,
        link: false,
        absolute: false,
        vector_record: false,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Group {
    Branch,
    ConditionRegister,
    Integer,
    Compare,
    Logical,
    Rotate,
    Shift,
    Load,
    Store,
    Atomic,
    Cache,
    Synchronization,
    SpecialRegister,
    Trap,
    System,
    Float,
    FloatLoadStore,
    FloatStatus,
    Vector,
    VectorLoadStore,
    Vector128,
    Vector128LoadStore,
}

/// The public document an instruction row comes from (Obsidian "Frey/06 Источники").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Source {
    /// IBM PowerPC Architecture Book I v2.02 (user instruction set)
    PowerPcBook1,
    /// IBM PowerPC Architecture Book II v2.02 (virtual environment: cache, sync, atomics, time base)
    PowerPcBook2,
    /// IBM PowerPC Architecture Book III v2.02 (operating environment: MSR, SLB, TLB)
    PowerPcBook3,
    /// Freescale AltiVec Technology Programming Environments Manual Rev. 3
    AltivecPem,
    /// S. Biallas, binutils patch "Support VMX128 Instruction for PowerPC", 2007-03-08
    BinutilsVmx128,
    /// Cell Broadband Engine Programming Handbook (load/store vector left/right)
    CellHandbook,
    /// Seen in Xbox 360 code, encoding not yet confirmed by a document
    Unconfirmed,
}

/// One row of the instruction table.
#[derive(Clone, Copy, Debug)]
pub struct Opcode {
    pub mnemonic: &'static str,
    /// Fixed bits under `mask`
    pub value: u32,
    pub mask: u32,
    pub operands: &'static [Operand],
    pub variants: Variants,
    pub group: Group,
    pub source: Source,
}

impl Opcode {
    pub fn matches(&self, word: u32) -> bool {
        word & self.mask == self.value
    }

    pub fn primary(&self) -> u32 {
        self.value >> 26
    }
}
