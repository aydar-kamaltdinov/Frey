// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PM4 command packets: decoding of the header word.

pub mod opcodes;

use self::opcodes::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Packet {
    /// Writes `count` registers from `base` (or `count` times the same register)
    Type0 {
        base: u32,
        count: u32,
        one_register: bool,
    },
    /// Writes two registers
    Type1 { first: u32, second: u32 },
    /// Filler
    Type2,
    /// An operation with `count` payload words; `predicated` ones run only in bin passes the
    /// bin mask selects (header bit 0, kgsl `cp_predicated_type3_packet`)
    Type3 {
        opcode: u8,
        count: u32,
        predicated: bool,
    },
}

impl Packet {
    pub fn decode(header: u32) -> Self {
        let count = ((header >> COUNT_SHIFT) & COUNT_MASK) + 1;
        match header >> TYPE_SHIFT {
            TYPE0 => Self::Type0 {
                base: header & TYPE0_REGISTER_MASK,
                count,
                one_register: header & TYPE0_ONE_REGISTER != 0,
            },
            TYPE1 => Self::Type1 {
                first: header & TYPE1_REGISTER_MASK,
                second: (header >> TYPE1_SECOND_SHIFT) & TYPE1_REGISTER_MASK,
            },
            TYPE2 => Self::Type2,
            _ => Self::Type3 {
                opcode: ((header >> OPCODE_SHIFT) & OPCODE_MASK) as u8,
                count,
                predicated: header & TYPE3_PREDICATE != 0,
            },
        }
    }

    /// Payload words after the header.
    pub fn payload_words(self) -> u32 {
        match self {
            Self::Type0 { count, .. } | Self::Type3 { count, .. } => count,
            Self::Type1 { .. } => 2,
            Self::Type2 => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_each_type() {
        assert_eq!(
            Packet::decode(0x0001_01C5),
            Packet::Type0 {
                base: 0x1C5,
                count: 2,
                one_register: false
            }
        );
        assert_eq!(Packet::decode(0x8000_0000), Packet::Type2);
        // type 3, ME_INIT with 18 payload words
        assert_eq!(
            Packet::decode(0xC011_4800),
            Packet::Type3 {
                opcode: ME_INIT,
                count: 18,
                predicated: false
            }
        );
    }
}

/// VdSwap writes a NOP whose payload starts with this marker over the space a title reserves
/// for its swap packets, so the command processor knows where a frame ends (hardware skips a
/// NOP the same way).
pub const SWAP_MARKER: [u32; 2] = [u32::from_be_bytes(*b"FREY"), u32::from_be_bytes(*b"SWAP")];
