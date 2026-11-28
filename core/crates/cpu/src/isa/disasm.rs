// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Text form of a decoded instruction, in the documents' operand order.
//! `d(ra)` operands are printed together; branch displacements become absolute targets.

use super::decode::Instruction;
use super::operand::{Operand, Value};

pub fn format(instruction: &Instruction, address: u32) -> String {
    let word = instruction.word;
    let operands = instruction.opcode.operands;
    let absolute = instruction.opcode.variants.absolute && word & 0x2 != 0;
    let mut parts = Vec::new();
    let mut index = 0;
    while index < operands.len() {
        let operand = operands[index];
        let value = operand.extract(word);
        let is_displacement = matches!(operand, Operand::D16 | Operand::Ds14);
        if is_displacement && operands.get(index + 1) == Some(&Operand::Ra0) {
            let base = text(Operand::Ra0.extract(word));
            let offset = match value {
                Value::Signed(offset) => offset,
                _ => 0,
            };
            parts.push(format!("{offset}({base})"));
            index += 2;
            continue;
        }
        parts.push(match value {
            Value::Displacement(displacement) => {
                let target = if absolute {
                    displacement as u32
                } else {
                    address.wrapping_add(displacement as u32)
                };
                format!("0x{target:08X}")
            }
            other => text(other),
        });
        index += 1;
    }
    if parts.is_empty() {
        instruction.mnemonic()
    } else {
        format!("{} {}", instruction.mnemonic(), parts.join(","))
    }
}

fn text(value: Value) -> String {
    match value {
        Value::Gpr(register) => format!("r{register}"),
        Value::Zero => "0".into(),
        Value::Fpr(register) => format!("f{register}"),
        Value::Vr(register) => format!("v{register}"),
        Value::CrField(field) => format!("cr{field}"),
        Value::CrBit(bit) => format!("{bit}"),
        Value::Signed(value) => format!("{value}"),
        Value::Unsigned(value) => format!("{value}"),
        Value::Displacement(value) => format!("{value}"),
        Value::Spr(number) => format!("{number}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::Decoder;

    fn text_of(word: u32, address: u32) -> String {
        format(&Decoder::new().decode(word).unwrap(), address)
    }

    #[test]
    fn displacement_operands_read_as_offset_base() {
        assert_eq!(text_of(0x9421_FFF0, 0), "stwu r1,-16(r1)");
        assert_eq!(text_of(0xE861_0008, 0), "ld r3,8(r1)");
    }

    #[test]
    fn branches_show_targets() {
        assert_eq!(text_of(0x4BFF_FFF0, 0x8200_0010), "b 0x82000000");
        assert_eq!(text_of(0x4182_0008, 0x8200_0000), "bc 12,2,0x82000008");
    }
}
