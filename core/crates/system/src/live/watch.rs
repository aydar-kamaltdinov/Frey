// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Watch items of the live view: what a text like `f:82B71360` names and how it is read.
//!
//! Syntax (hex numbers, optional `label=` in front):
//! - `82B71360` or `w:82B71360`: big-endian 32-bit word at a guest virtual address;
//! - `h:` 16-bit, `b:` 8-bit, `f:` 32-bit float, `d:` 64-bit float at an address;
//! - `p:82B71360+1C`: the word at (word at 82B71360) + 1C, one pointer step (more `+` steps
//!   follow more pointers);
//! - `r:1925`: GPU register (dword index), `r:6494` and up reach the display controller.

use crate::memory::GuestMemory;
use frey_gpu::registers::Registers;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Word,
    Half,
    Byte,
    Float,
    Double,
    Register,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    /// The text it was made from (the key clients use)
    pub text: String,
    pub label: String,
    pub kind: Kind,
    /// Address (or register), then pointer steps: each later offset is added to the word read
    /// at the address so far
    pub path: Vec<u32>,
}

impl Item {
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim();
        let (label, body) = match text.split_once('=') {
            Some((label, body)) => (label.trim().to_string(), body.trim()),
            None => (String::new(), text),
        };
        let (kind, rest, pointer) = match body.split_once(':') {
            Some(("w", rest)) => (Kind::Word, rest, false),
            Some(("h", rest)) => (Kind::Half, rest, false),
            Some(("b", rest)) => (Kind::Byte, rest, false),
            Some(("f", rest)) => (Kind::Float, rest, false),
            Some(("d", rest)) => (Kind::Double, rest, false),
            Some(("p", rest)) => (Kind::Word, rest, true),
            Some(("r", rest)) => (Kind::Register, rest, false),
            Some(_) => return None,
            None => (Kind::Word, body, false),
        };
        let path: Vec<u32> = rest
            .split('+')
            .map(|part| u32::from_str_radix(part.trim().trim_start_matches("0x"), 16).ok())
            .collect::<Option<_>>()?;
        if path.is_empty() || (path.len() > 1 && !pointer) {
            return None;
        }
        Some(Self {
            text: text.to_string(),
            label,
            kind,
            path,
        })
    }

    /// The value's bits (floats as their bits widened to 64), or None when unmapped
    pub fn read(&self, memory: &GuestMemory, registers: &Registers) -> Option<u64> {
        if self.kind == Kind::Register {
            return Some(registers.get(self.path[0]) as u64);
        }
        let mut address = self.path[0];
        for offset in &self.path[1..] {
            address = memory.peek_u32(address)?.wrapping_add(*offset);
        }
        Some(match self.kind {
            Kind::Word | Kind::Float => memory.peek_u32(address)? as u64,
            Kind::Half => {
                (memory.peek_u32(address & !3)? >> (16 - 8 * (address & 2))) as u64 & 0xFFFF
            }
            Kind::Byte => {
                (memory.peek_u32(address & !3)? >> (24 - 8 * (address & 3))) as u64 & 0xFF
            }
            Kind::Double => {
                (memory.peek_u32(address)? as u64) << 32 | memory.peek_u32(address + 4)? as u64
            }
            Kind::Register => unreachable!(),
        })
    }

    /// The value as text: hex and decimal, or the float
    pub fn show(&self, bits: u64) -> String {
        match self.kind {
            Kind::Float => format!("{}", f32::from_bits(bits as u32)),
            Kind::Double => format!("{}", f64::from_bits(bits)),
            Kind::Byte => format!("{bits:02X} ({bits})"),
            Kind::Half => format!("{bits:04X} ({bits})"),
            Kind::Word | Kind::Register => format!("{bits:08X} ({})", bits as u32 as i32),
        }
    }

    /// The value as a number for plots
    pub fn number(&self, bits: u64) -> f64 {
        match self.kind {
            Kind::Float => f32::from_bits(bits as u32) as f64,
            Kind::Double => f64::from_bits(bits),
            _ => bits as f64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_kinds_labels_and_pointer_paths() {
        let item = Item::parse("speed=f:82B71360").unwrap();
        assert_eq!(
            (item.label.as_str(), item.kind, item.path.clone()),
            ("speed", Kind::Float, vec![0x82B71360])
        );
        assert_eq!(Item::parse("82B71360").unwrap().kind, Kind::Word);
        assert_eq!(
            Item::parse("p:82B71360+1C+4").unwrap().path,
            vec![0x82B71360, 0x1C, 4]
        );
        assert_eq!(Item::parse("r:1925").unwrap().kind, Kind::Register);
        assert!(Item::parse("w:82B71360+4").is_none());
        assert!(Item::parse("x:1").is_none());
        assert!(Item::parse("zz").is_none());
    }
}
