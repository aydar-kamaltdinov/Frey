// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Value search of the live view: find where in guest memory a value the screen shows lives
//! (a slider's 60, a speed), then narrow the candidates as it changes.
//!
//! A new search scans all physical memory for aligned values equal to the one given; each
//! filter re-reads the candidates and keeps those that changed, stayed, rose, fell or equal a
//! value now. Results name the guest virtual address mapping the word (`reverse_pages`), or
//! its 64 KB physical window address.

use crate::memory::map::{PAGE_SHIFT, PHYSICAL_64K_BASE};
use crate::memory::GuestMemory;

/// Candidates kept at most: a search matching more must be narrowed by a more specific value
const CANDIDATE_LIMIT: usize = 4_000_000;
/// Results listed per answer
pub const LISTED: usize = 60;
/// Floats equal when within this of the value searched for (screens round what they show)
const FLOAT_TOLERANCE: f32 = 0.0005;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Word,
    Half,
    Byte,
    Float,
}

impl Kind {
    pub fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "w" => Self::Word,
            "h" => Self::Half,
            "b" => Self::Byte,
            "f" => Self::Float,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Self::Word | Self::Float => 4,
            Self::Half => 2,
            Self::Byte => 1,
        }
    }

    /// The watch prefix for a found address
    pub fn prefix(self) -> &'static str {
        match self {
            Self::Word => "w",
            Self::Half => "h",
            Self::Byte => "b",
            Self::Float => "f",
        }
    }

    fn read(self, bytes: &[u8], at: usize) -> u32 {
        match self {
            Self::Word | Self::Float => {
                u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
            }
            Self::Half => u16::from_be_bytes([bytes[at], bytes[at + 1]]) as u32,
            Self::Byte => bytes[at] as u32,
        }
    }

    /// The bits a value written as text has, or None
    fn bits(self, text: &str) -> Option<u32> {
        let text = text.trim();
        if self == Self::Float {
            return text.parse::<f32>().ok().map(f32::to_bits);
        }
        let value = match text.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok()?,
            None => text.parse::<i64>().ok()? as u32,
        };
        let mask = match self.size() {
            4 => u32::MAX,
            size => (1u32 << (8 * size)) - 1,
        };
        Some(value & mask)
    }

    fn equal(self, bits: u32, wanted: u32) -> bool {
        match self {
            Self::Float => (f32::from_bits(bits) - f32::from_bits(wanted)).abs() <= FLOAT_TOLERANCE,
            _ => bits == wanted,
        }
    }

    fn number(self, bits: u32) -> f64 {
        match self {
            Self::Float => f32::from_bits(bits) as f64,
            _ => bits as f64,
        }
    }

    pub fn show(self, bits: u32) -> String {
        match self {
            Self::Float => format!("{}", f32::from_bits(bits)),
            Self::Word => format!("{bits:08X} ({})", bits as i32),
            Self::Half => format!("{bits:04X} ({bits})"),
            Self::Byte => format!("{bits:02X} ({bits})"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Changed,
    Unchanged,
    Increased,
    Decreased,
    Equal,
}

impl Filter {
    pub fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "changed" => Self::Changed,
            "unchanged" => Self::Unchanged,
            "increased" => Self::Increased,
            "decreased" => Self::Decreased,
            "eq" => Self::Equal,
            _ => return None,
        })
    }
}

pub struct Scan {
    pub kind: Kind,
    /// Physical byte offsets, and the values they held at the last pass
    offsets: Vec<u32>,
    values: Vec<u32>,
}

/// One listed result
pub struct Found {
    pub address: u32,
    pub bits: u32,
}

impl Scan {
    /// All aligned `kind` values equal to `value` in physical memory
    pub fn new(memory: &GuestMemory, kind: Kind, value: &str) -> Result<Self, String> {
        let wanted = kind.bits(value).ok_or("bad value")?;
        let bytes = memory.physical_bytes();
        let size = kind.size();
        let mut scan = Self {
            kind,
            offsets: Vec::new(),
            values: Vec::new(),
        };
        for at in (0..bytes.len() - size + 1).step_by(size) {
            let bits = kind.read(bytes, at);
            if kind.equal(bits, wanted) {
                if scan.offsets.len() == CANDIDATE_LIMIT {
                    return Err(format!(
                        "over {CANDIDATE_LIMIT} matches: search a more specific value"
                    ));
                }
                scan.offsets.push(at as u32);
                scan.values.push(bits);
            }
        }
        Ok(scan)
    }

    /// Keeps the candidates that pass `filter` now (`value` for `Filter::Equal`)
    pub fn filter(
        &mut self,
        memory: &GuestMemory,
        filter: Filter,
        value: &str,
    ) -> Result<(), String> {
        let wanted = match filter {
            Filter::Equal => Some(self.kind.bits(value).ok_or("bad value")?),
            _ => None,
        };
        let bytes = memory.physical_bytes();
        let kind = self.kind;
        let mut kept = 0;
        for index in 0..self.offsets.len() {
            let (offset, old) = (self.offsets[index], self.values[index]);
            let now = kind.read(bytes, offset as usize);
            let keep = match filter {
                Filter::Changed => now != old,
                Filter::Unchanged => now == old,
                Filter::Increased => kind.number(now) > kind.number(old),
                Filter::Decreased => kind.number(now) < kind.number(old),
                Filter::Equal => kind.equal(now, wanted.unwrap_or_default()),
            };
            if keep {
                self.offsets[kept] = offset;
                self.values[kept] = now;
                kept += 1;
            }
        }
        self.offsets.truncate(kept);
        self.values.truncate(kept);
        Ok(())
    }

    pub fn count(&self) -> usize {
        self.offsets.len()
    }

    /// The first `LISTED` candidates with their current values, at guest addresses
    pub fn listed(&self, memory: &GuestMemory) -> Vec<Found> {
        let reverse = memory.reverse_pages();
        let bytes = memory.physical_bytes();
        let page_mask = (1u32 << PAGE_SHIFT) - 1;
        self.offsets
            .iter()
            .take(LISTED)
            .map(|&offset| {
                let virtual_page = reverse[(offset >> PAGE_SHIFT) as usize];
                let address = match virtual_page {
                    0 => PHYSICAL_64K_BASE | offset,
                    page => page | (offset & page_mask),
                };
                Found {
                    address,
                    bits: self.kind.read(bytes, offset as usize),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_parse_per_kind() {
        assert_eq!(Kind::Word.bits("60"), Some(60));
        assert_eq!(Kind::Word.bits("-1"), Some(u32::MAX));
        assert_eq!(Kind::Byte.bits("0x1FF"), Some(0xFF));
        assert_eq!(Kind::Float.bits("0.5"), Some(0.5f32.to_bits()));
        assert!(Kind::Float.equal(0.6f32.to_bits(), 0.6002f32.to_bits()));
        assert!(!Kind::Word.equal(1, 2));
    }
}
