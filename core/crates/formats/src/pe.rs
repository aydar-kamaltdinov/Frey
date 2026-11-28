// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The PE image inside an XEX2 file: just enough to find its sections (which ones hold code).
//! Source: Microsoft PE/COFF specification (DOS header `e_lfanew`, COFF header, section table).

use crate::bytes::Bytes;
use crate::error::{Error, Result};

const DOS_NEW_HEADER_OFFSET: usize = 0x3C;
const PE_SIGNATURE: &[u8; 4] = b"PE\0\0";
const COFF_SECTION_COUNT: usize = 0x06;
const COFF_OPTIONAL_HEADER_SIZE: usize = 0x14;
const COFF_HEADER_SIZE: usize = 0x18;
const SECTION_HEADER_SIZE: usize = 0x28;
const SECTION_NAME_SIZE: usize = 8;
const SECTION_VIRTUAL_SIZE: usize = 0x08;
const SECTION_VIRTUAL_ADDRESS: usize = 0x0C;
const SECTION_CHARACTERISTICS: usize = 0x24;
/// IMAGE_SCN_CNT_CODE
pub const CHARACTERISTIC_CODE: u32 = 0x0000_0020;
/// IMAGE_SCN_MEM_EXECUTE
pub const CHARACTERISTIC_EXECUTE: u32 = 0x2000_0000;
const MAX_SECTIONS: u16 = 96;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    /// Offset from the image base
    pub virtual_address: u32,
    pub virtual_size: u32,
    pub characteristics: u32,
}

impl Section {
    pub fn is_code(&self) -> bool {
        self.characteristics & (CHARACTERISTIC_CODE | CHARACTERISTIC_EXECUTE) != 0
    }
}

/// Section table of a decoded image. The PE headers are little-endian, unlike the guest.
pub fn sections(image: &[u8]) -> Result<Vec<Section>> {
    let bytes = Bytes::new(image);
    let header = bytes.u32_le(DOS_NEW_HEADER_OFFSET)? as usize;
    if bytes.slice(header, 4)? != PE_SIGNATURE {
        return Err(Error::malformed("image without a PE signature"));
    }
    let count = bytes.u16_le(header + COFF_SECTION_COUNT)?;
    if count > MAX_SECTIONS {
        return Err(Error::malformed(format!("{count} PE sections")));
    }
    let optional_size = bytes.u16_le(header + COFF_OPTIONAL_HEADER_SIZE)? as usize;
    let table = header + COFF_HEADER_SIZE + optional_size;
    (0..count as usize)
        .map(|index| {
            let section = bytes.sub(table + index * SECTION_HEADER_SIZE, SECTION_HEADER_SIZE)?;
            Ok(Section {
                name: section.text(0, SECTION_NAME_SIZE)?,
                virtual_address: section.u32_le(SECTION_VIRTUAL_ADDRESS)?,
                virtual_size: section.u32_le(SECTION_VIRTUAL_SIZE)?,
                characteristics: section.u32_le(SECTION_CHARACTERISTICS)?,
            })
        })
        .collect()
}
