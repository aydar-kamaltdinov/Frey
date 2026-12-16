// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The PE image inside an XEX2 file.
//!
//! Source: Microsoft PE/COFF specification (COFF/optional headers, sections, .pdata).
//! Xbox 360 keeps PE headers little endian and stores PowerPC runtime function entries
//! in guest byte order, as seen in decoded executable and title update images.

use crate::bytes::Bytes;
use crate::error::{Error, Result};

const DOS_MAGIC: u16 = 0x5A4D;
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
const PE32: u16 = 0x10B;
const PE32_DIRECTORY_COUNT: usize = 92;
const PE32_DIRECTORIES: usize = 96;
const EXCEPTION_DIRECTORY: usize = 3;
const DIRECTORY_SIZE: usize = 8;
const POWERPC_FUNCTION_ENTRY_SIZE: usize = 8;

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
    let header = coff_header(bytes)?;
    let count = header.u16_le(COFF_SECTION_COUNT)?;
    if count > MAX_SECTIONS {
        return Err(Error::malformed(format!("{count} PE sections")));
    }
    let optional_size = header.u16_le(COFF_OPTIONAL_HEADER_SIZE)? as usize;
    let table = COFF_HEADER_SIZE + optional_size;
    (0..count as usize)
        .map(|index| {
            let section = header.sub(table + index * SECTION_HEADER_SIZE, SECTION_HEADER_SIZE)?;
            Ok(Section {
                name: section.text(0, SECTION_NAME_SIZE)?,
                virtual_address: section.u32_le(SECTION_VIRTUAL_ADDRESS)?,
                virtual_size: section.u32_le(SECTION_VIRTUAL_SIZE)?,
                characteristics: section.u32_le(SECTION_CHARACTERISTICS)?,
            })
        })
        .collect()
}

fn coff_header(bytes: Bytes<'_>) -> Result<Bytes<'_>> {
    let offset = bytes.u32_le(DOS_NEW_HEADER_OFFSET)? as usize;
    if bytes.slice(offset, 4)? != PE_SIGNATURE {
        return Err(Error::malformed("image without a PE signature"));
    }
    bytes.sub(offset, bytes.len() - offset)
}

/// Function entry points from the mapped PowerPC PE32 exception directory.
/// Each entry stores a big-endian address followed by the unwind information.
pub fn powerpc_function_entries(image: &[u8], base: u32) -> Result<Vec<u32>> {
    let bytes = Bytes::new(image);
    if bytes.u16_le(0)? != DOS_MAGIC {
        return Err(Error::malformed("image without a DOS signature"));
    }
    let header = coff_header(bytes)?;
    let optional_size = header.u16_le(COFF_OPTIONAL_HEADER_SIZE)? as usize;
    let optional = header.sub(COFF_HEADER_SIZE, optional_size)?;
    if optional.u16_le(0)? != PE32
        || optional.u32_le(PE32_DIRECTORY_COUNT)? <= EXCEPTION_DIRECTORY as u32
    {
        return Ok(Vec::new());
    }
    let directory = PE32_DIRECTORIES + EXCEPTION_DIRECTORY * DIRECTORY_SIZE;
    let start = optional.u32_le(directory)? as usize;
    let size = optional.u32_le(directory + 4)? as usize;
    if start == 0 || size < POWERPC_FUNCTION_ENTRY_SIZE {
        return Ok(Vec::new());
    }
    let code: Vec<_> = sections(image)?
        .into_iter()
        .filter(Section::is_code)
        .map(|section| {
            let start = section.virtual_address;
            start..start.saturating_add(section.virtual_size)
        })
        .collect();
    let mut entries: Vec<_> = bytes
        .slice(start, size)?
        .chunks_exact(POWERPC_FUNCTION_ENTRY_SIZE)
        .filter_map(|entry| {
            let address = Bytes::new(entry).u32_be(0).ok()?;
            // XEX images may supply either a virtual address or an offset from the base.
            let rva = address.checked_sub(base).unwrap_or(address);
            let end = rva.checked_add(4)?;
            if address == 0
                || rva & 3 != 0
                || end as usize > image.len()
                || !code
                    .iter()
                    .any(|section| section.start <= rva && end <= section.end)
            {
                return None;
            }
            base.checked_add(rva)
        })
        .collect();
    entries.sort_unstable();
    entries.dedup();
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powerpc_runtime_entries_use_guest_endian_and_executable_ranges() {
        const PE: usize = 0x40;
        const OPTIONAL: usize = PE + COFF_HEADER_SIZE;
        const OPTIONAL_SIZE: usize = 0xE0;
        const SECTION: usize = OPTIONAL + OPTIONAL_SIZE;
        const DIRECTORY: usize = OPTIONAL + PE32_DIRECTORIES + EXCEPTION_DIRECTORY * DIRECTORY_SIZE;
        const PDATA: usize = 0x300;
        const BASE: u32 = 0x8200_0000;
        let mut image = [0; 0x500];
        image[..2].copy_from_slice(&DOS_MAGIC.to_le_bytes());
        image[DOS_NEW_HEADER_OFFSET..][..4].copy_from_slice(&(PE as u32).to_le_bytes());
        image[PE..][..4].copy_from_slice(PE_SIGNATURE);
        image[PE + COFF_SECTION_COUNT..][..2].copy_from_slice(&1u16.to_le_bytes());
        image[PE + COFF_OPTIONAL_HEADER_SIZE..][..2]
            .copy_from_slice(&(OPTIONAL_SIZE as u16).to_le_bytes());
        image[OPTIONAL..][..2].copy_from_slice(&PE32.to_le_bytes());
        image[OPTIONAL + PE32_DIRECTORY_COUNT..][..4].copy_from_slice(&4u32.to_le_bytes());
        image[DIRECTORY..][..4].copy_from_slice(&(PDATA as u32).to_le_bytes());
        image[DIRECTORY + 4..][..4].copy_from_slice(&48u32.to_le_bytes());
        image[SECTION + SECTION_VIRTUAL_ADDRESS..][..4].copy_from_slice(&0x400u32.to_le_bytes());
        image[SECTION + SECTION_VIRTUAL_SIZE..][..4].copy_from_slice(&0x80u32.to_le_bytes());
        image[SECTION + SECTION_CHARACTERISTICS..][..4]
            .copy_from_slice(&CHARACTERISTIC_EXECUTE.to_le_bytes());
        for (index, address) in [BASE + 0x400, 0x404, BASE + 0x405, BASE + 0x300, 0, 0]
            .into_iter()
            .enumerate()
        {
            image[PDATA + index * POWERPC_FUNCTION_ENTRY_SIZE..][..4]
                .copy_from_slice(&address.to_be_bytes());
        }
        image[PDATA + 5 * POWERPC_FUNCTION_ENTRY_SIZE..][..4]
            .copy_from_slice(&(BASE + 0x408).to_le_bytes());
        assert_eq!(
            powerpc_function_entries(&image, BASE).unwrap(),
            [BASE + 0x400, BASE + 0x404]
        );
        assert!(powerpc_function_entries(&image[..PDATA + 7], BASE).is_err());
    }
}
