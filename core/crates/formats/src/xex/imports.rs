// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Import libraries of an XEX2 executable.
//!
//! The header lists each library (`xboxkrnl.exe`, `xam.xex`, ...) with the guest addresses of
//! its import records; the records themselves live in the decoded image and encode
//! `type << 24 | library index << 16 | ordinal`. Variables are data slots the loader fills with
//! an address; thunks are 16-byte stubs the loader patches into a call into the kernel (HLE).

use super::constants::*;
use crate::bytes::Bytes;
use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportKind {
    Variable,
    Thunk,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Import {
    /// Guest address of the record
    pub address: u32,
    pub ordinal: u16,
    pub kind: ImportKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportLibrary {
    pub name: String,
    pub id: u32,
    pub version: u32,
    pub min_version: u32,
    /// Guest addresses of the import records, as listed in the header
    pub record_addresses: Vec<u32>,
}

/// Parses the import library header (key 0x103FF).
pub fn parse(data: &[u8]) -> Result<Vec<ImportLibrary>> {
    let bytes = Bytes::new(data);
    let table_size = bytes.u32_be(IMPORT_STRING_TABLE_SIZE)? as usize;
    let count = bytes.u32_be(IMPORT_LIBRARY_COUNT)? as usize;
    let table = bytes.slice(IMPORT_STRING_TABLE, table_size)?;
    let names = library_names(table);
    let mut libraries = Vec::with_capacity(count);
    let mut at = IMPORT_STRING_TABLE + table_size;
    for _ in 0..count {
        let size = bytes.u32_be(at + LIBRARY_SIZE)? as usize;
        let record = bytes.sub(at, size)?;
        let name_index = record.u16_be(LIBRARY_NAME_INDEX)? as usize;
        let records = record.u16_be(LIBRARY_RECORD_COUNT)? as usize;
        let record_addresses = (0..records)
            .map(|index| record.u32_be(LIBRARY_RECORDS + index * 4))
            .collect::<Result<_>>()?;
        libraries.push(ImportLibrary {
            name: names
                .get(name_index)
                .cloned()
                .ok_or_else(|| Error::malformed(format!("import library name {name_index}")))?,
            id: record.u32_be(LIBRARY_ID)?,
            version: record.u32_be(LIBRARY_VERSION)?,
            min_version: record.u32_be(LIBRARY_MIN_VERSION)?,
            record_addresses,
        });
        if size == 0 {
            return Err(Error::malformed("import library record of size 0"));
        }
        at += size;
    }
    Ok(libraries)
}

/// The names of the string table: each ends with a zero and the next one starts at the next
/// multiple of `IMPORT_NAME_ALIGNMENT`. The bytes in between are padding and need not be
/// zero: the headers a title update's delta patch makes keep stray bytes there (Gears of War
/// 2 TU6 has "xboxkrnl.exe\0\0t\0xam.xex\0"), which must not count as a name.
fn library_names(table: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    let mut at = 0;
    while at < table.len() {
        let rest = &table[at..];
        let length = rest
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(rest.len());
        if length > 0 {
            names.push(String::from_utf8_lossy(&rest[..length]).into_owned());
        }
        at += (length + 1).next_multiple_of(IMPORT_NAME_ALIGNMENT);
    }
    names
}

/// Reads one library's import records from the decoded image based at `image_base`.
pub fn records(library: &ImportLibrary, image: &[u8], image_base: u32) -> Result<Vec<Import>> {
    let bytes = Bytes::new(image);
    library
        .record_addresses
        .iter()
        .map(|&address| {
            let offset = address.checked_sub(image_base).ok_or_else(|| {
                Error::malformed(format!("import record {address:#x} below the image"))
            })?;
            let value = bytes.u32_be(offset as usize)?;
            let kind = match value >> IMPORT_TYPE_SHIFT {
                IMPORT_TYPE_VARIABLE => ImportKind::Variable,
                IMPORT_TYPE_THUNK => ImportKind::Thunk,
                other => return Err(Error::malformed(format!("import record type {other}"))),
            };
            Ok(Import {
                address,
                ordinal: (value & IMPORT_ORDINAL_MASK) as u16,
                kind,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header() -> Vec<u8> {
        let table = b"xboxkrnl.exe\0\0\0\0";
        let mut out = Vec::new();
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&(table.len() as u32).to_be_bytes());
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(table);
        let mut library = vec![0u8; LIBRARY_RECORDS];
        library[LIBRARY_SIZE..4].copy_from_slice(&((LIBRARY_RECORDS + 8) as u32).to_be_bytes());
        library[LIBRARY_RECORD_COUNT..LIBRARY_RECORD_COUNT + 2]
            .copy_from_slice(&2u16.to_be_bytes());
        library.extend_from_slice(&0x8200_0000u32.to_be_bytes());
        library.extend_from_slice(&0x8200_0004u32.to_be_bytes());
        out.extend(library);
        out
    }

    #[test]
    fn parses_libraries_and_their_records() {
        let libraries = parse(&header()).unwrap();
        assert_eq!(libraries.len(), 1);
        assert_eq!(libraries[0].name, "xboxkrnl.exe");
        let mut image = vec![0u8; 8];
        image[..4].copy_from_slice(&0x0000_0123u32.to_be_bytes());
        image[4..].copy_from_slice(&0x0100_0124u32.to_be_bytes());
        let imports = records(&libraries[0], &image, 0x8200_0000).unwrap();
        assert_eq!(
            imports[0],
            Import {
                address: 0x8200_0000,
                ordinal: 0x123,
                kind: ImportKind::Variable
            }
        );
        assert_eq!(imports[1].kind, ImportKind::Thunk);
    }

    #[test]
    fn padding_between_names_is_not_a_name() {
        let names = library_names(b"xboxkrnl.exe\0\0t\0xam.xex\0");
        assert_eq!(names, ["xboxkrnl.exe", "xam.xex"]);
    }
}
