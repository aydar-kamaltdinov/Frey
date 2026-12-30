// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A loaded image's `LDR_DATA_TABLE_ENTRY` with its own copy of the XEX headers.
//! The kernel variable `XexExecutableModuleHandle` points at the title's entry.
//! A title reads its own optional headers through it:
//! `RtlImageXexHeaderField((*XexExecutableModuleHandle)->XexHeaderBase, key)`.
//!
//! Layout: xkelib `keXexInfo.h`, `LDR_DATA_TABLE_ENTRY` (0x64 bytes). The fields the loader
//! knows are written; the list links, names, flags, checksum and time stamp stay zero.

use frey_cpu::memory::Memory;
use frey_formats::xex::Xex;

use super::LoadError;
use crate::memory::GuestMemory;
use crate::system_data::SystemData;

const ENTRY_SIZE: u32 = 0x64;
const IMAGE_BASE: u32 = 0x1C;
const SIZE_OF_FULL_IMAGE: u32 = 0x38;
const ENTRY_POINT: u32 = 0x3C;
/// u16
const LOAD_COUNT: u32 = 0x40;
const XEX_HEADER_BASE: u32 = 0x58;

/// Writes the entry of the image mapped at `base` (`size` bytes) and returns its address.
pub(super) fn place(
    xex: &Xex,
    memory: &mut GuestMemory,
    data: &mut SystemData,
    base: u32,
    size: u32,
    entry_point: u32,
) -> Result<u32, LoadError> {
    // The headers end where the image data begins (IMAGE_XEX_HEADER.SizeOfHeaders)
    let headers = xex
        .raw()
        .get(..xex.header.pe_data_offset as usize)
        .ok_or_else(|| frey_formats::Error::malformed("XEX headers past the end of the file"))?;
    let headers_at = data.allocate(memory, headers.len() as u32)?;
    memory.write_bytes(headers_at, headers)?;
    let entry = data.allocate(memory, ENTRY_SIZE)?;
    memory.write_u32(entry + IMAGE_BASE, base)?;
    memory.write_u32(entry + SIZE_OF_FULL_IMAGE, size)?;
    memory.write_u32(entry + ENTRY_POINT, entry_point)?;
    memory.write_u16(entry + LOAD_COUNT, 1)?;
    memory.write_u32(entry + XEX_HEADER_BASE, headers_at)?;
    Ok(entry)
}
