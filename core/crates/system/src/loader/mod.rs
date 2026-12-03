// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Loading a title: map and copy the decoded XEX image, then bind its imports.
//!
//! Imports (XEX import libraries): each function import has a 16-byte thunk in the image whose
//! record word says `1 << 24 | library << 16 | ordinal`. We overwrite the thunk with `sc; blr`
//! and remember its address; when the CPU stops on that `sc`, the HLE kernel runs the function
//! and `blr` returns to the caller with r3 set. Variable imports (a record without a thunk) get
//! the address of a zeroed block in system data, which the HLE kernel fills when it knows the
//! variable.
//!
//! The title also gets its loader entry (`module_entry`).

mod module_entry;

use std::collections::BTreeMap;

use frey_cpu::memory::{Memory, MemoryFault};
use frey_formats::xex::constants::{
    EXECUTION_INFO_SIZE, KEY_EXECUTION_INFO, KEY_SYSTEM_FLAGS, KEY_TLS_INFO,
};
use frey_formats::xex::imports::{self, ImportKind};
use frey_formats::xex::Xex;

use crate::hle::names;
use crate::kernel::tls::TlsLayout;
use crate::memory::map::PAGE_SIZE;
use crate::memory::GuestMemory;
use crate::system_data::SystemData;

/// `sc` (level 0) and `blr`
pub const SC: u32 = 0x4400_0002;
pub const BLR: u32 = 0x4E80_0020;
/// Space reserved for each variable import
pub const VARIABLE_BLOCK: u32 = 0x100;

/// One imported function or variable.
#[derive(Clone, Debug)]
pub struct Import {
    pub library: String,
    pub ordinal: u16,
    pub name: Option<&'static str>,
}

impl Import {
    pub fn display_name(&self) -> String {
        match self.name {
            Some(name) => name.to_string(),
            None => format!("{}#{:#05x}", self.library, self.ordinal),
        }
    }
}

#[derive(Debug, Default)]
pub struct LoadedImage {
    pub base: u32,
    pub size: u32,
    pub entry_point: u32,
    pub stack_size: u32,
    /// XEX system flags (privileges), bit n = privilege n
    pub system_flags: u32,
    /// XEX TLS header
    pub tls: TlsLayout,
    /// Address of each patched thunk (the `sc`) → its import
    pub thunks: BTreeMap<u32, Import>,
    /// Variable imports → the block allocated for them
    pub variables: Vec<(Import, u32)>,
    /// Named resources of the image (XexGetModuleSection): name, address, size
    pub resources: Vec<(String, u32, u32)>,
    /// Title id from the execution info header (0 without one)
    pub title_id: u32,
    /// The execution info header as stored (XEX_EXECUTION_ID, XamGetExecutionId), if any
    pub execution_id: Option<[u8; EXECUTION_INFO_SIZE]>,
    /// The title's loader entry (`module_entry`), what `XexExecutableModuleHandle` points to;
    /// 0 for a module loaded later
    pub module_handle: u32,
    /// Function entry points from the PE `.pdata` exception directory (background AOT prewarm)
    pub pdata_functions: Vec<u32>,
}

#[derive(Debug)]
pub enum LoadError {
    Format(frey_formats::Error),
    Memory(MemoryFault),
}

impl From<frey_formats::Error> for LoadError {
    fn from(error: frey_formats::Error) -> Self {
        Self::Format(error)
    }
}

impl From<MemoryFault> for LoadError {
    fn from(fault: MemoryFault) -> Self {
        Self::Memory(fault)
    }
}

/// Default stack when the XEX does not say (64 KiB)
const DEFAULT_STACK_SIZE: u32 = 0x1_0000;

pub fn load(
    xex: &Xex,
    memory: &mut GuestMemory,
    data: &mut SystemData,
) -> Result<LoadedImage, LoadError> {
    let (image, base, size) = map_image(xex, memory)?;
    let entry_point = xex.entry_point().unwrap_or(base);
    let module_handle = module_entry::place(xex, memory, data, base, size, entry_point)?;
    let mut loaded = LoadedImage {
        base,
        size,
        entry_point,
        stack_size: xex.stack_size().unwrap_or(DEFAULT_STACK_SIZE),
        system_flags: xex.header.value(KEY_SYSTEM_FLAGS).unwrap_or(0),
        tls: tls_layout(xex)?,
        resources: xex
            .resources()
            .unwrap_or_default()
            .into_iter()
            .map(|r| (r.name, r.address, r.size))
            .collect(),
        title_id: xex
            .execution_info()
            .ok()
            .flatten()
            .map_or(0, |info| info.title_id),
        execution_id: xex
            .header
            .data(xex.raw(), KEY_EXECUTION_INFO)
            .ok()
            .flatten()
            .and_then(|data| data.get(..EXECUTION_INFO_SIZE)?.try_into().ok()),
        module_handle,
        pdata_functions: extract_pdata_functions(&image, base),
        ..LoadedImage::default()
    };
    bind_imports(xex, &image, memory, data, &[], &mut loaded)?;
    Ok(loaded)
}

/// Extracts function start addresses from the PE32 `.pdata` exception directory
/// (`IMAGE_DIRECTORY_ENTRY_EXCEPTION`, index 3). On Xbox 360 PowerPC PE images, each
/// 8-byte `RUNTIME_FUNCTION` entry stores `(begin_va: u32 LE, flags: u32 LE)`.
fn extract_pdata_functions(image: &[u8], base: u32) -> Vec<u32> {
    let u16_le = |off: usize| -> Option<u16> {
        Some(u16::from_le_bytes(
            image.get(off..off + 2)?.try_into().ok()?,
        ))
    };
    let u32_le = |off: usize| -> Option<u32> {
        Some(u32::from_le_bytes(
            image.get(off..off + 4)?.try_into().ok()?,
        ))
    };
    let Some(magic) = u16_le(0) else {
        return Vec::new();
    };
    if magic != 0x5A4D {
        return Vec::new();
    }
    let Some(pe_off) = u32_le(0x3C).map(|v| v as usize) else {
        return Vec::new();
    };
    if u32_le(pe_off) != Some(0x0000_4550) {
        return Vec::new();
    }
    // COFF header is 20 bytes after PE\0\0; OptionalHeader follows at pe_off + 24.
    let opt_off = pe_off + 24;
    if u16_le(opt_off) != Some(0x010B) {
        return Vec::new();
    }
    let num_dirs = u32_le(opt_off + 92).unwrap_or(0);
    if num_dirs <= 3 {
        return Vec::new();
    }
    // DataDirectory starts at opt_off + 96; index 3 (Exception / .pdata) is at +24.
    let dir_off = opt_off + 96 + 3 * 8;
    let (Some(rva), Some(size)) = (u32_le(dir_off), u32_le(dir_off + 4)) else {
        return Vec::new();
    };
    if rva == 0 || size < 8 {
        return Vec::new();
    }
    let start = rva as usize;
    let end = start.saturating_add(size as usize).min(image.len());
    if start >= end {
        return Vec::new();
    }
    let image_end = base.saturating_add(image.len() as u32);
    let mut pcs = Vec::with_capacity((end - start) / 8);
    for chunk in image[start..end].chunks_exact(8) {
        let begin = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        // Accept either absolute VA (`base..image_end`) or RVA (`0..image.len()`).
        let addr = if begin >= base && begin < image_end {
            begin
        } else if begin < image.len() as u32 {
            base.wrapping_add(begin)
        } else {
            continue;
        };
        if addr & 3 == 0 {
            pcs.push(addr);
        }
    }
    pcs
}

/// A module (DLL) the title loads at run time (XexLoadImage): mapped at its own base like the
/// title; variable imports the title (or an earlier module) already has share their block
/// (`shared`), so values the kernel keeps there reach every module. `variables` lists only
/// the new blocks.
pub fn load_module(
    xex: &Xex,
    memory: &mut GuestMemory,
    data: &mut SystemData,
    shared: &[(Import, u32)],
) -> Result<(LoadedImage, frey_formats::xex::exports::Exports), LoadError> {
    let (image, base, size) = map_image(xex, memory)?;
    let mut loaded = LoadedImage {
        base,
        size,
        entry_point: xex.entry_point().unwrap_or(0),
        tls: tls_layout(xex)?,
        ..LoadedImage::default()
    };
    let exports = xex.exports(&image)?;
    bind_imports(xex, &image, memory, data, shared, &mut loaded)?;
    Ok((loaded, exports))
}

/// Decodes the image of `xex` and copies it to its base: (image, base, mapped size)
fn map_image(xex: &Xex, memory: &mut GuestMemory) -> Result<(Vec<u8>, u32, u32), LoadError> {
    let image = xex.decode_image()?.data;
    let base = xex.image_base()?;
    let size = (image.len() as u32).next_multiple_of(PAGE_SIZE);
    memory.map(base, size)?;
    memory.write_bytes(base, &image)?;
    Ok((image, base, size))
}

/// Patches the function thunks of `image` and gives its variable imports a block (the one in
/// `shared` for the same import, else a new one)
fn bind_imports(
    xex: &Xex,
    image: &[u8],
    memory: &mut GuestMemory,
    data: &mut SystemData,
    shared: &[(Import, u32)],
    loaded: &mut LoadedImage,
) -> Result<(), LoadError> {
    let base = loaded.base;
    for library in xex.import_libraries()? {
        let records = imports::records(&library, image, base)?;
        let functions: Vec<u16> = records
            .iter()
            .filter(|record| record.kind == ImportKind::Thunk)
            .map(|record| record.ordinal)
            .collect();
        for record in records {
            let import = Import {
                library: library.name.clone(),
                ordinal: record.ordinal,
                name: names::lookup(&library.name, record.ordinal),
            };
            match record.kind {
                ImportKind::Thunk => {
                    memory.write_u32(record.address, SC)?;
                    memory.write_u32(record.address + 4, BLR)?;
                    loaded.thunks.insert(record.address, import);
                }
                // The data record that pairs with a function's thunk needs nothing
                ImportKind::Variable if functions.contains(&record.ordinal) => {}
                ImportKind::Variable => {
                    let same = |(other, _): &&(Import, u32)| {
                        other.library == import.library && other.ordinal == import.ordinal
                    };
                    if let Some(&(_, block)) = shared.iter().find(same) {
                        memory.write_u32(record.address, block)?;
                        continue;
                    }
                    let block = data.allocate(memory, VARIABLE_BLOCK)?;
                    memory.write_u32(record.address, block)?;
                    loaded.variables.push((import, block));
                }
            }
        }
    }
    Ok(())
}

/// XEX_TLS_DATA (key 0x20104): slot count, raw data address, raw size, data size
fn tls_layout(xex: &Xex) -> Result<TlsLayout, LoadError> {
    let Some(data) = xex.header.data(xex.raw(), KEY_TLS_INFO)? else {
        return Ok(TlsLayout::default());
    };
    let field = |index: usize| -> Result<u32, LoadError> {
        let bytes = data
            .get(4 * index..4 * index + 4)
            .ok_or_else(|| frey_formats::Error::malformed("short XEX TLS header"))?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    };
    Ok(TlsLayout {
        slot_count: field(0)?,
        raw_data_address: field(1)?,
        raw_data_size: field(2)?,
        data_size: field(3)?,
    })
}
