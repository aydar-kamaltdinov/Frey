// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Loading a title: map and copy the decoded XEX image, then bind its imports.
//!
//! Imports (XEX import libraries): each function import has a 16-byte thunk in the image whose
//! record word says `1 << 24 | library << 16 | ordinal`. For HLE imports we overwrite the thunk with `sc; blr`
//! and remember its address; when the CPU stops on that `sc`, the HLE kernel runs the function
//! and `blr` returns to the caller with r3 set. Variable imports (a record without a thunk) get
//! the address of a zeroed block in system data, which the HLE kernel fills when it knows the
//! variable. Imports from loaded guest DLLs bind directly to their exported code or data.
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
use crate::kernel::modules::Modules;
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
    pub resources: Vec<frey_formats::xex::resources::Resource>,
    /// Title id from the execution info header (0 without one)
    pub title_id: u32,
    /// The execution info header as stored (XEX_EXECUTION_ID, XamGetExecutionId), if any
    pub execution_id: Option<[u8; EXECUTION_INFO_SIZE]>,
    /// Guest LDR_DATA_TABLE_ENTRY. XexExecutableModuleHandle points to the
    /// title's entry and XexLoadImage returns that of a loaded module.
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
        resources: xex.resources().unwrap_or_default(),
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
        pdata_functions: frey_formats::pe::powerpc_function_entries(&image, base)
            .unwrap_or_default(),
        ..LoadedImage::default()
    };
    bind_imports(xex, &image, memory, data, None, &mut loaded)?;
    Ok(loaded)
}

/// Map a DLL at its own base. Previously imported HLE variables share their storage
/// across images. Only new blocks appear in the DLL's `variables`.
pub fn load_module(
    xex: &Xex,
    memory: &mut GuestMemory,
    data: &mut SystemData,
    title: &LoadedImage,
    modules: &Modules,
) -> Result<(LoadedImage, frey_formats::xex::exports::Exports), LoadError> {
    let (image, base, size) = map_image(xex, memory)?;
    let entry_point = xex.entry_point().unwrap_or(0);
    let mut loaded = LoadedImage {
        base,
        size,
        entry_point,
        module_handle: module_entry::place(xex, memory, data, base, size, entry_point)?,
        tls: tls_layout(xex)?,
        resources: xex.resources().unwrap_or_default(),
        ..LoadedImage::default()
    };
    let exports = xex.exports(&image)?;
    let dependencies = Dependencies { title, modules };
    bind_imports(xex, &image, memory, data, Some(dependencies), &mut loaded)?;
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

struct Dependencies<'a> {
    title: &'a LoadedImage,
    modules: &'a Modules,
}

impl Dependencies<'_> {
    fn variable(&self, import: &Import) -> Option<u32> {
        self.title
            .variables
            .iter()
            .chain(&self.modules.variables)
            .find(|(other, _)| other.library == import.library && other.ordinal == import.ordinal)
            .map(|&(_, address)| address)
    }
}

fn bind_imports(
    xex: &Xex,
    image: &[u8],
    memory: &mut GuestMemory,
    data: &mut SystemData,
    dependencies: Option<Dependencies<'_>>,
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
        let module = dependencies
            .as_ref()
            .and_then(|deps| deps.modules.by_name(&library.name));
        for record in records {
            if bind_export(memory, module.map(|m| &m.exports), record)? {
                continue;
            }
            let import = Import {
                library: library.name.clone(),
                ordinal: record.ordinal,
                name: names::lookup(&library.name, record.ordinal),
            };
            match record.kind {
                ImportKind::Thunk => {
                    write_thunk(memory, record.address)?;
                    loaded.thunks.insert(record.address, import);
                }
                // The data record that pairs with a function's thunk needs nothing
                ImportKind::Variable if functions.contains(&record.ordinal) => {}
                ImportKind::Variable => {
                    if let Some(block) = dependencies
                        .as_ref()
                        .and_then(|deps| deps.variable(&import))
                    {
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

/// A function may have both a pointer slot and a callable thunk.
fn bind_export(
    memory: &mut GuestMemory,
    exports: Option<&frey_formats::xex::exports::Exports>,
    record: imports::Import,
) -> Result<bool, MemoryFault> {
    let Some(target) = exports.and_then(|table| table.address(record.ordinal.into())) else {
        return Ok(false);
    };
    match record.kind {
        ImportKind::Thunk => write_guest_thunk(memory, record.address, target)?,
        ImportKind::Variable => memory.write_u32(record.address, target)?,
    }
    Ok(true)
}

/// Bytes of a function thunk
pub const THUNK_SIZE: u32 = 16;

/// Writes `sc; blr` at `address`: a call of it reaches the HLE once the thunk is bound
pub fn write_thunk(memory: &mut GuestMemory, address: u32) -> Result<(), MemoryFault> {
    memory.write_u32(address, SC)?;
    memory.write_u32(address + 4, BLR)
}

/// The register the thunk jumps through, as the console's thunks
const THUNK_TARGET: u32 = 11;
/// bctr: jump to CTR (the target's upper word, set by `lis`, is not part of the address)
const BCTR: u32 = 0x4E80_0420;

/// Tail jump through CTR, preserving the caller's LR and argument registers.
pub(crate) fn write_guest_thunk(
    memory: &mut GuestMemory,
    thunk: u32,
    target: u32,
) -> Result<(), MemoryFault> {
    use crate::enhancements::powerpc::Block;
    let mut jump = Block::default();
    jump.load_immediate(THUNK_TARGET, target);
    jump.mtctr(THUNK_TARGET);
    jump.word(BCTR);
    for (offset, word) in jump.finish().into_iter().enumerate() {
        memory.write_u32(thunk + 4 * offset as u32, word)?;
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

#[test]
fn guest_export_binds_pointer_and_tail_jump() {
    use frey_cpu::interpreter::Interpreter;
    use frey_cpu::state::ThreadState;
    use frey_formats::xex::exports::Exports;

    let mut memory = GuestMemory::new();
    memory.map(0, PAGE_SIZE).unwrap();
    let target = 0x8A01_8000;
    let exports = Exports {
        first_ordinal: 5,
        addresses: vec![target, 0],
        ..Exports::default()
    };
    let slot = imports::Import {
        address: 0,
        ordinal: 5,
        kind: ImportKind::Variable,
    };
    let thunk = imports::Import {
        address: 16,
        kind: ImportKind::Thunk,
        ..slot
    };
    assert!(bind_export(&mut memory, Some(&exports), slot).unwrap());
    assert!(bind_export(&mut memory, Some(&exports), thunk).unwrap());
    assert!(!bind_export(
        &mut memory,
        Some(&exports),
        imports::Import { ordinal: 6, ..slot }
    )
    .unwrap());
    assert_eq!(memory.read_u32(0).unwrap(), target);

    let mut state = ThreadState {
        pc: thunk.address,
        lr: 0x8200_4000,
        ..Default::default()
    };
    state.gpr[3] = 123;
    let mut cpu = Interpreter::new();
    for _ in 0..THUNK_SIZE / 4 {
        assert!(cpu.step(&mut state, &mut memory).is_none());
    }
    assert_eq!(state.pc, target);
    assert_eq!(state.lr, 0x8200_4000);
    assert_eq!(state.gpr[3], 123);
}
