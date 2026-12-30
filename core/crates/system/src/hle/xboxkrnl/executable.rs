// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Questions about the running executable (XexCheckExecutablePrivilege, ...).

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};

/// Privileges 0-31 are the bits of the XEX system flags header
const PRIVILEGES_IN_FLAGS: u32 = 32;

pub fn xex_check_executable_privilege(call: &mut Call) -> Result<Outcome, Failure> {
    let privilege = call.argument_u32(0);
    if privilege >= PRIVILEGES_IN_FLAGS {
        return Err(Failure::Unsupported(format!(
            "privilege {privilege} beyond the system flags"
        )));
    }
    Ok(Outcome::Return(
        ((call.image.system_flags >> privilege) & 1) as u64,
    ))
}

/// XexGetModuleHandle(name, HANDLE*): a module the title loaded (XexLoadImage) or xam.xex,
/// whose functions are then looked up by ordinal (`xam_procedure`): NHL Legacy creates its
/// saves with XamContentCreateInternal found so (836FB170) and could not save without it.
/// A null name selects the title itself.
pub fn xex_get_module_handle(call: &mut Call) -> Result<Outcome, Failure> {
    let (name_at, out) = (call.argument_u32(0), call.argument_u32(1));
    let name = read_name(call, name_at)?;
    let handle = if name_at == 0 {
        Some(call.image.module_handle)
    } else if crate::kernel::modules::file_name(&name) == XAM {
        Some(xam_handle(call)?)
    } else {
        call.kernel
            .modules
            .by_name(&name)
            .map(|module| module.handle)
    };
    if out != 0 {
        call.memory.write_u32(out, handle.unwrap_or(0))?;
    }
    if handle.is_some() {
        return Ok(Outcome::Return(status::SUCCESS as u64));
    }
    call.kernel
        .note_once(&format!("XexGetModuleHandle: {name:?} reported not found"));
    Ok(Outcome::Return(status::DLL_NOT_FOUND as u64))
}

const XAM: &str = "xam.xex";
/// Longest module name read
const MODULE_NAME_LENGTH: u32 = 260;
/// Block behind a module handle
const MODULE_HANDLE_SIZE: u32 = 0x100;
/// DllMain's reason when a module is loaded
const DLL_PROCESS_ATTACH: u64 = 1;

/// XexLoadImage(name, flags, minimum version, HANDLE*): loads one of the title's modules (DLL)
/// from its path, binds its imports and runs its entry point DllMain(handle,
/// DLL_PROCESS_ATTACH, 0), which returns to the caller: its TRUE stands for the status (titles
/// test the status for < 0). A module loaded before gets another reference.
/// XAM is already resident and uses the same handle as XexGetModuleHandle.
pub fn xex_load_image(call: &mut Call) -> Result<Outcome, Failure> {
    let (name_at, out) = (call.argument_u32(0), call.argument_u32(3));
    let name = read_name(call, name_at)?;
    let file_name = crate::kernel::modules::file_name(&name);
    if file_name == XAM {
        let handle = xam_handle(call)?;
        if out != 0 {
            call.memory.write_u32(out, handle)?;
        }
        let count = &mut call.kernel.modules.xam_references;
        *count = count.saturating_add(1);
        return Ok(Outcome::Return(status::SUCCESS as u64));
    }
    if file_name == "xboxkrnl.exe" {
        if out != 0 {
            call.memory.write_u32(out, 0)?;
        }
        call.kernel.note_once(&format!(
            "XexLoadImage: system module {name} reported not found"
        ));
        return Ok(Outcome::Return(status::DLL_NOT_FOUND as u64));
    }
    if let Some(handle) = call
        .kernel
        .modules
        .by_name(&name)
        .map(|module| module.handle)
    {
        if let Some(module) = call.kernel.modules.by_handle(handle) {
            module.references += 1;
        }
        if out != 0 {
            call.memory.write_u32(out, handle)?;
        }
        return Ok(Outcome::Return(status::SUCCESS as u64));
    }
    let Some(xex) = read_module(call, &name) else {
        call.kernel
            .log
            .push(format!("XexLoadImage: {name} not found"));
        return Ok(Outcome::Return(status::DLL_NOT_FOUND as u64));
    };
    let (image, exports) = crate::loader::load_module(
        &xex,
        call.memory,
        call.data,
        call.image,
        &call.kernel.modules,
    )
    .map_err(|error| Failure::Unsupported(format!("loading module {name}: {error:?}")))?;
    if image.tls.slot_count != 0 {
        return Err(Failure::Unsupported(format!(
            "module {name} with TLS slots"
        )));
    }
    let module_variables =
        crate::kernel::variables::initialize(&image, call.image.module_handle, call.memory)?;
    if call.kernel.variables.time_stamp_bundle.is_none() {
        call.kernel.variables.time_stamp_bundle = module_variables.time_stamp_bundle;
    }
    // Guest DLL users read ImageBase, SizeOfFullImage and EntryPoint
    // directly from the handle (RuntimeHost at 822F5D84).
    let handle = image.module_handle;
    call.kernel
        .image_pages
        .register(&xex, image.base, image.size);
    call.kernel.log.push(format!(
        "XexLoadImage: {name} at {:08X}+{:#x}, entry {:08X}, {} exports, {} imports, handle {handle:08X}",
        image.base,
        image.size,
        image.entry_point,
        exports.addresses.len(),
        image.thunks.len()
    ));
    let modules = &mut call.kernel.modules;
    modules.variables.extend(image.variables);
    modules.new_thunks.extend(image.thunks);
    modules.loaded.push(crate::kernel::modules::Module {
        name: file_name,
        handle,
        base: image.base,
        resources: image.resources,
        exports,
        references: 1,
    });
    if out != 0 {
        call.memory.write_u32(out, handle)?;
    }
    if image.entry_point == 0 {
        return Ok(Outcome::Return(status::SUCCESS as u64));
    }
    Ok(Outcome::TailCall {
        target: image.entry_point,
        arguments: vec![handle as u64, DLL_PROCESS_ATTACH, 0],
    })
}

/// The module file at the guest path `name`, read and parsed
/// The module file `name` names, read: a name without a device (`FireProcess_Master.dll`, as
/// Alone in the Dark loads its physics and codec modules) is looked for beside the title's
/// executable, in `game:\`
fn read_module(call: &mut Call, name: &str) -> Option<frey_formats::xex::Xex> {
    let relative = !name.contains(':') && !name.starts_with('\\');
    let resolved = call.kernel.files.resolve(name).or_else(|| {
        relative
            .then(|| {
                call.kernel
                    .files
                    .resolve(&format!("{TITLE_DEVICE}\\{name}"))
            })
            .flatten()
    })?;
    let Some((crate::kernel::files::Node::File(storage), _)) =
        crate::kernel::files::FileSystem::open_node(&resolved)
    else {
        return None;
    };
    frey_formats::xex::Xex::read(storage.as_ref()).ok()
}

/// The device of the title's own files
const TITLE_DEVICE: &str = "game:";

/// The handle of xam.xex: a zeroed block, like a loaded module's
fn xam_handle(call: &mut Call) -> Result<u32, Failure> {
    if call.kernel.modules.xam_handle == 0 {
        call.kernel.modules.xam_handle = call.data.allocate(call.memory, MODULE_HANDLE_SIZE)?;
    }
    Ok(call.kernel.modules.xam_handle)
}

/// The address of xam.xex's function `ordinal`: a thunk into the HLE, made when first asked
/// for. None for a function the HLE lacks: titles look up what older systems may not have and
/// go on without it (Beyond Good & Evil HD and NetDll_XNetStartupEx, 82809884)
fn xam_procedure(call: &mut Call, ordinal: u16) -> Result<Option<u32>, Failure> {
    use crate::loader::{write_thunk, Import, THUNK_SIZE};
    if let Some(&address) = call.kernel.modules.xam_thunks.get(&ordinal) {
        return Ok(Some(address));
    }
    let name = super::super::names::lookup(XAM, ordinal);
    if name
        .and_then(|name| super::super::find(XAM, name))
        .is_none()
    {
        call.kernel.note_once(&format!(
            "XexGetProcedureAddress: {XAM} {ordinal:#06x} ({}) reported not found",
            name.unwrap_or("unknown")
        ));
        return Ok(None);
    }
    let address = call.data.allocate(call.memory, THUNK_SIZE)?;
    write_thunk(call.memory, address)?;
    let import = Import {
        library: XAM.into(),
        ordinal,
        name,
    };
    let modules = &mut call.kernel.modules;
    modules.new_thunks.push((address, import));
    modules.xam_thunks.insert(ordinal, address);
    Ok(Some(address))
}

/// XexGetProcedureAddress(module, procedure, address*). A procedure with a
/// nonzero high word points to a case-sensitive ASCII export name. Resolve
/// it on each call since the caller can reuse the same buffer.
pub fn xex_get_procedure_address(call: &mut Call) -> Result<Outcome, Failure> {
    let (handle, procedure, out) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let xam = handle != 0 && handle == call.kernel.modules.xam_handle;
    let by_name = procedure > u32::from(u16::MAX);
    let address = if by_name {
        const LIMIT: usize = u16::MAX as usize + 1;
        let name = call.memory.read_c_string(procedure, LIMIT)?;
        let symbol = std::str::from_utf8(&name)
            .ok()
            .filter(|s| !s.is_empty() && s.len() < LIMIT && s.is_ascii());
        if xam {
            let ordinal = super::super::names::XAM
                .iter()
                .find(|(_, export)| Some(*export) == symbol);
            match ordinal {
                Some(&(ordinal, _)) => xam_procedure(call, ordinal)?,
                None => None,
            }
        } else {
            call.kernel
                .modules
                .by_handle(handle)
                .and_then(|module| symbol.and_then(|symbol| module.exports.address_by_name(symbol)))
        }
    } else if xam {
        xam_procedure(call, procedure as u16)?
    } else {
        let Some(module) = call.kernel.modules.by_handle(handle) else {
            return Err(Failure::Unsupported(format!(
                "procedures of module handle {handle:08X}"
            )));
        };
        module.exports.address(procedure)
    };
    if out != 0 {
        call.memory.write_u32(out, address.unwrap_or(0))?;
    }
    match address {
        Some(_) => Ok(Outcome::Return(status::SUCCESS as u64)),
        None if by_name => Ok(Outcome::Return(status::ENTRYPOINT_NOT_FOUND as u64)),
        None => Ok(Outcome::Return(status::ORDINAL_NOT_FOUND as u64)),
    }
}

/// XexUnloadImage(module): drops a reference; the image stays mapped (no DLL_PROCESS_DETACH)
pub fn xex_unload_image(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    if handle != 0 && handle == call.kernel.modules.xam_handle {
        let count = &mut call.kernel.modules.xam_references;
        *count = count.saturating_sub(1);
        return Ok(Outcome::Return(status::SUCCESS as u64));
    }
    let Some(module) = call.kernel.modules.by_handle(handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    module.references = module.references.saturating_sub(1);
    let note = format!("XexUnloadImage: {} stays mapped", module.name);
    call.kernel.note_once(&note);
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// A C string of up to MODULE_NAME_LENGTH characters (empty for a null pointer)
fn read_name(call: &mut Call, at: u32) -> Result<String, Failure> {
    let mut name = String::new();
    if at == 0 {
        return Ok(name);
    }
    for offset in 0..MODULE_NAME_LENGTH {
        match call.memory.read_u8(at + offset)? {
            0 => break,
            byte => name.push(byte as char),
        }
    }
    Ok(name)
}

/// XexGetModuleSection(module, name, data*, size*). The eight-byte resource
/// name is local to the requested image, including dynamically loaded DLLs.
pub fn xex_get_module_section(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    const NAME_LENGTH: u32 = 8;
    let (name_at, data_out, size_out) = (
        call.argument_u32(1),
        call.argument_u32(2),
        call.argument_u32(3),
    );
    let mut name = String::new();
    for offset in 0..NAME_LENGTH {
        match call.memory.read_u8(name_at + offset)? {
            0 => break,
            byte => name.push(byte as char),
        }
    }
    let resources = match call.kernel.modules.by_handle(handle) {
        Some(module) => &module.resources,
        None => &call.image.resources,
    };
    let Some(resource) = resources.iter().find(|r| r.name == name) else {
        call.kernel.note_once(&format!(
            "XexGetModuleSection: no section {name:?} in module {handle:08X}"
        ));
        return Ok(Outcome::Return(status::NOT_FOUND as u64));
    };
    if data_out != 0 {
        call.memory.write_u32(data_out, resource.address)?;
    }
    if size_out != 0 {
        call.memory.write_u32(size_out, resource.size)?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// "XEX2", the header's magic
const XEX2_MAGIC: u32 = 0x5845_5832;
/// The optional header count and the first (key, value) pair
const XEX_HEADER_COUNT: u32 = 0x14;
const XEX_HEADER_ENTRIES: u32 = 0x18;
/// Optional headers read at most
const XEX_HEADER_LIMIT: u32 = 256;

/// RtlImageXexHeaderField(XEX header, key) (xkelib keXexInfo.h): the optional header `key` of
/// the header at the address: its value for keys whose low byte is 0 or 1 (the value is the
/// data), else the address of its data; 0 when the field or the header is not there
pub fn rtl_image_xex_header_field(call: &mut Call) -> Result<Outcome, Failure> {
    let (header, key) = (call.argument_u32(0), call.argument_u32(1));
    if header == 0 || call.memory.read_u32(header)? != XEX2_MAGIC {
        call.kernel.note_once(&format!(
            "RtlImageXexHeaderField({header:08X}, {key:08X}): no XEX header there, answered 0"
        ));
        return Ok(Outcome::Return(0));
    }
    let count = call
        .memory
        .read_u32(header + XEX_HEADER_COUNT)?
        .min(XEX_HEADER_LIMIT);
    for index in 0..count {
        let entry = header + XEX_HEADER_ENTRIES + 8 * index;
        if call.memory.read_u32(entry)? == key {
            let value = call.memory.read_u32(entry + 4)?;
            let answer = if key & 0xFF <= 1 {
                value
            } else {
                header + value
            };
            return Ok(Outcome::Return(answer as u64));
        }
    }
    Ok(Outcome::Return(0))
}
