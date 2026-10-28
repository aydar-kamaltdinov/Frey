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

/// XexGetModuleHandle(name, HANDLE*): looking up loaded modules at run time is not supported
/// yet, so every name is not found (titles fall back: Beyond Good & Evil HD asks for xam.xex
/// to find NetDll_XNetStartupEx and uses its own path without it, 82809884)
pub fn xex_get_module_handle(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(1);
    if out != 0 {
        call.memory.write_u32(out, 0)?;
    }
    call.kernel
        .note_once("XexGetModuleHandle: module lookups unsupported, reported not found");
    Ok(Outcome::Return(status::DLL_NOT_FOUND as u64))
}

/// XexGetModuleSection(module, name, data*, size*): a named resource of the title's own image
/// (XEX resource info), whatever module handle comes (only the title is loaded). Section names
/// are C strings of up to 8 characters.
pub fn xex_get_module_section(call: &mut Call) -> Result<Outcome, Failure> {
    const NAME_LENGTH: u32 = 8;
    let (name_at, data_out, size_out) = (call.argument_u32(1), call.argument_u32(2), call.argument_u32(3));
    let mut name = String::new();
    for offset in 0..NAME_LENGTH {
        match call.memory.read_u8(name_at + offset)? {
            0 => break,
            byte => name.push(byte as char),
        }
    }
    let Some(&(_, address, size)) = call.image.resources.iter().find(|(n, _, _)| *n == name) else {
        call.kernel.note_once(&format!("XexGetModuleSection: no section {name:?}"));
        return Ok(Outcome::Return(status::NOT_FOUND as u64));
    };
    if data_out != 0 {
        call.memory.write_u32(data_out, address)?;
    }
    if size_out != 0 {
        call.memory.write_u32(size_out, size)?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}
