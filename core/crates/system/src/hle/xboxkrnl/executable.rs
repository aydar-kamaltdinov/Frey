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
