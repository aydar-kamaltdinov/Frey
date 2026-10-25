//! Questions about the running executable (XexCheckExecutablePrivilege, ...).

use super::super::{Call, Failure, Outcome};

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
