//! The title loader's launch data: what a launching title passed to this one. Frey starts
//! titles directly, so there is none (the Win32 error ERROR_NOT_FOUND, as when a title is
//! started from the dashboard).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

/// ERROR_NOT_FOUND (Win32)
const ERROR_NOT_FOUND: u64 = 0x490;

/// XamLoaderGetLaunchDataSize(DWORD *size)
pub fn xam_loader_get_launch_data_size(call: &mut Call) -> Result<Outcome, Failure> {
    let size = call.argument_u32(0);
    if size != 0 {
        call.memory.write_u32(size, 0)?;
    }
    Ok(Outcome::Return(ERROR_NOT_FOUND))
}

/// XamLoaderGetLaunchData(buffer, size)
pub fn xam_loader_get_launch_data(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(ERROR_NOT_FOUND))
}
