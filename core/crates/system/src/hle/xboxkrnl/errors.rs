// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! RtlNtStatusToDosError: NTSTATUS → Win32 error code (Windows documentation, "Mapping NT
//! status error codes to Win32"). Only the codes this kernel returns are listed.

use super::super::{status, Call, Failure, Outcome};

/// Win32 error codes (winerror.h)
mod win32 {
    pub const SUCCESS: u32 = 0;
    pub const FILE_NOT_FOUND: u32 = 2;
    pub const PATH_NOT_FOUND: u32 = 3;
    pub const ACCESS_DENIED: u32 = 5;
    pub const INVALID_HANDLE: u32 = 6;
    pub const NOT_ENOUGH_MEMORY: u32 = 8;
    pub const WRITE_PROTECT: u32 = 19;
    pub const NO_MORE_FILES: u32 = 18;
    pub const HANDLE_EOF: u32 = 38;
    pub const NOT_SUPPORTED: u32 = 50;
    pub const INVALID_PARAMETER: u32 = 87;
    pub const INSUFFICIENT_BUFFER: u32 = 122;
    pub const MOD_NOT_FOUND: u32 = 126;
    pub const WAIT_TIMEOUT: u32 = 258;
    pub const DIRECTORY: u32 = 267;
    pub const MORE_DATA: u32 = 234;
    pub const IO_PENDING: u32 = 997;
    /// What Windows returns for an NTSTATUS without a mapping
    pub const MR_MID_NOT_FOUND: u32 = 317;
}

pub fn dos_error(code: u32) -> u32 {
    match code {
        status::SUCCESS => win32::SUCCESS,
        status::OBJECT_NAME_NOT_FOUND | status::NO_SUCH_FILE => win32::FILE_NOT_FOUND,
        status::OBJECT_PATH_NOT_FOUND => win32::PATH_NOT_FOUND,
        status::FILE_IS_A_DIRECTORY => win32::ACCESS_DENIED,
        status::INVALID_HANDLE => win32::INVALID_HANDLE,
        status::NO_MEMORY => win32::NOT_ENOUGH_MEMORY,
        status::MEDIA_WRITE_PROTECTED => win32::WRITE_PROTECT,
        status::END_OF_FILE => win32::HANDLE_EOF,
        status::NOT_IMPLEMENTED | status::INVALID_DEVICE_REQUEST => win32::NOT_SUPPORTED,
        status::INVALID_PARAMETER | status::INVALID_INFO_CLASS => win32::INVALID_PARAMETER,
        status::NO_MORE_FILES => win32::NO_MORE_FILES,
        status::DLL_NOT_FOUND => win32::MOD_NOT_FOUND,
        status::BUFFER_OVERFLOW => win32::MORE_DATA,
        status::TIMEOUT => win32::WAIT_TIMEOUT,
        status::NOT_A_DIRECTORY => win32::DIRECTORY,
        status::BUFFER_TOO_SMALL => win32::INSUFFICIENT_BUFFER,
        status::PENDING => win32::IO_PENDING,
        _ => win32::MR_MID_NOT_FOUND,
    }
}

/// Codes without a mapping are noted: Forza Horizon 2's movie player took STATUS_PENDING's
/// fallback 317 for a failed read and closed the movie
pub fn rtl_nt_status_to_dos_error(call: &mut Call) -> Result<Outcome, Failure> {
    let code = call.argument_u32(0);
    let error = dos_error(code);
    if error == win32::MR_MID_NOT_FOUND {
        call.kernel.note_once(&format!(
            "RtlNtStatusToDosError: {code:08X} has no mapping, 317"
        ));
    }
    Ok(Outcome::Return(error as u64))
}
