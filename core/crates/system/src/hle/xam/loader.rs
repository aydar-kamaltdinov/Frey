// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The title loader's launch data: what a launching title passed to the next one
//! (XamLoaderSetLaunchData). Frey starts titles directly, so a title finds none at first (the
//! Win32 error ERROR_NOT_FOUND, as when a title is started from the dashboard); what it sets
//! itself it reads back.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

/// ERROR_SUCCESS / ERROR_NOT_FOUND / ERROR_INSUFFICIENT_BUFFER (Win32)
const ERROR_SUCCESS: u64 = 0;
const ERROR_NOT_FOUND: u64 = 0x490;
const ERROR_INSUFFICIENT_BUFFER: u64 = 0x7A;
/// The most launch data kept: XAM's own limit is not documented here, so a larger request
/// stops the run instead of being cut
const LAUNCH_DATA_LIMIT: u32 = 0x1_0000;

/// XamLoaderSetLaunchData(data, size) → ERROR_SUCCESS; size 0 clears it
pub fn xam_loader_set_launch_data(call: &mut Call) -> Result<Outcome, Failure> {
    let (data, size) = (call.argument_u32(0), call.argument_u32(1));
    if size > LAUNCH_DATA_LIMIT {
        return Err(Failure::TitleStopped(format!(
            "XamLoaderSetLaunchData: {size} bytes, more than the {LAUNCH_DATA_LIMIT} handled"
        )));
    }
    call.kernel.launch_data = match size {
        0 => None,
        _ => {
            let mut bytes = vec![0; size as usize];
            call.memory.read(data, &mut bytes)?;
            Some(bytes)
        }
    };
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamLoaderGetLaunchDataSize(DWORD *size)
pub fn xam_loader_get_launch_data_size(call: &mut Call) -> Result<Outcome, Failure> {
    let size = call.argument_u32(0);
    let length = call
        .kernel
        .launch_data
        .as_ref()
        .map(|data| data.len() as u32);
    if size != 0 {
        call.memory.write_u32(size, length.unwrap_or(0))?;
    }
    Ok(Outcome::Return(
        length.map_or(ERROR_NOT_FOUND, |_| ERROR_SUCCESS),
    ))
}

/// XamLoaderGetLaunchData(buffer, size)
pub fn xam_loader_get_launch_data(call: &mut Call) -> Result<Outcome, Failure> {
    let (buffer, size) = (call.argument_u32(0), call.argument_u32(1));
    let Some(data) = call.kernel.launch_data.clone() else {
        return Ok(Outcome::Return(ERROR_NOT_FOUND));
    };
    if (size as usize) < data.len() {
        return Ok(Outcome::Return(ERROR_INSUFFICIENT_BUFFER));
    }
    call.memory.write_bytes(buffer, &data)?;
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// The system version reported (major 4 bits, minor 4, build 16, fix 8): the version of the
/// libraries the title links against (its import records, 2.0.11626.0), so the title finds a
/// system at least as new as itself
pub(crate) const SYSTEM_VERSION: u32 = 0x202D_6A00;

/// XamGetSystemVersion() → the system version
pub fn xam_get_system_version(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(SYSTEM_VERSION as u64))
}

/// XamLoaderTerminateTitle(): back to the dashboard; the run stops with it
pub fn xam_loader_terminate_title(_call: &mut Call) -> Result<Outcome, Failure> {
    Err(Failure::TitleStopped(
        "back to the dashboard (XamLoaderTerminateTitle)".into(),
    ))
}

/// XamLoaderLaunchTitle(path, flags) (xkelib _xamext.h): the title starts another executable
/// in its place, or returns to the dashboard when `path` is null or empty
/// (`XLAUNCH_KEYWORD_DEFAULT_APP`, used by Red Dead Redemption's Quitf/XLaunchNewImage at
/// 82842450 -> 82C642A8).
pub fn xam_loader_launch_title(call: &mut Call) -> Result<Outcome, Failure> {
    let (path, flags) = (call.argument_u32(0), call.argument_u32(1));
    let mut name = Vec::new();
    if path != 0 {
        for offset in 0..MAX_PATH {
            match call.memory.read_u8(path + offset)? {
                0 => break,
                byte => name.push(byte),
            }
        }
    }
    let name = String::from_utf8_lossy(&name).into_owned();
    if name.is_empty() {
        call.kernel.launch_request = None;
        return Err(Failure::TitleStopped(format!(
            "back to the dashboard, flags {flags:08X} (XamLoaderLaunchTitle)"
        )));
    }
    call.kernel.launch_request = Some(name.clone());
    Err(Failure::TitleStopped(format!(
        "launch of another executable {name:?}, flags {flags:08X} (XamLoaderLaunchTitle)"
    )))
}

/// Win32 ERROR_CANCELLED: single-disc sessions decline runtime disc swaps cleanly
const ERROR_CANCELLED: u64 = 0x4C7;

/// XamSwapDisc(disc_number, completion_event, error_strings) (Red Dead Redemption 82C48910):
/// single-disc runs cannot swap media in place, so ERROR_CANCELLED lets the caller take its
/// cancellation branch instead of blocking on the completion event.
pub fn xam_swap_disc(call: &mut Call) -> Result<Outcome, Failure> {
    let disc = call.argument_u32(0);
    call.kernel.log.push(format!(
        "XamSwapDisc: disc {disc} requested, answered ERROR_CANCELLED"
    ));
    Ok(Outcome::Return(ERROR_CANCELLED))
}

/// Longest path read (Win32 MAX_PATH)
const MAX_PATH: u32 = 260;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Kernel;
    use crate::memory::GuestMemory;
    use frey_cpu::state::ThreadState;

    #[test]
    fn empty_or_null_launch_title_returns_to_dashboard_without_launch_request() {
        let mut memory = GuestMemory::new();
        memory.map(0x4000_0000, 0x1000).unwrap();
        memory.write_u8(0x4000_0100, 0).unwrap();
        for path in [0u32, 0x4000_0100] {
            let mut state = ThreadState::default();
            state.gpr[3] = path.into();
            state.gpr[4] = 0;
            let (mut data, mut kernel, image) =
                (Default::default(), Kernel::default(), Default::default());
            kernel.launch_request = Some("stale.xex".into());
            let result = xam_loader_launch_title(&mut Call {
                state: &mut state,
                memory: &mut memory,
                data: &mut data,
                kernel: &mut kernel,
                image: &image,
            });
            assert!(matches!(result, Err(Failure::TitleStopped(_))));
            assert_eq!(kernel.launch_request, None);
        }
    }
}
