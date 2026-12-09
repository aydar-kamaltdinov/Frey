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
const SYSTEM_VERSION: u32 = 0x202D_6A00;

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
/// in its place. The run stops; the host reads the request (`System::take_launch`) and starts
/// that executable from the same disc with the launch data set (`XamLoaderSetLaunchData`).
pub fn xam_loader_launch_title(call: &mut Call) -> Result<Outcome, Failure> {
    let (path, flags) = (call.argument_u32(0), call.argument_u32(1));
    let mut name = Vec::new();
    for offset in 0..MAX_PATH {
        match call.memory.read_u8(path + offset)? {
            0 => break,
            byte => name.push(byte),
        }
    }
    let name = String::from_utf8_lossy(&name).into_owned();
    call.kernel.launch_request = Some(name.clone());
    Err(Failure::TitleStopped(format!(
        "launch of another executable {name:?}, flags {flags:08X} (XamLoaderLaunchTitle)"
    )))
}

/// Longest path read (Win32 MAX_PATH)
const MAX_PATH: u32 = 260;
