// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Kernel objects and devices a title touches through the I/O manager: symbolic links, object
//! references, device objects, share access, STFS devices. Only symbolic links do something
//! here (aliases in `kernel::files`); there are no driver devices or STFS packages to create,
//! so those calls fail plainly and are noted.

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};

/// STATUS_UNSUCCESSFUL
const UNSUCCESSFUL: u32 = 0xC000_0001;
/// Longest STRING read
const NAME_LIMIT: u16 = 260;

/// An ANSI STRING (Length, MaximumLength, Buffer) as text
fn ansi_string(call: &mut Call, string: u32) -> Result<String, Failure> {
    let length = call.memory.read_u16(string)?.min(NAME_LIMIT);
    let buffer = call.memory.read_u32(string + 4)?;
    let mut bytes = Vec::with_capacity(length as usize);
    for offset in 0..length as u32 {
        bytes.push(call.memory.read_u8(buffer + offset)?);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// ObCreateSymbolicLink(PSTRING link, PSTRING device) (Free60 kernel exports, xkelib): the
/// link becomes an alias of the device path
pub fn ob_create_symbolic_link(call: &mut Call) -> Result<Outcome, Failure> {
    let (link, device) = (call.argument_u32(0), call.argument_u32(1));
    let (link, device) = (ansi_string(call, link)?, ansi_string(call, device)?);
    call.kernel.files.add_link(&link, &device);
    call.kernel
        .log
        .push(format!("symbolic link {link:?} -> {device:?}"));
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// ObDeleteSymbolicLink(PSTRING link)
pub fn ob_delete_symbolic_link(call: &mut Call) -> Result<Outcome, Failure> {
    let link = call.argument_u32(0);
    let link = ansi_string(call, link)?;
    call.kernel.files.remove_link(&link);
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// ObReferenceObject(object): objects are not reference counted here
pub fn ob_reference_object(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// ObIsTitleObject(object) → TRUE: every object here is the title's
pub fn ob_is_title_object(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(1))
}

/// IoCreateDevice(driver, extension size, PSTRING name, type, characteristics, DEVICE_OBJECT*
/// out) (xkelib, no Exclusive argument): no driver devices → STATUS_UNSUCCESSFUL, noted
pub fn io_create_device(call: &mut Call) -> Result<Outcome, Failure> {
    let name = call.argument_u32(2);
    let name = if name != 0 {
        ansi_string(call, name)?
    } else {
        String::new()
    };
    call.kernel.note_once(&format!(
        "IoCreateDevice {name:?}: no driver devices, STATUS_UNSUCCESSFUL"
    ));
    let out = call.argument_u32(5);
    if out != 0 {
        call.memory.write_u32(out, 0)?;
    }
    Ok(Outcome::Return(UNSUCCESSFUL as u64))
}

/// IoDeleteDevice(device) / IoCompleteRequest(IRP, boost) / IoSetShareAccess /
/// IoRemoveShareAccess: nothing to undo or complete (no device was made)
pub fn io_nothing(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// IoCheckShareAccess(access, share, file, SHARE_ACCESS*, update) → STATUS_SUCCESS: files
/// are not locked against each other here
pub fn io_check_share_access(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// IoInvalidDeviceRequest(device, IRP): the standard dispatch routine for requests a driver
/// does not take → STATUS_INVALID_DEVICE_REQUEST (no IRP exists here to complete)
pub fn io_invalid_device_request(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(status::INVALID_DEVICE_REQUEST as u64))
}

/// StfsCreateDevice / StfsControlDevice: STFS package devices (the content packages are
/// mounted by XamContentCreate instead) → STATUS_UNSUCCESSFUL, noted
pub fn stfs_device(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("StfsCreateDevice/StfsControlDevice: no STFS devices, STATUS_UNSUCCESSFUL");
    Ok(Outcome::Return(UNSUCCESSFUL as u64))
}

/// IoDismountVolume(device) / IoDismountVolumeByFileHandle(handle): volumes are backed directly
/// by host storage or in-memory content packages with no cached volume state to dismount
pub fn io_dismount_volume(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("IoDismountVolume: accepted, no guest volume state to dismount");
    Ok(Outcome::Return(status::SUCCESS as u64))
}
