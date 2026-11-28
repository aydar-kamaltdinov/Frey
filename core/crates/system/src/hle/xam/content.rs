// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Content (saves, downloads) of xam.xex. Packages a title creates live in memory for the run
//! (`kernel::content`); enumerations are still empty, so at boot titles take the "no save"
//! path. XContentCreateEnumerator arguments (NFS 825B5910):
//! user, device id, content type, flags, item count, buffer size*, HANDLE* (XDK public docs).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use super::overlapped::{complete_overlapped, ERROR_IO_PENDING};

const ERROR_SUCCESS: u64 = 0;
const ERROR_NO_MORE_FILES: u64 = 0x12;
/// sizeof(XCONTENT_DATA): device id, content type, display name WCHAR[128], file name CHAR[42]
const CONTENT_DATA_SIZE: u32 = 0x134;
/// Bytes of the object an enumeration handle names (no state: every enumeration is empty)
const ENUMERATOR_OBJECT_SIZE: u32 = 16;
/// Win32 ERROR_INVALID_HANDLE
const ERROR_INVALID_HANDLE: u64 = 6;

/// XamContentCreateEnumerator(user, device, type, flags, items, PDWORD buffer size, PHANDLE)
pub fn xam_content_create_enumerator(call: &mut Call) -> Result<Outcome, Failure> {
    let items = call.argument_u32(4);
    let size_out = call.argument_u32(5);
    let handle_out = call.argument_u32(6);
    if size_out != 0 {
        call.memory.write_u32(size_out, items * CONTENT_DATA_SIZE)?;
    }
    let object = call.data.allocate(call.memory, ENUMERATOR_OBJECT_SIZE)?;
    let handle = call.kernel.handles.insert(object);
    call.memory.write_u32(handle_out, handle)?;
    const NOTE: &str = "content: no saves or downloads stored (enumerations are empty)";
    call.kernel
        .note_once_keyed(crate::kernel::NOTE_CONTENT, || NOTE.to_string());
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XACHIEVEMENT_DETAILS (XDK, assumed): id, label, description, unachieved text, image id,
/// gamerscore, unlock time (8 bytes), flags
const ACHIEVEMENT_DETAILS_SIZE: u32 = 0x24;

/// XamUserCreateAchievementEnumerator(title id, user index, XUID, detail flags, first index,
/// items, DWORD* buffer size, HANDLE*): an empty enumeration, as content's (no achievement
/// data here). Fable II creates one after the character choice (82CBC430)
pub fn xam_user_create_achievement_enumerator(call: &mut Call) -> Result<Outcome, Failure> {
    let items = call.argument_u32(5);
    let size_out = call.argument_u32(6);
    let handle_out = call.argument_u32(7);
    if size_out != 0 {
        call.memory
            .write_u32(size_out, items * ACHIEVEMENT_DETAILS_SIZE)?;
    }
    let object = call.data.allocate(call.memory, ENUMERATOR_OBJECT_SIZE)?;
    let handle = call.kernel.handles.insert(object);
    call.memory.write_u32(handle_out, handle)?;
    call.kernel
        .note_once("achievements: none stored (enumerations are empty)");
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamEnumerate(HANDLE, flags, buffer, size, PDWORD items returned, XOVERLAPPED*)
pub fn xam_enumerate(call: &mut Call) -> Result<Outcome, Failure> {
    let returned = call.argument_u32(4);
    let overlapped = call.argument_u32(5);
    if returned != 0 {
        call.memory.write_u32(returned, 0)?;
    }
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_NO_MORE_FILES as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_NO_MORE_FILES))
}

/// The storage device every content request goes to (one hard drive)
pub const HARD_DRIVE_DEVICE: u32 = 1;

/// XamShowDeviceSelectorUI(user, content type, flags, bytes requested, XCONTENTDEVICEID*,
/// XOVERLAPPED*) (NFS 825B5D1C): no UI; the hard drive is chosen at once.
pub fn xam_show_device_selector_ui(call: &mut Call) -> Result<Outcome, Failure> {
    let device_out = call.argument_u32(4);
    let overlapped = call.argument_u32(5);
    call.memory.write_u32(device_out, HARD_DRIVE_DEVICE)?;
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_SUCCESS as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

const ERROR_DEVICE_NOT_CONNECTED: u64 = 0x48F;

/// The name the console gives its hard drive (shown by titles in save messages)
const HARD_DRIVE_NAME: &str = "Hard Drive";

/// XamContentGetDeviceName(device id, WCHAR* name, length in characters) → ERROR_SUCCESS;
/// the name in UTF-16 (big-endian, as guest WCHARs), cut to fit with its terminator. NFS MW
/// asks for it when a new profile is saved (caller 825B... with length 28).
pub fn xam_content_get_device_name(call: &mut Call) -> Result<Outcome, Failure> {
    let (device, buffer, length) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    if device != HARD_DRIVE_DEVICE {
        return Ok(Outcome::Return(ERROR_DEVICE_NOT_CONNECTED));
    }
    if buffer != 0 && length != 0 {
        let units: Vec<u16> = HARD_DRIVE_NAME
            .encode_utf16()
            .take(length as usize - 1)
            .collect();
        for (index, unit) in units.iter().chain(std::iter::once(&0)).enumerate() {
            call.memory.write_u16(buffer + 2 * index as u32, *unit)?;
        }
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// Size and free space the hard drive reports: enough for profiles and saves
const HARD_DRIVE_BYTES: u64 = 2 << 30;
const HARD_DRIVE_FREE_BYTES: u64 = 3 << 29;
/// Device type of the hard drive in XamContentGetDeviceData
const DEVICE_TYPE_HARD_DRIVE: u32 = 1;

/// XamContentGetDeviceData(device id, data*) → ERROR_SUCCESS: +0 device id, +4 type, +8 size
/// (u64), +16 free bytes (u64; NFS MW 825BB7D8 compares it in 4 KB blocks with a save's
/// size), +24 name (UTF-16).
pub fn xam_content_get_device_data(call: &mut Call) -> Result<Outcome, Failure> {
    let (device, data) = (call.argument_u32(0), call.argument_u32(1));
    if device != HARD_DRIVE_DEVICE {
        return Ok(Outcome::Return(ERROR_DEVICE_NOT_CONNECTED));
    }
    if data != 0 {
        call.memory.write_u32(data, device)?;
        call.memory.write_u32(data + 4, DEVICE_TYPE_HARD_DRIVE)?;
        call.memory.write_u64(data + 8, HARD_DRIVE_BYTES)?;
        call.memory.write_u64(data + 16, HARD_DRIVE_FREE_BYTES)?;
        for (index, unit) in HARD_DRIVE_NAME
            .encode_utf16()
            .chain(std::iter::once(0))
            .enumerate()
        {
            call.memory.write_u16(data + 24 + 2 * index as u32, unit)?;
        }
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XCONTENT_DATA fields: content type, file name CHAR[42]
const CONTENT_DATA_TYPE: u32 = 0x4;
const CONTENT_DATA_FILE_NAME: u32 = 0x108;
const CONTENT_FILE_NAME_LENGTH: usize = 42;
/// Longest root name read (`save`)
const ROOT_NAME_LIMIT: usize = 64;
/// XamContentCreate creation dispositions (flags & 0xF) and its dispositions out
const CREATE_NEW: u32 = 1;
const CREATE_ALWAYS: u32 = 2;
const OPEN_EXISTING: u32 = 3;
const TRUNCATE_EXISTING: u32 = 5;
const CREATION_MASK: u32 = 0xF;
const DISPOSITION_CREATED: u32 = 1;
const DISPOSITION_OPENED: u32 = 2;
const ERROR_FILE_NOT_FOUND: u64 = 2;
const ERROR_ALREADY_EXISTS: u64 = 0xB7;

fn root_name(call: &mut Call, address: u32) -> Result<String, Failure> {
    let bytes = call.memory.read_c_string(address, ROOT_NAME_LIMIT)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// XamContentCreate(user, root name, XCONTENT_DATA*, flags, DWORD* disposition, DWORD*
/// license, XOVERLAPPED*) (NFS MW 825B4B04, saving a new profile): creates or opens the
/// package named by the content data and mounts it at `<root name>:`.
pub fn xam_content_create(call: &mut Call) -> Result<Outcome, Failure> {
    let overlapped = call.argument_u32(6);
    content_create(call, overlapped)
}

/// XamContentCreateEx(user, root name, XCONTENT_DATA*, flags, DWORD* disposition, DWORD*
/// license, cache size, content size, XOVERLAPPED* [stack]) (Gears of War 82611838): as
/// XamContentCreate; the sizes only reserve space, which the host does not need.
pub fn xam_content_create_ex(call: &mut Call) -> Result<Outcome, Failure> {
    let overlapped = call.stack_argument(8)?;
    content_create(call, overlapped)
}

/// Both creates: the arguments they share, then the XOVERLAPPED* each finds in its place
fn content_create(call: &mut Call, overlapped: u32) -> Result<Outcome, Failure> {
    let name_address = call.argument_u32(1);
    let data = call.argument_u32(2);
    let flags = call.argument_u32(3);
    let disposition_out = call.argument_u32(4);
    let license_out = call.argument_u32(5);
    let root = root_name(call, name_address)?;
    let content_type = call.memory.read_u32(data + CONTENT_DATA_TYPE)?;
    let file_name = call
        .memory
        .read_c_string(data + CONTENT_DATA_FILE_NAME, CONTENT_FILE_NAME_LENGTH)?;
    let file_name = String::from_utf8_lossy(&file_name).into_owned();
    let content = &mut call.kernel.files.content;
    let existing = content.package(content_type, &file_name);
    let creation = flags & CREATION_MASK;
    let outcome = match (creation, existing) {
        (CREATE_NEW, Some(_)) => Err(ERROR_ALREADY_EXISTS),
        (OPEN_EXISTING | TRUNCATE_EXISTING, None) => Err(ERROR_FILE_NOT_FOUND),
        (CREATE_ALWAYS | TRUNCATE_EXISTING, Some(_)) | (_, None) => Ok((
            content.create(content_type, &file_name),
            DISPOSITION_CREATED,
        )),
        (_, Some(package)) => Ok((package, DISPOSITION_OPENED)),
    };
    let result = match outcome {
        Ok((package, disposition)) => {
            content.mount(&root, package);
            if disposition_out != 0 {
                call.memory.write_u32(disposition_out, disposition)?;
            }
            if license_out != 0 {
                call.memory.write_u32(license_out, 0)?;
            }
            ERROR_SUCCESS
        }
        Err(error) => error,
    };
    call.kernel.files.log.push(format!(
        "content create {root:?} type {content_type:08X} {file_name:?} flags {flags:#x} -> {result:#x}"
    ));
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(result))
}

/// XamContentClose(root name, XOVERLAPPED*): unmounts the package (its files stay).
pub fn xam_content_close(call: &mut Call) -> Result<Outcome, Failure> {
    let name_address = call.argument_u32(0);
    let overlapped = call.argument_u32(1);
    let root = root_name(call, name_address)?;
    let result = if call.kernel.files.content.unmount(&root) {
        ERROR_SUCCESS
    } else {
        ERROR_FILE_NOT_FOUND
    };
    call.kernel
        .files
        .log
        .push(format!("content close {root:?} -> {result:#x}"));
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(result))
}

/// XamContentOpenFile(user, root, path, flags, ...): mounts the package (STFS) in the file at
/// `path` at `root`, read-only. Forza Horizon 2's SpeechFacade opens its Kinect speech data so,
/// first from a title update (none installed: not found), then from the disc
/// (`GAME:\\nuisp1033`, 890A5EF4)
pub fn xam_content_open_file(call: &mut Call) -> Result<Outcome, Failure> {
    let (root, path) = (
        read_text(call, call.argument_u32(1))?,
        read_text(call, call.argument_u32(2))?,
    );
    let Some(volume) = open_package_file(call, &path) else {
        call.kernel
            .log
            .push(format!("XamContentOpenFile: {path:?} not found"));
        return Ok(Outcome::Return(ERROR_FILE_NOT_FOUND));
    };
    call.kernel
        .log
        .push(format!("XamContentOpenFile: {path:?} mounted at {root}:"));
    call.kernel
        .files
        .content
        .read_only
        .insert(crate::kernel::content::mount_key(&root), volume);
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// The STFS package in the guest file at `path`, opened
fn open_package_file(
    call: &mut Call,
    path: &str,
) -> Option<std::sync::Arc<dyn frey_formats::volume::Volume>> {
    use frey_formats::xcontent::{VolumeDescriptor, XContentHeader};
    let resolved = call.kernel.files.resolve(path)?;
    let Some((crate::kernel::files::Node::File(storage), _)) =
        crate::kernel::files::FileSystem::open_node(&resolved)
    else {
        return None;
    };
    let header = XContentHeader::read(storage.as_ref()).ok()?;
    let VolumeDescriptor::Stfs(descriptor) = header.descriptor else {
        return None;
    };
    let volume =
        frey_formats::volume::stfs::StfsVolume::open(storage, header.header_size, descriptor)
            .ok()?;
    Some(std::sync::Arc::new(volume))
}

/// A C string of up to 260 characters
fn read_text(call: &mut Call, at: u32) -> Result<String, Failure> {
    let mut text = String::new();
    for offset in 0..0x104 {
        match call.memory.read_u8(at + offset)? {
            0 => break,
            byte => text.push(byte as char),
        }
    }
    Ok(text)
}

/// XamContentFlush(root, XOVERLAPPED*): packages live in memory, written as titles go, so
/// nothing waits
pub fn xam_content_flush(call: &mut Call) -> Result<Outcome, Failure> {
    let overlapped = call.argument_u32(1);
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_SUCCESS as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// Win32 ERROR_NOT_LOGGED_ON
const ERROR_NOT_LOGGED_ON: u64 = 0x4DF;

/// XamContentGetCreator(user, XCONTENT_DATA*, BOOL* is creator, XUID* creator, XOVERLAPPED*):
/// every package is made in this run by a signed-in profile, so the asking user is its creator
/// (Forza Horizon 2 checks its save this way, 82DEB8B8)
pub fn xam_content_get_creator(call: &mut Call) -> Result<Outcome, Failure> {
    let (user, is_creator, creator) = (
        call.argument_u32(0),
        call.argument_u32(2),
        call.argument_u32(3),
    );
    let overlapped = call.argument_u32(4);
    let Some(profile) = call.kernel.profiles.user(user).cloned() else {
        return Ok(Outcome::Return(ERROR_NOT_LOGGED_ON));
    };
    if is_creator != 0 {
        call.memory.write_u32(is_creator, 1)?;
    }
    if creator != 0 {
        call.memory.write_u64(creator, profile.xuid)?;
    }
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_SUCCESS as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamContentGetDeviceState(device id, XOVERLAPPED*) → ERROR_SUCCESS when it is present
pub fn xam_content_get_device_state(call: &mut Call) -> Result<Outcome, Failure> {
    let device = call.argument_u32(0);
    let overlapped = call.argument_u32(1);
    let result = if device == HARD_DRIVE_DEVICE {
        ERROR_SUCCESS
    } else {
        ERROR_DEVICE_NOT_CONNECTED
    };
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(result))
}

/// The license mask reported: none (a trial). Beyond Good & Evil HD (820B004C) takes exactly 1
/// as the full game; the device reference (a black box) runs it as a trial, so the menus match.
const LICENSE_MASK: u32 = 0;

/// XamContentGetLicenseMask(mask*, XOVERLAPPED*) → ERROR_SUCCESS with the title's license bits
pub fn xam_content_get_license_mask(call: &mut Call) -> Result<Outcome, Failure> {
    let mask = call.argument_u32(0);
    let overlapped = call.argument_u32(1);
    // Debugging (env FREY_LICENSE_MASK=<hex>): another mask, to see what a title does with it
    let value = std::env::var("FREY_LICENSE_MASK")
        .ok()
        .and_then(|text| u32::from_str_radix(text.trim_start_matches("0x"), 16).ok())
        .unwrap_or(LICENSE_MASK);
    call.memory.write_u32(mask, value)?;
    call.kernel
        .note_once("XamContentGetLicenseMask: reported no license (a trial)");
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_SUCCESS as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamCreateEnumeratorHandle(user, app id, open message, close message, private size, items,
/// flags, HANDLE*): an enumerator a title's library fills itself (Beyond Good & Evil HD,
/// 82809ADC); its private block (`private size` bytes) follows the object. Enumerations of it
/// are empty, like every enumeration here.
pub fn xam_create_enumerator_handle(call: &mut Call) -> Result<Outcome, Failure> {
    let private_size = call.argument_u32(4);
    let handle_out = call.argument_u32(7);
    let object = call
        .data
        .allocate(call.memory, ENUMERATOR_OBJECT_SIZE + private_size)?;
    let handle = call.kernel.handles.insert(object);
    call.memory.write_u32(handle_out, handle)?;
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamGetPrivateEnumStructureFromHandle(handle, PVOID*) → the private block's address
pub fn xam_get_private_enum_structure_from_handle(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let out = call.argument_u32(1);
    let Some(object) = call.kernel.handles.object(handle) else {
        return Ok(Outcome::Return(ERROR_INVALID_HANDLE));
    };
    call.memory
        .write_u32(out, object + ENUMERATOR_OBJECT_SIZE)?;
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamContentDelete(user, XCONTENT_DATA*, XOVERLAPPED*) → ERROR_SUCCESS, or
/// ERROR_FILE_NOT_FOUND when no such package exists
pub fn xam_content_delete(call: &mut Call) -> Result<Outcome, Failure> {
    let data = call.argument_u32(1);
    let overlapped = call.argument_u32(2);
    let content_type = call.memory.read_u32(data + CONTENT_DATA_TYPE)?;
    let file_name = call
        .memory
        .read_c_string(data + CONTENT_DATA_FILE_NAME, CONTENT_FILE_NAME_LENGTH)?;
    let file_name = String::from_utf8_lossy(&file_name).into_owned();
    let result = if call.kernel.files.content.delete(content_type, &file_name) {
        ERROR_SUCCESS
    } else {
        ERROR_FILE_NOT_FOUND
    };
    call.kernel.files.log.push(format!(
        "content delete type {content_type:08X} {file_name:?} -> {result:#x}"
    ));
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(result))
}
