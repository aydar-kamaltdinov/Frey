// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Content (saves, downloads) of xam.xex. Packages belong to the profile signed in at the
//! user index a call names (`kernel::content`, kept on the host when there is storage);
//! content enumerations list them. XContentCreateEnumerator arguments (NFS 825B5910):
//! user, device id, content type, flags, item count, buffer size*, HANDLE* (XDK public docs).
//! The title's DLC (`kernel::dlc`) is listed with every user's packages and opened read-only.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use super::overlapped::{complete_overlapped, ERROR_IO_PENDING};
use crate::kernel::dlc::CONTENT_TYPE_MARKETPLACE;

const ERROR_SUCCESS: u64 = 0;
const ERROR_NO_MORE_FILES: u64 = 0x12;
/// sizeof(XCONTENT_DATA): device id, content type, display name WCHAR[128], file name CHAR[42]
const CONTENT_DATA_SIZE: u32 = 0x134;
/// Bytes of the object an enumeration handle names (its items are kept by the kernel, by the
/// object's address: `Content::enumerations`)
const ENUMERATOR_OBJECT_SIZE: u32 = 16;
/// XCONTENT_DATA: device id 0, content type 4, display name WCHAR[128] 8, file name 0x108
const CONTENT_DATA_DISPLAY_NAME: u32 = 0x8;
const DISPLAY_NAME_LENGTH: u32 = 128;

/// The owner of the packages `user` reaches: the XUID signed in there, 0 for nobody
fn owner(call: &Call, user: u32) -> u64 {
    call.kernel
        .profiles
        .user(user)
        .map_or(0, |profile| profile.xuid)
}

/// Moves failures of the host storage into the kernel's log
fn log_content_problems(call: &mut Call) {
    let problems = call.kernel.files.content.take_problems();
    call.kernel.log.extend(problems);
}
/// Win32 ERROR_INVALID_HANDLE
const ERROR_INVALID_HANDLE: u64 = 6;

/// XamContentCreateEnumerator(user, device, type, flags, items, PDWORD buffer size, PHANDLE):
/// an enumeration of the packages of `type` (0: every type) the user's profile owns on the
/// hard drive (the only device; device 0 means any)
pub fn xam_content_create_enumerator(call: &mut Call) -> Result<Outcome, Failure> {
    let user = call.argument_u32(0);
    let device = call.argument_u32(1);
    let content_type = call.argument_u32(2);
    let items = call.argument_u32(4);
    let size_out = call.argument_u32(5);
    let handle_out = call.argument_u32(6);
    if size_out != 0 {
        call.memory.write_u32(size_out, items * CONTENT_DATA_SIZE)?;
    }
    let object = call.data.allocate(call.memory, ENUMERATOR_OBJECT_SIZE)?;
    let handle = call.kernel.handles.insert(object);
    call.memory.write_u32(handle_out, handle)?;
    let owner = owner(call, user);
    let listed = if device == 0 || device == HARD_DRIVE_DEVICE {
        call.kernel.files.content.list(owner, content_type)
    } else {
        Vec::new()
    };
    call.kernel.files.log.push(format!(
        "content enumerate user {user} type {content_type:08X}: {} packages",
        listed.len()
    ));
    call.kernel
        .files
        .content
        .enumerations
        .insert(object, (listed, items.max(1)));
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

/// Upper-bound row budget reported for an empty XamUserCreateStatsEnumerator buffer
const STATS_ROW_BUDGET: u32 = 0x100;

/// XamUserCreateStatsEnumerator(title id, kind, pivot, rows, spec count, specs*,
/// DWORD* buffer size, HANDLE*) (Red Dead Redemption 82C63CE4, Shadow of Mordor 82646A04):
/// offline profiles hold no Live leaderboard rows, so an empty enumeration handle is returned.
pub fn xam_user_create_stats_enumerator(call: &mut Call) -> Result<Outcome, Failure> {
    let rows = call.argument_u32(3).max(1);
    let size_out = call.argument_u32(6);
    let handle_out = call.argument_u32(7);
    if size_out != 0 {
        call.memory.write_u32(size_out, rows * STATS_ROW_BUDGET)?;
    }
    let object = call.data.allocate(call.memory, ENUMERATOR_OBJECT_SIZE)?;
    let handle = call.kernel.handles.insert(object);
    if handle_out != 0 {
        call.memory.write_u32(handle_out, handle)?;
    }
    call.kernel
        .note_once("stats: none stored (enumerations are empty)");
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamEnumerate(HANDLE, flags, buffer, size, PDWORD items returned, XOVERLAPPED*): the next
/// items of a content enumeration as XCONTENT_DATA, as many as the enumeration's item count
/// and the buffer allow; ERROR_NO_MORE_FILES once none is left (other enumerations are empty)
pub fn xam_enumerate(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let buffer = call.argument_u32(2);
    let size = call.argument_u32(3);
    let returned = call.argument_u32(4);
    let overlapped = call.argument_u32(5);
    let batch = call
        .kernel
        .handles
        .object(handle)
        .and_then(|object| call.kernel.files.content.enumerations.get_mut(&object))
        .map(|(items, per_call)| {
            let fit = (size / CONTENT_DATA_SIZE).min(*per_call) as usize;
            let count = fit.min(items.len());
            items.drain(..count).collect::<Vec<_>>()
        })
        .unwrap_or_default();
    for (index, (content_type, file_name, display_name)) in batch.iter().enumerate() {
        let at = buffer + CONTENT_DATA_SIZE * index as u32;
        call.memory
            .write_bytes(at, &[0; CONTENT_DATA_SIZE as usize])?;
        call.memory.write_u32(at, HARD_DRIVE_DEVICE)?;
        call.memory
            .write_u32(at + CONTENT_DATA_TYPE, *content_type)?;
        for (unit_index, unit) in display_name
            .iter()
            .take(DISPLAY_NAME_LENGTH as usize - 1)
            .enumerate()
        {
            call.memory.write_u16(
                at + CONTENT_DATA_DISPLAY_NAME + 2 * unit_index as u32,
                *unit,
            )?;
        }
        // All 42 bytes when the name fills them (console DLC names do): no terminator then,
        // as XCONTENT_DATA has none to spare; the padding after it is zero
        let name: Vec<u8> = file_name.bytes().take(CONTENT_FILE_NAME_LENGTH).collect();
        call.memory
            .write_bytes(at + CONTENT_DATA_FILE_NAME, &name)?;
    }
    let count = batch.len() as u32;
    if returned != 0 {
        call.memory.write_u32(returned, count)?;
    }
    let result = if count == 0 {
        ERROR_NO_MORE_FILES
    } else {
        ERROR_SUCCESS
    };
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result as u32, count)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(result))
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
/// XCONTENT_DATA_INTERNAL: XCONTENT_DATA's fields at their places, then the owner's XUID
/// (and the title id at +0x140), as NHL Legacy fills it (836FB434)
const CONTENT_DATA_INTERNAL_XUID: u32 = 0x138;
/// Longest root name read (`save`)
const ROOT_NAME_LIMIT: usize = 64;
/// XamContentCreate creation dispositions (flags & 0xF) and its dispositions out
const CREATE_NEW: u32 = 1;
const CREATE_ALWAYS: u32 = 2;
const OPEN_EXISTING: u32 = 3;
const OPEN_ALWAYS: u32 = 4;
const TRUNCATE_EXISTING: u32 = 5;
const CREATION_MASK: u32 = 0xF;
const DISPOSITION_CREATED: u32 = 1;
const DISPOSITION_OPENED: u32 = 2;
const ERROR_FILE_NOT_FOUND: u64 = 2;
const ERROR_ALREADY_EXISTS: u64 = 0xB7;
/// Win32 ERROR_ACCESS_DENIED: a DLC package cannot be created or emptied
const ERROR_ACCESS_DENIED: u64 = 5;

/// The display name of an XCONTENT_DATA (UTF-16 units up to the terminator)
fn read_display_name(call: &mut Call, data: u32) -> Result<Vec<u16>, Failure> {
    let mut units = Vec::new();
    for index in 0..DISPLAY_NAME_LENGTH {
        match call
            .memory
            .read_u16(data + CONTENT_DATA_DISPLAY_NAME + 2 * index)?
        {
            0 => break,
            unit => units.push(unit),
        }
    }
    Ok(units)
}

fn root_name(call: &mut Call, address: u32) -> Result<String, Failure> {
    let bytes = call.memory.read_c_string(address, ROOT_NAME_LIMIT)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// XamContentCreate(user, root name, XCONTENT_DATA*, flags, DWORD* disposition, DWORD*
/// license, XOVERLAPPED*) (NFS MW 825B4B04, saving a new profile): creates or opens the
/// package named by the content data and mounts it at `<root name>:`.
pub fn xam_content_create(call: &mut Call) -> Result<Outcome, Failure> {
    let overlapped = call.argument_u32(6);
    user_content_create(call, overlapped)
}

/// XamContentCreateEx(user, root name, XCONTENT_DATA*, flags, DWORD* disposition, DWORD*
/// license, cache size, content size, XOVERLAPPED* [stack]) (Gears of War 82611838): as
/// XamContentCreate; the sizes only reserve space, which the host does not need.
pub fn xam_content_create_ex(call: &mut Call) -> Result<Outcome, Failure> {
    let overlapped = call.stack_argument(8)?;
    user_content_create(call, overlapped)
}

/// XamContentCreateInternal(root name, XCONTENT_DATA_INTERNAL*, flags, DWORD* disposition,
/// DWORD* license, cache size, content size, XOVERLAPPED*) (NHL Legacy 836FB474, found with
/// XexGetProcedureAddress): as XamContentCreate, the owner's XUID being in the content data
pub fn xam_content_create_internal(call: &mut Call) -> Result<Outcome, Failure> {
    let owner = call
        .memory
        .read_u64(call.argument_u32(1) + CONTENT_DATA_INTERNAL_XUID)?;
    let overlapped = call.argument_u32(7);
    content_create(call, owner, 0, overlapped)
}

/// Both creates by user index: the arguments they share, then the XOVERLAPPED* each finds in
/// its place
fn user_content_create(call: &mut Call, overlapped: u32) -> Result<Outcome, Failure> {
    let owner = owner(call, call.argument_u32(0));
    content_create(call, owner, 1, overlapped)
}

/// Creates or opens a package of `owner`; the arguments from `first` on are the root name,
/// content data, flags, disposition and license
fn content_create(
    call: &mut Call,
    owner: u64,
    first: usize,
    overlapped: u32,
) -> Result<Outcome, Failure> {
    let name_address = call.argument_u32(first);
    let data = call.argument_u32(first + 1);
    let flags = call.argument_u32(first + 2);
    let disposition_out = call.argument_u32(first + 3);
    let license_out = call.argument_u32(first + 4);
    let root = root_name(call, name_address)?;
    let content_type = call.memory.read_u32(data + CONTENT_DATA_TYPE)?;
    let file_name = call
        .memory
        .read_c_string(data + CONTENT_DATA_FILE_NAME, CONTENT_FILE_NAME_LENGTH)?;
    let file_name = String::from_utf8_lossy(&file_name).into_owned();
    let display_name = read_display_name(call, data)?;
    if content_type == CONTENT_TYPE_MARKETPLACE {
        if let Some(outcome) =
            open_dlc(call, &root, &file_name, flags, disposition_out, license_out)?
        {
            return finish(call, overlapped, outcome);
        }
    }
    let content = &mut call.kernel.files.content;
    let existing = content.package(owner, content_type, &file_name);
    let creation = flags & CREATION_MASK;
    let outcome = match (creation, existing) {
        (CREATE_NEW, Some(_)) => Err(ERROR_ALREADY_EXISTS),
        (OPEN_EXISTING | TRUNCATE_EXISTING, None) => Err(ERROR_FILE_NOT_FOUND),
        (CREATE_ALWAYS | TRUNCATE_EXISTING, Some(_)) | (_, None) => {
            content.create(owner, content_type, &file_name, display_name);
            Ok(DISPOSITION_CREATED)
        }
        (_, Some(_)) => Ok(DISPOSITION_OPENED),
    };
    let result = match outcome {
        Ok(disposition) => {
            content.mount(&root, owner, content_type, &file_name);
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
        "content create {root:?} owner {owner:016X} type {content_type:08X} {file_name:?} flags {flags:#x} -> {result:#x}"
    ));
    log_content_problems(call);
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(result))
}

/// The result of a call, through its XOVERLAPPED when it has one
fn finish(call: &mut Call, overlapped: u32, result: u64) -> Result<Outcome, Failure> {
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(result))
}

/// XamContentCreate of a DLC package (`kernel::dlc`): mounted read-only at `<root>:` when the
/// flags only open it, ERROR_ACCESS_DENIED when they would create or empty it; None when the
/// title has no DLC of that name (the call goes on as for any package)
fn open_dlc(
    call: &mut Call,
    root: &str,
    file_name: &str,
    flags: u32,
    disposition_out: u32,
    license_out: u32,
) -> Result<Option<u64>, Failure> {
    let content = &mut call.kernel.files.content;
    let Some(dlc) = content.dlc(file_name) else {
        return Ok(None);
    };
    let (volume, license) = (dlc.volume.clone(), dlc.license_mask);
    let result = match flags & CREATION_MASK {
        OPEN_EXISTING | OPEN_ALWAYS => {
            content
                .read_only
                .insert(crate::kernel::content::mount_key(root), volume);
            if disposition_out != 0 {
                call.memory.write_u32(disposition_out, DISPOSITION_OPENED)?;
            }
            if license_out != 0 {
                call.memory.write_u32(license_out, license)?;
            }
            ERROR_SUCCESS
        }
        _ => ERROR_ACCESS_DENIED,
    };
    call.kernel.files.log.push(format!(
        "content create {root:?} DLC {file_name:?} flags {flags:#x} -> {result:#x} license {license:08X}"
    ));
    Ok(Some(result))
}

/// XamContentClose(root name, XOVERLAPPED*): unmounts the package (its files stay; a changed
/// package is written to the host storage).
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
    log_content_problems(call);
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

/// XamContentFlush(root, XOVERLAPPED*): the package mounted at `root` is written to the host
/// storage when it changed (at once: nothing waits)
pub fn xam_content_flush(call: &mut Call) -> Result<Outcome, Failure> {
    let root = root_name(call, call.argument_u32(0))?;
    let overlapped = call.argument_u32(1);
    call.kernel.files.content.flush(&root);
    log_content_problems(call);
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_SUCCESS as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// Win32 ERROR_NOT_LOGGED_ON
const ERROR_NOT_LOGGED_ON: u64 = 0x4DF;

/// XamContentGetCreator(user, XCONTENT_DATA*, BOOL* is creator, XUID* creator, XOVERLAPPED*):
/// a user reaches only the packages of the profile signed in there, so the asking user is
/// their creator (Forza Horizon 2 checks its save this way, 82DEB8B8)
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

/// The license mask reported: every bit, the full game with all its offers. Titles define the
/// bits themselves (Beyond Good & Evil HD, 820B004C, takes bit 0 as the full game); a player's
/// copy is a bought one, so no title runs as its trial.
const LICENSE_MASK: u32 = u32::MAX;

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
        .note_once("XamContentGetLicenseMask: reported the full license (every bit)");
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
    let owner = owner(call, call.argument_u32(0));
    let (data, overlapped) = (call.argument_u32(1), call.argument_u32(2));
    content_delete(call, owner, data, overlapped)
}

/// XamContentDeleteInternal(XCONTENT_DATA_INTERNAL*, XOVERLAPPED*) (NHL Legacy 836FB598)
pub fn xam_content_delete_internal(call: &mut Call) -> Result<Outcome, Failure> {
    let (data, overlapped) = (call.argument_u32(0), call.argument_u32(1));
    let owner = call.memory.read_u64(data + CONTENT_DATA_INTERNAL_XUID)?;
    content_delete(call, owner, data, overlapped)
}

fn content_delete(
    call: &mut Call,
    owner: u64,
    data: u32,
    overlapped: u32,
) -> Result<Outcome, Failure> {
    let content_type = call.memory.read_u32(data + CONTENT_DATA_TYPE)?;
    let file_name = call
        .memory
        .read_c_string(data + CONTENT_DATA_FILE_NAME, CONTENT_FILE_NAME_LENGTH)?;
    let file_name = String::from_utf8_lossy(&file_name).into_owned();
    let result = if call
        .kernel
        .files
        .content
        .delete(owner, content_type, &file_name)
    {
        ERROR_SUCCESS
    } else {
        ERROR_FILE_NOT_FOUND
    };
    call.kernel.files.log.push(format!(
        "content delete owner {owner:016X} type {content_type:08X} {file_name:?} -> {result:#x}"
    ));
    log_content_problems(call);
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(result))
}

/// Win32 ERROR_INSUFFICIENT_BUFFER
const ERROR_INSUFFICIENT_BUFFER: u64 = 0x7A;

/// The owner and lowercase file name of the package an XCONTENT_DATA names
fn thumbnail_key(call: &mut Call, user: u32, data: u32) -> Result<(u64, String), Failure> {
    let file_name = call
        .memory
        .read_c_string(data + CONTENT_DATA_FILE_NAME, CONTENT_FILE_NAME_LENGTH)?;
    let file_name = String::from_utf8_lossy(&file_name).to_ascii_lowercase();
    Ok((owner(call, user), file_name))
}

/// Ends a content call with `result`: through the XOVERLAPPED when there is one
fn finish_content_call(call: &mut Call, overlapped: u32, result: u64) -> Result<Outcome, Failure> {
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(result))
}

/// XamContentSetThumbnail(user, XCONTENT_DATA*, picture, size, XOVERLAPPED*): the package's
/// picture in the console's save lists. Kept for the run (XamContentGetThumbnail gives it
/// back); Far Cry 3 sets one as it saves at a level's start (8247AC3C)
pub fn xam_content_set_thumbnail(call: &mut Call) -> Result<Outcome, Failure> {
    let (user, data, picture, size, overlapped) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
        call.argument_u32(3),
        call.argument_u32(4),
    );
    let key = thumbnail_key(call, user, data)?;
    let mut bytes = vec![0; size as usize];
    call.memory.read(picture, &mut bytes)?;
    call.kernel
        .note_once("XamContentSetThumbnail: pictures kept for the run only");
    call.kernel.files.content.thumbnails.insert(key, bytes);
    finish_content_call(call, overlapped, ERROR_SUCCESS)
}

/// XamContentGetThumbnail(user, XCONTENT_DATA*, buffer, DWORD* size, XOVERLAPPED*): the
/// picture set this run; ERROR_FILE_NOT_FOUND without one, ERROR_INSUFFICIENT_BUFFER (the size
/// written) when the buffer is null or short
pub fn xam_content_get_thumbnail(call: &mut Call) -> Result<Outcome, Failure> {
    let (user, data, buffer, size_inout, overlapped) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
        call.argument_u32(3),
        call.argument_u32(4),
    );
    let key = thumbnail_key(call, user, data)?;
    let Some(picture) = call.kernel.files.content.thumbnails.get(&key).cloned() else {
        return finish_content_call(call, overlapped, ERROR_FILE_NOT_FOUND);
    };
    let room = call.memory.read_u32(size_inout)?;
    call.memory.write_u32(size_inout, picture.len() as u32)?;
    if buffer == 0 || (room as usize) < picture.len() {
        return finish_content_call(call, overlapped, ERROR_INSUFFICIENT_BUFFER);
    }
    call.memory.write(buffer, &picture)?;
    finish_content_call(call, overlapped, ERROR_SUCCESS)
}
