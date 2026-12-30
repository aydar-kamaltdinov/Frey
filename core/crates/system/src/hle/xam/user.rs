// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Signed-in users of xam.xex (see `kernel::profiles`). Signatures from xkelib
//! `xam/_xamext.h`. XUSER_SIGNIN_INFO (XDK, assumed layout): XUID, info flags, signin state,
//! guest number, sponsor index, name[16] — 0x28 bytes.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use super::overlapped::{complete_overlapped, ERROR_IO_PENDING};
use crate::kernel::profiles::{self, GAMERTAG_CAPACITY};

/// Win32 results of the XamUser* functions
const ERROR_SUCCESS: u64 = 0;
const ERROR_NO_SUCH_USER: u64 = 0x525;
const ERROR_NOT_LOGGED_ON: u64 = 0x4DF;
const ERROR_INSUFFICIENT_BUFFER: u64 = 0x7A;
const SIGNIN_INFO_SIZE: u32 = 0x28;
const SIGNIN_INFO_STATE: u32 = 0x0C;
const SIGNIN_INFO_NAME: u32 = 0x18;

/// Local profiles have no Xbox Live party. XNA checks this HRESULT before
/// reading the member list and publishes an empty set of local members.
/// Failure leaves the caller's output untouched.
pub fn no_active_party(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0x807D_0003))
}

/// The invitation API returns a Win32 result. No request is queued.
pub fn no_online_session(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(ERROR_NOT_LOGGED_ON))
}

/// The gamertag as a NUL-terminated byte string of at most `capacity` bytes.
fn gamertag_bytes(gamertag: &str, capacity: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> = gamertag.bytes().take(capacity.saturating_sub(1)).collect();
    bytes.push(0);
    bytes
}

/// XamUserGetSigninState(user index) → XUSER_SIGNIN_STATE
pub fn xam_user_get_signin_state(call: &mut Call) -> Result<Outcome, Failure> {
    let index = call.argument_u32(0);
    Ok(Outcome::Return(
        call.kernel.profiles.signin_state(index) as u64
    ))
}

/// HRESULT_FROM_WIN32 (winerror.h): the facility 7 failure of a Win32 error
fn hresult_from_win32(error: u64) -> u64 {
    0x8007_0000 | (error & 0xFFFF)
}

/// XamUserGetXUID(user index, unknown, XUID*) → HRESULT: Forza Horizon 2's XUserGetXUID
/// (82BF1D38) takes any non-negative result for success and turns facility 7 failures back
/// into Win32 errors; a plain ERROR_NOT_LOGGED_ON read as signed in for users 1-3
pub fn xam_user_get_xuid(call: &mut Call) -> Result<Outcome, Failure> {
    let index = call.argument_u32(0);
    let out = call.argument_u32(2);
    let Some(profile) = call.kernel.profiles.user(index) else {
        return Ok(Outcome::Return(hresult_from_win32(ERROR_NOT_LOGGED_ON)));
    };
    call.memory.write_u64(out, profile.xuid)?;
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamUserGetName(user index, LPSTR buffer, characters)
pub fn xam_user_get_name(call: &mut Call) -> Result<Outcome, Failure> {
    let index = call.argument_u32(0);
    let buffer = call.argument_u32(1);
    let capacity = call.argument_u32(2) as usize;
    let Some(profile) = call.kernel.profiles.user(index).cloned() else {
        return Ok(Outcome::Return(ERROR_NOT_LOGGED_ON));
    };
    if capacity == 0 {
        return Ok(Outcome::Return(ERROR_INSUFFICIENT_BUFFER));
    }
    call.memory
        .write_bytes(buffer, &gamertag_bytes(&profile.gamertag, capacity))?;
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamUserGetSigninInfo(user index, flags, XUSER_SIGNIN_INFO*) returns an HRESULT.
/// A non-negative result identifies an active player even if the buffer is empty.
pub fn xam_user_get_signin_info(call: &mut Call) -> Result<Outcome, Failure> {
    let index = call.argument_u32(0);
    let out = call.argument_u32(2);
    if index as usize >= profiles::MAX_USERS {
        return Ok(Outcome::Return(hresult_from_win32(ERROR_NO_SUCH_USER)));
    }
    call.memory
        .write_bytes(out, &[0; SIGNIN_INFO_SIZE as usize])?;
    let Some(profile) = call.kernel.profiles.user(index) else {
        return Ok(Outcome::Return(hresult_from_win32(ERROR_NOT_LOGGED_ON)));
    };
    call.memory.write_u64(out, profile.xuid)?;
    call.memory.write_bytes(
        out + SIGNIN_INFO_NAME,
        &gamertag_bytes(&profile.gamertag, GAMERTAG_CAPACITY),
    )?;
    call.memory.write_u32(
        out + SIGNIN_INFO_STATE,
        call.kernel.profiles.signin_state(index),
    )?;
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamUserGetDeviceContext(user, kind, context*): no device is bound to the user (context 0).
/// Forza Horizon 2 asks with kind 1 from its voice code and keeps the context's top nibble
/// (8246F268); the layout of a real context is unknown
pub fn xam_user_get_device_context(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(2);
    if out != 0 {
        call.memory.write_u32(out, 0)?;
    }
    call.kernel
        .note_once("XamUserGetDeviceContext: no device reported (context 0)");
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamUserCheckPrivilege(user index, privilege, BOOL*): a local profile has no Live privileges
pub fn xam_user_check_privilege(call: &mut Call) -> Result<Outcome, Failure> {
    let index = call.argument_u32(0);
    let out = call.argument_u32(2);
    let state = call.kernel.profiles.signin_state(index);
    Ok(Outcome::Return(check_local_privilege(
        call.memory,
        state,
        out,
    )?))
}

/// Both the kernel and workers return the same local-only privilege result.
/// Signing out invalidates the cached state. The output address is per call.
pub(crate) fn check_local_privilege(
    memory: &mut crate::memory::GuestMemory,
    state: u32,
    out: u32,
) -> Result<u64, frey_cpu::memory::MemoryFault> {
    if state == profiles::NOT_SIGNED_IN {
        return Ok(ERROR_NOT_LOGGED_ON);
    }
    memory.write_u32(out, 0)?;
    Ok(ERROR_SUCCESS)
}

// Profile settings (layouts: XDK/GFWL public documentation of xonline.h)

/// XUSER_READ_PROFILE_SETTING_RESULT: settings count, XUSER_PROFILE_SETTING* (8 bytes)
const RESULT_HEADER_SIZE: u32 = 8;
/// XUSER_PROFILE_SETTING: source 0, user (XUID, 8-aligned) 8, setting id 16, XUSER_DATA 24
/// (type byte, then the value union at +8, zero = the default) — 40 bytes
const SETTING_SIZE: u32 = 40;
const SETTING_USER: u32 = 8;
const SETTING_ID: u32 = 16;
const SETTING_DATA_TYPE: u32 = 24;
/// XUSER_PROFILE_SOURCE: no value, the default, written by a title
const SOURCE_NO_VALUE: u32 = 0;
const SOURCE_DEFAULT: u32 = 1;
const SOURCE_TITLE: u32 = 2;
/// XUSER_DATA_TYPE_UNICODE and _BINARY: values held behind a pointer ({bytes, pointer} at the
/// union); the other types hold theirs in the union's 8 bytes
const DATA_TYPE_UNICODE: u8 = 4;
const DATA_TYPE_BINARY: u8 = 6;
/// XUSER_DATA's value union in a setting, and a pointed value's pointer within it
const SETTING_VALUE: u32 = 32;
const SETTING_VALUE_POINTER: u32 = 36;
/// Longest pointed value kept (title data blobs are at most 1000 bytes)
const POINTED_VALUE_LIMIT: u32 = 0x1_0000;

/// XPROFILE_GAMERCARD_TITLES_PLAYED (public GFWL xlive.h): titles the profile has played
const GAMERCARD_TITLES_PLAYED: u32 = 0x1004_0012;

/// A system setting's value on a profile that never set it, where zero is not what a console
/// reports: a profile playing a title has played at least that one (Alone in the Dark checks
/// TITLES_PLAYED at START, 82277FB4, and calls a profile with none unreadable: "reconnect the
/// storage device")
fn system_default(id: u32) -> Option<i32> {
    (id == GAMERCARD_TITLES_PLAYED).then_some(1)
}

fn is_pointed(data_type: u8) -> bool {
    matches!(data_type, DATA_TYPE_UNICODE | DATA_TYPE_BINARY)
}

/// The title the call is for: `title`, or the running one for 0
pub fn title_or_running(call: &Call, title: u32) -> u32 {
    if title == 0 {
        call.image.title_id
    } else {
        title
    }
}

/// The XUID of the profile a read names: the given one, or the one signed in at `user`
fn reading_xuid(call: &Call, xuid: u64, user: u32) -> Option<u64> {
    if xuid != 0 {
        Some(xuid)
    } else {
        call.kernel.profiles.user(user).map(|profile| profile.xuid)
    }
}
/// Setting ids carry their data type in bits 28-31
const SETTING_TYPE_SHIFT: u32 = 28;
/// XamUserReadProfileSettings(title id, user index, xuid count, XUID*, setting count,
/// setting ids, results size*, results, XOVERLAPPED* [stack]). A setting the title wrote
/// (`XamUserWriteProfileSettings`, kept with the profile) reads back as written, its pointed
/// value (a blob, a string) placed after the settings; others read as their default (zero),
/// title data blobs as "no value", so titles start from their own defaults.
pub fn xam_user_read_profile_settings(call: &mut Call) -> Result<Outcome, Failure> {
    let title = title_or_running(call, call.argument_u32(0));
    let user = call.argument_u32(1);
    let xuid_count = call.argument_u32(2);
    let xuids = call.argument_u32(3);
    let count = call.argument_u32(4);
    let ids = call.argument_u32(5);
    let size_pointer = call.argument_u32(6);
    let results = call.argument_u32(7);
    let overlapped = call.stack_argument(8)?;
    let profiles_asked = xuid_count.max(1);
    // Each asked (profile, setting): its stored value, if any
    let mut asked = Vec::with_capacity((count * profiles_asked) as usize);
    for profile in 0..profiles_asked {
        let xuid = if xuid_count == 0 {
            0
        } else {
            call.memory.read_u64(xuids + 8 * profile)?
        };
        let settings =
            reading_xuid(call, xuid, user).map(|owner| call.kernel.profile_settings(owner, title));
        for index in 0..count {
            let id = call.memory.read_u32(ids + 4 * index)?;
            // A value stored with another type than its id's (written before the id decided
            // the type) is not this setting's: it reads as never written
            let stored = settings
                .and_then(|settings| settings.get(&id).cloned())
                .filter(|value| value.data_type == (id >> SETTING_TYPE_SHIFT) as u8);
            asked.push((xuid, id, stored));
        }
    }
    let pointed_bytes: u32 = asked
        .iter()
        .filter_map(|(_, _, stored)| stored.as_ref())
        .filter(|value| is_pointed(value.data_type))
        .map(|value| (value.bytes.len() as u32).next_multiple_of(8))
        .sum();
    let needed = RESULT_HEADER_SIZE + SETTING_SIZE * count * profiles_asked + pointed_bytes;
    let available = call.memory.read_u32(size_pointer)?;
    if results == 0 || available < needed {
        call.memory.write_u32(size_pointer, needed)?;
        return Ok(Outcome::Return(ERROR_INSUFFICIENT_BUFFER));
    }
    let settings = results + RESULT_HEADER_SIZE;
    call.memory.write_u32(results, count * profiles_asked)?;
    call.memory.write_u32(results + 4, settings)?;
    let mut pointed = settings + SETTING_SIZE * count * profiles_asked;
    for (slot, (xuid, id, stored)) in asked.into_iter().enumerate() {
        let at = settings + SETTING_SIZE * slot as u32;
        call.memory.write_bytes(at, &[0; SETTING_SIZE as usize])?;
        if xuid_count == 0 {
            call.memory.write_u32(at + SETTING_USER, user)?;
        } else {
            call.memory.write_u64(at + SETTING_USER, xuid)?;
        }
        call.memory.write_u32(at + SETTING_ID, id)?;
        match stored {
            Some(value) => {
                call.memory.write_u32(at, SOURCE_TITLE)?;
                call.memory
                    .write_u8(at + SETTING_DATA_TYPE, value.data_type)?;
                if is_pointed(value.data_type) {
                    call.memory.write_bytes(pointed, &value.bytes)?;
                    call.memory
                        .write_u32(at + SETTING_VALUE, value.bytes.len() as u32)?;
                    call.memory.write_u32(at + SETTING_VALUE_POINTER, pointed)?;
                    pointed += (value.bytes.len() as u32).next_multiple_of(8);
                } else {
                    call.memory.write_bytes(at + SETTING_VALUE, &value.bytes)?;
                }
            }
            None => {
                let data_type = (id >> SETTING_TYPE_SHIFT) as u8;
                let source = if data_type == DATA_TYPE_BINARY {
                    SOURCE_NO_VALUE
                } else {
                    SOURCE_DEFAULT
                };
                call.memory.write_u32(at, source)?;
                call.memory.write_u8(at + SETTING_DATA_TYPE, data_type)?;
                if let Some(value) = system_default(id) {
                    call.memory.write_u32(at + SETTING_VALUE, value as u32)?;
                }
                call.kernel
                    .note_once_keyed(crate::kernel::NOTE_PROFILE_SETTING | id as u64, || {
                        format!("profile setting {id:08X} read as its default (never written)")
                    });
            }
        }
    }
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_SUCCESS as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamUserWriteProfileSettings(title id, user index, setting count, settings, XOVERLAPPED*):
/// each XUSER_PROFILE_SETTING's value is kept with the profile signed in at the user index (on
/// the host when there is storage) for later reads; completes at once, through the overlapped
/// block when one is given
pub fn xam_user_write_profile_settings(call: &mut Call) -> Result<Outcome, Failure> {
    let title = title_or_running(call, call.argument_u32(0));
    let user = call.argument_u32(1);
    let count = call.argument_u32(2);
    let settings = call.argument_u32(3);
    let overlapped = call.argument_u32(4);
    let Some(xuid) = call.kernel.profiles.user(user).map(|profile| profile.xuid) else {
        return Ok(Outcome::Return(ERROR_NOT_LOGGED_ON));
    };
    let mut written = Vec::with_capacity(count as usize);
    for index in 0..count {
        let at = settings + SETTING_SIZE * index;
        let id = call.memory.read_u32(at + SETTING_ID)?;
        // The setting's id holds its type; the XUSER_DATA type field may be left 0 (Far Cry 3
        // writes its binary settings 63E83FFD..FF so), and taken from there a binary was
        // stored as its size and pointer, a dangling pointer at the next start
        let data_type = (id >> SETTING_TYPE_SHIFT) as u8;
        let bytes = if is_pointed(data_type) {
            let length = call
                .memory
                .read_u32(at + SETTING_VALUE)?
                .min(POINTED_VALUE_LIMIT);
            let pointer = call.memory.read_u32(at + SETTING_VALUE_POINTER)?;
            let mut bytes = vec![0; length as usize];
            if pointer != 0 {
                call.memory.read(pointer, &mut bytes)?;
            }
            bytes
        } else {
            let mut bytes = vec![0; 8];
            call.memory.read(at + SETTING_VALUE, &mut bytes)?;
            bytes
        };
        written.push((
            id,
            crate::kernel::user_storage::SettingValue { data_type, bytes },
        ));
    }
    let result = call
        .kernel
        .store_profile_settings(xuid, title, written)
        .map_or_else(super::content::save_error, |()| ERROR_SUCCESS);
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(result))
}

/// XamUserGetOnlineCountryFromXUID(XUID) → country byte: the console's XConfig country (no
/// online account; Fable II stores the low byte, 82CFAF34)
pub fn xam_user_get_online_country_from_xuid(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(
        crate::kernel::xconfig::COUNTRY_UNITED_STATES as u64,
    ))
}

/// XamUserGetOnlineLanguageFromXUID(XUID) → language: the console's XConfig language
pub fn xam_user_get_online_language_from_xuid(call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(call.kernel.language.0 as u64))
}

/// XamUserGetMembershipTierFromXUID(XUID) → tier byte: 0, an offline profile with no Live
/// membership (tier numbering assumed; Fable II stores the low byte, 82CFAF64)
pub fn xam_user_get_membership_tier_from_xuid(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XamUserGetMembershipTierFromXUID: answered 0 (no membership, assumed)");
    Ok(Outcome::Return(0))
}

/// XamGetExecutionId(XEX_EXECUTION_ID** out) → HRESULT: a pointer to the running title's
/// execution info (the XEX header's 0x18 bytes, copied once into system data). Fable II asks
/// for it after the character choice (called from 82CBD91C)
pub fn xam_get_execution_id(call: &mut Call) -> Result<Outcome, Failure> {
    const E_FAIL: u64 = 0x8000_4005;
    let out = call.argument_u32(0);
    let Some(bytes) = call.image.execution_id else {
        return Ok(Outcome::Return(E_FAIL));
    };
    if call.kernel.execution_id == 0 {
        let block = call.data.allocate(call.memory, bytes.len() as u32)?;
        call.memory.write_bytes(block, &bytes)?;
        call.kernel.execution_id = block;
    }
    call.memory.write_u32(out, call.kernel.execution_id)?;
    Ok(Outcome::Return(0))
}

/// XAGEGROUP_ADULT (XDK): adult local profile with no parental age restriction
const XAGEGROUP_ADULT: u32 = 2;

/// XamUserGetAgeGroup(user index, DWORD* age_group_out, XOVERLAPPED*) (Shadow of Mordor
/// 823427D4 overlapped, 82B50368 synchronous): local profiles report adult age group.
pub fn xam_user_get_age_group(call: &mut Call) -> Result<Outcome, Failure> {
    let (user, out, overlapped) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    if call.kernel.profiles.user(user).is_none() {
        return Ok(Outcome::Return(ERROR_NOT_LOGGED_ON));
    }
    if out != 0 {
        call.memory.write_u32(out, XAGEGROUP_ADULT)?;
    }
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_SUCCESS as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}
