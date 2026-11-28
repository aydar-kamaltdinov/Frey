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
    let Some(profile) = call.kernel.profiles.user(index).cloned() else {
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

/// XamUserGetSigninInfo(user index, flags, XUSER_SIGNIN_INFO*)
pub fn xam_user_get_signin_info(call: &mut Call) -> Result<Outcome, Failure> {
    let index = call.argument_u32(0);
    let out = call.argument_u32(2);
    if index as usize >= profiles::MAX_USERS {
        return Ok(Outcome::Return(ERROR_NO_SUCH_USER));
    }
    call.memory
        .write_bytes(out, &[0; SIGNIN_INFO_SIZE as usize])?;
    let state = call.kernel.profiles.signin_state(index);
    if let Some(profile) = call.kernel.profiles.user(index).cloned() {
        call.memory.write_u64(out, profile.xuid)?;
        call.memory.write_bytes(
            out + SIGNIN_INFO_NAME,
            &gamertag_bytes(&profile.gamertag, GAMERTAG_CAPACITY),
        )?;
    }
    call.memory.write_u32(out + SIGNIN_INFO_STATE, state)?;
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
    if call.kernel.profiles.user(index).is_none() {
        return Ok(Outcome::Return(ERROR_NOT_LOGGED_ON));
    }
    call.memory.write_u32(out, 0)?;
    Ok(Outcome::Return(ERROR_SUCCESS))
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
/// XUSER_PROFILE_SOURCE
const SOURCE_NO_VALUE: u32 = 0;
const SOURCE_DEFAULT: u32 = 1;
/// XUSER_DATA_TYPE_BINARY: title data blobs (saved settings)
const DATA_TYPE_BINARY: u8 = 6;
/// Setting ids carry their data type in bits 28-31
const SETTING_TYPE_SHIFT: u32 = 28;
/// XamUserReadProfileSettings(title id, user index, xuid count, XUID*, setting count,
/// setting ids, results size*, results, XOVERLAPPED* [stack]). No profile is stored yet:
/// plain settings read as their default (zero), title data blobs as "no value", so titles
/// start from their own defaults; each setting id is logged once as an approximation.
pub fn xam_user_read_profile_settings(call: &mut Call) -> Result<Outcome, Failure> {
    let user = call.argument_u32(1);
    let xuid_count = call.argument_u32(2);
    let xuids = call.argument_u32(3);
    let count = call.argument_u32(4);
    let ids = call.argument_u32(5);
    let size_pointer = call.argument_u32(6);
    let results = call.argument_u32(7);
    let overlapped = call.stack_argument(8)?;
    let profiles_asked = xuid_count.max(1);
    let needed = RESULT_HEADER_SIZE + SETTING_SIZE * count * profiles_asked;
    let available = call.memory.read_u32(size_pointer)?;
    if results == 0 || available < needed {
        call.memory.write_u32(size_pointer, needed)?;
        return Ok(Outcome::Return(ERROR_INSUFFICIENT_BUFFER));
    }
    let settings = results + RESULT_HEADER_SIZE;
    call.memory.write_u32(results, count * profiles_asked)?;
    call.memory.write_u32(results + 4, settings)?;
    for profile in 0..profiles_asked {
        let xuid = if xuid_count == 0 {
            0
        } else {
            call.memory.read_u64(xuids + 8 * profile)?
        };
        for index in 0..count {
            let id = call.memory.read_u32(ids + 4 * index)?;
            let data_type = (id >> SETTING_TYPE_SHIFT) as u8;
            let at = settings + SETTING_SIZE * (profile * count + index);
            call.memory.write_bytes(at, &[0; SETTING_SIZE as usize])?;
            let source = if data_type == DATA_TYPE_BINARY {
                SOURCE_NO_VALUE
            } else {
                SOURCE_DEFAULT
            };
            call.memory.write_u32(at, source)?;
            if xuid_count == 0 {
                call.memory.write_u32(at + SETTING_USER, user)?;
            } else {
                call.memory.write_u64(at + SETTING_USER, xuid)?;
            }
            call.memory.write_u32(at + SETTING_ID, id)?;
            call.memory.write_u8(at + SETTING_DATA_TYPE, data_type)?;
            call.kernel
                .note_once_keyed(crate::kernel::NOTE_PROFILE_SETTING | id as u64, || {
                    format!("profile setting {id:08X} read as its default (no profile stored)")
                });
        }
    }
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_SUCCESS as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamUserWriteProfileSettings(title id, user index, setting count, settings, XOVERLAPPED*):
/// profiles are not stored yet, so the write is accepted and forgotten (reads still give the
/// defaults); completes at once, through the overlapped block when one is given
pub fn xam_user_write_profile_settings(call: &mut Call) -> Result<Outcome, Failure> {
    let overlapped = call.argument_u32(4);
    call.kernel
        .note_once("XamUserWriteProfileSettings: accepted, profiles not stored");
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_SUCCESS as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamUserGetOnlineCountryFromXUID(XUID) → country byte: the console's XConfig country (no
/// online account; Fable II stores the low byte, 82CFAF34)
pub fn xam_user_get_online_country_from_xuid(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(
        crate::kernel::xconfig::COUNTRY_UNITED_STATES as u64,
    ))
}

/// XamUserGetOnlineLanguageFromXUID(XUID) → language: the console's XConfig language
pub fn xam_user_get_online_language_from_xuid(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(
        crate::kernel::xconfig::LANGUAGE_ENGLISH as u64,
    ))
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
