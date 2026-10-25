//! Signed-in users of xam.xex (see `kernel::profiles`). Signatures from xkelib
//! `xam/_xamext.h`. XUSER_SIGNIN_INFO (XDK, assumed layout): XUID, info flags, signin state,
//! guest number, sponsor index, name[16] — 0x28 bytes.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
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

/// XamUserGetXUID(user index, unknown, XUID*)
pub fn xam_user_get_xuid(call: &mut Call) -> Result<Outcome, Failure> {
    let index = call.argument_u32(0);
    let out = call.argument_u32(2);
    let Some(profile) = call.kernel.profiles.user(index).cloned() else {
        return Ok(Outcome::Return(ERROR_NOT_LOGGED_ON));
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
