// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! System UI the title asks for (XamShow*UI). No UI is drawn: each answers at once as if the
//! player chose the default.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use super::overlapped::{complete_overlapped, ERROR_IO_PENDING};
use crate::kernel::notifications::XN_SYS_UI;

const ERROR_SUCCESS: u64 = 0;
/// Longest message text read for the log, in characters
const TEXT_LENGTH: u32 = 512;
/// The overlapped pointer: the ninth argument, on the stack
const OVERLAPPED_ARGUMENT: usize = 8;

/// Signal listener events under the dispatcher lock. Overlapped completion
/// takes the same lock separately when the caller supplied an event.
fn notify_ui(call: &mut Call, visible: bool) -> Result<(), Failure> {
    let _held = call
        .kernel
        .scheduler
        .contended
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    call.kernel
        .notifications
        .post(call.memory, XN_SYS_UI, u32::from(visible))?;
    Ok(())
}

/// XamIsUIActive(). Sign-in is the only system UI that remains visible
/// across guest calls. Keep the answer in sync with XN_SYS_UI transitions.
pub fn xam_is_ui_active(call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(u64::from(call.kernel.profiles.prompt_open)))
}

/// XamShowMessageBoxUI(user, title, text, button count, buttons, focus button, flags,
/// MESSAGEBOX_RESULT*, XOVERLAPPED*): the focused button is pressed at once (dwButtonPressed,
/// the result's first word); title and text are logged
pub fn xam_show_message_box_ui(call: &mut Call) -> Result<Outcome, Failure> {
    let (title, text) = (call.argument_u32(1), call.argument_u32(2));
    let (focus, result) = (call.argument_u32(5), call.argument_u32(7));
    let overlapped = call.stack_argument(OVERLAPPED_ARGUMENT)?;
    let (title, text) = (wide_text(call, title)?, wide_text(call, text)?);
    call.kernel.log.push(format!(
        "XamShowMessageBoxUI: {title:?}: {text:?} -> button {focus}"
    ));
    if result != 0 {
        call.memory.write_u32(result, focus)?;
    }
    // Titles can wait for XN_SYS_UI(0) independently of XOVERLAPPED.
    // Publish both transitions even for an immediately answered dialog.
    // An open sign-in prompt keeps system UI visible throughout.
    if call.kernel.profiles.prompt_open {
        return finish(call, overlapped, ERROR_SUCCESS);
    }
    notify_ui(call, true)?;
    let completion = finish(call, overlapped, ERROR_SUCCESS);
    notify_ui(call, false)?;
    completion
}

/// XamShowSigninUI(panes, flags): the host asks the player for a new local profile's name
/// (`kernel::profiles`); the call returns at once and the UI's notifications follow as on the
/// console: XN_SYS_UI 1 now, XN_SYS_SIGNINCHANGED and XN_SYS_UI 0 when answered
/// (`Kernel::service_signin`). Forza Horizon 2 asks after "No Profiles", 82FFCFAC
pub fn xam_show_signin_ui(call: &mut Call) -> Result<Outcome, Failure> {
    let (panes, flags) = (call.argument_u32(0), call.argument_u32(1));
    let id = call
        .kernel
        .profiles
        .signin
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .open();
    call.kernel.log.push(format!(
        "XamShowSigninUI: panes {panes}, flags {flags:#x}: prompt {id}"
    ));
    if !call.kernel.profiles.prompt_open {
        call.kernel.profiles.prompt_open = true;
        notify_ui(call, true)?;
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// A guest UTF-16 (big-endian) string of up to TEXT_LENGTH characters (empty for null)
fn wide_text(call: &mut Call, at: u32) -> Result<String, Failure> {
    let mut units = Vec::new();
    if at == 0 {
        return Ok(String::new());
    }
    for index in 0..TEXT_LENGTH {
        match call.memory.read_u16(at + 2 * index)? {
            0 => break,
            unit => units.push(unit),
        }
    }
    Ok(String::from_utf16_lossy(&units))
}

/// ERROR_NOT_FOUND (a gamer tile that is not there)
const ERROR_NOT_FOUND: u64 = 1168;
const ERROR_NOT_LOGGED_ON: u64 = 0x4DF;

/// XamShowKeyboardUI(user, flags, default text, title, description, result text, result
/// characters, XOVERLAPPED*) (prototype: the Games for Windows LIVE XShowKeyboardUI of the
/// same signature): the default text is entered at once (cut to the result's size with its
/// terminator); the title is logged
pub fn xam_show_keyboard_ui(call: &mut Call) -> Result<Outcome, Failure> {
    let (default, title) = (call.argument_u32(2), call.argument_u32(3));
    let (result, characters, overlapped) = (
        call.argument_u32(5),
        call.argument_u32(6),
        call.argument_u32(7),
    );
    let (default, title) = (wide_text(call, default)?, wide_text(call, title)?);
    call.kernel.log.push(format!(
        "XamShowKeyboardUI: {title:?} -> the default text {default:?} entered"
    ));
    if result != 0 && characters != 0 {
        let units: Vec<u16> = default
            .encode_utf16()
            .take(characters as usize - 1)
            .chain([0])
            .collect();
        for (index, unit) in units.iter().enumerate() {
            call.memory.write_u16(result + 2 * index as u32, *unit)?;
        }
    }
    finish(call, overlapped, ERROR_SUCCESS)
}

/// XamShowGamerCardUIForXUID / XamShowAchievementsUI / XamShowMarketplaceUI /
/// XamShowFriendsUI / XamShowMarketplaceDownloadItemsUI / XamShowGameInviteUI /
/// XamShowPlayerReviewUI: the screen is
/// closed at once (the title goes on as after the player left it); noted once each
pub fn xam_show_closed_at_once(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XamShow{GamerCard,Achievements,Marketplace,Friends,MarketplaceDownloadItems,GameInvite,PlayerReview}UI: no UI, closed at once");
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamShowDirtyDiscErrorUI(user): the console's fatal "disc unreadable" screen; it never
/// returns, so the run stops with it
pub fn xam_show_dirty_disc_error_ui(_call: &mut Call) -> Result<Outcome, Failure> {
    Err(Failure::TitleStopped(
        "the disc error screen (XamShowDirtyDiscErrorUI): the title found its data unreadable"
            .into(),
    ))
}

/// XamUserAreUsersFriends(user, XUIDs, count, BOOL* result, XOVERLAPPED*): nobody is a
/// friend (no online profile)
pub fn xam_user_are_users_friends(call: &mut Call) -> Result<Outcome, Failure> {
    let (result, overlapped) = (call.argument_u32(3), call.argument_u32(4));
    if result != 0 {
        call.memory.write_u32(result, 0)?;
    }
    finish(call, overlapped, ERROR_SUCCESS)
}

/// XamWriteGamerTile(user, title, large image, small image, flags, XOVERLAPPED*).
/// The award wrapper passes the two XDBF image IDs in r5/r6, flags 1 in r7
/// and forwards the completion block in r8. Keep the pair for this session.
pub fn xam_write_gamer_tile(call: &mut Call) -> Result<Outcome, Failure> {
    use frey_formats::xdbf::{constants::NAMESPACE_IMAGE, Xdbf};

    let user = call.argument_u32(0);
    let title = super::user::title_or_running(call, call.argument_u32(1));
    let large = call.argument_u32(2);
    let small = call.argument_u32(3);
    let overlapped = call.argument_u32(5);
    let Some(xuid) = call.kernel.profiles.user(user).map(|p| p.xuid) else {
        return finish(call, overlapped, ERROR_NOT_LOGGED_ON);
    };
    let name = format!("{title:08X}");
    let Some(resource) = call
        .image
        .resources
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case(&name))
    else {
        return finish(call, overlapped, ERROR_NOT_FOUND);
    };
    let mut raw = vec![0; resource.size as usize];
    call.memory.read(resource.address, &mut raw)?;
    let Ok(db) = Xdbf::parse(&raw) else {
        return finish(call, overlapped, ERROR_NOT_FOUND);
    };
    let image = |id: u32| {
        db.entry(NAMESPACE_IMAGE, id.into())
            .ok()
            .flatten()
            .filter(|data| !data.is_empty())
    };
    // Resolve both sizes before making either visible to the profile.
    let (Some(full), Some(icon)) = (image(large), image(small)) else {
        return finish(call, overlapped, ERROR_NOT_FOUND);
    };
    let tiles = &mut call.kernel.profiles.awarded_tiles;
    tiles.insert((xuid, title, large), full.to_vec());
    tiles.insert((xuid, title, small), icon.to_vec());
    call.kernel
        .note_once("XamWriteGamerTile: awarded pictures retained for this session");
    finish(call, overlapped, ERROR_SUCCESS)
}

/// XamReadTileToTexture(tile type, title, image id, user, texture, pitch, height,
/// XOVERLAPPED*) (xkelib _xamext.h): no gamer tiles here → ERROR_NOT_FOUND
pub fn xam_read_tile_to_texture(call: &mut Call) -> Result<Outcome, Failure> {
    let overlapped = call.argument_u32(7);
    call.kernel
        .note_once("XamReadTileToTexture: no gamer tiles, answered ERROR_NOT_FOUND");
    finish(call, overlapped, ERROR_NOT_FOUND)
}

/// XamParseGamerTileKey: the prototype is unknown (no public source); 0 is answered and
/// nothing written, noted once
pub fn xam_parse_gamer_tile_key(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XamParseGamerTileKey: prototype unknown, answered 0 without writing");
    Ok(Outcome::Return(0))
}

/// The answer of a call that takes an optional XOVERLAPPED: completed through it (and
/// ERROR_IO_PENDING returned) or returned directly
fn finish(call: &mut Call, overlapped: u32, result: u64) -> Result<Outcome, Failure> {
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(result))
}

/// XamResetInactivity(): the player did something, so the console's idle timer (the screen
/// dimming after inactivity) starts over. No idle timer runs here; nothing to reset. Far Cry 4
/// calls it as it reads the controllers (83F4245C) and ignores the result
pub fn xam_reset_inactivity(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// XamEnableInactivityProcessing(?, enable): turns the console's idle timer on or off for the
/// title. No idle timer runs here; accepted. Far Cry 4 (83F42468) treats a negative result as
/// an error
pub fn xam_enable_inactivity_processing(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// XBACKGROUND_DOWNLOAD_MODE_AUTO (XDK): default background download policy
const BACKGROUND_DOWNLOAD_MODE_AUTO: u64 = 2;

/// XamBackgroundDownloadSetMode(mode): sets the dashboard background downloader's priority
/// mode (NHL Legacy calls it through 83067A18 and ignores the return value). No background
/// downloads run here
pub fn xam_background_download_set_mode(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XamBackgroundDownloadSetMode: accepted, no background downloads");
    Ok(Outcome::Return(0))
}

/// XamBackgroundDownloadGetMode() → XBACKGROUND_DOWNLOAD_MODE_AUTO (Shadow of Mordor 82C17748)
pub fn xam_background_download_get_mode(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(BACKGROUND_DOWNLOAD_MODE_AUTO))
}

/// XamBackgroundDownloadItemGetStatus / XamBackgroundDownloadItemGetHistoryStatus →
/// ERROR_NOT_FOUND (Shadow of Mordor 82C176D4..82C17718): no items queued in the downloader
pub fn xam_background_download_item_not_found(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.note_once(
        "XamBackgroundDownloadItemGet{,History}Status: no background downloads, answered ERROR_NOT_FOUND",
    );
    Ok(Outcome::Return(ERROR_NOT_FOUND))
}
