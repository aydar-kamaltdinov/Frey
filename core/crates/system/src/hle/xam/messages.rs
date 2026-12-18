// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XAM application messages (XMsgStartIORequest, XMsgInProcessCall, XMsgSendMessage): requests
//! to system "applications" by id. The few answered are named below; every other request answers E_NOTIMPL — titles handle that as "service
//! unavailable". Each app and message is logged once.
//!
//! Signatures: (app id, message, OVERLAPPED*, buffer, buffer size) from NFS 826D6688;
//! XMsgInProcessCall (app id, message, parameter block, ?).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use super::overlapped::{complete_overlapped, hresult_from_win32, ERROR_IO_PENDING};
use crate::kernel::NOTE_APP_MESSAGE;

/// HRESULT for a request no application implements
const E_NOTIMPL: u32 = 0x8000_4001;
const S_OK: u64 = 0;
/// The music player application and its query of who plays music: parameter block { 2, word*,
/// word* }, both words 0 when the title plays its own (Forza Horizon 2 8248A5B0 takes that as
/// "title has control"; on an error it asks again ~2000 times a second; NFS asks it too)
const APP_MUSIC_PLAYER: u32 = 0xFA;
const MUSIC_PLAYER_CONTROL: u32 = 0x7_001B;
/// The online services application (its errors are FACILITY_XONLINE, 0x8015xxxx) and its
/// marshalled-call message. UNCONFIRMED what the called function does: the one caller seen
/// (Forza Horizon 2's gamer profile manager, function 16 with the value 400, 82BE4130) reads
/// no result, only the status (82BE415C), and a console without a network passes it (its
/// profiles work offline), so the call is answered success with no data. A failure kept the
/// manager from ever watching sign-ins
const APP_ONLINE: u32 = 0xFC;
const ONLINE_CALL: u32 = 0x5_8046;

/// The system application's Kinect (NUI) messages: 0x2B002 and 0x2B003 take a parameter
/// block of inputs only (Forza Horizon 2 82C72F08: { 5, 0x5308, value } as qwords and a
/// word), 0x2B004 none, and the callers read only the status. The XAM side of NUI exists
/// whether or not a sensor is plugged in (device status reports none), so they answer success.
/// UNCONFIRMED what they do; an E_NOTIMPL from 0x2B003 failed Forza Horizon 2's NUI start-up
/// (82C5F5C4), and its state machine then waited forever in CWaitForNuiInitialize: no driving,
/// no world
const APP_SYSTEM: u32 = 0xFE;
const NUI_MESSAGES: std::ops::RangeInclusive<u32> = 0x2_B002..=0x2_B004;

/// The system application's message 0x22005. Buffer (8 bytes): { word*, 0 }, the word in and out.
/// UNCONFIRMED what it asks; Far Cry 4 shows how its answer is read. Both its programs send 3.
/// The installer (82053390) skips installing its data when the word comes back 1 or 2. The
/// game (constructor 82545B30, 82557F28) looks for that installed data (content enumeration,
/// the `sentinel` file) only when the request succeeded and the word came back 0. An E_NOTIMPL
/// had it read its archives from the disc, where they are not, and show the disc error screen.
/// Answered success with the word 0: the title installs its data and then finds it.
const DISC_INSTALL_QUERY: u32 = 0x2_2005;

/// The games application and XUserWriteAchievements' message to it (UFC Undisputed 3 823C31E0)
const APP_GAMES: u32 = 0xFB;
const WRITE_ACHIEVEMENTS: u32 = 0xB_0008;

/// Ends a request with the Win32 `result`. One without an OVERLAPPED leaves its status in the
/// calling thread's last status word: Far Cry 4's wrapper (83F414A0) reads it there (83F47DC0,
/// KTHREAD +0x160), not in the return value, and took a status an earlier failed file probe
/// left (C0000034) as this request's failure
fn finish(call: &mut Call, overlapped: u32, result: u32) -> Result<Outcome, Failure> {
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    let status = hresult_from_win32(result);
    let thread = call.current_thread();
    call.memory.write_u32(
        thread + crate::kernel::layout::thread::LAST_ERROR,
        status,
    )?;
    Ok(Outcome::Return(status.into()))
}

fn unavailable(call: &mut Call, function: &str) -> Result<Outcome, Failure> {
    let app = call.argument_u32(0);
    let message = call.argument_u32(1);
    let key = NOTE_APP_MESSAGE | u64::from(app & 0xFF) << 24 | u64::from(message & 0xFF_FFFF);
    call.kernel.note_once_keyed(key, || {
        format!("{function}: app {app:#x} message {message:#x} -> E_NOTIMPL")
    });
    Ok(Outcome::Return(E_NOTIMPL as u64))
}

pub fn x_msg_start_io_request(call: &mut Call) -> Result<Outcome, Failure> {
    let (app, message, overlapped) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    if app == APP_SYSTEM && message == DISC_INSTALL_QUERY {
        call.kernel.note_once(
            "XMsgStartIORequest: system message 0x22005 answered success with its word 0 (unconfirmed)",
        );
        let buffer = call.argument_u32(3);
        let word = if buffer != 0 {
            call.memory.read_u32(buffer)?
        } else {
            0
        };
        if word != 0 {
            call.memory.write_u32(word, 0)?;
        }
        return finish(call, overlapped, S_OK as u32);
    }
    if app == APP_GAMES && message == WRITE_ACHIEVEMENTS {
        let buffer = call.argument_u32(3);
        let result = super::achievements::write(call, buffer)?;
        return finish(call, overlapped, result);
    }
    unavailable(call, "XMsgStartIORequest")
}

pub fn x_msg_in_process_call(call: &mut Call) -> Result<Outcome, Failure> {
    let (app, message, block) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    if app == APP_SYSTEM && NUI_MESSAGES.contains(&message) {
        let key = NOTE_APP_MESSAGE | u64::from(app & 0xFF) << 24 | u64::from(message & 0xFF_FFFF);
        call.kernel.note_once_keyed(key, || {
            format!("XMsgInProcessCall: Kinect message {message:#x} answered success (unconfirmed, inputs only)")
        });
        return Ok(Outcome::Return(S_OK));
    }
    if app == APP_ONLINE && message == ONLINE_CALL {
        call.kernel.note_once(
            "XMsgInProcessCall: online call 0x58046 answered success (unconfirmed, no result data)",
        );
        return Ok(Outcome::Return(S_OK));
    }
    if app != APP_MUSIC_PLAYER || message != MUSIC_PLAYER_CONTROL || block == 0 {
        return unavailable(call, "XMsgInProcessCall");
    }
    for word in 1..3 {
        let out = call.memory.read_u32(block + 4 * word)?;
        if out != 0 {
            call.memory.write_u32(out, 0)?;
        }
    }
    call.kernel
        .note_once("XMsgInProcessCall: music player: the title plays its own music");
    Ok(Outcome::Return(S_OK))
}

pub fn x_msg_send_message(call: &mut Call) -> Result<Outcome, Failure> {
    unavailable(call, "XMsgSendMessage")
}

pub fn x_msg_start_io_request_ex(call: &mut Call) -> Result<Outcome, Failure> {
    unavailable(call, "XMsgStartIORequestEx")
}

/// XMsgCancelIORequest(OVERLAPPED*, wait): every request completes (or fails) when started, so
/// none is pending to cancel. Fable II's CancelIo wrapper calls it (82CBCF90) and ignores the
/// result; ERROR_SUCCESS is an assumption
pub fn x_msg_cancel_io_request(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XMsgCancelIORequest: nothing pending to cancel, answered success");
    Ok(Outcome::Return(0))
}

/// XamSessionCreateHandle(HANDLE*): sessions (XSession*) are a service not available here;
/// Beyond Good & Evil HD's XSessionCreate returns the error (82785670)
pub fn xam_session_create_handle(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XamSessionCreateHandle: sessions unavailable, answered E_NOTIMPL");
    Ok(Outcome::Return(E_NOTIMPL as u64))
}

/// XamXStudioRequest(kind, out*) → HRESULT: the studio service is not available; Forza
/// Horizon 2 hooks it only on success (82C5A580)
pub fn xam_xstudio_request(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XamXStudioRequest: service unavailable, answered E_NOTIMPL");
    Ok(Outcome::Return(E_NOTIMPL as u64))
}
