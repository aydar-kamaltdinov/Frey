// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Controller functions of xam.xex over `kernel::input`. XInput structures and errors from the
//! public Microsoft XInput documentation; the XAM forms take an extra flags argument after the
//! user index (NFS 8261CDA8: XamInputSetState(user 0, flags 0, XINPUT_VIBRATION*)).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

const ERROR_SUCCESS: u64 = 0;
const ERROR_DEVICE_NOT_CONNECTED: u64 = 0x48F;
/// No keystroke queued (ERROR_EMPTY)
const ERROR_EMPTY: u64 = 0x10D2;
/// XINPUT_CAPABILITIES: Type, SubType, Flags, XINPUT_GAMEPAD (12 bytes), vibration (4 bytes)
const CAPABILITIES_SIZE: u32 = 20;
const DEVICE_TYPE_GAMEPAD: u8 = 1;
const DEVICE_SUBTYPE_GAMEPAD: u8 = 1;
/// Capabilities report the full range of every control
const ALL_BUTTONS: u16 = 0xF3FF;

fn pad(call: &Call, user: u32) -> Option<crate::kernel::input::Pad> {
    call.kernel
        .input
        .pads
        .get(user as usize)
        .filter(|pad| pad.connected)
        .copied()
}

/// Writes XINPUT_GAMEPAD (12 bytes) at `out`.
fn write_gamepad(
    call: &mut Call,
    out: u32,
    buttons: u16,
    triggers: [u8; 2],
    thumbs: [i16; 4],
) -> Result<(), Failure> {
    call.memory.write_u16(out, buttons)?;
    call.memory.write_u8(out + 2, triggers[0])?;
    call.memory.write_u8(out + 3, triggers[1])?;
    for (index, value) in thumbs.iter().enumerate() {
        call.memory
            .write_u16(out + 4 + 2 * index as u32, *value as u16)?;
    }
    Ok(())
}

/// XamInputGetState(user, flags, XINPUT_STATE*)
pub fn xam_input_get_state(call: &mut Call) -> Result<Outcome, Failure> {
    let user = call.argument_u32(0);
    let out = call.argument_u32(2);
    let Some(pad) = pad(call, user) else {
        return Ok(Outcome::Return(ERROR_DEVICE_NOT_CONNECTED));
    };
    call.memory.write_u32(out, pad.packet)?;
    write_gamepad(
        call,
        out + 4,
        pad.buttons,
        [pad.left_trigger, pad.right_trigger],
        pad.thumbs,
    )?;
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamInputSetState(user, flags, XINPUT_VIBRATION*): rumble is not forwarded yet
pub fn xam_input_set_state(call: &mut Call) -> Result<Outcome, Failure> {
    let user = call.argument_u32(0);
    Ok(Outcome::Return(if pad(call, user).is_some() {
        ERROR_SUCCESS
    } else {
        ERROR_DEVICE_NOT_CONNECTED
    }))
}

/// XamInputGetCapabilities(user, flags, XINPUT_CAPABILITIES*)
pub fn xam_input_get_capabilities(call: &mut Call) -> Result<Outcome, Failure> {
    let user = call.argument_u32(0);
    let out = call.argument_u32(2);
    if pad(call, user).is_none() {
        return Ok(Outcome::Return(ERROR_DEVICE_NOT_CONNECTED));
    }
    call.memory
        .write_bytes(out, &[0; CAPABILITIES_SIZE as usize])?;
    call.memory.write_u8(out, DEVICE_TYPE_GAMEPAD)?;
    call.memory.write_u8(out + 1, DEVICE_SUBTYPE_GAMEPAD)?;
    write_gamepad(
        call,
        out + 4,
        ALL_BUTTONS,
        [0xFF, 0xFF],
        [-64, -64, -64, -64],
    )?;
    call.memory.write_u16(out + 16, 0xFFFF)?;
    call.memory.write_u16(out + 18, 0xFFFF)?;
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamInputGetKeystroke / XamInputGetKeystrokeEx: no keystrokes are queued yet
pub fn xam_input_get_keystroke(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(ERROR_EMPTY))
}

/// XamVoiceIsActiveProcess() -> BOOL: no voice chat runs (no headset is attached)
pub fn xam_voice_is_active_process(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// HRESULT_FROM_WIN32(ERROR_DEVICE_NOT_CONNECTED): no headset, no Kinect
const VOICE_NO_DEVICE: u64 = 0x8007_048F;

/// XamVoiceCreate(user, flags, HANDLE*) → HRESULT: no headset, so no voice object; Forza
/// Horizon 2 goes on without voice on a failure (82C49D7C)
pub fn xam_voice_create(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(2);
    if out != 0 {
        call.memory.write_u32(out, 0)?;
    }
    call.kernel.note_once("XamVoiceCreate: no headset, failed");
    Ok(Outcome::Return(VOICE_NO_DEVICE))
}

/// XamNuiCamera* / XamNuiIdentity* / XamUserNui*: no Kinect is attached, every call fails
/// with "device not connected" (Forza Horizon 2 sets a tilt callback at start and ignores the
/// result, 82C71C98)
pub fn xam_nui_unavailable(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XamNui*: no Kinect, calls fail (device not connected)");
    Ok(Outcome::Return(VOICE_NO_DEVICE))
}

/// Bytes of the Kinect status written: through the word at +0xC, the one Forza Horizon 2
/// reads back (82BF2604); the rest of the structure's layout is unknown
const NUI_STATUS_BYTES: u32 = 0x10;

/// XamNuiGetDeviceStatus(status*): no Kinect is attached (a zeroed status)
pub fn xam_nui_get_device_status(call: &mut Call) -> Result<Outcome, Failure> {
    let status = call.argument_u32(0);
    call.memory
        .write_bytes(status, &[0; NUI_STATUS_BYTES as usize])?;
    call.kernel
        .note_once("XamNuiGetDeviceStatus: no Kinect (zeroed status)");
    Ok(Outcome::Return(0))
}

/// XamVoiceHeadsetPresent(voice) → FALSE: no headset
pub fn xam_voice_headset_present(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// XamVoiceClose(voice) / XamVoiceSubmitPacket(voice, ...): no voice object is ever made
/// (`xam_voice_create` fails), nothing to close or send → 0
pub fn xam_voice_nothing(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XamVoiceClose/XamVoiceSubmitPacket: no voice, nothing done");
    Ok(Outcome::Return(0))
}
