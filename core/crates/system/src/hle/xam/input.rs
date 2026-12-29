// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Controller functions of xam.xex over `kernel::input`. XInput structures and errors from the
//! public Microsoft XInput documentation; the XAM forms take an extra flags argument after the
//! user index (NFS 8261CDA8: XamInputSetState(user 0, flags 0, XINPUT_VIBRATION*)).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

pub(crate) const ERROR_SUCCESS: u64 = 0;
pub(crate) const ERROR_DEVICE_NOT_CONNECTED: u64 = 0x48F;
/// No keystroke queued (ERROR_EMPTY)
pub(crate) const ERROR_EMPTY: u64 = 0x10D2;
/// XINPUT_CAPABILITIES (20 bytes, big-endian): Type=1, SubType=1, Flags=0,
/// Buttons=0xF3FF, Triggers=0xFF/0xFF, Thumbs=[-64; 4] (0xFFC0), Vibration=0xFFFF/0xFFFF
const CAPABILITIES_BYTES: [u8; 20] = [
    1, 1, 0, 0, 0xF3, 0xFF, 0xFF, 0xFF, 0xFF, 0xC0, 0xFF, 0xC0, 0xFF, 0xC0, 0xFF, 0xC0, 0xFF, 0xFF,
    0xFF, 0xFF,
];

pub(crate) fn write_capabilities(
    memory: &mut crate::memory::GuestMemory,
    out: u32,
) -> Result<(), frey_cpu::memory::MemoryFault> {
    memory.write_bytes(out, &CAPABILITIES_BYTES)
}

fn connected(call: &Call, user: u32) -> bool {
    call.kernel
        .input
        .connected
        .get(user as usize)
        .copied()
        .unwrap_or(false)
}

/// XamInputGetState(user, flags, XINPUT_STATE*)
pub fn xam_input_get_state(call: &mut Call) -> Result<Outcome, Failure> {
    let user = call.argument_u32(0);
    if !connected(call, user) {
        return Ok(Outcome::Return(ERROR_DEVICE_NOT_CONNECTED));
    }
    let report = call.kernel.input.pads[user as usize].state();
    call.memory.write_bytes(call.argument_u32(2), &report)?;
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamInputSetState(user, flags, XINPUT_VIBRATION*)
pub fn xam_input_set_state(call: &mut Call) -> Result<Outcome, Failure> {
    let user = call.argument_u32(0);
    if !connected(call, user) {
        return Ok(Outcome::Return(ERROR_DEVICE_NOT_CONNECTED));
    }
    let speeds = call.memory.read_u32(call.argument_u32(2))?;
    call.kernel.input.pads[user as usize].request_motors(speeds);
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamInputGetCapabilities(user, flags, XINPUT_CAPABILITIES*)
pub fn xam_input_get_capabilities(call: &mut Call) -> Result<Outcome, Failure> {
    let user = call.argument_u32(0);
    let out = call.argument_u32(2);
    if !connected(call, user) {
        return Ok(Outcome::Return(ERROR_DEVICE_NOT_CONNECTED));
    }
    write_capabilities(call.memory, out)?;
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
pub(crate) const NO_DEVICE_HRESULT: u64 = 0x8007_048F;

/// XamVoiceCreate(user, flags, HANDLE*) → HRESULT: no headset, so no voice object; Forza
/// Horizon 2 goes on without voice on a failure (82C49D7C)
pub fn xam_voice_create(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(2);
    if out != 0 {
        call.memory.write_u32(out, 0)?;
    }
    call.kernel.note_once("XamVoiceCreate: no headset, failed");
    Ok(Outcome::Return(NO_DEVICE_HRESULT))
}

/// XamNuiCamera* / XamNuiIdentity* / XamUserNui*: no Kinect is attached, every call fails
/// with "device not connected" (Forza Horizon 2 sets a tilt callback at start and ignores the
/// result, 82C71C98)
pub fn xam_nui_unavailable(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XamNui*: no Kinect, calls fail (device not connected)");
    Ok(Outcome::Return(NO_DEVICE_HRESULT))
}

/// Bytes of the Kinect status written: through the word at +0xC, the one Forza Horizon 2
/// reads back (82BF2604); the rest of the structure's layout is unknown
pub(crate) const NUI_STATUS_BYTES: u32 = 0x10;

pub(crate) fn clear_nui_status(
    memory: &mut crate::memory::GuestMemory,
    status: u32,
) -> Result<(), frey_cpu::memory::MemoryFault> {
    memory.write_bytes(status, &[0; NUI_STATUS_BYTES as usize])
}

/// XamNuiGetDeviceStatus(status*): no Kinect is attached (a zeroed status)
pub fn xam_nui_get_device_status(call: &mut Call) -> Result<Outcome, Failure> {
    let status = call.argument_u32(0);
    clear_nui_status(call.memory, status)?;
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
