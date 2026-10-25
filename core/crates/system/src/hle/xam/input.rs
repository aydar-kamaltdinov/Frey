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
