// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Process and processor queries of xboxkrnl.exe.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

/// Process types (assumption: titles run as type 1, the system as 2; to confirm by behaviour)
pub(crate) const PROCESS_TYPE_TITLE: u64 = 1;

pub fn ke_get_current_process_type(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(PROCESS_TYPE_TITLE))
}

/// ExRegisterTitleTerminateNotification(registration*, create): the title's callback for its
/// own termination. Titles are never terminated from outside here, so the callback is never
/// called; the registration is accepted (no return value).
pub fn ex_register_title_terminate_notification(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.note_once(
        "ExRegisterTitleTerminateNotification: accepted, never called (no title termination)",
    );
    Ok(Outcome::Return(0))
}

/// The exception code MSVC raises to name a thread (a debugger catches it; ignored when none)
const NAME_THREAD_EXCEPTION: u32 = 0x406D_1388;
/// EXCEPTION_RECORD: code (+0), number of parameters (+16), parameters (+20, 4 bytes each);
/// a thread name's parameters: 0x1000, the name (char*), the thread id
const RECORD_PARAMETERS: u32 = 20;

/// RtlRaiseException(EXCEPTION_RECORD*): thread names (Fable II) are noted and execution
/// goes on, as without a debugger; any other exception stops the run with its code
pub fn rtl_raise_exception(call: &mut Call) -> Result<Outcome, Failure> {
    let record = call.argument_u32(0);
    let code = call.memory.read_u32(record)?;
    if code != NAME_THREAD_EXCEPTION {
        return Err(Failure::Unsupported(format!("exception {code:08X} raised")));
    }
    let name_at = call.memory.read_u32(record + RECORD_PARAMETERS + 4)?;
    let thread = call.memory.read_u32(record + RECORD_PARAMETERS + 8)?;
    let mut name = String::new();
    for offset in 0..64 {
        match call.memory.read_u8(name_at + offset)? {
            0 => break,
            byte => name.push(byte as char),
        }
    }
    call.kernel
        .log
        .push(format!("thread {thread:08X} named {name:?}"));
    Ok(Outcome::Return(0))
}

/// EtxProducerRegister / EtxProducerUnregister / EtxProducerLog(V): event tracing (Etx) has
/// no consumer here, so producers are accepted and their events dropped (Forza Horizon 2
/// registers one, 82C5EEB0, and ignores the result)
pub fn etx_producer(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("Etx: event tracing has no consumer, events dropped");
    Ok(Outcome::Return(0))
}

/// PsCamDeviceRequest(...): there is no Kinect camera; Forza Horizon 2 skips the camera on a
/// failed status (82C5C358)
pub fn ps_cam_device_request(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("PsCamDeviceRequest: no Kinect camera");
    Ok(Outcome::Return(
        super::super::status::DEVICE_NOT_CONNECTED as u64,
    ))
}

/// KeSetCurrentProcessType(type): the thread moves to another process type (title or system).
/// Only the title's process exists here and KeGetCurrentProcessType always answers it; the
/// change is noted once and not kept
pub fn ke_set_current_process_type(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("KeSetCurrentProcessType: the type is not kept (one title process)");
    Ok(Outcome::Return(0))
}

/// ERROR_DEVICE_NOT_CONNECTED (winerror.h)
const ERROR_DEVICE_NOT_CONNECTED: u64 = 1167;

/// XUsbcamGetState() → 0 (disconnected): NHL Legacy checks for 2 to start the USB camera
/// driver (830D6140) and for 1 to report a camera connected (82ED77A0)
pub fn x_usbcam_get_state(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.note_once("XUsbcamGetState: no USB camera");
    Ok(Outcome::Return(0))
}

/// XUsbcamSetConfig(...) → ERROR_DEVICE_NOT_CONNECTED: there is no USB camera
pub fn x_usbcam_set_config(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XUsbcamSetConfig: no USB camera, ERROR_DEVICE_NOT_CONNECTED");
    Ok(Outcome::Return(ERROR_DEVICE_NOT_CONNECTED))
}
