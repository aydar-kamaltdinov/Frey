// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XOVERLAPPED completion for asynchronous XAM calls (layout: XDK public documentation; all
//! fields are 32-bit on the console). Frey completes every request at once.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

/// XOVERLAPPED: InternalLow (result) 0, InternalHigh 4, InternalContext 8, hEvent 12, ...,
/// dwExtendedError 24
pub(crate) const OVERLAPPED_RESULT: u32 = 0;
const OVERLAPPED_LENGTH: u32 = 4;
const OVERLAPPED_EVENT: u32 = 12;
const OVERLAPPED_EXTENDED_ERROR: u32 = 24;
pub const ERROR_IO_PENDING: u64 = 997;

/// HRESULT_FROM_WIN32: a Win32 error code as the HRESULT of its facility; success and
/// values already in HRESULT form are kept
const FACILITY_WIN32_ERROR: u32 = 0x8007_0000;
const WIN32_CODE_MASK: u32 = 0xFFFF;
const HRESULT_SEVERITY_ERROR: u32 = 0x8000_0000;

pub fn hresult_from_win32(result: u32) -> u32 {
    if result == 0 || result & HRESULT_SEVERITY_ERROR != 0 {
        result
    } else {
        FACILITY_WIN32_ERROR | (result & WIN32_CODE_MASK)
    }
}

/// Completes an XOVERLAPPED at once: result, length, the event signaled. The extended error
/// is the result as an HRESULT (XGetOverlappedExtendedError's form): Red Dead Redemption
/// (82857120) takes an empty save enumeration as finished only from 0x80070012, and a raw
/// ERROR_NO_MORE_FILES there showed "an unexpected error occurred while loading the game"
pub fn complete_overlapped(
    call: &mut Call,
    overlapped: u32,
    result: u32,
    length: u32,
) -> Result<(), Failure> {
    call.memory
        .write_u32(overlapped + OVERLAPPED_RESULT, result)?;
    call.memory
        .write_u32(overlapped + OVERLAPPED_LENGTH, length)?;
    call.memory.write_u32(
        overlapped + OVERLAPPED_EXTENDED_ERROR,
        hresult_from_win32(result),
    )?;
    let event = call.memory.read_u32(overlapped + OVERLAPPED_EVENT)?;
    if event != 0 {
        if let Some(object) = call.kernel.handles.object(event) {
            let _held = call
                .kernel
                .scheduler
                .contended
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            crate::kernel::objects::set_signal_state(call.memory, object, 1)?;
        }
    }
    Ok(())
}

/// ERROR_IO_INCOMPLETE: still pending
pub(crate) const ERROR_IO_INCOMPLETE: u32 = 996;

/// XamGetOverlappedResult(XOVERLAPPED*, DWORD* result, BOOL wait) → its status (InternalLow),
/// the result (InternalHigh) written. Every overlapped call here completes at once, so a
/// pending one is a title's own (ERROR_IO_INCOMPLETE then, whatever `wait` says)
pub fn xam_get_overlapped_result(call: &mut Call) -> Result<Outcome, Failure> {
    let (overlapped, result) = (call.argument_u32(0), call.argument_u32(1));
    let status = call.memory.read_u32(overlapped + OVERLAPPED_RESULT)?;
    if status == ERROR_IO_PENDING as u32 {
        return Ok(Outcome::Return(ERROR_IO_INCOMPLETE as u64));
    }
    if result != 0 {
        let length = call.memory.read_u32(overlapped + OVERLAPPED_LENGTH)?;
        call.memory.write_u32(result, length)?;
    }
    Ok(Outcome::Return(status as u64))
}

/// XMsgCompleteIORequest(XOVERLAPPED*, status, extended error, bytes) (xkelib _xamext.h, from
/// the SDK's xam.h): completes the request: status, bytes, extended error, the event
pub fn x_msg_complete_io_request(call: &mut Call) -> Result<Outcome, Failure> {
    let (overlapped, status, extended, bytes) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
        call.argument_u32(3),
    );
    if overlapped != 0 {
        complete_overlapped(call, overlapped, status, bytes)?;
        call.memory
            .write_u32(overlapped + OVERLAPPED_EXTENDED_ERROR, extended)?;
    }
    Ok(Outcome::Return(0))
}
