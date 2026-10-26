//! XOVERLAPPED completion for asynchronous XAM calls (layout: XDK public documentation; all
//! fields are 32-bit on the console). Frey completes every request at once.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure};

/// XOVERLAPPED: InternalLow (result) 0, InternalHigh 4, InternalContext 8, hEvent 12, ...,
/// dwExtendedError 24
const OVERLAPPED_RESULT: u32 = 0;
const OVERLAPPED_LENGTH: u32 = 4;
const OVERLAPPED_EVENT: u32 = 12;
const OVERLAPPED_EXTENDED_ERROR: u32 = 24;
pub const ERROR_IO_PENDING: u64 = 997;

/// Completes an XOVERLAPPED at once: result, length, the event signaled.
pub fn complete_overlapped(call: &mut Call, overlapped: u32, result: u32, length: u32) -> Result<(), Failure> {
    call.memory.write_u32(overlapped + OVERLAPPED_RESULT, result)?;
    call.memory.write_u32(overlapped + OVERLAPPED_LENGTH, length)?;
    call.memory.write_u32(overlapped + OVERLAPPED_EXTENDED_ERROR, result)?;
    let event = call.memory.read_u32(overlapped + OVERLAPPED_EVENT)?;
    if event != 0 {
        if let Some(object) = call.kernel.handles.object(event) {
            crate::kernel::objects::set_signal_state(call.memory, object, 1)?;
        }
    }
    Ok(())
}

