//! Content (saves, downloads) of xam.xex. No content is stored yet: enumerations are empty,
//! so titles take the "no save" path. XContentCreateEnumerator arguments (NFS 825B5910):
//! user, device id, content type, flags, item count, buffer size*, HANDLE* (XDK public docs).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use super::overlapped::{complete_overlapped, ERROR_IO_PENDING};

const ERROR_SUCCESS: u64 = 0;
const ERROR_NO_MORE_FILES: u64 = 0x12;
/// sizeof(XCONTENT_DATA): device id, content type, display name WCHAR[128], file name CHAR[42]
const CONTENT_DATA_SIZE: u32 = 0x134;
/// Bytes of the object an enumeration handle names (no state: every enumeration is empty)
const ENUMERATOR_OBJECT_SIZE: u32 = 16;

/// XamContentCreateEnumerator(user, device, type, flags, items, PDWORD buffer size, PHANDLE)
pub fn xam_content_create_enumerator(call: &mut Call) -> Result<Outcome, Failure> {
    let items = call.argument_u32(4);
    let size_out = call.argument_u32(5);
    let handle_out = call.argument_u32(6);
    if size_out != 0 {
        call.memory.write_u32(size_out, items * CONTENT_DATA_SIZE)?;
    }
    let object = call.data.allocate(call.memory, ENUMERATOR_OBJECT_SIZE)?;
    let handle = call.kernel.handles.insert(object);
    call.memory.write_u32(handle_out, handle)?;
    const NOTE: &str = "content: no saves or downloads stored (enumerations are empty)";
    call.kernel.note_once(NOTE);
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamEnumerate(HANDLE, flags, buffer, size, PDWORD items returned, XOVERLAPPED*)
pub fn xam_enumerate(call: &mut Call) -> Result<Outcome, Failure> {
    let returned = call.argument_u32(4);
    let overlapped = call.argument_u32(5);
    if returned != 0 {
        call.memory.write_u32(returned, 0)?;
    }
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_NO_MORE_FILES as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_NO_MORE_FILES))
}

/// The storage device every content request goes to (one hard drive)
pub const HARD_DRIVE_DEVICE: u32 = 1;

/// XamShowDeviceSelectorUI(user, content type, flags, bytes requested, XCONTENTDEVICEID*,
/// XOVERLAPPED*) (NFS 825B5D1C): no UI; the hard drive is chosen at once.
pub fn xam_show_device_selector_ui(call: &mut Call) -> Result<Outcome, Failure> {
    let device_out = call.argument_u32(4);
    let overlapped = call.argument_u32(5);
    call.memory.write_u32(device_out, HARD_DRIVE_DEVICE)?;
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_SUCCESS as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

const ERROR_DEVICE_NOT_CONNECTED: u64 = 0x48F;

/// XamContentGetDeviceState(device id, XOVERLAPPED*) → ERROR_SUCCESS when it is present
pub fn xam_content_get_device_state(call: &mut Call) -> Result<Outcome, Failure> {
    let device = call.argument_u32(0);
    let overlapped = call.argument_u32(1);
    let result = if device == HARD_DRIVE_DEVICE {
        ERROR_SUCCESS
    } else {
        ERROR_DEVICE_NOT_CONNECTED
    };
    if overlapped != 0 {
        complete_overlapped(call, overlapped, result as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(result))
}
