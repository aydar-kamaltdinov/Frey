//! System UI the title asks for (XamShow*UI). No UI is drawn: each answers at once as if the
//! player chose the default.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use super::overlapped::{complete_overlapped, ERROR_IO_PENDING};

const ERROR_SUCCESS: u64 = 0;
/// Longest message text read for the log, in characters
const TEXT_LENGTH: u32 = 512;
/// The overlapped pointer: the ninth argument, on the stack
const OVERLAPPED_ARGUMENT: usize = 8;

/// XamShowMessageBoxUI(user, title, text, button count, buttons, focus button, flags,
/// MESSAGEBOX_RESULT*, XOVERLAPPED*): the focused button is pressed at once (dwButtonPressed,
/// the result's first word); title and text are logged
pub fn xam_show_message_box_ui(call: &mut Call) -> Result<Outcome, Failure> {
    let (title, text) = (call.argument_u32(1), call.argument_u32(2));
    let (focus, result) = (call.argument_u32(5), call.argument_u32(7));
    let overlapped = call.stack_argument(OVERLAPPED_ARGUMENT)?;
    let (title, text) = (wide_text(call, title)?, wide_text(call, text)?);
    call.kernel.log.push(format!("XamShowMessageBoxUI: {title:?}: {text:?} -> button {focus}"));
    if result != 0 {
        call.memory.write_u32(result, focus)?;
    }
    if overlapped != 0 {
        complete_overlapped(call, overlapped, ERROR_SUCCESS as u32, 0)?;
        return Ok(Outcome::Return(ERROR_IO_PENDING));
    }
    Ok(Outcome::Return(ERROR_SUCCESS))
}

/// XamShowSigninUI(panes, flags): the host asks the player for a new local profile's name
/// (`kernel::profiles`); the call returns at once and the UI's notifications follow as on the
/// console: XN_SYS_UI 1 now, XN_SYS_SIGNINCHANGED and XN_SYS_UI 0 when answered
/// (`Kernel::service_signin`). Forza Horizon 2 asks after "No Profiles", 82FFCFAC
pub fn xam_show_signin_ui(call: &mut Call) -> Result<Outcome, Failure> {
    use crate::kernel::notifications::XN_SYS_UI;
    let (panes, flags) = (call.argument_u32(0), call.argument_u32(1));
    let id = call.kernel.profiles.signin.lock().unwrap_or_else(|poison| poison.into_inner()).open();
    call.kernel.log.push(format!("XamShowSigninUI: panes {panes}, flags {flags:#x}: prompt {id}"));
    if !call.kernel.profiles.prompt_open {
        call.kernel.profiles.prompt_open = true;
        call.kernel.notifications.post(call.memory, XN_SYS_UI, 1)?;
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
