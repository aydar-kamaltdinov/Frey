//! XAM application messages (XMsgStartIORequest, XMsgInProcessCall, XMsgSendMessage): requests
//! to system "applications" by id. None of those applications exist yet, so every request
//! answers E_NOTIMPL — titles handle that as "service unavailable" (NFS asks app 0xFA, the music
//! player, for message 0x7001B and continues on its error path). Each request is logged.
//!
//! Signature from NFS 826D6688: (app id, message, OVERLAPPED*, buffer, buffer size).

use super::super::{Call, Failure, Outcome};

/// HRESULT for a request no application implements
const E_NOTIMPL: u32 = 0x8000_4001;

fn unavailable(call: &mut Call, function: &str) -> Result<Outcome, Failure> {
    let app = call.argument_u32(0);
    let message = call.argument_u32(1);
    call.kernel.log.push(format!(
        "{function}: app {app:#x} message {message:#x} -> E_NOTIMPL"
    ));
    Ok(Outcome::Return(E_NOTIMPL as u64))
}

pub fn x_msg_start_io_request(call: &mut Call) -> Result<Outcome, Failure> {
    unavailable(call, "XMsgStartIORequest")
}

pub fn x_msg_in_process_call(call: &mut Call) -> Result<Outcome, Failure> {
    unavailable(call, "XMsgInProcessCall")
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
