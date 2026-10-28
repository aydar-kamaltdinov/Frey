//! Process and processor queries of xboxkrnl.exe.

use super::super::{Call, Failure, Outcome};

/// Process types (assumption: titles run as type 1, the system as 2; to confirm by behaviour)
const PROCESS_TYPE_TITLE: u64 = 1;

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
