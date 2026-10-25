//! Process and processor queries of xboxkrnl.exe.

use super::super::{Call, Failure, Outcome};

/// Process types (assumption: titles run as type 1, the system as 2; to confirm by behaviour)
const PROCESS_TYPE_TITLE: u64 = 1;

pub fn ke_get_current_process_type(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(PROCESS_TYPE_TITLE))
}
