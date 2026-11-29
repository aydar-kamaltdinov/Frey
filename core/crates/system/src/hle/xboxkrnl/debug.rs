// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The title's own stops and debug output: bug checks, the return to the dashboard, DbgPrint
//! and DbgBreakPoint. A retail console shows nothing for the debug calls; here they go to the
//! log, and a stop names its code and parameters instead of looking like a missing import.

use super::super::{Call, Failure, Outcome};
use frey_cpu::memory::Memory;

/// KeBugCheck(code): the title stops the console with a bug check code
pub fn ke_bug_check(call: &mut Call) -> Result<Outcome, Failure> {
    let code = call.argument_u32(0);
    Err(Failure::TitleStopped(format!("bug check {code:08X}")))
}

/// KeBugCheckEx(code, parameter 1-4)
pub fn ke_bug_check_ex(call: &mut Call) -> Result<Outcome, Failure> {
    let code = call.argument_u32(0);
    let parameters: Vec<String> = (1..5)
        .map(|index| format!("{:08X}", call.argument_u32(index)))
        .collect();
    Err(Failure::TitleStopped(format!(
        "bug check {code:08X} ({})",
        parameters.join(" ")
    )))
}

/// HalReturnToFirmware(routine): back to the dashboard or a reboot (the routine number says
/// which: halt, reboot, power cycle...)
pub fn hal_return_to_firmware(call: &mut Call) -> Result<Outcome, Failure> {
    let routine = call.argument_u32(0);
    Err(Failure::TitleStopped(format!(
        "return to firmware, routine {routine}"
    )))
}

/// DbgPrint(format, ...) → STATUS_SUCCESS: the text goes to the log
pub fn dbg_print(call: &mut Call) -> Result<Outcome, Failure> {
    let text = super::printf::format_arguments(call, 0)?;
    let text = String::from_utf8_lossy(&text);
    call.kernel
        .log
        .push(format!("DbgPrint: {}", text.trim_end()));
    Ok(Outcome::Return(0))
}

/// DbgBreakPoint(): a debugger break; none is attached, so the title goes on (noted once per
/// caller)
pub fn dbg_break_point(call: &mut Call) -> Result<Outcome, Failure> {
    let caller = call.state.lr as u32;
    call.kernel.note_once(&format!(
        "DbgBreakPoint from {caller:08X}: no debugger, went on"
    ));
    let _ = call.memory.read_u8(caller);
    Ok(Outcome::Return(0))
}

/// KeLockL2 / KeUnlockL2: L2 cache locking (a performance hint; the host's caches are its own)
/// → 0
pub fn ke_l2_lock(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// RtlCaptureContext / RtlUnwind / __C_specific_handler: structured exception handling. The
/// console's CONTEXT layout is not documented publicly and a wrong unwind would corrupt the
/// title quietly, so the run stops here with the caller and the arguments: the exception that
/// led here is then known from the first case
pub fn exception_machinery(call: &mut Call) -> Result<Outcome, Failure> {
    let arguments: Vec<String> = (0..4)
        .map(|index| format!("{:08X}", call.argument_u32(index)))
        .collect();
    Err(Failure::Unsupported(format!(
        "structured exception handling (RtlCaptureContext/RtlUnwind/__C_specific_handler), not implemented: arguments {} from {:08X}",
        arguments.join(" "),
        call.state.lr as u32
    )))
}
