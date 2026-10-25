//! Time functions of xboxkrnl.exe (see `kernel::time`).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

/// KeQuerySystemTime(LARGE_INTEGER* out): current FILETIME
pub fn ke_query_system_time(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(0);
    let now = call.kernel.clock.system_time();
    call.memory.write_u64(out, now)?;
    Ok(Outcome::Return(0))
}

/// Counts per second of the performance counter, which is the CPU time base
pub fn ke_query_performance_frequency(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(crate::kernel::time::TIME_BASE_FREQUENCY))
}
