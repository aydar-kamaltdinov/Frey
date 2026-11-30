// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Thread-local storage functions of xboxkrnl.exe: slot values live in the calling thread's TLS
//! block in guest memory (see `kernel::tls`), where titles also access them inline.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use crate::kernel::layout::pcr;
use crate::kernel::scheduler::ThreadStatus;
use crate::kernel::tls::Tls;

impl Call<'_> {
    /// `TlsData` of the calling thread
    fn tls_data(&mut self) -> Result<u32, Failure> {
        let pcr_address = self.state.gpr[13] as u32;
        Ok(self.memory.read_u32(pcr_address + pcr::TLS_DATA)?)
    }
}

pub fn ke_tls_alloc(call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(call.kernel.tls.allocate() as u64))
}

/// KeTlsFree(slot) → whether it was allocated; the slot's value is cleared in every thread
/// (`Tls::free`). Fallout: New Vegas frees and reallocates slots while loading a save, then
/// makes a per-thread object where its slot reads 0 (8229CED4): a stale pointer from the
/// slot's last user crashed it.
pub fn ke_tls_free(call: &mut Call) -> Result<Outcome, Failure> {
    let slot = call.argument_u32(0);
    let blocks = call
        .kernel
        .scheduler
        .threads
        .iter()
        .filter(|thread| !matches!(thread.status, ThreadStatus::Exited(_)))
        .map(|thread| thread.block.tls_data);
    let freed = call.kernel.tls.free(slot, call.memory, blocks)?;
    Ok(Outcome::Return(freed as u64))
}

pub fn ke_tls_get_value(call: &mut Call) -> Result<Outcome, Failure> {
    let slot = call.argument_u32(0);
    if !call.kernel.tls.is_allocated(slot) {
        return Ok(Outcome::Return(0));
    }
    let tls_data = call.tls_data()?;
    Ok(Outcome::Return(
        call.memory.read_u32(Tls::slot_address(tls_data, slot))? as u64,
    ))
}

pub fn ke_tls_set_value(call: &mut Call) -> Result<Outcome, Failure> {
    let slot = call.argument_u32(0);
    let value = call.argument_u32(1);
    if !call.kernel.tls.is_allocated(slot) {
        return Ok(Outcome::Return(0));
    }
    let tls_data = call.tls_data()?;
    call.memory
        .write_u32(Tls::slot_address(tls_data, slot), value)?;
    Ok(Outcome::Return(1))
}
