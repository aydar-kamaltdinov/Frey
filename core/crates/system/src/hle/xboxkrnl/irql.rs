// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! IRQL and spin locks of xboxkrnl.exe.
//!
//! The IRQL is the byte KPCR.CurrentIrql (xkelib); titles raise it to DPC level around short
//! critical work. A spin lock is a guest word holding its owner (the KTHREAD) while taken.
//! With the cooperative scheduler a thread can lose its quantum while holding one; a thread that
//! finds it taken retries the call on its next quantum instead of spinning.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use crate::kernel::layout::pcr;

/// IRQL levels (NT)
const DISPATCH_LEVEL: u8 = 2;

impl Call<'_> {
    fn irql_address(&self) -> u32 {
        self.state.gpr[13] as u32 + pcr::CURRENT_IRQL
    }

    /// Sets the IRQL; returns the previous one.
    fn swap_irql(&mut self, irql: u8) -> Result<u8, Failure> {
        let address = self.irql_address();
        let previous = self.memory.read_u8(address)?;
        self.memory.write_u8(address, irql)?;
        Ok(previous)
    }

    /// Takes a spin lock for the current thread; false when another thread holds it.
    /// Compare-exchange, as workers take spin locks without the kernel's lock
    /// (`system::fast_calls`).
    fn take_spin_lock(&mut self, lock: u32) -> Result<bool, Failure> {
        Ok(crate::system::fast_calls::take_spin_lock(
            self.state,
            self.memory,
            lock,
        )?)
    }

    fn release_spin_lock(&mut self, lock: u32) -> Result<(), Failure> {
        Ok(crate::system::fast_calls::release_spin_lock(
            self.state,
            self.memory,
            lock,
        )?)
    }
}

pub fn ke_raise_irql_to_dpc_level(call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(call.swap_irql(DISPATCH_LEVEL)? as u64))
}

/// KfRaiseIrql(new) → previous
pub fn kf_raise_irql(call: &mut Call) -> Result<Outcome, Failure> {
    let irql = call.argument(0) as u8;
    Ok(Outcome::Return(call.swap_irql(irql)? as u64))
}

/// KfLowerIrql(new)
pub fn kf_lower_irql(call: &mut Call) -> Result<Outcome, Failure> {
    let irql = call.argument(0) as u8;
    call.swap_irql(irql)?;
    Ok(Outcome::Return(0))
}

/// KfAcquireSpinLock(PKSPIN_LOCK) → previous IRQL
pub fn kf_acquire_spin_lock(call: &mut Call) -> Result<Outcome, Failure> {
    let lock = call.argument_u32(0);
    if !call.take_spin_lock(lock)? {
        return Ok(Outcome::Retry);
    }
    Ok(Outcome::Return(call.swap_irql(DISPATCH_LEVEL)? as u64))
}

/// KfReleaseSpinLock(PKSPIN_LOCK, previous IRQL)
pub fn kf_release_spin_lock(call: &mut Call) -> Result<Outcome, Failure> {
    let lock = call.argument_u32(0);
    let irql = call.argument(1) as u8;
    call.release_spin_lock(lock)?;
    call.swap_irql(irql)?;
    Ok(Outcome::Return(0))
}

/// KeAcquireSpinLockAtRaisedIrql(PKSPIN_LOCK)
pub fn ke_acquire_spin_lock_at_raised_irql(call: &mut Call) -> Result<Outcome, Failure> {
    let lock = call.argument_u32(0);
    if !call.take_spin_lock(lock)? {
        return Ok(Outcome::Retry);
    }
    Ok(Outcome::Return(0))
}

/// KeTryToAcquireSpinLockAtRaisedIrql(PKSPIN_LOCK) → BOOLEAN
pub fn ke_try_to_acquire_spin_lock_at_raised_irql(call: &mut Call) -> Result<Outcome, Failure> {
    let lock = call.argument_u32(0);
    Ok(Outcome::Return(call.take_spin_lock(lock)? as u64))
}

/// KeReleaseSpinLockFromRaisedIrql(PKSPIN_LOCK)
pub fn ke_release_spin_lock_from_raised_irql(call: &mut Call) -> Result<Outcome, Failure> {
    let lock = call.argument_u32(0);
    call.release_spin_lock(lock)?;
    Ok(Outcome::Return(0))
}
