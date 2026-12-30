// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Integer and control registers shared by CONTEXT and KTRAP_FRAME. The XNA runtime's
//! entry, register restore and system call paths establish the CONTEXT offsets. The
//! trap layout follows xkelib kernel/kePrivateStructs.h. Neither the stack header nor
//! the exception record in a trap frame belongs to the register save area.

use frey_cpu::memory::{Memory, MemoryFault};
use frey_cpu::state::{ThreadState, Xer};

use crate::memory::GuestMemory;

pub(crate) const TRAP_SIZE: u32 = 0x1C0;

/// RuntimeHost (82302F5C..82303068) copies KTRAP_FRAME, calls the kernel
/// service and re-enters with ContextFlags = 5. The frame carries integer
/// and control registers only. Floating-point and vector registers stay
/// live on this thread across the call, including the compiler's saved f14.
#[derive(Default)]
pub(crate) struct Registers {
    gpr: [u64; 32],
    pc: u32,
    msr: u64,
    lr: u64,
    ctr: u64,
    cr: u32,
    xer: Xer,
}

impl Registers {
    pub(crate) fn capture(state: &ThreadState) -> Self {
        Self {
            gpr: state.gpr,
            pc: state.pc,
            msr: state.msr,
            lr: state.lr,
            ctr: state.ctr,
            cr: state.cr,
            xer: state.xer,
        }
    }

    pub(crate) fn restore(self, state: &mut ThreadState) {
        state.gpr = self.gpr;
        state.pc = self.pc;
        state.msr = self.msr;
        state.lr = self.lr;
        state.ctr = self.ctr;
        state.cr = self.cr;
        state.xer = self.xer;
        state.reservation = Default::default();
    }
}

/// One KeEnterUserMode continuation. A dispatcher can make another
/// user call before leaving the outer transition.
pub(crate) struct Entry {
    pub(crate) caller: Registers,
    pub(crate) dispatcher: u32,
    pub(crate) trap: u32,
    pub(crate) dispatching: bool,
}

impl Entry {
    /// A user sc has advanced the PC. An access fault points at the
    /// faulting instruction. Leave nonvolatile GPRs
    /// available to the guest's dispatcher prologue, which saves them in
    /// the trap frame. r1 and r13 must address the kernel stack and PCR.
    pub(crate) fn dispatch(
        &mut self,
        memory: &mut GuestMemory,
        state: &mut ThreadState,
        return_site: u32,
        fault: Option<MemoryFault>,
    ) -> Result<(), MemoryFault> {
        store_trap(memory, self.trap, state)?;
        let record = if let Some(fault) = fault {
            // The dispatcher receives an EXCEPTION_RECORD* in r3 and the
            // complete trap in r4. The record is embedded at +0x150.
            let address = self.trap + trap::EXCEPTION.start as u32;
            let mut record = [0; trap::EXCEPTION.end - trap::EXCEPTION.start];
            record[0..4].copy_from_slice(&0xC000_0005u32.to_be_bytes());
            record[12..16].copy_from_slice(&state.pc.to_be_bytes());
            record[16..20].copy_from_slice(&2u32.to_be_bytes());
            record[20..24].copy_from_slice(&u32::from(fault.write).to_be_bytes());
            record[24..28].copy_from_slice(&fault.address.to_be_bytes());
            memory.write(address, &record)?;
            address
        } else {
            0
        };
        state.gpr[1] = self.trap.into();
        state.gpr[13] = self.caller.gpr[13];
        state.gpr[3] = record.into();
        state.gpr[4] = self.trap.into();
        state.lr = return_site.into();
        state.msr = self.caller.msr;
        state.reservation = Default::default();
        state.pc = self.dispatcher;
        self.dispatching = true;
        Ok(())
    }
}

mod context {
    use std::ops::Range;

    pub const MSR: Range<usize> = 0x004..0x008;
    pub const IAR: Range<usize> = 0x008..0x00C;
    pub const LR: Range<usize> = 0x00C..0x010;
    pub const CTR: Range<usize> = 0x010..0x018;
    pub const GPR: Range<usize> = 0x018..0x118;
    pub const CR: Range<usize> = 0x118..0x11C;
    pub const XER: Range<usize> = 0x11C..0x120;
}

mod trap {
    use std::ops::Range;

    pub const GPR: Range<usize> = 0x050..0x150;
    pub const EXCEPTION: Range<usize> = 0x150..0x1A0;
    pub const CTR: Range<usize> = 0x1A0..0x1A8;
    pub const LR: Range<usize> = 0x1A8..0x1AC;
    pub const IAR: Range<usize> = 0x1AC..0x1B0;
    pub const CR: Range<usize> = 0x1B0..0x1B4;
    pub const MSR: Range<usize> = 0x1B4..0x1B8;
    pub const XER: Range<usize> = 0x1B8..0x1BC;
}

/// Read the complete register block before changing the running thread.
pub(crate) fn load_context(
    memory: &mut GuestMemory,
    address: u32,
) -> Result<Registers, MemoryFault> {
    let mut bytes = [0; context::XER.end];
    memory.read(address, &mut bytes)?;
    Ok(decode_registers(&bytes))
}

fn decode_registers(bytes: &[u8; context::XER.end]) -> Registers {
    let word = |field: std::ops::Range<usize>| u32::from_be_bytes(bytes[field].try_into().unwrap());
    let gprs = bytes[context::GPR].as_chunks::<8>().0;
    Registers {
        msr: word(context::MSR).into(),
        pc: word(context::IAR),
        lr: word(context::LR).into(),
        ctr: u64::from_be_bytes(bytes[context::CTR].try_into().unwrap()),
        gpr: std::array::from_fn(|i| u64::from_be_bytes(gprs[i])),
        cr: word(context::CR),
        xer: Xer::from_bits(word(context::XER).into()),
    }
}

pub(crate) fn store_trap(
    memory: &mut GuestMemory,
    address: u32,
    state: &ThreadState,
) -> Result<(), MemoryFault> {
    let mut frame = [0; trap::XER.end];
    for (slot, reg) in frame[trap::GPR].chunks_exact_mut(8).zip(&state.gpr) {
        slot.copy_from_slice(&reg.to_be_bytes());
    }
    frame[trap::CTR].copy_from_slice(&state.ctr.to_be_bytes());
    frame[trap::LR].copy_from_slice(&(state.lr as u32).to_be_bytes());
    frame[trap::IAR].copy_from_slice(&state.pc.to_be_bytes());
    frame[trap::CR].copy_from_slice(&state.cr.to_be_bytes());
    frame[trap::MSR].copy_from_slice(&(state.msr as u32).to_be_bytes());
    frame[trap::XER].copy_from_slice(&(state.xer.to_bits() as u32).to_be_bytes());
    for range in [trap::GPR, trap::CTR.start..trap::XER.end] {
        memory.write(address.wrapping_add(range.start as u32), &frame[range])?;
    }
    Ok(())
}

/// KeContextFromKframes takes the source trap in r3 and the destination context
/// in r4. Leave ContextFlags and the floating-point and vector areas intact.
pub(crate) fn context_from_trap(
    memory: &mut GuestMemory,
    context: u32,
    trap: u32,
) -> Result<(), MemoryFault> {
    let bytes = trap_registers(memory, trap)?;
    let start = context::MSR.start;
    memory.write(context.wrapping_add(start as u32), &bytes[start..])
}

pub(crate) fn return_from_dispatch(
    memory: &mut GuestMemory,
    trap: u32,
    state: &mut ThreadState,
) -> Result<(), MemoryFault> {
    let bytes = trap_registers(memory, trap)?;
    decode_registers(&bytes).restore(state);
    Ok(())
}

fn trap_registers(
    memory: &mut GuestMemory,
    trap: u32,
) -> Result<[u8; context::XER.end], MemoryFault> {
    let mut frame = [0; trap::XER.end];
    memory.read(trap, &mut frame)?;
    let mut bytes = [0; context::XER.end];
    bytes[context::MSR].copy_from_slice(&frame[trap::MSR]);
    bytes[context::IAR].copy_from_slice(&frame[trap::IAR]);
    bytes[context::LR].copy_from_slice(&frame[trap::LR]);
    bytes[context::CTR].copy_from_slice(&frame[trap::CTR]);
    bytes[context::GPR].copy_from_slice(&frame[trap::GPR]);
    bytes[context::CR].copy_from_slice(&frame[trap::CR]);
    bytes[context::XER].copy_from_slice(&frame[trap::XER]);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONTEXT: u32 = 0x4000_0000;
    const TRAP: u32 = CONTEXT + 0x400;

    fn memory() -> GuestMemory {
        let mut memory = GuestMemory::new();
        memory.map(CONTEXT, 0x1000).unwrap();
        memory
    }

    #[test]
    fn trap_has_two_register_areas_and_preserves_the_other_fields() {
        let mut memory = memory();
        memory.write(TRAP, &[0xA5; 0x1C0]).unwrap();
        let state = ThreadState {
            gpr: std::array::from_fn(|i| 0x1234_5678_0000_0000 + i as u64),
            ctr: 0xFEDC_BA98_7654_3210,
            lr: 0xFFFF_FFFF_8123_4000,
            pc: 0x8123_4568,
            cr: 0x1248_8421,
            msr: 0x8002,
            xer: Xer::from_bits(0xA000_0005),
            ..Default::default()
        };
        store_trap(&mut memory, TRAP, &state).unwrap();
        assert_eq!(memory.read_u64(TRAP + 0x50).unwrap(), state.gpr[0]);
        assert_eq!(memory.read_u64(TRAP + 0x68).unwrap(), state.gpr[3]);
        assert_eq!(memory.read_u64(TRAP + 0x148).unwrap(), state.gpr[31]);
        assert_eq!(memory.read_u64(TRAP + 0x1A0).unwrap(), state.ctr);
        assert_eq!(memory.read_u32(TRAP + 0x1A8).unwrap(), state.lr as u32);
        assert_eq!(memory.read_u32(TRAP + 0x1AC).unwrap(), state.pc);
        assert_eq!(memory.read_u32(TRAP + 0x1B0).unwrap(), state.cr);
        assert_eq!(memory.read_u32(TRAP + 0x1B4).unwrap(), state.msr as u32);
        assert_eq!(memory.read_u32(TRAP + 0x1B8).unwrap(), 0xA000_0005);
        for offset in [0, 0x4C, 0x150, 0x19C, 0x1BC] {
            assert_eq!(memory.read_u32(TRAP + offset).unwrap(), 0xA5A5_A5A5);
        }
    }

    #[test]
    fn returning_from_a_system_call_uses_the_edited_trap() {
        let mut memory = memory();
        let state = ThreadState {
            gpr: std::array::from_fn(|i| u64::MAX - i as u64),
            ctr: 0xCDEF_1234_5678_9ABC,
            lr: 0x8120_0000,
            pc: 0x8120_0804,
            cr: 0x1248_8421,
            msr: 0x8002,
            xer: Xer::from_bits(0xC000_0007),
            ..Default::default()
        };
        store_trap(&mut memory, TRAP, &state).unwrap();
        memory.write_u32(CONTEXT, 5).unwrap();
        memory.write_u64(CONTEXT + 0x120, 0xABCD).unwrap();
        let result = 0x1122_3344_5566_7788;
        memory.write_u64(TRAP + 0x68, result).unwrap();
        context_from_trap(&mut memory, CONTEXT, TRAP).unwrap();
        assert_eq!(memory.read_u32(CONTEXT).unwrap(), 5);
        assert_eq!(memory.read_u32(CONTEXT + 8).unwrap(), state.pc);
        assert_eq!(memory.read_u32(CONTEXT + 12).unwrap(), state.lr as u32);
        assert_eq!(memory.read_u64(CONTEXT + 32).unwrap(), state.gpr[1]);
        assert_eq!(memory.read_u64(CONTEXT + 48).unwrap(), result);
        assert_eq!(memory.read_u64(CONTEXT + 128).unwrap(), state.gpr[13]);
        assert_eq!(memory.read_u64(CONTEXT + 0x120).unwrap(), 0xABCD);
        let mut resumed = ThreadState::default();
        load_context(&mut memory, CONTEXT)
            .unwrap()
            .restore(&mut resumed);
        let mut expected = state.gpr;
        expected[3] = result;
        assert_eq!(resumed.gpr, expected);
        assert_eq!(resumed.pc, state.pc);
        assert_eq!(resumed.lr, state.lr);
        assert_eq!(resumed.ctr, state.ctr);
        assert_eq!(resumed.cr, state.cr);
        assert_eq!(resumed.msr, state.msr);
        assert_eq!(resumed.xer, state.xer);
    }

    #[test]
    fn a_context_read_fault_does_not_partially_restore_the_thread() {
        let mut memory = memory();
        let mut state = ThreadState {
            pc: 0x8120_0804,
            gpr: [42; 32],
            ..Default::default()
        };
        let result = load_context(&mut memory, CONTEXT + 0xF00)
            .map(|registers| registers.restore(&mut state));
        assert!(result.is_err());
        assert_eq!(state.pc, 0x8120_0804);
        assert_eq!(state.gpr, [42; 32]);
    }
}
