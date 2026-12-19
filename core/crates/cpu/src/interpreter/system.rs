// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! System call, special registers, cache control, synchronization and the MSR.
//! Sources: PowerPC Book I (mfspr/mtspr/mfcr/mtcrf), Book II (cache, sync, time base),
//! Book III (MSR).
//!
//! Single-threaded semantics: barriers (sync, eieio, isync) and cache hints are no-ops here; the
//! system layer is responsible for memory ordering between host threads.

use super::{Core, ExecResult, Exit, Flow};
use crate::isa::fields::spr;
use crate::isa::fields::{crfd, field, ra, rb, rt};
use crate::memory::Memory;
use crate::state::{msr, TimeBaseSpr, Xer};

/// Special register numbers (Book I 3.3.14, Book II 4.1, AltiVec PEM 2.3.1)
mod spr_number {
    pub const XER: u16 = 1;
    pub const LR: u16 = 8;
    pub const CTR: u16 = 9;
    pub const VRSAVE: u16 = 256;
}

/// mfocrf/mtocrf field mask: IBM bits 12-19
const FXM_SHIFT: u32 = 12;
const FXM_WIDTH: u32 = 8;
/// sc LEV field: IBM bits 20-26
const SC_LEVEL_SHIFT: u32 = 5;
const SC_LEVEL_WIDTH: u32 = 7;
/// mtmsrd L field: IBM bit 15
const MTMSRD_L_SHIFT: u32 = 16;
/// Xenon's dcbz clears 32 bytes and dcbz128 a full 128-byte line (assumption to confirm:
/// Obsidian "Frey/05 Процессор Xenon")
const DCBZ_BYTES: u32 = 32;
const DCBZ128_BYTES: u32 = 128;

impl Exit {
    pub(crate) fn system_call(word: u32) -> Self {
        Self::SystemCall {
            level: field(word, SC_LEVEL_SHIFT, SC_LEVEL_WIDTH),
        }
    }
}

pub fn sc<M: Memory>(_core: &mut Core<M>, word: u32) -> ExecResult {
    Err(Exit::system_call(word))
}

pub fn mfspr<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let number = spr(word);
    let value = if let Some(tb) = TimeBaseSpr::from_spr(number) {
        core.state.time_base.read(tb)
    } else {
        match number {
            spr_number::XER => core.state.xer.to_bits(),
            spr_number::LR => core.state.lr,
            spr_number::CTR => core.state.ctr,
            spr_number::VRSAVE => core.state.vrsave as u64,
            _ => {
                return Err(Exit::UnknownSpecialRegister {
                    number,
                    write: false,
                })
            }
        }
    };
    core.set_gpr(rt(word), value);
    Ok(Flow::Next)
}

pub fn mtspr<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let number = spr(word);
    let value = core.gpr(rt(word));
    match number {
        spr_number::XER => core.state.xer = Xer::from_bits(value),
        spr_number::LR => core.state.lr = value,
        spr_number::CTR => core.state.ctr = value,
        spr_number::VRSAVE => core.state.vrsave = value as u32,
        _ => {
            return Err(Exit::UnknownSpecialRegister {
                number,
                write: true,
            })
        }
    }
    Ok(Flow::Next)
}

pub fn mftb<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    mfspr(core, word)
}

pub fn mfcr<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.set_gpr(rt(word), core.state.cr as u64);
    Ok(Flow::Next)
}

/// Mask of the CR bits selected by an 8-bit field mask (bit 7 = CR0).
fn field_mask(fxm: u32) -> u32 {
    (0..8)
        .filter(|field| fxm & (0x80 >> field) != 0)
        .fold(0, |mask, field| mask | (0xF000_0000 >> (field * 4)))
}

/// One-field form: only the selected field is defined; we return it with the others zero.
pub fn mfocrf<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let mask = field_mask(field(word, FXM_SHIFT, FXM_WIDTH));
    core.set_gpr(rt(word), (core.state.cr & mask) as u64);
    Ok(Flow::Next)
}

pub fn mtcrf<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let mask = field_mask(field(word, FXM_SHIFT, FXM_WIDTH));
    let value = core.gpr(rt(word)) as u32;
    core.state.cr = (core.state.cr & !mask) | (value & mask);
    Ok(Flow::Next)
}

pub fn mtocrf<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    mtcrf(core, word)
}

pub fn mcrxr<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let xer = core.state.xer;
    let value = (xer.so as u32) << 3 | (xer.ov as u32) << 2 | (xer.ca as u32) << 1;
    core.state.set_cr_field(crfd(word), value);
    core.state.xer.so = false;
    core.state.xer.ov = false;
    core.state.xer.ca = false;
    Ok(Flow::Next)
}

/// Cache hints and barriers.
pub fn no_operation<M: Memory>(_core: &mut Core<M>, _word: u32) -> ExecResult {
    Ok(Flow::Next)
}

/// sync, lwsync, eieio, isync: this thread's accesses ordered as other host threads see them
/// (guest threads run on several, `System::run_parallel`; isync after a branch on a loaded
/// value is PowerPC's acquire idiom)
pub fn storage_barrier<M: Memory>(_core: &mut Core<M>, _word: u32) -> ExecResult {
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    Ok(Flow::Next)
}

fn zero_block<M: Memory>(core: &mut Core<M>, word: u32, size: u32) -> ExecResult {
    const ZERO_LINE: [u8; DCBZ128_BYTES as usize] = [0; DCBZ128_BYTES as usize];
    let address =
        core.effective_address(core.gpr_or_zero(ra(word)).wrapping_add(core.gpr(rb(word))));
    let start = address & !(size - 1);
    core.memory.write(start, &ZERO_LINE[..size as usize])?;
    Ok(Flow::Next)
}

pub fn dcbz<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    zero_block(core, word, DCBZ_BYTES)
}

pub fn dcbz128<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    zero_block(core, word, DCBZ128_BYTES)
}

pub fn mfmsr<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    core.set_gpr(rt(word), core.state.msr);
    Ok(Flow::Next)
}

/// mtmsrd rS,1 (what games use around atomic sections) changes only EE and RI; L = 0 writes
/// the whole register.
pub fn mtmsrd<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let value = core.gpr(rt(word));
    if field(word, MTMSRD_L_SHIFT, 1) == 1 {
        core.state.msr = (core.state.msr & !msr::L1_MASK) | (value & msr::L1_MASK);
    } else {
        core.state.msr = value;
    }
    Ok(Flow::Next)
}

/// mtmsr writes the low word (32-bit MSR image) and keeps the high one.
pub fn mtmsr<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let value = core.gpr(rt(word));
    if field(word, MTMSRD_L_SHIFT, 1) == 1 {
        core.state.msr = (core.state.msr & !msr::L1_MASK) | (value & msr::L1_MASK);
    } else {
        core.state.msr = (core.state.msr & !0xFFFF_FFFF) | (value & 0xFFFF_FFFF);
    }
    Ok(Flow::Next)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_masks_select_whole_cr_fields() {
        assert_eq!(field_mask(0x80), 0xF000_0000);
        assert_eq!(field_mask(0x01), 0x0000_000F);
        assert_eq!(field_mask(0xFF), 0xFFFF_FFFF);
    }
}
