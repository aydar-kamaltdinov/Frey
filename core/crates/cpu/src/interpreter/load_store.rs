// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Fixed-point loads and stores (PowerPC Book I v2.02, 3.3.2-3.3.7) and the reservation pair
//! lwarx/stwcx. (Book II 3.3.2).
//!
//! Effective addresses: `(RA|0) + displacement` or `(RA|0) + RB`, computed in 64 bits and used
//! as 32 bits. Update forms (`u`) write the effective address back to RA.
//!
//! Reservations are value-based: lwarx remembers the value it loaded and stwcx. stores only if
//! memory still holds it (`Memory::compare_exchange`). A store by another thread that writes the
//! same value back goes unnoticed — the usual emulator trade-off, harmless for lock loops.

use super::{Core, ExecResult, Flow};
use crate::isa::fields::{ds14, field, ra, rb, rt, simm16};
use crate::memory::{Memory, MemoryFault};
use crate::state::{cr, Reservation};

/// lswi: NB = 0 means 32 bytes
const STRING_MAX_IMMEDIATE: u32 = 32;
const REGISTER_COUNT: usize = 32;

/// How the effective address is formed.
#[derive(Clone, Copy)]
enum Address {
    Displacement,
    DisplacementDs,
    Indexed,
}

impl<M: Memory> Core<'_, M> {
    #[inline(always)]
    fn address(&self, word: u32, form: Address) -> u32 {
        let base = self.gpr_or_zero(ra(word));
        let offset = match form {
            Address::Displacement => simm16(word) as u64,
            Address::DisplacementDs => ds14(word) as u64,
            Address::Indexed => self.gpr(rb(word)),
        };
        self.effective_address(base.wrapping_add(offset))
    }

    #[inline(always)]
    fn load<const N: usize>(
        &mut self,
        word: u32,
        form: Address,
        update: bool,
        decode: fn([u8; N]) -> u64,
    ) -> ExecResult {
        let address = self.address(word, form);
        let value = decode(self.memory.load_array(address)?);
        self.set_gpr(rt(word), value);
        if update {
            self.set_gpr(ra(word), address as u64);
        }
        Ok(Flow::Next)
    }

    #[inline(always)]
    fn store(
        &mut self,
        word: u32,
        form: Address,
        update: bool,
        write: fn(&mut Core<M>, u32, u64) -> Result<(), MemoryFault>,
    ) -> ExecResult {
        let address = self.address(word, form);
        let value = self.gpr(rt(word));
        write(self, address, value)?;
        if update {
            self.set_gpr(ra(word), address as u64);
        }
        Ok(Flow::Next)
    }
}

#[inline(always)]
fn write_byte<M: Memory>(core: &mut Core<M>, address: u32, value: u64) -> Result<(), MemoryFault> {
    core.memory.write_u8(address, value as u8)
}

#[inline(always)]
fn write_half<M: Memory>(core: &mut Core<M>, address: u32, value: u64) -> Result<(), MemoryFault> {
    core.memory.write_u16(address, value as u16)
}

#[inline(always)]
fn write_word<M: Memory>(core: &mut Core<M>, address: u32, value: u64) -> Result<(), MemoryFault> {
    core.memory.write_u32(address, value as u32)
}

#[inline(always)]
fn write_doubleword<M: Memory>(
    core: &mut Core<M>,
    address: u32,
    value: u64,
) -> Result<(), MemoryFault> {
    core.memory.write_u64(address, value)
}

#[inline(always)]
fn write_half_reversed<M: Memory>(
    core: &mut Core<M>,
    address: u32,
    value: u64,
) -> Result<(), MemoryFault> {
    core.memory.write_u16(address, (value as u16).swap_bytes())
}

#[inline(always)]
fn write_word_reversed<M: Memory>(
    core: &mut Core<M>,
    address: u32,
    value: u64,
) -> Result<(), MemoryFault> {
    core.memory.write_u32(address, (value as u32).swap_bytes())
}

#[inline(always)]
fn write_doubleword_reversed<M: Memory>(
    core: &mut Core<M>,
    address: u32,
    value: u64,
) -> Result<(), MemoryFault> {
    core.memory.write_u64(address, value.swap_bytes())
}

/// Loads decode the bytes only after the complete access succeeds.
macro_rules! accesses {
    (
        $(load $load:ident => $lf:ident, $lu:literal, $decode:path;)*
        $(store $store:ident => $sf:ident, $su:literal, $write:ident;)*
    ) => {
        $(
            pub fn $load<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                core.load(word, Address::$lf, $lu, |bytes| $decode(bytes) as u64)
            }
        )*
        $(
            pub fn $store<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                core.store(word, Address::$sf, $su, $write)
            }
        )*
    };
}

accesses! {
    load lbz => Displacement, false, u8::from_be_bytes;
    load lbzu => Displacement, true, u8::from_be_bytes;
    load lhz => Displacement, false, u16::from_be_bytes;
    load lhzu => Displacement, true, u16::from_be_bytes;
    load lha => Displacement, false, i16::from_be_bytes;
    load lhau => Displacement, true, i16::from_be_bytes;
    load lwz => Displacement, false, u32::from_be_bytes;
    load lwzu => Displacement, true, u32::from_be_bytes;
    load ld => DisplacementDs, false, u64::from_be_bytes;
    load ldu => DisplacementDs, true, u64::from_be_bytes;
    load lwa => DisplacementDs, false, i32::from_be_bytes;
    load lbzx => Indexed, false, u8::from_be_bytes;
    load lbzux => Indexed, true, u8::from_be_bytes;
    load lhzx => Indexed, false, u16::from_be_bytes;
    load lhzux => Indexed, true, u16::from_be_bytes;
    load lhax => Indexed, false, i16::from_be_bytes;
    load lhaux => Indexed, true, i16::from_be_bytes;
    load lwzx => Indexed, false, u32::from_be_bytes;
    load lwzux => Indexed, true, u32::from_be_bytes;
    load lwax => Indexed, false, i32::from_be_bytes;
    load lwaux => Indexed, true, i32::from_be_bytes;
    load ldx => Indexed, false, u64::from_be_bytes;
    load ldux => Indexed, true, u64::from_be_bytes;
    load lhbrx => Indexed, false, u16::from_le_bytes;
    load lwbrx => Indexed, false, u32::from_le_bytes;
    load ldbrx => Indexed, false, u64::from_le_bytes;
    store stb => Displacement, false, write_byte;
    store stbu => Displacement, true, write_byte;
    store sth => Displacement, false, write_half;
    store sthu => Displacement, true, write_half;
    store stw => Displacement, false, write_word;
    store stwu => Displacement, true, write_word;
    store std => DisplacementDs, false, write_doubleword;
    store stdu => DisplacementDs, true, write_doubleword;
    store stbx => Indexed, false, write_byte;
    store stbux => Indexed, true, write_byte;
    store sthx => Indexed, false, write_half;
    store sthux => Indexed, true, write_half;
    store stwx => Indexed, false, write_word;
    store stwux => Indexed, true, write_word;
    store stdx => Indexed, false, write_doubleword;
    store stdux => Indexed, true, write_doubleword;
    store sthbrx => Indexed, false, write_half_reversed;
    store stwbrx => Indexed, false, write_word_reversed;
    store stdbrx => Indexed, false, write_doubleword_reversed;
}

// Multiple and string

pub fn lmw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let mut address = core.address(word, Address::Displacement);
    for register in rt(word)..REGISTER_COUNT {
        let value = core.memory.read_u32(address)?;
        core.set_gpr(register, value as u64);
        address = address.wrapping_add(4);
    }
    Ok(Flow::Next)
}

pub fn stmw<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let mut address = core.address(word, Address::Displacement);
    for register in rt(word)..REGISTER_COUNT {
        core.memory.write_u32(address, core.gpr(register) as u32)?;
        address = address.wrapping_add(4);
    }
    Ok(Flow::Next)
}

/// Loads `count` bytes into consecutive registers, 4 per register, high byte first; the last
/// register is padded with zeros. Registers wrap from r31 to r0.
fn load_string<M: Memory>(core: &mut Core<M>, word: u32, address: u32, count: u32) -> ExecResult {
    let mut register = rt(word);
    let mut value = 0u64;
    for index in 0..count {
        let byte = core.memory.read_u8(address.wrapping_add(index))? as u64;
        let position = index % 4;
        value |= byte << (24 - 8 * position);
        if position == 3 || index + 1 == count {
            core.set_gpr(register, value);
            register = (register + 1) % REGISTER_COUNT;
            value = 0;
        }
    }
    Ok(Flow::Next)
}

fn store_string<M: Memory>(core: &mut Core<M>, word: u32, address: u32, count: u32) -> ExecResult {
    let mut register = rt(word);
    for index in 0..count {
        let position = index % 4;
        let byte = (core.gpr(register) >> (24 - 8 * position)) as u8;
        core.memory.write_u8(address.wrapping_add(index), byte)?;
        if position == 3 {
            register = (register + 1) % REGISTER_COUNT;
        }
    }
    Ok(Flow::Next)
}

fn immediate_count(word: u32) -> u32 {
    match field(word, 11, 5) {
        0 => STRING_MAX_IMMEDIATE,
        count => count,
    }
}

pub fn lswi<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let address = core.effective_address(core.gpr_or_zero(ra(word)));
    load_string(core, word, address, immediate_count(word))
}

pub fn lswx<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let address = core.address(word, Address::Indexed);
    load_string(core, word, address, core.state.xer.byte_count as u32)
}

pub fn stswi<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let address = core.effective_address(core.gpr_or_zero(ra(word)));
    store_string(core, word, address, immediate_count(word))
}

pub fn stswx<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    let address = core.address(word, Address::Indexed);
    store_string(core, word, address, core.state.xer.byte_count as u32)
}

// Reservations

fn load_reserved<M: Memory>(core: &mut Core<M>, word: u32, size: usize) -> ExecResult {
    let address = core.address(word, Address::Indexed);
    // The generation before the value: a store-conditional of another thread that succeeds
    // between the two then fails this one (read after, it slipped through)
    let generation = crate::state::reservation_generation();
    let value = match size {
        4 => u32::from_be_bytes(core.memory.load_array(address)?) as u64,
        _ => u64::from_be_bytes(core.memory.load_array(address)?),
    };
    core.state.reservation = Reservation {
        address,
        size: size as u32,
        value,
        generation,
    };
    core.set_gpr(rt(word), value);
    Ok(Flow::Next)
}

fn store_conditional<M: Memory>(core: &mut Core<M>, word: u32, size: usize) -> ExecResult {
    let address = core.address(word, Address::Indexed);
    let value = core.gpr(rt(word));
    let stored = match core.state.reservation.take() {
        Some(reservation)
            if reservation.address == address
                && reservation.size as usize == size
                && reservation.generation == crate::state::reservation_generation() =>
        {
            let new = if size == 4 {
                value & 0xFFFF_FFFF
            } else {
                value
            };
            let stored = core
                .memory
                .compare_exchange(address, size, reservation.value, new)?;
            if stored {
                crate::state::lose_reservations();
            }
            stored
        }
        _ => false,
    };
    let mut field = if stored { cr::EQ } else { 0 };
    if core.state.xer.so {
        field |= cr::SO;
    }
    core.state.set_cr_field(0, field);
    Ok(Flow::Next)
}

pub fn lwarx<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    load_reserved(core, word, 4)
}

pub fn ldarx<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    load_reserved(core, word, 8)
}

pub fn stwcx<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    store_conditional(core, word, 4)
}

pub fn stdcx<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
    store_conditional(core, word, 8)
}
