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
    fn load(
        &mut self,
        word: u32,
        form: Address,
        update: bool,
        read: fn(&mut Core<M>, u32) -> Result<u64, MemoryFault>,
    ) -> ExecResult {
        let address = self.address(word, form);
        let value = read(self, address)?;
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

// Readers and writers by size

#[inline(always)]
fn read_byte<M: Memory>(core: &mut Core<M>, address: u32) -> Result<u64, MemoryFault> {
    core.memory.read_u8(address).map(u64::from)
}

#[inline(always)]
fn read_half<M: Memory>(core: &mut Core<M>, address: u32) -> Result<u64, MemoryFault> {
    core.memory.read_u16(address).map(u64::from)
}

#[inline(always)]
fn read_half_signed<M: Memory>(core: &mut Core<M>, address: u32) -> Result<u64, MemoryFault> {
    core.memory
        .read_u16(address)
        .map(|v| v as i16 as i64 as u64)
}

#[inline(always)]
fn read_word<M: Memory>(core: &mut Core<M>, address: u32) -> Result<u64, MemoryFault> {
    core.memory.read_u32(address).map(u64::from)
}

#[inline(always)]
fn read_word_signed<M: Memory>(core: &mut Core<M>, address: u32) -> Result<u64, MemoryFault> {
    core.memory
        .read_u32(address)
        .map(|v| v as i32 as i64 as u64)
}

#[inline(always)]
fn read_doubleword<M: Memory>(core: &mut Core<M>, address: u32) -> Result<u64, MemoryFault> {
    core.memory.read_u64(address)
}

#[inline(always)]
fn read_half_reversed<M: Memory>(core: &mut Core<M>, address: u32) -> Result<u64, MemoryFault> {
    core.memory.read_u16(address).map(|v| v.swap_bytes() as u64)
}

#[inline(always)]
fn read_word_reversed<M: Memory>(core: &mut Core<M>, address: u32) -> Result<u64, MemoryFault> {
    core.memory.read_u32(address).map(|v| v.swap_bytes() as u64)
}

#[inline(always)]
fn read_doubleword_reversed<M: Memory>(
    core: &mut Core<M>,
    address: u32,
) -> Result<u64, MemoryFault> {
    core.memory.read_u64(address).map(u64::swap_bytes)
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

/// Declares load/store handlers: `name => form, update, accessor`.
macro_rules! accesses {
    ($($kind:ident $name:ident => $form:ident, $update:literal, $access:ident;)*) => {
        $(
            pub fn $name<M: Memory>(core: &mut Core<M>, word: u32) -> ExecResult {
                core.$kind(word, Address::$form, $update, $access)
            }
        )*
    };
}

accesses! {
    load lbz => Displacement, false, read_byte;
    load lbzu => Displacement, true, read_byte;
    load lhz => Displacement, false, read_half;
    load lhzu => Displacement, true, read_half;
    load lha => Displacement, false, read_half_signed;
    load lhau => Displacement, true, read_half_signed;
    load lwz => Displacement, false, read_word;
    load lwzu => Displacement, true, read_word;
    load ld => DisplacementDs, false, read_doubleword;
    load ldu => DisplacementDs, true, read_doubleword;
    load lwa => DisplacementDs, false, read_word_signed;
    load lbzx => Indexed, false, read_byte;
    load lbzux => Indexed, true, read_byte;
    load lhzx => Indexed, false, read_half;
    load lhzux => Indexed, true, read_half;
    load lhax => Indexed, false, read_half_signed;
    load lhaux => Indexed, true, read_half_signed;
    load lwzx => Indexed, false, read_word;
    load lwzux => Indexed, true, read_word;
    load lwax => Indexed, false, read_word_signed;
    load lwaux => Indexed, true, read_word_signed;
    load ldx => Indexed, false, read_doubleword;
    load ldux => Indexed, true, read_doubleword;
    load lhbrx => Indexed, false, read_half_reversed;
    load lwbrx => Indexed, false, read_word_reversed;
    load ldbrx => Indexed, false, read_doubleword_reversed;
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
        4 => core.memory.read_u32(address)? as u64,
        _ => core.memory.read_u64(address)?,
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
