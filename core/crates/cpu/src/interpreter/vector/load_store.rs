// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Vector loads and stores (AltiVec PEM Rev. 3, 6.x; lvlx/lvrx family: Cell Broadband Engine
//! Programming Handbook). Addresses are `(RA|0) + RB`; full-vector accesses ignore the low four
//! bits. Shared by the classic and VMX128 encodings, which differ only in the register field.

use super::lanes::{bytes, from_bytes};
use crate::interpreter::{Core, Exit};
use crate::isa::fields::{ra, rb};
use crate::memory::{Memory, MemoryFault};

const VECTOR_BYTES: u32 = 16;
const ALIGNMENT_MASK: u32 = !(VECTOR_BYTES - 1);

impl<M: Memory> Core<'_, M> {
    pub(super) fn vector_address(&self, word: u32) -> u32 {
        self.effective_address(self.gpr_or_zero(ra(word)).wrapping_add(self.gpr(rb(word))))
    }
}

pub fn load<M: Memory>(core: &mut Core<M>, address: u32) -> Result<u128, Exit> {
    Ok(u128::from_be_bytes(
        core.memory.load_array(address & ALIGNMENT_MASK)?,
    ))
}

pub fn store<M: Memory>(core: &mut Core<M>, address: u32, value: u128) -> Result<(), MemoryFault> {
    core.memory.write_u128(address & ALIGNMENT_MASK, value)
}

/// lvebx/lvehx/lvewx: the element lands in its own position; the other elements are undefined,
/// so the whole aligned block is loaded.
pub fn load_element<M: Memory>(core: &mut Core<M>, address: u32) -> Result<u128, Exit> {
    load(core, address)
}

/// stvebx/stvehx/stvewx: stores the element of `size` bytes at the address's position.
pub fn store_element<M: Memory>(
    core: &mut Core<M>,
    address: u32,
    value: u128,
    size: u32,
) -> Result<(), MemoryFault> {
    let aligned = address & !(size - 1);
    let offset = (aligned % VECTOR_BYTES) as usize;
    let bytes = bytes(value);
    core.memory
        .write(aligned, &bytes[offset..offset + size as usize])
}

/// lvsl: permute control `sh, sh+1, ... sh+15` with sh = address & 15
pub fn shift_left_control(address: u32) -> u128 {
    let shift = (address % VECTOR_BYTES) as u8;
    from_bytes(std::array::from_fn(|i| shift + i as u8))
}

/// lvsr: permute control `16-sh ... 31-sh`
pub fn shift_right_control(address: u32) -> u128 {
    let shift = (address % VECTOR_BYTES) as u8;
    from_bytes(std::array::from_fn(|i| {
        VECTOR_BYTES as u8 - shift + i as u8
    }))
}

/// lvlx: the bytes from the address to the end of its block, at the left; zeros after.
pub fn load_left<M: Memory>(core: &mut Core<M>, address: u32) -> Result<u128, Exit> {
    let offset = address % VECTOR_BYTES;
    let mut bytes = [0u8; 16];
    core.memory
        .load(address, &mut bytes[..(VECTOR_BYTES - offset) as usize])?;
    Ok(from_bytes(bytes))
}

/// lvrx: the bytes from the start of the block up to the address, at the right; zeros before.
pub fn load_right<M: Memory>(core: &mut Core<M>, address: u32) -> Result<u128, Exit> {
    let offset = (address % VECTOR_BYTES) as usize;
    let mut bytes = [0u8; 16];
    if offset != 0 {
        core.memory
            .load(address & ALIGNMENT_MASK, &mut bytes[16 - offset..])?;
    }
    Ok(from_bytes(bytes))
}

/// stvlx: the left bytes of the register, from the address to the end of its block.
pub fn store_left<M: Memory>(
    core: &mut Core<M>,
    address: u32,
    value: u128,
) -> Result<(), MemoryFault> {
    let offset = address % VECTOR_BYTES;
    let bytes = bytes(value);
    core.memory
        .write(address, &bytes[..(VECTOR_BYTES - offset) as usize])
}

/// stvrx: the right bytes of the register, from the start of the block up to the address.
pub fn store_right<M: Memory>(
    core: &mut Core<M>,
    address: u32,
    value: u128,
) -> Result<(), MemoryFault> {
    let offset = (address % VECTOR_BYTES) as usize;
    if offset == 0 {
        return Ok(());
    }
    let bytes = bytes(value);
    core.memory
        .write(address & ALIGNMENT_MASK, &bytes[16 - offset..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_controls_for_an_address() {
        assert_eq!(bytes(shift_left_control(0x1003))[0], 3);
        assert_eq!(bytes(shift_right_control(0x1003))[0], 13);
    }
}
