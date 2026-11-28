// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest memory the system itself owns: kernel variables, thread blocks, stacks. A simple bump
//! allocator over `map::SYSTEM_DATA_BASE..SYSTEM_DATA_END`; blocks are never freed yet.
//!
//! System code stubs come from the top of the range, on their own pages: data written next to
//! code would make the interpreter drop its decoded instructions on every write.

use frey_cpu::memory::MemoryFault;

use crate::memory::map::{PAGE_SIZE, SYSTEM_DATA_BASE, SYSTEM_DATA_END};
use crate::memory::GuestMemory;

/// Every block is 16-byte aligned (vector loads in guest code)
const ALIGNMENT: u32 = 16;

pub struct SystemData {
    next: u32,
    /// Lowest page taken for code; data must stay below it
    code_floor: u32,
    /// Free part of the current code pages
    code_next: u32,
    code_end: u32,
}

impl Default for SystemData {
    fn default() -> Self {
        Self {
            next: SYSTEM_DATA_BASE,
            code_floor: SYSTEM_DATA_END,
            code_next: SYSTEM_DATA_END,
            code_end: SYSTEM_DATA_END,
        }
    }
}

impl SystemData {
    /// A zeroed, mapped block of `size` bytes.
    pub fn allocate(&mut self, memory: &mut GuestMemory, size: u32) -> Result<u32, MemoryFault> {
        let address = self.next.next_multiple_of(ALIGNMENT);
        let end = address
            .checked_add(size)
            .filter(|&end| end <= self.code_floor)
            .ok_or(MemoryFault {
                address,
                write: true,
            })?;
        let first_page = address & !(PAGE_SIZE - 1);
        memory.map(first_page, end - first_page)?;
        self.next = end;
        Ok(address)
    }

    /// A zeroed, mapped block for system code (stubs), on pages that hold no data.
    pub fn allocate_code(
        &mut self,
        memory: &mut GuestMemory,
        size: u32,
    ) -> Result<u32, MemoryFault> {
        let size = size.next_multiple_of(4);
        if self.code_next + size > self.code_end {
            let span = size.next_multiple_of(PAGE_SIZE);
            let base = self
                .code_floor
                .checked_sub(span)
                .filter(|&base| base >= self.next)
                .ok_or(MemoryFault {
                    address: self.code_floor,
                    write: true,
                })?;
            memory.map(base, span)?;
            self.code_floor = base;
            self.code_next = base;
            self.code_end = base + span;
        }
        let address = self.code_next;
        self.code_next += size;
        Ok(address)
    }
}
