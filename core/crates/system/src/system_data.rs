// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest memory the system itself owns: kernel variables, thread blocks, stacks. A simple bump
//! allocator over `map::SYSTEM_DATA_BASE..SYSTEM_DATA_END`; blocks are never freed yet.
//!
//! Each distinct kernel stub gets a private page. Appending code to a page already
//! executed by any thread invalidates the entire JIT, even for an unused part of that
//! page. Clients of the same service share the stub and keep separate data blocks.

use frey_cpu::memory::MemoryFault;

use crate::memory::map::{PAGE_SIZE, SYSTEM_DATA_BASE, SYSTEM_DATA_END};
use crate::memory::GuestMemory;

/// Every block is 16-byte aligned (vector loads in guest code)
const ALIGNMENT: u32 = 16;

pub struct SystemData {
    next: u32,
    /// Lowest page taken for code; data must stay below it
    code_floor: u32,
}

impl Default for SystemData {
    fn default() -> Self {
        Self {
            next: SYSTEM_DATA_BASE,
            code_floor: SYSTEM_DATA_END,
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
        let fault = MemoryFault {
            address: self.code_floor,
            write: true,
        };
        let base = size
            .checked_next_multiple_of(PAGE_SIZE)
            .and_then(|span| self.code_floor.checked_sub(span))
            .filter(|&base| base >= self.next)
            .ok_or(fault)?;
        memory.map(base, self.code_floor - base)?;
        self.code_floor = base;
        Ok(base)
    }
}
