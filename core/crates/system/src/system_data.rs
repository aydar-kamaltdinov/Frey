//! Guest memory the system itself owns: kernel variables, thread blocks, stacks. A simple bump
//! allocator over `map::SYSTEM_DATA_BASE..SYSTEM_DATA_END`; blocks are never freed yet.

use frey_cpu::memory::MemoryFault;

use crate::memory::map::{SYSTEM_DATA_BASE, SYSTEM_DATA_END};
use crate::memory::GuestMemory;

/// Every block is 16-byte aligned (vector loads in guest code)
const ALIGNMENT: u32 = 16;

pub struct SystemData {
    next: u32,
}

impl Default for SystemData {
    fn default() -> Self {
        Self {
            next: SYSTEM_DATA_BASE,
        }
    }
}

impl SystemData {
    /// A zeroed, mapped block of `size` bytes.
    pub fn allocate(&mut self, memory: &mut GuestMemory, size: u32) -> Result<u32, MemoryFault> {
        let address = self.next.next_multiple_of(ALIGNMENT);
        let end = address
            .checked_add(size)
            .filter(|&end| end <= SYSTEM_DATA_END)
            .ok_or(MemoryFault {
                address,
                write: true,
            })?;
        let first_page = address & !(crate::memory::map::PAGE_SIZE - 1);
        memory.map(first_page, end - first_page)?;
        self.next = end;
        Ok(address)
    }
}
