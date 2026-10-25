//! Guest memory: 512 MiB of physical RAM and a page table that maps the 4 GiB effective address
//! space onto it (see `map`).
//!
//! The physical array is one zeroed host allocation (the OS commits pages lazily). Virtual
//! pages are mapped explicitly by allocations; the three physical windows translate directly.
//! Accesses to unmapped pages fault, so wild pointers surface immediately instead of reading 0.

pub mod map;

use frey_cpu::memory::{Memory, MemoryFault};

use self::map::*;

/// Page table entry: physical page number + 1 (0 = unmapped)
type PageEntry = u32;

pub struct GuestMemory {
    physical: Vec<u8>,
    pages: Vec<PageEntry>,
    /// Physical pages handed out, for the bump allocator below
    physical_used: Vec<bool>,
    next_physical: usize,
}

impl Default for GuestMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl GuestMemory {
    pub fn new() -> Self {
        Self {
            physical: vec![0; PHYSICAL_SIZE],
            pages: vec![0; PAGE_COUNT],
            physical_used: vec![false; PHYSICAL_PAGE_COUNT],
            next_physical: 0,
        }
    }

    fn is_physical_window(address: u32) -> bool {
        address >= PHYSICAL_64K_BASE
    }

    /// Physical byte offset of `address`, or a fault.
    fn translate(&self, address: u32, write: bool) -> Result<usize, MemoryFault> {
        if Self::is_physical_window(address) {
            return Ok((address & PHYSICAL_MASK) as usize);
        }
        match self.pages[(address >> PAGE_SHIFT) as usize] {
            0 => Err(MemoryFault { address, write }),
            entry => {
                Ok((((entry - 1) as usize) << PAGE_SHIFT) | (address & (PAGE_SIZE - 1)) as usize)
            }
        }
    }

    /// Physical pages handed out so far
    pub fn physical_pages_used(&self) -> usize {
        self.physical_used.iter().filter(|used| **used).count()
    }

    pub fn is_mapped(&self, address: u32) -> bool {
        self.translate(address, false).is_ok()
    }

    /// Takes `count` free physical pages, contiguous; returns the first page number.
    fn allocate_physical(&mut self, count: usize) -> Option<usize> {
        let mut start = self.next_physical;
        while start + count <= PHYSICAL_PAGE_COUNT {
            match (start..start + count).find(|&page| self.physical_used[page]) {
                Some(used) => start = used + 1,
                None => {
                    self.physical_used[start..start + count].fill(true);
                    self.next_physical = start + count;
                    return Some(start);
                }
            }
        }
        None
    }

    /// Takes a contiguous, aligned physical range inside `[low, high)` (byte addresses);
    /// returns its physical address. The pages are zeroed.
    pub fn allocate_physical_range(
        &mut self,
        size: u32,
        alignment: u32,
        low: u32,
        high: u32,
    ) -> Option<u32> {
        let pages = size.div_ceil(PAGE_SIZE) as usize;
        let step = (alignment.max(PAGE_SIZE) / PAGE_SIZE) as usize;
        let first = (low.div_ceil(PAGE_SIZE) as usize).next_multiple_of(step);
        let last = ((high as u64).min(PHYSICAL_SIZE as u64) / PAGE_SIZE as u64) as usize;
        let mut start = first;
        while start + pages <= last {
            match (start..start + pages)
                .rev()
                .find(|&page| self.physical_used[page])
            {
                Some(used) => start = (used + 1).next_multiple_of(step),
                None => {
                    self.physical_used[start..start + pages].fill(true);
                    let bytes = start << PAGE_SHIFT..(start + pages) << PAGE_SHIFT;
                    self.physical[bytes].fill(0);
                    return Some((start << PAGE_SHIFT) as u32);
                }
            }
        }
        None
    }

    /// Returns a physical range to the pool.
    pub fn free_physical_range(&mut self, physical: u32, size: u32) {
        let first = (physical >> PAGE_SHIFT) as usize;
        let pages = size.div_ceil(PAGE_SIZE) as usize;
        let end = (first + pages).min(PHYSICAL_PAGE_COUNT);
        self.physical_used[first..end].fill(false);
        self.next_physical = self.next_physical.min(first);
    }

    /// Maps `size` bytes at `address` (page aligned) to fresh zeroed physical pages.
    /// Already mapped pages in the range stay as they are.
    pub fn map(&mut self, address: u32, size: u32) -> Result<(), MemoryFault> {
        let fault = MemoryFault {
            address,
            write: true,
        };
        if address % PAGE_SIZE != 0 || Self::is_physical_window(address) {
            return Err(fault);
        }
        let pages = size.div_ceil(PAGE_SIZE) as usize;
        let first = (address >> PAGE_SHIFT) as usize;
        if first + pages > PAGE_COUNT {
            return Err(fault);
        }
        let unmapped: Vec<usize> = (first..first + pages)
            .filter(|&p| self.pages[p] == 0)
            .collect();
        if unmapped.is_empty() {
            return Ok(());
        }
        let physical = self.allocate_physical(unmapped.len()).ok_or(fault)?;
        for (index, page) in unmapped.into_iter().enumerate() {
            let frame = physical + index;
            self.pages[page] = frame as PageEntry + 1;
            let start = frame << PAGE_SHIFT;
            self.physical[start..start + PAGE_SIZE as usize].fill(0);
        }
        Ok(())
    }

    /// Releases the mapping of a range (the physical pages return to the pool).
    pub fn unmap(&mut self, address: u32, size: u32) {
        let first = (address >> PAGE_SHIFT) as usize;
        let pages = size.div_ceil(PAGE_SIZE) as usize;
        for page in first..(first + pages).min(PAGE_COUNT) {
            if let Some(frame) = self.pages[page].checked_sub(1) {
                self.physical_used[frame as usize] = false;
                self.next_physical = self.next_physical.min(frame as usize);
            }
            self.pages[page] = 0;
        }
    }

    /// Copies bytes into guest memory regardless of page permissions (loader, HLE).
    pub fn write_bytes(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
        Memory::write(self, address, data)
    }

    /// Reads a NUL-terminated byte string (at most `limit` bytes).
    pub fn read_c_string(&mut self, address: u32, limit: usize) -> Result<Vec<u8>, MemoryFault> {
        let mut out = Vec::new();
        for offset in 0..limit as u32 {
            match self.read_u8(address.wrapping_add(offset))? {
                0 => break,
                byte => out.push(byte),
            }
        }
        Ok(out)
    }

    /// Calls `f(physical range)` for each page-sized piece of `[address, address + length)`.
    fn for_each_piece(
        &self,
        address: u32,
        length: usize,
        write: bool,
        mut f: impl FnMut(usize, std::ops::Range<usize>),
    ) -> Result<(), MemoryFault> {
        let mut done = 0usize;
        while done < length {
            let current = address.wrapping_add(done as u32);
            let in_page = (PAGE_SIZE - (current & (PAGE_SIZE - 1))) as usize;
            let chunk = in_page.min(length - done);
            let start = self.translate(current, write)?;
            f(done, start..start + chunk);
            done += chunk;
        }
        Ok(())
    }
}

impl Memory for GuestMemory {
    fn read(&mut self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault> {
        let mut pieces = Vec::new();
        self.for_each_piece(address, buffer.len(), false, |offset, range| {
            pieces.push((offset, range))
        })?;
        for (offset, range) in pieces {
            let length = range.len();
            buffer[offset..offset + length].copy_from_slice(&self.physical[range]);
        }
        Ok(())
    }

    fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
        let mut pieces = Vec::new();
        self.for_each_piece(address, data.len(), true, |offset, range| {
            pieces.push((offset, range))
        })?;
        for (offset, range) in pieces {
            let length = range.len();
            self.physical[range].copy_from_slice(&data[offset..offset + length]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unmapped_virtual_pages_fault() {
        let mut memory = GuestMemory::new();
        assert!(memory.read_u32(0x4000_0000).is_err());
        memory.map(0x4000_0000, SIZE_64K).unwrap();
        memory.write_u32(0x4000_FFFC, 0x1234_5678).unwrap();
        assert_eq!(memory.read_u32(0x4000_FFFC).unwrap(), 0x1234_5678);
    }

    #[test]
    fn accesses_cross_pages() {
        let mut memory = GuestMemory::new();
        memory.map(0x8200_0000, 2 * PAGE_SIZE).unwrap();
        memory
            .write_u64(0x8200_0FFC, 0x0102_0304_0506_0708)
            .unwrap();
        assert_eq!(memory.read_u64(0x8200_0FFC).unwrap(), 0x0102_0304_0506_0708);
    }

    #[test]
    fn physical_windows_alias_the_same_ram() {
        let mut memory = GuestMemory::new();
        memory.write_u32(0xA000_1000, 7).unwrap();
        assert_eq!(memory.read_u32(0xC000_1000).unwrap(), 7);
    }

    #[test]
    fn physical_ranges_are_aligned_and_disjoint() {
        let mut memory = GuestMemory::new();
        let a = memory
            .allocate_physical_range(0x1_0000, 0x1_0000, 0, u32::MAX)
            .unwrap();
        let b = memory
            .allocate_physical_range(0x1000, 0x1_0000, 0, u32::MAX)
            .unwrap();
        assert_eq!(a % 0x1_0000, 0);
        assert_eq!(b, a + 0x1_0000);
        assert!(memory
            .allocate_physical_range(PHYSICAL_SIZE as u32, 0, 0, u32::MAX)
            .is_none());
    }

    #[test]
    fn unmapping_frees_pages() {
        let mut memory = GuestMemory::new();
        memory.map(0x1000_0000, PAGE_SIZE).unwrap();
        memory.unmap(0x1000_0000, PAGE_SIZE);
        assert!(!memory.is_mapped(0x1000_0000));
    }
}
