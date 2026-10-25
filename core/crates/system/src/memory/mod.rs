//! Guest memory: 512 MiB of physical RAM and a page table that maps the 4 GiB effective address
//! space onto it (see `map`).
//!
//! The physical array is one zeroed host allocation (the OS commits pages lazily). Virtual
//! pages are mapped explicitly by allocations; the three physical windows translate directly.
//! Accesses to unmapped pages fault, so wild pointers surface immediately instead of reading 0.

pub mod map;

use frey_cpu::memory::{FastTables, Memory, MemoryFault};
use frey_gpu::bus::GpuBus;
use frey_gpu::registers::Registers;

use self::map::*;

/// Page table entry: physical page number + 1 (0 = unmapped)
type PageEntry = u32;

pub struct GuestMemory {
    physical: Vec<u8>,
    /// Debugging: a physical word whose writes are recorded (env `FREY_WATCH`, hex)
    pub watch: Option<u32>,
    /// Recorded writes to the watched word: (by GPU, value)
    pub watch_log: Vec<(bool, u32)>,
    /// The GPU register file behind the MMIO window (`map::GPU_REGISTERS_BASE`)
    pub gpu_registers: Registers,
    pages: Vec<PageEntry>,
    /// Physical pages handed out, for the bump allocator below
    physical_used: Vec<bool>,
    next_physical: usize,
    /// Physical pages holding code the interpreter decoded (`Memory::watch_code`)
    /// Per physical page: PAGE_CODE (decoded by the CPU), PAGE_GPU (a GPU resource is made
    /// from it). Stores to flagged pages take the slow path (`Memory::fast_tables`).
    page_flags: Vec<u8>,
    /// GPU resource pages written since the renderer last looked (`GpuBus::take_dirty`)
    gpu_dirty: Vec<bool>,
    /// Changes when a code page is written or remapped (`Memory::code_epoch`)
    code_epoch: u64,
}

impl Default for GuestMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl GuestMemory {
    pub fn new() -> Self {
        let mut memory = Self {
            physical: vec![0; PHYSICAL_SIZE],
            watch: std::env::var("FREY_WATCH")
                .ok()
                .and_then(|text| u32::from_str_radix(text.trim_start_matches("0x"), 16).ok()),
            watch_log: Vec::new(),
            gpu_registers: Registers::default(),
            pages: vec![0; PAGE_COUNT],
            physical_used: vec![false; PHYSICAL_PAGE_COUNT],
            next_physical: 0,
            page_flags: vec![0; PHYSICAL_PAGE_COUNT],
            gpu_dirty: vec![false; PHYSICAL_PAGE_COUNT],
            code_epoch: 0,
        };
        // The physical windows translate arithmetically; their page table entries serve only
        // generated code, which looks up every address the same way (`fast_tables`)
        for page in (PHYSICAL_64K_BASE >> PAGE_SHIFT) as usize..PAGE_COUNT {
            let physical = window_to_physical((page << PAGE_SHIFT) as u32);
            memory.pages[page] = (physical >> PAGE_SHIFT) + 1;
        }
        memory
    }

    #[inline(always)]
    fn is_physical_window(address: u32) -> bool {
        address >= PHYSICAL_64K_BASE
    }

    /// Physical byte offset of `address`, or a fault.
    #[inline(always)]
    fn translate(&self, address: u32, write: bool) -> Result<usize, MemoryFault> {
        if Self::is_physical_window(address) {
            return Ok(window_to_physical(address) as usize);
        }
        match self.pages[(address >> PAGE_SHIFT) as usize] {
            0 => Err(MemoryFault { address, write }),
            entry => {
                Ok((((entry - 1) as usize) << PAGE_SHIFT) | (address & (PAGE_SIZE - 1)) as usize)
            }
        }
    }

    /// Notes a write to physical bytes `start..start + length`: decoded code there is stale.
    #[inline(always)]
    fn touch(&mut self, start: usize, length: usize) {
        let first = start >> PAGE_SHIFT;
        let last = (start + length.max(1) - 1) >> PAGE_SHIFT;
        if self.page_flags[first] | self.page_flags[last] != 0 {
            self.flagged_write(first..last + 1);
        }
    }

    /// `touch` for an access inside one page (the fast paths).
    #[inline(always)]
    fn touch_page(&mut self, start: usize) {
        let page = start >> PAGE_SHIFT;
        if self.page_flags[page] != 0 {
            self.flagged_write(page..page + 1);
        }
    }

    /// A write to flagged pages: code there is stale, GPU resources made from them dirty.
    #[cold]
    fn flagged_write(&mut self, pages: std::ops::Range<usize>) {
        let mut code = false;
        for page in pages {
            let flags = self.page_flags[page];
            code |= flags & PAGE_CODE != 0;
            if flags & PAGE_GPU != 0 {
                self.gpu_dirty[page] = true;
            }
        }
        if code {
            self.code_changed();
        }
    }

    /// Drops all code marks; the decode cache re-marks pages as it decodes them again.
    #[cold]
    fn code_changed(&mut self) {
        self.code_epoch += 1;
        for flags in &mut self.page_flags {
            *flags &= !PAGE_CODE;
        }
    }

    /// Notes a change to physical pages `range` (zeroing, freeing).
    fn touch_pages(&mut self, range: std::ops::Range<usize>) {
        if self.page_flags[range.clone()]
            .iter()
            .any(|&flags| flags != 0)
        {
            self.flagged_write(range);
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
                    self.touch_pages(start..start + pages);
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
            self.touch_pages(frame..frame + 1);
            let start = frame << PAGE_SHIFT;
            self.physical[start..start + PAGE_SIZE as usize].fill(0);
        }
        Ok(())
    }

    /// Releases the mapping of a range (the physical pages return to the pool).
    pub fn unmap(&mut self, address: u32, size: u32) {
        let first = (address >> PAGE_SHIFT) as usize;
        let pages = size.div_ceil(PAGE_SIZE) as usize;
        let windows = (PHYSICAL_64K_BASE >> PAGE_SHIFT) as usize;
        for page in first..(first + pages).min(windows) {
            if let Some(frame) = self.pages[page].checked_sub(1) {
                self.touch_pages(frame as usize..frame as usize + 1);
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
}

/// Whether `address` falls in the GPU register window: a cheap range test so ordinary accesses
/// stay on the direct path (decision F8).
#[inline(always)]
fn is_gpu_register(address: u32) -> bool {
    address.wrapping_sub(GPU_REGISTERS_BASE) < GPU_REGISTERS_SIZE
}

impl GuestMemory {
    /// MMIO access: whole aligned registers only
    fn gpu_register_access(
        &mut self,
        address: u32,
        length: usize,
        write: bool,
    ) -> Result<u32, MemoryFault> {
        if length != 4 || address % 4 != 0 {
            return Err(MemoryFault { address, write });
        }
        Ok((address - GPU_REGISTERS_BASE) / 4)
    }
}

/// A GPU address as a physical offset (`frey_gpu::bus::physical_address`).
fn gpu_address(address: u32) -> usize {
    frey_gpu::bus::physical_address(address) as usize
}

/// Page flags (`GuestMemory::page_flags`)
const PAGE_CODE: u8 = 1 << 0;
const PAGE_GPU: u8 = 1 << 1;

impl GpuBus for GuestMemory {
    fn read_physical(&mut self, physical: u32) -> u32 {
        let start = gpu_address(physical);
        u32::from_be_bytes(self.physical[start..start + 4].try_into().unwrap())
    }

    fn write_physical(&mut self, physical: u32, value: u32) {
        if self.watch == Some(physical & PHYSICAL_MASK & !3) {
            self.watch_log.push((true, value));
        }
        let start = gpu_address(physical);
        self.touch(start, 4);
        self.physical[start..start + 4].copy_from_slice(&value.to_be_bytes());
    }

    fn registers(&mut self) -> &mut Registers {
        &mut self.gpu_registers
    }

    fn read_bytes(&mut self, physical: u32, out: &mut [u8]) {
        let start = gpu_address(physical);
        let end = (start + out.len()).min(PHYSICAL_SIZE);
        out[..end - start].copy_from_slice(&self.physical[start..end]);
        out[end - start..].fill(0);
    }

    fn watch(&mut self, physical: u32, length: u32) {
        let start = gpu_address(physical);
        let end = (start + length.max(1) as usize).min(PHYSICAL_SIZE);
        for page in start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT {
            self.page_flags[page] |= PAGE_GPU;
            self.gpu_dirty[page] = false;
        }
    }

    fn take_dirty(&mut self, physical: u32, length: u32) -> bool {
        let start = gpu_address(physical);
        let end = (start + length.max(1) as usize).min(PHYSICAL_SIZE);
        let mut dirty = false;
        for page in start >> PAGE_SHIFT..=(end - 1) >> PAGE_SHIFT {
            dirty |= std::mem::take(&mut self.gpu_dirty[page]);
        }
        dirty
    }

    fn write_bytes(&mut self, physical: u32, data: &[u8]) {
        let start = gpu_address(physical);
        let end = (start + data.len()).min(PHYSICAL_SIZE);
        let first = start >> PAGE_SHIFT;
        let last = (end.max(start + 1) - 1) >> PAGE_SHIFT;
        self.touch_pages(first..last + 1);
        self.physical[start..end].copy_from_slice(&data[..end - start]);
    }
}

impl GuestMemory {
    /// Copies guest bytes at `address` into `buffer`, page by page, without allocating.
    fn read_slow(&self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault> {
        let mut done = 0usize;
        while done < buffer.len() {
            let current = address.wrapping_add(done as u32);
            let in_page = (PAGE_SIZE - (current & (PAGE_SIZE - 1))) as usize;
            let chunk = in_page.min(buffer.len() - done);
            let start = self.translate(current, false)?;
            buffer[done..done + chunk].copy_from_slice(&self.physical[start..start + chunk]);
            done += chunk;
        }
        Ok(())
    }

    fn write_slow(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
        // Translate every page first so a fault leaves memory unchanged
        let mut done = 0usize;
        while done < data.len() {
            let current = address.wrapping_add(done as u32);
            let in_page = (PAGE_SIZE - (current & (PAGE_SIZE - 1))) as usize;
            self.translate(current, true)?;
            done += in_page.min(data.len() - done);
        }
        let mut done = 0usize;
        while done < data.len() {
            let current = address.wrapping_add(done as u32);
            let in_page = (PAGE_SIZE - (current & (PAGE_SIZE - 1))) as usize;
            let chunk = in_page.min(data.len() - done);
            let start = self.translate(current, true)?;
            self.touch(start, chunk);
            self.physical[start..start + chunk].copy_from_slice(&data[done..done + chunk]);
            done += chunk;
        }
        Ok(())
    }

    /// Debugging aid (`FREY_WATCH`): records CPU writes covering the watched word.
    #[cold]
    fn record_watch(&mut self, address: u32, data: &[u8]) {
        let Some(watch) = self.watch else { return };
        for (offset, word) in data.chunks_exact(4).enumerate() {
            let target = address.wrapping_add(4 * offset as u32);
            if Self::is_physical_window(target) && window_to_physical(target) & !3 == watch
                || self.translate(target, false).ok() == Some(watch as usize)
            {
                self.watch_log
                    .push((false, u32::from_be_bytes(word.try_into().unwrap())));
            }
        }
    }

    /// Fixed-size read on the direct path (decision F8): one translation when the access stays
    /// in a page, no buffers.
    #[inline(always)]
    fn read_array<const N: usize>(&mut self, address: u32) -> Result<[u8; N], MemoryFault> {
        let mut bytes = [0u8; N];
        if is_gpu_register(address) {
            Memory::read(self, address, &mut bytes)?;
            return Ok(bytes);
        }
        if (address & (PAGE_SIZE - 1)) as usize + N <= PAGE_SIZE as usize {
            let start = self.translate(address, false)?;
            bytes.copy_from_slice(&self.physical[start..start + N]);
        } else {
            self.read_slow(address, &mut bytes)?;
        }
        Ok(bytes)
    }

    #[inline(always)]
    fn write_array<const N: usize>(
        &mut self,
        address: u32,
        bytes: [u8; N],
    ) -> Result<(), MemoryFault> {
        if is_gpu_register(address) || self.watch.is_some() {
            return Memory::write(self, address, &bytes);
        }
        if (address & (PAGE_SIZE - 1)) as usize + N <= PAGE_SIZE as usize {
            let start = self.translate(address, true)?;
            self.touch_page(start);
            self.physical[start..start + N].copy_from_slice(&bytes);
            Ok(())
        } else {
            self.write_slow(address, &bytes)
        }
    }
}

impl Memory for GuestMemory {
    fn watch_code(&mut self, address: u32) {
        if let Ok(start) = self.translate(address, false) {
            self.page_flags[start >> PAGE_SHIFT] |= PAGE_CODE;
        }
    }

    #[inline(always)]
    fn code_epoch(&self) -> u64 {
        self.code_epoch
    }

    fn fast_tables(&mut self) -> Option<FastTables> {
        // The write watch sees every CPU store only through `write`
        if self.watch.is_some() {
            return None;
        }
        Some(FastTables {
            pages: self.pages.as_ptr(),
            physical: self.physical.as_mut_ptr(),
            code_pages: self.page_flags.as_ptr(),
        })
    }

    fn read(&mut self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault> {
        if is_gpu_register(address) {
            let register = self.gpu_register_access(address, buffer.len(), false)?;
            buffer.copy_from_slice(&self.gpu_registers.get(register).to_be_bytes());
            return Ok(());
        }
        if (address & (PAGE_SIZE - 1)) as usize + buffer.len() <= PAGE_SIZE as usize {
            let start = self.translate(address, false)?;
            buffer.copy_from_slice(&self.physical[start..start + buffer.len()]);
            return Ok(());
        }
        self.read_slow(address, buffer)
    }

    fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
        if is_gpu_register(address) {
            let register = self.gpu_register_access(address, data.len(), true)?;
            let value = u32::from_be_bytes(data.try_into().unwrap());
            self.gpu_registers.set(register, value);
            return Ok(());
        }
        if self.watch.is_some() {
            self.record_watch(address, data);
        }
        if (address & (PAGE_SIZE - 1)) as usize + data.len() <= PAGE_SIZE as usize {
            let start = self.translate(address, true)?;
            self.touch_page(start);
            self.physical[start..start + data.len()].copy_from_slice(data);
            return Ok(());
        }
        self.write_slow(address, data)
    }

    #[inline(always)]
    fn read_u8(&mut self, address: u32) -> Result<u8, MemoryFault> {
        self.read_array::<1>(address).map(|b| b[0])
    }

    #[inline(always)]
    fn read_u16(&mut self, address: u32) -> Result<u16, MemoryFault> {
        self.read_array(address).map(u16::from_be_bytes)
    }

    #[inline(always)]
    fn read_u32(&mut self, address: u32) -> Result<u32, MemoryFault> {
        self.read_array(address).map(u32::from_be_bytes)
    }

    #[inline(always)]
    fn read_u64(&mut self, address: u32) -> Result<u64, MemoryFault> {
        self.read_array(address).map(u64::from_be_bytes)
    }

    #[inline(always)]
    fn read_u128(&mut self, address: u32) -> Result<u128, MemoryFault> {
        self.read_array(address).map(u128::from_be_bytes)
    }

    #[inline(always)]
    fn write_u8(&mut self, address: u32, value: u8) -> Result<(), MemoryFault> {
        self.write_array(address, [value])
    }

    #[inline(always)]
    fn write_u16(&mut self, address: u32, value: u16) -> Result<(), MemoryFault> {
        self.write_array(address, value.to_be_bytes())
    }

    #[inline(always)]
    fn write_u32(&mut self, address: u32, value: u32) -> Result<(), MemoryFault> {
        self.write_array(address, value.to_be_bytes())
    }

    #[inline(always)]
    fn write_u64(&mut self, address: u32, value: u64) -> Result<(), MemoryFault> {
        self.write_array(address, value.to_be_bytes())
    }

    #[inline(always)]
    fn write_u128(&mut self, address: u32, value: u128) -> Result<(), MemoryFault> {
        self.write_array(address, value.to_be_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_to_decoded_code_change_the_code_epoch() {
        let mut memory = GuestMemory::new();
        memory.map(0x8200_0000, SIZE_64K).unwrap();
        memory.write_u32(0x8200_0000, 0x6000_0000).unwrap();
        memory.watch_code(0x8200_0000);
        let epoch = memory.code_epoch();
        // Another page: no change
        memory.write_u32(0x8200_2000, 1).unwrap();
        assert_eq!(memory.code_epoch(), epoch);
        // Same physical page through the 4K physical window alias, as the GPU would
        let physical = memory.translate(0x8200_0000, false).unwrap() as u32;
        memory.write_physical(physical + 8, 2);
        assert_ne!(memory.code_epoch(), epoch);
    }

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
    fn gpu_registers_are_reached_through_the_mmio_window() {
        let mut memory = GuestMemory::new();
        memory.write_u32(GPU_REGISTERS_BASE + 0x714, 5).unwrap();
        assert_eq!(memory.gpu_registers.get(0x1C5), 5);
        assert_eq!(memory.read_u32(GPU_REGISTERS_BASE + 0x714).unwrap(), 5);
        assert!(memory.read_u8(GPU_REGISTERS_BASE).is_err());
    }

    #[test]
    fn the_4k_window_is_one_page_higher() {
        let mut memory = GuestMemory::new();
        memory.write_u32(0xA000_2000, 9).unwrap();
        assert_eq!(memory.read_u32(0xE000_1000).unwrap(), 9);
        assert_eq!(physical_to_window(0x2000, PHYSICAL_4K_BASE), 0xE000_1000);
        assert_eq!(window_to_physical(0xE000_1000), 0x2000);
    }

    #[test]
    fn unmapping_frees_pages() {
        let mut memory = GuestMemory::new();
        memory.map(0x1000_0000, PAGE_SIZE).unwrap();
        memory.unmap(0x1000_0000, PAGE_SIZE);
        assert!(!memory.is_mapped(0x1000_0000));
    }
}
