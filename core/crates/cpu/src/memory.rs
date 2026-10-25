//! Guest memory as the CPU sees it: 32-bit effective addresses, big-endian data.
//!
//! The system layer implements this over the console's address space (and later a fastmem
//! mapping for the JIT); tests use a flat buffer.

/// An access the memory refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryFault {
    pub address: u32,
    pub write: bool,
}

pub trait Memory {
    fn read(&mut self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault>;
    fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault>;

    fn read_u8(&mut self, address: u32) -> Result<u8, MemoryFault> {
        let mut bytes = [0; 1];
        self.read(address, &mut bytes)?;
        Ok(bytes[0])
    }

    fn read_u16(&mut self, address: u32) -> Result<u16, MemoryFault> {
        let mut bytes = [0; 2];
        self.read(address, &mut bytes)?;
        Ok(u16::from_be_bytes(bytes))
    }

    fn read_u32(&mut self, address: u32) -> Result<u32, MemoryFault> {
        let mut bytes = [0; 4];
        self.read(address, &mut bytes)?;
        Ok(u32::from_be_bytes(bytes))
    }

    fn read_u64(&mut self, address: u32) -> Result<u64, MemoryFault> {
        let mut bytes = [0; 8];
        self.read(address, &mut bytes)?;
        Ok(u64::from_be_bytes(bytes))
    }

    fn read_u128(&mut self, address: u32) -> Result<u128, MemoryFault> {
        let mut bytes = [0; 16];
        self.read(address, &mut bytes)?;
        Ok(u128::from_be_bytes(bytes))
    }

    fn write_u8(&mut self, address: u32, value: u8) -> Result<(), MemoryFault> {
        self.write(address, &[value])
    }

    fn write_u16(&mut self, address: u32, value: u16) -> Result<(), MemoryFault> {
        self.write(address, &value.to_be_bytes())
    }

    fn write_u32(&mut self, address: u32, value: u32) -> Result<(), MemoryFault> {
        self.write(address, &value.to_be_bytes())
    }

    fn write_u64(&mut self, address: u32, value: u64) -> Result<(), MemoryFault> {
        self.write(address, &value.to_be_bytes())
    }

    fn write_u128(&mut self, address: u32, value: u128) -> Result<(), MemoryFault> {
        self.write(address, &value.to_be_bytes())
    }

    /// Stores the low `size` bytes (4 or 8) of `new` if memory still holds `expected` there;
    /// true when it did. Implementations shared between threads make this atomic; this default
    /// serves memories only one thread uses.
    fn compare_exchange(
        &mut self,
        address: u32,
        size: usize,
        expected: u64,
        new: u64,
    ) -> Result<bool, MemoryFault> {
        let current = match size {
            4 => self.read_u32(address)? as u64,
            _ => self.read_u64(address)?,
        };
        if current != expected {
            return Ok(false);
        }
        match size {
            4 => self.write_u32(address, new as u32)?,
            _ => self.write_u64(address, new)?,
        }
        Ok(true)
    }
}

/// A flat buffer mapped at `base`: tests and tools.
pub struct FlatMemory {
    pub base: u32,
    pub bytes: Vec<u8>,
}

impl FlatMemory {
    pub fn new(base: u32, size: usize) -> Self {
        Self {
            base,
            bytes: vec![0; size],
        }
    }

    fn range(
        &self,
        address: u32,
        length: usize,
        write: bool,
    ) -> Result<std::ops::Range<usize>, MemoryFault> {
        let fault = MemoryFault { address, write };
        let start = address.checked_sub(self.base).ok_or(fault)? as usize;
        let end = start.checked_add(length).ok_or(fault)?;
        if end > self.bytes.len() {
            return Err(fault);
        }
        Ok(start..end)
    }
}

impl Memory for FlatMemory {
    fn read(&mut self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault> {
        let range = self.range(address, buffer.len(), false)?;
        buffer.copy_from_slice(&self.bytes[range]);
        Ok(())
    }

    fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
        let range = self.range(address, data.len(), true)?;
        self.bytes[range].copy_from_slice(data);
        Ok(())
    }
}
