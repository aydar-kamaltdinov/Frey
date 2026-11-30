// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Thread-local storage.
//!
//! The XEX TLS header (XEX_TLS_DATA in xkelib `kernel/keXexInfo.h`: slot count, raw data address,
//! raw size, data size) describes two things every thread gets in its own TLS block:
//! - the static `__declspec(thread)` data, copied from the image, at `KPCR.TlsData` and up:
//!   titles read it inline at positive offsets up to the data size (Forza Horizon 2, size
//!   0x3068: `lwz r8,0(r13)` then +0x305C/+0x3060/+0x3064, 82E4BFB0; Fable II, size 0x18:
//!   +4; NFS 82441D24 `stwx r3,r10,r11` at +4);
//! - the TLS slots of KeTlsAlloc/KeTlsGetValue/KeTlsSetValue, one word each, just below:
//!   slot n at `TlsData - 4 * (n + 1)` (our choice: no title seen reading them inline).
//!
//! Slot allocation is process-wide (a bitmap, like KPROCESS.TlsSlotBitmap).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use frey_cpu::memory::{Memory, MemoryFault};

use crate::memory::GuestMemory;
use crate::system_data::SystemData;

/// Slots when the executable has no TLS header
pub const DEFAULT_SLOTS: u32 = 64;
/// Returned by KeTlsAlloc when every slot is taken (TLS_OUT_OF_INDEXES)
pub const OUT_OF_INDEXES: u32 = u32::MAX;
const SLOT_BYTES: u32 = 4;
const STATIC_ALIGNMENT: u32 = 16;

/// The executable's TLS layout (XEX_TLS_DATA).
#[derive(Clone, Copy, Debug, Default)]
pub struct TlsLayout {
    pub slot_count: u32,
    pub raw_data_address: u32,
    pub raw_data_size: u32,
    pub data_size: u32,
}

impl TlsLayout {
    fn static_area(&self) -> u32 {
        self.data_size.next_multiple_of(STATIC_ALIGNMENT)
    }

    /// Allocates and fills one thread's TLS block; returns its `TlsData` pointer.
    pub fn create_block(
        &self,
        memory: &mut GuestMemory,
        data: &mut SystemData,
    ) -> Result<u32, MemoryFault> {
        let slots = self.slot_count.max(1) * SLOT_BYTES;
        let block = data.allocate(memory, slots + self.static_area())?;
        let tls_data = block + slots;
        self.fill_block(memory, tls_data)?;
        Ok(tls_data)
    }

    /// Makes the TLS block at `tls_data` new: slots zero, the static data copied from the image
    /// (a block of an exited thread taken for a new one, `ThreadBlock::create`)
    pub fn fill_block(&self, memory: &mut GuestMemory, tls_data: u32) -> Result<(), MemoryFault> {
        let slots = self.slot_count.max(1) * SLOT_BYTES;
        memory.write_bytes(
            tls_data - slots,
            &vec![0; (slots + self.static_area()) as usize],
        )?;
        if self.raw_data_size > 0 {
            let mut raw = vec![0u8; self.raw_data_size as usize];
            memory.read(self.raw_data_address, &mut raw)?;
            memory.write_bytes(tls_data, &raw)?;
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct Tls {
    pub layout: TlsLayout,
    used: TlsSlots,
}

/// Live allocation view for workers reading their own TLS without the kernel lock. Slot
/// allocation/free remain under that lock; an atomic flag makes those changes visible to
/// readers already running (a snapshot would keep freed slots allocated until the next run).
#[derive(Clone, Default)]
pub(crate) struct TlsSlots(Arc<[AtomicBool]>);

impl TlsSlots {
    pub(crate) fn is_allocated(&self, slot: u32) -> bool {
        self.0
            .get(slot as usize)
            .is_some_and(|used| used.load(Ordering::Acquire))
    }
}

impl Tls {
    pub fn new(layout: TlsLayout) -> Self {
        let layout = TlsLayout {
            slot_count: if layout.slot_count == 0 {
                DEFAULT_SLOTS
            } else {
                layout.slot_count
            },
            ..layout
        };
        Self {
            used: TlsSlots(
                (0..layout.slot_count)
                    .map(|_| AtomicBool::new(false))
                    .collect(),
            ),
            layout,
        }
    }

    pub fn allocate(&mut self) -> u32 {
        match self
            .used
            .0
            .iter()
            .position(|used| !used.load(Ordering::Relaxed))
        {
            Some(slot) => {
                self.used.0[slot].store(true, Ordering::Release);
                slot as u32
            }
            None => OUT_OF_INDEXES,
        }
    }

    /// Frees `slot`, clearing its value in every thread's TLS block (`tls_blocks`: their
    /// `TlsData` pointers), as the NT kernel does: the next KeTlsAlloc may hand out the same
    /// index, and its new user reads 0 for "not set yet", not the last user's pointer. Whether
    /// the slot was allocated
    pub fn free(
        &mut self,
        slot: u32,
        memory: &mut GuestMemory,
        tls_blocks: impl IntoIterator<Item = u32>,
    ) -> Result<bool, MemoryFault> {
        let freed = self
            .used
            .0
            .get(slot as usize)
            .is_some_and(|used| used.swap(false, Ordering::AcqRel));
        if freed {
            for tls_data in tls_blocks {
                memory.write_u32(Self::slot_address(tls_data, slot), 0)?;
            }
        }
        Ok(freed)
    }

    pub fn is_allocated(&self, slot: u32) -> bool {
        self.used.is_allocated(slot)
    }

    pub(crate) fn allocation_view(&self) -> TlsSlots {
        self.used.clone()
    }

    /// Guest address of `slot` in the TLS block at `tls_data`
    pub fn slot_address(tls_data: u32, slot: u32) -> u32 {
        tls_data - SLOT_BYTES * (slot + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_precede_the_static_data() {
        let mut memory = GuestMemory::new();
        let mut data = SystemData::default();
        let layout = TlsLayout {
            slot_count: 4,
            raw_data_address: 0,
            raw_data_size: 0,
            data_size: 8,
        };
        let tls_data = layout.create_block(&mut memory, &mut data).unwrap();
        memory.write_u32(Tls::slot_address(tls_data, 3), 7).unwrap();
        assert_eq!(memory.read_u32(tls_data - 16).unwrap(), 7);
        assert!(memory.is_mapped(tls_data + 4));
    }

    #[test]
    fn slots_are_allocated_once() {
        let mut tls = Tls::new(TlsLayout {
            slot_count: 2,
            ..TlsLayout::default()
        });
        assert_eq!(tls.allocate(), 0);
        assert_eq!(tls.allocate(), 1);
        assert_eq!(tls.allocate(), OUT_OF_INDEXES);
        let mut memory = GuestMemory::new();
        assert!(tls.free(0, &mut memory, []).unwrap());
        assert!(!tls.free(0, &mut memory, []).unwrap());
        assert_eq!(tls.allocate(), 0);
    }

    #[test]
    fn a_freed_slot_reads_zero_in_every_thread_when_handed_out_again() {
        let mut memory = GuestMemory::new();
        let mut data = SystemData::default();
        let mut tls = Tls::new(TlsLayout {
            slot_count: 2,
            ..TlsLayout::default()
        });
        let blocks = [
            tls.layout.create_block(&mut memory, &mut data).unwrap(),
            tls.layout.create_block(&mut memory, &mut data).unwrap(),
        ];
        let slot = tls.allocate();
        let other = tls.allocate();
        for (index, &block) in blocks.iter().enumerate() {
            memory
                .write_u32(Tls::slot_address(block, slot), 0x4E1C_E524 + index as u32)
                .unwrap();
            memory
                .write_u32(Tls::slot_address(block, other), 7)
                .unwrap();
        }
        assert!(tls.free(slot, &mut memory, blocks).unwrap());
        assert_eq!(tls.allocate(), slot);
        for block in blocks {
            assert_eq!(memory.read_u32(Tls::slot_address(block, slot)).unwrap(), 0);
            assert_eq!(memory.read_u32(Tls::slot_address(block, other)).unwrap(), 7);
        }
    }
}
