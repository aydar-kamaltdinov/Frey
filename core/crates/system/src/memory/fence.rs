// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Evidence that a guest poll reads a completion counter written by EVENT_WRITE_SHD.
//! Only a scheduling hint: collisions and changes in RAM ownership end the watch.

use super::{map::window_to_physical, GuestMemory};
use std::sync::atomic::{AtomicU64, Ordering};

// A small direct-mapped history per guest. Keep the whole address to reject aliases
// of a slot; the GPU writes several counters with the same offset on different pages.
const SLOTS: usize = 64;

#[derive(Default)]
struct Slot {
    publication: AtomicU64,
    sequence: AtomicU64,
}

pub(super) struct Fences([Slot; SLOTS]);

impl Default for Fences {
    fn default() -> Self {
        Self(std::array::from_fn(|_| Slot::default()))
    }
}

impl Fences {
    fn slot(&self, physical: u32) -> &Slot {
        &self.0[((physical.wrapping_mul(0x9e37_79b9)) >> (32 - SLOTS.ilog2())) as usize]
    }

    /// The GPU publishes after writing RAM and before notifying the workers.
    pub(super) fn publish(&self, physical: u32, value: u32) {
        if physical & 3 != 0 {
            return;
        }
        let slot = self.slot(physical);
        // Bit zero of an aligned address distinguishes a publication from an empty slot.
        let publication = (u64::from(physical | 1) << 32) | u64::from(value);
        slot.publication.store(publication, Ordering::Release);
        slot.sequence.fetch_add(1, Ordering::Release);
    }
}

/// Copyable so a notifier can check the same condition from its own RAM view.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct FenceWatch {
    load: [u32; 2],
    sequence: u64,
    epoch: u64,
    code: u64,
}

impl GuestMemory {
    pub(crate) fn fence_watch(&self, load: [u32; 2]) -> Option<FenceWatch> {
        let [address, value] = load;
        if !Self::is_physical_window(address) || address & 3 != 0 {
            return None;
        }
        // A WAIT_REG_MEM on a neighbouring word sets PAGE_WAKE for the
        // entire page. Store watches do not invalidate an ordinary CPU load.
        // A pending GPU readback still excludes the page from observation.
        let current = self.poll_input_word(address)?;
        let epoch = self.pages_state.direct_ram_epoch()?;
        let physical = window_to_physical(address);
        let slot = self.pages_state.fences.slot(physical);
        let sequence = slot.sequence.load(Ordering::Acquire);
        let published = slot.publication.load(Ordering::Acquire);
        if (published >> 32) as u32 != (physical | 1) {
            return None;
        }
        // If a CPU store replaced the GPU value and the guest already saw it,
        // fall back to ordinary backoff. A stale publication must not force retries.
        if published as u32 != value && current == value {
            return None;
        }
        Some(FenceWatch {
            load,
            sequence,
            epoch,
            code: self.pages_state.code_epoch(),
        })
    }
}

impl FenceWatch {
    /// Checked again under the worker's sleep lock after registering as a sleeper.
    /// No guest readback or MMIO. CPU stores can also change the observed word.
    pub(crate) fn unchanged(&self, memory: &GuestMemory) -> bool {
        let [address, value] = self.load;
        let slot = memory.pages_state.fences.slot(window_to_physical(address));
        slot.sequence.load(Ordering::Acquire) == self.sequence
            && slot.publication.load(Ordering::Acquire) as u32 == value
            && memory.pages_state.direct_ram_epoch() == Some(self.epoch)
            && memory.pages_state.code_epoch() == self.code
            && memory.poll_input_word(address) == Some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_cpu::memory::Memory;
    use frey_gpu::bus::GpuBus;

    #[test]
    fn watches_follow_physical_aliases_and_reject_stale_words() {
        let mut memory = GuestMemory::new();
        let mut gpu = memory.gpu_view();
        let mut cpu = memory.view();
        let address = 0xe000_2000;
        assert!(memory.fence_watch([address, 0]).is_none());
        gpu.write_fence(0x3000, 7);
        assert!(memory.fence_watch([0x3000, 7]).is_none());
        assert!(memory.fence_watch([address + 1, 7]).is_none());
        assert!(memory.fence_watch([address + 4, 7]).is_none());
        assert!(!memory.fence_watch([address, 5]).unwrap().unchanged(&memory));
        let watch = memory.fence_watch([address, 7]).unwrap();
        assert!(watch.unchanged(&memory));
        gpu.write_fence(0x3004, 8);
        assert!(watch.unchanged(&memory));
        cpu.write_u32(0xc000_3000, 11).unwrap();
        assert!(memory.fence_watch([address, 11]).is_none());
        assert!(!watch.unchanged(&memory));
        gpu.write_fence(0x3000, 7);
        assert!(!watch.unchanged(&memory));
        let fresh = memory.fence_watch([address, 7]).unwrap();
        assert!(fresh.unchanged(&memory));
        gpu.write_fence(0x3000, 7);
        assert!(!fresh.unchanged(&memory));
        let next = memory.fence_watch([address, 7]).unwrap();
        drop(memory.pages_state.change_ram_view());
        assert!(!next.unchanged(&memory));
    }

    #[test]
    fn a_gpu_wait_on_the_same_page_keeps_the_completion_word_readable() {
        let mut memory = GuestMemory::new();
        let mut gpu = memory.gpu_view();
        let mut worker = gpu.register_worker();
        gpu.write_fence(0x3000, 7);
        assert!(worker.watch(Some(0x3004)));
        let watch = memory.fence_watch([0xe000_2000, 7]).unwrap();
        assert!(watch.unchanged(&memory));
        gpu.write_fence(0x3000, 8);
        assert!(!watch.unchanged(&memory));
    }

    #[test]
    fn a_colliding_publication_never_arms_the_wrong_address() {
        let mut memory = GuestMemory::new();
        let mut gpu = memory.gpu_view();
        let table = &memory.pages_state.fences;
        let other = (4..4096)
            .step_by(4)
            .find(|&n| std::ptr::eq(table.slot(n), table.slot(0)))
            .unwrap();
        gpu.write_fence(0, 0);
        let watch = memory.fence_watch([0xa000_0000, 0]).unwrap();
        assert!(watch.unchanged(&memory));
        gpu.write_fence(other, 0);
        assert!(!watch.unchanged(&memory));
        assert!(memory.fence_watch([0xa000_0000, 0]).is_none());
    }
}
