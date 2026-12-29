// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Host notification for KeAcquireSpinLockAtRaisedIrql (hle::xboxkrnl::irql).
//! Keep the guest processor assigned to its current thread. No kernel mutex
//! is held. A notification grants no ownership: retry the actual atomic take.
//! Source: Microsoft KeAcquireSpinLockAtDpcLevel, KeReleaseSpinLockFromDpcLevel.

use crate::memory::GuestMemory;
use frey_cpu::memory::Memory;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Condvar, Mutex,
};
use std::time::Duration;

#[derive(Default)]
pub(super) struct Signals {
    registered: AtomicUsize,
    slots: [Slot; 32],
}

#[derive(Default)]
struct Slot {
    gate: Mutex<()>,
    changed: Condvar,
}

impl Signals {
    // Match physical aliases. A collision can only trigger a predicate check.
    fn slot(&self, memory: &GuestMemory, lock: u32) -> &Slot {
        let word = memory.reservation_address(lock) as usize / 4;
        &self.slots[word % self.slots.len()]
    }

    pub(super) fn wait(&self, memory: &GuestMemory, lock: u32, owner: u32, limit: Duration) {
        if memory.checked_word(lock) != Some(owner) {
            return;
        }
        let slot = self.slot(memory, lock);
        let guard = slot.gate.lock().unwrap();
        self.registered.fetch_add(1, Ordering::SeqCst);
        // Recheck after publication, including releases before registration.
        let (_guard, _) = slot
            .changed
            .wait_timeout_while(guard, limit, |_| memory.checked_word(lock) == Some(owner))
            .unwrap();
        self.registered.fetch_sub(1, Ordering::SeqCst);
    }

    pub(super) fn release(&self, memory: &GuestMemory, lock: u32) {
        // Publish the guest store before checking the waiter count.
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.registered.load(Ordering::SeqCst) != 0 {
            let slot = self.slot(memory, lock);
            let _guard = slot.gate.lock().unwrap();
            slot.changed.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{thread, time::Instant};

    const LOCK: u32 = 0xa000_3000;
    const ALIAS: u32 = 0xe000_2000;
    const OWNER: u32 = 0x30000;
    const LIMIT: Duration = Duration::from_secs(3);

    #[test]
    fn release_through_an_alias_wakes_the_registered_worker() {
        let signals = Signals::default();
        let mut writer = GuestMemory::new();
        writer.write_u32(LOCK, OWNER).unwrap();
        let reader = writer.worker_view();
        let since = Instant::now();
        thread::scope(|scope| {
            let signals = &signals;
            let waiter = scope.spawn(move || signals.wait(&reader, LOCK, OWNER, LIMIT));
            while signals.registered.load(Ordering::SeqCst) == 0 {
                assert!(since.elapsed() < LIMIT);
                thread::yield_now();
            }
            writer.write_u32(ALIAS, 0).unwrap();
            signals.release(&writer, ALIAS);
            waiter.join().unwrap();
        });
        assert!(since.elapsed() < LIMIT);
        assert_eq!(writer.read_u32(LOCK).unwrap(), 0);
        assert_eq!(signals.registered.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn changed_owner_does_not_wait_or_transfer_ownership() {
        let signals = Signals::default();
        let mut memory = GuestMemory::new();
        memory.write_u32(LOCK, OWNER + 4).unwrap();
        let since = Instant::now();
        signals.wait(&memory, LOCK, OWNER, LIMIT);
        assert!(since.elapsed() < LIMIT);
        assert_eq!(memory.read_u32(LOCK).unwrap(), OWNER + 4);
    }
}
