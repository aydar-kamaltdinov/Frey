// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The handle table: handles name kernel objects (by their guest address) for Nt* functions.
//! Handle values look like the console's (high, multiples of 4) so they never collide with
//! small integers titles use as sentinels.

use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
use std::sync::Arc;

/// First handle value and spacing
pub(crate) const FIRST_HANDLE: u32 = 0xF800_0004;
const HANDLE_STEP: u32 = 4;
/// Pseudo-handles of the current thread and process (NtCurrentThread / NtCurrentProcess)
pub const CURRENT_THREAD: u32 = 0xFFFF_FFFE;
pub const CURRENT_PROCESS: u32 = 0xFFFF_FFFF;

/// Live handle slot states in [`LiveHandles`]. Kernel object addresses are 4-byte aligned
/// (`>= 4`), so `0` and `1` are disjoint sentinels.
pub(crate) const LIVE_UNOPENED: u32 = 0;
pub(crate) const LIVE_CLOSED: u32 = 1;

const LIVE_PAGE_BITS: usize = 12;
const LIVE_PAGE_LEN: usize = 1 << LIVE_PAGE_BITS; // 4096 handles / 16 KiB per allocated page
const LIVE_DIR_LEN: usize = 1024; // Up to 4,194,304 handles per session (8 KiB directory)

struct LiveHandlesInner {
    pages: Box<[AtomicPtr<[AtomicU32; LIVE_PAGE_LEN]>]>,
}

impl Default for LiveHandlesInner {
    fn default() -> Self {
        Self {
            pages: (0..LIVE_DIR_LEN)
                .map(|_| AtomicPtr::new(std::ptr::null_mut()))
                .collect(),
        }
    }
}

impl Drop for LiveHandlesInner {
    fn drop(&mut self) {
        for slot in self.pages.iter() {
            let ptr = slot.load(Ordering::Relaxed);
            if !ptr.is_null() {
                // SAFETY: allocated via `Box::into_raw` in `slot_or_alloc`.
                unsafe { drop(Box::from_raw(ptr)) };
            }
        }
    }
}

/// Lock-free per-handle atomic view shared with parallel `FastCalls` workers so closing an
/// unrelated file or event handle never invalidates open mutant handles across a worker run.
#[derive(Clone, Default)]
pub(crate) struct LiveHandles(Arc<LiveHandlesInner>);

impl LiveHandles {
    #[inline]
    fn index_of(handle: u32) -> Option<(usize, usize)> {
        if handle < FIRST_HANDLE || (handle - FIRST_HANDLE) & (HANDLE_STEP - 1) != 0 {
            return None;
        }
        let flat = ((handle - FIRST_HANDLE) >> 2) as usize;
        let dir = flat >> LIVE_PAGE_BITS;
        (dir < LIVE_DIR_LEN).then_some((dir, flat & (LIVE_PAGE_LEN - 1)))
    }

    /// Reads the current raw slot state (`LIVE_UNOPENED`, `LIVE_CLOSED`, or object address).
    #[inline]
    pub(crate) fn load(&self, handle: u32) -> u32 {
        let Some((dir, offset)) = Self::index_of(handle) else {
            return LIVE_UNOPENED;
        };
        let page = self.0.pages[dir].load(Ordering::Acquire);
        if page.is_null() {
            return LIVE_UNOPENED;
        }
        // SAFETY: page pointers in `pages` stay valid until `LiveHandlesInner::drop`.
        unsafe { (*page)[offset].load(Ordering::Acquire) }
    }

    pub(crate) fn store(&self, handle: u32, value: u32) {
        let Some((dir, offset)) = Self::index_of(handle) else {
            return;
        };
        let slot = &self.0.pages[dir];
        let mut page = slot.load(Ordering::Acquire);
        if page.is_null() {
            let fresh = Box::into_raw(Box::new(std::array::from_fn(|_| {
                AtomicU32::new(LIVE_UNOPENED)
            })));
            match slot.compare_exchange(
                std::ptr::null_mut(),
                fresh,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => page = fresh,
                Err(existing) => {
                    // SAFETY: `fresh` lost the race and was never published.
                    unsafe { drop(Box::from_raw(fresh)) };
                    page = existing;
                }
            }
        }
        // SAFETY: `page` is non-null and owned for the lifetime of `LiveHandlesInner`.
        unsafe { (*page)[offset].store(value, Ordering::Release) };
    }
}

pub struct Handles {
    next: u32,
    objects: crate::address_map::AddressMap<u32>,
    generation: u64,
    live: LiveHandles,
}

impl Default for Handles {
    fn default() -> Self {
        Self {
            next: FIRST_HANDLE,
            objects: Default::default(),
            generation: 0,
            live: LiveHandles::default(),
        }
    }
}

impl Handles {
    pub fn insert(&mut self, object: u32) -> u32 {
        let handle = self.next;
        self.next += HANDLE_STEP;
        self.objects.insert(handle, object);
        self.live.store(handle, object);
        self.generation += 1;
        handle
    }

    pub fn object(&self, handle: u32) -> Option<u32> {
        self.objects.get(&handle).copied()
    }

    pub fn close(&mut self, handle: u32) -> bool {
        if self.objects.remove(&handle).is_some() {
            self.live.store(handle, LIVE_CLOSED);
            self.generation += 1;
            true
        } else {
            false
        }
    }

    pub(crate) fn live(&self) -> LiveHandles {
        self.live.clone()
    }

    /// Monotonically incremented whenever a handle is inserted or closed
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Makes every handle of `from` name `to` (an exited thread's handles move to its small
    /// stand-in, `System::exit_thread`). Whether any handle named `from`.
    pub fn repoint(&mut self, from: u32, to: u32) -> bool {
        let mut moved = false;
        for (&handle, entry) in self.objects.iter_mut() {
            if *entry == from {
                *entry = to;
                self.live.store(handle, to);
                moved = true;
            }
        }
        if moved {
            self.generation += 1;
        }
        moved
    }

    /// Whether any open handle still references `object` (for duplicated handles on close)
    pub fn has_object(&self, object: u32) -> bool {
        self.objects.values().any(|&entry| entry == object)
    }

    /// Every handle with its object
    pub fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.objects
            .iter()
            .map(|(&handle, &object)| (handle, object))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_are_distinct_closable_and_tracked_per_slot_in_live_view() {
        let mut handles = Handles::default();
        let live = handles.live();
        let a = handles.insert(0x1000);
        let b = handles.insert(0x2000);
        assert_ne!(a, b);
        assert_eq!(handles.object(b), Some(0x2000));
        assert_eq!(live.load(a), 0x1000);
        assert_eq!(live.load(b), 0x2000);
        assert!(handles.close(a));
        assert_eq!(handles.object(a), None);
        assert_eq!(live.load(a), LIVE_CLOSED);
        // Closing `a` leaves `b` untouched in the lock-free view!
        assert_eq!(live.load(b), 0x2000);
    }
}
