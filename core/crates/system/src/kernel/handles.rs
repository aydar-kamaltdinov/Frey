// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The handle table: handles name kernel objects (by their guest address) for Nt* functions.
//! Handle values look like the console's (high, multiples of 4) so they never collide with
//! small integers titles use as sentinels.

/// First handle value and spacing
const FIRST_HANDLE: u32 = 0xF800_0004;
const HANDLE_STEP: u32 = 4;
/// Pseudo-handles of the current thread and process (NtCurrentThread / NtCurrentProcess)
pub const CURRENT_THREAD: u32 = 0xFFFF_FFFE;
pub const CURRENT_PROCESS: u32 = 0xFFFF_FFFF;

pub struct Handles {
    next: u32,
    objects: crate::address_map::AddressMap<u32>,
    generation: u64,
}

impl Default for Handles {
    fn default() -> Self {
        Self {
            next: FIRST_HANDLE,
            objects: Default::default(),
            generation: 0,
        }
    }
}

impl Handles {
    pub fn insert(&mut self, object: u32) -> u32 {
        let handle = self.next;
        self.next += HANDLE_STEP;
        self.objects.insert(handle, object);
        self.generation += 1;
        handle
    }

    pub fn object(&self, handle: u32) -> Option<u32> {
        self.objects.get(&handle).copied()
    }

    pub fn close(&mut self, handle: u32) -> bool {
        if self.objects.remove(&handle).is_some() {
            self.generation += 1;
            CLOSES.fetch_add(1, std::sync::atomic::Ordering::Release);
            true
        } else {
            false
        }
    }

    /// Removes `handle` without counting it in `closes`: tests that close thousands of handles
    /// would invalidate the fast-call tests' copy of the table running beside them
    #[cfg(test)]
    pub fn remove_quietly(&mut self, handle: u32) -> bool {
        self.objects.remove(&handle).is_some()
    }

    /// Monotonically incremented whenever a handle is inserted or closed
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Makes every handle of `from` name `to` (an exited thread's handles move to its small
    /// stand-in, `System::exit_thread`). Not counted in `closes`: the fast-call copy of the
    /// table (`system::fast_calls`) answers only for objects whose header says mutant, and only
    /// thread handles are moved. Whether any handle named `from`
    pub fn repoint(&mut self, from: u32, to: u32) -> bool {
        let mut moved = false;
        for entry in self.objects.values_mut() {
            if *entry == from {
                *entry = to;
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

    /// Every handle with its object (`system::fast_calls` copies the mutants')
    pub fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.objects
            .iter()
            .map(|(&handle, &object)| (handle, object))
    }
}

/// Handles closed so far: a copy of the table (`system::fast_calls`) is good while it stays
static CLOSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn closes() -> u64 {
    CLOSES.load(std::sync::atomic::Ordering::Acquire)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_are_distinct_and_closable() {
        let mut handles = Handles::default();
        let a = handles.insert(0x1000);
        let b = handles.insert(0x2000);
        assert_ne!(a, b);
        assert_eq!(handles.object(b), Some(0x2000));
        assert!(handles.close(a));
        assert_eq!(handles.object(a), None);
    }
}
