// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Optional counts of completed native stwcx./stdcx. instructions. These
//! counters live on the executing worker, never on a shared reservation line.
//! FREY_SC_PC selects one guest instruction for comparison with the rest.
//! A slow-path retry is excluded from these counters.

use std::sync::LazyLock;

pub(super) static SELECTED: LazyLock<Option<u32>> = LazyLock::new(|| {
    let text = std::env::var("FREY_SC_PC").ok()?;
    u32::from_str_radix(text.trim_start_matches("0x"), 16).ok()
});

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct StoreCounts {
    pub attempts: u64,
    pub success: u64,
    /// LR saw an already claimed version.
    pub busy: u64,
    /// LR saw an even version, but SC could no longer claim it.
    pub changed: u64,
    /// Among busy failures on this worker since the last drain, how often
    /// the same slot and version recurred. A rollback can reuse a version.
    pub same_busy: u64,
    pub(crate) last_slot: u64,
    pub(crate) last_version: u64,
}

impl StoreCounts {
    fn add(&mut self, other: Self) {
        self.attempts += other.attempts;
        self.success += other.success;
        self.busy += other.busy;
        self.changed += other.changed;
        self.same_busy += other.same_busy;
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct StoreProfile {
    pub selected: StoreCounts,
    pub other: StoreCounts,
}

impl StoreProfile {
    /// The actual selector used when emitting native counters.
    pub fn selected_pc() -> Option<u32> {
        *SELECTED
    }

    pub fn add(&mut self, other: Self) {
        self.selected.add(other.selected);
        self.other.add(other.other);
    }
}
