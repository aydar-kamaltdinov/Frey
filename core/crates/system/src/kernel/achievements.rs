// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Achievements: what the running title defines (its executable's XDBF resource) and what each
//! profile earned. Nothing of it needs a network: a console keeps the earned ones in the
//! profile and only synchronizes them. With host storage (`user_storage`) they are kept
//! between runs; without it they live for the run only.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub use frey_formats::xdbf::Achievement;

use super::user_storage::{ProfileFile, Storage};

/// An achievement as an enumeration returns it: what it is, and when it was earned
pub type Listed = (Achievement, Option<u64>);

/// What an open enumeration has left
pub struct Enumeration {
    pub left: std::collections::VecDeque<Listed>,
    /// Items returned at most by one call
    pub per_call: u32,
    /// Bytes of the caller's buffer an item takes
    pub item_size: u32,
}

#[derive(Default)]
pub struct Achievements {
    /// The running title's, once read
    pub defined: Option<Arc<Vec<Achievement>>>,
    /// (XUID, title id) → achievement id → FILETIME; loaded when first asked for
    pub(super) earned: HashMap<(u64, u32), ProfileFile<u64>>,
    /// By the enumerator object's address
    pub enumerations: HashMap<u32, Enumeration>,
}

impl Achievements {
    pub fn earned(
        &mut self,
        storage: Option<&Storage>,
        xuid: u64,
        title: u32,
    ) -> &BTreeMap<u32, u64> {
        let file = self.earned.entry((xuid, title)).or_default();
        if let Some(storage) = storage {
            let _ = file.load(storage, xuid, title);
        }
        &file.values
    }

    /// Record each award once, even when a previous write needs a retry.
    pub fn earn(&mut self, xuid: u64, title: u32, id: u32, time: u64) -> bool {
        let file = self.earned.entry((xuid, title)).or_default();
        let std::collections::btree_map::Entry::Vacant(slot) = file.values.entry(id) else {
            return false;
        };
        slot.insert(time);
        file.dirty = true;
        true
    }
}
