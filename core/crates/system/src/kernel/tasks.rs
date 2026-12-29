// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XamTaskCancel and XamTaskShouldExit share cancellation state across workers.
//! A KTHREAD address belongs to the task only until exit. Never hold this
//! lock while calling the scheduler or accessing guest memory.

use std::collections::HashSet;
use std::sync::{Arc, RwLock};

#[derive(Clone, Default)]
pub struct CancelledTasks(Arc<RwLock<HashSet<u32>>>);

impl CancelledTasks {
    pub fn contains(&self, thread: &u32) -> bool {
        self.0
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .contains(thread)
    }

    pub fn insert(&self, thread: u32) {
        self.0
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(thread);
    }

    pub(crate) fn remove(&self, thread: u32) {
        self.0
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&thread);
    }
}
