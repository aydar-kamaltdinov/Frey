// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XAM notification listeners (XamNotifyCreateListener / XNotifyGetNext).
//!
//! A listener is a waitable object (a notification event in guest memory) with a queue of
//! (id, parameter) pairs filtered by the areas it was created for; it is signaled while its
//! queue is not empty. The system posts the sign-in UI's notifications (`post`); storage and
//! other ones come with the services that produce them.
//!
//! Ids (XDK): bits 25 and up give the area, whose XNOTIFY_* bit is 1 << area.

use frey_gpu::fast_hash::FastMap as HashMap;
use std::collections::VecDeque;

use frey_cpu::memory::MemoryFault;

use crate::memory::GuestMemory;

/// System UI shown (parameter 1) or closed (0)
pub const XN_SYS_UI: u32 = 0x9;
/// Signed-in users changed (parameter: the mask of signed-in users)
pub const XN_SYS_SIGNINCHANGED: u32 = 0xA;
/// Input devices changed. Id from memory, not from a source: experiment (`post_initial_state`)
pub const XN_SYS_INPUTDEVICESCHANGED: u32 = 0x12;
/// Id Forza Horizon 2 reads beside sign-in (8246D478); its name is unconfirmed
pub const XN_SYS_PROFILE_SETTINGS: u32 = 0xE;
const AREA_SHIFT: u32 = 25;

#[derive(Default)]
pub struct Listener {
    pub areas: u64,
    pub queue: VecDeque<(u32, u32)>,
}

#[derive(Default)]
pub struct Notifications {
    /// Listeners by their guest event object
    listeners: HashMap<u32, Listener>,
    /// Total queued notifications across all listeners for O(1) `FastCalls::refresh` checks
    queued: usize,
}

impl Notifications {
    /// Whether any listener currently holds a queued notification.
    #[inline]
    pub fn has_queued(&self) -> bool {
        self.queued != 0
    }

    /// Registers (or replaces) the listener for `event`, keeping `queued` exact.
    pub fn insert_listener(&mut self, event: u32, listener: Listener) {
        if let Some(old) = self.listeners.insert(event, listener) {
            self.queued = self.queued.saturating_sub(old.queue.len());
        }
        if let Some(added) = self.listeners.get(&event) {
            self.queued += added.queue.len();
        }
    }

    /// Removes and returns the first notification matching `wanted` (0: any), plus whether
    /// that listener's queue became empty.
    pub fn pop_matching(&mut self, event: u32, wanted: u32) -> Option<((u32, u32), bool)> {
        let listener = self.listeners.get_mut(&event)?;
        let index = listener
            .queue
            .iter()
            .position(|(id, _)| wanted == 0 || *id == wanted)?;
        let item = listener.queue.remove(index)?;
        self.queued = self.queued.saturating_sub(1);
        Some((item, listener.queue.is_empty()))
    }

    /// Queues (`id`, `parameter`) for every listener of its area and signals them
    pub fn post(
        &mut self,
        memory: &mut GuestMemory,
        id: u32,
        parameter: u32,
    ) -> Result<(), MemoryFault> {
        let area = 1u64 << (id >> AREA_SHIFT);
        for (&event, listener) in &mut self.listeners {
            if listener.areas & area == 0 {
                continue;
            }
            listener.queue.push_back((id, parameter));
            self.queued += 1;
            super::objects::set_signal_state(memory, event, 1)?;
        }
        Ok(())
    }
}
