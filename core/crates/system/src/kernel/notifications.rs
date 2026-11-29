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
    pub listeners: HashMap<u32, Listener>,
}

impl Notifications {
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
            super::objects::set_signal_state(memory, event, 1)?;
        }
        Ok(())
    }
}
