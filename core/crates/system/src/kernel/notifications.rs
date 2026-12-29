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
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock, RwLockWriteGuard};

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

/// Only an empty queue on a registered listener can justify parking a worker.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Poll {
    Empty,
    NoMatch,
    NeedsKernel,
}

/// Workers can answer an empty poll without taking the kernel lock.
/// Only the kernel changes the queues and their combined count.
#[derive(Clone, Default)]
pub(crate) struct Pending {
    count: Arc<AtomicUsize>,
    listeners: Arc<RwLock<HashMap<u32, Listener>>>,
}

impl Pending {
    pub(crate) fn any(&self) -> bool {
        self.count.load(Ordering::Acquire) != 0
    }

    /// The caller can hold the worker sleep lock. Never block a publisher
    /// signalling the event in guest RAM, which itself can wake workers.
    pub(crate) fn poll(&self, event: u32, wanted: u32) -> Poll {
        let Ok(listeners) = self.listeners.try_read() else {
            return Poll::NeedsKernel;
        };
        let Some(listener) = listeners.get(&event) else {
            return Poll::NoMatch;
        };
        if listener.queue.is_empty() {
            Poll::Empty
        } else if wanted == 0 || listener.queue.iter().any(|&(id, _)| id == wanted) {
            Poll::NeedsKernel
        } else {
            Poll::NoMatch
        }
    }

    fn write(&self) -> RwLockWriteGuard<'_, HashMap<u32, Listener>> {
        self.listeners.write().unwrap_or_else(|p| p.into_inner())
    }
}

#[derive(Default)]
pub struct Notifications {
    queued: Pending,
}

impl Notifications {
    /// Whether any listener currently holds a queued notification.
    #[inline]
    pub fn has_queued(&self) -> bool {
        self.queued.any()
    }

    pub(crate) fn pending(&self) -> Pending {
        self.queued.clone()
    }

    /// Registers (or replaces) the listener for `event`, keeping `queued` exact.
    pub fn insert_listener(&mut self, event: u32, listener: Listener) {
        let added = listener.queue.len();
        let removed = self
            .queued
            .write()
            .insert(event, listener)
            .map_or(0, |old| old.queue.len());
        let total = self.queued.count.load(Ordering::Relaxed);
        self.queued
            .count
            .store(total - removed + added, Ordering::Release);
    }

    /// Called only after the last handle to the event has closed.
    pub(crate) fn remove_listener(&mut self, event: u32) {
        if let Some(listener) = self.queued.write().remove(&event) {
            self.queued
                .count
                .fetch_sub(listener.queue.len(), Ordering::Release);
        }
    }

    /// Removes and returns the first notification matching `wanted` (0: any), plus whether
    /// that listener's queue became empty.
    pub fn pop_matching(&mut self, event: u32, wanted: u32) -> Option<((u32, u32), bool)> {
        let mut listeners = self.queued.write();
        let listener = listeners.get_mut(&event)?;
        let index = listener
            .queue
            .iter()
            .position(|(id, _)| wanted == 0 || *id == wanted)?;
        let item = listener.queue.remove(index)?;
        self.queued.count.fetch_sub(1, Ordering::Release);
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
        for (&event, listener) in self.queued.write().iter_mut() {
            if listener.areas & area == 0 {
                continue;
            }
            listener.queue.push_back((id, parameter));
            // Publish before signalling. A worker woken by this event must
            // consult the kernel even if it started with an empty queue.
            self.queued.count.fetch_add(1, Ordering::Release);
            super::objects::set_signal_state(memory, event, 1)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_view_counts_only_items_still_queued_across_listeners() {
        let mut queues = Notifications::default();
        let worker = queues.pending();
        let listener = || Listener {
            areas: 1,
            queue: VecDeque::from([(XN_SYS_UI, 1), (XN_SYS_SIGNINCHANGED, 1)]),
        };
        queues.insert_listener(1, listener());
        queues.insert_listener(2, listener());
        assert_eq!(
            queues.pop_matching(1, XN_SYS_SIGNINCHANGED),
            Some(((XN_SYS_SIGNINCHANGED, 1), false))
        );
        assert_eq!(queues.pop_matching(1, XN_SYS_SIGNINCHANGED), None);
        assert_eq!(worker.poll(1, XN_SYS_SIGNINCHANGED), Poll::NoMatch);
        assert_eq!(worker.poll(1, 0), Poll::NeedsKernel);
        assert_eq!(worker.poll(2, XN_SYS_SIGNINCHANGED), Poll::NeedsKernel);
        assert_eq!(worker.poll(3, 0), Poll::NoMatch);
        queues.insert_listener(2, Listener::default());
        assert_eq!(worker.poll(2, 0), Poll::Empty);
        {
            let _publishing = queues.queued.write();
            assert_eq!(worker.poll(2, 0), Poll::NeedsKernel);
        }
        queues.remove_listener(2);
        assert_eq!(worker.poll(2, 0), Poll::NoMatch);
        assert!(worker.any());
        assert_eq!(queues.pop_matching(1, 0), Some(((XN_SYS_UI, 1), true)));
        assert!(!worker.any());
    }
}
