//! XAM notification listeners (XamNotifyCreateListener / XNotifyGetNext).
//!
//! A listener is a waitable object (a notification event in guest memory) with a queue of
//! (id, parameter) pairs filtered by the areas it was created for; it is signaled while its
//! queue is not empty. The system posts nothing yet (sign-in, storage and UI notifications come
//! with the services that produce them).

use std::collections::{HashMap, VecDeque};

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
