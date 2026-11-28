// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The host scheduler's priority of the threads a frame waits for: the GPU thread and the
//! workers running guest code. Android starts every thread of an app at nice 0, the same as
//! its background work, while its UI thread runs at -10; ours were moved from core to core
//! between the others (measured on the Odin 3, 2026-11-10).
//!
//! Source: Android's `Process.THREAD_PRIORITY_URGENT_DISPLAY` (-8), a nice value an app may
//! give its own threads; Linux `setpriority(PRIO_PROCESS, 0, n)` sets the calling thread's.

use std::sync::atomic::{AtomicU32, Ordering};

/// `Process.THREAD_PRIORITY_URGENT_DISPLAY`
#[cfg(target_os = "android")]
const URGENT_DISPLAY_NICE: libc::c_int = -8;

/// Threads raised, and threads the system refused to raise (report)
static RAISED: AtomicU32 = AtomicU32::new(0);
static REFUSED: AtomicU32 = AtomicU32::new(0);

/// Raises the calling thread's priority (Android; nothing elsewhere)
pub fn raise_this_thread() {
    #[cfg(target_os = "android")]
    {
        // SAFETY: a libc call with integer arguments; who 0 is the calling thread
        let result = unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, URGENT_DISPLAY_NICE) };
        let counter = if result == 0 { &RAISED } else { &REFUSED };
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// For reports: how many threads run at the raised priority
pub fn report() -> String {
    format!(
        "host thread priority: {} threads raised, {} refused",
        RAISED.load(Ordering::Relaxed),
        REFUSED.load(Ordering::Relaxed)
    )
}
