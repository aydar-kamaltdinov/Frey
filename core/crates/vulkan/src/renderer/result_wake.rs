// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Notify the command processor when a guest-visible result can retire.
//! The processor must stay interruptible by new packets and CPU stores
//! while Vulkan waits for the fence. One waiter per renderer, started on
//! demand, covers the front of the submission FIFO.

use frey_gpu::bus::WaitForRead;
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, Thread};

struct Watch {
    // Holding this lock across the wait pins the fence against recycling.
    wait: Mutex<Option<WaitForRead>>,
    // Register a new caller without ever blocking on the Vulkan wait.
    target: Mutex<Option<Thread>>,
}

#[derive(Default)]
pub(super) struct ResultWake {
    sender: Option<mpsc::Sender<Arc<Watch>>>,
    front: Option<Arc<Watch>>,
}

impl ResultWake {
    pub(super) fn arm(&mut self, make_wait: impl FnOnce() -> WaitForRead) -> bool {
        if let Some(front) = &self.front {
            let mut target = front.target.lock().unwrap();
            if target.is_none() {
                // Completion already notified the previous caller.
                return false;
            }
            *target = Some(thread::current());
            return true;
        }
        if self.sender.is_none() {
            let (send, receive) = mpsc::channel::<Arc<Watch>>();
            let started = thread::Builder::new()
                .name("frey-results".into())
                .spawn(move || {
                    for watch in receive {
                        let mut pinned = watch.wait.lock().unwrap();
                        if let Some(wait) = pinned.take() {
                            wait();
                            if let Some(target) = watch.target.lock().unwrap().take() {
                                target.unpark();
                            }
                        }
                    }
                });
            if started.is_err() {
                return false;
            }
            self.sender = Some(send);
        }
        let front = Arc::new(Watch {
            wait: Mutex::new(Some(make_wait())),
            target: Mutex::new(Some(thread::current())),
        });
        if self.sender.as_ref().unwrap().send(front.clone()).is_err() {
            return false;
        }
        self.front = Some(front);
        true
    }

    /// Called after retirement or device shutdown, before resetting or
    /// destroying the fence. Cancel queued work or join an active wait.
    pub(super) fn release(&mut self) {
        if let Some(front) = self.front.take() {
            front.wait.lock().unwrap().take();
        }
    }
}

impl Drop for ResultWake {
    fn drop(&mut self) {
        self.release();
        // Dropping the last sender stops the now unpinned worker.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::time::{Duration, Instant};

    #[test]
    fn a_repeated_request_shares_the_wait_and_retirement_joins_it() {
        let mut wake = ResultWake::default();
        let entered = Arc::new(Barrier::new(2));
        let complete = Arc::new(Barrier::new(2));
        let signal = Arc::new(std::sync::atomic::AtomicBool::new(false));
        assert!(wake.arm(|| {
            let entered = entered.clone();
            let complete = complete.clone();
            let signal = signal.clone();
            Arc::new(move || {
                entered.wait();
                complete.wait();
                signal.store(true, std::sync::atomic::Ordering::Release);
            })
        }));
        entered.wait();
        let shared = wake.arm(|| panic!("duplicate wait for the same fence"));
        complete.wait();
        wake.release();
        assert!(shared);
        assert!(signal.load(std::sync::atomic::Ordering::Acquire));
        assert!(wake.front.is_none());
    }

    #[test]
    fn a_fence_signalling_before_park_leaves_a_notification() {
        let mut wake = ResultWake::default();
        assert!(wake.arm(|| Arc::new(|| {})));
        let deadline = Instant::now() + Duration::from_secs(5);
        while wake
            .front
            .as_ref()
            .unwrap()
            .target
            .lock()
            .unwrap()
            .is_some()
        {
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        // The worker has already sent the notification. A caller that
        // consumed that token must never be told to wait indefinitely.
        assert!(!wake.arm(|| panic!("fence still belongs to this submission")));
        wake.release();
    }
}
