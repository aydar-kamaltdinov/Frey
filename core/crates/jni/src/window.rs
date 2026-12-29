// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Frames straight into an Android window (the app's SurfaceView): each presented frame is
//! copied into the window's next buffer and posted from the thread that presents it, so the
//! UI thread neither polls nor converts frames. The window scales the buffer to its size.
//!
//! The display queue and pacing are independent of the platform window implementation.

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// One presented frame, RGBA bytes row by row.
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[cfg(target_os = "android")]
mod android;
#[cfg(target_os = "android")]
pub use android::Window;

#[cfg(not(target_os = "android"))]
mod headless;
#[cfg(not(target_os = "android"))]
pub use headless::Window;

/// Frames waiting for the display thread, with when each arrived, and whether it should stop.
#[derive(Default)]
struct Mailbox {
    frames: std::collections::VecDeque<(Arc<Frame>, Instant)>,
    stop: bool,
}

/// CPU copies arrive at most 60 times a second (`session::MAX_SHOWN_PER_SECOND`).
/// Round that fallback cadence to microseconds. The swapchain has its own display timing.
const COPY_HZ: u64 = 60;
const REFRESH: Duration = Duration::from_micros(1_000_000u64.div_ceil(COPY_HZ));
/// Frames kept waiting at most: more means the screen fell behind, and the oldest go
const QUEUED_FRAMES: usize = 3;
/// Weight of a new arrival interval in the running estimate of the game's frame period
const PERIOD_SMOOTHING: f64 = 0.1;
/// Arrival gaps longer than this are pauses (loading), not the frame rate
const LONGEST_PERIOD: Duration = Duration::from_millis(100);

/// The game's frame period from frame arrivals: a running average, rounded to whole
/// refreshes (a 30 fps movie: 2), so frames go out at a steady pace whatever the jitter of
/// their arrival (the emulation hands them over between slices and GPU read-backs).
#[derive(Default)]
struct Pacer {
    last_arrival: Option<Instant>,
    average: Option<f64>,
}

impl Pacer {
    fn arrived(&mut self, at: Instant) {
        if let Some(last) = self.last_arrival {
            let gap = at.duration_since(last);
            if gap < LONGEST_PERIOD {
                let gap = gap.as_secs_f64();
                self.average = Some(match self.average {
                    Some(average) => average + (gap - average) * PERIOD_SMOOTHING,
                    None => gap,
                });
            }
        }
        self.last_arrival = Some(at);
    }

    fn period(&self) -> Duration {
        let refreshes = self.average.map_or(1.0, |average| {
            (average / REFRESH.as_secs_f64()).round().max(1.0)
        });
        REFRESH.mul_f64(refreshes)
    }
}

/// A new frame or a spurious notification must not advance the reserved frame's
/// deadline. Dropping the display cancels the wait under the same queue lock.
fn wait_for_post(mailbox: MutexGuard<'_, Mailbox>, ready: &Condvar, due: Instant) -> bool {
    let remaining = due.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return !mailbox.stop;
    }
    let (mailbox, _) = ready
        .wait_timeout_while(mailbox, remaining, |mailbox| !mailbox.stop)
        .unwrap_or_else(|poison| poison.into_inner());
    !mailbox.stop
}

/// A thread that shows frames in a window at the game's steady pace: the presenter queues
/// frames (never waiting for the screen, whose buffers are released at its refresh), and
/// the thread posts one per period (`Pacer`). Arrival jitter showed a 30 fps movie with
/// gaps of 1, 3 and 4 refreshes and lost frames (2026-10-27, screen recordings against the
/// reference emulator). When frames come faster than the screen takes them, the oldest
/// go. Stops, and lets the window go, when dropped.
pub struct Display {
    mailbox: Arc<(Mutex<Mailbox>, Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Display {
    pub fn start(mut window: Window) -> Self {
        let mailbox: Arc<(Mutex<Mailbox>, Condvar)> = Arc::default();
        let shared = mailbox.clone();
        let thread = std::thread::Builder::new()
            .name("frey-display".into())
            .spawn(move || {
                let mut pacer = Pacer::default();
                let mut next_post: Option<Instant> = None;
                loop {
                    let frame = {
                        let (lock, ready) = &*shared;
                        let mut mailbox = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                        loop {
                            if mailbox.stop {
                                return;
                            }
                            if let Some((frame, arrived)) = mailbox.frames.pop_front() {
                                pacer.arrived(arrived);
                                if let Some(due) = next_post {
                                    if !wait_for_post(mailbox, ready, due) {
                                        return;
                                    }
                                }
                                break frame;
                            }
                            mailbox = ready
                                .wait(mailbox)
                                .unwrap_or_else(|poison| poison.into_inner());
                        }
                    };
                    let posted = Instant::now();
                    window.show(&frame);
                    let period = pacer.period();
                    next_post = Some(match next_post {
                        Some(due) if due + period > posted => due + period,
                        _ => posted + period,
                    });
                }
            })
            .ok();
        Self { mailbox, thread }
    }

    /// Queues `frame` for the display thread (dropping the oldest when too many wait).
    pub fn show(&self, frame: &Arc<Frame>) {
        let (lock, ready) = &*self.mailbox;
        let mut mailbox = lock.lock().unwrap_or_else(|poison| poison.into_inner());
        mailbox.frames.push_back((frame.clone(), Instant::now()));
        while mailbox.frames.len() > QUEUED_FRAMES {
            mailbox.frames.pop_front();
        }
        drop(mailbox);
        ready.notify_one();
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        let (lock, ready) = &*self.mailbox;
        lock.lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .stop = true;
        ready.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropping_the_display_cancels_a_pending_post() {
        use std::sync::mpsc::channel;

        const WATCHDOG: Duration = Duration::from_secs(5);
        let display = Display {
            mailbox: Arc::default(),
            thread: None,
        };
        let shared = display.mailbox.clone();
        let (entered, waiting) = channel();
        let (post, result) = channel();
        let thread = std::thread::spawn(move || {
            let (lock, ready) = &*shared;
            let mailbox = lock.lock().unwrap();
            entered.send(()).unwrap();
            post.send(wait_for_post(mailbox, ready, Instant::now() + 2 * WATCHDOG))
                .unwrap();
        });
        // Drop must take the lock held by the thread until it starts waiting.
        waiting.recv_timeout(WATCHDOG).unwrap();
        drop(display);
        assert!(!result.recv_timeout(WATCHDOG).unwrap());
        thread.join().unwrap();
    }
}
