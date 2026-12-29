// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! What the render threads wait for, readable from any thread without locks, and a watchdog
//! that reports a wait lasting longer than `STALL_SECONDS` to the system log (logcat on
//! Android, stderr elsewhere).
//!
//! A hung GPU thread holds the command processor's lock, so the session's report cannot ask
//! the renderer anything then: these markers are what it and the watchdog read instead.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use std::sync::mpsc::{channel, RecvTimeoutError, Sender};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::frame_costs::now_nanos;

/// A wait (or operation) this long is reported, once per wait
const STALL_SECONDS: u64 = 3;
const CHECK_PERIOD: Duration = Duration::from_secs(1);

/// What the GPU thread waits for
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub(crate) enum Wait {
    None = 0,
    /// The fence of submission `detail`
    Fence = 1,
    /// The recording thread to finish what it was handed
    RecorderSync = 2,
    /// The reset of a slot's pools (ticket `detail`)
    PoolReset = 3,
    /// The recording thread to submit batch `detail` to the GPU queue
    QueueSubmit = 4,
}

const WAIT_NAMES: [&str; 5] = [
    "nothing",
    "the fence of submission",
    "the recording thread",
    "a pool reset, ticket",
    "the recording thread to queue submission",
];

/// What the recording thread is doing
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub(crate) enum Op {
    Idle = 0,
    Begin = 1,
    Commands = 2,
    Draw = 3,
    Submit = 4,
    Present = 5,
    Window = 6,
    Host = 7,
    /// Waiting for a draw's pipeline (`pipeline_pool`)
    Pipeline = 8,
}

const OP_NAMES: [&str; 9] = [
    "idle",
    "beginning a command buffer",
    "recording commands",
    "recording a draw",
    "submitting",
    "blitting a frame to present",
    "changing the window",
    "host work",
    "waiting for a draw's pipeline",
];

static GPU_WAIT: AtomicU32 = AtomicU32::new(0);
static GPU_DETAIL: AtomicU64 = AtomicU64::new(0);
static GPU_SINCE: AtomicU64 = AtomicU64::new(0);
static RECORDER_OP: AtomicU32 = AtomicU32::new(0);
static RECORDER_SINCE: AtomicU64 = AtomicU64::new(0);
/// Submissions the recording thread submitted (the last number + 1) and failed
static SUBMITTED: AtomicU64 = AtomicU64::new(0);
static SUBMIT_FAILURES: AtomicU64 = AtomicU64::new(0);

/// The renderer's report as of its last publication (`publish_report`), for a session report
/// written while the GPU thread holds the command processor
static PUBLISHED_REPORT: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Stores the renderer's report for `published_report`
pub(crate) fn publish_report(report: String) {
    *PUBLISHED_REPORT.lock().unwrap_or_else(|p| p.into_inner()) = report;
}

/// The renderer's last published report (empty before the first)
pub fn published_report() -> String {
    PUBLISHED_REPORT
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
}

/// The GPU thread begins waiting for `wait`
pub(crate) fn gpu_waits(wait: Wait, detail: u64) {
    GPU_DETAIL.store(detail, Ordering::Relaxed);
    GPU_SINCE.store(now_nanos(), Ordering::Relaxed);
    GPU_WAIT.store(wait as u32, Ordering::Release);
}

/// The GPU thread's wait ended
pub(crate) fn gpu_done() {
    GPU_WAIT.store(Wait::None as u32, Ordering::Release);
}

/// The recording thread begins `op` (`Op::Idle` when it waits for work)
pub(crate) fn recorder_does(op: Op) {
    RECORDER_SINCE.store(now_nanos(), Ordering::Relaxed);
    RECORDER_OP.store(op as u32, Ordering::Release);
}

pub(crate) fn submitted(number: u64, ok: bool) {
    if ok {
        SUBMITTED.store(number + 1, Ordering::Release);
    } else {
        SUBMIT_FAILURES.fetch_add(1, Ordering::Relaxed);
    }
}

/// Both threads' state now, for reports and the watchdog; `long` only waits over
/// `STALL_SECONDS`
pub fn describe() -> String {
    let now = now_nanos();
    let seconds =
        |since: &AtomicU64| now.saturating_sub(since.load(Ordering::Relaxed)) as f64 / 1e9;
    let wait = GPU_WAIT.load(Ordering::Acquire) as usize;
    let gpu = if wait == 0 {
        "GPU thread not waiting in the renderer".to_string()
    } else {
        format!(
            "GPU thread waiting for {} {} for {:.1} s",
            WAIT_NAMES[wait.min(WAIT_NAMES.len() - 1)],
            GPU_DETAIL.load(Ordering::Relaxed),
            seconds(&GPU_SINCE)
        )
    };
    let op = RECORDER_OP.load(Ordering::Acquire) as usize;
    format!(
        "{gpu}; recording thread {} for {:.1} s, submitted up to {} ({} failed)",
        OP_NAMES[op.min(OP_NAMES.len() - 1)],
        seconds(&RECORDER_SINCE),
        SUBMITTED.load(Ordering::Acquire),
        SUBMIT_FAILURES.load(Ordering::Relaxed)
    )
}

/// Owned by the recording thread. Shutdown interrupts the timer even if the
/// title exits before the first check.
pub(crate) struct Watchdog {
    stop: Sender<()>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Start a fresh report when the next title takes over the Vulkan device.
pub(crate) fn start_watchdog() -> Option<Watchdog> {
    gpu_done();
    recorder_does(Op::Idle);
    SUBMITTED.store(0, Ordering::Relaxed);
    SUBMIT_FAILURES.store(0, Ordering::Relaxed);
    publish_report(String::new());

    let (stop, receiver) = channel();
    let thread = std::thread::Builder::new()
        .name("frey-watchdog".into())
        .spawn(move || {
            let mut reported = (0u64, 0u64);
            while receiver.recv_timeout(CHECK_PERIOD) == Err(RecvTimeoutError::Timeout) {
                let now = now_nanos();
                let limit = STALL_SECONDS * 1_000_000_000;
                let gpu_since = GPU_SINCE.load(Ordering::Relaxed);
                let gpu_long =
                    GPU_WAIT.load(Ordering::Acquire) != 0 && now.saturating_sub(gpu_since) > limit;
                let op_since = RECORDER_SINCE.load(Ordering::Relaxed);
                let op_long = RECORDER_OP.load(Ordering::Acquire) != 0
                    && now.saturating_sub(op_since) > limit;
                if (gpu_long && reported.0 != gpu_since) || (op_long && reported.1 != op_since) {
                    reported = (
                        if gpu_long { gpu_since } else { reported.0 },
                        if op_long { op_since } else { reported.1 },
                    );
                    log(&format!("stall: {}", describe()));
                }
            }
        })
        .ok()?;
    Some(Watchdog {
        stop,
        thread: Some(thread),
    })
}

/// A line in the system log
pub(crate) fn log(line: &str) {
    #[cfg(target_os = "android")]
    {
        #[link(name = "log")]
        extern "C" {
            fn __android_log_write(
                priority: i32,
                tag: *const std::ffi::c_char,
                text: *const std::ffi::c_char,
            ) -> i32;
        }
        /// ANDROID_LOG_WARN
        const WARN: i32 = 5;
        let text = std::ffi::CString::new(line.replace('\0', " ")).unwrap_or_default();
        // SAFETY: two NUL-terminated strings that live through the call
        unsafe { __android_log_write(WARN, c"frey".as_ptr(), text.as_ptr()) };
    }
    #[cfg(not(target_os = "android"))]
    eprintln!("frey: {line}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_recorder_joins_its_watchdog() {
        for _ in 0..2 {
            let watchdog = start_watchdog().unwrap();
            let sender = watchdog.stop.clone();
            drop(watchdog);
            assert!(sender.send(()).is_err());
        }
    }
}
