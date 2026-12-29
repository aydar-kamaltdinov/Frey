// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Opt-in correlation of guest frames with the display timing records read by Presenter.
//! Android timing records share the request clock and report the application's present ID.
//! https://docs.vulkan.org/refpages/latest/refpages/source/vkGetPastPresentationTimingGOOGLE.html

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use ash::vk;

const HISTORY: usize = 512;
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("FREY_LOG_PRESENT_IDS").as_deref() == Ok("1"))
}

/// Attach once per executable. Swap markers also cover frames with no presented image.
/// Their frame numbers survive swapchain replacement, but restart with the processor.
pub fn pm4_observer() -> Option<Box<dyn FnMut(u64) + Send>> {
    if !enabled() {
        return None;
    }
    eprintln!("present trace event=executable");
    Some(Box::new(|frame| {
        let marker_ns = monotonic_ns();
        eprintln!("present trace event=pm4 frame={frame} marker_ns={marker_ns}");
    }))
}

#[derive(Clone, Copy)]
pub(super) struct Request {
    id: u32,
    sequence: u64,
    frame: u64,
    submission: u64,
    queued_ns: u64,
}

pub(super) struct Trace {
    generation: u64,
    next_sequence: u64,
    recent: Box<[Option<Request>; HISTORY]>,
}

impl Trace {
    pub(super) fn start(timing_supported: bool) -> Option<Self> {
        if !enabled() {
            return None;
        }
        if !timing_supported {
            eprintln!("present trace event=unavailable reason=display_timing");
            return None;
        }
        let generation = NEXT_GENERATION
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .ok()?;
        eprintln!("present trace event=begin generation={generation}");
        Some(Self {
            generation,
            next_sequence: 0,
            recent: Box::new([None; HISTORY]),
        })
    }

    pub(super) fn request(&mut self, id: u32, frame: u64, submission: u64) -> Option<Request> {
        let sequence = self.next_sequence;
        self.next_sequence = sequence.checked_add(1)?;
        Some(Request {
            id,
            sequence,
            frame,
            submission,
            queued_ns: monotonic_ns(),
        })
    }

    pub(super) fn result(&mut self, request: Request, result: Result<bool, vk::Result>) {
        let Request {
            id,
            sequence,
            frame,
            submission,
            queued_ns,
        } = request;
        self.recent[id as usize % HISTORY] = result.is_ok().then_some(request);
        let status = match result {
            Ok(false) => vk::Result::SUCCESS,
            Ok(true) => vk::Result::SUBOPTIMAL_KHR,
            Err(error) => error,
        };
        eprintln!(
            "present trace event=queue generation={} id={id} sequence={sequence} frame={frame} submission={submission} queued_ns={queued_ns} result={status:?}",
            self.generation,
        );
    }

    fn matching_request(&self, id: u32, actual_ns: u64) -> Option<Request> {
        self.recent[id as usize % HISTORY].filter(|request| {
            // The same raw ID can be observed after rollover. A timing sample earlier
            // than this request belongs to an earlier lifetime of that ID.
            request.id == id && request.queued_ns != 0 && actual_ns >= request.queued_ns
        })
    }

    pub(super) fn timing(&self, timing: vk::PastPresentationTimingGOOGLE) {
        let vk::PastPresentationTimingGOOGLE {
            present_id: id,
            actual_present_time: actual_ns,
            earliest_present_time: earliest_ns,
            desired_present_time: desired_ns,
            present_margin: margin_ns,
        } = timing;
        if let Some(Request {
            sequence,
            frame,
            submission,
            ..
        }) = self.matching_request(id, actual_ns)
        {
            eprintln!(
                "present trace event=timing generation={} id={id} sequence={sequence} frame={frame} submission={submission} actual_ns={actual_ns} earliest_ns={earliest_ns} desired_ns={desired_ns} margin_ns={margin_ns}",
                self.generation,
            );
        } else {
            eprintln!(
                "present trace event=timing_unmatched generation={} id={id} actual_ns={actual_ns} earliest_ns={earliest_ns} desired_ns={desired_ns} margin_ns={margin_ns}",
                self.generation,
            );
        }
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        eprintln!("present trace event=end generation={}", self.generation);
    }
}

#[cfg(target_os = "android")]
fn monotonic_ns() -> u64 {
    let mut time = std::mem::MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: clock_gettime initializes time on success.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, time.as_mut_ptr()) } != 0 {
        return 0;
    }
    let time = unsafe { time.assume_init() };
    time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
}

#[cfg(not(target_os = "android"))]
fn monotonic_ns() -> u64 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_matches_across_wrap_and_rejects_an_earlier_use_of_the_same_id() {
        let mut trace = Trace {
            generation: 1,
            next_sequence: u64::from(u32::MAX),
            recent: Box::new([None; HISTORY]),
        };
        let before = Request {
            queued_ns: 10,
            ..trace.request(u32::MAX, 101, 201).unwrap()
        };
        let after = Request {
            queued_ns: 20,
            ..trace.request(0, 102, 202).unwrap()
        };
        trace.result(before, Ok(false));
        trace.result(after, Ok(true));
        assert_eq!(trace.matching_request(u32::MAX, 11).unwrap().frame, 101);
        assert_eq!(trace.matching_request(0, 21).unwrap().sequence, 1 << 32);
        assert!(trace.matching_request(0, 19).is_none());
        assert!(trace.matching_request(0, 0).is_none());

        let new = Request {
            queued_ns: 30,
            ..trace.request(HISTORY as u32, 103, 203).unwrap()
        };
        trace.result(new, Err(vk::Result::ERROR_OUT_OF_DATE_KHR));
        assert!(trace.matching_request(0, 22).is_none());
        assert!(trace.matching_request(HISTORY as u32, 31).is_none());
    }
}
