// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Device elapsed time for the renderer's existing submissions, without another wait.
//!
//! Sources: Khronos Vulkan specification, `vkCmdWriteTimestamp2`,
//! `vkGetQueryPoolResults`, and `VkQueueFamilyProperties::timestampValidBits`:
//! <https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdWriteTimestamp2.html>
//! <https://docs.vulkan.org/refpages/latest/refpages/source/vkGetQueryPoolResults.html>
//! Khronos' timestamp query sample uses TOP_OF_PIPE and BOTTOM_OF_PIPE.
//! Each in-flight slot owns its queries. Each command buffer resets its own queries.
//! When a submission has an early command buffer, its interval starts at the earlier of
//! the two start timestamps. Results are read only after the submission's existing fence.
//! Intervals can overlap across submissions or include semaphore/dependency waits: their
//! sum is device elapsed time, not a hardware utilization counter.
//! Each interval must be shorter than one wrap of the device's timestamp counter.
//! `FREY_GPU_TIMING=0` disables timestamp pool allocation and all query commands.
//! `FREY_GPU_SUBMISSION_TRACE=1` also records the command buffers separately and logs
//! their raw timestamps alongside submission intervals and guest frame boundaries.

use crate::device::Device;
use ash::vk;

const BEGIN_QUERY: u32 = 0;
const END_QUERY: u32 = 1;
const MAIN_QUERY_COUNT: u32 = 2;
const EARLY_BEGIN_QUERY: u32 = MAIN_QUERY_COUNT;
const EARLY_END_QUERY: u32 = EARLY_BEGIN_QUERY + 1;
const QUERY_COUNT: u32 = EARLY_END_QUERY + 1;
const MIN_TIMESTAMP_BITS: u32 = 36;
const MAX_TIMESTAMP_BITS: u32 = u64::BITS;
const NANOS_PER_MILLI: f64 = 1_000_000.0;

#[derive(Clone, Copy)]
struct Clock {
    valid_bits: u32,
    period_ns: f32,
}

impl Clock {
    fn new(valid_bits: u32, period_ns: Option<f32>) -> Option<Self> {
        let period_ns = period_ns?;
        ((MIN_TIMESTAMP_BITS..=MAX_TIMESTAMP_BITS).contains(&valid_bits)
            && period_ns.is_finite()
            && period_ns > 0.0)
            .then_some(Self {
                valid_bits,
                period_ns,
            })
    }

    fn elapsed_ns(self, begin: u64, end: u64) -> f64 {
        let mask = u64::MAX >> (MAX_TIMESTAMP_BITS - self.valid_bits);
        // Subtract before conversion to float, preserving short intervals on old clocks.
        (end.wrapping_sub(begin) & mask) as f64 * f64::from(self.period_ns)
    }
}

/// Optional diagnostics: an allocation failure drops timing, not rendering.
#[derive(Default, Clone, Copy)]
pub(crate) struct Submission {
    pool: Option<vk::QueryPool>,
    creation_error: Option<vk::Result>,
    trace_parts: bool,
}

impl Submission {
    pub(crate) fn new(device: &Device, enabled: bool) -> Self {
        if !enabled || Clock::new(device.timestamp_valid_bits, device.timestamp_period).is_none() {
            return Self::default();
        }
        let trace_parts = trace_enabled();
        let query_count = if trace_parts {
            QUERY_COUNT
        } else {
            EARLY_END_QUERY
        };
        // SAFETY: the live device owns this query pool; it follows the slot's lifetime.
        match unsafe {
            device.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(query_count),
                None,
            )
        } {
            Ok(pool) => Self {
                pool: Some(pool),
                creation_error: None,
                trace_parts,
            },
            Err(error) => Self {
                creation_error: Some(error),
                ..Self::default()
            },
        }
    }

    pub(crate) fn has_queries(&self) -> bool {
        self.pool.is_some()
    }

    /// The slot's main command buffer just began recording and its last use retired.
    pub(crate) unsafe fn begin_main(&self, device: &ash::Device, command: vk::CommandBuffer) {
        // SAFETY: the caller guarantees recording and exclusive reuse of this slot.
        unsafe { self.begin_at(device, command, BEGIN_QUERY, MAIN_QUERY_COUNT) };
    }

    /// The early command buffer just began recording and its last use retired.
    pub(crate) unsafe fn begin_early(&self, device: &ash::Device, command: vk::CommandBuffer) {
        // SAFETY: the caller guarantees recording and exclusive reuse of this slot.
        let count = if self.trace_parts { 2 } else { 1 };
        unsafe { self.begin_at(device, command, EARLY_BEGIN_QUERY, count) };
    }

    unsafe fn begin_at(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        query: u32,
        count: u32,
    ) {
        if let Some(pool) = self.pool {
            // SAFETY: the recorder is at the start of this command buffer. The other
            // command buffer names a disjoint query range.
            unsafe {
                device.cmd_reset_query_pool(command, pool, query, count);
                device.cmd_write_timestamp2(
                    command,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    pool,
                    query,
                );
            }
        }
    }

    /// The slot's recording has begun and all its rendering passes have ended.
    pub(crate) unsafe fn end(&self, device: &ash::Device, command: vk::CommandBuffer) {
        unsafe { self.end_at(device, command, END_QUERY) };
    }

    /// The early recording is about to end.
    pub(crate) unsafe fn end_early(&self, device: &ash::Device, command: vk::CommandBuffer) {
        if self.trace_parts {
            unsafe { self.end_at(device, command, EARLY_END_QUERY) };
        }
    }

    unsafe fn end_at(&self, device: &ash::Device, command: vk::CommandBuffer, query: u32) {
        if let Some(pool) = self.pool {
            // SAFETY: this query was reset in begin and has not been written since then.
            unsafe {
                device.cmd_write_timestamp2(
                    command,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    pool,
                    query,
                );
            }
        }
    }

    /// The existing fence for this slot has signaled, before the queries are reset again.
    pub(crate) unsafe fn collect(
        &self,
        device: &Device,
        began_early: bool,
        statistics: &mut Statistics,
        submission: u64,
    ) {
        if let Some(error) = self.creation_error {
            statistics.failed += 1;
            statistics.last_error = Some(error);
            return;
        }
        let Some(pool) = self.pool else { return };
        let Some(clock) = Clock::new(device.timestamp_valid_bits, device.timestamp_period) else {
            return;
        };
        // Each query has a u64 result followed by its u64 availability. No WAIT flag:
        // the renderer already waited on the submission fence before calling us.
        let mut results = [[0u64; 2]; QUERY_COUNT as usize];
        let count = match (began_early, self.trace_parts) {
            (true, true) => QUERY_COUNT,
            (true, false) => EARLY_END_QUERY,
            (false, _) => MAIN_QUERY_COUNT,
        };
        let results = &mut results[..count as usize];
        // SAFETY: these queries were reset/written by the completed slot submission.
        // A main-only submission leaves the previous early slot result unobserved.
        let result = unsafe {
            device.device.get_query_pool_results(
                pool,
                0,
                results,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        match result {
            Ok(()) => {
                if let Some(interval) = statistics.record_results(clock, results) {
                    statistics.trace_submission(clock, submission, interval, results);
                }
            }
            Err(vk::Result::NOT_READY) => statistics.unavailable += 1,
            Err(error) => {
                statistics.failed += 1;
                statistics.last_error = Some(error);
            }
        }
    }

    /// No submitted or recorded command buffer will use this slot again.
    pub(crate) unsafe fn destroy(self, device: &ash::Device) {
        if let Some(pool) = self.pool {
            // SAFETY: the caller guarantees that the slot is no longer in use.
            unsafe { device.destroy_query_pool(pool, None) };
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Interval {
    begin: u64,
    end: u64,
}

#[derive(Default)]
pub(crate) struct Statistics {
    enabled: bool,
    trace: bool,
    count: u64,
    with_early: u64,
    total_ns: f64,
    longest_ns: f64,
    unavailable: u64,
    failed: u64,
    last_error: Option<vk::Result>,
}

fn trace_enabled() -> bool {
    std::env::var("FREY_GPU_SUBMISSION_TRACE").as_deref() == Ok("1")
}

impl Statistics {
    pub(crate) fn from_env() -> Self {
        Self {
            enabled: std::env::var("FREY_GPU_TIMING").as_deref() != Ok("0"),
            trace: trace_enabled(),
            ..Self::default()
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn completed(&self) -> (u64, f64, f64, u64, u64) {
        (
            self.count,
            self.total_ns,
            self.longest_ns,
            self.unavailable,
            self.failed,
        )
    }

    fn record_results(&mut self, clock: Clock, results: &[[u64; 2]]) -> Option<Interval> {
        if results.iter().any(|query| query[1] == 0) {
            self.unavailable += 1;
            return None;
        }
        let mut begin = results[BEGIN_QUERY as usize][0];
        let end = results[END_QUERY as usize][0];
        let mut elapsed_ns = clock.elapsed_ns(begin, end);
        if let Some(&[early_begin, _]) = results.get(EARLY_BEGIN_QUERY as usize) {
            self.with_early += 1;
            // The command buffers can overlap. Compare wrap-safe durations to their
            // common end instead of ordering raw timestamps on a wrapping clock.
            let early_ns = clock.elapsed_ns(early_begin, end);
            if early_ns > elapsed_ns {
                begin = early_begin;
                elapsed_ns = early_ns;
            }
        }
        self.count += 1;
        self.total_ns += elapsed_ns;
        self.longest_ns = self.longest_ns.max(elapsed_ns);
        Some(Interval { begin, end })
    }

    fn trace_submission(
        &self,
        clock: Clock,
        submission: u64,
        interval: Interval,
        results: &[[u64; 2]],
    ) {
        if self.trace {
            eprintln!(
                "GPU submission {submission} begin={} end={} valid_bits={} period_ns={}",
                interval.begin, interval.end, clock.valid_bits, clock.period_ns
            );
            if let [[main_begin, _], [main_end, _], [early_begin, _], [early_end, _]] = results {
                eprintln!(
                    "GPU submission parts {submission} main_begin={main_begin} main_end={main_end} early_begin={early_begin} early_end={early_end}",
                );
            }
        }
    }

    /// The next submission number is the exclusive end of this guest frame's work.
    pub(crate) fn trace_frame_boundary(&self, frame: u64, next_submission: u64) {
        if self.enabled && self.trace {
            eprintln!("GPU frame {frame} end_submission={next_submission}");
        }
    }

    pub(crate) fn report(&self, device: &Device, pending: usize, frames: u64) -> String {
        let support = Clock::new(device.timestamp_valid_bits, device.timestamp_period).is_some();
        let pending = if self.enabled { pending } else { 0 };
        let mean_ns = if self.count == 0 {
            0.0
        } else {
            self.total_ns / self.count as f64
        };
        let completed_ms = self.total_ns / NANOS_PER_MILLI;
        let per_frame = if frames > 0 && self.count > 0 {
            format!(
                "; {:.3} ms/frame summed device intervals",
                completed_ms / frames as f64
            )
        } else {
            String::new()
        };
        format!(
            "\n  GPU timestamps: enabled {}, supported {support}, {} valid bits, {:?} ns/tick; {} completed intervals, {pending} pending, {:.3} ms total, {:.3} ms mean, {:.3} ms longest; {} unavailable, {} failed (last {:?}){per_frame}; {} intervals include an early command buffer; device elapsed intervals may overlap or include waits",
            self.enabled, device.timestamp_valid_bits, device.timestamp_period, self.count,
            completed_ms, mean_ns / NANOS_PER_MILLI,
            self.longest_ns / NANOS_PER_MILLI, self.unavailable, self.failed, self.last_error,
            self.with_early,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_clock_requires_valid_bits_and_a_positive_finite_period() {
        for (bits, period) in [
            (0, Some(1.0)),
            (35, Some(1.0)),
            (65, Some(1.0)),
            (36, None),
            (36, Some(0.0)),
            (36, Some(-1.0)),
            (36, Some(f32::NAN)),
            (36, Some(f32::INFINITY)),
        ] {
            assert!(Clock::new(bits, period).is_none());
        }
        assert!(Clock::new(36, Some(1.0)).is_some());
        assert!(Clock::new(64, Some(0.5)).is_some());
    }

    #[test]
    fn elapsed_time_wraps_at_the_queue_width_before_scaling() {
        let clock = Clock::new(36, Some(2.5)).unwrap();
        assert_eq!(clock.elapsed_ns((1 << 36) - 3, 5), 20.0);
        assert_eq!(clock.elapsed_ns((7 << 36) | 42, (9 << 36) | 46), 10.0);
        let clock = Clock::new(64, Some(0.5)).unwrap();
        assert_eq!(clock.elapsed_ns(u64::MAX - 3, 4), 4.0);
        assert_eq!(clock.elapsed_ns(u64::MAX - 10, u64::MAX - 7), 1.5);
    }

    #[test]
    fn completed_intervals_accumulate_without_counting_missing_results() {
        let mut statistics = Statistics::default();
        let clock = Clock::new(36, Some(1.0)).unwrap();
        assert!(statistics
            .record_results(clock, &[[10, 1], [2_000_010, 1]])
            .is_some());
        assert!(statistics
            .record_results(clock, &[[20, 1], [6_000_020, 1]])
            .is_some());
        assert!(statistics
            .record_results(clock, &[[0, 0], [u64::MAX, 1]])
            .is_none());
        assert!(statistics
            .record_results(clock, &[[u64::MAX, 1], [0, 0]])
            .is_none());
        assert_eq!(statistics.count, 2);
        assert_eq!(statistics.total_ns, 8_000_000.0);
        assert_eq!(statistics.longest_ns, 6_000_000.0);
        assert_eq!(statistics.unavailable, 2);
    }

    #[test]
    fn early_submissions_measure_the_earliest_available_start_across_wrap() {
        let mut statistics = Statistics::default();
        let clock = Clock::new(36, Some(1.0)).unwrap();
        let first =
            statistics.record_results(clock, &[[3, 1], [15, 1], [(1 << 36) - 10, 1], [1, 1]]);
        assert_eq!(
            first,
            Some(Interval {
                begin: (1 << 36) - 10,
                end: 15
            })
        );
        assert_eq!(
            statistics.record_results(clock, &[[5, 1], [20, 1], [10, 1]]),
            Some(Interval { begin: 5, end: 20 })
        );
        assert!(statistics
            .record_results(clock, &[[1, 1], [25, 1], [0, 0]])
            .is_none());
        assert_eq!(statistics.count, 2);
        assert_eq!(statistics.with_early, 2);
        assert_eq!(statistics.total_ns, 40.0);
        assert_eq!(statistics.longest_ns, 25.0);
        assert_eq!(statistics.unavailable, 1);
    }
}
