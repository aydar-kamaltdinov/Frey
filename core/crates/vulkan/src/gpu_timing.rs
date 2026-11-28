// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Device elapsed time for the renderer's existing submissions, without another wait.
//!
//! Sources: Khronos Vulkan specification, `vkCmdWriteTimestamp2`,
//! `vkGetQueryPoolResults`, and `VkQueueFamilyProperties::timestampValidBits`:
//! <https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdWriteTimestamp2.html>
//! <https://docs.vulkan.org/refpages/latest/refpages/source/vkGetQueryPoolResults.html>
//! Khronos' timestamp query sample uses TOP_OF_PIPE and BOTTOM_OF_PIPE.
//! Each in-flight slot owns its queries. They are reset in the recorded command buffer,
//! read only after that submission's existing fence, then reused with the slot.
//! Intervals can overlap across submissions or include semaphore/dependency waits: their
//! sum is device elapsed time, not a hardware utilization counter.
//! Each interval must be shorter than one wrap of the device's timestamp counter.
//! `FREY_GPU_TIMING=0` disables timestamp pool allocation and all query commands.

use crate::device::Device;
use ash::vk;

const BEGIN_QUERY: u32 = 0;
const END_QUERY: u32 = 1;
const QUERY_COUNT: u32 = 2;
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
}

impl Submission {
    pub(crate) fn new(device: &Device, enabled: bool) -> Self {
        if !enabled || Clock::new(device.timestamp_valid_bits, device.timestamp_period).is_none() {
            return Self::default();
        }
        // SAFETY: the live device owns this query pool; it follows the slot's lifetime.
        match unsafe {
            device.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(QUERY_COUNT),
                None,
            )
        } {
            Ok(pool) => Self {
                pool: Some(pool),
                creation_error: None,
            },
            Err(error) => Self {
                pool: None,
                creation_error: Some(error),
            },
        }
    }

    /// The slot's command buffer is recording, outside rendering; its last use retired.
    pub(crate) unsafe fn begin(&self, device: &ash::Device, command: vk::CommandBuffer) {
        if let Some(pool) = self.pool {
            // SAFETY: the caller guarantees recording and exclusive reuse of this slot.
            unsafe {
                device.cmd_reset_query_pool(command, pool, 0, QUERY_COUNT);
                device.cmd_write_timestamp2(
                    command,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    pool,
                    BEGIN_QUERY,
                );
            }
        }
    }

    /// The slot's recording has begun and all its rendering passes have ended.
    pub(crate) unsafe fn end(&self, device: &ash::Device, command: vk::CommandBuffer) {
        if let Some(pool) = self.pool {
            // SAFETY: this query was reset in begin and has not been written since then.
            unsafe {
                device.cmd_write_timestamp2(
                    command,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    pool,
                    END_QUERY,
                );
            }
        }
    }

    /// The existing fence for this slot has signaled, before the queries are reset again.
    pub(crate) unsafe fn collect(&self, device: &Device, statistics: &mut Statistics) {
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
        // SAFETY: both queries were reset/written by the completed slot submission.
        let result = unsafe {
            device.device.get_query_pool_results(
                pool,
                0,
                &mut results,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        match result {
            Ok(()) => statistics.record_results(clock, results),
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

#[derive(Default)]
pub(crate) struct Statistics {
    enabled: bool,
    count: u64,
    total_ns: f64,
    longest_ns: f64,
    unavailable: u64,
    failed: u64,
    last_error: Option<vk::Result>,
}

impl Statistics {
    pub(crate) fn from_env() -> Self {
        Self {
            enabled: std::env::var("FREY_GPU_TIMING").as_deref() != Ok("0"),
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

    fn record_results(&mut self, clock: Clock, results: [[u64; 2]; QUERY_COUNT as usize]) {
        if results.iter().any(|query| query[1] == 0) {
            self.unavailable += 1;
            return;
        }
        let elapsed_ns = clock.elapsed_ns(
            results[BEGIN_QUERY as usize][0],
            results[END_QUERY as usize][0],
        );
        self.count += 1;
        self.total_ns += elapsed_ns;
        self.longest_ns = self.longest_ns.max(elapsed_ns);
    }

    pub(crate) fn report(&self, device: &Device, pending: usize) -> String {
        let support = Clock::new(device.timestamp_valid_bits, device.timestamp_period).is_some();
        let pending = if self.enabled { pending } else { 0 };
        let mean_ns = if self.count == 0 {
            0.0
        } else {
            self.total_ns / self.count as f64
        };
        format!(
            "\n  GPU timestamps: enabled {}, supported {support}, {} valid bits, {:?} ns/tick; {} completed intervals, {pending} pending, {:.3} ms total, {:.3} ms mean, {:.3} ms longest; {} unavailable, {} failed (last {:?}); device elapsed intervals may overlap or include waits",
            self.enabled, device.timestamp_valid_bits, device.timestamp_period, self.count,
            self.total_ns / NANOS_PER_MILLI, mean_ns / NANOS_PER_MILLI,
            self.longest_ns / NANOS_PER_MILLI, self.unavailable, self.failed, self.last_error,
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
        statistics.record_results(clock, [[10, 1], [2_000_010, 1]]);
        statistics.record_results(clock, [[20, 1], [6_000_020, 1]]);
        statistics.record_results(clock, [[0, 0], [u64::MAX, 1]]);
        statistics.record_results(clock, [[u64::MAX, 1], [0, 0]]);
        assert_eq!(statistics.count, 2);
        assert_eq!(statistics.total_ns, 8_000_000.0);
        assert_eq!(statistics.longest_ns, 6_000_000.0);
        assert_eq!(statistics.unavailable, 2);
    }
}
