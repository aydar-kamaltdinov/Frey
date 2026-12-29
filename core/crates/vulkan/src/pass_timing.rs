// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Device time of every rendering pass and of the work between passes (debugging, env
//! `FREY_PASS_TIMING=1`): where the GPU's time of a frame goes.
//!
//! Each submission slot owns a timestamp pool. A mark is written outside rendering passes —
//! before a pass begins (labelled with the pass) and after it ends (labelled "between
//! passes": barriers, copies, uploads, clears) — so consecutive marks split the submission's
//! device time into intervals that add up to all of it. The interval from mark i to mark
//! i + 1 belongs to mark i's label. Timestamps use ALL_COMMANDS: written once the commands
//! before them finished, which serializes passes a little (only while debugging).
//!
//! Marks past `MARK_CAPACITY` in one submission are counted and reported, not dropped
//! silently. Sources: Khronos `vkCmdWriteTimestamp2`, `vkGetQueryPoolResults`.

use crate::device::Device;
use ash::vk;
use frey_gpu::fast_hash::FastMap;

/// Timestamps per submission slot (the busiest submissions have a few hundred passes)
pub(crate) const MARK_CAPACITY: u32 = 1024;
/// Frames per printed window of pass times
pub(crate) const WINDOW_FRAMES: u64 = 300;
/// Labels whose pixel shaders are listed, and how many of them
const SHADERS_FOR_LABELS: usize = 2;
const SHADERS_LISTED: usize = 15;
/// Labels listed in the report, by total time
const LISTED: usize = 30;
const NANOS_PER_MILLI: f64 = 1_000_000.0;
const NANOS_PER_MICRO: f64 = 1_000.0;

/// Includes the image transfer, guest conversion and visibility barriers.
pub(crate) const GUEST_STORE: &str = "resolve: store in guest RAM";

/// Label of the work after a pass ends until the next mark
pub(crate) const BETWEEN_PASSES: &str = "between passes (barriers, copies, uploads, clears)";

pub(crate) fn enabled_from_env() -> bool {
    std::env::var("FREY_PASS_TIMING").as_deref() == Ok("1")
}

/// One slot's pool and the labels of the marks written in its current recording
#[derive(Default)]
pub(crate) struct SlotMarks {
    pool: Option<vk::QueryPool>,
    /// (label, draws recorded after this mark until the next one)
    labels: Vec<(String, u32)>,
    /// Draws by pixel shader part key after each mark (index into `labels`)
    shaders: Vec<(u32, u64)>,
    /// Marks asked for past the capacity in this recording
    overflow: u32,
}

impl SlotMarks {
    pub(crate) fn new(device: &Device, enabled: bool) -> Self {
        if !enabled || device.timestamp_period.is_none() {
            return Self::default();
        }
        // SAFETY: the live device owns this pool; it follows the slot's lifetime
        let pool = unsafe {
            device.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(MARK_CAPACITY),
                None,
            )
        }
        .ok();
        Self {
            pool,
            labels: Vec::new(),
            shaders: Vec::new(),
            overflow: 0,
        }
    }

    /// A new recording of the slot: its pool, reset in the command buffer
    pub(crate) fn restart(&mut self) -> Option<vk::QueryPool> {
        self.labels.clear();
        self.shaders.clear();
        self.overflow = 0;
        self.pool
    }

    /// The query index for a new mark labelled `label` (None: disabled or full)
    pub(crate) fn next(&mut self, label: impl FnOnce() -> String) -> Option<(vk::QueryPool, u32)> {
        let pool = self.pool?;
        if self.labels.len() as u32 >= MARK_CAPACITY {
            self.overflow += 1;
            return None;
        }
        self.labels.push((label(), 0));
        Some((pool, self.labels.len() as u32 - 1))
    }

    /// A draw recorded after the latest mark
    pub(crate) fn count_draw(&mut self, pixel_key: u64) {
        if let Some(last) = self.labels.last_mut() {
            last.1 += 1;
            self.shaders.push((self.labels.len() as u32 - 1, pixel_key));
        }
    }

    /// The slot's fence signaled: its intervals added to `totals`
    pub(crate) fn collect(&self, device: &Device, totals: &mut Totals) {
        let (Some(pool), Some(period)) = (self.pool, device.timestamp_period) else {
            return;
        };
        totals.overflow += self.overflow as u64;
        let used = self.labels.len();
        if used < 2 {
            return;
        }
        let mut results = vec![[0u64; 2]; used];
        // SAFETY: the queries 0..used were reset and written by the completed submission
        let read = unsafe {
            device.device.get_query_pool_results(
                pool,
                0,
                &mut results,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        if read.is_err() || results.iter().any(|r| r[1] == 0) {
            totals.unreadable += 1;
            return;
        }
        let mut interval_nanos = vec![0f64; used];
        let mask = u64::MAX >> (u64::BITS - device.timestamp_valid_bits.clamp(1, u64::BITS));
        for index in 0..used - 1 {
            let ticks = results[index + 1][0].wrapping_sub(results[index][0]) & mask;
            let nanos = ticks as f64 * f64::from(period);
            let (label, draws) = &self.labels[index];
            let entry = totals.by_label.entry(label.clone()).or_default();
            entry.0 += nanos;
            entry.1 += 1;
            entry.2 += *draws as u64;
            totals.all_nanos += nanos;
            interval_nanos[index] = nanos;
        }
        // Each draw's share of its interval, by pixel shader: an even split per draw (marks are
        // outside passes, so a draw's own time is not measured)
        for &(index, pixel) in &self.shaders {
            let (label, draws) = &self.labels[index as usize];
            let share = interval_nanos[index as usize] / (*draws).max(1) as f64;
            let entry = totals.by_shader.entry((label.clone(), pixel)).or_default();
            entry.0 += share;
            entry.1 += 1;
        }
    }

    /// No command buffer will use this slot again
    pub(crate) fn destroy(&self, device: &ash::Device) {
        if let Some(pool) = self.pool {
            // SAFETY: the caller guarantees the slot is no longer in use
            unsafe { device.destroy_query_pool(pool, None) };
        }
    }
}

/// Device time by label since the last completed window.
#[derive(Default)]
pub(crate) struct Totals {
    /// label → (nanoseconds, intervals, draws)
    by_label: FastMap<String, (f64, u64, u64)>,
    /// (label, pixel part key) → (nanoseconds by even split, draws)
    by_shader: FastMap<(String, u64), (f64, u64)>,
    all_nanos: f64,
    overflow: u64,
    unreadable: u64,
}

impl Totals {
    pub(crate) fn report(&self, frames: u64) -> String {
        if self.by_label.is_empty() {
            return String::new();
        }
        // Frame reports pass the running frame count, but the totals are
        // reset after each complete window. Its final frame still belongs to it.
        let frames = (frames.saturating_sub(1) % WINDOW_FRAMES + 1) as f64;
        let mut rows: Vec<_> = self.by_label.iter().collect();
        rows.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        let mut out = format!(
            "\n  pass timing (FREY_PASS_TIMING): {:.2} ms of device time a frame in all; {} marks over capacity, {} submissions unreadable; by label (ms a frame, share, intervals a frame, draws a frame):",
            self.all_nanos / NANOS_PER_MILLI / frames,
            self.overflow,
            self.unreadable
        );
        let top: Vec<String> = rows
            .iter()
            .take(SHADERS_FOR_LABELS)
            .map(|(label, _)| (*label).clone())
            .collect();
        for (label, (nanos, count, draws)) in rows.into_iter().take(LISTED) {
            out += &format!(
                "\n    {:>6.2} ms {:>5.1}% {:>6.1}x {:>7.1} draws  {label}",
                nanos / NANOS_PER_MILLI / frames,
                nanos / self.all_nanos.max(1.0) * 100.0,
                *count as f64 / frames,
                *draws as f64 / frames
            );
        }
        // A CPU wait can be long even when the store falls below the top passes.
        if let Some(&(nanos, count, _)) = self.by_label.get(GUEST_STORE) {
            out += &format!(
                "\n    guest RAM stores: {count}, {:.2} us per store",
                nanos / NANOS_PER_MICRO / count as f64
            );
        }
        for label in top {
            let mut shaders: Vec<_> = self
                .by_shader
                .iter()
                .filter(|((l, _), _)| *l == label)
                .collect();
            shaders.sort_by_key(|(_, (_, draws))| std::cmp::Reverse(*draws));
            out += &format!(
                "\n    pixel shaders of \"{label}\" (draws a frame, ms a frame by even split):"
            );
            for ((_, pixel), (nanos, draws)) in shaders.into_iter().take(SHADERS_LISTED) {
                out += &format!(
                    "\n      {pixel:016x} {:>6.1} draws {:>5.2} ms",
                    *draws as f64 / frames,
                    nanos / NANOS_PER_MILLI / frames
                );
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_uses_only_the_current_window_including_its_last_frame() {
        let mut times = Totals::default();
        times.all_nanos = WINDOW_FRAMES as f64 * NANOS_PER_MILLI;
        times
            .by_label
            .insert("pass".into(), (times.all_nanos, 1, 0));
        assert!(times
            .report(WINDOW_FRAMES * 2)
            .contains("1.00 ms of device time"));
        assert!(times
            .report(WINDOW_FRAMES + WINDOW_FRAMES / 2)
            .contains("2.00 ms of device time"));
    }

    #[test]
    fn guest_store_cost_is_per_operation_even_below_the_listing_limit() {
        let mut times = Totals::default();
        for n in 0..LISTED {
            times
                .by_label
                .insert(format!("pass {n}"), (NANOS_PER_MILLI, 1, 0));
        }
        times
            .by_label
            .insert(GUEST_STORE.into(), (15.0 * NANOS_PER_MICRO, 3, 0));
        times.all_nanos = LISTED as f64 * NANOS_PER_MILLI + 15.0 * NANOS_PER_MICRO;
        assert!(times
            .report(2)
            .contains("guest RAM stores: 3, 5.00 us per store"));
    }
}
