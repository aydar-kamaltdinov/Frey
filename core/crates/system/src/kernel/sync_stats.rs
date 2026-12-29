// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Cumulative per-System counts. Workers keep fast-path samples private until
//! they join. No shared counter, tracing or extra guest reads on a fast call.

use crate::hle::status;
use crate::kernel::objects::ObjectType;
use frey_gpu::fast_hash::FastMap;

mod repeats;

const MAX_SITES: usize = 256;
const SHOWN: usize = 8;

/// Thread, guest return address, handle and the object type already
/// obtained on the fast path. Handles may be reused during a run.
type MissSite = (u32, u32, u32, Option<u8>);

/// Whole worker turns containing at least one hint. This includes useful
/// work before the poll and time waiting for the kernel lock within a turn.
#[derive(Default)]
struct HintWork {
    turns: u64,
    hints: u64,
    instructions: u64,
    nanos: u64,
}

impl HintWork {
    fn line(&self, label: &str) -> String {
        format!(
            "hint turns ({label}): {} turns, {} hints, {} instructions, {} ns elapsed",
            self.turns, self.hints, self.instructions, self.nanos
        )
    }
}

#[derive(Default)]
pub(crate) struct SyncStats {
    pub stores: frey_cpu::jit::StoreProfile,
    pub rechecks: repeats::Rechecks,
    pub xma: crate::system::fast_calls::XmaRepeats,
    /// Null, zero, relative <=1/10/100/1000/>1000 us, absolute past/future.
    pub delay: [u64; 9],
    pub delay_apc: u64,
    /// Hit, zero miss, expired on entry, parked, invalid handle, APC.
    pub nt: [u64; 6],
    pub signalled: u64,
    pub expired: u64,
    pub backoff: [u64; 3],
    /// Idle, voluntary backoff, memory, fence, retry, stop. Like completions,
    /// updated under the kernel lock without another per-worker atomic.
    pub no_dispatch: [u64; 6],
    /// Subset of fence picks that kept the same watch after scheduler service.
    pub fence_continuations: u64,
    /// Subscribed waits still clear when the worker gave its registers back.
    pub clear_returns: u64,
    pub progress_signals: u64,
    pub spin_hints: u64,
    offered_fence: HintWork,
    other_hints: HintWork,
    pub observed_turns: u64,
    pub zero_turns: u64,
    pub yield_turns: u64,
    pub retry_turns: u64,
    sites: FastMap<(u32, u32), u64>,
    other: u64,
    misses: FastMap<MissSite, u64>,
    other_misses: u64,
}

impl SyncStats {
    /// Recorded once on return under the scheduler lock. A verified counter
    /// can change again before the scheduler decides whether to park.
    pub fn hint_turn(&mut self, fence: bool, hints: u64, instructions: u64, nanos: u64) {
        let work = if fence {
            &mut self.offered_fence
        } else {
            &mut self.other_hints
        };
        work.turns += 1;
        work.hints += hints;
        work.instructions += instructions;
        work.nanos += nanos;
    }

    pub fn hint_lines(&self) -> [String; 2] {
        [
            self.offered_fence.line("verified counter"),
            self.other_hints.line("other"),
        ]
    }

    pub fn delay(&mut self, value: Option<i64>, now: u64) {
        let bin = match value {
            None => 0,
            Some(0) => 1,
            Some(v) if v > 0 => {
                if v as u64 <= now {
                    7
                } else {
                    8
                }
            }
            Some(v) => match v.unsigned_abs() {
                1..=10 => 2,
                11..=100 => 3,
                101..=1000 => 4,
                1001..=10000 => 5,
                _ => 6,
            },
        };
        self.delay[bin] += 1;
    }

    pub fn site(&mut self, tid: u32, lr: u32, count: u64) {
        if self.sites.len() < MAX_SITES {
            *self.sites.entry((tid, lr)).or_default() += count;
        } else if let Some(n) = self.sites.get_mut(&(tid, lr)) {
            *n += count;
        } else {
            self.other += count;
        }
    }

    fn miss(&mut self, site: MissSite, count: u64) {
        if self.misses.len() < MAX_SITES {
            *self.misses.entry(site).or_default() += count;
        } else if let Some(n) = self.misses.get_mut(&site) {
            *n += count;
        } else {
            self.other_misses += count;
        }
    }

    pub fn immediate(
        &mut self,
        result: u64,
        zero: bool,
        lr: u32,
        handle: u32,
        kind: Option<ObjectType>,
    ) {
        self.nt[match result as u32 {
            status::TIMEOUT if zero => {
                if crate::system::profile_hints() {
                    self.miss((TID.get(), lr, handle, kind.map(ObjectType::raw)), 1);
                }
                1
            }
            status::TIMEOUT => 2,
            _ => 0,
        }] += 1;
    }

    pub fn complete(&mut self, result: u32) {
        if result == status::TIMEOUT {
            self.expired += 1;
        } else {
            self.signalled += 1;
        }
    }

    pub fn merge_fast(&mut self, samples: &mut Self) {
        self.xma.merge(&mut samples.xma);
        for (total, count) in self
            .delay
            .iter_mut()
            .zip(&mut samples.delay)
            .chain(self.nt.iter_mut().zip(&mut samples.nt))
            .chain(self.backoff.iter_mut().zip(&mut samples.backoff))
        {
            *total += std::mem::take(count);
        }
        for ((tid, lr), n) in samples.sites.drain() {
            self.site(tid, lr, n);
        }
        self.other += std::mem::take(&mut samples.other);
        for (site, count) in samples.misses.drain() {
            self.miss(site, count);
        }
        self.other_misses += std::mem::take(&mut samples.other_misses);
    }

    pub fn report(&self, frames: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let [null, zero, a, b, c, d, e, past, future] = self.delay;
        let total = self.delay.iter().sum::<u64>() + self.delay_apc;
        if total > 0 {
            lines.push(format!("KeDelayExecutionThread: {total}, null {null}, zero {zero}, relative us (<=1 {a}, >1..10 {b}, >10..100 {c}, >100..1000 {d}, >1000 {e}), absolute expired {past}, future {future}, APC {}",self.delay_apc));
            let mut rows: Vec<_> = self.sites.iter().collect();
            rows.sort_unstable_by_key(|&(site, n)| (std::cmp::Reverse(*n), *site));
            for (&(tid, lr), n) in rows.iter().take(SHOWN).copied() {
                lines.push(format!("  delay thread {tid} LR {lr:08X}: {n}"));
            }
            if self.other > 0 {
                lines.push(format!(
                    "  delay site table full, unattributed: {}",
                    self.other
                ));
            }
        }
        let [hit, zero_miss, timeout, parked, invalid, apc] = self.nt;
        let total = self.nt.iter().sum::<u64>();
        if total > 0 {
            lines.push(format!("NtWaitForSingleObjectEx: {total}, immediate {hit}, zero miss {zero_miss}, expired on entry {timeout}, parked {parked}, invalid {invalid}, APC {apc} | parked completions: signal {}, timeout {}",self.signalled,self.expired));
        }
        if !self.misses.is_empty() {
            let mut rows: Vec<_> = self.misses.iter().collect();
            rows.sort_unstable_by_key(|&(site, n)| (std::cmp::Reverse(*n), *site));
            let mut remaining = zero_miss;
            for (&(tid, lr, handle, kind), &count) in rows.into_iter().take(SHOWN) {
                let source = kind.map_or_else(
                    || "kernel".to_owned(),
                    |kind| format!("{:?}", ObjectType::from_raw(kind)),
                );
                lines.push(format!(
                    "  zero miss thread {tid} LR {lr:08X} handle {handle:08X} {source}: {count}"
                ));
                remaining -= count;
            }
            if remaining > 0 {
                lines.push(format!(
                    "  other zero misses: {remaining} (table full: {})",
                    self.other_misses
                ));
            }
        }
        let [idle, backoff, memory, fence, retry, stop] = self.no_dispatch;
        if self.clear_returns != 0 {
            lines.push(format!(
                "clear object waits returned without requesting a sweep: {}",
                self.clear_returns
            ));
        }
        let activity = [
            self.spin_hints,
            self.observed_turns,
            self.zero_turns,
            self.yield_turns,
            self.retry_turns,
        ];
        if activity.iter().any(|&count| count != 0) {
            lines.push(format!(
                "guest spin hints {}, observed loops {}, quantum ends: zero delay {}, yield {}, lock retry {}",
                self.spin_hints, self.observed_turns, self.zero_turns, self.yield_turns, self.retry_turns
            ));
            if frames != 0 {
                let per_frame = |count: u64| count as f64 / frames as f64;
                lines.push(format!(
                    "per frame ({frames} frames): {:.2} spin hints, {:.2} zero delays, {:.2} lock retries, {:.2} fence picks",
                    per_frame(self.spin_hints), per_frame(self.zero_turns),
                    per_frame(self.retry_turns), per_frame(fence)
                ));
            }
        }
        if self.offered_fence.turns != 0 || self.other_hints.turns != 0 {
            lines.extend(self.hint_lines());
        }
        if self.no_dispatch.iter().any(|&count| count != 0) {
            lines.push(format!("worker picks without dispatch: idle {idle}, backoff {backoff}, memory {memory}, fence {fence}, retry {retry}, stop {stop} | CPU progress signals {}", self.progress_signals));
            if fence != 0 {
                lines.push(format!(
                    "fence picks retaining the same wait after timer service: {}",
                    self.fence_continuations
                ));
            }
        }
        let [deadline, local, progress] = self.backoff;
        if deadline + local + progress > 0 {
            lines.push(format!("worker backoff rechecks: timer {deadline}, worker event {local}, shared progress {progress}"));
        }
        lines
    }
}

thread_local! {
    static FAST: std::cell::RefCell<SyncStats> = Default::default();
    static TID: std::cell::Cell<u32> = const {std::cell::Cell::new(0)};
}

pub(crate) fn set_thread(tid: u32) {
    TID.set(tid);
}
pub(crate) fn fast_xma(f: impl FnOnce(u32, &mut crate::system::fast_calls::XmaRepeats)) {
    FAST.with_borrow_mut(|s| f(TID.get(), &mut s.xma));
}
pub(crate) fn fast_delay(null: bool, lr: u32) {
    FAST.with_borrow_mut(|stats| {
        stats.delay[usize::from(!null)] += 1;
        stats.site(TID.get(), lr, 1);
    });
}
pub(crate) fn fast_wait(result: u64, zero: bool, lr: u32, handle: u32, kind: ObjectType) {
    FAST.with_borrow_mut(|stats| stats.immediate(result, zero, lr, handle, Some(kind)));
}
pub(crate) fn recheck(local: bool, progress: bool) {
    FAST.with_borrow_mut(|stats| {
        stats.backoff[if local {
            1
        } else if progress {
            2
        } else {
            0
        }] += 1
    });
}
pub(crate) fn drain_fast(out: &mut SyncStats) {
    FAST.with_borrow_mut(|stats| out.merge_fast(stats));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hint_turns_keep_whole_turn_cost_separate_from_fence_parks() {
        let mut stats = SyncStats::default();
        assert!(stats
            .report(0)
            .iter()
            .all(|line| !line.starts_with("hint turns")));
        stats.hint_turn(true, 4, 17, 200);
        stats.hint_turn(false, 3, 10, 80);
        stats.hint_turn(true, 8, 24, 50);
        assert_eq!(
            stats.hint_lines(),
            [
                "hint turns (verified counter): 2 turns, 12 hints, 41 instructions, 250 ns elapsed",
                "hint turns (other): 1 turns, 3 hints, 10 instructions, 80 ns elapsed",
            ]
        );
        assert_eq!(stats.no_dispatch, [0; 6]);
    }

    #[test]
    fn zero_misses_keep_the_guest_and_handle_across_worker_drains() {
        let mut totals = SyncStats::default();
        let mut worker = SyncStats::default();
        let event = (5, 0x2000, 7, Some(ObjectType::NotificationEvent.raw()));
        for _ in 0..2 {
            worker.nt[1] += 3;
            worker.miss(event, 2);
            worker.miss((7, 0x2000, 8, None), 1);
            totals.merge_fast(&mut worker);
            assert!(worker.misses.is_empty());
        }
        let report = totals.report(0);
        assert!(report.iter().any(
            |line| line.ends_with("thread 5 LR 00002000 handle 00000007 NotificationEvent: 4")
        ));
        assert!(report
            .iter()
            .any(|line| line.ends_with("thread 7 LR 00002000 handle 00000008 kernel: 2")));
        assert_eq!(totals.nt[1], 6);
        assert_eq!(totals.other_misses, 0);
    }

    #[test]
    fn bounded_miss_table_keeps_known_sites_and_counts_overflow() {
        let mut worker = SyncStats::default();
        for handle in 0..=MAX_SITES as u32 {
            worker.miss((1, 0, handle, None), 1);
        }
        worker.miss((1, 0, 0, None), 1);
        let mut totals = SyncStats::default();
        totals.merge_fast(&mut worker);
        assert_eq!(totals.misses.len(), MAX_SITES);
        assert_eq!(totals.misses[&(1, 0, 0, None)], 2);
        assert_eq!(totals.other_misses, 1);
        assert_eq!(worker.other_misses, 0);
    }
}
