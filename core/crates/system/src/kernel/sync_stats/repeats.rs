// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Observations at existing scheduler boundaries. Keep only the preceding
//! hint turn per guest thread. Equality of integer inputs and the sampled
//! counter does not imply equality of guest memory or the absence of stores.
//! Diagnostic only. No observation feeds the scheduling decision.

use super::{FastMap, SyncStats};
use crate::kernel::scheduler::RetryRegisters;
use frey_cpu::state::ThreadState;

#[derive(Default)]
pub(crate) struct Rechecks {
    /// service_at returned before touching device state or scanning waits.
    pub skipped_service: u64,
    pub consecutive_empty: u64,
    pub consecutive_skipped: u64,
    pub consecutive_skipped_ns: u64,
    pub repeated_zero: u64,
    previous: FastMap<u32, (RetryRegisters, [u32; 2])>,
    same_turns: u64,
    same_instructions: u64,
    same_counter: u64,
}

impl Rechecks {
    pub fn after_empty(&mut self, skipped: bool, lock_ns: u64) {
        self.consecutive_empty += 1;
        if skipped {
            self.consecutive_skipped += 1;
            self.consecutive_skipped_ns += lock_ns;
        }
    }

    pub fn turn(&mut self, tid: u32, state: &ThreadState, hints: u64, instructions: u64) {
        if hints == 0 {
            self.previous.remove(&tid);
            return;
        }
        let current = (RetryRegisters::from(state), state.poll_load);
        if self.previous.get(&tid) == Some(&current) {
            self.same_turns += 1;
            self.same_instructions += instructions;
            self.same_counter += u64::from(state.poll_load[0] != 0);
        } else {
            self.previous.insert(tid, current);
        }
    }
}

impl SyncStats {
    /// Counts are cumulative, including the overflow buckets. Combining all
    /// sites here avoids subtracting two independently truncated top lists.
    pub(crate) fn counters(&self) -> Vec<(String, u64)> {
        let [idle, backoff, memory, fence, retry, stop] = self.no_dispatch;
        let [hit, zero, expired, parked, invalid, apc] = self.nt;
        let r = &self.rechecks;
        let mut rows: Vec<_> = [
            ("pick.idle", idle),
            ("pick.backoff", backoff),
            ("pick.memory", memory),
            ("pick.fence", fence),
            ("pick.retry", retry),
            ("pick.stop", stop),
            ("pick.fence_continued", self.fence_continuations),
            ("pick.consecutive_empty", r.consecutive_empty),
            ("pick.consecutive_skipped", r.consecutive_skipped),
            ("pick.consecutive_skipped_lock_ns", r.consecutive_skipped_ns),
            ("service.skipped", r.skipped_service),
            ("turn.zero_delay", self.zero_turns),
            ("turn.same_zero_probe", r.repeated_zero),
            ("turn.lock_retry", self.retry_turns),
            ("turn.observed", self.observed_turns),
            ("turn.hints", self.spin_hints),
            (
                "turn.hinted",
                self.offered_fence.turns + self.other_hints.turns,
            ),
            ("turn.same", r.same_turns),
            ("turn.same_counter", r.same_counter),
            ("turn.same_instructions", r.same_instructions),
            ("wait.immediate", hit),
            ("wait.zero_miss", zero),
            ("wait.expired", expired),
            ("wait.parked", parked),
            ("wait.invalid", invalid),
            ("wait.apc", apc),
            ("wait.signalled", self.signalled),
            ("wait.timeout", self.expired),
            ("miss.other", self.other_misses),
            ("delay.other", self.other),
        ]
        .into_iter()
        .map(|(key, n)| (key.to_owned(), n))
        .collect();
        for (&(tid, lr, handle, kind), &count) in &self.misses {
            let kind = kind.map_or_else(|| "kernel".to_owned(), |k| k.to_string());
            rows.push((format!("miss.t{tid}.{lr:08X}.{handle:08X}.{kind}"), count));
        }
        for (&(tid, lr), &count) in &self.sites {
            rows.push((format!("delay.t{tid}.{lr:08X}"), count));
        }
        // A disabled measurement must not look like a measured zero.
        if let Some(pc) = frey_cpu::jit::StoreProfile::selected_pc() {
            rows.push((format!("sc.pc.{pc:08X}"), 1));
            for (group, stores) in [
                ("selected", self.stores.selected),
                ("other", self.stores.other),
            ] {
                rows.push((format!("sc.{group}.attempts"), stores.attempts));
                rows.push((format!("sc.{group}.success"), stores.success));
                rows.push((format!("sc.{group}.busy"), stores.busy));
                rows.push((format!("sc.{group}.same_busy"), stores.same_busy));
                rows.push((format!("sc.{group}.changed"), stores.changed));
            }
        }
        rows.extend(self.xma.counters());
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_turn_requires_matching_integer_inputs_on_adjacent_turns_of_one_guest() {
        let mut r = Rechecks::default();
        let mut state = ThreadState {
            poll_load: [0x8000, 3],
            ..Default::default()
        };
        r.turn(1, &state, 1, 21);
        r.turn(2, &state, 1, 22);
        r.turn(1, &state, 1, 23);
        state.poll_load[1] += 1;
        r.turn(1, &state, 1, 24);
        state.gpr[5] += 1;
        r.turn(1, &state, 1, 25);
        r.turn(1, &state, 0, 26);
        r.turn(1, &state, 1, 27);
        state.poll_load = [0; 2];
        r.turn(1, &state, 1, 28);
        r.turn(1, &state, 1, 29);
        assert_eq!(
            (r.same_turns, r.same_counter, r.same_instructions),
            (2, 1, 52)
        );
    }

    #[test]
    fn snapshots_include_every_miss_and_do_not_consume_worker_counts() {
        let mut total = SyncStats::default();
        let mut fast = SyncStats::default();
        for handle in 0..=super::super::MAX_SITES as u32 {
            fast.miss((2, 0x4000, handle, None), 1);
            fast.nt[1] += 1;
        }
        total.merge_fast(&mut fast);
        for _ in 0..2 {
            let counts = total.counters();
            let misses = counts
                .iter()
                .filter(|(k, _)| k.starts_with("miss."))
                .map(|(_, n)| n)
                .sum::<u64>();
            assert_eq!(misses, total.nt[1]);
            assert_eq!(total.other_misses, 1);
        }
    }
}
