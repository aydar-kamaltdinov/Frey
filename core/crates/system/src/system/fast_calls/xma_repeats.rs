// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! FREY_HOT_FILE diagnostics for XMA fast reads. Use only the reply and
//! dependency already observed by the worker. Equal samples cannot exclude
//! a change and restoration between observations, or activity on another
//! worker. These counters never authorize skipping a call or parking a thread.

use std::sync::{Arc, Weak};

use frey_gpu::bus::physical_address;

use super::{FastExit, HashMap};
use crate::hle::xboxkrnl::xma::XmaQuery;
use crate::memory::xma::CONTEXT_BYTES;

#[derive(Default)]
pub(crate) struct XmaRepeats {
    session: Weak<()>,
    contexts: HashMap<u32, Context>,
    counts: HashMap<(u32, &'static str), Counts>,
}

#[derive(Default)]
struct Context {
    words: [Option<u32>; CONTEXT_BYTES as usize / size_of::<u32>()],
    changes: u64,
    commands: u64,
    previous: HashMap<(u32, &'static str), Sample>,
}

struct Sample {
    result: u64,
    word: u32,
    changes: u64,
    commands: u64,
}

#[derive(Default)]
struct Counts {
    reads: u64,
    unverified: u64,
    same_result: u64,
    same_word: u64,
    same_observed: u64,
    same_uninterrupted: u64,
}

impl Counts {
    fn add(&mut self, other: &Self) {
        self.reads += other.reads;
        self.unverified += other.unverified;
        self.same_result += other.same_result;
        self.same_word += other.same_word;
        self.same_observed += other.same_observed;
        self.same_uninterrupted += other.same_uninterrupted;
    }

    fn append(&self, out: &mut Vec<(String, u64)>, prefix: &str, tid: u32) {
        for (name, value) in [
            ("reads", self.reads),
            ("unverified", self.unverified),
            ("same_result", self.same_result),
            ("same_word", self.same_word),
            ("same_observed", self.same_observed),
            ("same_uninterrupted", self.same_uninterrupted),
        ] {
            out.push((format!("{prefix}.{name}.t{tid}"), value));
        }
    }
}

pub(super) fn record(
    session: &Arc<()>,
    context: u32,
    query: XmaQuery,
    result: u64,
    exit: &FastExit,
) {
    crate::kernel::sync_stats::fast_xma(|tid, stats| {
        stats.observe(session, tid, context, query, result, exit);
    });
}

impl XmaRepeats {
    fn observe(
        &mut self,
        session: &Arc<()>,
        tid: u32,
        context: u32,
        query: XmaQuery,
        result: u64,
        exit: &FastExit,
    ) {
        // A weak reference prevents address reuse even if a host thread
        // outlives its session. Every worker drains counts before joining.
        if self.session.as_ptr() != Arc::as_ptr(session) {
            self.contexts.clear();
            self.session = Arc::downgrade(session);
        }
        let physical = physical_address(context);
        let name = match query {
            XmaQuery::Enable | XmaQuery::Disable => {
                if let Some(history) = self.contexts.get_mut(&physical) {
                    history.commands += 1;
                }
                return;
            }
            XmaQuery::IsInputBuffer0Valid => "input0_valid",
            XmaQuery::IsInputBuffer1Valid => "input1_valid",
            XmaQuery::IsOutputBufferValid => "output_valid",
            XmaQuery::InputBufferReadOffset => "input_read",
            XmaQuery::OutputBufferReadOffset => "output_read",
            XmaQuery::OutputBufferWriteOffset => "output_write",
        };
        let key = (tid, name);
        let totals = self.counts.entry(key).or_default();
        totals.reads += 1;
        let FastExit::Query(Some((address, word))) = *exit else {
            // Invalid context or changed value at dependency validation.
            totals.unverified += 1;
            self.contexts.remove(&physical);
            return;
        };
        let history = self.contexts.entry(physical).or_default();
        // XmaQuery::dependency supplies a context word. Reads of a different
        // field may also reveal changes to this word or the rest of the context.
        let index = (address - context) as usize / size_of::<u32>();
        if history.words[index]
            .replace(word)
            .is_some_and(|old| old != word)
        {
            history.changes += 1;
        }
        let sample = Sample {
            result,
            word,
            changes: history.changes,
            commands: history.commands,
        };
        let Some(last) = history.previous.insert(key, sample) else {
            return;
        };
        if last.result == result {
            totals.same_result += 1;
            if last.word == word {
                totals.same_word += 1;
                if last.changes == history.changes {
                    totals.same_observed += 1;
                    if last.commands == history.commands {
                        totals.same_uninterrupted += 1;
                    }
                }
            }
        }
    }

    /// Keep observations in worker TLS across run_for boundaries. Only
    /// accumulated deltas travel to the worker state and then the System.
    pub(crate) fn merge(&mut self, samples: &mut Self) {
        for (key, counts) in samples.counts.drain() {
            self.counts.entry(key).or_default().add(&counts);
        }
    }

    pub(crate) fn counters(&self) -> Vec<(String, u64)> {
        let mut out = Vec::new();
        let mut totals: HashMap<u32, Counts> = HashMap::default();
        for (&(tid, name), counts) in &self.counts {
            counts.append(&mut out, &format!("xma.{name}"), tid);
            totals.entry(tid).or_default().add(counts);
        }
        for (tid, counts) in totals {
            counts.append(&mut out, "xma", tid);
        }
        out.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::sync_stats::{drain_fast, set_thread, SyncStats};
    use XmaQuery::*;

    const CONTEXT: u32 = 0xA000_4000;

    fn count(stats: &XmaRepeats, name: &str) -> u64 {
        stats
            .counters()
            .into_iter()
            .find(|(k, _)| k == name)
            .unwrap()
            .1
    }

    #[test]
    fn repeated_answer_requires_the_same_tid_context_and_query() {
        let mut stats = XmaRepeats::default();
        let session = Arc::new(());
        let mut read = |tid, context, query, result| {
            let exit = FastExit::Query(Some((context, 0)));
            stats.observe(&session, tid, context, query, result, &exit);
        };
        read(3, CONTEXT, IsInputBuffer0Valid, 0);
        read(4, CONTEXT, IsInputBuffer0Valid, 0);
        read(3, CONTEXT + CONTEXT_BYTES, IsInputBuffer0Valid, 0);
        read(3, CONTEXT, IsInputBuffer1Valid, 0);
        read(3, CONTEXT, IsInputBuffer0Valid, 0);
        assert_eq!(count(&stats, "xma.reads.t3"), 4);
        assert_eq!(count(&stats, "xma.same_uninterrupted.t3"), 1);
        assert_eq!(count(&stats, "xma.same_result.t4"), 0);
        assert_eq!(count(&stats, "xma.input1_valid.same_result.t3"), 0);
    }

    #[test]
    fn another_field_can_reveal_a_change_even_if_the_word_returns_to_its_old_value() {
        let mut stats = XmaRepeats::default();
        let session = Arc::new(());
        let mut read = |query, offset, word| {
            let exit = FastExit::Query(Some((CONTEXT + offset, word)));
            stats.observe(&session, 7, CONTEXT, query, 0, &exit);
        };
        read(IsInputBuffer0Valid, 0, 0);
        read(IsInputBuffer0Valid, 0, 1);
        read(IsInputBuffer1Valid, 0, 2);
        read(IsInputBuffer0Valid, 0, 1);
        read(IsOutputBufferValid, 4, 0);
        read(IsOutputBufferValid, 4, 1);
        read(IsInputBuffer0Valid, 0, 1);
        assert_eq!(count(&stats, "xma.input0_valid.same_result.t7"), 3);
        assert_eq!(count(&stats, "xma.input0_valid.same_word.t7"), 2);
        assert_eq!(count(&stats, "xma.input0_valid.same_observed.t7"), 0);
    }

    #[test]
    fn controls_are_not_reads_and_a_failed_validation_breaks_the_chain() {
        let mut stats = XmaRepeats::default();
        let session = Arc::new(());
        let read = FastExit::Query(Some((CONTEXT, 0)));
        let mut ask = |query, exit| stats.observe(&session, 5, CONTEXT, query, 0, exit);
        ask(OutputBufferWriteOffset, &read);
        for control in [Enable, Disable] {
            ask(control, &FastExit::Continue);
            ask(OutputBufferWriteOffset, &read);
        }
        ask(OutputBufferWriteOffset, &FastExit::Continue);
        ask(OutputBufferWriteOffset, &read);
        assert_eq!(count(&stats, "xma.reads.t5"), 5);
        assert_eq!(count(&stats, "xma.unverified.t5"), 1);
        assert_eq!(count(&stats, "xma.same_observed.t5"), 2);
        assert_eq!(count(&stats, "xma.same_uninterrupted.t5"), 0);
    }

    #[test]
    fn worker_drains_preserve_history_only_within_the_same_session() {
        std::thread::spawn(|| {
            let mut worker = SyncStats::default();
            let mut run = |session: &Arc<()>, total: &mut SyncStats| {
                set_thread(4);
                let exit = FastExit::Query(Some((CONTEXT, 0)));
                record(session, CONTEXT, IsInputBuffer0Valid, 0, &exit);
                drain_fast(&mut worker);
                total.merge_fast(&mut worker);
                assert!(worker.xma.counters().is_empty());
            };
            let mut first = SyncStats::default();
            let session = Arc::new(());
            run(&session, &mut first);
            run(&session, &mut first);
            drop(session);
            let mut second = SyncStats::default();
            run(&Arc::new(()), &mut second);
            assert_eq!(count(&first.xma, "xma.reads.t4"), 2);
            assert_eq!(count(&first.xma, "xma.same_result.t4"), 1);
            assert_eq!(count(&second.xma, "xma.reads.t4"), 1);
            assert_eq!(count(&second.xma, "xma.same_result.t4"), 0);
        })
        .join()
        .unwrap();
    }
}
