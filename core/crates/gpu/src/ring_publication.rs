// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use std::collections::VecDeque;
use std::sync::OnceLock;

const SPANS_KEPT: usize = 128;

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("FREY_RING_PUBLICATION_TRACE").is_ok_and(|v| v == "1")
            && crate::renderer::pipeline_trace_enabled()
    })
}

struct Span {
    start: u64,
    end: u64,
    at_s: f64,
}

#[derive(Default)]
pub(crate) struct RingPublication {
    pub(crate) size: u32,
    tail: u32,
    written: u64,
    history: VecDeque<Span>,
}

impl RingPublication {
    pub(crate) fn reset(&mut self, size: u32) {
        self.size = size;
        self.tail = 0;
        self.written = 0;
        self.history.clear();
    }

    pub(crate) fn publish(&mut self, previous: u32, tail: u32, at_s: f64) {
        if self.size == 0 {
            return;
        }
        if previous != self.tail {
            // A pointer change outside the CPU publisher breaks the sequence.
            self.history.clear();
            self.written = 0;
        }
        let count = self.distance(previous, tail);
        self.tail = tail;
        if count == 0 {
            self.history.clear();
            return;
        }
        if self.history.len() == SPANS_KEPT {
            self.history.pop_front();
        }
        let start = self.written;
        self.written += count;
        self.history.push_back(Span {
            start,
            end: self.written,
            at_s,
        });
    }

    /// Time of the last published word of a complete packet in the current lap.
    pub(crate) fn packet_at(&self, start: u32, words: u32, tail: u32) -> Option<f64> {
        if self.size == 0 || tail != self.tail {
            return None;
        }
        let words = u64::from(words);
        let distance = self.distance(start, tail);
        if words == 0 || words > distance {
            return None;
        }
        let start = self.written.checked_sub(distance)?;
        if start < self.history.front()?.start {
            return None;
        }
        self.history
            .iter()
            .find(|span| start + words <= span.end)
            .map(|span| span.at_s)
    }

    fn distance(&self, start: u32, end: u32) -> u64 {
        let size = u64::from(self.size);
        (u64::from(end % self.size) + size - u64::from(start % self.size)) % size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_time_follows_partial_and_wrapped_publications() {
        let mut trace = RingPublication::default();
        trace.reset(8);
        trace.publish(0, 2, 1.0);
        assert_eq!(trace.packet_at(1, 2, 2), None);
        trace.publish(2, 4, 2.0);
        assert_eq!(trace.packet_at(1, 2, 4), Some(2.0));
        trace.publish(4, 7, 3.0);
        trace.publish(7, 1, 4.0);
        assert_eq!(trace.packet_at(6, 3, 1), Some(4.0));
        assert_eq!(trace.packet_at(0, 1, 1), Some(4.0));
        assert_eq!(trace.packet_at(6, 1, 7), None);

        trace.reset(8);
        assert_eq!(trace.packet_at(6, 3, 1), None);
        trace.publish(0, 1, 5.0);
        assert_eq!(trace.packet_at(0, 1, 1), Some(5.0));
    }

    #[test]
    fn missing_publication_ranges_have_no_age() {
        let mut trace = RingPublication::default();
        let last = SPANS_KEPT as u32 + 1;
        trace.reset(last * 2);
        for end in 1..=last {
            trace.publish(end - 1, end, f64::from(end));
        }
        assert_eq!(trace.packet_at(0, last, last), None);
        assert_eq!(trace.packet_at(1, last - 1, last), Some(f64::from(last)));
        trace.publish(last + 1, last + 2, 1000.0);
        assert_eq!(trace.packet_at(1, 1, last + 2), None);
        assert_eq!(trace.packet_at(last + 1, 1, last + 2), Some(1000.0));
    }
}
