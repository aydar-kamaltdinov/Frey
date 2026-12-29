// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! When the title sees the command stream's writes and interrupts.
//!
//! The console's command processor runs ahead of the graphics pipeline. An end-of-pipe event
//! (EVENT_WRITE_SHD) writes its fence once the draws before it are done. The processor's own
//! writes and interrupts happen when it reads their packets, and the stream makes it wait for
//! the pipeline first where that matters (WAIT_UNTIL, WAIT_FOR_IDLE, a wait for a fence).
//!
//! Here the processor also runs ahead, of the host GPU. Work is named by tickets that grow with
//! the stream. We model EVENT_WRITE_SHD as covering prior memory exports and ZPASS_DONE
//! writes. Ordinary processor waits only include sample counts in strict mode, or when
//! waiting on such a fence. This keeps query batches open across unrelated waits. The
//! processor's own effects belong to `reached`: the ticket the stream made it wait for last.
//! The processor does not stop at such a wait. It reads on, and everything later that the
//! title could see is held back until that ticket is complete.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::{compare, draw_reads, CommandProcessor};
use crate::bus::{GpuBus, PHYSICAL_MASK};
use crate::renderer::FAILED_TICKET;

/// WAIT_UNTIL: the processor waits for the units its bits name (R600 `WAIT_UNTIL`, the same
/// bits; titles write 0x20000 before the packets that report a finished frame)
pub(super) const WAIT_UNTIL: u32 = 0x05C8;
const WAIT_3D_IDLE: u32 = 1 << 15;
const WAIT_3D_IDLE_CLEAN: u32 = 1 << 17;

/// What the title can see of the stream's progress
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Effect {
    /// The value an end-of-pipe event writes
    Fence {
        address: u32,
        value: u32,
    },
    /// Words the processor itself writes
    Words {
        address: u32,
        words: Vec<u32>,
    },
    Interrupt(u32),
}

/// PM4 writes one aligned word at a time. The next word after the last one in
/// physical RAM starts at zero. Compare the two forward distances modulo RAM.
fn overlaps(a: u32, a_bytes: u32, b: u32, b_bytes: u32) -> bool {
    a_bytes != 0
        && b_bytes != 0
        && (a.wrapping_sub(b) & PHYSICAL_MASK < b_bytes
            || b.wrapping_sub(a) & PHYSICAL_MASK < a_bytes)
}

impl Effect {
    /// The word it leaves at physical `address`
    fn word_at(&self, address: u32) -> Option<u32> {
        match self {
            Self::Fence { address: at, value } => (*at == address).then_some(*value),
            Self::Words { address: at, words } => {
                let index = (address.wrapping_sub(*at) & PHYSICAL_MASK) / 4;
                words.get(index as usize).copied()
            }
            Self::Interrupt(_) => None,
        }
    }

    fn overlaps(&self, start: u32, bytes: u32) -> bool {
        let (at, length) = match self {
            Self::Fence { address, .. } => (*address, 4),
            Self::Words { address, words } => (*address, 4 * words.len() as u32),
            Self::Interrupt(_) => return false,
        };
        overlaps(at, length, start, bytes)
    }
}

#[derive(Debug)]
struct Held {
    ticket: u64,
    effect: Effect,
    since: Instant,
}

#[derive(Debug, Default)]
struct Counts {
    at_once: u64,
    held: u64,
    delay: Duration,
    longest: Duration,
    settled: u64,
}

#[derive(Debug)]
pub(super) struct Completion {
    /// Also order pipeline waits against sample counts and protected resolve writebacks.
    pub(super) strict: bool,
    /// Latest deferred ZPASS_DONE and the bounds of its and earlier counter blocks.
    sample_ticket: u64,
    sample_bounds: std::ops::Range<u32>,
    held: VecDeque<Held>,
    /// The ticket the stream made the processor wait for last
    reached: u64,
    /// Work known to be complete
    completed: u64,
    counts: Counts,
}

impl Default for Completion {
    fn default() -> Self {
        // Resolve readers already trap on the protected pages.
        let strict = std::env::var("FREY_FENCES_AT_COMPLETION").is_ok_and(|value| value == "1");
        Self {
            strict,
            sample_ticket: 0,
            sample_bounds: 0..0,
            held: VecDeque::new(),
            reached: 0,
            completed: 0,
            counts: Counts::default(),
        }
    }
}

impl Completion {
    /// The failure handler wakes the guest. A successful fence would let
    /// another CPU thread consume stale memory while the session stops.
    #[cold]
    pub(super) fn fail(&mut self) {
        self.completed = FAILED_TICKET;
        self.held.clear();
    }

    pub(super) fn failed(&self) -> bool {
        self.completed == FAILED_TICKET
    }

    pub(super) fn note_samples(&mut self, address: u32, ticket: u64) {
        if ticket <= self.completed {
            return;
        }
        let end = address + super::SAMPLE_COUNT_ENTRIES * 8;
        // Bound storage even when the title issues many queries between fences.
        // A read in a gap can wait unnecessarily, but only after an explicit wait.
        if self.sample_ticket <= self.completed {
            self.sample_bounds = address..end;
        } else {
            self.sample_bounds.start = self.sample_bounds.start.min(address);
            self.sample_bounds.end = self.sample_bounds.end.max(end);
        }
        self.sample_ticket = ticket;
    }

    fn awaits_samples(&self, address: u32, bytes: u32) -> bool {
        self.reached > self.completed
            && self.sample_ticket > self.completed
            && overlaps(
                self.sample_bounds.start,
                self.sample_bounds.end - self.sample_bounds.start,
                address,
                bytes,
            )
    }
}

impl CommandProcessor {
    /// The ticket of the work the stream has given the renderer so far
    fn recorded(&self) -> u64 {
        match &self.renderer {
            Some(renderer) if self.completion.strict => renderer.work_recorded(),
            Some(renderer) => renderer.exports_recorded(),
            None => 0,
        }
    }

    /// The stream waits for the pipeline here (WAIT_FOR_IDLE)
    pub(super) fn wait_for_pipeline(&mut self) {
        // A lighter pipeline wait must not undo a previous wait for a query fence.
        self.completion.reached = self.completion.reached.max(self.recorded());
    }

    pub(super) fn wait_until(&mut self, units: u32) {
        if units & (WAIT_3D_IDLE | WAIT_3D_IDLE_CLEAN) != 0 {
            self.wait_for_pipeline();
        }
    }

    /// EVENT_WRITE_SHD: seen once the draws before it are done
    pub(super) fn write_end_of_pipe(&mut self, bus: &mut dyn GpuBus, address: u32, value: u32) {
        let ticket = self.recorded().max(self.completion.sample_ticket);
        self.show(bus, ticket, Effect::Fence { address, value });
    }

    /// Words the processor writes when it reads their packet
    pub(super) fn write_words(&mut self, bus: &mut dyn GpuBus, address: u32, words: &[u32]) {
        if self.completion.failed() {
            return;
        }
        if self.completion.reached <= self.completion.completed {
            self.store_words(bus, address, words);
            return;
        }
        let words = words.to_vec();
        self.show(
            bus,
            self.completion.reached,
            Effect::Words { address, words },
        );
    }

    pub(super) fn raise_interrupt(&mut self, bus: &mut dyn GpuBus, bits: u32) {
        self.show(bus, self.completion.reached, Effect::Interrupt(bits));
    }

    fn show(&mut self, bus: &mut dyn GpuBus, ticket: u64, effect: Effect) {
        if ticket > self.completion.completed {
            self.deliver(bus);
        }
        if self.completion.failed() {
            return;
        }
        if ticket <= self.completion.completed {
            self.completion.counts.at_once += 1;
            self.apply(bus, effect);
            return;
        }
        // Let an idle GPU start this batch before later draws extend the wait.
        // Publication still goes through deliver() after the results reach memory.
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.submit_work(ticket, false);
        }
        self.completion.held.push_back(Held {
            ticket,
            effect,
            since: Instant::now(),
        });
    }

    #[inline]
    pub(super) fn deliver_held(&mut self, bus: &mut dyn GpuBus) {
        if self.effects_held() {
            self.deliver(bus);
        }
    }

    /// Shows the title everything whose work is complete, in the stream's order
    fn deliver(&mut self, bus: &mut dyn GpuBus) {
        if let Some(renderer) = self.renderer.as_mut() {
            let completed = renderer.complete_work(bus);
            if completed == FAILED_TICKET {
                self.completion.fail();
                return;
            }
            self.completion.completed = completed;
        }
        let mut index = 0;
        while let Some(held) = self.completion.held.get(index) {
            if held.ticket > self.completion.completed {
                index += 1;
                continue;
            }
            let held = self.completion.held.remove(index).expect("just seen");
            let delay = held.since.elapsed();
            let completion = &mut self.completion;
            completion.counts.held += 1;
            completion.counts.delay += delay;
            completion.counts.longest = completion.counts.longest.max(delay);
            self.apply(bus, held.effect);
        }
    }

    fn apply(&mut self, bus: &mut dyn GpuBus, effect: Effect) {
        match effect {
            Effect::Fence { address, value } => {
                if self.read_back(bus, address, 4) {
                    bus.write_fence(address, value);
                }
            }
            Effect::Words { address, words } => self.store_words(bus, address, &words),
            Effect::Interrupt(bits) => {
                bus.registers().raise_interrupt(bits);
                if !bus.publish_interrupt(bits, self.frames) {
                    self.interrupts.push(bits);
                }
            }
        }
    }

    fn store_words(&mut self, bus: &mut dyn GpuBus, address: u32, words: &[u32]) {
        if !self.read_back(bus, address, 4 * words.len() as u32) {
            return;
        }
        for (index, &word) in words.iter().enumerate() {
            bus.write_physical((address + 4 * index as u32) & PHYSICAL_MASK, word);
        }
    }

    pub(super) fn effects_held(&self) -> bool {
        !self.completion.held.is_empty()
    }

    /// The processor has nothing to read now. Work held effects wait for goes to the GPU:
    /// at once when the stream itself is stopped (nothing can be added to that work), else
    /// as soon as the GPU has nothing else to do.
    pub(super) fn submit_held(&mut self, stopped: bool) {
        let Some(ticket) = self.completion.held.iter().map(|held| held.ticket).max() else {
            return;
        };
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.submit_work(ticket, stopped);
        }
    }

    /// Export addresses are only known after the GPU runs. After an explicit wait, any
    /// memory read can depend on that work, even if no held packet writes there.
    fn awaiting_exports(&self) -> bool {
        let done = self.completion.completed;
        self.completion.reached > done
            && self
                .renderer
                .as_ref()
                .is_some_and(|r| r.exports_recorded() > done)
    }

    /// In-place and copying reads must see the same writes after a pipeline wait.
    pub(super) fn needs_settle(&self, address: u32, bytes: u32) -> bool {
        self.awaiting_exports() || self.holds_words_in(address, bytes)
    }

    /// Make the writes the stream waited for visible before it accesses memory.
    pub(super) fn settle_words(&mut self, bus: &mut dyn GpuBus, address: u32, bytes: u32) {
        if self.needs_settle(address, bytes) {
            self.settle(bus);
        }
    }

    /// Whether held effects the processor already waited for cover part of the range
    fn holds_words_in(&self, address: u32, bytes: u32) -> bool {
        if self.completion.awaits_samples(address, bytes) {
            return true;
        }
        let reached = self.completion.reached;
        let mut held = self.completion.held.iter();
        held.any(|held| held.ticket <= reached && held.effect.overlaps(address, bytes))
    }

    /// The same for what a draw may fetch
    pub(super) fn settle_for_draw(&mut self, bus: &mut dyn GpuBus, opcode: u8, payload: &[u32]) {
        // Both fence values and packet writes can supply vertex or index data.
        // Only effects already waited for can be visible to this draw.
        let completion = &self.completion;
        if completion.reached <= completion.completed {
            return;
        }
        let exports = self.awaiting_exports();
        if !exports
            && completion.held.is_empty()
            && completion.sample_ticket <= completion.completed
        {
            return;
        }
        let held = |start, bytes| exports || self.holds_words_in(start, bytes);
        if draw_reads::any(bus.registers(), opcode, payload, held) {
            self.settle(bus);
        }
    }

    /// Waits for the work the stream waited for, and shows what it held back
    fn settle(&mut self, bus: &mut dyn GpuBus) {
        self.completion.counts.settled += 1;
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.finish_work(self.completion.reached);
        }
        self.deliver(bus);
    }

    /// WAIT_REG_MEM on a memory word: whether the condition holds. A held effect that makes it
    /// hold will be seen once its work is complete: the processor reads on, waited for it.
    /// The other value: the word as the processor sees it now.
    pub(super) fn wait_for_word(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        (mask, function, reference): (u32, u32, u32),
    ) -> (bool, u32) {
        if self.awaiting_exports() || self.completion.awaits_samples(address, 4) {
            self.settle(bus);
        }
        if !self.read_back(bus, address, 4) {
            return (false, 0);
        }
        let holds = |word: u32| compare(function, word & mask, reference);
        let reached = self.completion.reached;
        let written = |held: &&Held| held.ticket <= reached;
        let held = &self.completion.held;
        let word = held
            .iter()
            .rev()
            .filter(written)
            .find_map(|held| held.effect.word_at(address))
            .unwrap_or_else(|| bus.read_physical(address));
        if holds(word) {
            return (true, word & mask);
        }
        let coming = held.iter().filter(|held| !written(held)).find(|held| {
            let word = held.effect.word_at(address);
            word.is_some_and(holds)
        });
        match coming.map(|held| held.ticket) {
            Some(ticket) => {
                self.completion.reached = ticket;
                (true, reference)
            }
            None => (false, word & mask),
        }
    }

    pub fn completion_report(&self) -> String {
        let counts = &self.completion.counts;
        let scope = if self.completion.strict {
            "completion"
        } else {
            "memory export and sample count"
        };
        let average = counts.delay.as_secs_f64() * 1e3 / counts.held.max(1) as f64;
        format!(
            "fences at {scope}: {} effects after waiting ({average:.2} ms average, {:.1} ms longest), {} at once, {} waits for reads",
            counts.held,
            counts.longest.as_secs_f64() * 1e3,
            counts.at_once,
            counts.settled
        )
    }
}

#[cfg(test)]
#[path = "completion_tests.rs"]
mod tests;
