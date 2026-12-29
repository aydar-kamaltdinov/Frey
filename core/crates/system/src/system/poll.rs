// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Observe one real iteration of a suspected clock poll.
//! The scheduler can wait for an input change or a bounded timeout. Never synthesize instructions
//! or move the PC. A failed proof simply leaves execution at the next instruction.
//! Only the scheduler owns the page guard. A sleeping worker borrows a snapshot
//! of the inputs, so suspending the guest can always disarm the watch.

use frey_cpu::interpreter::{Exit, Interpreter};
use frey_cpu::jit::CallAnswer;
use frey_cpu::memory::Memory;
use frey_cpu::state::{ThreadState, Xer};
use std::sync::Arc;

use super::fast_calls::{FastCalls, FastExit};
use crate::kernel::{
    layout::pcr,
    objects::{header, MUTANT_ABANDONED, MUTANT_OWNER},
    timers::TICKS_PER_MILLISECOND,
};
use crate::memory::{GuestMemory, PollGuard, PollPage};

#[cfg(test)]
mod device;
mod iteration;
#[cfg(test)]
mod notify_tests;
mod ram;
use iteration::{Iteration, Stores};

#[derive(Default)]
pub(super) struct Inputs {
    source: PollSource,
    page: Option<PollPage>,
    code: u64,
    ram: u64,
    words: Vec<(u32, u32)>,
    blank: Option<(u32, std::time::Instant)>,
}

impl Inputs {
    pub(super) fn stable(&self, memory: &GuestMemory, fast: &FastCalls) -> bool {
        if let PollSource::Clock { handle, object, .. } | PollSource::Object { handle, object } =
            self.source
        {
            if fast.object_for_poll(handle) != Some(object) {
                return false;
            }
        }
        if let PollSource::Notify(listener) = self.source {
            if !fast.notify_empty(listener.handle, listener.event, listener.wanted) {
                return false;
            }
        }
        self.unchanged(memory)
    }

    fn unchanged(&self, memory: &GuestMemory) -> bool {
        // A producer can write and restore the word before registration.
        // Recheck the page under the sleep lock, not only at scheduler pick.
        if self.page.as_ref().is_some_and(|page| !page.unchanged()) {
            return false;
        }
        if let PollSource::Fence(watch) = self.source {
            if !watch.unchanged(memory) {
                return false;
            }
        }
        self.words
            .iter()
            .all(|&(a, v)| memory.poll_input_word(a) == Some(v))
            && self.blank.is_none_or(|(value, until)| {
                std::time::Instant::now() < until
                    && memory
                        .blank_deadline(value)
                        .is_some_and(|next| next >= until)
            })
            && memory.code_epoch() == self.code
            && memory.direct_ram_epoch() == Some(self.ram)
    }
}

pub(crate) struct TickWait {
    pub(super) inputs: Arc<Inputs>,
    _guard: Option<PollGuard>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Notification {
    handle: u32,
    event: u32,
    wanted: u32,
}

#[derive(Default)]
enum PollSource {
    Clock {
        tick: u32,
        handle: u32,
        object: u32,
    },
    /// A loop around a wait on this object, without a look at the clock
    Object {
        handle: u32,
        object: u32,
    },
    Fence(crate::memory::FenceWatch),
    Notify(Notification),
    #[default]
    Ram,
}

impl TickWait {
    /// TickCount wraps at 32 bits. Derive the remaining fraction from the
    /// same interrupt time used to publish the count, never from wall time.
    pub(super) fn remaining(&self, boot: u64) -> Option<u64> {
        match self.inputs.source {
            PollSource::Ram
            | PollSource::Fence(_)
            | PollSource::Notify(_)
            | PollSource::Object { .. } => {}
            PollSource::Clock { tick, .. } => {
                if (boot / TICKS_PER_MILLISECOND) as u32 != tick {
                    return None;
                }
            }
        }
        let tick = crate::kernel::timers::until_next_tick(boot);
        if let Some((_, until)) = self.inputs.blank {
            let left = until
                .checked_duration_since(std::time::Instant::now())?
                .as_nanos() as u64
                / crate::kernel::time::NANOS_PER_TICK;
            return (left > 0).then_some(left.min(tick));
        }
        Some(tick)
    }

    pub(super) fn serial_ready(&self, memory: &GuestMemory) -> bool {
        matches!(self.inputs.source, PollSource::Ram | PollSource::Fence(_))
            && self.inputs.unchanged(memory)
    }

    pub(super) fn valid(&self, memory: &GuestMemory, fast: &FastCalls) -> bool {
        self.inputs.stable(memory, fast)
    }
}

#[derive(PartialEq, Eq)]
struct Registers {
    gpr: [u64; 32],
    cr: u32,
    ctr: u64,
    xer: Xer,
}
impl Registers {
    fn matches(&self, s: &ThreadState) -> bool {
        self.cr == s.cr && self.ctr == s.ctr && self.xer == s.xer && self.gpr == s.gpr
    }

    fn capture(s: &ThreadState) -> Self {
        Self {
            gpr: s.gpr,
            cr: s.cr,
            ctr: s.ctr,
            xer: s.xer,
        }
    }
}

/// The wait a loop goes around
#[derive(Clone, Copy)]
enum Polled {
    /// A zero wait that took a mutant, with the address of its timeout
    Single { handle: u32, timeout: u32 },
    /// A wait on several handles that took the first, a mutant
    First { handle: u32 },
    /// A zero wait that found its object clear
    Missed { handle: u32, timeout: u32 },
}

impl Polled {
    fn handle(self) -> u32 {
        match self {
            Self::Single { handle, .. } | Self::First { handle } | Self::Missed { handle, .. } => {
                handle
            }
        }
    }

    fn zero_timeout(self) -> Option<u32> {
        match self {
            Self::Single { timeout, .. } | Self::Missed { timeout, .. } => Some(timeout),
            Self::First { .. } => None,
        }
    }

    /// Any loop may go around these. The first form is a known clock poll.
    fn unproven(self) -> bool {
        !matches!(self, Self::Single { .. })
    }
}

#[derive(PartialEq, Eq)]
struct Site {
    handle: u32,
    pc: u32,
    lr: u64,
    sp: u64,
}

impl Site {
    fn new(handle: u32, state: &ThreadState) -> Self {
        Self {
            handle,
            pc: state.pc,
            lr: state.lr,
            sp: state.gpr[1],
        }
    }
}

/// The last turn of a loop: where it ended and the instructions it took
struct Turn {
    site: Site,
    ended: u64,
    length: Option<u64>,
}

/// Scratch state belongs to this worker. Only a completed wait crosses a quantum.
#[derive(Default)]
pub(super) struct Observer {
    pub(super) turn_end: super::TurnEnd,
    ram: Option<ram::Entry>,
    query_started: bool,
    /// One observation of an unproven loop a quantum: a loop that does real work must not
    /// run in the interpreter
    unproven_started: bool,
    previous: Option<Turn>,
    acquired: Option<Polled>,
    start: Option<Registers>,
    iteration: Iteration,
    cpu: Option<Box<Interpreter<GuestMemory>>>,
    pub(super) pending: Option<Box<TickWait>>,
}

impl Observer {
    pub(super) fn reset(&mut self, stack: [u32; 2], tick: Option<u32>) {
        self.cancel();
        self.query_started = false;
        self.unproven_started = false;
        self.turn_end = super::TurnEnd::Handoff;
        self.iteration.stack = stack;
        self.iteration.tick = tick;
        self.pending = None;
    }

    pub(super) fn cancel(&mut self) {
        self.ram = None;
        self.start = None;
        self.previous = None;
        self.acquired = None;
    }

    pub(super) fn observing(&self) -> bool {
        self.start.is_some() || self.ram.is_some()
    }

    pub(super) fn run_step(
        &mut self,
        state: &mut ThreadState,
        view: &mut GuestMemory,
        call: impl FnOnce(&mut Self, &mut ThreadState, &mut GuestMemory, u32) -> CallAnswer,
    ) -> (u64, Option<Exit>) {
        let pc = state.pc;
        let retired = state.retired_instructions;
        let mut exit = self.step(state, view);
        if matches!(exit, Some(Exit::SystemCall { .. })) {
            exit = match call(self, state, view, pc) {
                CallAnswer::Continue | CallAnswer::EndSlice => None,
                CallAnswer::EndQuantum => Some(Exit::CallHandled { poll: false }),
                CallAnswer::PollWait => Some(Exit::CallHandled { poll: true }),
                CallAnswer::NotHandled => exit,
            };
        }
        (state.retired_instructions - retired, exit)
    }

    pub(super) fn step(
        &mut self,
        state: &mut ThreadState,
        memory: &mut GuestMemory,
    ) -> Option<Exit> {
        if self.ram.is_some() {
            return self.ram_step(state, memory);
        }
        let cpu = self.cpu.get_or_insert_with(Default::default);
        let exit = self.iteration.step(cpu, state, memory);
        if !self.iteration.active {
            self.cancel();
        }
        exit
    }

    pub(super) fn call(
        &mut self,
        exit: FastExit,
        handle: u32,
        state: &ThreadState,
        memory: &GuestMemory,
        fast: &FastCalls,
    ) -> CallAnswer {
        self.turn_end = match exit {
            FastExit::Yield { delay: true, .. } => super::TurnEnd::DelayZero,
            FastExit::Yield { delay: false, .. } => super::TurnEnd::Yield,
            FastExit::EndQuantum => super::TurnEnd::LockRetry,
            _ => super::TurnEnd::Handoff,
        };
        if let FastExit::NotifyEmpty { event, wanted } = exit {
            return self.empty_notification(
                Notification {
                    handle,
                    event,
                    wanted,
                },
                state,
                memory,
                fast,
            );
        }
        // The answer of a wait is no input of a memory poll
        if !matches!(exit, FastExit::Query(_) | FastExit::Yield { .. }) {
            self.ram = None;
        }
        match exit {
            FastExit::Query(word) => return self.query(state, memory, word),
            FastExit::Yield { interval, .. } => {
                self.finish_call(state, memory, interval);
                self.cancel();
                return CallAnswer::EndQuantum;
            }
            FastExit::Acquired { timeout } if self.acquired.is_none() => {
                self.acquired = Some(Polled::Single { handle, timeout });
                return CallAnswer::Continue;
            }
            // The wait itself read the handle from guest memory
            FastExit::AcquiredFirst { handle, list }
                if self.acquired.is_none()
                    && (self.start.is_none()
                        || self.iteration.access(list, handle.into(), false, false)) =>
            {
                self.acquired = Some(Polled::First { handle });
                return CallAnswer::Continue;
            }
            FastExit::Missed { timeout }
                if self.acquired.is_none() && self.iteration.tick.is_some() =>
            {
                let polled = Polled::Missed { handle, timeout };
                return self.turn(polled, state, memory, fast);
            }
            FastExit::Released => {
                if let Some(acquired) = self.acquired.take() {
                    if acquired.handle() == handle && self.iteration.tick.is_some() {
                        return self.turn(acquired, state, memory, fast);
                    }
                }
            }
            _ => {}
        }
        self.cancel();
        match exit {
            FastExit::EndQuantum => CallAnswer::EndQuantum,
            _ => CallAnswer::Continue,
        }
    }

    /// The loop around `polled` is back at the end of the call
    fn turn(
        &mut self,
        polled: Polled,
        state: &ThreadState,
        memory: &GuestMemory,
        fast: &FastCalls,
    ) -> CallAnswer {
        let start = self.start.take();
        let site = Site::new(polled.handle(), state);
        let ended = state.retired_instructions;
        let last = self.previous.take().filter(|last| last.site == site);
        let length = last.as_ref().map(|last| ended.wrapping_sub(last.ended));
        if let Some(last) = last {
            if let Some(before) = start {
                if before.matches(state) {
                    self.pending = self.iteration.finish(polled, state, memory, fast);
                    if self.pending.is_some() {
                        return CallAnswer::EndQuantum;
                    }
                }
            } else if let Some(epoch) =
                self.may_start(polled, length.filter(|_| length == last.length), memory)
            {
                self.iteration.begin(memory.code_epoch(), epoch);
                if polled.unproven() {
                    self.iteration.stores = Stores::Restored;
                }
                self.start = Some(Registers::capture(state));
                self.previous = Some(Turn {
                    site,
                    ended,
                    length,
                });
                return CallAnswer::EndSlice;
            }
        }
        self.previous = Some(Turn {
            site,
            ended,
            length,
        });
        CallAnswer::Continue
    }

    /// The RAM epoch to observe an iteration under, if one may be observed now. `steady` is
    /// the length of the last two turns when equal: turns that differ do different things.
    fn may_start(
        &mut self,
        polled: Polled,
        steady: Option<u64>,
        memory: &GuestMemory,
    ) -> Option<u64> {
        if polled.unproven()
            && (steady.is_none_or(|length| length >= iteration::MAX_STEPS)
                || std::mem::replace(&mut self.unproven_started, true))
        {
            return None;
        }
        memory.direct_ram_epoch()
    }
}

impl Iteration {
    fn finish(
        &mut self,
        polled: Polled,
        state: &ThreadState,
        memory: &GuestMemory,
        fast: &FastCalls,
    ) -> Option<Box<TickWait>> {
        let handle = polled.handle();
        let object = fast.object_for_poll(handle)?;
        let (irql, level) = passive_irql(state, memory)?;
        self.inputs.words.push((irql, level));
        let signal = object.checked_add(header::SIGNAL_STATE)?;
        if let Polled::Missed { .. } = polled {
            // A mutant's count goes below zero while another thread holds it
            let clear = memory
                .poll_input_word(signal)
                .filter(|&value| value as i32 <= 0)?;
            self.inputs.words.push((signal, clear));
        } else {
            self.inputs.words.extend([
                (object.checked_add(MUTANT_OWNER)?, 0),
                (object.checked_add(MUTANT_ABANDONED)?, 0),
                (signal, 1),
            ]);
        }
        if let Some(timeout) = polled.zero_timeout() {
            self.inputs
                .words
                .extend([(timeout, 0), (timeout.checked_add(4)?, 0)]);
        }
        let source = match self.clock {
            Some(tick) => PollSource::Clock {
                tick,
                handle,
                object,
            },
            None => PollSource::Object { handle, object },
        };
        self.arm(memory, self.shared, source)
    }

    fn arm(
        &mut self,
        memory: &GuestMemory,
        address: Option<u32>,
        source: PollSource,
    ) -> Option<Box<TickWait>> {
        let guard = match address {
            Some(address) => Some(memory.observe_word(address)?),
            None => None,
        };
        self.inputs.source = source;
        self.inputs.page = guard.as_ref().map(PollGuard::snapshot);
        // Recheck after registering the signal. A store between the observed
        // iteration and arming the page must not be lost.
        if !self.inputs.unchanged(memory) {
            return None;
        }
        Some(Box::new(TickWait {
            _guard: guard,
            inputs: Arc::new(std::mem::take(&mut self.inputs)),
        }))
    }
}

pub(super) fn passive_irql(state: &ThreadState, memory: &GuestMemory) -> Option<(u32, u32)> {
    let irql = (state.gpr[13] as u32).checked_add(pcr::CURRENT_IRQL)?;
    let level = memory.checked_word(irql & !3)?;
    if level.to_be_bytes()[(irql & 3) as usize] != 0 {
        return None;
    }
    Some((irql & !3, level))
}

#[cfg(test)]
impl TickWait {
    pub(super) fn fixture(memory: &GuestMemory, address: u32) -> Box<Self> {
        let mut iteration = Iteration::default();
        iteration.begin(memory.code_epoch(), memory.direct_ram_epoch().unwrap());
        let value = memory.checked_word(address).unwrap();
        iteration.inputs.words.push((address, value));
        iteration
            .arm(memory, Some(address), PollSource::Ram)
            .unwrap()
    }
}
