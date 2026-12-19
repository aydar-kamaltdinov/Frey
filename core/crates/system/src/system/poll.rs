// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A repeated zero-timeout wait and release can be a clock poll. Observe one
//! real iteration, including both kernel calls. Never synthesize instructions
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
    objects::{header, MUTANT_OWNER},
    timers::TICKS_PER_MILLISECOND,
};
use crate::memory::{GuestMemory, PollGuard};

mod iteration;
use iteration::Iteration;

#[derive(Default)]
pub(super) struct Inputs {
    code: u64,
    ram: u64,
    words: Vec<(u32, u32)>,
}

impl Inputs {
    pub(super) fn unchanged(&self, memory: &GuestMemory) -> bool {
        self.words
            .iter()
            .all(|&(a, v)| memory.checked_word(a) == Some(v))
            && memory.code_epoch() == self.code
            && memory.direct_ram_epoch() == Some(self.ram)
    }
}

pub(crate) struct TickWait {
    pub(super) inputs: Arc<Inputs>,
    guard: Option<PollGuard>,
    tick: u32,
    handle: u32,
    object: u32,
}

impl TickWait {
    /// TickCount wraps at 32 bits. Derive the remaining fraction from the
    /// same interrupt time used to publish the count, never from wall time.
    pub(super) fn remaining(&self, boot: u64) -> Option<u64> {
        ((boot / TICKS_PER_MILLISECOND) as u32 == self.tick)
            .then_some(TICKS_PER_MILLISECOND - boot % TICKS_PER_MILLISECOND)
    }

    pub(super) fn valid(&self, memory: &GuestMemory, fast: &FastCalls) -> bool {
        fast.object_for_poll(self.handle) == Some(self.object)
            && self.guard.as_ref().is_none_or(PollGuard::unchanged)
            && self.inputs.unchanged(memory)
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
    fn capture(s: &ThreadState) -> Self {
        Self {
            gpr: s.gpr,
            cr: s.cr,
            ctr: s.ctr,
            xer: s.xer,
        }
    }
}

#[derive(PartialEq, Eq)]
struct Release {
    handle: u32,
    pc: u32,
    lr: u64,
    sp: u64,
}

/// Scratch state belongs to this worker. Only a completed wait crosses a quantum.
#[derive(Default)]
pub(super) struct Observer {
    previous: Option<Release>,
    acquired: Option<(u32, u32)>,
    start: Option<Registers>,
    iteration: Iteration,
    cpu: Option<Box<Interpreter<GuestMemory>>>,
    pub(super) pending: Option<Box<TickWait>>,
}

impl Observer {
    pub(super) fn reset(&mut self, stack: [u32; 2], tick: Option<u32>) {
        self.cancel();
        self.iteration.stack = stack;
        self.iteration.tick = tick;
        self.pending = None;
    }

    pub(super) fn cancel(&mut self) {
        self.start = None;
        self.previous = None;
        self.acquired = None;
    }

    pub(super) fn observing(&self) -> bool {
        self.start.is_some()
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

    fn step(&mut self, state: &mut ThreadState, memory: &mut GuestMemory) -> Option<Exit> {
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
        match exit {
            FastExit::Acquired { timeout } if self.acquired.is_none() => {
                self.acquired = Some((handle, timeout));
                return CallAnswer::Continue;
            }
            FastExit::Released => {
                if let Some((held, timeout)) = self.acquired.take() {
                    if held == handle && self.iteration.tick.is_some() {
                        return self.release(
                            Release {
                                handle,
                                pc: state.pc,
                                lr: state.lr,
                                sp: state.gpr[1],
                            },
                            timeout,
                            state,
                            memory,
                            fast,
                        );
                    }
                }
            }
            _ => {}
        }
        self.cancel();
        match exit {
            FastExit::EndQuantum => CallAnswer::EndQuantum,
            FastExit::PollWait => CallAnswer::PollWait,
            _ => CallAnswer::Continue,
        }
    }

    fn release(
        &mut self,
        key: Release,
        timeout: u32,
        state: &ThreadState,
        memory: &GuestMemory,
        fast: &FastCalls,
    ) -> CallAnswer {
        let start = self.start.take();
        if self.previous.as_ref() == Some(&key) {
            if let Some(before) = start {
                if before == Registers::capture(state) {
                    self.pending = self
                        .iteration
                        .finish(key.handle, timeout, state, memory, fast);
                    if self.pending.is_some() {
                        return CallAnswer::EndQuantum;
                    }
                }
            } else if let Some(epoch) = memory.direct_ram_epoch() {
                self.iteration.begin(memory.code_epoch(), epoch);
                self.start = Some(Registers::capture(state));
                return CallAnswer::EndSlice;
            }
        }
        self.previous = Some(key);
        CallAnswer::Continue
    }
}

impl Iteration {
    fn finish(
        &mut self,
        handle: u32,
        timeout: u32,
        state: &ThreadState,
        memory: &GuestMemory,
        fast: &FastCalls,
    ) -> Option<Box<TickWait>> {
        let tick = self.clock?;
        let object = fast.object_for_poll(handle)?;
        let irql = (state.gpr[13] as u32).checked_add(pcr::CURRENT_IRQL)?;
        let level = memory.checked_word(irql & !3)?;
        if level.to_be_bytes()[(irql & 3) as usize] != 0 {
            return None;
        }
        self.inputs.words.extend([
            (timeout, 0),
            (timeout.checked_add(4)?, 0),
            (object.checked_add(MUTANT_OWNER)?, 0),
            (object.checked_add(header::SIGNAL_STATE)?, 1),
            (irql & !3, level),
        ]);
        let guard = match self.shared {
            Some(address) => Some(memory.observe_word(address)?),
            None => None,
        };
        if !self.inputs.unchanged(memory) {
            return None;
        }
        Some(Box::new(TickWait {
            tick,
            handle,
            object,
            guard,
            inputs: Arc::new(std::mem::take(&mut self.inputs)),
        }))
    }
}

#[cfg(test)]
impl TickWait {
    pub(super) fn fixture(memory: &GuestMemory, address: u32) -> Box<Self> {
        Box::new(Self {
            tick: 0,
            object: 0,
            handle: 0,
            guard: Some(memory.observe_word(address).unwrap()),
            inputs: Arc::default(),
        })
    }
}
