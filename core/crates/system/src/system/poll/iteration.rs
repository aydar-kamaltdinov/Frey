// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Only reads before a local store feed the next iteration. Outside the
//! thread stack, accept one destination only after reading the same word.
//! Use the actual load result, including when it overwrites the base register.

use super::Inputs;
use crate::memory::GuestMemory;
use frey_cpu::interpreter::{Exit, Interpreter};
use frey_cpu::isa::{
    fields::{ds14, ra, rt, simm16, spr},
    Group,
};
use frey_cpu::state::ThreadState;

const MAX_STEPS: u64 = 1024;

#[derive(Default)]
pub(super) struct Iteration {
    pub(super) tick: Option<u32>,
    pub(super) stack: [u32; 2],
    pub(super) active: bool,
    pub(super) shared: Option<u32>,
    pub(super) clock: Option<u32>,
    pub(super) inputs: Inputs,
    valid: Vec<(u32, u32)>,
    steps: u64,
}

impl Iteration {
    pub(super) fn begin(&mut self, code: u64, ram: u64) {
        self.steps = 0;
        self.shared = None;
        self.active = true;
        self.clock = None;
        self.inputs.code = code;
        self.inputs.ram = ram;
        self.inputs.words.clear();
        self.valid.clear();
    }
    fn word(&mut self, addr: u32, value: u32, store: bool) -> bool {
        if addr & 3 != 0 {
            return false;
        }
        let local = (self.stack[0]..self.stack[1]).contains(&addr);
        if store && !local && *self.shared.get_or_insert(addr) != addr {
            return false;
        }
        if Some(addr) == self.tick {
            if store {
                return false;
            }
            self.clock = Some(value);
        }
        if let Some((_, old)) = self.valid.iter_mut().find(|x| x.0 == addr) {
            if store && local {
                *old = value;
            }
            return *old == value;
        }
        if store && !local {
            return false;
        }
        self.valid.push((addr, value));
        if !store {
            self.inputs.words.push((addr, value));
        }
        true
    }

    fn access(&mut self, addr: u32, value: u64, wide: bool, store: bool) -> bool {
        if !wide {
            return self.word(addr, value as u32, store);
        }
        let Some(next) = addr.checked_add(4) else {
            return false;
        };
        self.word(addr, (value >> 32) as u32, store) && self.word(next, value as u32, store)
    }

    pub(super) fn step(
        &mut self,
        cpu: &mut Interpreter<GuestMemory>,
        state: &mut ThreadState,
        memory: &mut GuestMemory,
    ) -> Option<Exit> {
        let mut load = None;
        self.steps += 1;
        let exit = cpu.step_observed(state, memory, |state, decoder, word| {
            let Some(ins) = decoder.decode(word) else {
                self.active = false;
                return;
            };
            let name = ins.opcode.mnemonic;
            match ins.opcode.group {
                Group::Integer
                | Group::Compare
                | Group::Logical
                | Group::Rotate
                | Group::Branch => {}
                Group::SpecialRegister
                    if matches!(name, "mfspr" | "mtspr") && matches!(spr(word), 8 | 9) => {}
                Group::System if name == "sc" => {}
                Group::Load | Group::Store
                    if matches!(name, "lwz" | "ld" | "stw" | "stwu" | "std") =>
                {
                    let base = if ra(word) == 0 {
                        0
                    } else {
                        state.gpr[ra(word)]
                    };
                    let wide = matches!(name, "ld" | "std");
                    let offset = if wide { ds14(word) } else { simm16(word) };
                    let addr = base.wrapping_add_signed(offset) as u32;
                    if ins.opcode.group == Group::Load {
                        load = Some((addr, rt(word), wide));
                    } else {
                        self.active = self.access(addr, state.gpr[rt(word)], wide, true);
                    }
                }
                _ => self.active = false,
            }
        });
        if let Some((addr, r, wide)) = load {
            self.active = self.access(addr, state.gpr[r], wide, false);
        }
        if !self.active
            || self.steps >= MAX_STEPS
            || exit.is_some_and(|e| !matches!(e, Exit::SystemCall { .. }))
        {
            self.active = false;
        }
        exit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_cpu::memory::Memory;

    #[test]
    fn only_initial_reads_are_dependencies() {
        let mut p = Iteration {
            stack: [0x1000, 0x2000],
            ..Default::default()
        };
        assert!(p.word(0x1000, 1, true));
        assert!(p.word(0x1000, 1, false));
        assert!(p.word(0x1000, 2, true));
        assert!(p.inputs.words.is_empty());
        assert!(p.word(0x2000, 7, false));
        assert!(p.word(0x2000, 7, true));
        assert!(!p.word(0x2000, 8, true));
        assert_eq!(p.inputs.words, [(0x2000, 7)]);
        p.begin(0, 0);
        assert!(!p.word(0x2000, 7, true));
    }

    #[test]
    fn wide_load_tracks_both_big_endian_words_and_rejects_wrap() {
        let mut p = Iteration::default();
        assert!(p.access(0x1000, 0x1122334455667788, true, false));
        assert_eq!(p.inputs.words, [(0x1000, 0x11223344), (0x1004, 0x55667788)]);
        assert!(!p.word(0x1004, 0, false));
        assert!(!p.access(u32::MAX - 3, 0, true, false));
        assert!(!p.word(0x1002, 0, false));
    }

    #[test]
    fn load_uses_the_old_base_and_an_unsupported_op_still_executes() {
        let mut m = GuestMemory::new();
        m.map(0x10000, 8192).unwrap();
        m.write_u32(0x10000, 0x8063_fffc).unwrap(); // lwz r3,-4(r3)
        m.write_u32(0x10004, 0x8885_0000).unwrap(); // lbz r4,0(r5)
        m.write_u32(0x11000, 0x12345678).unwrap();
        let mut s = ThreadState::default();
        s.pc = 0x10000;
        s.gpr[3] = 0x11004;
        s.gpr[5] = 0x11000;
        let mut p = Iteration {
            active: true,
            ..Default::default()
        };
        let mut cpu = Interpreter::new();
        assert!(p.step(&mut cpu, &mut s, &mut m).is_none());
        assert_eq!(p.inputs.words, [(0x11000, 0x12345678)]);
        assert!(p.active);
        assert!(p.step(&mut cpu, &mut s, &mut m).is_none());
        assert!(!p.active);
        assert_eq!((s.gpr[4], s.retired_instructions), (0x12, 2));
    }
}
