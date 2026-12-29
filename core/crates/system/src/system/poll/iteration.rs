// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Only reads before a local store feed the next iteration. Outside the
//! thread stack, accept one destination only after reading the same word.
//! Use the actual load result, including when it overwrites the base register.
//!
//! A loop around a wait on several handles, or on a clear object, may write any RAM
//! (`Stores::Restored`): the previous value of a word becomes an input, so the wait begins only if the iteration put it back.

use super::{Inputs, PollSource};
use crate::memory::GuestMemory;
use frey_cpu::interpreter::{Exit, Interpreter};
use frey_cpu::isa::{
    fields::{ds14, ra, rb, rt, simm16, spr},
    Group,
};
use frey_cpu::state::ThreadState;

pub(super) const MAX_STEPS: u64 = 1024;

#[derive(Default, PartialEq, Eq)]
pub(super) enum Stores {
    #[default]
    SingleShared,
    Restored,
    /// A memory or notification poll may only write to its own stack.
    /// Check the original contents too, including stack counters and saved registers.
    StackOnly,
}

#[derive(Default)]
pub(super) struct Iteration {
    pub(super) tick: Option<u32>,
    pub(super) stack: [u32; 2],
    pub(super) active: bool,
    pub(super) shared: Option<u32>,
    pub(super) clock: Option<u32>,
    pub(super) inputs: Inputs,
    pub(super) stores: Stores,
    /// Stack snapshots alone do not constitute an external input.
    pub(super) stack_written: bool,
    valid: Vec<(u32, u32)>,
    steps: u64,
}

impl Iteration {
    pub(super) fn begin(&mut self, code: u64, ram: u64) {
        self.steps = 0;
        self.shared = None;
        self.active = true;
        self.stores = Stores::SingleShared;
        self.stack_written = false;
        self.clock = None;
        self.inputs.code = code;
        self.inputs.page = None;
        self.inputs.source = PollSource::Ram;
        self.inputs.ram = ram;
        self.inputs.words.clear();
        self.inputs.blank = None;
        self.valid.clear();
    }
    fn word(&mut self, addr: u32, value: u32, store: bool) -> bool {
        if addr & 3 != 0 {
            return false;
        }
        let local = (self.stack[0]..self.stack[1]).contains(&addr);
        self.stack_written |= store && local;
        if store && !local {
            match self.stores {
                Stores::StackOnly => return false,
                Stores::SingleShared if *self.shared.get_or_insert(addr) != addr => return false,
                _ => {}
            }
        }
        if Some(addr) == self.tick {
            if store {
                return false;
            }
            self.clock = Some(value);
        }
        if let Some((_, old)) = self.valid.iter_mut().find(|x| x.0 == addr) {
            if store && (local || self.stores == Stores::Restored) {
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

    pub(super) fn access(&mut self, addr: u32, value: u64, wide: bool, store: bool) -> bool {
        if !wide {
            return self.word(addr, value as u32, store);
        }
        let Some(next) = addr.checked_add(4) else {
            return false;
        };
        self.word(addr, (value >> 32) as u32, store) && self.word(next, value as u32, store)
    }

    /// The words the next instruction overwrites, as inputs. A store of another form ends the
    /// observation (`step`), and so does one that a code change put here meanwhile.
    fn keep_previous(&mut self, state: &ThreadState, memory: &GuestMemory) {
        const STW: u32 = 36;
        const STWU: u32 = 37;
        const STD: u32 = 62;
        const INDEXED: u32 = 31;
        const STWX: u32 = 151;
        let Some(word) = memory.peek_u32(state.pc) else {
            return;
        };
        let (offset, words) = match word >> 26 {
            STW | STWU => (simm16(word) as u64, 1),
            STD => (ds14(word) as u64, 2),
            INDEXED if (word >> 1) & 1023 == STWX => (state.gpr[rb(word)], 1),
            _ => return,
        };
        let base = if ra(word) == 0 {
            0
        } else {
            state.gpr[ra(word)]
        };
        let first = base.wrapping_add(offset) as u32;
        for addr in (0..words).map(|i| first.wrapping_add(4 * i)) {
            if self.valid.iter().any(|known| known.0 == addr) {
                continue;
            }
            self.active &= memory
                .poll_input_word(addr)
                .is_some_and(|value| self.word(addr, value, false));
        }
    }

    pub(super) fn step(
        &mut self,
        cpu: &mut Interpreter<GuestMemory>,
        state: &mut ThreadState,
        memory: &mut GuestMemory,
    ) -> Option<Exit> {
        let mut load = None;
        self.steps += 1;
        if self.stores != Stores::SingleShared {
            self.keep_previous(state, memory);
        }
        let exit = cpu.step_decoded(state, memory, |state, ins| {
            let word = ins.word;
            let name = ins.opcode.mnemonic;
            if self.stores == Stores::StackOnly && name == "sync" {
                return;
            }
            match ins.opcode.group {
                Group::Integer
                | Group::Compare
                | Group::Logical
                | Group::Rotate
                | Group::Branch => {}
                Group::SpecialRegister
                    if matches!(name, "mfspr" | "mtspr") && matches!(spr(word), 8 | 9) => {}
                Group::System if name == "sc" => {}
                // Hints without an effect a program can see: memcpy begins with them
                Group::Cache if matches!(name, "dcbt" | "dcbtst") => {}
                Group::Load | Group::Store
                    if matches!(
                        name,
                        "lbz"
                            | "lhz"
                            | "lha"
                            | "lwz"
                            | "lwzx"
                            | "ld"
                            | "stw"
                            | "stwu"
                            | "stwx"
                            | "std"
                    ) =>
                {
                    let base = if ra(word) == 0 {
                        0
                    } else {
                        state.gpr[ra(word)]
                    };
                    let wide = matches!(name, "ld" | "std");
                    let offset = match name {
                        "ld" | "std" => ds14(word) as u64,
                        "lwzx" | "stwx" => state.gpr[rb(word)],
                        _ => simm16(word) as u64,
                    };
                    let addr = base.wrapping_add(offset) as u32;
                    if ins.opcode.group == Group::Load {
                        load = Some((addr, rt(word), name));
                    } else {
                        // A failed snapshot of the original word already
                        // disqualified this path, even if the store succeeds.
                        self.active &= self.access(addr, state.gpr[rt(word)], wide, true);
                    }
                }
                _ => self.active = false,
            }
        });
        if let Some((addr, r, name)) = load {
            // Buttons, triggers and axes are subword loads. Track the containing
            // big-endian word only if it still agrees with the executed load.
            self.active = match name {
                "lbz" | "lhz" | "lha" => {
                    let base = addr & !3;
                    let offset = (addr - base) as usize;
                    memory.checked_word(base).is_some_and(|word| {
                        let bytes = word.to_be_bytes();
                        let same = if name == "lbz" {
                            bytes[offset] == state.gpr[r] as u8
                        } else {
                            offset & 1 == 0
                                && bytes[offset..offset + 2] == (state.gpr[r] as u16).to_be_bytes()
                        };
                        same && self.word(base, word, false)
                    })
                }
                _ if self.stores == Stores::StackOnly => {
                    let value = state.gpr[r];
                    // Only the value returned by an executed word load can
                    // subscribe to EVENT_WRITE_SHD. Stack snapshots, stores
                    // and a later publication cannot establish a dependency.
                    if exit.is_none()
                        && name != "ld"
                        && matches!(self.inputs.source, PollSource::Ram)
                    {
                        if let Some(watch) = memory.fence_watch([addr, value as u32]) {
                            self.inputs.source = PollSource::Fence(watch);
                        }
                    }
                    self.ram_load(memory, addr, value, name == "ld")
                }
                _ => self.access(addr, state.gpr[r], name == "ld", false),
            };
        }
        if !self.active
            || self.steps >= MAX_STEPS
            || exit.is_some_and(|e| match self.stores {
                Stores::StackOnly => e != Exit::Yield,
                _ => !matches!(e, Exit::SystemCall { .. }),
            })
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
        m.write_u32(0x10008, 0x9885_0003).unwrap(); // stb r4,3(r5)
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
        assert!(p.active);
        assert_eq!((s.gpr[4], s.retired_instructions), (0x12, 2));
        assert!(p.step(&mut cpu, &mut s, &mut m).is_none());
        assert!(!p.active);
        assert_eq!(m.read_u32(0x11000).unwrap(), 0x12345612);
    }
}
