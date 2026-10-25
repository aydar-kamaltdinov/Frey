//! The Xenon interpreter.
//!
//! [`Interpreter::step`] fetches a word, decodes it with the instruction table and runs the
//! handler registered for that row. Handlers are attached to rows by mnemonic in
//! [`handlers::HANDLERS`], so the table stays the single list of instructions: a row without a
//! handler stops execution with [`Exit::Unimplemented`] naming it — the to-do list writes itself.
//!
//! One file per family, as in the table: `integer`, `rotate`, `branch`, `load_store`, `system`,
//! `float`; shared arithmetic in `arithmetic`.

mod arithmetic;
mod branch;
mod float;
mod handlers;
mod integer;
mod load_store;
mod rotate;
mod system;
mod vector;

#[cfg(test)]
mod tests;

use crate::isa::Decoder;
use crate::memory::{Memory, MemoryFault};
use crate::state::ThreadState;

/// Why the interpreter stopped. Unless noted, `pc` still points at the instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exit {
    /// `sc`: `pc` already points past it
    SystemCall {
        level: u32,
    },
    /// A trap condition held (tw, twi, td, tdi)
    Trap {
        word: u32,
    },
    MemoryFault(MemoryFault),
    /// No table row matches the word
    Undefined {
        word: u32,
    },
    /// The row exists but has no handler yet
    Unimplemented {
        mnemonic: &'static str,
        word: u32,
    },
    /// A special register the interpreter does not model
    UnknownSpecialRegister {
        number: u16,
        write: bool,
    },
}

impl From<MemoryFault> for Exit {
    fn from(fault: MemoryFault) -> Self {
        Exit::MemoryFault(fault)
    }
}

/// How the PC moves after an instruction.
pub(crate) enum Flow {
    Next,
    Branch(u32),
}

pub(crate) type ExecResult = Result<Flow, Exit>;
pub(crate) type Handler = fn(&mut Core, u32) -> ExecResult;

const INSTRUCTION_BYTES: u32 = 4;

pub struct Interpreter {
    decoder: Decoder,
    /// Handler of each table row, by row index
    handlers: Vec<Option<Handler>>,
}

impl Default for Interpreter {
    fn default() -> Self {
        Self::new()
    }
}

impl Interpreter {
    pub fn new() -> Self {
        let decoder = Decoder::new();
        let handlers = (0..decoder.row_count())
            .map(|index| {
                let mnemonic = decoder.row(index as u16).mnemonic;
                handlers::HANDLERS
                    .iter()
                    .find(|(name, _)| *name == mnemonic)
                    .map(|(_, handler)| *handler)
            })
            .collect();
        Self { decoder, handlers }
    }

    pub fn decoder(&self) -> &Decoder {
        &self.decoder
    }

    /// Whether table row `index` has a handler.
    pub fn is_implemented(&self, index: u16) -> bool {
        self.handlers[index as usize].is_some()
    }

    /// Runs until an exit or until `max_steps` instructions ran (then `None`).
    pub fn run(
        &self,
        state: &mut ThreadState,
        memory: &mut dyn Memory,
        max_steps: u64,
    ) -> Option<Exit> {
        (0..max_steps).find_map(|_| self.step(state, memory))
    }

    /// Executes one instruction.
    pub fn step(&self, state: &mut ThreadState, memory: &mut dyn Memory) -> Option<Exit> {
        let pc = state.pc;
        let word = match memory.read_u32(pc) {
            Ok(word) => word,
            Err(fault) => return Some(Exit::MemoryFault(fault)),
        };
        let Some(instruction) = self.decoder.decode(word) else {
            return Some(Exit::Undefined { word });
        };
        let Some(handler) = self.handlers[instruction.index as usize] else {
            return Some(Exit::Unimplemented {
                mnemonic: instruction.opcode.mnemonic,
                word,
            });
        };
        state.retired_instructions += 1;
        let next = pc.wrapping_add(INSTRUCTION_BYTES);
        let mut core = Core { state, memory, pc };
        match handler(&mut core, word) {
            Ok(Flow::Next) => {
                state.pc = next;
                None
            }
            Ok(Flow::Branch(target)) => {
                state.pc = target;
                None
            }
            Err(exit @ Exit::SystemCall { .. }) => {
                state.pc = next;
                Some(exit)
            }
            Err(exit) => {
                state.retired_instructions -= 1;
                Some(exit)
            }
        }
    }
}

/// What a handler works on.
pub(crate) struct Core<'a> {
    pub state: &'a mut ThreadState,
    pub memory: &'a mut dyn Memory,
    /// Address of the instruction being executed
    pub pc: u32,
}

impl Core<'_> {
    pub fn gpr(&self, index: usize) -> u64 {
        self.state.gpr[index]
    }

    pub fn set_gpr(&mut self, index: usize, value: u64) {
        self.state.gpr[index] = value;
    }

    /// RA where 0 means the value 0 (addressing, addi, addis)
    pub fn gpr_or_zero(&self, index: usize) -> u64 {
        if index == 0 {
            0
        } else {
            self.state.gpr[index]
        }
    }

    /// Effective address: computed in 64 bits, used as 32 bits (games run with MSR[SF] = 0).
    pub fn effective_address(&self, value: u64) -> u32 {
        value as u32
    }

    /// The instruction after this one: the link value of branches
    pub fn next_pc(&self) -> u32 {
        self.pc.wrapping_add(INSTRUCTION_BYTES)
    }
}
