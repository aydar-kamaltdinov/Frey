// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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
pub(crate) use arithmetic::mask64;
mod branch;
mod cache;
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
        /// A thin pointer (not `&str`) keeps `Exit` at 16 bytes, so handler results come back
        /// in registers
        mnemonic: &'static &'static str,
        word: u32,
    },
    /// A special register the interpreter does not model
    UnknownSpecialRegister {
        number: u16,
        write: bool,
    },
    /// `or r31,r31,r31`: the thread-priority hint spin loops issue while they wait; the
    /// system ends the thread's quantum (on the console the other hardware thread of the core
    /// gets the cycles). Architecturally a no-op: `pc` already points past it.
    Yield,
    /// `sc` the run's call hook made (`jit::CallAnswer`) and that ends the thread's quantum:
    /// `poll` when it waits for the display (a poll), else a plain end. `pc` is where the hook
    /// left it (past the `sc`, or at it to make the call again)
    CallHandled {
        poll: bool,
    },
}

impl Exit {
    /// The instruction completed and `pc` points past it (it counts as retired).
    pub fn after_instruction(&self) -> bool {
        matches!(
            self,
            Exit::SystemCall { .. } | Exit::Yield | Exit::CallHandled { .. }
        )
    }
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
pub(crate) type Handler<M> = fn(&mut Core<M>, u32) -> ExecResult;

const INSTRUCTION_BYTES: u32 = 4;

/// The interpreter for one memory type. Generic so that the memory's accessors inline into the
/// handlers (decision F8: no virtual call per load, store or instruction fetch).
pub struct Interpreter<M: Memory> {
    decoder: Decoder,
    /// Handler of each table row, by row index
    handlers: Vec<Option<Handler<M>>>,
    cache: cache::DecodeCache<M>,
}

impl<M: Memory> Default for Interpreter<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Memory> Interpreter<M> {
    pub fn new() -> Self {
        let decoder = Decoder::new();
        let table = handlers::handlers::<M>();
        let handlers = (0..decoder.row_count())
            .map(|index| {
                let mnemonic = decoder.row(index as u16).mnemonic;
                table
                    .iter()
                    .find(|(name, _)| *name == mnemonic)
                    .map(|(_, handler)| *handler)
            })
            .collect();
        Self {
            decoder,
            handlers,
            cache: cache::DecodeCache::new(),
        }
    }

    pub fn decoder(&self) -> &Decoder {
        &self.decoder
    }

    /// For the JIT: the mnemonic and handler of `word`, if it decodes to a row with one.
    pub(crate) fn lookup(&self, word: u32) -> Option<(&'static str, Handler<M>)> {
        let instruction = self.decoder.decode(word)?;
        let handler = self.handlers[instruction.index as usize]?;
        Some((instruction.opcode.mnemonic, handler))
    }

    /// Whether table row `index` has a handler.
    pub fn is_implemented(&self, index: u16) -> bool {
        self.handlers[index as usize].is_some()
    }

    /// Runs up to `max_steps` instructions; returns how many retired and the exit, if any.
    /// The hot loop of the interpreter: fetch, decode, dispatch, with no per-step call into the
    /// caller; the retired count is added once at the end.
    ///
    /// Code runs slot after slot inside its decoded page, branches within the page included: the
    /// page is looked up again only on leaving it, on a missing slot or when code changed.
    pub fn run(
        &mut self,
        state: &mut ThreadState,
        memory: &mut M,
        max_steps: u64,
    ) -> (u64, Option<Exit>) {
        crate::state::note_running_thread(state);
        let mut steps = 0;
        let mut exit = None;
        'pages: while steps < max_steps {
            let epoch = memory.code_epoch();
            self.cache.sync(epoch);
            let mut pc = state.pc;
            if let Some(page) = self.cache.page(pc) {
                let mut index = (pc >> 2) as usize & (cache::SLOTS - 1);
                while let (Some(handler), word) = page[index] {
                    let mut core = Core { state, memory, pc };
                    match handler(&mut core, word) {
                        Ok(Flow::Next) => {
                            steps += 1;
                            pc = pc.wrapping_add(INSTRUCTION_BYTES);
                            index += 1;
                            if index == cache::SLOTS
                                || steps >= max_steps
                                || memory.code_epoch() != epoch
                            {
                                state.pc = pc;
                                continue 'pages;
                            }
                        }
                        Ok(Flow::Branch(target)) => {
                            steps += 1;
                            // Loops mostly stay in their page
                            if (target ^ pc) >> cache::PAGE_SHIFT != 0
                                || steps >= max_steps
                                || memory.code_epoch() != epoch
                            {
                                state.pc = target;
                                continue 'pages;
                            }
                            pc = target;
                            index = (pc >> 2) as usize & (cache::SLOTS - 1);
                        }
                        Err(stop) if stop.after_instruction() => {
                            steps += 1;
                            state.pc = pc.wrapping_add(INSTRUCTION_BYTES);
                            exit = Some(stop);
                            break 'pages;
                        }
                        Err(stop) => {
                            state.pc = pc;
                            exit = Some(stop);
                            break 'pages;
                        }
                    }
                }
                state.pc = pc;
            }
            // Not decoded yet: one instruction through the decoding path
            if let Some(stop) = self.execute(state, memory) {
                steps += stop.after_instruction() as u64;
                exit = Some(stop);
                break;
            }
            steps += 1;
        }
        state.retired_instructions += steps;
        (steps, exit)
    }

    /// Runs one basic block (up to the first branch, exit, page boundary or `max_steps`):
    /// used as Tier-0 by the shared JIT so cold blocks execute immediately without stalling
    /// on synchronous compilation, and jump back into Tier-1 at the first compiled target.
    pub fn run_block(
        &mut self,
        state: &mut ThreadState,
        memory: &mut M,
        max_steps: u64,
    ) -> (u64, Option<Exit>) {
        crate::state::note_running_thread(state);
        if max_steps == 0 {
            return (0, None);
        }
        let epoch = memory.code_epoch();
        self.cache.sync(epoch);
        let mut steps = 0;
        let mut pc = state.pc;
        let page_of_start = pc >> cache::PAGE_SHIFT;
        while steps < max_steps {
            if let Some(page) = self.cache.page(pc) {
                let mut index = (pc >> 2) as usize & (cache::SLOTS - 1);
                while let (Some(handler), word) = page[index] {
                    let mut core = Core { state, memory, pc };
                    match handler(&mut core, word) {
                        Ok(Flow::Next) => {
                            steps += 1;
                            pc = pc.wrapping_add(INSTRUCTION_BYTES);
                            index += 1;
                            if index == cache::SLOTS
                                || steps >= max_steps
                                || memory.code_epoch() != epoch
                            {
                                state.pc = pc;
                                state.retired_instructions += steps;
                                return (steps, None);
                            }
                        }
                        Ok(Flow::Branch(target)) => {
                            steps += 1;
                            state.pc = target;
                            state.retired_instructions += steps;
                            return (steps, None);
                        }
                        Err(stop) if stop.after_instruction() => {
                            steps += 1;
                            state.pc = pc.wrapping_add(INSTRUCTION_BYTES);
                            state.retired_instructions += steps;
                            return (steps, Some(stop));
                        }
                        Err(stop) => {
                            state.pc = pc;
                            state.retired_instructions += steps;
                            return (steps, Some(stop));
                        }
                    }
                }
                state.pc = pc;
            }
            // Decode and run one instruction; stop if it branched, exited, or left the page.
            let before = state.pc;
            if let Some(stop) = self.execute(state, memory) {
                steps += stop.after_instruction() as u64;
                state.retired_instructions += steps;
                return (steps, Some(stop));
            }
            steps += 1;
            pc = state.pc;
            if pc != before.wrapping_add(INSTRUCTION_BYTES)
                || (pc >> cache::PAGE_SHIFT) != page_of_start
                || memory.code_epoch() != epoch
            {
                break;
            }
        }
        state.retired_instructions += steps;
        (steps, None)
    }

    /// Executes one instruction.
    pub fn step(&mut self, state: &mut ThreadState, memory: &mut M) -> Option<Exit> {
        crate::state::note_running_thread(state);
        let exit = self.execute(state, memory);
        if exit.is_none() || exit.is_some_and(|exit| exit.after_instruction()) {
            state.retired_instructions += 1;
        }
        exit
    }

    /// How often the decode cache was dropped because code changed
    pub fn decode_cache_flushes(&self) -> u64 {
        self.cache.flushes
    }

    /// Executes one instruction without counting it.
    #[inline(always)]
    fn execute(&mut self, state: &mut ThreadState, memory: &mut M) -> Option<Exit> {
        let pc = state.pc;
        self.cache.sync(memory.code_epoch());
        let (handler, word) = match self.cache.get(pc) {
            Some(decoded) => decoded,
            None => match self.decode_at(pc, memory) {
                Ok(decoded) => decoded,
                Err(exit) => return Some(exit),
            },
        };
        let next = pc.wrapping_add(INSTRUCTION_BYTES);
        memory.note_instruction(pc, state.lr as u32);
        if !break_points().is_empty() {
            report_break(pc, state, memory);
        }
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
            Err(exit) if exit.after_instruction() => {
                state.pc = next;
                Some(exit)
            }
            Err(exit) => Some(exit),
        }
    }
}

impl<M: Memory> Interpreter<M> {
    /// Fetches and decodes the instruction at `pc` and caches it.
    #[cold]
    fn decode_at(&mut self, pc: u32, memory: &mut M) -> Result<(Handler<M>, u32), Exit> {
        let word = memory.read_u32(pc).map_err(Exit::MemoryFault)?;
        let instruction = self.decoder.decode(word).ok_or(Exit::Undefined { word })?;
        let handler = self.handlers[instruction.index as usize].ok_or(Exit::Unimplemented {
            mnemonic: &instruction.opcode.mnemonic,
            word,
        })?;
        memory.watch_code(pc);
        self.cache.insert(pc, handler, word);
        Ok((handler, word))
    }
}

/// What a handler works on.
pub(crate) struct Core<'a, M: Memory> {
    pub state: &'a mut ThreadState,
    pub memory: &'a mut M,
    /// Address of the instruction being executed
    pub pc: u32,
}

impl<M: Memory> Core<'_, M> {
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

/// Debugging (env `FREY_BREAK=<hex pc>[,...]`, interpreter only): the first hits of each
/// address are printed with lr and r3-r6, r31 (stderr), without stopping
fn break_points() -> &'static [u32] {
    static POINTS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    POINTS.get_or_init(|| {
        std::env::var("FREY_BREAK")
            .map(|text| {
                text.split(',')
                    .filter_map(|pc| u32::from_str_radix(pc.trim(), 16).ok())
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// Text at `address`, or at the address stored there, when it reads as a C string
fn break_text<M: Memory>(memory: &mut M, address: u32) -> Option<String> {
    let text = |memory: &mut M, at: u32| -> Option<String> {
        let mut bytes = [0u8; 64];
        memory.read(at, &mut bytes).ok()?;
        let end = bytes.iter().position(|&b| b == 0)?;
        let text = &bytes[..end];
        (text.len() >= 2 && text.iter().all(|b| (0x20..0x7F).contains(b)))
            .then(|| String::from_utf8_lossy(text).into_owned())
    };
    // Up to two pointers deep (refcounted strings: object → block → characters)
    text(memory, address)
        .or_else(|| {
            let pointer = memory.read_u32(address).ok()?;
            text(memory, pointer).map(|t| format!("*{t}"))
        })
        .or_else(|| {
            let pointer = memory.read_u32(address).ok()?;
            let inner = memory.read_u32(pointer).ok()?;
            text(memory, inner).map(|t| format!("**{t}"))
        })
}

#[cold]
fn report_break<M: Memory>(pc: u32, state: &ThreadState, memory: &mut M) {
    const HITS_SHOWN: u32 = 20;
    static HITS: std::sync::Mutex<Vec<(u32, u32)>> = std::sync::Mutex::new(Vec::new());
    if !break_points().contains(&pc) {
        return;
    }
    let mut hits = HITS.lock().unwrap();
    let count = match hits.iter_mut().find(|(at, _)| *at == pc) {
        Some((_, count)) => {
            *count += 1;
            *count
        }
        None => {
            hits.push((pc, 1));
            1
        }
    };
    if count <= HITS_SHOWN {
        let r = |n: usize| state.gpr[n] as u32;
        eprintln!(
            "break {pc:08X} #{count}: lr {:08X} r3 {:08X} r4 {:08X} r5 {:08X} r6 {:08X} r31 {:08X}",
            state.lr as u32,
            r(3),
            r(4),
            r(5),
            r(6),
            r(31)
        );
        for n in 3..=6 {
            if let Some(text) = break_text(memory, r(n)) {
                eprintln!("  r{n} -> \"{text}\"");
            }
        }
    }
}
