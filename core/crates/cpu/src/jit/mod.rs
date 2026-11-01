//! The JIT: guest blocks translated to AArch64 code once, then run directly (Obsidian
//! "Frey/13 JIT"; how instructions are translated: `translate`).
//!
//! - `arm64`: the host assembler
//! - `translate`: guest block → host code
//! - `exec_memory`: where the code lives (writable or executable, never both)
//!
//! [`Jit::run`] has the interpreter's signature, so the system layer does not care which one
//! runs. Hosts other than AArch64, 64-bit guest mode and `FREY_INTERPRETER=1` use the
//! interpreter. Blocks are dropped when the memory's code epoch changes (the same
//! invalidation as the interpreter's decode cache).

mod arm64;
mod exec_memory;
#[cfg(test)]
mod tests;
mod translate;

use crate::interpreter::{Core, Exit, Flow, Handler, Interpreter};
use crate::memory::{FastTables, Memory, MemoryFault};
use crate::state::ThreadState;
use exec_memory::ExecMemory;

const PAGE_SHIFT: u32 = 12;
const PAGE_COUNT: usize = 1 << (32 - PAGE_SHIFT);
const SLOTS: usize = 1 << (PAGE_SHIFT - 2);

/// What generated code and its helpers share during one block. repr(C): the code reads the
/// first three fields at fixed offsets (`translate::CONTEXT_*`).
#[repr(C)]
pub struct Context<M: Memory> {
    pages: *const u32,
    physical: *mut u8,
    code_pages: *const u8,
    lookup: *const Lookup<M>,
    /// Retired count at which chained blocks return
    limit: u64,
    /// Set by helpers when guest code changed: blocks return instead of chaining
    stop_chaining: u64,
    /// 16 bytes generated code stores a vector through (an element store picks its word)
    scratch: [u64; 2],
    /// The fastmem base (`FastTables::fastmem`), null without
    fastmem: *mut u8,
    state: *mut ThreadState,
    memory: *mut M,
    exit: Option<Exit>,
    /// Count interpreted instructions (`FREY_JIT_PROFILE=1`)
    profile: bool,
}

const _: () = {
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, pages)
            == translate::CONTEXT_PAGES as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, physical)
            == translate::CONTEXT_PHYSICAL as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, code_pages)
            == translate::CONTEXT_CODE_PAGES as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, lookup)
            == translate::CONTEXT_LOOKUP as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, limit)
            == translate::CONTEXT_LIMIT as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, stop_chaining)
            == translate::CONTEXT_STOP_CHAINING as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, scratch)
            == translate::CONTEXT_SCRATCH as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, fastmem)
            == translate::CONTEXT_FASTMEM as usize
    );
};

/// One slot of the lookup cache generated code chains through: guest pc (zero-extended) and
/// block entry. repr(C), 16 bytes (`translate::finish_block`).
#[repr(C)]
pub struct Lookup<M: Memory> {
    pc: u64,
    entry: Option<BlockFunction<M>>,
}

impl<M: Memory> Clone for Lookup<M> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<M: Memory> Copy for Lookup<M> {}

const LOOKUP_ENTRIES: usize = 1 << translate::LOOKUP_BITS;
/// No guest pc: the generated comparison never matches
const EMPTY_PC: u64 = u64::MAX;

fn lookup_slot(pc: u32) -> usize {
    // A multiplicative hash of the word address, its top bits the slot
    // (`Translator::lookup_next` computes the same): the low bits alone put addresses
    // 256 KiB apart in one slot, evicting each other on every indirect branch
    ((pc >> 2).wrapping_mul(translate::LOOKUP_MULTIPLIER) >> (32 - translate::LOOKUP_BITS)) as usize
}

/// Helper codes returned to generated code
const HELPER_NEXT: u64 = 0;
const HELPER_BRANCHED: u64 = 1;
const HELPER_EXIT: u64 = 2;

/// Debugging (env `FREY_TRACE_PC=<hex>[,<hex>...]`): instructions at these addresses run
/// through the interpreter's handler and note their registers first (`take_traces`)
pub mod trace {
    /// Registers a trace record keeps: r3, r4, r5, r11, r28, r29, r30, r31
    pub const REGISTERS: [usize; 8] = [3, 4, 5, 11, 28, 29, 30, 31];

    #[derive(Clone, Copy, Debug)]
    pub struct Record {
        /// When it ran (`now_nanos`)
        pub nanos: u64,
        pub pc: u32,
        pub registers: [u32; REGISTERS.len()],
        /// The link register (who called the function the traced instruction is in)
        pub lr: u32,
    }

    /// Nanoseconds since the process's first call: one clock for every host thread's records
    /// (traces, watched writes, the workers' journal)
    pub fn now_nanos() -> u64 {
        static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        EPOCH.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
    }

    thread_local! {
        static RECORDS: std::cell::RefCell<Vec<Record>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    fn addresses() -> &'static [u32] {
        static ADDRESSES: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
        ADDRESSES.get_or_init(|| {
            std::env::var("FREY_TRACE_PC")
                .map(|text| {
                    text.split(',')
                        .filter_map(|part| u32::from_str_radix(part.trim().trim_start_matches("0x"), 16).ok())
                        .collect()
                })
                .unwrap_or_default()
        })
    }

    /// Whether `pc` is traced
    pub fn traced(pc: u32) -> bool {
        addresses().contains(&pc)
    }

    /// FREY_TRACE_PC_EACH=<n>: each address noted at most n times (a timeline of first entries
    /// without flooding the log)
    fn over_limit(pc: u32) -> bool {
        // FREY_TRACE_PC_FROM=<seconds>: nothing noted before then (host time)
        static FROM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let from = *FROM.get_or_init(|| {
            std::env::var("FREY_TRACE_PC_FROM").ok().and_then(|text| text.parse::<f64>().ok()).map_or(0, |s| (s * 1e9) as u64)
        });
        if now_nanos() < from {
            return true;
        }
        static EACH: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        static SEEN: std::sync::Mutex<Option<std::collections::HashMap<u32, u32>>> = std::sync::Mutex::new(None);
        let Some(each) = *EACH.get_or_init(|| std::env::var("FREY_TRACE_PC_EACH").ok().and_then(|text| text.parse().ok()))
        else {
            return false;
        };
        let mut seen = SEEN.lock().unwrap_or_else(|poison| poison.into_inner());
        let count = seen.get_or_insert_with(Default::default).entry(pc).or_default();
        *count += 1;
        *count > each
    }

    pub(super) fn note(pc: u32, state: &crate::state::ThreadState) {
        if over_limit(pc) {
            return;
        }
        let registers = REGISTERS.map(|register| state.gpr[register] as u32);
        let nanos = now_nanos();
        let lr = state.lr as u32;
        RECORDS.with(|records| records.borrow_mut().push(Record { nanos, pc, registers, lr }));
    }

    /// The records this host thread noted since the last call
    pub fn take_traces() -> Vec<Record> {
        RECORDS.with(|records| std::mem::take(&mut *records.borrow_mut()))
    }
}

thread_local! {
    /// Guest stores ordered as other host threads see them (`set_ordered_stores`)
    static ORDERED_STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Orders guest stores on this host thread (code translated here from now on, and the
/// interpreter's stores): a barrier after each. For guest threads on several host threads:
/// titles release locks with plain stores that the console's in-order cores never reorder,
/// ARM does (Fable II's loader corrupted its lists 3 runs in 5 without it).
pub fn set_ordered_stores(on: bool) {
    ORDERED_STORES.with(|ordered| ordered.set(on));
}

/// Whether guest stores on this host thread are ordered (`set_ordered_stores`)
#[inline(always)]
pub fn ordered_stores() -> bool {
    ORDERED_STORES.with(|ordered| ordered.get())
}

/// Runs one instruction through its interpreter handler. Codes: next instruction, branched
/// (pc and retired set), exit (in the context; pc and retired set as the interpreter would).
/// Debugging (env `FREY_JIT_PROFILE=1`): how often each instruction word went through the
/// interpreter, to choose what to translate natively next.
static FALLBACK_PROFILE: std::sync::Mutex<Option<std::collections::HashMap<u32, u64>>> =
    std::sync::Mutex::new(None);

/// The interpreted instruction words with their counts (empty unless profiling).
pub fn fallback_profile() -> Vec<(u32, u64)> {
    let profile = FALLBACK_PROFILE.lock().unwrap_or_else(|poison| poison.into_inner());
    profile
        .as_ref()
        .map(|map| map.iter().map(|(&word, &count)| (word, count)).collect())
        .unwrap_or_default()
}

extern "C" fn fallback<M: Memory>(
    context: *mut Context<M>,
    handler: usize,
    word: u64,
    pc: u64,
    index: u64,
) -> u64 {
    // SAFETY: generated code passes the context `run` made and a handler address the
    // translator took from this interpreter's table for this memory type
    let context = unsafe { &mut *context };
    let handler: Handler<M> = unsafe { std::mem::transmute(handler) };
    let (state, memory) = unsafe { (&mut *context.state, &mut *context.memory) };
    let pc = pc as u32;
    if context.profile {
        let mut profile = FALLBACK_PROFILE.lock().unwrap_or_else(|poison| poison.into_inner());
        *profile.get_or_insert_with(Default::default).entry(word as u32).or_default() += 1;
    }
    if trace::traced(pc) {
        trace::note(pc, state);
    }
    memory.note_instruction(pc, state.lr as u32);
    let epoch = memory.code_epoch();
    let mode = interpreted_mode(state);
    let mut core = Core { state, memory, pc };
    let mut result = handler(&mut core, word as u32);
    let mode_changed = interpreted_mode(unsafe { &*context.state }) != mode;
    if unsafe { &*context.memory }.code_epoch() != epoch || mode_changed {
        context.stop_chaining = 1;
        // Generated code checks only the limit at block ends: this one stops it
        context.limit = 0;
        // The instruction changed code, or the mode blocks are translated for (MSR[SF] 0,
        // FPSCR[RN] round to nearest: `interpreted_mode`): the block ends after it, as a
        // branch to the next one would
        if let Ok(Flow::Next) = result {
            result = Ok(Flow::Branch(pc.wrapping_add(4)));
        }
    }
    let state = unsafe { &mut *context.state };
    match result {
        Ok(Flow::Next) => HELPER_NEXT,
        Ok(Flow::Branch(target)) => {
            state.pc = target;
            state.retired_instructions += index + 1;
            HELPER_BRANCHED
        }
        Err(exit) if exit.after_instruction() => {
            state.pc = pc.wrapping_add(4);
            state.retired_instructions += index + 1;
            context.exit = Some(exit);
            HELPER_EXIT
        }
        Err(exit) => {
            state.pc = pc;
            state.retired_instructions += index;
            context.exit = Some(exit);
            HELPER_EXIT
        }
    }
}

/// Records a failed access as the interpreter would: pc at the instruction, the ones before
/// it retired.
fn fail<M: Memory>(context: &mut Context<M>, fault: MemoryFault, pc: u64, index: u64) {
    // SAFETY: as in `fallback`
    let state = unsafe { &mut *context.state };
    state.pc = pc as u32;
    state.retired_instructions += index;
    context.exit = Some(Exit::MemoryFault(fault));
}

/// A read helper's result: the value and nonzero when the access failed (x0, x1).
#[repr(C)]
pub struct ReadResult {
    value: u64,
    failed: u64,
}

/// The slow path of a load of `bytes` (1, 2, 4, 8): the big-endian value, zero-extended.
extern "C" fn read_memory<M: Memory>(
    context: *mut Context<M>,
    address: u64,
    bytes: u64,
    pc: u64,
    index: u64,
) -> ReadResult {
    // SAFETY: as in `fallback`
    let context = unsafe { &mut *context };
    let memory = unsafe { &mut *context.memory };
    let address = address as u32;
    let value = match bytes {
        1 => memory.read_u8(address).map(u64::from),
        2 => memory.read_u16(address).map(u64::from),
        4 => memory.read_u32(address).map(u64::from),
        _ => memory.read_u64(address),
    };
    match value {
        Ok(value) => ReadResult { value, failed: 0 },
        Err(fault) => {
            fail(context, fault, pc, index);
            ReadResult {
                value: 0,
                failed: 1,
            }
        }
    }
}

/// The slow path of a store; nonzero when it failed.
extern "C" fn write_memory<M: Memory>(
    context: *mut Context<M>,
    address: u64,
    bytes: u64,
    value: u64,
    pc: u64,
    index: u64,
) -> u64 {
    // SAFETY: as in `fallback`
    let context = unsafe { &mut *context };
    let memory = unsafe { &mut *context.memory };
    let address = address as u32;
    let epoch = memory.code_epoch();
    // The store's own address for the write watch (no link register here)
    memory.note_instruction(pc as u32, 0);
    let written = match bytes {
        1 => memory.write_u8(address, value as u8),
        2 => memory.write_u16(address, value as u16),
        4 => memory.write_u32(address, value as u32),
        _ => memory.write_u64(address, value),
    };
    let code_changed = memory.code_epoch() != epoch;
    if code_changed {
        context.stop_chaining = 1;
        // Generated code checks only the limit at block ends: this one stops it
        context.limit = 0;
    }
    match written {
        // The generated code leaves the block after this store (`Slow::Access`)
        Ok(()) if code_changed => 2,
        Ok(()) => 0,
        Err(fault) => {
            fail(context, fault, pc, index);
            1
        }
    }
}

type BlockFunction<M> = unsafe extern "C" fn(*mut ThreadState, *mut Context<M>) -> u64;

/// Counters for reports.
#[derive(Clone, Copy, Debug, Default)]
pub struct JitStatistics {
    pub blocks: u64,
    pub guest_instructions: u64,
    pub code_bytes: u64,
    /// Blocks dropped because guest code changed (or the code memory filled)
    pub flushes: u64,
    /// Host instructions on blocks' main paths, in memory access fast paths, and the accesses
    pub main_words: u64,
    pub memory_words: u64,
    pub memory_accesses: u64,
    /// Fastmem accesses patched to branch to their slow paths (`FaultSites`)
    pub hot_accesses: u64,
}

pub struct Jit<M: Memory> {
    interpreter: Interpreter<M>,
    /// None: interpreter only (other hosts, `FREY_INTERPRETER=1`, no executable memory)
    code: Option<ExecMemory>,
    /// Block entries by guest page and slot
    blocks: Box<[Option<Box<[Option<BlockFunction<M>>; SLOTS]>>]>,
    filled: Vec<u32>,
    /// Direct-mapped cache in front of `blocks`, also read by generated code to chain
    lookup: Box<[Lookup<M>]>,
    epoch: u64,
    statistics: JitStatistics,
    profile: bool,
    /// Fastmem accesses of the generated code and their slow paths (the fault handler's)
    fault_sites: Box<crate::fastmem::FaultSites>,
    /// Debugging (env `FREY_JIT_MAP=<file>`): a line per compiled block, "host address,
    /// bytes, guest pc, offset in <file>.code" in hex, and "flush" when the code memory was
    /// reused; the block's instructions go to <file>.code. Host profiler samples of generated
    /// code map back to guest code (and to the host instruction) through it
    map: Option<BlockMap>,
}

/// `Jit::map`: the map file, the code file and how much code it holds
struct BlockMap {
    lines: std::fs::File,
    code: std::fs::File,
    code_bytes: u64,
}

impl BlockMap {
    fn create(path: &str) -> Option<Self> {
        Some(Self {
            lines: std::fs::File::create(path).ok()?,
            code: std::fs::File::create(format!("{path}.code")).ok()?,
            code_bytes: 0,
        })
    }

    fn block(&mut self, entry: usize, pc: u32, code: &[u32]) {
        use std::io::Write;
        let bytes: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
        let line = format!(
            "{entry:x} {:x} {pc:08x} {:x}\n",
            bytes.len(),
            self.code_bytes
        );
        let _ = self.lines.write_all(line.as_bytes());
        let _ = self.code.write_all(&bytes);
        self.code_bytes += bytes.len() as u64;
    }

    fn flush(&mut self) {
        let _ = std::io::Write::write_all(&mut self.lines, b"flush\n");
    }
}

impl<M: Memory> Default for Jit<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Memory> Jit<M> {
    pub fn new() -> Self {
        let forced_off = std::env::var("FREY_INTERPRETER").is_ok_and(|value| value == "1");
        let code = (cfg!(target_arch = "aarch64") && !forced_off)
            .then(ExecMemory::new)
            .flatten();
        Self {
            interpreter: Interpreter::new(),
            code,
            blocks: (0..PAGE_COUNT).map(|_| None).collect(),
            filled: Vec::new(),
            lookup: vec![
                Lookup {
                    pc: EMPTY_PC,
                    entry: None
                };
                LOOKUP_ENTRIES
            ]
            .into_boxed_slice(),
            epoch: 0,
            statistics: JitStatistics::default(),
            fault_sites: Default::default(),
            profile: std::env::var("FREY_JIT_PROFILE").is_ok_and(|value| value == "1"),
            map: std::env::var("FREY_JIT_MAP")
                .ok()
                .and_then(|path| BlockMap::create(&path)),
        }
    }

    /// The interpreter alone, whatever the host (tests, comparisons).
    pub fn interpreter_only() -> Self {
        let mut jit = Self::new();
        jit.code = None;
        jit
    }

    pub fn enabled(&self) -> bool {
        self.code.is_some()
    }

    pub fn interpreter(&self) -> &Interpreter<M> {
        &self.interpreter
    }

    pub fn statistics(&self) -> JitStatistics {
        self.statistics
    }

    /// Fastmem accesses that keep faulting branch to their slow paths from now on
    fn patch_hot_accesses(&mut self) {
        let Some(code) = &mut self.code else { return };
        for (access, resume) in self.fault_sites.take_hot() {
            let offset = (resume as isize - access as isize) / arm64::INSTRUCTION_BYTES as isize;
            code.patch_instruction(access as *const u8, arm64::b(offset as i32));
            self.statistics.hot_accesses += 1;
        }
    }

    fn flush(&mut self) {
        for page in self.filled.drain(..) {
            self.blocks[page as usize] = None;
        }
        if let Some(code) = &mut self.code {
            code.clear();
        }
        self.fault_sites.clear();
        self.lookup.fill(Lookup {
            pc: EMPTY_PC,
            entry: None,
        });
        self.statistics.flushes += 1;
        if let Some(map) = &mut self.map {
            map.flush();
        }
    }

    fn lookup(&mut self, pc: u32) -> Option<BlockFunction<M>> {
        let cached = self.lookup[lookup_slot(pc)];
        if cached.pc == pc as u64 {
            return cached.entry;
        }
        let page = self.blocks[(pc >> PAGE_SHIFT) as usize].as_deref()?;
        let entry = page[(pc >> 2) as usize & (SLOTS - 1)]?;
        self.lookup[lookup_slot(pc)] = Lookup {
            pc: pc as u64,
            entry: Some(entry),
        };
        Some(entry)
    }

    fn insert(&mut self, pc: u32, entry: BlockFunction<M>) {
        let index = (pc >> PAGE_SHIFT) as usize;
        let page = self.blocks[index].get_or_insert_with(|| {
            self.filled.push(index as u32);
            Box::new([None; SLOTS])
        });
        page[(pc >> 2) as usize & (SLOTS - 1)] = Some(entry);
        self.lookup[lookup_slot(pc)] = Lookup {
            pc: pc as u64,
            entry: Some(entry),
        };
    }

    fn compile(
        &mut self,
        pc: u32,
        memory: &mut M,
        fast: bool,
        fastmem: bool,
    ) -> Option<BlockFunction<M>> {
        if let Some((low, high)) = jit_range() {
            if pc < low || pc >= high {
                return None;
            }
        }
        let helpers = translate::Helpers {
            fallback: fallback::<M> as *const () as usize as u64,
            read: read_memory::<M> as *const () as usize as u64,
            write: write_memory::<M> as *const () as usize as u64,
        };
        // A translation links straight to blocks compiled before; when the arena is full it is
        // cleared, those links point into code about to be overwritten, so the block is
        // translated again with no blocks to link to (the old links ran whatever was appended
        // there next)
        let mut translation = None;
        for _ in 0..2 {
            let interpreter = &self.interpreter;
            let blocks = &self.blocks;
            let linked = |target: u32| -> Option<u64> {
                let page = blocks[(target >> PAGE_SHIFT) as usize].as_deref()?;
                page[(target >> 2) as usize & (SLOTS - 1)].map(|entry| entry as usize as u64)
            };
            let attempt = translate::translate(
                pc,
                |address| memory.read_u32(address).ok(),
                |word| {
                    let (mnemonic, handler) = interpreter.lookup(word)?;
                    Some(translate::Decoded {
                        mnemonic,
                        handler: handler as *const () as usize as u64,
                    })
                },
                helpers,
                fast,
                fastmem,
                &linked,
            )?;
            let bytes = attempt.code.len() * arm64::INSTRUCTION_BYTES;
            if self.code.as_ref()?.remaining() >= bytes {
                translation = Some(attempt);
                break;
            }
            self.flush();
        }
        let translation = translation?;
        let bytes = translation.code.len() * arm64::INSTRUCTION_BYTES;
        // The block stays inside its page: one mark covers it
        memory.watch_code(pc);
        let entry = self.code.as_mut()?.append(&translation.code)?;
        for &(access, resume) in &translation.fault_sites {
            let at = |index: usize| entry as usize + index * arm64::INSTRUCTION_BYTES;
            self.fault_sites.add(at(access), at(resume));
        }
        if let Some(map) = &mut self.map {
            map.block(entry as usize, pc, &translation.code);
        }
        self.statistics.blocks += 1;
        self.statistics.guest_instructions += translation.instructions as u64;
        self.statistics.code_bytes += bytes as u64;
        self.statistics.main_words += translation.main_words as u64;
        self.statistics.memory_words += translation.memory_words as u64;
        self.statistics.memory_accesses += translation.memory_accesses as u64;
        // SAFETY: the translator emitted a function with the BlockFunction signature
        let entry: BlockFunction<M> = unsafe { std::mem::transmute(entry) };
        self.insert(pc, entry);
        Some(entry)
    }

    /// Runs up to `budget` instructions (a block may finish past it); returns how many retired
    /// and the exit, if any — as [`Interpreter::run`].
    pub fn run(
        &mut self,
        state: &mut ThreadState,
        memory: &mut M,
        budget: u64,
    ) -> (u64, Option<Exit>) {
        crate::state::note_running_thread(state);
        if self.code.is_none() || interpreted_mode(state) {
            return self.interpreter.run(state, memory, budget);
        }
        let tables = memory.fast_tables();
        let fast = tables.is_some();
        let tables = tables.unwrap_or(FastTables {
            pages: std::ptr::null(),
            physical: std::ptr::null_mut(),
            code_pages: std::ptr::null(),
            fastmem: std::ptr::null_mut(),
        });
        let fastmem = !tables.fastmem.is_null();
        if fastmem {
            crate::fastmem::set_active_sites(&*self.fault_sites);
        }
        let start = state.retired_instructions;
        loop {
            let steps = state.retired_instructions - start;
            if steps >= budget {
                return (steps, None);
            }
            // Blocks are 32-bit, round-to-nearest code: an instruction that left that mode
            // ended its block (`fallback`), the rest of the budget is the interpreter's
            if interpreted_mode(state) {
                let (_, exit) = self.interpreter.run(state, memory, budget - steps);
                return (state.retired_instructions - start, exit);
            }
            let epoch = memory.code_epoch();
            if epoch != self.epoch {
                self.flush();
                self.epoch = epoch;
            }
            let pc = state.pc;
            let entry = match self.lookup(pc) {
                Some(entry) => entry,
                None => match self.compile(pc, memory, fast, fastmem) {
                    Some(entry) => {
                        // Compiling marked a code page: maybe a new epoch, the block stays
                        self.epoch = memory.code_epoch();
                        entry
                    }
                    None => {
                        // Not translatable (undefined, unimplemented, unreadable): the
                        // interpreter runs it and reports
                        let (ran, exit) = self.interpreter.run(state, memory, 1);
                        if exit.is_some() {
                            return (state.retired_instructions - start, exit);
                        }
                        let _ = ran;
                        continue;
                    }
                },
            };
            let state_pointer: *mut ThreadState = state;
            let mut context = Context {
                pages: tables.pages,
                physical: tables.physical,
                code_pages: tables.code_pages,
                lookup: self.lookup.as_ptr(),
                limit: start.saturating_add(budget),
                stop_chaining: 0,
                scratch: [0; 2],
                fastmem: tables.fastmem,
                state: state_pointer,
                memory,
                exit: None,
                profile: self.profile,
            };
            // SAFETY: the block was generated for this state layout and memory type; the
            // context outlives the call and nothing else touches the state or memory meanwhile
            let result = unsafe { entry(state_pointer, &mut context) };
            if fastmem && self.fault_sites.has_hot() {
                self.patch_hot_accesses();
            }
            if result != 0 {
                return (state.retired_instructions - start, context.exit.take());
            }
        }
    }
}

/// Whether `state` is in a mode generated code does not handle: 64-bit (MSR[SF]) or a
/// rounding mode other than to nearest (FPSCR[RN]; the interpreter rounds arithmetic so)
fn interpreted_mode(state: &ThreadState) -> bool {
    const RN_MASK: u32 = 3;
    state.sixty_four_bit() || state.fpscr & RN_MASK != 0
}

/// Debugging (env `FREY_JIT_RANGE=<hex low>-<hex high>`): only blocks starting in that range
/// are translated, the rest is interpreted — bisects a JIT/interpreter divergence by address
fn jit_range() -> Option<(u32, u32)> {
    static RANGE: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
    *RANGE.get_or_init(|| {
        let text = std::env::var("FREY_JIT_RANGE").ok()?;
        let (low, high) = text.split_once('-')?;
        Some((u32::from_str_radix(low, 16).ok()?, u32::from_str_radix(high, 16).ok()?))
    })
}
