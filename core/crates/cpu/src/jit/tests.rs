// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Differential tests: every natively translated instruction against the interpreter, on
//! random register values and on addresses at page edges, in unmapped pages and in pages
//! holding code — the whole thread state and the data memory must match.

use super::Jit;
use crate::interpreter::{Exit, Interpreter};
use crate::memory::{FastTables, Memory, MemoryFault};
use crate::state::{ThreadState, Xer};

const PAGE: u32 = 0x1000;
/// Mapped guest range [0, MAPPED): code at CODE, data at DATA; everything above faults
const MAPPED: u32 = 0x4_0000;
const CODE: u32 = 0x1000;
const DATA: u32 = 0x2_0000;
/// Mapped pages sit at shuffled physical pages, so a translation bug shows
const PHYSICAL_PAGES: usize = 0x80;
const SC: u32 = 0x4400_0002;

/// Physical bytes: owned, or the fastmem object's own mapping
enum Bytes {
    Owned(Vec<u8>),
    Shared(*mut u8),
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            // SAFETY: the object's mapping of PHYSICAL_PAGES pages, alive with the memory
            Self::Shared(bytes) => unsafe {
                std::slice::from_raw_parts(*bytes, PHYSICAL_PAGES << 12)
            },
        }
    }
}

impl std::ops::DerefMut for Bytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Owned(bytes) => bytes,
            // SAFETY: as in deref
            Self::Shared(bytes) => unsafe {
                std::slice::from_raw_parts_mut(*bytes, PHYSICAL_PAGES << 12)
            },
        }
    }
}

/// Guest memory with a page table the JIT reads directly, like the system's. Fast memories
/// go through fastmem where the host has it (code pages read-only in it, as the system does).
struct PagedMemory {
    pages: Vec<u32>,
    physical: Bytes,
    code_pages: Vec<u8>,
    epoch: u64,
    fast: bool,
    fastmem: Option<crate::fastmem::Fastmem>,
}

impl PagedMemory {
    fn new(fast: bool) -> Self {
        let mut pages = vec![0u32; 1 << 20];
        for page in 0..(MAPPED / PAGE) as usize {
            // Physical page = reversed order
            pages[page] = (PHYSICAL_PAGES - 1 - page) as u32 + 1;
        }
        // Every memory starts at its own code epoch: the JIT and interpreter reused across
        // cases must not take one case's cached code for another's
        static EPOCHS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let epoch = EPOCHS.fetch_add(1 << 32, std::sync::atomic::Ordering::Relaxed);
        let fastmem = fast
            .then(|| crate::fastmem::Fastmem::new(PHYSICAL_PAGES << 12))
            .flatten();
        let physical = match &fastmem {
            Some(fastmem) => {
                for page in 0..(MAPPED / PAGE) as usize {
                    let frame = (pages[page] - 1) as usize;
                    fastmem.map(page as u32 * PAGE, frame << 12, PAGE as usize, true);
                }
                Bytes::Shared(fastmem.physical())
            }
            None => Bytes::Owned(vec![0; PHYSICAL_PAGES << 12]),
        };
        Self {
            pages,
            physical,
            code_pages: vec![0; PHYSICAL_PAGES],
            epoch,
            fast,
            fastmem,
        }
    }

    /// Fastmem: write protection of the guest pages showing physical page `frame`
    fn protect_frame(&self, frame: usize, writable: bool) {
        if let Some(fastmem) = &self.fastmem {
            for page in 0..(MAPPED / PAGE) as usize {
                if self.pages[page] as usize == frame + 1 {
                    fastmem.protect(page as u32 * PAGE, PAGE as usize, writable);
                }
            }
        }
    }

    /// Copies bytes in page by page, bypassing code tracking (test setup).
    fn fill(&mut self, address: u32, bytes: &[u8]) {
        for (index, chunk) in bytes.chunks(PAGE as usize).enumerate() {
            let at = self.translate(address + index as u32 * PAGE, true).unwrap();
            self.physical[at..at + chunk.len()].copy_from_slice(chunk);
        }
    }

    fn translate(&self, address: u32, write: bool) -> Result<usize, MemoryFault> {
        match self.pages[(address >> 12) as usize] {
            0 => Err(MemoryFault { address, write }),
            entry => Ok((((entry - 1) as usize) << 12) | (address & 0xFFF) as usize),
        }
    }

    fn data(&self) -> Vec<u8> {
        (DATA..MAPPED)
            .map(|address| self.physical[self.translate(address, false).unwrap()])
            .collect()
    }
}

impl Memory for PagedMemory {
    fn read(&mut self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault> {
        for (index, byte) in buffer.iter_mut().enumerate() {
            *byte = self.physical[self.translate(address.wrapping_add(index as u32), false)?];
        }
        Ok(())
    }

    fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
        // Translate everything first: a fault leaves memory unchanged
        for index in 0..data.len() {
            self.translate(address.wrapping_add(index as u32), true)?;
        }
        for (index, byte) in data.iter().enumerate() {
            let at = self.translate(address.wrapping_add(index as u32), true)?;
            if self.code_pages[at >> 12] != 0 {
                self.epoch += 1;
                for frame in 0..PHYSICAL_PAGES {
                    if std::mem::take(&mut self.code_pages[frame]) != 0 {
                        self.protect_frame(frame, true);
                    }
                }
            }
            self.physical[at] = *byte;
        }
        Ok(())
    }

    fn watch_code(&mut self, address: u32) -> Result<(), MemoryFault> {
        let frame = self.translate(address, false)? >> 12;
        if std::mem::replace(&mut self.code_pages[frame], 1) == 0 {
            self.protect_frame(frame, false);
        }
        Ok(())
    }

    fn code_epoch(&self) -> u64 {
        self.epoch
    }

    fn fast_tables(&mut self) -> Option<FastTables> {
        self.fast.then(|| FastTables {
            pages: self.pages.as_ptr(),
            physical: self.physical.as_mut_ptr(),
            code_pages: self.code_pages.as_ptr(),
            fastmem: self
                .fastmem
                .as_ref()
                .map_or(std::ptr::null_mut(), |fastmem| fastmem.base()),
        })
    }
}

/// xorshift64*
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    /// Values that hit edges: zero, ±1, sign bits of both words, page edges, random.
    fn interesting(&mut self) -> u64 {
        const EDGES: [u64; 10] = [
            0,
            1,
            u64::MAX,
            0x7FFF_FFFF,
            0x8000_0000,
            0xFFFF_FFFF,
            0x1_0000_0000,
            0x8000_0000_0000_0000,
            0xFFFF_FFFF_8000_0000,
            0x0000_0001_FFFF_FFFF,
        ];
        match self.below(3) {
            0 => EDGES[self.below(EDGES.len() as u64) as usize],
            1 => self.next() as u32 as u64,
            _ => self.next(),
        }
    }

    /// A vector whose elements are often at saturation edges (any lane size).
    fn vector(&mut self) -> u128 {
        const HALVES: [u16; 6] = [0, 1, 0x7FFF, 0x8000, 0xFFFF, 0x00FF];
        let mut value = 0u128;
        for half in 0..8 {
            let lane = match self.below(3) {
                0 => HALVES[self.below(HALVES.len() as u64) as usize],
                _ => self.next() as u16,
            };
            value |= (lane as u128) << (16 * half);
        }
        value
    }

    /// An address register value: in the data area (often near a page end), unmapped, or
    /// in the code page.
    fn address(&mut self) -> u64 {
        match self.below(8) {
            0 => (MAPPED + self.below(0x100) as u32) as u64,
            1 => (CODE + 0x800) as u64,
            2 => (DATA + PAGE * self.below(8) as u32 - 8 + self.below(16) as u32) as u64,
            _ => (DATA + self.below((MAPPED - DATA - 0x200) as u64) as u32) as u64,
        }
    }
}

fn random_state(random: &mut Random) -> ThreadState {
    let mut state = ThreadState::default();
    for register in state.gpr.iter_mut() {
        *register = random.interesting();
    }
    state.cr = random.next() as u32;
    state.xer = Xer {
        so: random.below(2) == 1,
        ov: random.below(2) == 1,
        ca: random.below(2) == 1,
        byte_count: 0,
    };
    state.lr = (CODE + 0x200 + 4 * random.below(16) as u32) as u64 | random.below(4);
    state.ctr = match random.below(3) {
        0 => 1,
        1 => 0x1_0000_0001,
        _ => random.interesting(),
    };
    state.pc = CODE;
    for register in state.vr.iter_mut() {
        *register = random.vector();
    }
    // VSCR[NJ] (bit 16) either way: vector float flushes denormals only with it set
    state.vscr = (random.below(2) as u32) << 16;
    const FLOATS: [u64; 8] = [
        0,
        0x8000_0000_0000_0000,
        0x3FF0_0000_0000_0000,
        0x7FF0_0000_0000_0000,
        0x7FF8_0000_0000_0001,
        0x7FF0_0000_0000_0001,
        0x0000_0000_0000_0001,
        0x47EF_FFFF_E000_0000,
    ];
    for register in state.fpr.iter_mut() {
        *register = f64::from_bits(match random.below(3) {
            0 => FLOATS[random.below(FLOATS.len() as u64) as usize],
            1 => (random.next() as u32 as f32 as f64).to_bits(),
            _ => random.next(),
        });
    }
    state
}

fn assert_states_match(case: &str, jit: &ThreadState, interpreter: &ThreadState) {
    let fields = [
        (
            "gpr",
            format!("{:x?}", jit.gpr),
            format!("{:x?}", interpreter.gpr),
        ),
        (
            "cr",
            format!("{:08x}", jit.cr),
            format!("{:08x}", interpreter.cr),
        ),
        (
            "xer",
            format!("{:?}", jit.xer),
            format!("{:?}", interpreter.xer),
        ),
        (
            "lr",
            format!("{:x}", jit.lr),
            format!("{:x}", interpreter.lr),
        ),
        (
            "ctr",
            format!("{:x}", jit.ctr),
            format!("{:x}", interpreter.ctr),
        ),
        (
            "pc",
            format!("{:x}", jit.pc),
            format!("{:x}", interpreter.pc),
        ),
        (
            "retired",
            jit.retired_instructions.to_string(),
            interpreter.retired_instructions.to_string(),
        ),
        (
            "fpr",
            format!("{:x?}", jit.fpr.map(f64::to_bits)),
            format!("{:x?}", interpreter.fpr.map(f64::to_bits)),
        ),
        (
            "vr",
            format!("{:032x?}", jit.vr),
            format!("{:032x?}", interpreter.vr),
        ),
        (
            "vscr",
            format!("{:x}", jit.vscr),
            format!("{:x}", interpreter.vscr),
        ),
        (
            "fpscr",
            format!("{:x}", jit.fpscr),
            format!("{:x}", interpreter.fpscr),
        ),
        (
            // The generation is a process-wide counter: compared by what it reserves
            "reservation",
            format!(
                "{:x} {} {:x}",
                jit.reservation.address, jit.reservation.size, jit.reservation.value
            ),
            format!(
                "{:x} {} {:x}",
                interpreter.reservation.address,
                interpreter.reservation.size,
                interpreter.reservation.value
            ),
        ),
    ];
    for (name, ours, theirs) in fields {
        assert_eq!(ours, theirs, "{case}: {name} differs (jit vs interpreter)");
    }
}

/// Runs `program` at CODE (with `sc` at the targets branches may take) through both and
/// compares state, exit and data memory.
struct Pair {
    jit: Jit<PagedMemory>,
    interpreter: Interpreter<PagedMemory>,
}

impl Pair {
    /// None on hosts without the JIT
    fn new() -> Option<Self> {
        let jit = Jit::new();
        jit.enabled().then(|| Self {
            jit,
            interpreter: Interpreter::new(),
        })
    }
}

fn compare(pair: &mut Pair, program: &[u32], state: ThreadState, seed: u64, fast: bool) {
    compare_budget(pair, program, state, seed, fast, 100)
}

fn compare_budget(
    pair: &mut Pair,
    program: &[u32],
    state: ThreadState,
    seed: u64,
    fast: bool,
    budget: u64,
) {
    let mut memories = [PagedMemory::new(fast), PagedMemory::new(fast)];
    let mut fill = Random(seed ^ 0xDA7A);
    let data: Vec<u8> = (DATA..MAPPED).map(|_| fill.next() as u8).collect();
    // sc everywhere in the code page, then the program
    let mut code: Vec<u32> = vec![SC; (PAGE / 4) as usize];
    code[..program.len()].copy_from_slice(program);
    let code: Vec<u8> = code.iter().flat_map(|word| word.to_be_bytes()).collect();
    for memory in &mut memories {
        memory.fill(CODE, &code);
        memory.fill(DATA, &data);
    }
    let [mut jit_memory, mut interpreter_memory] = memories;
    let mut jit_state = state.clone();
    let mut interpreter_state = state;
    let (jit, interpreter) = (&mut pair.jit, &mut pair.interpreter);
    let (jit_steps, jit_exit) = jit.run(&mut jit_state, &mut jit_memory, budget);
    let (steps, exit) = interpreter.run(&mut interpreter_state, &mut interpreter_memory, budget);
    let case = format!("program {:08x?} seed {seed:x} fast {fast}", program);
    assert_eq!(jit_exit, exit, "{case}: exit differs");
    assert_eq!(jit_steps, steps, "{case}: steps differ");
    assert_states_match(&case, &jit_state, &interpreter_state);
    assert!(
        jit_memory.data() == interpreter_memory.data(),
        "{case}: data memory differs"
    );
    // Every case ends: in sc, a fault, or code that is not code (a branch out of the page)
    assert!(exit.is_some(), "{case}: no exit within the budget");
}

/// The JIT run in pieces of `budget` (stopped at block boundaries and loop heads, then
/// resumed) until it ends, against the interpreter run at once: same end state and exit
fn compare_budget_open(
    pair: &mut Pair,
    program: &[u32],
    state: ThreadState,
    seed: u64,
    fast: bool,
    budget: u64,
) {
    let mut memories = [PagedMemory::new(fast), PagedMemory::new(fast)];
    let mut fill = Random(seed ^ 0xDA7A);
    let data: Vec<u8> = (DATA..MAPPED).map(|_| fill.next() as u8).collect();
    let mut code: Vec<u32> = vec![SC; (PAGE / 4) as usize];
    code[..program.len()].copy_from_slice(program);
    let code: Vec<u8> = code.iter().flat_map(|word| word.to_be_bytes()).collect();
    for memory in &mut memories {
        memory.fill(CODE, &code);
        memory.fill(DATA, &data);
    }
    let [mut jit_memory, mut interpreter_memory] = memories;
    let mut jit_state = state.clone();
    let mut interpreter_state = state;
    let (jit, interpreter) = (&mut pair.jit, &mut pair.interpreter);
    let (mut jit_steps, mut jit_exit) = (0, None);
    for _ in 0..1_000_000 {
        let (steps, exit) = jit.run(&mut jit_state, &mut jit_memory, budget);
        jit_steps += steps;
        jit_exit = exit;
        if jit_exit.is_some() {
            break;
        }
    }
    let (steps, exit) =
        interpreter.run(&mut interpreter_state, &mut interpreter_memory, 10_000_000);
    let case = format!("program {:08x?} seed {seed:x} budget {budget}", program);
    assert_eq!(jit_exit, exit, "{case}: exit differs");
    assert_eq!(jit_steps, steps, "{case}: steps differ");
    assert_states_match(&case, &jit_state, &interpreter_state);
}

// PowerPC encodings (Book I); every one is checked against the decoder before use

fn d_form(op: u32, rt: u32, ra: u32, imm: u32) -> u32 {
    (op << 26) | (rt << 21) | (ra << 16) | (imm & 0xFFFF)
}

fn x_form(rt: u32, ra: u32, rb: u32, xo: u32, rc: bool) -> u32 {
    (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1) | rc as u32
}

fn spr_field(spr: u32) -> u32 {
    ((spr & 0x1F) << 5 | spr >> 5) << 11
}

/// A random instance of `mnemonic`.
fn instance(mnemonic: &str, random: &mut Random) -> u32 {
    let mut register = || random.below(32) as u32;
    let (rt, ra, rb) = (register(), register(), register());
    let imm = random.next() as u32 & 0xFFFF;
    let rc = random.below(2) == 1;
    // Address bases: never r0 for loads/stores with update (invalid forms)
    let base = 1 + random.below(31) as u32;
    let small = (random.below(64) as u32).wrapping_sub(32) & 0xFFFF;
    let ds = small & !3;
    match mnemonic {
        "addi" => d_form(14, rt, ra, imm),
        "addis" => d_form(15, rt, ra, imm),
        "ori" => d_form(24, rt, ra, imm),
        "oris" => d_form(25, rt, ra, imm),
        "xori" => d_form(26, rt, ra, imm),
        "xoris" => d_form(27, rt, ra, imm),
        "andi." => d_form(28, rt, ra, imm),
        "andis." => d_form(29, rt, ra, imm),
        "cmpi" => d_form(11, (random.below(8) as u32) << 2, ra, imm),
        "cmpli" => d_form(10, (random.below(8) as u32) << 2, ra, imm),
        "cmp" => x_form((random.below(8) as u32) << 2, ra, rb, 0, false),
        "cmpl" => x_form((random.below(8) as u32) << 2, ra, rb, 32, false),
        "mfmsr" => x_form(rt, 0, 0, 83, false),
        // L = 1: EE and RI only
        "mtmsrd" => x_form(rt, 0, 0, 178, false) | (1 << 16),
        "mftb" => (31 << 26) | (rt << 21) | spr_field(268 + random.below(2) as u32) | (371 << 1),
        "mulld" => x_form(rt, ra, rb, 233, false),
        "divdu" => x_form(rt, ra, rb, 457, false),
        "or" => x_form(rt, ra, rb, 444, rc),
        "and" => x_form(rt, ra, rb, 28, rc),
        "xor" => x_form(rt, ra, rb, 316, rc),
        "nor" => x_form(rt, ra, rb, 124, rc),
        "andc" => x_form(rt, ra, rb, 60, rc),
        "orc" => x_form(rt, ra, rb, 412, rc),
        "add" => x_form(rt, ra, rb, 266, rc),
        "subf" => x_form(rt, ra, rb, 40, rc),
        "neg" => x_form(rt, ra, 0, 104, rc),
        "mullw" => x_form(rt, ra, rb, 235, rc),
        "extsb" => x_form(rt, ra, 0, 954, rc),
        "extsh" => x_form(rt, ra, 0, 922, rc),
        "extsw" => x_form(rt, ra, 0, 986, rc),
        "rlwinm" => {
            (21 << 26)
                | (rt << 21)
                | (ra << 16)
                | ((random.below(32) as u32) << 11)
                | ((random.below(32) as u32) << 6)
                | ((random.below(32) as u32) << 1)
                | rc as u32
        }
        "mflr" => x_form(rt, 0, 0, 339, false) | spr_field(8),
        "mfctr" => x_form(rt, 0, 0, 339, false) | spr_field(9),
        "mtlr" => x_form(rt, 0, 0, 467, false) | spr_field(8),
        "mtctr" => x_form(rt, 0, 0, 467, false) | spr_field(9),
        "lbz" => d_form(34, rt, base, small),
        "lbzu" => d_form(35, (base + 1) % 32, base, small),
        "lhz" => d_form(40, rt, base, small),
        "lha" => d_form(42, rt, base, small),
        "lwz" => d_form(32, rt, base, small),
        "lwzu" => d_form(33, (base + 1) % 32, base, small),
        "ld" => d_form(58, rt, base, ds),
        "ldu" => d_form(58, (base + 1) % 32, base, ds | 1),
        "lwa" => d_form(58, rt, base, ds | 2),
        "stb" => d_form(38, rt, base, small),
        "stbu" => d_form(39, rt, base, small),
        "sth" => d_form(44, rt, base, small),
        "stw" => d_form(36, rt, base, small),
        "stwu" => d_form(37, rt, base, small),
        "std" => d_form(62, rt, base, ds),
        "stdu" => d_form(62, rt, base, ds | 1),
        "lwzx" => x_form(rt, ra, base, 23, false),
        "lbzx" => x_form(rt, ra, base, 87, false),
        "lhzx" => x_form(rt, ra, base, 279, false),
        "lhax" => x_form(rt, ra, base, 343, false),
        "ldx" => x_form(rt, ra, base, 21, false),
        "lwzux" => x_form((base + 1) % 32, base, rb, 55, false),
        "stwx" => x_form(rt, ra, base, 151, false),
        "stbx" => x_form(rt, ra, base, 215, false),
        "sthx" => x_form(rt, ra, base, 407, false),
        "stdx" => x_form(rt, ra, base, 149, false),
        "stwux" => x_form(rt, base, rb, 183, false),
        "lhbrx" => x_form(rt, ra, base, 790, false),
        "lwbrx" => x_form(rt, ra, base, 534, false),
        "sthbrx" => x_form(rt, ra, base, 918, false),
        "stwbrx" => x_form(rt, ra, base, 662, false),
        "mfcr" => 31 << 26 | rt << 21 | 19 << 1,
        "mtcrf" => 31 << 26 | rt << 21 | (imm & 0xFF) << 12 | 144 << 1,
        "mtocrf" => 31 << 26 | rt << 21 | 1 << 20 | (0x80 >> (imm % 8)) << 12 | 144 << 1,
        _ => unreachable!("{mnemonic}"),
    }
}

/// The mnemonic the table names for an assembler name (mflr is mfspr, ...).
fn table_name(mnemonic: &str) -> &str {
    match mnemonic {
        "mflr" | "mfctr" => "mfspr",
        "mtlr" | "mtctr" => "mtspr",
        name => name,
    }
}

const NATIVE: &[&str] = &[
    "addi", "addis", "ori", "oris", "xori", "xoris", "andi.", "andis.", "cmpi", "cmpli", "cmp",
    "cmpl", "or", "and", "xor", "nor", "andc", "orc", "add", "subf", "neg", "mullw", "extsb",
    "extsh", "extsw", "rlwinm", "mflr", "mfctr", "mtlr", "mtctr", "lbz", "lbzu", "lhz", "lha",
    "lwz", "lwzu", "ld", "ldu", "lwa", "stb", "stbu", "sth", "stw", "stwu", "std", "stdu", "lwzx",
    "lbzx", "lhzx", "lhax", "ldx", "lwzux", "stwx", "stbx", "sthx", "stdx", "stwux", "lhbrx",
    "lwbrx", "sthbrx", "stwbrx", "mfcr", "mtcrf", "mtocrf", "mfmsr", "mtmsrd", "mftb", "mulld",
    "divdu",
];

/// Address registers get addresses: for memory instructions, every register might be one.
fn aim_registers(state: &mut ThreadState, random: &mut Random) {
    for register in 1..32 {
        if random.below(3) != 0 {
            state.gpr[register] = random.address();
        }
    }
}

#[test]
fn native_instructions_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x5EED_F00D);
    for mnemonic in NATIVE {
        for iteration in 0..200 {
            let word = instance(mnemonic, &mut random);
            let decoded = decoder.decode(word).map(|i| i.opcode.mnemonic);
            assert_eq!(
                decoded,
                Some(table_name(mnemonic)),
                "{mnemonic}: test encoding {word:08x}"
            );
            let mut state = random_state(&mut random);
            if access_like(mnemonic) {
                aim_registers(&mut state, &mut random);
            }
            let seed = random.next();
            compare(&mut pair, &[word], state.clone(), seed, iteration % 4 != 0);
            // In the middle of a block, after another instruction
            let first = instance("addi", &mut random);
            compare(&mut pair, &[first, word], state, seed, true);
        }
    }
}

fn access_like(mnemonic: &str) -> bool {
    mnemonic.starts_with('l') || mnemonic.starts_with("st") || mnemonic.starts_with("dcbz")
}

#[test]
fn branches_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xB4A7C4);
    for _ in 0..3000 {
        let bo = random.below(32) as u32;
        let bi = random.below(32) as u32;
        let lk = random.below(2) as u32;
        let displacement = (4 * (1 + random.below(60)) as u32) & 0xFFFC;
        let word = match random.below(4) {
            0 => (16 << 26) | (bo << 21) | (bi << 16) | displacement | lk,
            1 => (19 << 26) | (bo << 21) | (bi << 16) | (16 << 1) | lk,
            2 => (19 << 26) | ((bo | 0b00100) << 21) | (bi << 16) | (528 << 1) | lk,
            _ => (18 << 26) | (displacement << 2 & 0x03FF_FFFC) | lk,
        };
        let mut state = random_state(&mut random);
        state.ctr = match random.below(3) {
            0 => (CODE + 0x300 + 4 * random.below(8) as u32) as u64,
            1 => 1,
            _ => 0x1_0000_0001,
        };
        let seed = random.next();
        compare(&mut pair, &[word], state.clone(), seed, true);
        let first = instance("cmpi", &mut random);
        compare(&mut pair, &[first, word], state, seed, true);
    }
}

#[test]
fn fallbacks_and_blocks_of_many_instructions_match() {
    // Straight-line mixes with fallback instructions (rlwimi, srawi, mulhw, cntlzw) between
    let fallbacks = [
        0x5085_420E, // rlwimi r5,r4,8,8,7
        0x7C64_8670, // srawi r4,r3,16
        0x7C64_2896, // mulhw r3,r4,r5
        0x7C83_0034, // cntlzw r3,r4
    ];
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0x1D);
    for _ in 0..600 {
        let length = 2 + random.below(40) as usize;
        let program: Vec<u32> = (0..length)
            .map(|_| {
                if random.below(4) == 0 {
                    fallbacks[random.below(4) as usize]
                } else {
                    let name = NATIVE[random.below(NATIVE.len() as u64) as usize];
                    instance(name, &mut random)
                }
            })
            .collect();
        let mut state = random_state(&mut random);
        aim_registers(&mut state, &mut random);
        compare(&mut pair, &program, state, random.next(), true);
    }
}

#[test]
fn stores_into_code_change_the_epoch() {
    // stw r4,0x10(r3) with r3 = CODE: the store goes through Memory and invalidates
    let mut memory = PagedMemory::new(true);
    memory.write_u32(CODE, 0x9083_0010).unwrap();
    memory.write_u32(CODE + 4, SC).unwrap();
    let mut state = ThreadState {
        pc: CODE,
        ..ThreadState::default()
    };
    state.gpr[3] = CODE as u64;
    state.gpr[4] = 0x6000_0000;
    let mut jit = Jit::<PagedMemory>::new();
    if !jit.enabled() {
        return;
    }
    let epoch = memory.code_epoch();
    let faults = crate::fastmem::faults();
    jit.run(&mut state, &mut memory, 10);
    assert_ne!(memory.code_epoch(), epoch);
    assert_eq!(memory.read_u32(CODE + 0x10).unwrap(), 0x6000_0000);
    // With fastmem the code page is read-only: the store faulted into its slow path
    if memory.fastmem.is_some() {
        assert!(crate::fastmem::faults() > faults);
    }
}

/// Where the host has fastmem (4 KiB pages: Linux, Android) the tests run through it
#[test]
#[cfg(any(target_os = "linux", target_os = "android"))]
fn fastmem_is_available_on_four_kilobyte_hosts() {
    assert!(PagedMemory::new(true).fastmem.is_some());
}

#[test]
fn counted_yield_hints_use_up_the_budget_like_reported_ones() {
    use crate::state::YIELD_HINT_COST;
    const YIELD_HINT: u32 = 0x7FFF_FB78;
    // loop: addi r3,r3,1 ; or r31,r31,r31 ; b loop — a spin that never leaves
    let mut memory = PagedMemory::new(true);
    memory.write_u32(CODE, d_form(14, 3, 3, 1)).unwrap();
    memory.write_u32(CODE + 4, YIELD_HINT).unwrap();
    memory.write_u32(CODE + 8, 0x4BFF_FFF8).unwrap();
    let budget = 100 * (YIELD_HINT_COST + 3);
    // Reported: each hint ends the run; the caller charges it and goes on
    let mut reported = Jit::<PagedMemory>::new();
    if !reported.enabled() {
        return;
    }
    let mut state = ThreadState {
        pc: CODE,
        ..ThreadState::default()
    };
    let (mut steps, mut hints) = (0, 0);
    while steps < budget {
        let (ran, exit) = reported.run(&mut state, &mut memory, budget - steps);
        steps += ran;
        if exit == Some(crate::interpreter::Exit::Yield) {
            steps += YIELD_HINT_COST;
            hints += 1;
        }
    }
    // Counted: one run, the hints in the state
    let mut counted = Jit::<PagedMemory>::new();
    counted.count_yield_hints(true);
    let mut other = ThreadState {
        pc: CODE,
        ..ThreadState::default()
    };
    let (ran, exit) = counted.run(&mut other, &mut memory, budget);
    assert_eq!(exit, None);
    assert!(other.yield_hints > 0 && other.gpr[3] > 0);
    // The run ends at a block end, within one block of the budget the reported way used
    let used = ran + other.yield_hints * YIELD_HINT_COST;
    assert!(
        used >= budget && used < budget + 2 * (YIELD_HINT_COST + 3),
        "used {used} of {budget}"
    );
    assert!(
        other.yield_hints.abs_diff(hints) <= 2,
        "{} counted, {hints} reported",
        other.yield_hints
    );
    assert_eq!(other.gpr[3], other.yield_hints, "one addi a hint");
    assert_eq!(other.gpr[31], 0, "the hint changes no register");
}

#[test]
fn loops_inside_one_block_match_the_interpreter() {
    // A loop whose branch back targets an instruction of its own block runs inside it
    // (`translate::loop_heads`): results, steps and the stop at the budget as the interpreter
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0x100B);
    // head: addi r3,r3,1 ; addi r6,r6,3 ; cmpw? no: bdnz head (after one or two prefix ones)
    let addi = |rt: u32, imm: u32| d_form(14, rt, rt, imm);
    let bdnz =
        |back: u32| (16 << 26) | (0b10000 << 21) | (back.wrapping_neg().wrapping_mul(4) & 0xFFFC);
    for prefix in [0usize, 1, 2] {
        for iterations in [1u64, 2, 7, 1000] {
            for budget in [3u64, 10, 37, 1_000_000] {
                let mut program: Vec<u32> = (0..prefix).map(|i| addi(7 + i as u32, 1)).collect();
                program.push(addi(3, 1));
                program.push(addi(6, 3));
                program.push(bdnz(2));
                let mut state = random_state(&mut random);
                state.ctr = iterations;
                let seed = random.next();
                compare_budget_open(&mut pair, &program, state, seed, true, budget);
            }
        }
    }
}

#[test]
fn loops_with_bound_registers_match_the_interpreter() {
    // Loop bodies of random integer instructions over many registers (more than the cache
    // holds): registers bound at the loop head (`translate::LoopHead::bound`) must come out
    // as the interpreter has them at every stop, the budget's included
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xB0C4);
    let body_kinds = [
        "addi", "addis", "ori", "xori", "andi.", "cmpi", "cmpli", "cmp", "cmpl", "or", "and",
        "xor", "nor", "andc", "add", "subf", "neg", "mullw", "extsb", "extsh", "extsw", "rlwinm",
        "mfcr", "mtcrf", "mulld", "divdu",
    ];
    let bdnz =
        |back: u32| (16 << 26) | (0b10000 << 21) | (back.wrapping_neg().wrapping_mul(4) & 0xFFFC);
    for round in 0..1200 {
        let prefix = random.below(3) as usize;
        let body = 2 + random.below(14) as usize;
        // r20 counts the condition loops down: the body leaves it alone
        let mut program: Vec<u32> = Vec::new();
        while program.len() < prefix + body {
            let word = instance(
                body_kinds[random.below(body_kinds.len() as u64) as usize],
                &mut random,
            );
            if (word >> 21) & 31 != 20 && (word >> 16) & 31 != 20 {
                program.push(word);
            }
        }
        let counted = random.below(2) == 0;
        if counted {
            // addic. r20,r20,-1 ; bgt head (a CR bit alone decides)
            program.push(d_form(13, 20, 20, 0xFFFF));
            program.push(bdnz(body as u32 + 1) & !(0x3FF << 16) | (0b01100 << 21) | (1 << 16));
        } else {
            // bdnz or bdnzt / bdnzf on any bit
            let bo = [0b10000u32, 0b01000, 0b00000][random.below(3) as usize];
            let bi = random.below(32) as u32;
            program.push(bdnz(body as u32) & !(0x3FF << 16) | (bo << 21) | (bi << 16));
        }
        let mut state = random_state(&mut random);
        state.gpr[20] = 1 + random.below(400);
        state.ctr = [1u64, 2, 5, 300][round % 4];
        let budget = [7u64, 40, 5_000][round % 3];
        let seed = random.next();
        compare_budget_open(&mut pair, &program, state, seed, true, budget);
    }
}

#[test]
fn chained_loops_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xC4A1);
    // loop: addi r3,r3,1 ; [stw r4,0x100(r5)] ; bdnz loop ; sc
    let addi = d_form(14, 3, 3, 1);
    let bdnz =
        |back: u32| (16 << 26) | (0b10000 << 21) | (back.wrapping_neg().wrapping_mul(4) & 0xFFFC);
    for store in [false, true] {
        for iterations in [1u64, 2, 3, 1000, 5000] {
            let mut program = vec![addi];
            if store {
                // Into the code page (r5 = CODE): every store changes the code epoch
                program.push(d_form(36, 4, 5, 0x800));
            }
            program.push(bdnz(program.len() as u32));
            let mut state = random_state(&mut random);
            state.ctr = iterations;
            state.gpr[5] = CODE as u64;
            state.gpr[4] = SC as u64;
            let seed = random.next();
            compare_budget(&mut pair, &program, state, seed, true, 1_000_000);
        }
    }
}

#[test]
fn cached_gprs_stay_current_across_chained_blocks() {
    let Some(mut pair) = Pair::new() else { return };
    let program = [
        d_form(14, 1, 1, 4),
        d_form(14, 31, 31, 0xFFFF),
        (16 << 26) | (0b10000 << 21) | 0xFFF8, // bdnz back two instructions
    ];
    for fast in [false, true] {
        for iterations in [1, 2, 1000] {
            let mut state = ThreadState {
                pc: CODE,
                ctr: iterations,
                ..Default::default()
            };
            // Upper bits must survive native 64-bit GPR arithmetic and host-register copies.
            state.gpr[1] = 0xFEDC_BA98_7654_3210;
            state.gpr[31] = 0x0123_4567_89AB_CDEF;
            compare_budget(&mut pair, &program, state, 0xCACE, fast, 10_000);
        }
    }
}

#[test]
fn cached_gprs_reload_after_interpreter_handlers_change_them() {
    let Some(mut pair) = Pair::new() else { return };
    let program = [
        23 << 26 | 3 << 21 | 1 << 16 | 4 << 11 | 31 << 1, // rlwnm r1,r3,r4,0,31 (fallback)
        d_form(14, 5, 1, 7),
        23 << 26 | 3 << 21 | 31 << 16 | 4 << 11 | 31 << 1, // rlwnm r31,r3,r4,0,31 (fallback)
        d_form(14, 6, 31, 9),
        d_form(10, 0, 31, 0x1357), // cmplwi: low-word read from cached GPR31
    ];
    for fast in [false, true] {
        let mut state = ThreadState {
            pc: CODE,
            ..Default::default()
        };
        state.gpr[1] = 0x1234_5678_FFFF_FFFF;
        state.gpr[31] = 0xFFFF_FFFF_0123_4567;
        state.gpr[3] = u64::from(DATA);
        compare(&mut pair, &program, state, 0xFA11_BACC, fast);
    }
}

#[test]
fn cached_gprs_match_on_update_addressing_and_slow_memory_paths() {
    let Some(mut pair) = Pair::new() else { return };
    let program = [
        d_form(37, 3, 31, 4), // stwu r3,4(r31)
        d_form(37, 31, 1, 4), // stwu r31,4(r1)
        d_form(33, 31, 1, 4), // lwzu r31,4(r1)
        d_form(14, 5, 31, 1),
        d_form(14, 6, 1, 2),
    ];
    for fast in [false, true] {
        for fault in [false, true] {
            let mut state = ThreadState {
                pc: CODE,
                ..Default::default()
            };
            // Both first stores straddle pages. In the fault case the second crosses into
            // unmapped memory, so its base register must retain its value before the access.
            state.gpr[31] = u64::from(DATA + PAGE - 6);
            state.gpr[1] = u64::from(if fault {
                MAPPED - 6
            } else {
                DATA + 2 * PAGE - 6
            });
            state.gpr[3] = 0x8765_4321;
            compare(&mut pair, &program, state, 0x5100_ACCE, fast);
        }
    }
}

/// The natively translated vector instructions (`translate::vector`).
const VECTOR_NATIVE: &[&str] = &[
    "vaddubm",
    "vadduhm",
    "vadduwm",
    "vsububm",
    "vsubuhm",
    "vsubuwm",
    "vaddubs",
    "vadduhs",
    "vadduws",
    "vaddsbs",
    "vaddshs",
    "vaddsws",
    "vsububs",
    "vsubuhs",
    "vsubuws",
    "vsubsbs",
    "vsubshs",
    "vsubsws",
    "vmaxub",
    "vmaxuh",
    "vmaxuw",
    "vmaxsb",
    "vmaxsh",
    "vmaxsw",
    "vminub",
    "vminuh",
    "vminuw",
    "vminsb",
    "vminsh",
    "vminsw",
    "vavgub",
    "vavguh",
    "vavguw",
    "vavgsb",
    "vavgsh",
    "vavgsw",
    "vand",
    "vandc",
    "vor",
    "vxor",
    "vnor",
    "vand128",
    "vandc128",
    "vor128",
    "vxor128",
    "vnor128",
    "vslb",
    "vslh",
    "vslw",
    "vsrb",
    "vsrh",
    "vsrw",
    "vsrab",
    "vsrah",
    "vsraw",
    "vslw128",
    "vsrw128",
    "vsraw128",
    "vpkuhum",
    "vpkuwum",
    "vpkshss",
    "vpkswss",
    "vpkuhus",
    "vpkuwus",
    "vpkshus",
    "vpkswus",
    "vpkuhum128",
    "vpkuwum128",
    "vpkshss128",
    "vpkswss128",
    "vpkuhus128",
    "vpkuwus128",
    "vpkshus128",
    "vpkswus128",
    "vsel",
    "vsel128",
    "vperm",
    "vperm128",
    "vsldoi",
    "vsldoi128",
    "vmrghb",
    "vmrghh",
    "vmrghw",
    "vmrghw128",
    "vmrglb",
    "vmrglh",
    "vmrglw",
    "vmrglw128",
    "vupkhsb",
    "vupkhsb128",
    "vupklsb",
    "vupklsb128",
    "vupkhsh",
    "vupklsh",
    "vspltb",
    "vsplth",
    "vspltw",
    "vspltw128",
    "vspltisb",
    "vspltish",
    "vspltisw",
    "vspltisw128",
    "lvx",
    "lvxl",
    "lvx128",
    "lvxl128",
    "stvx",
    "stvxl",
    "stvx128",
    "stvxl128",
    "stvewx",
    "stvewx128",
    "vaddfp",
    "vsubfp",
    "vaddfp128",
    "vsubfp128",
    "vmulfp128",
    "vmaddfp",
    "vmaddfp128",
    "vmaddcfp128",
    "vcfsx",
    "vctsxs",
    "vcfpsxws128",
    "lvsl",
    "lvsr",
    "lvsl128",
    "vmaxfp",
    "vminfp",
    "vmaxfp128",
    "vminfp128",
    "vmsum3fp128",
    "vmsum4fp128",
    "vcfux",
    "vcmpeqfp",
    "vcmpgefp",
    "vcmpgtfp",
    "vcmpeqfp128",
    "vcmpgefp128",
    "vcmpgtfp128",
    "vcmpeqfp128.",
    "vcmpgefp128.",
    "vcmpgtfp128.",
    "lvsr128",
    "lvlx",
    "lvlxl",
    "lvrx",
    "lvrxl",
    "lvlx128",
    "lvlxl128",
    "lvrx128",
    "lvrxl128",
    "vcmpequb",
    "vcmpequh",
    "vcmpequw",
    "vcmpgtub",
    "vcmpgtuh",
    "vcmpgtuw",
    "vcmpgtsb",
    "vcmpgtsh",
    "vcmpgtsw",
    "vpermwi128",
    "vrlimi128",
    "stvlx",
    "stvlxl",
    "stvrx",
    "stvrxl",
    "stvlx128",
    "stvlxl128",
    "stvrx128",
    "stvrxl128",
];

/// Random words the decoder reads as `mnemonic` (any field values), found by search: the
/// encodings come from the instruction table itself.
fn vector_instances(
    decoder: &crate::isa::decode::Decoder,
    mnemonic: &str,
    random: &mut Random,
    count: usize,
) -> Vec<u32> {
    let primary = if mnemonic.ends_with("128") || mnemonic.starts_with('v') {
        None
    } else {
        // Found once by trying every primary opcode
        let mut primary = None;
        while primary.is_none() {
            let low = random.next() as u32 & 0x03FF_FFFF;
            primary = (0..64u32).find(|&op| {
                decoder.decode(op << 26 | low).map(|i| i.opcode.mnemonic) == Some(mnemonic)
            });
        }
        primary
    };
    let mut found = Vec::new();
    let mut tries = 0u64;
    while found.len() < count {
        tries += 1;
        assert!(tries < 50_000_000, "{mnemonic}: no encoding found");
        let low = random.next() as u32 & 0x03FF_FFFF;
        let words: Vec<u32> = match primary {
            Some(op) => vec![op << 26 | low],
            None => vec![4 << 26 | low, 5 << 26 | low, 6 << 26 | low],
        };
        for word in words {
            if decoder.decode(word).map(|i| i.opcode.mnemonic) == Some(mnemonic) {
                found.push(word);
            }
        }
    }
    found
}

#[test]
fn vector_instructions_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x7EC7_0125);
    for mnemonic in VECTOR_NATIVE {
        if std::env::var_os("FREY_TEST_TRACE").is_some() {
            eprintln!("vector test: {mnemonic}");
        }
        for (iteration, word) in vector_instances(&decoder, mnemonic, &mut random, 120)
            .into_iter()
            .enumerate()
        {
            let mut state = random_state(&mut random);
            if access_like(mnemonic) {
                // (RA|0) small, RB an address: mapped, unmapped, code page, page edges
                let (ra, rb) = (crate::isa::fields::ra(word), crate::isa::fields::rb(word));
                state.gpr[ra] = random.below(64);
                state.gpr[rb] = random.address();
            }
            let seed = random.next();
            compare(&mut pair, &[word], state.clone(), seed, iteration % 4 != 0);
            // In a block, after another vector instruction
            let first = vector_instances(&decoder, "vadduhm", &mut random, 1)[0];
            compare(&mut pair, &[first, word], state, seed, true);
        }
    }
}

#[test]
fn vector_accesses_keep_cached_registers() {
    // Eight GPRs written before a vector access fill every cache register (with fastmem
    // x3 and x5 too) and are read again after it: a scratch register of the access's code
    // that is also a cache register shows here (stvewx's index in T2 did, 2026-11-14)
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0xCAC4E);
    for mnemonic in VECTOR_NATIVE.iter().filter(|name| access_like(name)) {
        for word in vector_instances(&decoder, mnemonic, &mut random, 40) {
            let (ra, rb) = (crate::isa::fields::ra(word), crate::isa::fields::rb(word));
            let registers: Vec<u32> = (2..32)
                .filter(|&r| r != 31 && r as usize != ra && r as usize != rb)
                .take(8)
                .collect();
            let mut program: Vec<u32> = registers
                .iter()
                .map(|&r| d_form(14, r, r, 0x111 * r))
                .collect();
            program.push(word);
            program.extend(registers.iter().map(|&r| d_form(14, r, r, 1)));
            let mut state = random_state(&mut random);
            state.gpr[ra] = random.below(64);
            state.gpr[rb] = random.address();
            let seed = random.next();
            compare(&mut pair, &program, state, seed, true);
        }
    }
}

#[test]
fn float_stores_after_a_slow_store_keep_their_base() {
    // A vertex loop of a racing game (VMX128 float ops, element stores and stfs from one base
    // register, 84 bytes a vertex): a store that took the slow path (a page edge here, a
    // watched page in the game) must leave the base register for the stores after it.
    // 2026-12-07 the next stfs wrote at 00800000 + its displacement: the slow path remade the
    // VMX flush constants (FLT_MIN's bits) in the scratch register holding the base, after
    // reloading it (`reload_for_join`)
    let Some(mut pair) = Pair::new() else { return };
    const VERTEX_LOOP: [u32; 43] = [
        0x3963000C, 0x7F6903A6, 0x7F29CB78, 0x38E00010, 0x13C04C07, 0x394BFFF4, 0x38C00004,
        0x38A0001C, 0x38800020, 0x13A74C47, 0x38E00038, 0x17DEEAF5, 0x3860003C, 0x39290010,
        0x1BC0F2B5, 0x17DEF875, 0x1BA0F735, 0x1B81F735, 0x1B62F735, 0x1BC3F735, 0x13A05187,
        0x138A3187, 0xD3EBFFFC, 0xD00B0000, 0xD1AB0004, 0xD18B0008, 0xD16B000C, 0x136A2987,
        0x138A2187, 0xD3EB0018, 0xD00B001C, 0xD1AB0020, 0xD18B0024, 0xD16B0028, 0x136A3987,
        0x13CA1987, 0xD3EB0034, 0xD00B0038, 0xD1AB003C, 0xD18B0040, 0xD16B0044, 0x396B0054,
        0x4200FF64,
    ];
    const VERTICES: u64 = 3;
    const STEPS: u64 = 1000;
    let mut random = Random(0x5EED_F1A7);
    for fast in [false, true] {
        // Every byte offset of the vertices against the page edge, the stores of one vertex
        // spanning the bytes -16..72 of r3 + 12
        for offset in 0..256u32 {
            let mut state = random_state(&mut random);
            state.gpr[3] = (DATA + 2 * PAGE - 128 + offset) as u64;
            state.gpr[25] = (DATA + 0x100) as u64;
            state.gpr[27] = VERTICES;
            let seed = random.next();
            compare_budget(&mut pair, &VERTEX_LOOP, state, seed, fast, STEPS);
        }
    }
}

/// VMX float instructions: each makes the non-Java flush constants, kept for the rest of the
/// block and remade by every slow path that rejoins it (`reload_for_join`)
const VMX_FLOAT: &[&str] = &[
    "vaddfp",
    "vaddfp128",
    "vsubfp128",
    "vmaddfp128",
    "vmaxfp128",
];
/// Floating-point loads and stores (primary opcodes of lfs, lfd, stfs, stfd)
const FLOAT_ACCESS_OPCODES: [u32; 4] = [48, 50, 52, 54];
/// Fallback instructions: interpreter handlers called from a slow path (rlwimi, srawi,
/// mulhw, cntlzw)
const FALLBACKS: [u32; 4] = [0x5085_420E, 0x7C64_8670, 0x7C64_2896, 0x7C83_0034];

/// The effective address of a load or store `word` before its base register is added: the
/// displacement (D and DS forms) or the index register's value (X form, None: index is ra)
fn displacement(word: u32, state: &ThreadState) -> Option<u64> {
    let (primary, ra, rb) = (
        word >> 26,
        crate::isa::fields::ra(word),
        crate::isa::fields::rb(word),
    );
    match primary {
        31 => (ra != rb).then_some(state.gpr[rb]),
        58 | 62 => Some((word & 0xFFFC) as i16 as i64 as u64),
        _ => Some((word & 0xFFFF) as i16 as i64 as u64),
    }
}

#[test]
fn slow_paths_after_vmx_float_ops_keep_every_register() {
    // After a VMX float instruction every slow path that rejoins the block remakes the flush
    // constants in scratch registers: the guest registers the block holds in host registers
    // (an access's base, cached GPRs) must all survive it. 2026-12-07 the constants were made
    // after the registers were reloaded, and the store after a slow store wrote at
    // FLT_MIN's bits (0x00800000) + its displacement
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x5100_F1A7);
    let integer_accesses = NATIVE.iter().filter(|name| access_like(name));
    let mut accesses: Vec<(String, Box<dyn Fn(&mut Random) -> u32>)> = integer_accesses
        .map(|&name| {
            let make: Box<dyn Fn(&mut Random) -> u32> = Box::new(move |r| instance(name, r));
            (name.to_string(), make)
        })
        .collect();
    for opcode in FLOAT_ACCESS_OPCODES {
        let make: Box<dyn Fn(&mut Random) -> u32> = Box::new(move |r| {
            let small = (r.below(64) as u32).wrapping_sub(32) & 0xFFFF;
            d_form(opcode, r.below(32) as u32, 1 + r.below(31) as u32, small)
        });
        accesses.push((format!("float access {opcode}"), make));
    }
    for fallback in FALLBACKS {
        let make: Box<dyn Fn(&mut Random) -> u32> = Box::new(move |_| fallback);
        accesses.push((format!("fallback {fallback:08x}"), make));
    }
    for vmx in VMX_FLOAT {
        let vmx_words = vector_instances(&decoder, vmx, &mut random, 4);
        for (name, make) in &accesses {
            for (case, &vmx_word) in vmx_words.iter().enumerate() {
                let word = make(&mut random);
                let (ra, rb, rt) = (
                    crate::isa::fields::ra(word),
                    crate::isa::fields::rb(word),
                    crate::isa::fields::rt(word),
                );
                // Guest registers held in host registers across the access, read after it
                let held: Vec<u32> = (2..32)
                    .filter(|&r| r != 31 && ![ra, rb, rt].contains(&(r as usize)))
                    .take(6)
                    .collect();
                let mut program: Vec<u32> = vec![vmx_word];
                program.extend(held.iter().map(|&r| d_form(14, r, r, 0x111 * r)));
                // Twice from the same base: the second after the first's slow path
                program.extend([word, word]);
                program.extend(held.iter().map(|&r| d_form(14, r, r, 1)));
                let mut state = random_state(&mut random);
                aim_registers(&mut state, &mut random);
                // The access across a page edge (its slow path, then back into the block)
                if ra != 0 && !name.starts_with("fallback") {
                    if let Some(offset) = displacement(word, &state) {
                        let edge = (DATA + 2 * PAGE) as u64 - 1 - (case as u64 % 4);
                        state.gpr[ra] = edge.wrapping_sub(offset);
                    }
                }
                let seed = random.next();
                compare(&mut pair, &program, state.clone(), seed, true);
                compare(&mut pair, &program, state, seed, false);
            }
        }
    }
}

/// Binutils VMX128 VX128_3: VD high bits 2-3, VB high bits 0-1, scale bits 16-20.
fn signed_conversion_word(destination: u8, source: u8, scale: u8) -> u32 {
    crate::isa::encoding::vx128_3(6, 560).value
        | (u32::from(destination & 31) << 21)
        | (u32::from(destination & 96) >> 3)
        | (u32::from(source & 31) << 11)
        | (u32::from(source & 96) >> 5)
        | (u32::from(scale) << 16)
}

#[test]
fn vmx128_signed_conversion_matches_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0xCF05_1280);
    for scale in 0..32u8 {
        let limit = (127 + 31 - u32::from(scale)) << 23;
        let inputs = [
            [limit | 0x8000_0001, limit | 0x8000_0000, limit - 1, limit],
            [0, 0x8000_0000, 1, 0x8000_0001],
            [0x7FC0_0123, 0xFFC0_0456, 0x7F80_0789, 0xFF80_0ABC],
            [0x7F80_0000, 0xFF80_0000, 0x7F7F_FFFF, 0xFF7F_FFFF],
            [
                1.5f32.to_bits(),
                (-1.5f32).to_bits(),
                limit - 1,
                (limit - 1) | 0x8000_0000,
            ],
        ];
        for (destination, source, vscr) in [
            (0, 0, 0),
            (95, 127, 1),
            (127, 95, 1 << 16),
            (127, 127, (1 << 16) | 1),
        ] {
            let word = signed_conversion_word(destination, source, scale);
            assert_eq!(decoder.decode(word).unwrap().opcode.mnemonic, "vcfpsxws128");
            assert_eq!(crate::isa::fields::vd128(word), destination);
            assert_eq!(crate::isa::fields::vb128(word), source);
            assert_eq!(crate::isa::fields::ra(word), scale as usize);
            for lanes in inputs {
                let mut state = random_state(&mut random);
                state.vscr = vscr;
                state.vr[source as usize] = lanes
                    .into_iter()
                    .fold(0u128, |v, lane| (v << 32) | u128::from(lane));
                compare(&mut pair, &[word], state, random.next(), true);
            }
        }
    }
}

#[test]
#[ignore = "local native conversion microbenchmark; run in release mode"]
fn benchmark_vmx128_signed_conversion() {
    use crate::memory::FlatMemory;
    use std::{hint::black_box, time::Instant};
    const CONVERSIONS: u64 = 16;
    const BUDGET: u64 = (CONVERSIONS + 1) * 200_000;
    let mut memory = FlatMemory::new(CODE, PAGE as usize);
    for index in 0..CONVERSIONS as u32 {
        memory
            .write_u32(
                CODE + index * 4,
                signed_conversion_word(64 + index as u8, 127, 17),
            )
            .unwrap();
    }
    // Branch back after sixteen conversions; the input is stable, with both saturated and
    // ordinary lanes, so warm runs exercise the same native/interpreter work.
    memory
        .write_u32(
            CODE + CONVERSIONS as u32 * 4,
            0x4800_0000 | ((-(CONVERSIONS as i32) * 4) as u32 & 0x03FF_FFFC),
        )
        .unwrap();
    let mut state = ThreadState {
        pc: CODE,
        vscr: 1 << 16,
        ..Default::default()
    };
    state.vr[127] = [
        1.5f32.to_bits(),
        (-1.5f32).to_bits(),
        0x7FC0_0123,
        0x7F80_0000,
    ]
    .into_iter()
    .fold(0u128, |v, lane| (v << 32) | u128::from(lane));
    let mut jit = Jit::new();
    assert!(jit.enabled(), "requires native AArch64 JIT");
    jit.run(&mut state, &mut memory, 1700);
    let before = jit.statistics();
    let mut samples = Vec::new();
    for _ in 0..7 {
        let started = Instant::now();
        let result = jit.run(&mut state, &mut memory, BUDGET);
        samples.push(started.elapsed().as_secs_f64() * 1e9 / 3_200_000.0);
        assert_eq!(result, (BUDGET, None));
        black_box(&state);
    }
    assert_eq!(jit.statistics().blocks, before.blocks);
    samples.sort_by(f64::total_cmp);
    eprintln!(
        "VMX128_SIGNED_CONVERSION median_ns={:.3} host_words_per_guest={:.2} code_bytes={}",
        samples[3],
        before.main_words as f64 / before.guest_instructions as f64,
        before.code_bytes
    );
}

/// IBM Book I fsel A-form: frD = frA >= 0 ? frC : frB; Rc updates CR1 only.
fn fsel_word(destination: u32, selector: u32, record: bool) -> u32 {
    (63 << 26)
        | (destination << 21)
        | (selector << 16)
        | (2 << 11)
        | (3 << 6)
        | (23 << 1)
        | u32::from(record)
}

#[test]
fn fsel_preserves_selected_bits_and_matches_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0xF5E1_0123);
    for selector in [
        0,
        0x8000_0000_0000_0000,
        1,
        0x8000_0000_0000_0001,
        1.0f64.to_bits(),
        (-1.0f64).to_bits(),
        0x7FEF_FFFF_FFFF_FFFF,
        0xFFEF_FFFF_FFFF_FFFF,
        0x7FF0_0000_0000_0000,
        0xFFF0_0000_0000_0000,
        0x7FF8_0000_0000_0123,
        0xFFF8_0000_0000_0456,
        0x7FF0_0000_0000_0789,
        0xFFF0_0000_0000_0ABC,
    ] {
        for [b, c] in [
            [0, 0x8000_0000_0000_0000],
            [0x7FF0_0000_0000_0123, 0xFFF0_0000_0000_0456],
            [0xFFF8_0000_0000_0789, 0x7FF8_0000_0000_0ABC],
        ] {
            for destination in 1..=4 {
                for record in [false, true] {
                    let word = fsel_word(destination, 1, record);
                    assert_eq!(decoder.decode(word).unwrap().opcode.mnemonic, "fsel");
                    let mut state = random_state(&mut random);
                    state.fpscr = random.next() as u32 & !3;
                    state.fpr[1] = f64::from_bits(selector);
                    state.fpr[2] = f64::from_bits(b);
                    state.fpr[3] = f64::from_bits(c);
                    // Consume the selected bits immediately, including when frD aliases
                    // an input; forwarding must retain both copies' exact NaN payloads.
                    let copy = (63 << 26) | (5 << 21) | (destination << 11) | (72 << 1);
                    compare(&mut pair, &[word, copy], state, random.next(), true);
                }
            }
        }
    }
}

#[test]
#[ignore = "local native fsel microbenchmark; run in release mode"]
fn benchmark_fsel() {
    use crate::memory::FlatMemory;
    use std::{hint::black_box, time::Instant};
    const SELECTS: u64 = 16;
    const BUDGET: u64 = (SELECTS + 1) * 200_000;
    let mut memory = FlatMemory::new(CODE, PAGE as usize);
    for index in 0..SELECTS as u32 {
        memory
            .write_u32(
                CODE + index * 4,
                fsel_word(16 + index, if index & 1 == 0 { 1 } else { 4 }, false),
            )
            .unwrap();
    }
    memory
        .write_u32(
            CODE + SELECTS as u32 * 4,
            0x4800_0000 | ((-(SELECTS as i32) * 4) as u32 & 0x03FF_FFFC),
        )
        .unwrap();
    let mut state = ThreadState {
        pc: CODE,
        ..Default::default()
    };
    state.fpr[1] = 1.0;
    state.fpr[2] = f64::from_bits(0xFFF0_0000_0000_0123);
    state.fpr[3] = -0.0;
    state.fpr[4] = f64::NAN;
    let mut jit = Jit::new();
    assert!(jit.enabled(), "requires native AArch64 JIT");
    jit.run(&mut state, &mut memory, 1700);
    let before = jit.statistics();
    let mut samples = Vec::new();
    for _ in 0..7 {
        let started = Instant::now();
        let result = jit.run(&mut state, &mut memory, BUDGET);
        samples.push(started.elapsed().as_secs_f64() * 1e9 / 3_200_000.0);
        assert_eq!(result, (BUDGET, None));
        black_box(&state);
    }
    assert_eq!(jit.statistics().blocks, before.blocks);
    samples.sort_by(f64::total_cmp);
    eprintln!(
        "FSEL median_ns={:.3} host_words_per_guest={:.2} code_bytes={}",
        samples[3],
        before.main_words as f64 / before.guest_instructions as f64,
        before.code_bytes
    );
}

/// Keep the opcode from decoder search while choosing non-overlapping operands and high
/// VMX128 registers for the NaN/forwarding tests below.
fn vector_float_registers(mut word: u32, mnemonic: &str, d: u8, a: u8, b: u8) -> u32 {
    if mnemonic.ends_with("128") {
        word &= !((31 << 21) | (3 << 2) | (31 << 16) | (1 << 5) | (1 << 10) | (31 << 11) | 3);
        word |= (u32::from(d & 31) << 21)
            | (u32::from(d & 96) >> 3)
            | (u32::from(a & 31) << 16)
            | u32::from(a & 32)
            | (u32::from(a & 64) << 4)
            | (u32::from(b & 31) << 11)
            | (u32::from(b & 96) >> 5);
    } else {
        word &= !((31 << 21) | (31 << 16) | (31 << 11));
        word |= (u32::from(d) << 21) | (u32::from(a) << 16) | (u32::from(b) << 11);
        if mnemonic == "vmaddfp" {
            word = (word & !(31 << 6)) | (3 << 6);
        }
    }
    word
}

fn vector_words(lanes: [u32; 4]) -> u128 {
    lanes
        .into_iter()
        .fold(0u128, |v, lane| (v << 32) | u128::from(lane))
}

#[test]
fn vmx_float_nan_paths_and_forwarded_sources_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x4E41_4E00);
    let ordinary = [
        [
            1.0f32.to_bits(),
            (-1.0f32).to_bits(),
            0.25f32.to_bits(),
            (-0.25f32).to_bits(),
        ],
        [
            2.0f32.to_bits(),
            0.5f32.to_bits(),
            (-2.0f32).to_bits(),
            (-0.5f32).to_bits(),
        ],
        [
            0.5f32.to_bits(),
            (-0.5f32).to_bits(),
            4.0f32.to_bits(),
            (-4.0f32).to_bits(),
        ],
    ];
    let mut cases = vec![
        ordinary,
        [
            [0, 0x8000_0000, 0, 0x8000_0000],
            [0x8000_0000, 0, 0, 0x8000_0000],
            [0, 0, 0x8000_0000, 0x8000_0000],
        ],
        [[1, 0x8000_0001, 0x007F_FFFF, 0x807F_FFFF]; 3],
        [[0x7F80_0000; 4], [0xFF80_0000; 4], [1.0f32.to_bits(); 4]],
        [[0x7F80_0000; 4], [0; 4], [0; 4]],
    ];
    for lane in 0..4 {
        for operand in 0..3 {
            let mut input = ordinary;
            input[operand][lane] = [0x7F80_0123, 0xFFC0_0456, 0x7FC0_0789][operand];
            cases.push(input);
        }
        let mut input = ordinary;
        for operand in 0..3 {
            input[operand][lane] = [0xFF80_0123, 0x7FC0_0456, 0xFFC0_0789][operand];
        }
        cases.push(input);
        input[0][lane] = ordinary[0][lane];
        cases.push(input);
    }
    for mnemonic in [
        "vaddfp",
        "vsubfp",
        "vmaxfp",
        "vminfp",
        "vmaddfp",
        "vaddfp128",
        "vsubfp128",
        "vmulfp128",
        "vmaxfp128",
        "vminfp128",
        "vmaddfp128",
        "vmaddcfp128",
    ] {
        let high = mnemonic.ends_with("128");
        let (d, a, b) = if high { (95, 96, 127) } else { (4, 1, 2) };
        let seed = vector_instances(&decoder, mnemonic, &mut random, 1)[0];
        let word = vector_float_registers(seed, mnemonic, d, a, b);
        assert_eq!(decoder.decode(word).unwrap().opcode.mnemonic, mnemonic);
        let copy_name = if high { "vor128" } else { "vor" };
        let copy_seed = vector_instances(&decoder, copy_name, &mut random, 1)[0];
        let sources = if high { [a, b, d] } else { [a, b, 3] };
        for nj in [0, 1 << 16] {
            for input in &cases {
                for first in 0..3 {
                    let mut state = random_state(&mut random);
                    state.vscr = nj | 1;
                    state.vr[a as usize] = vector_words(input[0]);
                    state.vr[b as usize] = vector_words(input[1]);
                    if mnemonic == "vmaddfp" {
                        state.vr[3] = vector_words(input[2]);
                    }
                    if mnemonic == "vmaddfp128" {
                        state.vr[b as usize] = vector_words(input[2]);
                        state.vr[d as usize] = vector_words(input[1]);
                    }
                    if mnemonic == "vmaddcfp128" {
                        state.vr[d as usize] = vector_words(input[2]);
                    }
                    let mut program = vec![word];
                    // Each original operand is consumed first in one run. A wrong join
                    // restoration could otherwise be hidden when a prior copy clobbers it.
                    for offset in 0..3 {
                        let source = sources[(first + offset) % 3];
                        program.push(vector_float_registers(
                            copy_seed,
                            copy_name,
                            8 + offset as u8,
                            source,
                            source,
                        ));
                    }
                    program.push(vector_float_registers(copy_seed, copy_name, 12, d, d));
                    compare(&mut pair, &program, state, random.next(), true);
                }
            }
        }
    }
}

#[test]
#[ignore = "local VMX NaN-correction throughput benchmark; run in release mode"]
fn benchmark_vmx_float_nan_paths() {
    use crate::memory::FlatMemory;
    use std::{hint::black_box, time::Instant};
    const OPS: u64 = 16;
    const ITERATIONS: u64 = 200_000;
    const BUDGET: u64 = (OPS + 1) * ITERATIONS;
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x4E41_4E01);
    for mnemonic in ["vaddfp", "vmaddfp"] {
        let seed = vector_instances(&decoder, mnemonic, &mut random, 1)[0];
        for nan in [false, true] {
            let mut memory = FlatMemory::new(CODE, PAGE as usize);
            for index in 0..OPS as u32 {
                memory
                    .write_u32(
                        CODE + index * 4,
                        vector_float_registers(seed, mnemonic, 16 + index as u8, 1, 2),
                    )
                    .unwrap();
            }
            memory
                .write_u32(
                    CODE + OPS as u32 * 4,
                    0x4800_0000 | ((-(OPS as i32) * 4) as u32 & 0x03FF_FFFC),
                )
                .unwrap();
            let mut state = ThreadState {
                pc: CODE,
                vscr: 1 << 16,
                ..Default::default()
            };
            state.vr[1] = vector_words([
                if nan { 0x7F80_0123 } else { 1.0f32.to_bits() },
                (-1.0f32).to_bits(),
                0.25f32.to_bits(),
                (-0.25f32).to_bits(),
            ]);
            state.vr[2] = vector_words([0.5f32.to_bits(); 4]);
            state.vr[3] = vector_words([2.0f32.to_bits(); 4]);
            let mut jit = Jit::new();
            assert!(jit.enabled(), "requires native AArch64 JIT");
            jit.run(&mut state, &mut memory, (OPS + 1) * 100);
            let before = jit.statistics();
            let mut samples = Vec::new();
            for _ in 0..7 {
                let began = Instant::now();
                let result = jit.run(&mut state, &mut memory, BUDGET);
                samples.push(began.elapsed().as_secs_f64() * 1e9 / (OPS * ITERATIONS) as f64);
                assert_eq!(result, (BUDGET, None));
                black_box(&state);
            }
            assert_eq!(jit.statistics().blocks, before.blocks);
            samples.sort_by(f64::total_cmp);
            eprintln!(
                "VMX_NAN_GUARD op={mnemonic} nan={nan} median_ns={:.3} main_words={} code_bytes={}",
                samples[3], before.main_words, before.code_bytes
            );
        }
    }
}

/// The natively translated scalar instructions found by decoder search (no hand encodings).
const SCALAR_NATIVE: &[&str] = &[
    "srawi", "slw", "srw", "sld", "rldicl", "rldicr", "rlwimi", "addic", "addic.", "subfic",
    "mulli", "cntlzw", "dcbt", "crand", "cror", "crxor", "crnand", "crnor", "creqv", "crandc",
    "crorc", "lfs", "lfsu", "lfd", "lfdu", "stfs", "stfsu", "stfd", "stfdu", "lfsx", "lfsux",
    "lfdx", "stfsx", "stfsux", "stfdx", "fadd", "fsub", "fmul", "fadds", "fsubs", "fmuls", "fmadd",
    "fmadds", "fmr", "fneg", "fabs", "frsp", "fcfid", "fctiwz", "fcmpu", "fcmpo", "fsel", "srd",
    "divwu", "cmp", "cmpl", "cmpi", "cmpli", "dcbz", "mfocrf", "subfc", "subfe", "addze", "fdiv",
    "fdivs", "fmsub", "fmsubs", "fnmadd", "fnmadds", "fnmsub", "fnmsubs", "fsqrt", "fsqrts",
    "cntlzd", "srad", "stfiwx", "divw", "mulhw", "nand", "eqv", "sraw", "fctid", "fctidz", "dcbst",
    "dcbf",
];

#[test]
fn dcbz128_matches_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xDCB2_128);
    for iteration in 0..200 {
        // dcbz128 RA,RB: dcbz with IBM bit 10 (the RT field's low bit) set
        let (ra, rb) = (random.below(32) as u32, random.below(32) as u32);
        let word = 0x7C20_07EC | ra << 16 | rb << 11;
        let mut state = random_state(&mut random);
        aim_registers(&mut state, &mut random);
        let seed = random.next();
        compare(&mut pair, &[word], state, seed, iteration % 4 != 0);
    }
}

#[test]
fn scalar_instructions_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x5CA1_A2);
    for mnemonic in SCALAR_NATIVE {
        for (iteration, word) in vector_instances(&decoder, mnemonic, &mut random, 150)
            .into_iter()
            .enumerate()
        {
            let mut state = random_state(&mut random);
            if access_like(mnemonic) {
                aim_registers(&mut state, &mut random);
            }
            let seed = random.next();
            compare(&mut pair, &[word], state.clone(), seed, iteration % 4 != 0);
            let first = instance("addi", &mut random);
            compare(&mut pair, &[first, word], state, seed, true);
        }
    }
}

#[test]
fn isync_refetches_code_modified_after_entering_a_native_block() {
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    };

    struct PublishedCode {
        data: crate::memory::FlatMemory,
        replace_on_flag_load: bool,
        counter: Option<Arc<AtomicU64>>,
    }

    impl Memory for PublishedCode {
        fn read(&mut self, address: u32, bytes: &mut [u8]) -> Result<(), MemoryFault> {
            self.data.read(address, bytes)?;
            if address == DATA && std::mem::take(&mut self.replace_on_flag_load) {
                // Model an already synchronized code write by another guest thread. The
                // generated load has observed the flag, so isync must refetch its successor.
                self.write_u32(CODE + 8, d_form(14, 5, 0, 9))?;
            }
            Ok(())
        }

        fn write(&mut self, address: u32, bytes: &[u8]) -> Result<(), MemoryFault> {
            self.data.write(address, bytes)?;
            if let Some(counter) = &self.counter {
                counter.fetch_add(1, Ordering::Release);
            }
            Ok(())
        }

        fn code_epoch(&self) -> u64 {
            self.data.code_epoch()
        }

        fn code_epoch_counter(&self) -> Option<Arc<AtomicU64>> {
            self.counter.clone()
        }
    }

    for (inline_counter, rewrite) in [(false, true), (true, true), (true, false)] {
        let mut jit = Jit::new();
        if !jit.enabled() {
            return;
        }
        let mut memory = PublishedCode {
            data: crate::memory::FlatMemory::new(CODE, (MAPPED - CODE) as usize),
            replace_on_flag_load: rewrite,
            counter: inline_counter.then(|| Arc::new(AtomicU64::new(0))),
        };
        for (index, word) in [
            d_form(32, 4, 3, 0), // lwz r4,0(r3)
            0x4c00_012c,         // isync
            d_form(14, 5, 0, 7), // overwritten with addi r5,0,9
            SC,
        ]
        .into_iter()
        .enumerate()
        {
            memory.write_u32(CODE + 4 * index as u32, word).unwrap();
        }
        memory.write_u32(DATA, 1).unwrap();
        let mut state = ThreadState {
            pc: CODE,
            ..Default::default()
        };
        state.gpr[3] = DATA as u64;
        assert_eq!(
            jit.run(&mut state, &mut memory, 20),
            (4, Some(Exit::SystemCall { level: 0 }))
        );
        assert!(!memory.replace_on_flag_load);
        assert_eq!(state.gpr[5], if rewrite { 9 } else { 7 });
        if !rewrite {
            assert_eq!(
                jit.statistics().blocks,
                1,
                "unchanged epoch stays in the block"
            );
        }
    }
}

// Deep audit, second pass: synthetic programs only. These are intentionally red on 211d370.
#[test]
fn audit_deep_jit_self_modification_after_isync() {
    let mut failures = Vec::new();
    for fast in [false, true] {
        let program = [
            d_form(36, 4, 3, 0),         // stw r4,0(r3)
            x_form(0, 0, 3, 54, false),  // dcbst 0,r3
            0x7c00_04ac,                 // sync
            x_form(0, 0, 3, 982, false), // icbi 0,r3
            0x7c00_04ac,                 // sync
            0x4c00_012c,                 // isync
            d_form(14, 5, 0, 7),         // overwritten with addi r5,0,9
            SC,
        ];
        let mut results = Vec::new();
        for native in [false, true] {
            let mut memory = PagedMemory::new(fast);
            memory.fill(
                CODE,
                &program
                    .iter()
                    .flat_map(|w| w.to_be_bytes())
                    .collect::<Vec<_>>(),
            );
            let mut state = ThreadState {
                pc: CODE,
                ..Default::default()
            };
            state.gpr[3] = (CODE + 24) as u64;
            state.gpr[4] = d_form(14, 5, 0, 9) as u64;
            let result = if native {
                let mut jit = Jit::<PagedMemory>::new();
                assert!(jit.enabled(), "Requires native AArch64 JIT");
                jit.run(&mut state, &mut memory, 100)
            } else {
                Interpreter::new().run(&mut state, &mut memory, 100)
            };
            assert_eq!(memory.read_u32(CODE + 24).unwrap(), d_form(14, 5, 0, 9));
            results.push(state.gpr[5]);
            eprintln!(
                "self modification fast={fast} native={native}: r5={} {result:?}",
                state.gpr[5]
            );
        }
        assert_eq!(results[0], 9);
        if results[1] != results[0] {
            failures.push((fast, results));
        }
    }
    assert!(
        failures.is_empty(),
        "JIT executed old instructions after isync: {failures:?}"
    );
}

#[test]
fn audit_deep_jit_msr_sf_change_within_run() {
    let program = [
        x_form(3, 0, 0, 178, false), // mtmsrd r3,0
        0x4c00_012c,                 // isync
        x_form(5, 4, 0, 266, true),  // add. r5,r4,r0
        SC,
    ];
    let mut results = Vec::new();
    for native in [false, true] {
        let mut memory = PagedMemory::new(true);
        memory.fill(
            CODE,
            &program
                .iter()
                .flat_map(|w| w.to_be_bytes())
                .collect::<Vec<_>>(),
        );
        let mut state = ThreadState {
            pc: CODE,
            ..Default::default()
        };
        state.gpr[3] = crate::state::msr::SF;
        state.gpr[4] = 1 << 32;
        let result = if native {
            let mut jit = Jit::<PagedMemory>::new();
            assert!(jit.enabled(), "Requires native AArch64 JIT");
            jit.run(&mut state, &mut memory, 100)
        } else {
            Interpreter::new().run(&mut state, &mut memory, 100)
        };
        eprintln!(
            "MSR change native={native}: msr={:x} r5={:x} cr0={} {result:?}",
            state.msr,
            state.gpr[5],
            state.cr >> 28
        );
        assert!(state.sixty_four_bit());
        assert_eq!(state.gpr[5], 1 << 32);
        results.push(state.cr >> 28);
    }
    assert_eq!(results[0], crate::state::cr::GT);
    assert_eq!(
        results[1], results[0],
        "JIT continued SF=0 translation after setting SF=1"
    );
}

#[test]
fn audit_deep_floating_add_honors_fpscr_rounding() {
    // IBM Book I v2.02 4.6.5.1: 1 + 2^-53 is halfway between 1 and its next f64.
    let program = [
        (63 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | (21 << 1),
        SC,
    ];
    let mut failures = Vec::new();
    for native in [false, true] {
        for mode in 0..4 {
            let mut memory = PagedMemory::new(true);
            memory.fill(
                CODE,
                &program
                    .iter()
                    .flat_map(|w: &u32| w.to_be_bytes())
                    .collect::<Vec<_>>(),
            );
            let mut state = ThreadState {
                pc: CODE,
                fpscr: mode,
                ..Default::default()
            };
            state.fpr[1] = 1.0;
            state.fpr[2] = f64::from_bits(0x3ca0_0000_0000_0000);
            let result = if native {
                let mut jit = Jit::<PagedMemory>::new();
                assert!(jit.enabled(), "Requires native AArch64 JIT");
                jit.run(&mut state, &mut memory, 100)
            } else {
                Interpreter::new().run(&mut state, &mut memory, 100)
            };
            let expected = if mode == 2 {
                0x3ff0_0000_0000_0001
            } else {
                0x3ff0_0000_0000_0000
            };
            eprintln!(
                "fadd native={native} RN={mode} actual={:016x} expected={expected:016x} {result:?}",
                state.fpr[3].to_bits()
            );
            if state.fpr[3].to_bits() != expected {
                failures.push((native, mode));
            }
        }
    }
    assert!(failures.is_empty(), "FPSCR rounding failures: {failures:?}");
}

#[test]
#[ignore = "Microbenchmark: run explicitly in release mode with one test thread"]
fn audit_deep_bench_indirect_lookup_collision() {
    use crate::memory::FlatMemory;
    use std::time::Instant;
    const BUDGET: u64 = 4_000_000;
    for delta in [0x40000, 0x40004] {
        let a = 0x1000;
        let b = a + delta;
        let mut memory = FlatMemory::new(0, 0x50000);
        // Two equal two-instruction blocks, indirect tail calls through LR.
        for (pc, reg) in [(a, 3), (b, 4)] {
            memory
                .write_u32(pc, (31 << 26) | (reg << 21) | (8 << 16) | (467 << 1))
                .unwrap();
            memory.write_u32(pc + 4, 0x4e80_0020).unwrap();
        }
        let mut jit = Jit::<FlatMemory>::new();
        assert!(jit.enabled());
        let mut state = ThreadState {
            pc: a,
            ..Default::default()
        };
        state.gpr[3] = b as u64;
        state.gpr[4] = a as u64;
        jit.run(&mut state, &mut memory, 1000);
        let before = jit.statistics();
        let mut samples = Vec::new();
        for _ in 0..7 {
            let started = Instant::now();
            let (ran, exit) = jit.run(&mut state, &mut memory, BUDGET);
            samples.push(started.elapsed().as_nanos());
            assert_eq!(ran, BUDGET);
            assert_eq!(exit, None);
        }
        assert_eq!(jit.statistics().blocks, before.blocks);
        samples.sort();
        eprintln!("indirect lookup delta={delta:#x}, same_slot={}, median_ms={:.3}, ns_per_block={:.3}, blocks_compiled={}",
            super::lookup_slot(a) == super::lookup_slot(b), samples[3] as f64 / 1e6,
            samples[3] as f64 / (BUDGET / 2) as f64, before.blocks);
    }
}

#[test]
fn audit_frey_cache_rollover_rebuilds_direct_links() {
    let mut memory = PagedMemory::new(false);
    memory.fill(CODE, &[0x38, 0x60, 0x00, 0x07, 0x44, 0x00, 0x00, 0x02]);
    let caller = CODE + PAGE;
    let branch = 0x4800_0000 | ((CODE.wrapping_sub(caller + 4)) & 0x03FF_FFFC);
    let mut body = 0x3860_0009u32.to_be_bytes().to_vec();
    body.extend_from_slice(&branch.to_be_bytes());
    memory.fill(caller, &body);
    let mut jit = Jit::new();
    assert!(jit.enabled(), "this regression requires native AArch64 JIT");
    // Match the run loop: associate the arena with the current epoch before compilation.
    jit.epoch = memory.code_epoch();
    assert!(jit.compile(CODE, &mut memory, false, false).is_some());
    jit.code.as_mut().unwrap().audit_exhaust();
    let mut state = ThreadState {
        pc: caller,
        ..ThreadState::default()
    };
    let (_, exit) = jit.run(&mut state, &mut memory, 32);
    assert_eq!(jit.statistics.flushes, 1);
    assert_eq!(
        (state.gpr[3], exit),
        (7, Some(crate::interpreter::Exit::SystemCall { level: 0 })),
        "caller must reach the callee after code arena rollover"
    );
}

/// Host code of the block `program` (then a word with no handler ends it)
fn shifted_store_code(program: &[u32], fastmem: bool) -> Vec<u32> {
    let interpreter: Interpreter<PagedMemory> = Interpreter::new();
    super::translate::translate(
        0x1000,
        |address| {
            program
                .get(((address - 0x1000) / 4) as usize)
                .copied()
                .or(Some(0))
        },
        |word| {
            let (mnemonic, handler) = interpreter.lookup(word)?;
            Some(super::translate::Decoded {
                mnemonic,
                handler: handler as *const () as usize as u64,
            })
        },
        super::translate::Helpers {
            fallback: 0x1000,
            read: 0x2000,
            write: 0x3000,
            usage_mark: 0,
        },
        true,
        fastmem,
        false,
        &|_| None,
    )
    .expect("translated")
    .code
}

#[test]
fn shifted_vector_stores_never_load_and_rewrite_the_guest_block() {
    // stvlx v1,r3,r4 / stvrx v1,r3,r4: only the covered bytes may be written. Loading the
    // aligned 16 bytes, merging and storing them back undid another thread's stores to the
    // rest of the block (Fable II's heap corruption under parallel workers).
    const STVLX: u32 = 0x7C23_250E;
    const STVRX: u32 = 0x7C23_254E;
    // LDR Qt, [Xn, Xm] (register offset) from guest memory: fastmem base or physical memory
    let block_load =
        |word: &u32| *word & 0xFFE0_FC00 == 0x3CE0_6800 && matches!((*word >> 5) & 31, 22 | 26);
    for store in [STVLX, STVRX] {
        for fastmem in [false, true] {
            let code = shifted_store_code(&[store], fastmem);
            assert!(
                !code.iter().any(block_load),
                "{store:08X} fastmem {fastmem}"
            );
        }
    }
}

#[test]
fn ordered_stores_fence_shared_memory_but_not_the_stack() {
    // stw r5,0(r6): memory other threads may read; stw r5,8(r1): the thread's own stack
    super::set_ordered_stores(true);
    let shared = shifted_store_code(&[0x90A6_0000], true);
    let stack = shifted_store_code(&[0x90A1_0008], true);
    super::set_ordered_stores(false);
    let unordered = shifted_store_code(&[0x90A6_0000], true);
    assert!(shared.contains(&super::arm64::DMB_ISHST));
    assert!(!stack.contains(&super::arm64::DMB_ISHST));
    assert!(!unordered.contains(&super::arm64::DMB_ISHST));
}

#[test]
fn lwarx_and_stwcx_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    const LWARX: u32 = 20;
    const STWCX: u32 = 150;
    let lwarx = |rt, ra, rb| x_form(rt, ra, rb, LWARX, false);
    let stwcx = |rs, ra, rb| x_form(rs, ra, rb, STWCX, true);
    let cases: [(&str, Vec<u32>, u64); 6] = [
        // Reserve, add 1, store: stored (CR0 EQ), the reservation consumed
        (
            "increment",
            vec![lwarx(3, 0, 4), d_form(14, 3, 3, 1), stwcx(3, 0, 4)],
            0,
        ),
        // No reservation: not stored (CR0 EQ clear)
        ("unreserved", vec![stwcx(3, 0, 4)], 0),
        // Reserved one word, stored to the next: not stored
        ("other address", vec![lwarx(3, 0, 4), stwcx(3, 0, 5)], 0),
        // A reservation left by lwarx alone
        ("reserve only", vec![lwarx(7, 0, 4)], 0),
        // Unaligned: the handler's way
        ("unaligned", vec![lwarx(3, 0, 6), stwcx(3, 0, 6)], 0),
        // Spin-lock shape: take 0 -> 1, CR0 from the store
        (
            "lock",
            vec![lwarx(3, 0, 4), d_form(14, 8, 0, 1), stwcx(8, 0, 4)],
            1 << 31,
        ),
    ];
    for (name, program, so) in cases {
        for fast in [false, true] {
            let mut state = ThreadState {
                pc: CODE,
                ..Default::default()
            };
            state.gpr[4] = DATA as u64 + 0x40;
            state.gpr[5] = DATA as u64 + 0x44;
            state.gpr[6] = DATA as u64 + 0x42;
            state.xer.so = so != 0;
            compare(&mut pair, &program, state, 0x1A2B, fast);
            let _ = name;
        }
    }
}

#[test]
fn lwarx_and_stwcx_are_native_with_lse() {
    if !std::arch::is_aarch64_feature_detected!("lse") {
        return;
    }
    let casal = |word: &u32| *word & 0xFFE0_FC00 == 0x88E0_FC00;
    let ldar = |word: &u32| *word & 0xFFFF_FC00 == 0xC8DF_FC00;
    for fastmem in [false, true] {
        let store = shifted_store_code(&[x_form(3, 0, 4, 150, true)], fastmem);
        let load = shifted_store_code(&[x_form(3, 0, 4, 20, false)], fastmem);
        assert!(store.iter().any(casal), "stwcx. fastmem {fastmem}");
        assert!(load.iter().any(ldar), "lwarx fastmem {fastmem}");
    }
}

#[test]
fn call_hook_code_write_bypasses_a_previously_compiled_continuation() {
    use crate::memory::FlatMemory;
    let mut jit = Jit::new();
    if !jit.enabled() {
        return;
    }
    const CONTINUATION: u32 = CODE + 4;
    let mut memory = FlatMemory::new(CODE, PAGE as usize);
    memory.write_u32(CODE, SC).unwrap();
    memory.write_u32(CONTINUATION, d_form(14, 5, 0, 7)).unwrap();
    memory.write_u32(CONTINUATION + 4, SC).unwrap();

    // Compile the old continuation so translating the caller can link straight to it.
    let mut warm = ThreadState {
        pc: CONTINUATION,
        ..Default::default()
    };
    assert_eq!(
        jit.run(&mut warm, &mut memory, 20),
        (2, Some(Exit::SystemCall { level: 0 }))
    );
    assert_eq!(warm.gpr[5], 7);

    let mut hook = |_: &mut ThreadState, memory: &mut FlatMemory, site| {
        if site == CODE {
            memory.write_u32(CONTINUATION, d_form(14, 5, 0, 9)).unwrap();
            super::CallAnswer::Continue
        } else {
            super::CallAnswer::NotHandled
        }
    };
    let mut state = ThreadState {
        pc: CODE,
        ..Default::default()
    };
    assert_eq!(
        jit.run_with_calls(&mut state, &mut memory, 20, Some(&mut hook)),
        (3, Some(Exit::SystemCall { level: 0 }))
    );
    assert_eq!(state.gpr[5], 9);
}

#[test]
fn call_hook_makes_calls_without_leaving_guest_code() {
    // addi r3,r0,5 ; sc ; addi r3,r3,1 ; sc ; then the code page's own sc
    let program = [d_form(14, 3, 0, 5), SC, d_form(14, 3, 3, 1), SC];
    let mut memory = PagedMemory::new(true);
    let mut code: Vec<u8> = Vec::new();
    for word in program {
        code.extend_from_slice(&word.to_be_bytes());
    }
    memory.fill(CODE, &code);
    let mut jit = Jit::new();
    if !jit.enabled() {
        return;
    }
    let mut state = ThreadState {
        pc: CODE,
        ..ThreadState::default()
    };
    let mut sites = Vec::new();
    let mut hook = |state: &mut ThreadState, _: &mut PagedMemory, site: u32| {
        sites.push((site, state.pc, state.gpr[3]));
        if site == CODE + 4 {
            state.gpr[3] = 42;
            super::CallAnswer::Continue
        } else {
            super::CallAnswer::NotHandled
        }
    };
    let (ran, exit) = jit.run_with_calls(&mut state, &mut memory, 1000, Some(&mut hook));
    assert_eq!(
        (exit, state.gpr[3], state.pc, ran),
        (
            Some(crate::interpreter::Exit::SystemCall { level: 0 }),
            43,
            CODE + 16,
            4
        )
    );
    assert_eq!(
        sites,
        vec![(CODE + 4, CODE + 8, 5), (CODE + 12, CODE + 16, 43)]
    );
}

#[test]
fn exits_compiled_before_their_target_are_linked_later() {
    // A: addi r3,r3,1 ; b B   (B 0x100 bytes on)   B: addi r3,r3,10 ; sc
    let mut memory = PagedMemory::new(true);
    let b_offset = 0x100u32;
    let a = [
        d_form(14, 3, 3, 1),
        0x4800_0000 | ((b_offset - 4) & 0x03FF_FFFC),
    ];
    let b = [d_form(14, 3, 3, 10), SC];
    let bytes = |words: &[u32]| {
        words
            .iter()
            .flat_map(|w| w.to_be_bytes())
            .collect::<Vec<u8>>()
    };
    memory.fill(CODE, &bytes(&a));
    memory.fill(CODE + b_offset, &bytes(&b));
    let mut jit = Jit::new();
    if !jit.enabled() {
        return;
    }
    for round in 0..3u64 {
        let mut state = ThreadState {
            pc: CODE,
            ..ThreadState::default()
        };
        let (_, exit) = jit.run(&mut state, &mut memory, 100);
        assert_eq!(
            (exit, state.gpr[3], state.pc),
            (
                Some(crate::interpreter::Exit::SystemCall { level: 0 }),
                11,
                CODE + b_offset + 8
            ),
            "round {round}"
        );
    }
    // A was translated first (B unknown then): its exit was pointed at B once B was made
    assert_eq!(jit.late_links, 1);
    assert!(!jit.pending_links.contains_key(&(CODE + b_offset)));
}

/// `mtctr r10; loop: stbu r9,1(r11); bdnz loop; mfctr r5` for `iterations` rounds: CTR
/// is counted down in a cache register, written back wherever the quantum's budget ends the
/// block, and read back from the register after the loop
fn counted_store_loop(pair: &mut Pair, fast: bool, iterations: u64) {
    const BDNZ_BACK_ONE: u32 = (16 << 26) | (0b10000 << 21) | (4u32.wrapping_neg() & 0xFFFC);
    let mtctr_r10 = x_form(10, 0, 0, 467, false) | spr_field(9);
    let mfctr_r5 = x_form(5, 0, 0, 339, false) | spr_field(9);
    let stbu_r9_r11 = d_form(39, 9, 11, 1);
    let program = [mtctr_r10, stbu_r9_r11, BDNZ_BACK_ONE, mfctr_r5];
    for budget in [3u64, 7, 37, 1_000_000] {
        let mut state = ThreadState {
            pc: CODE,
            ..Default::default()
        };
        state.gpr[9] = 0x5A;
        state.gpr[10] = iterations;
        state.gpr[11] = u64::from(DATA + 0x100);
        compare_budget_open(pair, &program, state, 0xC7E0, fast, budget);
    }
}

#[test]
fn ctr_in_a_cache_register_matches_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    const BCTR: u32 = (19 << 26) | (0b10100 << 21) | (528 << 1);
    let mtctr_r3 = x_form(3, 0, 0, 467, false) | spr_field(9);
    for fast in [false, true] {
        for iterations in [1u64, 2, 17, 512] {
            counted_store_loop(&mut pair, fast, iterations);
        }
        // An indirect jump straight from the cache register (the low two bits dropped)
        let mut state = ThreadState {
            pc: CODE,
            ..Default::default()
        };
        state.gpr[3] = u64::from(CODE + 0x40) | 3;
        compare(&mut pair, &[mtctr_r3, BCTR], state, 0xBC7E, fast);
    }
}

/// Code-use journal (`super::usage`): a journaled block clears its byte right past the
/// prologue, where chained blocks enter too; an unjournaled block has no such store
#[test]
fn journaled_blocks_clear_their_byte_where_chained_blocks_enter() {
    let translate = |usage_mark: u64| {
        let interpreter: Interpreter<PagedMemory> = Interpreter::new();
        super::translate::translate(
            0x1000,
            // addi r3,r3,1 then a word with no handler
            |address| Some(if address == 0x1000 { 0x3863_0001 } else { 0 }),
            |word| {
                let (mnemonic, handler) = interpreter.lookup(word)?;
                Some(super::translate::Decoded {
                    mnemonic,
                    handler: handler as *const () as usize as u64,
                })
            },
            super::translate::Helpers {
                fallback: 0x1000,
                read: 0x2000,
                write: 0x3000,
                usage_mark,
            },
            true,
            true,
            false,
            &|_| None,
        )
        .expect("translated")
        .code
    };
    let entry = super::translate::PROLOGUE_BYTES as usize / 4;
    let clear = super::arm64::strb(super::arm64::ZR, 16, 0);
    let journaled = translate(0x0000_1234_5678_9abc);
    let mark = &journaled[entry..entry + 4];
    assert_eq!(mark[0], super::arm64::movz(true, 16, 0x9abc, 0));
    assert_eq!(mark[3], clear, "{mark:08x?}");
    assert!(!translate(0).contains(&clear));
}

#[test]
fn vr_and_fpr_register_caches_and_dot_loops_match_the_interpreter() {
    // Stresses LRU eviction (>10 VRs, >6 FPRs), loop register binding across GPR/FPR/VR,
    // `vmsum3fp128`/`vmsum4fp128` finite fast-path and NaN/Inf/overflow slow-path, and
    // interleaved FP/VMX loads & stores across page boundaries and mid-loop budget stops.
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x7EC1_F9E0);
    let dot3 = vector_instances(&decoder, "vmsum3fp128", &mut random, 1)[0];
    let dot4 = vector_instances(&decoder, "vmsum4fp128", &mut random, 1)[0];
    let madd = vector_instances(&decoder, "vmaddfp128", &mut random, 1)[0];
    let vadd = vector_instances(&decoder, "vaddfp128", &mut random, 1)[0];
    let fadd_seed = vector_instances(&decoder, "fadd", &mut random, 1)[0];
    let fmadd_seed = vector_instances(&decoder, "fmadd", &mut random, 1)[0];
    let bdnz =
        |back: u32| (16 << 26) | (0b10000 << 21) | (back.wrapping_neg().wrapping_mul(4) & 0xFFFC);

    for round in 0..240 {
        let mut program = Vec::new();
        for step in 0..8usize {
            let vd = 32 + ((step * 3 + round) % 14) as u8;
            let va = 32 + ((step * 5 + 1) % 14) as u8;
            let vb = 32 + ((step * 7 + 2) % 14) as u8;
            let op = match (step + round) % 4 {
                0 => vector_float_registers(dot4, "vmsum4fp128", vd, va, vb),
                1 => vector_float_registers(dot3, "vmsum3fp128", vd, va, vb),
                2 => vector_float_registers(madd, "vmaddfp128", vd, va, vb),
                _ => vector_float_registers(vadd, "vaddfp128", vd, va, vb),
            };
            program.push(op);
        }
        for step in 0..5u32 {
            let fd = 1 + ((step * 2 + round as u32) % 9);
            let fa = 1 + ((step * 3 + 1) % 9);
            let fb = 1 + ((step * 5 + 2) % 9);
            let fc = 1 + ((step * 7 + 3) % 9);
            let fop = if step % 2 == 0 {
                (fadd_seed & !((31 << 21) | (31 << 16) | (31 << 11)))
                    | (fd << 21)
                    | (fa << 16)
                    | (fb << 11)
            } else {
                (fmadd_seed & !((31 << 21) | (31 << 16) | (31 << 11) | (31 << 6)))
                    | (fd << 21)
                    | (fa << 16)
                    | (fb << 11)
                    | (fc << 6)
            };
            program.push(fop);
        }
        program.push(d_form(50, 1 + (round as u32 % 9), 8, 0));
        program.push(d_form(52, 1 + ((round as u32 + 3) % 9), 8, 16));
        program.push(d_form(14, 8, 8, 16));
        program.push(bdnz(program.len() as u32));

        let mut state = random_state(&mut random);
        let special = [
            1.0f32.to_bits(),
            (-0.5f32).to_bits(),
            0x7F7F_FFFF,
            2.0f32.to_bits(),
            0x7F80_0000,
            0x7F80_0123,
            0xFFC0_0456,
            0x0000_0001,
            0x8000_0000,
        ];
        for i in 0..14 {
            state.vr[32 + i] = vector_words(std::array::from_fn(|_| {
                if random.below(4) == 0 {
                    special[random.below(special.len() as u64) as usize]
                } else {
                    ((random.below(200) as f32 - 100.0) * 0.125).to_bits()
                }
            }));
        }
        state.gpr[8] = u64::from(DATA + 0x100 + (round as u32 % 4) * 0x3F8);
        state.ctr = [1u64, 2, 5, 24][round % 4];
        let budget = [4u64, 19, 10_000][round % 3];
        compare_budget_open(
            &mut pair,
            &program,
            state,
            random.next(),
            round % 3 != 0,
            budget,
        );
    }
}

#[test]
#[ignore = "local 3D bone-skinning VMX128 loop microbenchmark; run in release mode"]
fn benchmark_vmx128_skinning_loop() {
    use crate::memory::FlatMemory;
    use std::{hint::black_box, time::Instant};
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x5C14_1280);
    let dot4 = vector_instances(&decoder, "vmsum4fp128", &mut random, 1)[0];
    let madd = vector_instances(&decoder, "vmaddfp128", &mut random, 1)[0];
    let vadd = vector_instances(&decoder, "vaddfp128", &mut random, 1)[0];
    let bdnz =
        |back: u32| (16 << 26) | (0b10000 << 21) | (back.wrapping_neg().wrapping_mul(4) & 0xFFFC);

    let body = [
        vector_float_registers(dot4, "vmsum4fp128", 40, 32, 36),
        vector_float_registers(dot4, "vmsum4fp128", 41, 33, 36),
        vector_float_registers(dot4, "vmsum4fp128", 42, 34, 36),
        vector_float_registers(dot4, "vmsum4fp128", 43, 35, 36),
        vector_float_registers(madd, "vmaddfp128", 40, 37, 38),
        vector_float_registers(madd, "vmaddfp128", 41, 37, 38),
        vector_float_registers(madd, "vmaddfp128", 42, 37, 38),
        vector_float_registers(madd, "vmaddfp128", 43, 37, 38),
        vector_float_registers(vadd, "vaddfp128", 36, 40, 39),
        vector_float_registers(vadd, "vaddfp128", 40, 40, 41),
        vector_float_registers(vadd, "vaddfp128", 42, 42, 43),
        vector_float_registers(vadd, "vaddfp128", 36, 40, 42),
    ];
    let mut program = body.to_vec();
    program.push(bdnz(body.len() as u32));
    program.push(SC);

    let mut memory = FlatMemory::new(CODE, PAGE as usize);
    for (i, &w) in program.iter().enumerate() {
        memory.write_u32(CODE + i as u32 * 4, w).unwrap();
    }
    let mut jit = Jit::new();
    assert!(jit.enabled(), "requires native AArch64 JIT");
    const ITERS: u64 = 300_000;
    let mut state = ThreadState {
        pc: CODE,
        ctr: 100,
        vscr: 1 << 16,
        ..Default::default()
    };
    for r in 32..=43 {
        state.vr[r] = vector_words([
            0.5f32.to_bits(),
            0.25f32.to_bits(),
            0.125f32.to_bits(),
            1.0f32.to_bits(),
        ]);
    }
    jit.run(&mut state, &mut memory, 10_000);
    let stats = jit.statistics();
    let mut samples = Vec::new();
    for _ in 0..7 {
        state.pc = CODE;
        state.ctr = ITERS;
        state.vr[36] = vector_words([1.0f32.to_bits(); 4]);
        let began = Instant::now();
        let (_, exit) = jit.run(&mut state, &mut memory, ITERS * 13 + 10);
        samples.push(began.elapsed().as_secs_f64() * 1e9 / (ITERS * 12) as f64);
        assert_eq!(exit, Some(Exit::SystemCall { level: 0 }));
        black_box(&state);
    }
    samples.sort_by(f64::total_cmp);
    eprintln!(
        "VMX128_SKINNING_LOOP median_ns_per_op={:.3} main_words={} code_bytes={}",
        samples[3], stats.main_words, stats.code_bytes
    );
}

#[test]
fn split_reservation_includes_only_crossing_conditional_veneers() {
    use super::arm64::Branch::{Always, Condition};
    let translation = super::translate::Translation {
        code: vec![0; 8],
        instructions: 4,
        main_words: 4,
        memory_words: 0,
        memory_accesses: 0,
        fault_sites: vec![],
        far_jumps: vec![],
        pending_links: vec![],
        cold_start: 5,
        branches: vec![
            (0, 6, Condition(0)),
            (1, 2, Condition(0)),
            (2, 5, Always),
            (5, 0, Condition(1)),
            (6, 0, Always),
        ],
    };
    let sizes = super::split_bytes(&translation);
    assert_eq!(sizes, (24, 16));
    let block = super::place_split(&translation, 0x1000, 0x30_0000);
    assert_eq!(sizes, (block.hot.len() * 4, block.cold.len() * 4));
}
