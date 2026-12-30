// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Differential tests: every natively translated instruction against the interpreter, on
//! random register values and on addresses at page edges, in unmapped pages and in pages
//! holding code — the whole thread state and the data memory must match.

use super::Jit;
use crate::interpreter::{Exit, Interpreter};
use crate::memory::{FastTables, Memory, MemoryFault};
use crate::state::{ThreadState, Xer, YIELD_HINT};

mod compare_branch;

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
    last_store_fault: Option<u32>,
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
            last_store_fault: None,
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

    /// Compare the complete data region in guest order. Physical pages are shuffled.
    fn data_pages(&self) -> impl Iterator<Item = &[u8]> {
        (DATA..MAPPED).step_by(PAGE as usize).map(|address| {
            let start = self.translate(address, false).unwrap();
            &self.physical[start..start + PAGE as usize]
        })
    }
}

#[test]
fn data_pages_cover_every_byte_in_guest_order() {
    let mut memory = PagedMemory::new(false);
    let mut random = Random(0xDA7A);
    let data: Vec<_> = (DATA..MAPPED).map(|_| random.next() as u8).collect();
    memory.fill(DATA, &data);
    assert!(memory.data_pages().flatten().eq(&data));
    memory.write(MAPPED - 1, &[!data[data.len() - 1]]).unwrap();
    assert!(!memory.data_pages().flatten().eq(&data));
}

impl Memory for PagedMemory {
    fn store_faulted(&mut self, address: u32, _: u64) -> bool {
        self.last_store_fault = Some(address);
        false
    }

    // Exercise native LR/SC in the differential tests on LSE hosts.
    fn tracks_reservations(&self) -> bool {
        false
    }

    fn reservation_address(&self, address: u32) -> u32 {
        self.translate(address, false)
            .map_or(address, |offset| offset as u32)
    }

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
    state.time_base = crate::state::TimeBase::fixed(random.interesting());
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
    _engines: crate::test_engines::Engines,
}

impl Pair {
    /// None on hosts without the JIT
    fn new() -> Option<Self> {
        Self::with(crate::test_engines::shared())
    }

    /// For comparing reservations: no other test runs an engine meanwhile
    fn exclusive() -> Option<Self> {
        Self::with(crate::test_engines::exclusive())
    }

    fn with(engines: crate::test_engines::Engines) -> Option<Self> {
        let _engines = crate::test_engines::shared();
        let jit = Jit::new();
        jit.enabled().then(|| Self {
            jit,
            interpreter: Interpreter::new(),
            _engines: engines,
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
        jit_memory.data_pages().eq(interpreter_memory.data_pages()),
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
fn unsigned_zero_compares_preserve_so_and_branch_flags() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xC011);
    for wide in [0, 1] {
        for value in [0, 1, 1 << 32, u64::MAX] {
            for so in [false, true] {
                let mut state = random_state(&mut random);
                state.gpr[3] = value;
                state.xer.so = so;
                let cmp = d_form(10, (6 << 2) | wide, 3, 0);
                for bit in 24..28 {
                    let branch = (16 << 26) | (12 << 21) | (bit << 16) | 8;
                    let program = [cmp, branch, d_form(14, 4, 0, 1)];
                    compare(&mut pair, &program, state.clone(), random.next(), true);
                }
            }
        }
    }
}

#[test]
fn integer_comparisons_follow_xer_across_hooks_and_handlers() {
    use super::CallAnswer;
    use crate::state::cr;

    for fast in [false, true] {
        let Some(mut pair) = Pair::new() else { return };
        let mut memory = PagedMemory::new(fast);
        let program = [
            d_form(11, 0, 3, 0), // cmpwi cr0,r3,0
            SC,
            d_form(10, 6 << 2, 3, 0),                   // cmplwi cr6,r3,0
            x_form(4, 0, 0, 467, false) | spr_field(1), // mtxer r4
            d_form(11, 7 << 2, 3, 0),                   // cmpwi cr7,r3,0
            SC,
        ];
        for (i, word) in program.into_iter().enumerate() {
            memory.write_u32(CODE + 4 * i as u32, word).unwrap();
        }
        for initial in [false, true] {
            for (value, signed, unsigned) in [
                (u64::MAX, cr::LT, cr::GT),
                (0, cr::EQ, cr::EQ),
                (1, cr::GT, cr::GT),
            ] {
                let mut state = ThreadState {
                    pc: CODE,
                    ..Default::default()
                };
                state.xer.so = initial;
                state.gpr[3] = value;
                state.gpr[4] = state.xer.to_bits();
                let mut hook = |s: &mut ThreadState, _: &mut PagedMemory, site| {
                    if site == CODE + 4 {
                        s.xer.so = !initial;
                        CallAnswer::Continue
                    } else {
                        CallAnswer::EndSlice
                    }
                };
                let count = program.len() as u64;
                assert_eq!(
                    pair.jit
                        .run_with_calls(&mut state, &mut memory, count, Some(&mut hook)),
                    (count, None)
                );
                let so = if initial { cr::SO } else { 0 };
                assert_eq!(state.cr_field(0), signed | so);
                assert_eq!(state.cr_field(6), unsigned | (so ^ cr::SO));
                assert_eq!(state.cr_field(7), signed | so);
                assert_eq!(state.xer.so, initial);
            }
        }
    }
}

#[test]
fn branches_on_each_cr_bit_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xBC32);
    for bit in 0..32 {
        // crnor bit,bit,bit toggles the tested bit without setting host flags.
        // Take the branch once and fall through on the second iteration.
        let toggle = (19 << 26) | (bit << 21) | (bit << 16) | (bit << 11) | (33 << 1);
        for (bo, initial) in [(4, true), (12, false)] {
            let mut state = random_state(&mut random);
            state.set_cr_bit(bit, initial);
            let branch = (16 << 26) | (bo << 21) | (bit << 16) | 0xFFFC;
            // LK = 0 stays in the loop. LK = 1 ends the block and updates LR.
            for link in [0, 1] {
                let program = [toggle, branch | link];
                compare(&mut pair, &program, state.clone(), random.next(), true);
            }
        }
    }
}

#[test]
fn conditional_links_stop_at_the_budget_before_entering_a_cached_target() {
    // bcl and bclrl both write LR, even when the branch falls through.
    let branch_if_true = (12 << 21) | 1;
    for opcode in [(16 << 26) | 8, (19 << 26) | (16 << 1)] {
        let Some(mut pair) = Pair::new() else { return };
        let mut memory = PagedMemory::new(true);
        let branch: u32 = opcode | branch_if_true;
        memory.fill(CODE, &branch.to_be_bytes());
        memory.fill(CODE + 4, &SC.to_be_bytes());
        memory.fill(CODE + 8, &SC.to_be_bytes());
        // First populate both targets, then stop exactly at the branch.
        for budget in [2, 1] {
            for taken in [false, true] {
                let mut state = ThreadState {
                    pc: CODE,
                    lr: u64::from(CODE + 8) | 3,
                    ..ThreadState::default()
                };
                state.set_cr_bit(0, taken);
                let mut reference = state.clone();
                let expected = pair.interpreter.run(&mut reference, &mut memory, budget);
                assert_eq!(pair.jit.run(&mut state, &mut memory, budget), expected);
                assert_states_match("conditional link at budget", &state, &reference);
            }
        }
    }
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
    check_code_store(0x9083_0010, 0x6000_0000, 0x6000_0000); // stw r4,0x10(r3)
}

#[test]
fn shifted_vector_stores_into_code_change_the_epoch() {
    check_code_store(0x7C23_250E, 0x11, 0xFF00_0000); // stvlx v1,r3,r4
    check_code_store(0x7C23_254E, 0x13, 0x0000_00FF); // stvrx v1,r3,r4
}

fn check_code_store(store: u32, r4: u64, expected: u32) {
    let mut memory = PagedMemory::new(true);
    memory.write_u32(CODE, store).unwrap();
    memory.write_u32(CODE + 4, SC).unwrap();
    memory.write_u32(CODE + 0x10, u32::MAX).unwrap();
    let mut state = ThreadState {
        pc: CODE,
        ..ThreadState::default()
    };
    state.gpr[3] = CODE as u64;
    state.gpr[4] = r4;
    let mut jit = Jit::<PagedMemory>::new();
    if !jit.enabled() {
        return;
    }
    let epoch = memory.code_epoch();
    let faults = crate::fastmem::faults();
    jit.run(&mut state, &mut memory, 10);
    assert_ne!(memory.code_epoch(), epoch);
    assert_eq!(memory.read_u32(CODE + 0x10).unwrap(), expected);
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
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
fn fastmem_fault_address_belongs_to_the_executing_memory() {
    let _engines = crate::test_engines::shared();
    let mut first = PagedMemory::new(true);
    let second = PagedMemory::new(true);
    let mut jit = Jit::<PagedMemory>::new();
    if !jit.enabled() || first.fastmem.is_none() || second.fastmem.is_none() {
        return;
    }
    // A protected code page sends this store through the real signal handler.
    first.write_u32(CODE, d_form(36, 4, 3, 16)).unwrap(); // stw r4,16(r3)
    first.write_u32(CODE + 4, SC).unwrap();
    let mut state = ThreadState {
        pc: CODE,
        ..Default::default()
    };
    state.gpr[3] = u64::from(CODE);
    state.gpr[4] = 42;
    jit.run(&mut state, &mut first, 10);
    assert_eq!(first.read_u32(CODE + 16).unwrap(), 42);
    assert_eq!(first.last_store_fault, Some(CODE + 16));
}

#[test]
fn counted_hint_before_mode_change_retires_once() {
    use crate::state::msr;
    let Some(mut pair) = Pair::new() else { return };
    pair.jit.count_yield_hints(true);
    let mut memory = PagedMemory::new(true);
    let mtmsrd = x_form(3, 0, 0, 178, false);
    for (i, word) in [YIELD_HINT, mtmsrd, 0x4c00_012c, SC]
        .into_iter()
        .enumerate()
    {
        memory.write_u32(CODE + 4 * i as u32, word).unwrap();
    }
    let mut state = ThreadState {
        pc: CODE,
        retired_instructions: 100,
        yield_hints: 2,
        ..Default::default()
    };
    state.gpr[3] = msr::SF;
    // The remaining instruction after mtmsrd is isync. The system call must wait.
    let result = pair.jit.run(&mut state, &mut memory, 3);
    assert_eq!(result, (3, None));
    assert!(state.sixty_four_bit());
    assert_eq!(state.pc, CODE + 12);
    assert_eq!(state.yield_hints, 3);
    assert_eq!(state.retired_instructions, 103);
}

#[test]
fn counted_hint_loops_match_interpreter_at_budget_edges() {
    for ctr in [false, true] {
        let Some(mut pair) = Pair::new() else { return };
        pair.jit.count_yield_hints(true);
        let mut memory = PagedMemory::new(true);
        let mut code = vec![0x7c21_0b78]; // or r1,r1,r1
        code.extend([YIELD_HINT; 8]);
        if ctr {
            code.push(0x4200_ffe0); // bdnz -32
        } else {
            code.extend([d_form(13, 11, 11, 0xffff), 0x4082_ffdc]); // addic. and bne
        }
        let turn = code.len() as u64 - 1; // Exclude the one-time preheader.
        code.extend([0x7c42_1378, SC]);
        for (i, word) in code.into_iter().enumerate() {
            memory.write_u32(CODE + 4 * i as u32, word).unwrap();
        }
        for initial in [3, 4, 5] {
            for budget in [
                turn,
                1 + turn,
                2 + turn,
                1 + 2 * turn,
                3 * turn,
                1 + 3 * turn,
                2 + 3 * turn,
                6 * turn,
            ] {
                let mut expected = ThreadState {
                    pc: CODE,
                    ctr: initial,
                    cr: 0x1234_5678,
                    retired_instructions: 777,
                    yield_hints: 9,
                    ..Default::default()
                };
                expected.gpr[11] = initial;
                expected.xer.so = true;
                let mut actual = expected.clone();
                let (ran, exit) = pair.jit.run(&mut actual, &mut memory, budget);
                if budget <= 1 + (initial - 1) * turn {
                    let iterations = (budget - 1).div_ceil(turn);
                    assert_eq!(ran, 1 + iterations * turn);
                    assert_eq!(actual.pc, CODE + 4);
                    assert_eq!(actual.yield_hints, 9 + 8 * iterations);
                }
                assert!(ran > 0);
                let mut last = None;
                for _ in 0..ran {
                    last = pair.interpreter.step(&mut expected, &mut memory);
                    if last == Some(Exit::Yield) {
                        expected.yield_hints += 1;
                    }
                }
                assert_eq!(exit, last);
                assert_eq!(actual.yield_hints, expected.yield_hints);
                assert_states_match("spin countdown", &actual, &expected);
            }
        }
    }
}

#[test]
fn counted_hints_preserve_loop_entries_and_budget() {
    let mut memory = PagedMemory::new(true);
    // Two hints once, then eight per iteration. The back edge enters the run.
    for i in 0..10 {
        memory.write_u32(CODE + 4 * i, YIELD_HINT).unwrap();
    }
    memory.write_u32(CODE + 40, 0x4200_FFE0).unwrap(); // bdnz -32
    memory.write_u32(CODE + 44, SC).unwrap();
    let mut jit = Jit::<PagedMemory>::new();
    if !jit.enabled() {
        return;
    }
    jit.count_yield_hints(true);
    let mut state = ThreadState {
        pc: CODE,
        ctr: 3,
        ..Default::default()
    };
    state.gpr[31] = u64::MAX;
    // The branch ends the first block one instruction past the budget.
    let (ran, exit) = jit.run(&mut state, &mut memory, 10);
    assert_eq!(exit, None);
    assert_eq!((ran, state.pc, state.yield_hints), (11, CODE + 8, 10));
    let (ran, exit) = jit.run(&mut state, &mut memory, 19);
    assert!(matches!(
        exit,
        Some(crate::interpreter::Exit::SystemCall { .. })
    ));
    assert_eq!((ran, state.ctr, state.yield_hints), (19, 0, 26));
    assert_eq!(state.gpr[31], u64::MAX);
}

#[test]
fn counted_and_reported_yield_hints_retire_one_instruction_each() {
    // loop: addi r3,r3,1 ; or r31,r31,r31 ; b loop — a spin that never leaves
    let mut memory = PagedMemory::new(true);
    memory.write_u32(CODE, d_form(14, 3, 3, 1)).unwrap();
    memory.write_u32(CODE + 4, YIELD_HINT).unwrap();
    memory.write_u32(CODE + 8, 0x4BFF_FFF8).unwrap();
    let iterations = 100;
    let budget = iterations * 3;
    // Each reported hint ends the run, then the caller resumes at the branch.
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
        assert!(ran > 0);
        steps += ran;
        if exit == Some(crate::interpreter::Exit::Yield) {
            hints += 1;
        } else {
            assert_eq!(exit, None);
        }
    }
    assert_eq!((steps, hints), (budget, iterations));
    // Counted: one run, the hints in the state
    let mut counted = Jit::<PagedMemory>::new();
    counted.count_yield_hints(true);
    let mut other = ThreadState {
        pc: CODE,
        ..ThreadState::default()
    };
    let (ran, exit) = counted.run(&mut other, &mut memory, budget);
    assert_eq!(exit, None);
    assert_eq!((ran, other.yield_hints), (budget, hints));
    assert_eq!((other.retired_instructions, other.pc), (budget, CODE));
    assert_states_match("counted and reported hints", &other, &state);
    assert_eq!(other.gpr[3], other.yield_hints, "one addi a hint");
    assert_eq!(other.gpr[31], 0, "the hint changes no register");
}

#[test]
fn cached_indirect_target_requires_budget_after_the_entire_block() {
    let _engines = crate::test_engines::shared();
    let mut jit = Jit::<Linear>::new();
    if !jit.enabled() {
        return;
    }
    let mut memory = Linear::new();
    let target = CODE + 8;
    memory.write_u32(CODE, 0x3863_0001).unwrap(); // addi r3,r3,1
    memory.write_u32(CODE + 4, 0x4e80_0020).unwrap(); // blr
    memory.write_u32(target, SC).unwrap();
    // Warm both slots, then hit the target with zero, negative and
    // positive remaining budget. The SC makes an extra dispatch visible.
    for budget in [3, 2, 1, 3] {
        let mut state = ThreadState {
            pc: CODE,
            lr: u64::from(target) | 3,
            retired_instructions: 100,
            ..Default::default()
        };
        let result = jit.run(&mut state, &mut memory, budget);
        assert_eq!(state.gpr[3], 1);
        if budget > 2 {
            assert_eq!(result, (3, Some(Exit::SystemCall { level: 0 })));
        } else {
            assert_eq!(result, (2, None));
            assert_eq!(state.pc, target);
        }
        assert_eq!(state.retired_instructions, 100 + result.0);
    }
}

#[test]
fn fastmem_budget_stops_on_zero_or_borrow_and_survives_helper_returns() {
    let _engines = crate::test_engines::shared();
    let mut jit = Jit::<Linear>::new();
    if !jit.enabled() {
        return;
    }
    let mut memory = Linear::new();
    // A one-instruction prefix, an increment with a counted loop, then
    // a system call and another increment reached by a direct link.
    let code = [
        0x3860_0000,
        0x3863_0001,
        0x4200_FFFC,
        0x4800_0004, // Start the syscall in its own block for an exact count.
        SC,
        0x3863_0001,
        0x4800_0004,
        SC,
    ];
    for (i, word) in code.into_iter().enumerate() {
        memory.write_u32(CODE + 4 * i as u32, word).unwrap();
    }
    for (budget, steps, iterations) in [(1, 3, 1), (3, 3, 1), (4, 5, 2), (5, 5, 2)] {
        let mut state = ThreadState {
            pc: CODE,
            ctr: 3,
            retired_instructions: 100,
            ..Default::default()
        };
        assert_eq!(jit.run(&mut state, &mut memory, budget), (steps, None));
        assert_eq!(state.retired_instructions, 100 + steps);
        assert_eq!((state.pc, state.gpr[3]), (CODE + 4, iterations));
        let mut calls = Vec::new();
        let mut hook = |s: &mut ThreadState, _: &mut Linear, site| {
            calls.push((site, s.retired_instructions));
            super::CallAnswer::Continue
        };
        // The helper sees the absolute count. The linked target passes
        // the budget by one and must return before the final system call.
        let result = jit.run_with_calls(&mut state, &mut memory, 10 - steps, Some(&mut hook));
        assert_eq!(result, (11 - steps, None));
        assert_eq!(calls, [(CODE + 16, 108)]);
        assert_eq!((state.pc, state.gpr[3]), (CODE + 28, 4));
        assert_eq!(state.retired_instructions, 111);
    }
}

#[test]
fn the_loop_budget_includes_the_preheader() {
    let Some(mut pair) = Pair::new() else { return };
    let mut memory = PagedMemory::new(true);
    for (i, word) in [0x3860_0000, 0x3863_0001, 0x4200_FFFC, SC]
        .into_iter()
        .enumerate()
    {
        memory.write_u32(CODE + 4 * i as u32, word).unwrap();
    }
    // One addi before the loop, then two instructions per iteration.
    // Check the exact stop and resume PC, not just the final instruction count.
    for (budget, iterations) in [(3, 1), (4, 2), (5, 2), (6, 3)] {
        let mut state = ThreadState {
            pc: CODE,
            ctr: 5,
            retired_instructions: 100,
            ..Default::default()
        };
        let steps = 1 + 2 * iterations;
        assert_eq!(pair.jit.run(&mut state, &mut memory, budget), (steps, None));
        assert_eq!(state.retired_instructions, 100 + steps);
        assert_eq!(state.pc, CODE + 4);
        assert_eq!((state.gpr[3], state.ctr), (iterations, 5 - iterations));
        assert_eq!(pair.jit.run(&mut state, &mut memory, 2), (2, None));
        assert_eq!(state.pc, CODE + 4);
        assert_eq!((state.gpr[3], state.ctr), (iterations + 1, 4 - iterations));
    }
}

#[test]
fn forward_branch_to_a_loop_head_cannot_reuse_a_previous_pass_label() {
    let Some(mut pair) = Pair::new() else { return };
    // beq head; addi r4,r4,1; head: addi r3,r3,1; bdnz head; sc
    let program = [0x4182_0008, 0x3884_0001, 0x3863_0001, 0x4200_fffc, SC];
    for taken in [false, true] {
        let mut state = ThreadState {
            pc: CODE,
            ctr: 3,
            ..Default::default()
        };
        state.set_cr_bit(2, taken);
        for budget in [1, 3, 5, 16] {
            compare_budget_open(&mut pair, &program, state.clone(), 42, true, budget);
        }
    }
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

/// A loop head keeps what is known flushed on the way in (`translate::LoopEntry::flushed`): a
/// float result made before the loop and only read in it is not flushed again; a loop writing
/// it otherwise (vor128 of denormals) breaks the assumption at its branch back and the block
/// is translated without it. Denormal lanes scaled by 2^100 tell a flushed operand from one
/// that is not
#[test]
fn a_float_result_made_before_a_loop_stays_flushed_in_it_unless_the_loop_writes_it() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0xF145_4ED);
    let op = |random: &mut Random, mnemonic: &str, d: u8, a: u8, b: u8| {
        let seed = vector_instances(&decoder, mnemonic, random, 1)[0];
        vector_float_registers(seed, mnemonic, d, a, b)
    };
    let bdnz =
        |back: u32| (16 << 26) | (0b10000 << 21) | (back.wrapping_neg().wrapping_mul(4) & 0xFFFC);
    const DENORMALS: [u32; 4] = [0x0040_0000, 0x8000_0005, 0x3F80_0000, 0x0000_0001];
    const SCALE: [u32; 4] = [0x7180_0000; 4];
    for rewrites in [false, true] {
        for nj in [0, 1 << 16] {
            // v30 = v20 - 0 (flushed with NJ); loop: v31 = v30 * 2^100, v32 += v31,
            // then (rewrites) v30 = v20 as it is
            let mut program = vec![op(&mut random, "vsubfp128", 30, 20, 21)];
            let mut body = vec![
                op(&mut random, "vmulfp128", 31, 30, 23),
                op(&mut random, "vaddfp128", 32, 32, 31),
            ];
            if rewrites {
                body.push(op(&mut random, "vor128", 30, 20, 20));
            }
            let length = body.len() as u32;
            program.extend(body);
            program.push(bdnz(length));
            let mut state = random_state(&mut random);
            state.vscr = nj;
            state.vr[20] = vector_words(DENORMALS);
            state.vr[21] = 0;
            state.vr[23] = vector_words(SCALE);
            state.vr[32] = 0;
            state.ctr = 3;
            compare_budget_open(&mut pair, &program, state, random.next(), true, 1000);
        }
    }
}

/// Whole words of flushed VRs are flushed too (`all_flushed`): copies, word splats, merges
/// and word permutes of a float result need no flush where a float operation reads them; of a
/// VR as the state has it (denormal lanes) they still do. Scaling by 2^100 tells them apart
#[test]
fn word_moves_of_flushed_vrs_stay_flushed_and_others_do_not() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x5917_7ED);
    let op = |random: &mut Random, mnemonic: &str, d: u8, a: u8, b: u8| {
        let seed = vector_instances(&decoder, mnemonic, random, 1)[0];
        vector_float_registers(seed, mnemonic, d, a, b)
    };
    const DENORMALS: [u32; 4] = [0x0040_0000, 0x8000_0005, 0x0000_0001, 0x8040_0000];
    const SCALE: [u32; 4] = [0x7180_0000; 4];
    for mover in [
        "vor128",
        "vspltw128",
        "vmrghw128",
        "vmrglw128",
        "vpermwi128",
    ] {
        for (made, source) in [(true, 30u8), (false, 20)] {
            for nj in [0, 1 << 16] {
                // v30 = v20 - 0 (flushed with NJ); v33 = moved v30 or v20; v34 = v33 * 2^100
                let mut program = Vec::new();
                if made {
                    program.push(op(&mut random, "vsubfp128", 30, 20, 21));
                }
                let moved = if matches!(mover, "vspltw128" | "vpermwi128") {
                    // VD128 and VB128 only: the A field holds the element / permute control
                    let seed = vector_instances(&decoder, mover, &mut random, 1)[0];
                    with_register(with_register(seed, &VD128, 33), &VB128, source)
                } else {
                    op(&mut random, mover, 33, source, source)
                };
                let decoded = decoder.decode(moved).expect("mover decodes");
                assert_eq!(decoded.opcode.mnemonic, mover);
                program.push(moved);
                program.push(op(&mut random, "vmulfp128", 34, 33, 23));
                let mut state = random_state(&mut random);
                state.vscr = nj;
                state.vr[20] = vector_words(DENORMALS);
                state.vr[21] = 0;
                state.vr[23] = vector_words(SCALE);
                compare_budget_open(&mut pair, &program, state, random.next(), true, 1000);
            }
        }
    }
}

/// Float compares read denormals as ±0 in non-Java mode (AltiVec PEM 3.2.1) as the
/// interpreter does: operands as the state has them and a float result (flushed already)
#[test]
fn float_compares_flush_denormal_operands_as_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0xC0_3F1);
    const DENORMALS: [u32; 4] = [0x0000_0001, 0x8000_0001, 0x0040_0000, 0x3F80_0000];
    for mnemonic in [
        "vcmpeqfp",
        "vcmpgefp",
        "vcmpgtfp",
        "vcmpeqfp128",
        "vcmpgefp128",
        "vcmpgtfp128",
    ] {
        let high = mnemonic.ends_with("128");
        let (d, a, b) = if high { (40, 41, 42) } else { (3, 1, 2) };
        for made in [false, true] {
            for nj in [0, 1 << 16] {
                for word in vector_instances(&decoder, mnemonic, &mut random, 2) {
                    let word = vector_float_registers(word, mnemonic, d, a, b);
                    assert_eq!(decoder.decode(word).unwrap().opcode.mnemonic, mnemonic);
                    let mut program = Vec::new();
                    if made {
                        // vA = vA - 0: a float result, known flushed to the compare
                        let sub = if high { "vsubfp128" } else { "vsubfp" };
                        let seed = vector_instances(&decoder, sub, &mut random, 1)[0];
                        program.push(vector_float_registers(seed, sub, a, a, b));
                    }
                    program.push(word);
                    let mut state = random_state(&mut random);
                    state.vscr = nj;
                    state.vr[a as usize] = vector_words(DENORMALS);
                    state.vr[b as usize] = 0;
                    compare_budget_open(&mut pair, &program, state, random.next(), true, 100);
                }
            }
        }
    }
}

/// A loop block with VMX float operations flushes by FPCR.FZ (`translate::Flush::Hardware`):
/// underflow detected before rounding as the PEM's (3.2.4.6) and the interpreter's.
/// (1 - 2^-24) * 2^-126 rounds up to 2^-126 and is zero in non-Java mode: the software flush
/// (deciding on the rounded value) gives 2^-126, so this also shows the block flushes by
/// hardware
#[test]
fn a_loop_block_flushing_by_hardware_underflows_before_rounding() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0xF2_0001);
    let bdnz =
        |back: u32| (16 << 26) | (0b10000 << 21) | (back.wrapping_neg().wrapping_mul(4) & 0xFFFC);
    const BELOW_ONE: [u32; 4] = [0x3F7F_FFFF; 4];
    const SMALLEST_NORMAL: [u32; 4] = [0x0080_0000; 4];
    for nj in [0, 1 << 16] {
        for multiply in ["vmulfp128", "vmaddfp128"] {
            // v30 = v20 * v21 (+ v30 = 0 for the multiply-add), in a loop
            let seed = vector_instances(&decoder, multiply, &mut random, 1)[0];
            let program = vec![vector_float_registers(seed, multiply, 30, 20, 21), bdnz(1)];
            let mut state = random_state(&mut random);
            state.vscr = nj;
            state.vr[20] = vector_words(BELOW_ONE);
            state.vr[21] = vector_words(SMALLEST_NORMAL);
            state.vr[30] = 0;
            state.ctr = 2;
            compare_budget_open(&mut pair, &program, state, random.next(), true, 100);
        }
    }
}

/// FPCR.FZ set by a block flushing by hardware does not reach scalar float in a block chained
/// to after it (`Emitter::float_mode_at_entry`): a denormal double sum stays denormal. The
/// scalar block lies past the loop block's float scan (64 instructions) and is entered again
/// through the chain on every round (r6 rounds, then sc)
#[test]
fn scalar_float_after_a_block_flushing_by_hardware_keeps_denormals() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0xF2_0002);
    let bdnz =
        |back: u32| (16 << 26) | (0b10000 << 21) | (back.wrapping_neg().wrapping_mul(4) & 0xFFFC);
    // b by `offset` instructions (I form: primary 18)
    let branch = |offset: i32| (18 << 26) | ((offset * 4) as u32 & 0x03FF_FFFC);
    const NOP: u32 = 0x6000_0000;
    const SCALAR_AT: usize = 80;
    let vadd = vector_instances(&decoder, "vaddfp128", &mut random, 1)[0];
    let fadd = vector_instances(&decoder, "fadd", &mut random, 1)[0];
    // 0: v30 = v20 + v21 in a loop; 2: on to the scalar block
    let mut program = vec![
        vector_float_registers(vadd, "vaddfp128", 30, 20, 21),
        bdnz(1),
    ];
    program.push(branch((SCALAR_AT - program.len()) as i32));
    program.resize(SCALAR_AT, NOP);
    // f1 = f1 + f2 (f2 the smallest denormal double), CTR = 2 again; r6 -= 1, back to the
    // loop while r6 != 0 (bc 4,2: CR0[EQ] clear), then the sc after the program
    program.push(vector_float_registers(fadd, "fadd", 1, 1, 2));
    program.push(d_form(14, 5, 0, 2));
    program.push(x_form(5, 0, 0, 467, false) | spr_field(9));
    program.push(d_form(14, 6, 6, 0xFFFF));
    program.push(d_form(11, 0, 6, 0));
    let back = -(program.len() as i32) * 4;
    program.push((16 << 26) | (4 << 21) | (2 << 16) | (back as u32 & 0xFFFC));
    for nj in [0, 1 << 16] {
        let mut state = random_state(&mut random);
        state.vscr = nj;
        state.vr[20] = vector_words([0x3F80_0000; 4]);
        state.vr[21] = vector_words([0x0000_0001; 4]);
        state.fpr[1] = 0.0;
        state.fpr[2] = f64::from_bits(1);
        state.ctr = 2;
        state.gpr[6] = 3;
        compare_budget_open(&mut pair, &program, state, random.next(), true, 400);
    }
}

/// A loop of more instructions than a block holds (`translate::MAX_LOOP_BLOCK_INSTRUCTIONS`)
/// over more VRs than the cache holds runs in one block, evicting by next use: results, steps
/// and stops as the interpreter's (Far Cry 3's job loop is 84 instructions over ~40 VRs)
#[test]
fn a_loop_longer_than_a_block_matches_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x84_100B);
    let kinds = ["vaddfp128", "vsubfp128", "vmulfp128", "vmaddfp128"];
    let bdnz =
        |back: u32| (16 << 26) | (0b10000 << 21) | (back.wrapping_neg().wrapping_mul(4) & 0xFFFC);
    for round in 0..24 {
        let length = 70 + random.below(40) as usize;
        let mut program = Vec::new();
        for _ in 0..length {
            let kind = kinds[random.below(kinds.len() as u64) as usize];
            let word = vector_instances(&decoder, kind, &mut random, 1)[0];
            let register = |random: &mut Random| 20 + random.below(40) as u8;
            program.push(vector_float_registers(
                word,
                kind,
                register(&mut random),
                register(&mut random),
                register(&mut random),
            ));
        }
        program.push(bdnz(length as u32));
        let mut state = random_state(&mut random);
        state.vscr = (round % 2) << 16;
        state.ctr = [1u64, 3, 20][round as usize % 3];
        let budget = [17u64, 150, 100_000][round as usize % 3];
        compare_budget_open(&mut pair, &program, state, random.next(), true, budget);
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
fn integer_move_aliases_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xC0F1);
    for (source, target) in [(0, 3), (3, 0), (3, 1), (1, 31), (31, 4), (7, 7), (31, 31)] {
        let mut state = random_state(&mut random);
        state.gpr[source as usize] = 0x1234_5678_8000_0000;
        // A zero base means zero for addi, but r0 for the logical forms.
        for word in [
            d_form(14, target, source, 0),
            d_form(15, target, source, 0),
            d_form(24, source, target, 0),
            d_form(25, source, target, 0),
            d_form(26, source, target, 0),
            d_form(27, source, target, 0),
            d_form(28, source, target, 0), // andi. clears the result
            x_form(source, target, source, 28, true),
            x_form(source, target, source, 444, true),
            x_form(source, target, source, 444, false), // includes the yield hint
        ] {
            compare(&mut pair, &[word], state.clone(), random.next(), true);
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
fn pinned_gprs_cross_syscalls_in_both_directions() {
    use super::CallAnswer;
    let _engines = crate::test_engines::shared();
    check(PagedMemory::new(false));
    check(PagedMemory::new(true));
    // Exercise native fastmem links on hosts with larger pages too.
    check(Linear::new());

    fn check<M: Memory>(mut memory: M) {
        let mut jit = Jit::<M>::new();
        if !jit.enabled() {
            return;
        }
        let program = [
            d_form(14, 1, 1, 4),
            d_form(14, 31, 31, 8),
            d_form(14, 11, 11, 6),
            d_form(14, 3, 3, 7),
            d_form(14, 10, 10, 9),
            d_form(14, 9, 9, 10),
            0x4800_0005, // bl +4
            SC,
            d_form(14, 1, 1, 1),
            d_form(14, 31, 31, 2),
            d_form(14, 11, 11, 3),
            d_form(14, 3, 3, 4),
            d_form(14, 10, 10, 5),
            d_form(14, 9, 9, 6),
            x_form(6, 0, 0, 339, false) | spr_field(8), // mflr r6
            SC,
        ];
        let first_call = CODE + 4 * program.iter().position(|&word| word == SC).unwrap() as u32;
        for (i, word) in program.into_iter().enumerate() {
            memory.write_u32(CODE + 4 * i as u32, word).unwrap();
        }
        for _ in 0..2 {
            let mut state = ThreadState {
                pc: CODE,
                ..Default::default()
            };
            let mut seen = Vec::new();
            let mut hook = |s: &mut ThreadState, _: &mut M, site| {
                seen.push((
                    s.gpr[1], s.gpr[31], s.gpr[11], s.gpr[3], s.gpr[10], s.gpr[9], s.lr,
                ));
                s.gpr[3] = 400;
                s.gpr[10] = 500;
                s.gpr[9] = (1 << 32) + 600;
                s.gpr[1] = 100;
                s.gpr[31] = 200;
                s.gpr[11] = 300;
                s.lr = s.lr.wrapping_add(1 << 32);
                if site == first_call {
                    CallAnswer::Continue
                } else {
                    CallAnswer::EndSlice
                }
            };
            let result = jit.run_with_calls(&mut state, &mut memory, 20, Some(&mut hook));
            assert_eq!(result, (program.len() as u64, None));
            let link = u64::from(first_call);
            assert_eq!(
                seen,
                [
                    (4, 8, 6, 7, 9, 10, link),
                    (101, 202, 303, 404, 505, (1 << 32) + 606, link + (1 << 32))
                ]
            );
            assert_eq!((state.gpr[3], state.gpr[10]), (400, 500));
            assert_eq!(state.gpr[11], 300);
            assert_eq!(state.gpr[9], (1 << 32) + 600);
            assert_eq!(state.gpr[6], link + (1 << 32));
            assert_eq!(state.lr, link + (2 << 32));
            assert_eq!((state.gpr[1], state.gpr[31]), (100, 200));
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
fn cached_gprs_match_on_direct_and_byte_reversed_stores_and_loads() {
    let Some(mut pair) = Pair::new() else { return };
    let program = [
        // Fill the cache through x1 and x2, which also pass helper arguments.
        d_form(14, 8, 4, 1),
        d_form(14, 9, 4, 2),
        d_form(14, 10, 4, 3),
        d_form(14, 11, 4, 4),
        d_form(14, 6, 4, 1),         // addi r6,r4,1
        d_form(36, 6, 3, 0),         // stw r6,0(r3)
        d_form(32, 7, 3, 0),         // lwz r7,0(r3)
        d_form(14, 7, 7, 1),         // addi r7,r7,1
        x_form(7, 0, 3, 662, false), // stwbrx r7,0,r3
        d_form(42, 6, 3, 0),         // lha r6,0(r3) (negative after byte reversal)
        d_form(14, 5, 6, 7),         // addi r5,r6,7
    ];
    for fast in [false, true] {
        for address in [DATA, DATA + PAGE - 1] {
            let mut state = ThreadState {
                pc: CODE,
                ..Default::default()
            };
            state.gpr[3] = u64::from(address);
            state.gpr[4] = 0x1234_5678_89AB_CDEF;
            compare(&mut pair, &program, state, 0xCA5E, fast);
        }
    }
}

#[test]
fn copied_gpr_survives_source_overwrite_and_slow_access() {
    let Some(mut pair) = Pair::exclusive() else {
        return;
    };
    let mut state = ThreadState {
        pc: CODE,
        ..Default::default()
    };
    state.gpr[3] = 0x1234_5678_89AB_CDEF;
    state.gpr[4] = u64::from(DATA + PAGE - 1);
    // Cross a page in the software MMU and force an unaligned helper in fastmem.
    super::set_ordered_stores(true);
    for fast in [false, true] {
        for access in [
            d_form(32, 5, 4, 0),        // lwz r5,0(r4)
            d_form(36, 5, 4, 0),        // stw r5,0(r4)
            x_form(5, 0, 4, 20, false), // lwarx r5,0,r4
        ] {
            let program = [
                x_form(3, 30, 3, 444, false), // mr r30,r3
                d_form(14, 3, 0, 1),          // li r3,1
                access,
                0x2B05_0000,          // cmplwi cr6,r5,0
                0x419A_0008,          // beq cr6,+8
                d_form(14, 6, 30, 4), // addi r6,r30,4
            ];
            compare(&mut pair, &program, state.clone(), 0xC0FFEE, fast);
        }
    }
    super::set_ordered_stores(false);
}

/// Exercise fastmem on hosts without the 4 GiB mapping too. Only use
/// programs whose accesses stay inside this buffer.
struct Linear {
    memory: crate::memory::FlatMemory,
    pages: Vec<u32>,
    clock: std::sync::Arc<crate::state::ReservationClock>,
}

impl Linear {
    fn new() -> Self {
        Self {
            memory: crate::memory::FlatMemory::new(0, MAPPED as usize),
            pages: (1..=MAPPED / PAGE).collect(),
            clock: Default::default(),
        }
    }
}

impl Memory for Linear {
    fn read(&mut self, address: u32, out: &mut [u8]) -> Result<(), MemoryFault> {
        self.memory.read(address, out)
    }
    fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
        self.memory.write(address, data)
    }
    fn code_epoch(&self) -> u64 {
        0
    }
    fn tracks_reservations(&self) -> bool {
        false
    }
    fn reservation_clock(&self) -> &std::sync::Arc<crate::state::ReservationClock> {
        &self.clock
    }
    fn fast_tables(&mut self) -> Option<FastTables> {
        Some(FastTables {
            fastmem: self.memory.bytes.as_mut_ptr(),
            physical: std::ptr::null_mut(),
            pages: self.pages.as_ptr(),
            code_pages: std::ptr::null(),
        })
    }
}

#[test]
fn resuming_native_code_after_a_nested_guest_loses_the_reservation() {
    let Some(mut pair) = Pair::exclusive() else {
        return;
    };
    let mut memory = PagedMemory::new(true);
    let load = x_form(3, 0, 4, 20, false); // lwarx r3,0,r4
    let store = x_form(3, 0, 4, 150, true); // stwcx. r3,0,r4
    for (i, word) in [load, SC, store, SC].into_iter().enumerate() {
        memory.write_u32(CODE + 4 * i as u32, word).unwrap();
    }
    let mut state = ThreadState {
        pc: CODE,
        ..Default::default()
    };
    state.gpr[4] = DATA as u64;
    let result = pair.jit.run_with_calls(
        &mut state,
        &mut memory,
        20,
        Some(&mut |outer, memory, pc| {
            if pc != CODE + 4 {
                return super::CallAnswer::NotHandled;
            }
            assert_eq!(outer.reservation.size, 4);
            let mut inner = ThreadState {
                pc: CODE + 12,
                ..Default::default()
            };
            pair.interpreter.step(&mut inner, memory);
            super::CallAnswer::Continue
        }),
    );
    assert_eq!(result, (4, Some(Exit::SystemCall { level: 0 })));
    assert_eq!(state.cr_field(0) & crate::state::cr::EQ, 0);
}

#[test]
fn fastmem_context_follows_nested_native_calls_and_exits() {
    use crate::fastmem::active_sites;
    let _engines = crate::test_engines::shared();
    let mut outer = Jit::<Linear>::new();
    let mut inner = Jit::<Linear>::new();
    if !outer.enabled() || !inner.enabled() {
        return;
    }
    let mut memory = Linear::new();
    memory.write_u32(CODE, SC).unwrap();
    let mut state = ThreadState {
        pc: CODE,
        ..Default::default()
    };
    let mut before = std::ptr::null();
    let mut after = std::ptr::null();
    let result = outer.run_with_calls(
        &mut state,
        &mut memory,
        10,
        Some(&mut |_, memory, _| {
            before = active_sites();
            let mut nested = ThreadState {
                pc: CODE,
                ..Default::default()
            };
            inner.run(&mut nested, memory, 10);
            after = active_sites();
            super::CallAnswer::EndSlice
        }),
    );
    assert_eq!(result, (1, None));
    assert_eq!(before, std::ptr::from_ref(&*outer.fault_sites));
    assert_eq!(after, before);
    assert!(active_sites().is_null());
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "run with FREY_SC_PC=1008 to select the conditional store"]
fn native_store_counts_separate_odd_versions_from_lost_claims() {
    use super::StoreCounts;
    let _engines = crate::test_engines::shared();
    if !std::arch::is_aarch64_feature_detected!("lse") {
        return;
    }
    assert_eq!(*super::store_profile::SELECTED, Some(CODE + 8));
    for (load, store) in [(20, 150), (84, 214)] {
        let mut jit = Jit::<Linear>::new();
        assert!(jit.enabled());
        let mut memory = Linear::new();
        let program = [
            x_form(3, 0, 4, load, false),
            0x4800_0004, // split LR and SC so we can stage a competing claim
            x_form(3, 0, 4, store, true),
            x_form(3, 0, 4, store, true), // reservation already consumed
            SC,
        ];
        for (i, word) in program.into_iter().enumerate() {
            memory.write_u32(CODE + 4 * i as u32, word).unwrap();
        }
        let clock = memory.clock.clone();
        let mut state = ThreadState::default();
        state.gpr[4] = DATA.into();
        state.pc = CODE;
        assert_eq!(jit.run(&mut state, &mut memory, 2), (2, None));
        let other = clock.claim(&state.reservation).unwrap();
        // Another writer got the even version first.
        assert_eq!(jit.run(&mut state, &mut memory, 3).0, 3);
        assert_eq!(jit.stores.selected.changed, 1);
        // Keep the claim through another LR.
        state.pc = CODE;
        assert_eq!(jit.run(&mut state, &mut memory, 5).0, 5);
        assert_eq!(jit.stores.selected.busy, 1);
        assert_eq!(jit.stores.selected.same_busy, 0);
        state.pc = CODE;
        assert_eq!(jit.run(&mut state, &mut memory, 5).0, 5);
        assert_eq!(jit.stores.selected.same_busy, 1);
        drop(other);
        state.pc = CODE;
        assert_eq!(jit.run(&mut state, &mut memory, 5).0, 5);
        let counts = jit.stores.selected;
        assert_eq!(
            (
                counts.attempts,
                counts.success,
                counts.busy,
                counts.changed,
                counts.same_busy
            ),
            (4, 1, 2, 1, 1)
        );
        assert_eq!(
            jit.stores.other,
            StoreCounts {
                attempts: 4,
                ..Default::default()
            }
        );
        assert_eq!(clock.version(DATA), 2);
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn patched_fastmem_conditional_releases_the_claim_before_retrying() {
    let _engines = crate::test_engines::shared();
    if !std::arch::is_aarch64_feature_detected!("lse") {
        return;
    }
    for (load, store) in [(20, 150), (84, 214)] {
        // lwarx/stwcx. and ldarx/stdcx.
        let mut jit = Jit::<Linear>::new();
        if !jit.enabled() {
            return;
        }
        let mut memory = Linear::new();
        let program = [
            x_form(3, 0, 4, load, false),
            x_form(3, 0, 4, store, true),
            SC,
        ];
        for (i, word) in program.into_iter().enumerate() {
            memory.write_u32(CODE + 4 * i as u32, word).unwrap();
        }
        let mut state = ThreadState::default();
        state.gpr[4] = DATA.into();
        for round in 1..=3 {
            state.pc = CODE;
            jit.run(&mut state, &mut memory, 10);
            assert_ne!(state.cr_field(0) & crate::state::cr::EQ, 0);
            assert_eq!(memory.clock.version(DATA), round * 2);
            if round == 1 {
                let start = jit.lookup(CODE).unwrap().get();
                let store_site = (0..jit.statistics().main_words as usize)
                    .filter_map(|i| jit.fault_sites.resume(start + i * 4))
                    .nth(1)
                    .expect("native load and conditional store")
                    .1;
                for _ in 0..8 {
                    jit.fault_sites.record_persistent_fault(store_site);
                }
                jit.patch_hot_accesses();
                assert_eq!(jit.statistics().hot_accesses, 1);
            }
        }
    }
}

#[test]
fn reservations_preserve_dirty_fastmem_registers() {
    let _engines = crate::test_engines::shared();
    const LIVE: std::ops::RangeInclusive<u32> = 14..=21;
    for (load, store, wide) in [(20, 150, false), (84, 214, true)] {
        for source in LIVE {
            let mut jit = Jit::<Linear>::new();
            if !jit.enabled() {
                return;
            }
            let mut memory = Linear::new();
            // Fill every block cache slot before lwarx/stwcx. or ldarx/stdcx.
            // Both the conditional store source and unrelated GPRs stay live.
            let mut program: Vec<_> = LIVE.map(|r| d_form(14, r, 0, r)).collect();
            program.extend([
                x_form(11, 0, 4, load, false),
                x_form(source, 0, 4, store, true),
                SC,
            ]);
            for (i, &word) in program.iter().enumerate() {
                memory.write_u32(CODE + 4 * i as u32, word).unwrap();
            }
            let mut state = ThreadState {
                pc: CODE,
                ..Default::default()
            };
            state.gpr[4] = DATA.into();
            jit.run(&mut state, &mut memory, program.len() as u64);
            assert_ne!(state.cr_field(0) & crate::state::cr::EQ, 0);
            for r in LIVE {
                assert_eq!(state.gpr[r as usize], u64::from(r), "r{r}");
            }
            if !wide {
                assert_eq!(memory.read_u32(DATA).unwrap(), source);
            } else {
                assert_eq!(memory.read_u64(DATA).unwrap(), u64::from(source));
            }
        }
    }
}

#[test]
fn fastmem_index_survives_a_patched_load_and_store() {
    let _engines = crate::test_engines::shared();
    for base in [4, 1, 3, 9, 10, 11, 31] {
        check_patched_index(base);
    }
}

fn check_patched_index(base: u32) {
    let mut jit = Jit::<Linear>::new();
    if !jit.enabled() {
        return;
    }
    let mut memory = Linear::new();
    let program = [
        d_form(14, base, base, 8),        // addi: dirty cached or pinned base
        d_form(62, 5, base, 0),           // std r5,0(base)
        x_form(base, 0, base, 21, false), // ldx: destination aliases the index
        SC,
    ];
    for (i, word) in program.into_iter().enumerate() {
        memory.write_u32(CODE + 4 * i as u32, word).unwrap();
    }
    for (address, patched) in [(DATA, 0), (DATA + 16, 1)] {
        let mut state = ThreadState {
            pc: CODE,
            ..Default::default()
        };
        state.gpr[base as usize] = 0x1234_5678_0000_0000 | u64::from(address);
        state.gpr[5] = 0xAABB_CCDD_0000_0000 | u64::from(address);
        super::take_slow_work();
        assert_eq!(
            jit.run(&mut state, &mut memory, 10),
            (4, Some(Exit::SystemCall { level: 0 }))
        );
        let slow = super::take_slow_work();
        assert_eq!((slow.slow_reads, slow.slow_writes), (patched, patched));
        assert_eq!(state.gpr[base as usize], state.gpr[5]);
        assert_eq!(memory.read_u64(address + 8).unwrap(), state.gpr[5]);
        if patched == 0 {
            let start = jit.lookup(CODE).unwrap().get();
            for i in 0..jit.statistics().main_words as usize {
                if let Some((_, site)) = jit.fault_sites.resume(start + i * 4) {
                    for _ in 0..8 {
                        jit.fault_sites.record_persistent_fault(site);
                    }
                }
            }
            jit.patch_hot_accesses();
            assert_eq!(jit.statistics().hot_accesses, 2);
        }
    }
}

#[test]
fn link_register_survives_shared_memory_stubs_and_faults() {
    let Some(mut pair) = Pair::new() else { return };
    let program = [
        x_form(3, 0, 0, 467, false) | spr_field(8), // mtlr r3
        d_form(36, 3, 4, 0),
        d_form(36, 3, 5, 0),
        d_form(32, 6, 4, 0),
        d_form(32, 7, 8, 0),
        x_form(9, 0, 0, 339, false) | spr_field(8), // mflr r9
    ];
    for fast in [false, true] {
        for fault in [false, true] {
            let mut state = ThreadState {
                pc: CODE,
                ..Default::default()
            };
            state.gpr[3] = 0x1234_5678_89AB_CDEF;
            // Cross page boundaries to exercise both shared access stubs.
            state.gpr[4] = u64::from(DATA + PAGE - 2);
            state.gpr[5] = u64::from(DATA + 2 * PAGE - 2);
            state.gpr[8] = if fault {
                u64::from(MAPPED - 2)
            } else {
                state.gpr[5]
            };
            compare(&mut pair, &program, state, 0x1A11_CAFE, fast);
        }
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
    "vupkhsh128",
    "vupklsh",
    "vupklsh128",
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
    let _engines = crate::test_engines::shared();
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
    let _engines = crate::test_engines::shared();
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
/// One piece of an instruction field: `width` bits of the register number from bit `from`,
/// placed at bit `at` of the word
struct FieldPart {
    from: u32,
    width: u32,
    at: u32,
}

/// VMX128 register fields (128 registers, 7 bits split over the word)
const VD128: [FieldPart; 2] = [
    FieldPart {
        from: 0,
        width: 5,
        at: 21,
    },
    FieldPart {
        from: 5,
        width: 2,
        at: 2,
    },
];
const VA128: [FieldPart; 3] = [
    FieldPart {
        from: 0,
        width: 5,
        at: 16,
    },
    FieldPart {
        from: 5,
        width: 1,
        at: 5,
    },
    FieldPart {
        from: 6,
        width: 1,
        at: 10,
    },
];
const VB128: [FieldPart; 2] = [
    FieldPart {
        from: 0,
        width: 5,
        at: 11,
    },
    FieldPart {
        from: 5,
        width: 2,
        at: 0,
    },
];
/// Classic VMX register fields (32 registers)
const VD: [FieldPart; 1] = [FieldPart {
    from: 0,
    width: 5,
    at: 21,
}];
const VA: [FieldPart; 1] = [FieldPart {
    from: 0,
    width: 5,
    at: 16,
}];
const VB: [FieldPart; 1] = [FieldPart {
    from: 0,
    width: 5,
    at: 11,
}];
const VC: [FieldPart; 1] = [FieldPart {
    from: 0,
    width: 5,
    at: 6,
}];

/// `word` with register `register` in the field made of `parts`
fn with_register(word: u32, parts: &[FieldPart], register: u8) -> u32 {
    parts.iter().fold(word, |word, part| {
        let mask = (1 << part.width) - 1;
        let bits = (u32::from(register) >> part.from) & mask;
        (word & !(mask << part.at)) | bits << part.at
    })
}

fn vector_float_registers(mut word: u32, mnemonic: &str, d: u8, a: u8, b: u8) -> u32 {
    if mnemonic.ends_with("128") {
        word = with_register(word, &VD128, d);
        word = with_register(word, &VA128, a);
        word = with_register(word, &VB128, b);
    } else {
        word = with_register(word, &VD, d);
        word = with_register(word, &VA, a);
        word = with_register(word, &VB, b);
        if mnemonic == "vmaddfp" {
            word = with_register(word, &VC, 3);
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
            let _engines = crate::test_engines::shared();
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
fn cr_field_masks_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0x00C0_FFEE);
    let mut state = random_state(&mut random);
    state.cr = 0x1234_5678;
    state.gpr[3] = !u64::from(state.cr);
    // Include the interpreter's behavior for non-one-hot mfocrf masks.
    for mask in 0..=0xFF {
        let mtcrf = 31 << 26 | 3 << 21 | mask << 12 | 144 << 1;
        let mfocrf = 31 << 26 | 4 << 21 | 1 << 20 | mask << 12 | 19 << 1;
        compare(
            &mut pair,
            &[mtcrf, mfocrf],
            state.clone(),
            random.next(),
            true,
        );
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
        let _engines = crate::test_engines::shared();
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
    let _engines = crate::test_engines::shared();
    let mut jit = Jit::new();
    assert!(jit.enabled(), "this regression requires native AArch64 JIT");
    // Match the run loop: associate the arena with the current epoch before compilation.
    jit.epoch = memory.code_epoch();
    assert!(jit
        .compile(CODE, &mut memory, super::MemoryMode::Calls)
        .is_some());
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
    let _engines = crate::test_engines::shared();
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
            system_call: 0x1000,
            read: 0x2000,
            write: 0x3000,
            usage_mark: 0,
        },
        super::translate::Options {
            fast: true,
            fastmem,
            ..Default::default()
        },
        &|_| None,
        |_| false,
    )
    .expect("translated")
    .code
}

#[test]
fn shifted_vector_accesses_match_the_interpreter_at_every_offset() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0x5A17_0FF5);
    for store in [0x7C23_250E, 0x7C23_254E] {
        // Read both parts back and keep the original source live across the store.
        let program = [
            store,
            x_form(2, 3, 4, 103, false), // lvx
            x_form(6, 3, 4, 519, false), // lvlx
            x_form(7, 3, 4, 551, false), // lvrx
            x_form(1, 0, 5, 231, false), // stvx
        ];
        for offset in 0..16 {
            let mut state = random_state(&mut random);
            state.gpr[3] = u64::from(DATA + 0x100);
            state.gpr[4] = offset;
            state.gpr[5] = u64::from(DATA + 0x200);
            compare(&mut pair, &program, state, random.next(), true);
        }
    }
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
    // stw r5,0(r6): memory other threads may read; stw r5,8(r1): the thread's own stack;
    // stfs/stfd f5,0(r6): floating-point data stores (never publish locks or pointers)
    super::set_ordered_stores(true);
    let shared = shifted_store_code(&[0x90A6_0000], true);
    let stack = shifted_store_code(&[0x90A1_0008], true);
    let float_single = shifted_store_code(&[0xD0A6_0000], true);
    let float_double = shifted_store_code(&[0xD8A6_0000], true);
    super::set_ordered_stores(false);
    let unordered = shifted_store_code(&[0x90A6_0000], true);
    assert!(shared.contains(&super::arm64::DMB_ISHST));
    assert!(!stack.contains(&super::arm64::DMB_ISHST));
    assert!(!float_single.contains(&super::arm64::DMB_ISHST));
    assert!(!float_double.contains(&super::arm64::DMB_ISHST));
    assert!(!unordered.contains(&super::arm64::DMB_ISHST));
}

#[test]
fn lwarx_and_stwcx_match_the_interpreter() {
    let Some(mut pair) = Pair::exclusive() else {
        return;
    };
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
fn nested_paged_runs_keep_the_outer_sequence_and_masks_alive() {
    use super::PagedExecution;
    use crate::memory::PagedView;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    assert!(PagedExecution::masks(None).is_null());
    let empty = PagedExecution::enter(Arc::default());
    assert!(PagedExecution::masks(Some(&empty)).is_null());

    let view = Arc::new(PagedView {
        masks: Box::new([AtomicU32::new(1)]),
        ..Default::default()
    });
    {
        let _outer = PagedExecution::enter(view.clone());
        {
            let _inner = PagedExecution::enter(view.clone());
            assert_eq!(view.sequence.load(Ordering::SeqCst), 1);
        }
        assert_eq!(view.sequence.load(Ordering::SeqCst), 1);
    }
    assert_eq!(view.sequence.load(Ordering::SeqCst), 2);

    // The caller can drop its reference while a call hook runs.
    let masks = view.masks.as_ptr().cast::<u32>();
    let weak = Arc::downgrade(&view);
    {
        let run = PagedExecution::enter(view);
        assert_eq!(weak.upgrade().unwrap().sequence.load(Ordering::SeqCst), 3);
        assert_eq!(PagedExecution::masks(Some(&run)), masks);
    }
    assert!(weak.upgrade().is_none());
}

#[test]
fn jit_preserves_memory_reservations_across_blocks() {
    use crate::memory::{load_with_generation, store_with_generation, LoadError, PagedView};
    use crate::state::{cr, Reservation};
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    struct Switchable {
        memory: PagedMemory,
        view: Arc<PagedView>,
        tracked: bool,
        slow_stores: usize,
    }

    impl Memory for Switchable {
        fn read(&mut self, address: u32, out: &mut [u8]) -> Result<(), MemoryFault> {
            self.memory.read(address, out)
        }
        fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
            self.memory.write(address, data)
        }
        fn code_epoch(&self) -> u64 {
            self.memory.code_epoch()
        }
        fn fast_tables(&mut self) -> Option<FastTables> {
            self.memory.fast_tables()
        }
        fn tracks_reservations(&self) -> bool {
            self.tracked
        }
        fn paged_execution(&mut self) -> Option<Arc<PagedView>> {
            Some(self.view.clone())
        }
        fn load_reserved(&mut self, address: u32, size: usize) -> Result<Reservation, LoadError> {
            if !self.tracked {
                return load_with_generation(self, address, size);
            }
            Ok(Reservation {
                address,
                size: size as u32,
                physical: address - DATA,
                version: self.view.sequence.load(Ordering::SeqCst),
                value: if size == 4 { 42 } else { 1 << 40 },
                ..Default::default()
            })
        }
        fn store_conditional(
            &mut self,
            address: u32,
            size: usize,
            reservation: Reservation,
            new: u64,
        ) -> Result<bool, MemoryFault> {
            self.slow_stores += 1;
            if !self.tracked {
                return store_with_generation(self, address, size, reservation, new);
            }
            Ok(reservation.physical == address
                && reservation.version == u64::from(self.memory.fastmem.is_none())
                && new == if size == 4 { 42 } else { 1 << 40 })
        }
    }

    let _engines = crate::test_engines::exclusive();
    let mut jit = Jit::new();
    if !jit.enabled() {
        return;
    }
    for fastmem in [false, true] {
        // lwarx / stwcx. and ldarx / stdcx.
        for (load, store) in [(20, 150), (84, 214)] {
            let mut memory = Switchable {
                memory: PagedMemory::new(fastmem),
                view: Arc::default(),
                tracked: false,
                slow_stores: 0,
            };
            memory.memory.fast = true; // Force page tables when fastmem is off.
            let words = [
                x_form(3, 0, 4, load, false),
                0x4800_0004,
                x_form(3, 0, 5, store, true),
                SC,
            ];
            let code: Vec<u8> = words.iter().flat_map(|word| word.to_be_bytes()).collect();
            memory.memory.fill(CODE, &code);
            // Same PC and code epoch: switching policies must invalidate native links.
            // Offset 9 forces the native pair through both unaligned fallbacks.
            for (tracked, offset) in [(false, 8), (true, 8), (false, 8), (false, 9)] {
                memory.tracked = tracked;
                memory.slow_stores = 0;
                let mut state = ThreadState {
                    pc: CODE,
                    ..Default::default()
                };
                state.gpr[4] = u64::from(DATA + offset);
                state.gpr[5] = if tracked { 8 } else { state.gpr[4] }; // A physical alias.
                state.xer.so = true;
                assert_eq!(
                    jit.run(&mut state, &mut memory, 10),
                    (4, Some(Exit::SystemCall { level: 0 }))
                );
                assert_eq!(state.cr_field(0), cr::EQ | cr::SO);
                assert_eq!(state.reservation, Reservation::default());
                let slow =
                    tracked || offset == 9 || !std::arch::is_aarch64_feature_detected!("lse");
                assert_eq!(memory.slow_stores, usize::from(slow));
                let paged = tracked && memory.memory.fastmem.is_none();
                assert_eq!(
                    memory.view.sequence.swap(0, Ordering::SeqCst),
                    2 * u64::from(paged)
                );
            }
        }
    }
}

#[test]
fn condition_register_survives_chaining_and_round_trips_through_handlers() {
    use super::CallAnswer;
    for fast in [false, true] {
        let Some(mut pair) = Pair::new() else { return };
        let mut memory = PagedMemory::new(fast);
        let code = [
            d_form(11, 6 << 2, 3, 0), // cmpwi cr6,r3,0
            0x4800_0004,              // b +4
            SC,
            x_form(4, 0, 0, 19, false), // mfcr r4
            SC,
        ];
        for (i, word) in code.into_iter().enumerate() {
            memory.write_u32(CODE + 4 * i as u32, word).unwrap();
        }
        // Repeat after the jump and syscall fallthrough have direct links.
        for _ in 0..2 {
            let mut state = ThreadState {
                pc: CODE,
                cr: 0xabcd_ef01,
                ..Default::default()
            };
            let mut seen = Vec::new();
            let mut hook = |s: &mut ThreadState, _: &mut PagedMemory, site| {
                seen.push(s.cr);
                if site == CODE + 8 {
                    s.cr = 0x8765_4321;
                    CallAnswer::Continue
                } else {
                    s.cr = 0x1234_5678;
                    CallAnswer::EndSlice
                }
            };
            let result = pair
                .jit
                .run_with_calls(&mut state, &mut memory, 20, Some(&mut hook));
            assert_eq!(result, (5, None));
            assert_eq!(seen, [0xabcd_ef21, 0x8765_4321]);
            assert_eq!(state.gpr[4], 0x8765_4321);
            assert_eq!(state.cr, 0x1234_5678);
        }
    }
}

#[test]
fn system_call_preserves_level_and_retires_once_on_every_exit() {
    use super::CallAnswer;
    let Some(mut pair) = Pair::new() else { return };
    let mut memory = PagedMemory::new(true);
    memory.write_u32(CODE, d_form(14, 3, 0, 7)).unwrap();
    memory.write_u32(CODE + 4, SC | (0x65 << 5)).unwrap();
    for (answer, expected) in [
        (
            CallAnswer::NotHandled,
            Some(Exit::SystemCall { level: 0x65 }),
        ),
        (CallAnswer::EndSlice, None),
        (
            CallAnswer::EndQuantum,
            Some(Exit::CallHandled { poll: false }),
        ),
        (CallAnswer::PollWait, Some(Exit::CallHandled { poll: true })),
    ] {
        let mut state = ThreadState {
            pc: CODE,
            retired_instructions: 17,
            ..Default::default()
        };
        let mut visit = None;
        let mut hook = |s: &mut ThreadState, _: &mut PagedMemory, site| {
            visit = Some((site, s.pc, s.gpr[3]));
            answer
        };
        let result = pair
            .jit
            .run_with_calls(&mut state, &mut memory, 20, Some(&mut hook));
        assert_eq!(visit, Some((CODE + 4, CODE + 8, 7)));
        assert_eq!(result, (2, expected));
        assert_eq!((state.pc, state.retired_instructions), (CODE + 8, 19));
    }
}

#[test]
fn call_hook_redispatches_after_a_mode_change_or_redirect() {
    use crate::state::{cr, msr};
    let Some(mut pair) = Pair::new() else { return };
    let mut memory = PagedMemory::new(true);
    let add_record = x_form(5, 4, 0, 266, true); // add. r5,r4,r0
    for (i, word) in [SC, add_record, SC].into_iter().enumerate() {
        memory.write_u32(CODE + 4 * i as u32, word).unwrap();
    }
    // Link the caller to a continuation compiled for 32-bit comparisons.
    let mut warm = ThreadState {
        pc: CODE + 4,
        ..Default::default()
    };
    pair.jit.run(&mut warm, &mut memory, 20);
    for redirect in [false, true] {
        let mut state = ThreadState {
            pc: CODE,
            ..Default::default()
        };
        state.gpr[4] = 1 << 32;
        let mut hook = |s: &mut ThreadState, _: &mut PagedMemory, site| {
            if site != CODE {
                return super::CallAnswer::NotHandled;
            }
            if redirect {
                s.pc = CODE + 8;
            } else {
                s.msr |= msr::SF;
            }
            super::CallAnswer::Continue
        };
        let result = pair
            .jit
            .run_with_calls(&mut state, &mut memory, 20, Some(&mut hook));
        let ran = if redirect { 2 } else { 3 };
        assert_eq!(result, (ran, Some(Exit::SystemCall { level: 0 })));
        assert_eq!(state.pc, CODE + 12);
        assert_eq!(state.cr >> 28, if redirect { 0 } else { cr::GT });
    }
}

#[test]
fn call_hook_code_write_bypasses_a_previously_compiled_continuation() {
    use crate::memory::FlatMemory;
    let _engines = crate::test_engines::shared();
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
    let _engines = crate::test_engines::shared();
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
    let _engines = crate::test_engines::shared();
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
        let _engines = crate::test_engines::shared();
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
                system_call: 0x1000,
                read: 0x2000,
                write: 0x3000,
                usage_mark,
            },
            super::translate::Options {
                fast: true,
                fastmem: true,
                ..Default::default()
            },
            &|_| None,
            |_| false,
        )
        .expect("translated")
        .code
    };
    let clear = super::arm64::strb(super::arm64::ZR, 16, 0);
    let journaled = translate(0x0000_1234_5678_9abc);
    let mark = &journaled[..4];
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
    let _engines = crate::test_engines::shared();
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

/// The VR cache uses v8-v15, whose low halves AAPCS64 keeps for the caller: a run that fills
/// every cache register leaves the caller's d8-d15 as they were
#[test]
fn a_run_keeps_the_callers_d8_to_d15() {
    let _engines = crate::test_engines::shared();
    let mut jit = Jit::<PagedMemory>::new();
    if !jit.enabled() {
        return;
    }
    // vaddfp v(n), v(n), v(n+1) over 24 guest VRs: more than the cache holds
    let mut program: Vec<u32> = (0..24u32)
        .map(|n| (4 << 26) | (n << 21) | (n << 16) | ((n + 1) << 11) | 10)
        .collect();
    program.push(SC);
    let mut memory = PagedMemory::new(true);
    for (i, &w) in program.iter().enumerate() {
        memory.write_u32(CODE + i as u32 * 4, w).unwrap();
    }
    struct Run<'a> {
        jit: &'a mut Jit<PagedMemory>,
        memory: &'a mut PagedMemory,
    }
    extern "C" fn run(context: *mut Run) {
        // SAFETY: the pointer below, to a live Run
        let context = unsafe { &mut *context };
        let mut state = ThreadState {
            pc: CODE,
            ..Default::default()
        };
        for r in 0..32 {
            state.vr[r] = vector_words([1.0f32.to_bits(); 4]);
        }
        context.jit.run(&mut state, context.memory, 1000);
    }
    let mut context = Run {
        jit: &mut jit,
        memory: &mut memory,
    };
    const MARKS: [u64; 8] = [
        0x1111_0008,
        0x2222_0009,
        0x3333_000A,
        0x4444_000B,
        0x5555_000C,
        0x6666_000D,
        0x7777_000E,
        0x8888_000F,
    ];
    let mut kept = [0u64; 8];
    // SAFETY: sets d8-d15, calls `run` (C ABI, which must keep them and x20-x27) and reads
    // them back
    unsafe {
        std::arch::asm!(
            "fmov d8, x20", "fmov d9, x21", "fmov d10, x22", "fmov d11, x23",
            "fmov d12, x24", "fmov d13, x25", "fmov d14, x26", "fmov d15, x27",
            "blr x9",
            "fmov x20, d8", "fmov x21, d9", "fmov x22, d10", "fmov x23, d11",
            "fmov x24, d12", "fmov x25, d13", "fmov x26, d14", "fmov x27, d15",
            in("x9") run as extern "C" fn(*mut Run),
            inout("x20") MARKS[0] => kept[0],
            inout("x21") MARKS[1] => kept[1],
            inout("x22") MARKS[2] => kept[2],
            inout("x23") MARKS[3] => kept[3],
            inout("x24") MARKS[4] => kept[4],
            inout("x25") MARKS[5] => kept[5],
            inout("x26") MARKS[6] => kept[6],
            inout("x27") MARKS[7] => kept[7],
            in("x0") &mut context as *mut Run,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            clobber_abi("C"),
        );
    }
    assert_eq!(kept, MARKS);
}

/// Far Cry 3's job loop (83524564..835246B0, its own words): 84 instructions an iteration,
/// mostly VMX128 float ops in non-Java mode, loading and storing 64 bytes. The job threads
/// spend most of their time here and the frame thread waits for them
#[test]
#[ignore = "local Far Cry 3 job loop microbenchmark; run in release mode"]
fn benchmark_far_cry_job_loop() {
    use std::{hint::black_box, time::Instant};
    const BODY: [u32; 84] = [
        0x151D_C071, // vsubfp128 v8,v61,v56
        0x155E_F2F1, // vor128 v10,v62,v62
        0x155D_B875, // vsubfp128 v42,v61,v55
        0x149E_F2F1, // vor128 v4,v62,v62
        0x153D_B075, // vsubfp128 v41,v61,v54
        0x8163_008C, // lwz r11,140(r3)
        0x14DE_F2F1, // vor128 v6,v62,v62
        0x8143_0080, // lwz r10,128(r3)
        0x7D6B_3050, // subf r11,r11,r6
        0x147E_F2F1, // vor128 v3,v62,v62
        0x157E_F2F1, // vor128 v11,v62,v62
        0x17BD_1034, // vaddfp128 v61,v61,v2
        0x556B_2834, // rlwinm r11,r11,5,0,26
        0x153E_F2F1, // vor128 v9,v62,v62
        0x15BE_F2F1, // vor128 v13,v62,v62
        0x7D6B_3A14, // add r11,r11,r7
        0x159E_F2F1, // vor128 v12,v62,v62
        0x141E_F2F1, // vor128 v0,v62,v62
        0x38E7_0001, // addi r7,r7,1
        0x556B_3032, // rlwinm r11,r11,6,0,25
        0x1515_40B4, // vmulfp128 v40,v53,v8
        0x7D6B_5214, // add r11,r11,r10
        0x1554_50B5, // vmulfp128 v42,v52,v42
        0x111A_DA2E, // vmaddfp v8,v26,v8,v27
        0x394B_0010, // addi r10,r11,16
        0x1533_48B5, // vmulfp128 v41,v51,v41
        0x392B_0020, // addi r9,r11,32
        0x390B_0030, // addi r8,r11,48
        0x10E0_58C7, // lvx128 v39,0,r11
        0x10C0_50C7, // lvx128 v38,0,r10
        0x10A0_48C7, // lvx128 v37,0,r9
        0x1080_40C7, // lvx128 v36,0,r8
        0x1512_4075, // vsubfp128 v40,v50,v40
        0x1551_5075, // vsubfp128 v42,v49,v42
        0x14E8_7811, // vaddfp128 v7,v8,v47
        0x1530_4875, // vsubfp128 v41,v48,v41
        0x1468_E035, // vaddfp128 v35,v40,v60
        0x144A_D835, // vaddfp128 v34,v42,v59
        0x18A8_F921, // vcmpgtfp128 v5,v40,v63
        0x1507_C811, // vaddfp128 v8,v7,v57
        0x1509_D035, // vaddfp128 v40,v41,v58
        0x1BEA_F921, // vcmpgtfp128 v31,v42,v63
        0x1B89_F921, // vcmpgtfp128 v28,v41,v63
        0x1543_E035, // vaddfp128 v42,v35,v60
        0x1522_D835, // vaddfp128 v41,v34,v59
        0x10AA_396A, // vsel v5,v10,v7,v5
        0x1BA3_F921, // vcmpgtfp128 v29,v35,v63
        0x1468_C815, // vaddfp128 v35,v8,v57
        0x1428_D035, // vaddfp128 v33,v40,v58
        0x1BC2_F921, // vcmpgtfp128 v30,v34,v63
        0x1144_2FEA, // vsel v10,v4,v5,v31
        0x1828_F921, // vcmpgtfp128 v1,v40,v63
        0x1383_572A, // vsel v28,v3,v10,v28
        0x1BEA_F921, // vcmpgtfp128 v31,v42,v63
        0x1889_F921, // vcmpgtfp128 v4,v41,v63
        0x10E6_476A, // vsel v7,v6,v8,v29
        0x154A_E035, // vaddfp128 v42,v42,v60
        0x1543_1AF1, // vor128 v10,v35,v35
        0x1529_D835, // vaddfp128 v41,v41,v59
        0x18A1_F921, // vcmpgtfp128 v5,v33,v63
        0x191C_3AC5, // vminfp128 v40,v28,v39
        0x110B_3FAA, // vsel v8,v11,v7,v30
        0x14E1_D035, // vaddfp128 v39,v33,v58
        0x1169_57EA, // vsel v11,v9,v10,v31
        0x114D_406A, // vsel v10,v13,v8,v1
        0x1909_F921, // vcmpgtfp128 v8,v41,v63
        0x11AC_592A, // vsel v13,v12,v11,v4
        0x196A_F921, // vcmpgtfp128 v11,v42,v63
        0x192A_32C5, // vminfp128 v41,v10,v38
        0x155E_F2F1, // vor128 v10,v62,v62
        0x1927_F921, // vcmpgtfp128 v9,v39,v63
        0x1100_59C7, // stvx128 v40,0,r11
        0x1180_696A, // vsel v12,v0,v13,v5
        0x15A3_C831, // vaddfp128 v13,v35,v57
        0x194C_2AC5, // vminfp128 v42,v12,v37
        0x159E_F2F1, // vor128 v12,v62,v62
        0x1120_51C7, // stvx128 v41,0,r10
        0x116A_6AEA, // vsel v11,v10,v13,v11
        0x11AC_5A2A, // vsel v13,v12,v11,v8
        0x1140_49C7, // stvx128 v42,0,r9
        0x1180_6A6A, // vsel v12,v0,v13,v9
        0x194C_22C5, // vminfp128 v42,v12,v36
        0x1140_41C7, // stvx128 v42,0,r8
        0x4200_FEB4, // bc 16,0,0x83524564
    ];
    /// The job's structure (r3): +128 the elements, +140 the first row
    const JOB: u32 = DATA;
    const ELEMENTS: u32 = DATA + 0x1000;
    /// Iterations a run (the elements fit the test memory), runs a sample
    const ITERS: u64 = 1024;
    const RUNS: u64 = 64;
    const ELEMENT_BYTES: u32 = 64;
    assert!(ELEMENTS + ITERS as u32 * ELEMENT_BYTES <= MAPPED);
    let mut program = BODY.to_vec();
    program.push(SC);
    let mut memory = PagedMemory::new(true);
    for (i, &w) in program.iter().enumerate() {
        memory.write_u32(CODE + i as u32 * 4, w).unwrap();
    }
    memory.write_u32(JOB + 128, ELEMENTS).unwrap();
    memory.write_u32(JOB + 140, 0).unwrap();
    let element = |memory: &mut PagedMemory| {
        for offset in (0..ITERS as u32 * ELEMENT_BYTES).step_by(4) {
            let value = [0.75f32, -0.5, 0.25, 1.5][(offset / 4 % 4) as usize];
            memory
                .write_u32(ELEMENTS + offset, value.to_bits())
                .unwrap();
        }
    };
    element(&mut memory);
    let _engines = crate::test_engines::shared();
    let mut jit = Jit::new();
    assert!(jit.enabled(), "requires native AArch64 JIT");
    let fresh = || {
        let mut state = ThreadState {
            pc: CODE,
            vscr: 1 << 16,
            ..Default::default()
        };
        state.gpr[3] = u64::from(JOB);
        for r in 0..128 {
            let base = 0.0625 * (r % 7 + 1) as f32;
            state.vr[r] = vector_words([
                base.to_bits(),
                (-base).to_bits(),
                (base * 2.0).to_bits(),
                (base * 0.5).to_bits(),
            ]);
        }
        state
    };
    let mut state = fresh();
    state.ctr = 100;
    jit.run(&mut state, &mut memory, 100 * 84 + 10);
    let stats = jit.statistics();
    let mut samples = Vec::new();
    for _ in 0..7 {
        element(&mut memory);
        let began = Instant::now();
        for _ in 0..RUNS {
            let mut state = fresh();
            state.ctr = ITERS;
            let (_, exit) = jit.run(&mut state, &mut memory, ITERS * 84 + 10);
            assert_eq!(exit, Some(Exit::SystemCall { level: 0 }));
            black_box(&state);
        }
        samples.push(began.elapsed().as_secs_f64() * 1e9 / (ITERS * RUNS) as f64);
    }
    samples.sort_by(f64::total_cmp);
    eprintln!(
        "FAR_CRY_JOB_LOOP median_ns_per_iteration={:.1} main_words={} code_bytes={}",
        samples[3], stats.main_words, stats.code_bytes
    );
}

#[test]
fn split_paths_branch_to_each_other_directly() {
    use super::arm64::b;
    use super::arm64::Branch::{Always, Condition};
    let mut translation = super::translate::Translation {
        code: vec![0; 8],
        instructions: 4,
        float_entry: Default::default(),
        main_words: 4,
        memory_words: 0,
        memory_accesses: 0,
        fault_sites: vec![],
        far_jumps: vec![],
        pending_links: vec![],
        cold_start: 5,
        starts: vec![],
        branches: vec![
            (0, 6, Condition(0)),
            (2, 5, Always),
            (5, 0, Condition(1)),
            (6, 0, Always),
        ],
    };
    let sizes = super::split_bytes(&translation);
    assert_eq!(sizes, (20, 12));
    let buffer = translation.code.as_ptr();
    let block = super::place_split(&mut translation, 0x1000, 0x8_0000);
    assert_eq!(block.hot.as_ptr(), buffer);
    let distance = (0x8_0000 - 0x1000) / 4;
    assert_eq!(block.hot[0], Condition(0).encode(distance + 1).unwrap());
    assert_eq!(block.hot[2], b(distance as i32 - 2));
    assert_eq!(block.cold[0], Condition(1).encode(-distance).unwrap());
    assert_eq!(block.cold[1], b(-distance as i32 - 1));
    assert_eq!(sizes, (block.hot.len() * 4, block.cold.len() * 4));
}

/// vmsum3fp128 / vmsum4fp128 (one rounding, interpreter `dot`): the JIT agrees with the
/// interpreter, also for terms of hundreds cancelling to a few units
#[test]
fn vector_dot_products_round_once_and_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x0D07_0001);
    let (d, a, b) = (95u8, 96u8, 127u8);
    let cases: [([f32; 4], [f32; 4]); 4] = [
        ([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]),
        // Cancelling terms of a few hundred: rounding each step loses the low bits
        (
            [181.234_57, -0.731_2, 0.682_1, 1.0],
            [0.999_731, 247.913_2, 263.418_9, -178.901_3],
        ),
        ([0.1, 0.2, 0.3, 0.4], [-3.0e5, 1.7e5, 0.7e5, 2.9e-3]),
        // A NaN in element 3, unused by vmsum3fp128: the NaN path must keep the factors
        (
            [8.923_99e-30, 2.0, 3.0, 1.0],
            [-8.772_141e32, 0.5, 0.25, f32::NAN],
        ),
    ];
    for mnemonic in ["vmsum3fp128", "vmsum4fp128"] {
        let seed = vector_instances(&decoder, mnemonic, &mut random, 1)[0];
        let word = vector_float_registers(seed, mnemonic, d, a, b);
        assert_eq!(decoder.decode(word).unwrap().opcode.mnemonic, mnemonic);
        for (x, y) in cases {
            for nj in [0, 1 << 16] {
                let mut state = random_state(&mut random);
                state.vscr = nj | 1;
                state.vr[a as usize] = vector_words(x.map(f32::to_bits));
                state.vr[b as usize] = vector_words(y.map(f32::to_bits));
                compare(&mut pair, &[word], state, random.next(), true);
            }
        }
    }
}

#[test]
fn vector_dot_guard_preserves_rounding_overflow_and_cr() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x0D07_0002);
    let limit = 2.0f32.powi(125);
    let below = f32::from_bits(limit.to_bits() - 1);
    let above = f32::from_bits(limit.to_bits() + 1);
    let small = 2.0f32.powi(98);
    let snan = f32::from_bits(0xFF80_0123);
    let cases = [
        ([below; 4], [1.0; 4]),
        // The small term is lost in f32. Even on the slow path a finite
        // stepwise sum must return to the double-precision calculation.
        ([below, small, -below, 0.0], [1.0; 4]),
        ([limit, small, -limit, 0.0], [1.0; 4]),
        ([-above, small, above, 0.0], [1.0; 4]),
        // An intermediate f32 overflow must survive later cancellation.
        ([f32::MAX, f32::MAX, -f32::MAX, 0.0], [1.0; 4]),
        ([-f32::MAX, -f32::MAX, f32::MAX, 0.0], [1.0; 4]),
        ([f32::MAX, 1.0, 0.0, 0.0], [2.0, 1.0, 1.0, 1.0]),
        ([snan, 1.0, f32::NAN, 1.0], [f32::NAN; 4]),
        ([f32::INFINITY, 0.0, 0.0, 0.0], [1.0; 4]),
        // Lane 3 can trigger the guard but cannot contribute to dot3.
        ([1.0, 2.0, 3.0, snan], [1.0; 4]),
        ([f32::from_bits(1), 0.0, 0.0, 0.0], [limit; 4]),
        ([-f32::MIN_POSITIVE, 0.0, 0.0, 0.0], [0.5; 4]),
    ];
    for mnemonic in ["vmsum3fp128", "vmsum4fp128"] {
        let seed = vector_instances(&decoder, mnemonic, &mut random, 1)[0];
        // Mix in scalar arithmetic to exercise software flushing as well
        // as VMX hardware flushing. Overwrite either cached source in turn.
        for (prefix, dst) in [(0x6000_0000, 32), (0xFC85_302A, 33)] {
            let program = [
                prefix,              // nop or fadd f4,f5,f6
                d_form(11, 0, 3, 0), // cmpwi cr0,r3,0
                vector_float_registers(seed, mnemonic, dst, 32, 33),
                0x4182_0008, // beq cr0,+8 must use the guest comparison
                d_form(14, 4, 0, 1),
            ];
            for (x, y) in cases {
                for nj in [0, 1 << 16] {
                    let mut state = random_state(&mut random);
                    state.vscr = nj | 1;
                    state.fpscr = crate::interpreter::float::fpscr::RN_POSITIVE;
                    state.fpr[5] = 1.0;
                    state.fpr[6] = f64::EPSILON / 2.0;
                    state.gpr[3] = u64::from(nj != 0);
                    state.vr[32] = vector_words(x.map(f32::to_bits));
                    state.vr[33] = vector_words(y.map(f32::to_bits));
                    compare(&mut pair, &program, state, random.next(), true);
                }
            }
        }
    }
}

/// A float result read by later float operations is not flushed again (`flushed_vrs`), but a
/// register written otherwise since is: denormal operands through a chain, a logical write in
/// between and minimum/maximum (whose results are not flushed again) match the interpreter, in
/// both VSCR modes
#[test]
fn vector_float_chains_flush_like_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xF1A5_4ED0);
    let va = |xo: u32, d: u32, a: u32, b: u32| (4 << 26) | (d << 21) | (a << 16) | (b << 11) | xo;
    const VADDFP: u32 = 10;
    const VSUBFP: u32 = 74;
    const VMAXFP: u32 = 1034;
    const VMINFP: u32 = 1098;
    const VOR: u32 = 1156;
    // vD = vA × vC + vB
    let vmaddfp = |d: u32, a: u32, c: u32, b: u32| {
        (4 << 26) | (d << 21) | (a << 16) | (b << 11) | (c << 6) | 46
    };
    let program = [
        va(VADDFP, 10, 1, 2),
        va(VMINFP, 11, 10, 3),
        va(VMAXFP, 12, 11, 4),
        // v10 written by a logical operation: a denormal again, flushed when read
        va(VOR, 10, 5, 5),
        va(VSUBFP, 13, 10, 12),
        vmaddfp(14, 13, 11, 10),
        va(VADDFP, 15, 14, 12),
        va(VMINFP, 16, 5, 15),
    ];
    let denormals = [0x0000_0001, 0x8000_0001, 0x007F_FFFF, 0x0040_0000];
    for round in 0..64 {
        let mut state = random_state(&mut random);
        state.vscr = (round as u32 & 1) << 16;
        for register in 1..=5 {
            state.vr[register] = vector_words(std::array::from_fn(|_| match random.below(3) {
                0 => denormals[random.below(denormals.len() as u64) as usize],
                1 => 0x0000_0000,
                _ => ((random.below(64) as f32 - 32.0) * 1.0e-39).to_bits(),
            }));
        }
        compare_budget_open(
            &mut pair,
            &program,
            state,
            random.next(),
            round % 2 == 0,
            10_000,
        );
    }
}

#[test]
fn directed_rounding_matches_native_at_exponent_limits() {
    let Some(mut pair) = Pair::new() else { return };
    let program = [
        0xfc61_00b2, // fmul f3, f1, f2
        0xfc81_1024, // fdiv f4, f1, f2
        0xfcc1_28ba, // fmadd f6, f1, f2, f5
        0xfce0_082c, // fsqrt f7, f1
        SC,
    ];
    let tiny = f64::from_bits(1);
    // The product rounds to a normal number but its low bit is 2^-1075.
    let small = (0.75 * f64::MIN_POSITIVE / f64::EPSILON).next_up();
    let factor = 1.5f64.next_up();
    for (a, c, b) in [
        (tiny, 0.5, 0.0),
        (tiny, 2.0, -tiny),
        (tiny, 3.0, 1.0),
        (tiny, tiny, -0.0),
        (f64::MIN_POSITIVE, 0.5f64.next_up(), -f64::MIN_POSITIVE),
        (small, factor, -(small * factor)),
        (f64::MAX, factor, -f64::MAX),
    ] {
        for sign in [1.0, -1.0] {
            for mode in 0..4 {
                let mut state = ThreadState {
                    pc: CODE,
                    fpscr: mode,
                    ..Default::default()
                };
                state.fpr[1] = sign * a;
                state.fpr[2] = c;
                state.fpr[5] = sign * b;
                compare(&mut pair, &program, state, mode.into(), true);
            }
        }
    }
}

/// Scalar blocks follow FPSCR[RN] in all four modes, including a change
/// made by the interpreter's mtfsfi handler inside the block.
#[test]
fn scalar_floats_round_by_fpscr_in_translated_blocks() {
    const FLOAT: u32 = 63;
    const SINGLE: u32 = 59;
    let a_form = |op: u32, d: u32, a: u32, b: u32, c: u32, xo: u32| {
        (op << 26) | (d << 21) | (a << 16) | (b << 11) | (c << 6) | (xo << 1)
    };
    let x_form = |d: u32, b: u32, xo: u32| (FLOAT << 26) | (d << 21) | (b << 11) | (xo << 1);
    // mtfsfi 7, imm: FPSCR bits 28-31, RN in the low two
    let set_rounding = |mode: u32| (FLOAT << 26) | (7 << 23) | (mode << 12) | (134 << 1);
    let program = [
        a_form(FLOAT, 3, 1, 2, 0, 21),   // fadd f3, f1, f2
        a_form(FLOAT, 4, 1, 2, 0, 20),   // fsub f4, f1, f2
        a_form(FLOAT, 6, 1, 0, 2, 25),   // fmul f6, f1, f2
        a_form(FLOAT, 7, 1, 5, 0, 18),   // fdiv f7, f1, f5
        a_form(FLOAT, 8, 0, 2, 0, 22),   // fsqrt f8, f2
        a_form(FLOAT, 9, 1, 5, 2, 29),   // fmadd f9, f1, f2, f5
        a_form(FLOAT, 10, 1, 5, 2, 30),  // fnmsub f10, f1, f2, f5
        a_form(SINGLE, 11, 1, 2, 0, 21), // fadds f11, f1, f2
        x_form(12, 7, 12),               // frsp f12, f7
        x_form(13, 14, 814),             // fctid f13, f14
        x_form(15, 16, 846),             // fcfid f15, f16
        set_rounding(0),
        a_form(FLOAT, 17, 1, 2, 0, 21), // fadd f17, f1, f2 (to nearest now)
        SC,
    ];
    let run = |native: bool, mode: u32| {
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
        state.fpr[2] = 1.0 / 3.0;
        state.fpr[5] = 3.0;
        state.fpr[14] = 2.5;
        state.fpr[16] = f64::from_bits((1 << 60) + 1);
        let translated = if native {
            let mut jit = Jit::<PagedMemory>::new();
            assert!(jit.enabled(), "Requires native AArch64 JIT");
            jit.run(&mut state, &mut memory, 100);
            jit.statistics().guest_instructions
        } else {
            Interpreter::new().run(&mut state, &mut memory, 100);
            0
        };
        (state.fpr.map(f64::to_bits), state.fpscr, translated)
    };
    for mode in 0..4 {
        let (expected, expected_fpscr, _) = run(false, mode);
        let (actual, fpscr, translated) = run(true, mode);
        assert!(translated > 0, "RN={mode}: the block was not translated");
        assert_eq!(fpscr, expected_fpscr, "RN={mode}: FPSCR");
        for register in 0..32 {
            assert_eq!(
                actual[register], expected[register],
                "RN={mode}: f{register} {:016x} instead of {:016x}",
                actual[register], expected[register]
            );
        }
    }
}

/// Pure scalar float blocks run natively via ARM64 `FPCR.RMode` (zero slow-path handler stubs),
/// and chaining between a scalar block (`FPSCR[RN] != 0`) and a VMX block keeps VMX rounding to
/// nearest while restoring scalar rounding on return.
#[test]
fn scalar_fpcr_rounding_emits_no_slow_stubs_and_chains_with_vmx() {
    let Some(mut pair) = Pair::new() else { return };
    const FLOAT: u32 = 63;
    const SINGLE: u32 = 59;
    let a_form = |op: u32, d: u32, a: u32, b: u32, c: u32, xo: u32| {
        (op << 26) | (d << 21) | (a << 16) | (b << 11) | (c << 6) | (xo << 1)
    };
    let x_form_fp = |d: u32, b: u32, xo: u32| (FLOAT << 26) | (d << 21) | (b << 11) | (xo << 1);
    let scalar_ops = [
        a_form(FLOAT, 3, 1, 2, 0, 21),   // fadd
        a_form(FLOAT, 4, 1, 2, 0, 20),   // fsub
        a_form(FLOAT, 6, 1, 0, 2, 25),   // fmul
        a_form(FLOAT, 7, 1, 5, 0, 18),   // fdiv
        a_form(FLOAT, 8, 0, 2, 0, 22),   // fsqrt
        a_form(FLOAT, 9, 1, 5, 2, 29),   // fmadd
        a_form(FLOAT, 10, 1, 5, 2, 30),  // fnmsub
        a_form(SINGLE, 11, 1, 2, 0, 21), // fadds
        x_form_fp(12, 7, 12),            // frsp
        x_form_fp(13, 14, 814),          // fctid
        x_form_fp(15, 16, 846),          // fcfid
        SC,
    ];
    let decoder = crate::isa::decode::Decoder::new();
    let interpreter = Interpreter::<PagedMemory>::new();
    let translated = super::translate::translate(
        CODE,
        |pc| {
            scalar_ops
                .get(((pc.wrapping_sub(CODE)) / 4) as usize)
                .copied()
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
            system_call: 0x1000,
            read: 0x2000,
            write: 0x3000,
            usage_mark: 0,
        },
        super::translate::Options::default(),
        &|_| None,
        |_| false,
    )
    .expect("pure scalar float block must translate");
    assert!(
        !translated.cold_calls_helper(),
        "pure scalar float block must not emit slow-path handler stubs for RN != 0"
    );

    // Chained scalar (RN != 0) -> VMX (vaddfp128: must round to nearest!) -> scalar (RN != 0).
    const NOP: u32 = 0x6000_0000;
    const VMX_AT: usize = 80;
    const SCALAR2_AT: usize = 160;
    let branch = |offset: i32| (18 << 26) | ((offset * 4) as u32 & 0x03FF_FFFC);
    let mut random = Random(0xF3_0003);
    let vadd = vector_instances(&decoder, "vaddfp128", &mut random, 1)[0];
    let mut program = vec![
        a_form(FLOAT, 3, 1, 2, 0, 21), // fadd f3, f1, f2 (under FPSCR[RN])
        branch((VMX_AT - 1) as i32),
    ];
    program.resize(VMX_AT, NOP);
    program.push(vector_float_registers(vadd, "vaddfp128", 30, 20, 21));
    program.push(branch((SCALAR2_AT - program.len()) as i32));
    program.resize(SCALAR2_AT, NOP);
    program.push(a_form(FLOAT, 4, 1, 5, 0, 18)); // fdiv f4, f1, f5 (under FPSCR[RN])
    for mode in 0..4 {
        let mut state = random_state(&mut random);
        state.fpscr = mode;
        state.fpr[1] = 1.0;
        state.fpr[2] = 1.0 / 3.0;
        state.fpr[5] = 3.0;
        // 1.0 + 2^-24 rounds to 1.0 in RN/RZ/RM, but to 1.0 + 2^-23 in RP (mode=2):
        // VMX must keep rounding to nearest regardless of FPSCR[RN]!
        state.vr[20] = vector_words([1.0f32.to_bits(); 4]);
        state.vr[21] = vector_words([f32::from_bits(0x3380_0000).to_bits(); 4]);
        compare_budget_open(&mut pair, &program, state, random.next(), true, 100);
    }
}

#[test]
fn scalar_fpcr_follows_mixed_mtfsf_hooks_and_interpreted_writes() {
    use super::CallAnswer;
    use crate::interpreter::float::fpscr::{RN_NEAREST, RN_POSITIVE};

    let decoder = crate::isa::decode::Decoder::new();
    let vadd = vector_instances(&decoder, "vaddfp128", &mut Random(0xF3_0003), 1)[0];
    let program = [
        0xFC02_158E, // mtfsf 0x01,f2 changes scalar rounding, leaving VMX at nearest
        vector_float_registers(vadd, "vaddfp128", 30, 20, 21),
        0x4800_0004, // branch to a pure scalar block
        0xFC85_302A, // fadd f4,f5,f6
        SC,
        0xFCE5_302A,                                               // fadd f7,f5,f6
        (63 << 26) | (7 << 23) | (RN_POSITIVE << 12) | (134 << 1), // mtfsfi 7,2
        0xFD05_302A,                                               // fadd f8,f5,f6
        SC,
    ];
    for fast in [false, true] {
        let Some(mut pair) = Pair::new() else { return };
        let mut memory = PagedMemory::new(fast);
        for (i, word) in program.into_iter().enumerate() {
            memory.write_u32(CODE + 4 * i as u32, word).unwrap();
        }
        // Repeat with the blocks linked. A dispatch through Rust would
        // initialize a fresh context and hide a stale mode in the chain.
        for _ in 0..2 {
            let mut state = ThreadState {
                pc: CODE,
                fpscr: RN_NEAREST,
                ..Default::default()
            };
            state.fpr[2] = f64::from_bits(u64::from(RN_POSITIVE));
            state.fpr[5] = 1.0;
            state.fpr[6] = f64::EPSILON / 2.0;
            state.vr[20] = vector_words([1.0f32.to_bits(); 4]);
            state.vr[21] = vector_words([(f32::EPSILON / 2.0).to_bits(); 4]);
            let mut hook = |s: &mut ThreadState, _: &mut PagedMemory, site| {
                if site == CODE + 4 * 4 {
                    s.fpscr = RN_NEAREST;
                    CallAnswer::Continue
                } else {
                    CallAnswer::EndSlice
                }
            };
            let count = program.len() as u64;
            assert_eq!(
                pair.jit
                    .run_with_calls(&mut state, &mut memory, count, Some(&mut hook)),
                (count, None)
            );
            assert_eq!(state.vr[30], state.vr[20]);
            assert_eq!(state.fpr[4], 1.0 + f64::EPSILON, "mixed mtfsf");
            assert_eq!(state.fpr[7], 1.0, "system call");
            assert_eq!(state.fpr[8], 1.0 + f64::EPSILON, "interpreted mtfsfi");
            assert_eq!(state.fpscr, RN_POSITIVE);
        }
    }
}

/// Differential tests for `vcfpuxws128` / `vctuxs`, `mffs` / `mtfsf`, and `rldimi` (the top
/// non-syscall interpreter fallbacks in Far Cry 3).
#[test]
fn vcfpuxws128_mffs_mtfsf_and_rldimi_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xFC3_0420);

    // 1. vcfpuxws128 / vctuxs across scales and edge values (including -0.5, -1.0, -0.0,
    //    denormals, NaN, +/-inf, near 2^(32-s)).
    let decoder = crate::isa::decode::Decoder::new();
    let samples: [f32; 16] = [
        0.0,
        -0.0,
        -0.5,
        -0.999_999_94,
        -1.0,
        -2.5,
        1.5,
        255.75,
        (1u64 << 31) as f32,
        ((1u64 << 32) - 256) as f32,
        (1u64 << 32) as f32,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for mnemonic in ["vctuxs", "vcfpuxws128"] {
        let words = vector_instances(&decoder, mnemonic, &mut random, 16);
        for &word in &words {
            for chunk in samples.chunks_exact(4) {
                let mut state = random_state(&mut random);
                state.vscr = 1 << 16; // non-Java mode
                for vr in 0..128 {
                    state.vr[vr] = vector_words([
                        chunk[0].to_bits(),
                        chunk[1].to_bits(),
                        chunk[2].to_bits(),
                        chunk[3].to_bits(),
                    ]);
                }
                compare(&mut pair, &[word], state, random.next(), true);
            }
        }
    }

    // 2. mffs + mtfsf (full mask 0xFF and partial mask 0x01) changing FPSCR[RN] mid-block
    let program = [
        0xFC00_048E, // mffs f0
        0xFDFE_058E, // mtfsf 0xFF, f0 (from f0 -> wait: rb=0; use f2 below)
        0xFC20_048E, // mffs f1
        0xFDFE_158E, // mtfsf 0xFF, f2
        0xFC61_182A, // fadd f3, f1, f3 -> let's use f4, f5, f6
        0xFC85_302A, // fadd f4, f5, f6
        0xFC02_058E, // mtfsf 0x01, f0 (restore low nibble RN only)
        0xFCA5_302A, // fadd f5, f5, f6
    ];
    for initial_rn in 0..4u32 {
        for next_rn in 0..4u32 {
            let mut state = random_state(&mut random);
            state.fpscr = 0x1234_5670 | initial_rn;
            state.fpr[2] = f64::from_bits(0xABCD_EF00 | next_rn as u64);
            state.fpr[5] = 1.0;
            state.fpr[6] = 1.0 / 3.0;
            compare(&mut pair, &program, state, random.next(), true);
        }
    }

    // 3. rldimi and rldimi. (exact Far Cry 3 word + random encodings)
    let mut rldimi_words = vec![0x78A3_A04E, 0x78A3_A04F];
    for word in vector_instances(&decoder, "rldimi", &mut random, 16) {
        rldimi_words.push(word & !1);
        rldimi_words.push(word | 1);
    }
    for word in rldimi_words {
        let state = random_state(&mut random);
        compare(&mut pair, &[word], state, random.next(), true);
    }
}

/// Vector instructions Far Cry 3 ran through the interpreter's handler a million times a
/// second, translated now: their words as the game has them, on values with denormals (both
/// VSCR modes), NaNs, infinities, zeros and integers, agree with the interpreter bit for bit.
#[test]
fn far_cry_vector_instructions_agree_with_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xFC3_0B1E);
    let program = [
        0x118B_482F, // vnmsubfp
        0x1066_036F, // vnmsubfp
        0x152B_6150, // vnmsubfp128
        0x158A_5950, // vnmsubfp128
        0x192F_A2B1, // vcsxwfp128 (scale 15)
        0x18CF_5AB5, // vcsxwfp128
        0x1BFF_7AF1, // vcuxwfp128 (scale 31)
        0x1000_590A, // vrefp
        0x19A0_EE31, // vrefp128
        0x1180_514A, // vrsqrtefp
        0x1800_FE71, // vrsqrtefp128
        0x1BC0_F335, // vrfim128
        0x1800_EBF1, // vrfiz128
        0x1980_E371, // vrfin128
        0x1BFD_E62D, // vcmpequw128
        0x1999_DA21, // vcmpequw128
        0x1B64_DFF5, // vupkd3d128 NORMSHORT2
        0x1B84_D7F5, // vupkd3d128 NORMSHORT2
        0x1B30_07F4, // vupkd3d128 NORMSHORT4 (NHL Legacy Edition 83729174)
        0x1AD0_F7F7, // vupkd3d128 NORMSHORT4
        0x1B40_EFF5, // vupkd3d128 D3DCOLOR
        0x7C00_388E, // lvewx
        0x13C7_5087, // lvewx128
    ];
    let special = [
        0x0000_0001, // denormals
        0x8000_0001,
        0x007F_FFFF,
        0x0000_0000, // zeros
        0x8000_0000,
        0x7F80_0000, // infinities
        0xFF80_0000,
        0x7FC0_0001, // quiet and signaling NaNs
        0x7F80_0001,
        0x3F80_0000, // 1.0, -2.5
        0xC020_0000,
        0x0000_7FFF, // small and large integers
        0xFFFF_8000,
    ];
    for round in 0..64 {
        let mut state = random_state(&mut random);
        state.vscr = (round as u32 & 1) << 16;
        for register in state.vr.iter_mut() {
            *register = vector_words(std::array::from_fn(|_| match random.below(3) {
                0 => special[random.below(special.len() as u64) as usize],
                1 => ((random.below(2000) as f32 - 1000.0) / 7.0).to_bits(),
                _ => random.next() as u32,
            }));
        }
        compare_budget_open(
            &mut pair,
            &program,
            state,
            random.next(),
            round % 2 == 0,
            10_000,
        );
    }
}

/// Integer instructions Far Cry 3 ran through the interpreter's handler (subfze, adde, addc,
/// divd, sradi, mulhwu: 800 000 in a 130 s run) and their relatives, translated: random
/// operands (zero, MIN, -1 and carries among them), recorded forms and chains through CA,
/// agree with the interpreter.
#[test]
fn carry_divide_and_high_multiply_agree_with_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x00CA_0B1E);
    let xs_form = |rs: u32, ra: u32, sh: u32, rc: bool| {
        (31 << 26)
            | (rs << 21)
            | (ra << 16)
            | ((sh & 31) << 11)
            | (413 << 2)
            | ((sh >> 5) << 1)
            | rc as u32
    };
    let rows: [(&str, u32); 12] = [
        ("addc", 10),
        ("adde", 138),
        ("subfze", 200),
        ("subfme", 232),
        ("divd", 489),
        ("divw", 491),
        ("divwu", 459),
        ("mulhwu", 11),
        ("mulhd", 73),
        ("mulhdu", 9),
        ("mulld", 233),
        ("divdu", 457),
    ];
    for round in 0..2048 {
        let register = |random: &mut Random| random.below(4) as u32 + 3;
        let program: Vec<u32> = (0..12)
            .map(|_| {
                let rc = random.below(2) == 1;
                if random.below(5) == 0 {
                    let (s, a) = (register(&mut random), register(&mut random));
                    let word = xs_form(s, a, random.below(64) as u32, rc);
                    assert_eq!(decoder.decode(word).unwrap().opcode.mnemonic, "sradi");
                    word
                } else {
                    let (name, xo) = rows[random.below(rows.len() as u64) as usize];
                    let (t, a, b) = (
                        register(&mut random),
                        register(&mut random),
                        register(&mut random),
                    );
                    let word = x_form(t, a, b, xo, rc);
                    assert_eq!(decoder.decode(word).unwrap().opcode.mnemonic, name);
                    word
                }
            })
            .collect();
        let mut state = random_state(&mut random);
        for register in &mut state.gpr[3..11] {
            *register = match random.below(8) {
                0 => 0,
                1 => u64::MAX,
                2 => 1 << 63,
                3 => 0xFFFF_FFFF,
                4 => 0x8000_0000,
                // Low bits clear: shifts that lose only zeros
                5 => (random.next() | 1 << 63) >> random.below(64) << random.below(64),
                _ => random.interesting(),
            };
        }
        compare_budget_open(
            &mut pair,
            &program,
            state,
            random.next(),
            round % 2 == 0,
            10_000,
        );
    }
}

/// vcmpbfp / vcmpbfp128 (with record forms) and fnabs, Far Cry 3's remaining handler calls
/// among vector and float instructions, translated: on denormals (both VSCR modes), NaNs,
/// infinities, zeros and ordinary values they agree with the interpreter bit for bit.
#[test]
fn bounds_compares_and_fnabs_agree_with_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0x00B0_0B1E);
    let program = [
        0x1064_2BC6,          // vcmpbfp.
        0x10A6_3BC6 & !0x400, // vcmpbfp
        0x1B15_ED89,          // vcmpbfp128
        0x19B8_F1C2,          // vcmpbfp128.
        0xFE4F_6110,          // fnabs
        0xFC20_1110,          // fnabs f1,f2
        0xFC60_1050,          // fneg f3,f2
        0xFC80_1210,          // fabs f4,f2
    ];
    let decoder = crate::isa::decode::Decoder::new();
    for (word, name) in program.iter().zip([
        "vcmpbfp",
        "vcmpbfp",
        "vcmpbfp128",
        "vcmpbfp128.",
        "fnabs",
        "fnabs",
        "fneg",
        "fabs",
    ]) {
        assert_eq!(
            decoder.decode(*word).unwrap().opcode.mnemonic,
            name,
            "{word:08x}"
        );
    }
    let special = [
        0x0000_0001, // denormals
        0x8000_0001,
        0x007F_FFFF,
        0x0000_0000, // zeros
        0x8000_0000,
        0x7F80_0000, // infinities
        0xFF80_0000,
        0x7FC0_0001, // quiet and signaling NaNs
        0x7F80_0001,
        0x3F80_0000, // 1.0, -2.5
        0xC020_0000,
        0x0000_7FFF, // small and large integers
        0xFFFF_8000,
    ];
    for round in 0..64 {
        let mut state = random_state(&mut random);
        state.vscr = (round as u32 & 1) << 16;
        for register in state.vr.iter_mut() {
            *register = vector_words(std::array::from_fn(|_| match random.below(3) {
                0 => special[random.below(special.len() as u64) as usize],
                1 => ((random.below(2000) as f32 - 1000.0) / 7.0).to_bits(),
                _ => random.next() as u32,
            }));
        }
        // Only the sign changes, in a signaling NaN too
        state.fpr[2] = f64::from_bits(match round % 4 {
            0 => 0x7FF0_0000_0000_0123,
            1 => 0xFFF0_0000_0000_0456,
            2 => 0x8000_0000_0000_0001,
            _ => random.next(),
        });
        if round % 4 == 0 {
            // One vector in every register: each word within its own bounds (record: all in)
            let same = state.vr[0];
            state.vr.iter_mut().for_each(|register| *register = same);
        }
        compare_budget_open(
            &mut pair,
            &program,
            state,
            random.next(),
            round % 2 == 0,
            10_000,
        );
    }
}

/// lvebx / lvehx / stvebx / stvehx (Far Cry 3: 4 million a 130 s run through the interpreter's
/// handler) translated: at every offset of a mapped block, the loaded vector, and the memory
/// after the stores, agree with the interpreter.
#[test]
fn vector_element_accesses_agree_with_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0x0E1E_0B1E);
    // r7 the address; vr3 / vr4 loaded, vr5 / vr6 stored
    let program = [
        x_form(3, 0, 7, 39, false),  // lvehx v3,0,r7
        x_form(4, 0, 7, 7, false),   // lvebx v4,0,r7
        x_form(5, 0, 7, 167, false), // stvehx v5,0,r7
        x_form(6, 0, 8, 135, false), // stvebx v6,0,r8
        x_form(9, 0, 7, 103, false), // lvx v9,0,r7: what the stores left
        x_form(10, 0, 8, 103, false),
    ];
    let decoder = crate::isa::decode::Decoder::new();
    for (word, name) in program
        .iter()
        .zip(["lvehx", "lvebx", "stvehx", "stvebx", "lvx", "lvx"])
    {
        assert_eq!(decoder.decode(*word).unwrap().opcode.mnemonic, name);
    }
    for round in 0..64u64 {
        for fast in [false, true] {
            let mut state = random_state(&mut random);
            state.gpr[7] = (DATA + 0x100 + round as u32) as u64;
            state.gpr[8] = (DATA + 0x300 + 3 * round as u32) as u64;
            compare_budget_open(&mut pair, &program, state, random.next(), fast, 10_000);
        }
    }
}

/// vupkd3d128 FLOAT16_2 / FLOAT16_4 (Far Cry 3: 58 000 a second through the interpreter's
/// handler) translated: halves of every kind (zeros, subnormals, normals, exponent 31, which
/// the format has as numbers) agree with the interpreter bit for bit in both VSCR modes.
#[test]
fn vupkd3d128_float16_agrees_with_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0x0F16_0B1E);
    let program = [
        0x1B4C_EFF5, // vupkd3d128 FLOAT16_2
        0x1B54_EFF5, // vupkd3d128 FLOAT16_4
        0x1B6C_DFF5, // vupkd3d128 FLOAT16_2
        0x1B74_DFF5, // vupkd3d128 FLOAT16_4
    ];
    for word in program {
        assert_eq!(decoder.decode(word).unwrap().opcode.mnemonic, "vupkd3d128");
    }
    let halves: [u16; 14] = [
        0x0000, 0x8000, // zeros
        0x0001, 0x8001, 0x03FF, 0x0200, // subnormals
        0x0400, 0x3C00, 0xC000, 0x7BFF, // normals
        0x7C00, 0xFC01, 0x7FFF, 0xFFFF, // exponent 31: numbers in this format
    ];
    for round in 0..64 {
        let mut state = random_state(&mut random);
        state.vscr = (round as u32 & 1) << 16;
        for register in state.vr.iter_mut() {
            *register = vector_words(std::array::from_fn(|_| {
                let mut half = || match random.below(2) {
                    0 => halves[random.below(halves.len() as u64) as usize] as u32,
                    _ => random.next() as u32 & 0xFFFF,
                };
                (half() << 16) | half()
            }));
        }
        compare_budget_open(
            &mut pair,
            &program,
            state,
            random.next(),
            round % 2 == 0,
            10_000,
        );
    }
}

/// Far Cry 3's twi / tdi (trapping or not), addme, rlwnm and an ldarx / stdcx. pair
/// agree with the interpreter.
#[test]
fn far_cry_integer_instructions_agree_with_the_interpreter() {
    let Some(mut pair) = Pair::exclusive() else {
        return;
    };
    let mut random = Random(0xFC3_1A7E);
    let program = [
        0x7C63_01D4, // addme r3, r3
        0x7D4A_01D4, // addme r10, r10
        0x5EE8_D03E, // rlwnm r8, r23, r26, 0, 31
        0x5D06_503E, // rlwnm r6, r8, r10, 0, 31
        0x5EBC_B03E, // rlwnm
        0x0CAA_FFFF, // twi 5, r10, -1 (equal or unsigned greater)
        0x08CB_0000, // tdi 6, r11, 0 (equal or unsigned less)
        0x0CC4_0000, // twi 6, r4, 0
        0x7D20_58A8, // ldarx r9, 0, r11
        0x7CC0_59AD, // stdcx. r6, 0, r11
        0x7D00_18A8, // ldarx r8, 0, r3
    ];
    for round in 0..256 {
        let mut state = random_state(&mut random);
        // Reservations on data: aligned doublewords, sometimes an unaligned one
        let misaligned = if round % 8 == 0 { 4 } else { 0 };
        state.gpr[11] = u64::from(DATA + 8 * random.below(64) as u32 + misaligned);
        if round % 3 == 0 {
            state.gpr[3] = state.gpr[11];
        }
        compare_budget_open(
            &mut pair,
            &program,
            state,
            random.next(),
            round % 2 == 0,
            10_000,
        );
    }
}

#[test]
fn binary_vmx_rhs_preserves_nan_priority_signed_zeros_and_subnormals() {
    let Some(mut pair) = Pair::new() else { return };
    let decoder = crate::isa::decode::Decoder::new();
    let mut random = Random(0xB1_128);
    for op in ["vaddfp", "vsubfp", "vmulfp128", "vminfp", "vmaxfp"] {
        let seed = vector_instances(&decoder, op, &mut random, 1)[0];
        let word = vector_float_registers(seed, op, 3, 1, 2);
        for nj in [0, 1 << 16] {
            let mut state = random_state(&mut random);
            state.vscr = nj;
            state.vr[1] = vector_words([0x7fc0_1234, 0x3f80_0000, 0, 0x8000_0000]);
            state.vr[2] = vector_words([0xff80_0001, 0x7f80_1234, 1, 0x8000_0001]);
            compare(&mut pair, &[word], state.clone(), random.next(), true);
            // Mixing scalar and vector FP forces software flushing.
            compare(&mut pair, &[0xfc00_002a, word], state, random.next(), true);
        }
    }
}

#[test]
fn in_block_vector_loop_preserves_proven_quiet_invariants_and_snan_priority() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xFC3_9A11);
    let va = |xo: u32, d: u32, a: u32, b: u32| (4 << 26) | (d << 21) | (a << 16) | (b << 11) | xo;
    const VADDFP: u32 = 10;
    const VSUBFP: u32 = 74;
    // Pre-loop float ops prove v2 and v3 flushed & SNaN-free (`LoopEntry::quiet`); v5 is an
    // untouched input whose SNaN priority must still be checked when v1 holds QNaN.
    let program = [
        va(VADDFP, 2, 2, 6),
        va(VADDFP, 3, 3, 6),
        // Loop head:
        va(VSUBFP, 10, 1, 2),
        va(VADDFP, 1, 1, 3),
        va(VADDFP, 4, 1, 5),
        0x4200_FFF4, // bdnz -12
    ];
    let mut finite = random_state(&mut random);
    finite.ctr = 8;
    finite.vscr = 1 << 16;
    finite.vr[1] = vector_words([
        1.0f32.to_bits(),
        2.0f32.to_bits(),
        (-1.5f32).to_bits(),
        0.25f32.to_bits(),
    ]);
    finite.vr[2] = vector_words([
        0.5f32.to_bits(),
        (-0.25f32).to_bits(),
        3.0f32.to_bits(),
        1.25f32.to_bits(),
    ]);
    finite.vr[3] = vector_words([0.125f32.to_bits(); 4]);
    finite.vr[5] = vector_words([0.5f32.to_bits(); 4]);
    finite.vr[6] = vector_words([0.0f32.to_bits(); 4]);
    compare_budget_open(
        &mut pair,
        &program,
        finite.clone(),
        random.next(),
        true,
        1_000,
    );

    // QNaN in v1 (operand 1) and SNaN with distinct payload in untouched v5 (operand 2):
    // PowerPC VMX NaN priority picks v1 (operand 1) quieted over SNaN v5, while v5 itself in
    // ThreadState remains an unquieted SNaN after the loop finishes.
    let mut snan_case = finite;
    snan_case.ctr = 4;
    snan_case.vr[1] = vector_words([0x7FC0_0111, 1.0f32.to_bits(), 0x7FC0_0222, 2.0f32.to_bits()]);
    snan_case.vr[5] = vector_words([
        0x7F80_0999,
        0.5f32.to_bits(),
        0x7F80_0888,
        0.25f32.to_bits(),
    ]);
    compare_budget_open(&mut pair, &program, snan_case, random.next(), true, 1_000);
}

#[test]
fn masked_words_set_cr0_and_branch_like_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xA4D5);
    // Overwrite the source. Check the upper half, CR0 including SO, and
    // the immediately following branch that consumes live host flags.
    let rotate = |sh: u32, mb: u32, me: u32| {
        (21 << 26) | (3 << 21) | (3 << 16) | (sh << 11) | (mb << 6) | (me << 1) | 1
    };
    for mask in [
        d_form(28, 3, 3, 0),
        d_form(28, 3, 3, 0x5355),
        d_form(29, 3, 3, 0x8000),
        d_form(29, 3, 3, 0xAF00),
        rotate(0, 0, 7),
        rotate(5, 16, 23),
        rotate(0, 0, 31),
        rotate(9, 24, 7),
    ] {
        for low in [0, 0x8000_0000, 0x7FFF_FFFF, u32::MAX] {
            for bit in 0..4 {
                let mut state = random_state(&mut random);
                state.gpr[3] = 0xDEAD_BEEF_0000_0000 | u64::from(low);
                let program = [mask, 0x4180_0008 | (bit << 16), 0x3884_0001];
                compare(&mut pair, &program, state, random.next(), true);
            }
        }
    }
}

#[test]
fn carry_results_branch_on_the_wrapped_low_word() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xADD1_C000);
    for (low, imm) in [
        (0x7FFF_FFFFu32, 1i16),
        (0x8000_0000, -1),
        (0xFFFF_FFFF, 1),
        (0x7FFF_FFFF, 4096),
        (0x8000_0000, i16::MIN),
        (0x8000, i16::MIN),
    ] {
        for bit in 0..4 {
            let mut state = random_state(&mut random);
            state.gpr[4] = 0x1234_5678_0000_0000 | u64::from(low);
            let program = [
                0x3484_0000 | imm as u16 as u32, // addic. r4,r4,imm
                0x4180_0008 | (bit << 16),       // bc 12,bit,+8
                0x38A5_0001,                     // addi r5,r5,1
                SC,
            ];
            compare(&mut pair, &program, state, random.next(), true);
        }
    }
}

#[test]
fn direct_flag_branches_and_prequieted_loop_vrs_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xFC3_D12E);
    // Signed cmpi, unsigned cmpli, and record addic. immediately followed by bc (both forward
    // side-exits and backward loop branches), plus a loop reading SNaN v5 as both float and raw
    // vor (must preserve raw SNaN bits in v7 while still picking QNaN v1 in vaddfp).
    let va = |xo: u32, d: u32, a: u32, b: u32| (4 << 26) | (d << 21) | (a << 16) | (b << 11) | xo;
    let program = [
        // Loop head (PC + 0):
        va(10, 4, 1, 5),   // vaddfp v4, v1, v5 (v5 read as float AND below by vor)
        va(10, 6, 1, 2),   // vaddfp v6, v1, v2 (v2 read ONLY as float: prequieted in preheader)
        va(1156, 7, 5, 5), // vor v7, v5, v5 (raw copy of v5: must keep unquieted SNaN bit 22 = 0)
        0x2B03_000A,       // cmpli cr6, 0, r3, 10
        0x4198_0010,       // bc 12, 24 (cr6 LT, unsigned LO), +16 -> PC + 0x24
        0x3484_FFFF,       // PC + 0x14: addic. r4, r4, -1
        0x4082_FFE8,       // PC + 0x18: bc 4, 2 (cr0 NE), -24 -> PC + 0
        0x4800_0010,       // PC + 0x1C: b +16 -> PC + 0x2C (end)
        0x3863_FFFF,       // PC + 0x20: addi r3, r3, -1
        0x2F03_FFFE,       // PC + 0x24: cmpi cr6, 0, r3, -2
        0x4199_FFD8,       // PC + 0x28: bc 12, 25 (cr6 GT, signed GT), -40 -> PC + 0
    ];
    for round in 0..32 {
        let mut state = random_state(&mut random);
        state.vscr = 1 << 16;
        state.gpr[3] = if round % 2 == 0 { 5 } else { 15 };
        state.gpr[4] = 4;
        state.vr[1] = vector_words([
            0x7FC0_0111,
            1.5f32.to_bits(),
            0x7F80_0333,
            (-2.0f32).to_bits(),
        ]);
        state.vr[2] = vector_words([
            0x7F80_0777,
            0.25f32.to_bits(),
            0x7FC0_0444,
            0.5f32.to_bits(),
        ]);
        state.vr[5] = vector_words([0x7F80_0999, 2.0f32.to_bits(), 0x7F80_0888, 1.0f32.to_bits()]);
        compare_budget_open(&mut pair, &program, state, random.next(), true, 1_000);
    }
}

#[test]
fn a_vr_quieted_for_one_loop_is_quieted_again_for_the_next() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xFC3_2100);
    let vaddfp = |d: u32, a: u32, b: u32| (4 << 26) | (d << 21) | (a << 16) | (b << 11) | 10;
    // v2 is only read as float by both loops: its signaling NaN is made quiet in the host
    // register before the first one, while the state keeps the guest's bits
    let program = [
        vaddfp(4, 1, 2),
        0x3484_FFFF, // addic. r4, r4, -1
        0x4082_FFF8, // bne -8
        vaddfp(6, 3, 2),
        0x34A5_FFFF, // addic. r5, r5, -1
        0x4082_FFF8, // bne -8
    ];
    let mut state = random_state(&mut random);
    state.vscr = 1 << 16;
    state.gpr[4] = 3;
    state.gpr[5] = 3;
    state.vr[1] = vector_words([1.0f32.to_bits(); 4]);
    state.vr[2] = vector_words([0x7F80_0777; 4]);
    // The first operand's NaN is the result: the host gives the second's when it is signaling
    state.vr[3] = vector_words([0x7FC0_0111; 4]);
    compare_budget_open(&mut pair, &program, state, random.next(), true, 1_000);
}

#[test]
fn scalar_fpcr_block_with_non_float_vmx_keeps_fpr_and_vr_caches_disjoint() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0xFC3_F920);
    let fadd = |d: u32, a: u32, b: u32| (63 << 26) | (d << 21) | (a << 16) | (b << 11) | (21 << 1);
    let vor = |d: u32, a: u32, b: u32| (4 << 26) | (d << 21) | (a << 16) | (b << 11) | 1156;
    // Scalar float arithmetic (`FloatMode::Scalar`) mixed with >6 FPRs and non-FPCR VMX instructions
    // (`vor`, `vspltw`, `vmrghw`): FPRs must stay in `d26..d31` and never alias cached VRs in
    // `v16..v25`.
    let program = [
        fadd(0, 0, 1),
        fadd(2, 2, 3),
        fadd(4, 4, 5),
        fadd(6, 6, 7),
        fadd(8, 8, 9),
        fadd(10, 10, 11),
        vor(0, 1, 2),
        vor(3, 4, 5),
        vor(6, 7, 8),
        fadd(12, 0, 6),
        fadd(13, 8, 10),
    ];
    for rn in 0..4u32 {
        let mut state = random_state(&mut random);
        state.fpscr = rn;
        for i in 0..14 {
            state.fpr[i] = (i as f64 + 1.25) * 0.5;
        }
        compare(&mut pair, &program, state, random.next(), true);
    }
}

#[test]
fn live_mftb_advances_monotonically_inside_a_single_jit_run() {
    let Some(mut pair) = Pair::new() else {
        return;
    };
    let mftb_r3 = (31 << 26) | (3 << 21) | spr_field(268) | (371 << 1);
    let mftb_r4 = (31 << 26) | (4 << 21) | spr_field(268) | (371 << 1);
    let mftbu_r5 = (31 << 26) | (5 << 21) | spr_field(269) | (371 << 1);
    // cmpld cr0, r4, r3
    let cmpld_r4_r3 = (31 << 26) | (1 << 21) | (4 << 16) | (3 << 11) | (32 << 1);
    // ble cr0, -12 (branch to mftb_r4 while CR0[GT] == 0)
    let ble_loop = (16 << 26) | (4 << 21) | (1 << 16) | ((-12i32 as u32) & 0xFFFC);
    let program = [mftb_r3, mftb_r4, mftbu_r5, cmpld_r4_r3, ble_loop, SC];

    let mut memory = PagedMemory::new(true);
    let mut code: Vec<u32> = vec![SC; (PAGE / 4) as usize];
    code[..program.len()].copy_from_slice(&program);
    let code_bytes: Vec<u8> = code.iter().flat_map(|word| word.to_be_bytes()).collect();
    memory.fill(CODE, &code_bytes);

    let base = 0x0000_0005_0000_1000u64;
    let mut state = ThreadState::default();
    state.pc = CODE;
    state.time_base = crate::state::TimeBase::live_now(base);
    assert_ne!(state.time_base.origin, 0);

    let (_steps, exit) = pair.jit.run(&mut state, &mut memory, 500_000);
    assert_eq!(exit, Some(Exit::SystemCall { level: 0 }));
    assert!(state.gpr[3] >= base);
    assert!(
        state.gpr[4] > state.gpr[3],
        "mftb must advance within a single JIT quantum without leaving guest code: start={}, end={}",
        state.gpr[3],
        state.gpr[4],
    );
    assert_eq!(state.gpr[5], state.gpr[4] >> 32);
    assert!(state.time_base.current() >= state.gpr[4]);
}

#[test]
fn entry_mode_changes_invalidate_previously_compiled_blocks() {
    let mut memory = PagedMemory::new(true);
    memory.write_u32(0x100, 0x8064_0000).unwrap(); // lwz r3, 0(r4)
    memory.write_u32(0x104, 0x4400_0002).unwrap(); // sc
    memory.write_u32(0x200, 0x1234_5678).unwrap();
    let mut jit = Jit::new();

    for fast in [true, false, true] {
        memory.fast = fast;
        let mut state = ThreadState {
            pc: 0x100,
            ..Default::default()
        };
        state.gpr[4] = 0x200;
        let (retired, exit) = jit.run(&mut state, &mut memory, 2);
        assert!(matches!(exit, Some(Exit::SystemCall { .. })));
        assert_eq!(retired, 2);
        assert_eq!(state.gpr[3], 0x1234_5678);
    }
}

/// Whether `code` holds a load with acquire (LDAPR or LDAR) of `bytes`
fn loads_with_acquire(code: &[u32], bytes: u32) -> usize {
    let kinds = [false, true].map(|rcpc| super::arm64::load_acquire(bytes, rcpc, 0, 0));
    let load = |word: &&u32| kinds.contains(&(**word & 0xFFFF_FC00));
    code.iter().filter(load).count()
}

#[test]
fn loads_deciding_a_branch_are_ordered_before_later_loads() {
    // Shadow of Mordor, the render thread at 82209658: the ring's write index compared, then
    // the command read behind the branch
    const INDEX: [u32; 3] = [0x8143_0128, 0x7F0B_5040, 0x409A_0044]; // lwz, cmpl cr6, bne cr6
    const FLAG: [u32; 3] = [0x8943_0038, 0x2B0A_0000, 0x419A_0018]; // lbz, cmpli cr6, beq cr6
    const BIT: [u32; 3] = [0x8143_0000, 0x554A_07FF, 0x4182_0010]; // lwz, rlwinm. r10, beq
                                                                   // lwz r10, rlwinm. r11 of r10, lhz r11 (read after the test), beq
    const REUSED: [u32; 4] = [0x8143_0000, 0x554B_07FF, 0xA163_0008, 0x4182_0010];
    const STACK: [u32; 3] = [0x8141_0008, 0x2B0A_0000, 0x419A_0018]; // lwz r10,8(r1)
    const OTHER_FIELD: [u32; 3] = [0x8143_0000, 0x2B0A_0000, 0x4182_0010]; // cr6 set, cr0 read
    let count =
        |program: &[u32], bytes| loads_with_acquire(&shifted_store_code(program, true), bytes);
    super::set_ordered_stores(true);
    let ordered = [count(&INDEX, 4), count(&FLAG, 1), count(&BIT, 4)];
    let reused = [count(&REUSED, 4), count(&REUSED, 2)];
    let plain = [count(&STACK, 4), count(&OTHER_FIELD, 4)];
    super::set_ordered_stores(false);
    assert_eq!(ordered, [1, 1, 1]);
    assert_eq!(
        reused,
        [1, 0],
        "the tested word, not what its register got later"
    );
    assert_eq!(plain, [0, 0]);
    assert_eq!(count(&INDEX, 4), 0, "one host thread needs no order");
}

#[test]
fn acquire_loads_match_aligned_and_split_page_reads() {
    let mut memory = PagedMemory::new(true);
    memory.write_u32(0x5000, 0x8064_0000).unwrap(); // lwz r3,0(r4)
    memory.write_u32(0x5004, 0x2B03_0000).unwrap(); // cmpli cr6,r3,0
    memory.write_u32(0x5008, 0x419A_0008).unwrap(); // beq cr6,+8
    memory.write_u32(0x500C, SC).unwrap();
    let mut jit = Jit::new();
    super::set_ordered_stores(true);
    for address in [0x2000, 0x2002, 0x2FFE] {
        memory.write_u32(address, 0x89AB_CDEF).unwrap();
        let mut state = ThreadState {
            pc: 0x5000,
            ..Default::default()
        };
        state.gpr[4] = u64::from(address);
        let (_, exit) = jit.run(&mut state, &mut memory, 4);
        assert!(matches!(exit, Some(Exit::SystemCall { .. })));
        assert_eq!(state.gpr[3], 0x89AB_CDEF);
    }
    super::set_ordered_stores(false);
}

#[test]
fn release_stores_match_aligned_and_split_page_writes() {
    let mut memory = PagedMemory::new(true);
    memory.write_u32(0x5000, 0x9064_0000).unwrap(); // stw r3, 0(r4)
    memory.write_u32(0x5004, 0xF8A6_0000).unwrap(); // std r5, 0(r6)
    memory.write_u32(0x5008, 0x4400_0002).unwrap(); // sc
    let mut jit = Jit::new();
    super::set_ordered_stores(true);
    for (word, doubleword) in [(0x2000, 0x2100), (0x2fff, 0x3ffd)] {
        let mut state = ThreadState {
            pc: 0x5000,
            ..Default::default()
        };
        state.gpr[3] = 0x1234_5678;
        state.gpr[4] = word;
        state.gpr[5] = 0x89AB_CDEF_0123_4567;
        state.gpr[6] = doubleword;
        let (retired, exit) = jit.run(&mut state, &mut memory, 3);
        assert!(matches!(exit, Some(Exit::SystemCall { .. })));
        assert_eq!(retired, 3);
        assert_eq!(memory.read_u32(word as u32).unwrap(), state.gpr[3] as u32);
        assert_eq!(memory.read_u64(doubleword as u32).unwrap(), state.gpr[5]);
    }
    super::set_ordered_stores(false);
}

#[test]
fn word_shifts_use_six_count_bits_and_preserve_branch_state() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0x5157);
    for count in 0..64 {
        for xo in [24, 536] {
            for record in [false, true] {
                let mut state = random_state(&mut random);
                state.gpr[3] = 0xFFFF_FFFF_8123_4567;
                state.gpr[4] = 0xFFFF_FFFF_FFFF_FFC0 | count;
                // Overwrite the count, then branch on CR0.EQ.
                let op = x_form(3, 4, 4, xo, record);
                let program = [op, 0x4182_0008, 0x38A5_0001];
                let fast = count & 1 == 0;
                compare_budget_open(&mut pair, &program, state, random.next(), fast, 1);
            }
        }
    }
}

#[test]
fn shift_counts_and_overlapping_registers_match_the_interpreter() {
    let Some(mut pair) = Pair::new() else { return };
    let mut random = Random(0x51F7);
    for count in [
        0,
        1,
        31,
        32,
        33,
        63,
        64,
        65,
        95,
        96,
        127,
        128,
        129,
        u64::MAX,
    ] {
        for xo in [24, 536, 27, 539, 792, 794] {
            // slw, srw, sld, srd, sraw, srad
            for dest in [3, 4, 5] {
                let mut state = random_state(&mut random);
                // Exactly bit 63 set distinguishes a 63-bit shift from losing all bits.
                if xo == 794 && dest == 4 {
                    state.gpr[3] = 1 << 63;
                }
                state.gpr[4] = count;
                let op = (31 << 26) | (3 << 21) | (dest << 16) | (4 << 11) | (xo << 1) | 1;
                compare(&mut pair, &[op], state, random.next(), true);
            }
        }
    }
}

/// A VMX128 float loop as a game's job workers run it (adds, subtracts, multiplies, compares,
/// selects and register copies of 4-float vectors; memory accesses left out): cost per pass
#[test]
#[ignore = "local native VMX float loop microbenchmark; run in release mode"]
fn benchmark_vmx128_float_loop() {
    use crate::memory::FlatMemory;
    use std::{hint::black_box, time::Instant};
    const LOOP: [u32; 84] = [
        0x151DC071, 0x155EF2F1, 0x155DB875, 0x149EF2F1, 0x153DB075, 0x8163008C, 0x14DEF2F1,
        0x81430080, 0x7D6B3050, 0x147EF2F1, 0x157EF2F1, 0x17BD1034, 0x556B2834, 0x153EF2F1,
        0x15BEF2F1, 0x7D6B3A14, 0x159EF2F1, 0x141EF2F1, 0x38E70001, 0x556B3032, 0x151540B4,
        0x7D6B5214, 0x155450B5, 0x111ADA2E, 0x394B0010, 0x153348B5, 0x392B0020, 0x390B0030,
        0x10E058C7, 0x10C050C7, 0x10A048C7, 0x108040C7, 0x15124075, 0x15515075, 0x14E87811,
        0x15304875, 0x1468E035, 0x144AD835, 0x18A8F921, 0x1507C811, 0x1509D035, 0x1BEAF921,
        0x1B89F921, 0x1543E035, 0x1522D835, 0x10AA396A, 0x1BA3F921, 0x1468C815, 0x1428D035,
        0x1BC2F921, 0x11442FEA, 0x1828F921, 0x1383572A, 0x1BEAF921, 0x1889F921, 0x10E6476A,
        0x154AE035, 0x15431AF1, 0x1529D835, 0x18A1F921, 0x191C3AC5, 0x110B3FAA, 0x14E1D035,
        0x116957EA, 0x114D406A, 0x1909F921, 0x11AC592A, 0x196AF921, 0x192A32C5, 0x155EF2F1,
        0x1927F921, 0x110059C7, 0x1180696A, 0x15A3C831, 0x194C2AC5, 0x159EF2F1, 0x112051C7,
        0x116A6AEA, 0x11AC5A2A, 0x114049C7, 0x11806A6A, 0x194C22C5, 0x114041C7, 0x4200FEB4,
    ];
    const PASSES: u64 = 200_000;
    const BUDGET: u64 = LOOP.len() as u64 * PASSES;
    let decoder = crate::isa::decode::Decoder::new();
    let mut memory = FlatMemory::new(CODE, PAGE as usize);
    for (index, &word) in LOOP.iter().enumerate() {
        let mnemonic = decoder
            .decode(word)
            .map(|d| d.opcode.mnemonic)
            .unwrap_or("");
        // Loads and stores left out: the vector arithmetic is measured
        let word = if ["lwz", "lvx128", "stvx128"].contains(&mnemonic) {
            0x6000_0000
        } else {
            word
        };
        memory.write_u32(CODE + index as u32 * 4, word).unwrap();
    }
    let mut state = ThreadState {
        pc: CODE,
        ctr: u64::MAX,
        vscr: 1 << 16,
        ..Default::default()
    };
    let mut random = Random(0x5EED_0F10);
    for register in 0..128 {
        state.vr[register] = (0..4).fold(0u128, |v, _| {
            let value = (random.next() % 2000) as f32 / 100.0 - 10.0;
            (v << 32) | u128::from(value.to_bits())
        });
    }
    let _engines = crate::test_engines::shared();
    let mut jit = Jit::new();
    assert!(jit.enabled(), "requires native AArch64 JIT");
    jit.run(&mut state, &mut memory, LOOP.len() as u64 * 20);
    let before = jit.statistics();
    let mut samples = Vec::new();
    for _ in 0..7 {
        let started = Instant::now();
        jit.run(&mut state, &mut memory, BUDGET);
        samples.push(started.elapsed().as_secs_f64() * 1e9 / PASSES as f64);
        black_box(&state);
    }
    samples.sort_by(f64::total_cmp);
    eprintln!(
        "VMX128_FLOAT_LOOP median_ns_per_pass={:.2} host_words_per_guest={:.2} code_bytes={} blocks={}",
        samples[3],
        before.main_words as f64 / before.guest_instructions as f64,
        before.code_bytes,
        before.blocks
    );
}

/// Host words and time per VMX instruction, one kind at a time (16 copies and a branch back)
#[test]
#[ignore = "local native VMX per-instruction microbenchmark; run in release mode"]
fn benchmark_vmx128_float_instructions() {
    use crate::memory::FlatMemory;
    use std::{hint::black_box, time::Instant};
    const COPIES: u32 = 16;
    const PASSES: u64 = 200_000;
    let decoder = crate::isa::decode::Decoder::new();
    for word in [
        0x17BD_1034u32, // vaddfp128 v61,v61,v2
        0x151D_C071,    // vsubfp128
        0x1515_40B4,    // vmulfp128
        0x111A_DA2E,    // vmaddfp
        0x18A8_F921,    // vcmpgtfp128
        0x10AA_396A,    // vsel
        0x155E_F2F1,    // vor128 (a copy)
        0x10E0_58C7,
        0x1468_E035,
    ] {
        let mnemonic = decoder
            .decode(word)
            .map(|d| d.opcode.mnemonic)
            .unwrap_or("?");
        let mut memory = FlatMemory::new(CODE, PAGE as usize);
        for index in 0..COPIES {
            memory.write_u32(CODE + index * 4, word).unwrap();
        }
        memory
            .write_u32(
                CODE + COPIES * 4,
                0x4800_0000 | ((-(COPIES as i32) * 4) as u32 & 0x03FF_FFFC),
            )
            .unwrap();
        let mut state = ThreadState {
            pc: CODE,
            vscr: 1 << 16,
            ..Default::default()
        };
        let mut random = Random(0x5EED_0F11);
        for register in 0..128 {
            state.vr[register] = (0..4).fold(0u128, |v, _| {
                let value = (random.next() % 2000) as f32 / 100.0 - 10.0;
                (v << 32) | u128::from(value.to_bits())
            });
        }
        let _engines = crate::test_engines::shared();
        let mut jit = Jit::new();
        assert!(jit.enabled(), "requires native AArch64 JIT");
        let budget = (COPIES as u64 + 1) * PASSES;
        jit.run(&mut state, &mut memory, (COPIES as u64 + 1) * 20);
        let before = jit.statistics();
        let mut samples = Vec::new();
        for _ in 0..5 {
            let started = Instant::now();
            jit.run(&mut state, &mut memory, budget);
            samples.push(started.elapsed().as_secs_f64() * 1e9 / (PASSES * COPIES as u64) as f64);
            black_box(&state);
        }
        samples.sort_by(f64::total_cmp);
        eprintln!(
            "VMX_OP {mnemonic:12} {word:08X} ns={:.3} host_words_per_guest={:.2}",
            samples[2],
            before.main_words as f64 / before.guest_instructions as f64
        );
    }
}

/// Census of the translator: every row of the instruction table, several encodings of each
/// (register fields and variant bits random), translated alone and twice in a row. Writes one
/// line per mnemonic variant: host words the second copy adds on the main path (the marginal
/// cost with the first one's registers cached), cold words, and whether the instruction goes
/// to its interpreter handler. Output: env FREY_JIT_CENSUS=<file>.
#[test]
#[ignore = "local translator census; run in release mode with FREY_JIT_CENSUS=<file>"]
fn translator_census() {
    use std::collections::BTreeMap;
    use std::fmt::Write as _;
    // A fallback handler address no instruction makes on its own: its MOVK (bits 32-47)
    // marks a call of an interpreter handler
    const FALLBACK: u64 = 0x7A51_0001_0000;
    const FALLBACK_MOVK: u32 = 0xF2C0_0000 | (0x7A51 << 5);
    const INSTANCES: usize = 24;
    let Some(path) = std::env::var_os("FREY_JIT_CENSUS") else {
        return;
    };
    let decoder = crate::isa::decode::Decoder::new();
    let interpreter = Interpreter::<PagedMemory>::new();
    let translate = |program: &[u32]| {
        super::translate::translate(
            CODE,
            |address| {
                program
                    .get(address.wrapping_sub(CODE) as usize / 4)
                    .copied()
            },
            |word| {
                let (mnemonic, handler) = interpreter.lookup(word)?;
                Some(super::translate::Decoded {
                    mnemonic,
                    handler: handler as *const () as usize as u64,
                })
            },
            super::translate::Helpers {
                fallback: FALLBACK,
                system_call: FALLBACK,
                read: 0x2000,
                write: 0x3000,
                usage_mark: 0,
            },
            super::translate::Options {
                fast: true,
                fastmem: true,
                ..Default::default()
            },
            &|_| None,
            |_| false,
        )
    };
    let mut random = Random(0xCE45_0001);
    // variant mnemonic -> (group, words of the second copy, cold words, fallback, example)
    let mut rows: BTreeMap<String, (String, Vec<i64>, Vec<i64>, usize, u32)> = BTreeMap::new();
    // Special-register moves by register: random SPR numbers almost never name LR or CTR
    const SPR_MOVES: [(&str, u32); 8] = [
        ("mflr", 0x7D88_02A6),
        ("mtlr", 0x7D88_03A6),
        ("mfctr", 0x7D89_02A6),
        ("mtctr", 0x7D69_03A6),
        ("mfxer", 0x7D81_02A6),
        ("mtxer", 0x7D81_03A6),
        ("mftb", 0x7D6C_42E6),
        ("mfvrsave", 0x7D80_42A6 | (8 << 11)),
    ];
    let words = crate::isa::table::all().map(|opcode| (opcode, None)).chain(
        SPR_MOVES
            .iter()
            .filter_map(|&(name, word)| Some((decoder.decode(word)?.opcode, Some((name, word))))),
    );
    for (opcode, fixed) in words {
        let mut found = 0;
        let mut tries = 0;
        while found < INSTANCES && tries < 200_000 {
            tries += 1;
            let word = match fixed {
                Some((_, word)) => word,
                None => opcode.value | (random.next() as u32 & !opcode.mask),
            };
            let Some(decoded) = decoder.decode(word) else {
                continue;
            };
            if decoded.opcode.mnemonic != opcode.mnemonic {
                continue;
            }
            found += 1;
            let (Some(one), Some(two)) = (translate(&[word]), translate(&[word, word])) else {
                continue;
            };
            let main = |t: &super::translate::Translation| t.code[..t.cold_start].len() as i64;
            let cold = |t: &super::translate::Translation| (t.code.len() - t.cold_start) as i64;
            // On the main path: the instruction itself goes to its handler (a slow path's
            // handler call, e.g. for an unaligned access, is cold)
            let fallback = one.code[..one.cold_start]
                .iter()
                .any(|&w| w & 0xFFFF_FFE0 == FALLBACK_MOVK);
            // With FREY_JIT_CENSUS_CODE=<dir>: the first encoding's code (two copies when the
            // block goes on), <mnemonic>-<word>.bin, for a disassembler
            if let Some(directory) = std::env::var_os("FREY_JIT_CENSUS_CODE") {
                let name = fixed.map_or_else(|| decoded.mnemonic(), |(name, _)| name.to_string());
                if !rows.contains_key(&name) {
                    let code = if two.instructions == 2 {
                        &two.code
                    } else {
                        &one.code
                    };
                    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let name = format!("{name}-{word:08X}.bin");
                    std::fs::write(std::path::Path::new(&directory).join(name), bytes).unwrap();
                }
            }
            let name = fixed.map_or_else(|| decoded.mnemonic(), |(name, _)| name.to_string());
            let entry = rows.entry(name).or_insert_with(|| {
                (
                    format!("{:?}", opcode.group),
                    Vec::new(),
                    Vec::new(),
                    0,
                    word,
                )
            });
            // An instruction that ends the block translates alone both times
            entry.1.push(if two.instructions == 2 {
                main(&two) - main(&one)
            } else {
                main(&one)
            });
            entry.2.push(cold(&one));
            entry.3 += usize::from(fallback);
        }
    }
    let mut text = String::from(
        "group\tmnemonic\tmain_min\tmain_max\tcold_max\tinterpreted\tencodings\texample\n",
    );
    for (mnemonic, (group, main, cold, fallback, example)) in &rows {
        writeln!(
            text,
            "{group}\t{mnemonic}\t{}\t{}\t{}\t{}\t{}\t{example:08X}",
            main.iter().min().unwrap(),
            main.iter().max().unwrap(),
            cold.iter().max().unwrap(),
            fallback,
            main.len(),
        )
        .unwrap();
    }
    std::fs::write(path, text).unwrap();
}

/// Calls and returns: 8 call sites in a loop calling one small function (`bl` / `blr`: the
/// return target changes every call), against the same work through direct branches (each
/// site jumps to its own copy, which jumps back). The difference is what a return costs.
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn benchmark_call_return() {
    use crate::memory::FlatMemory;
    use std::{hint::black_box, time::Instant};
    const SITES: u32 = 8;
    const PASSES: u64 = 1_000_000;
    const ADD: u32 = 0x3863_0001; // addi r3,r3,1
    const BLR: u32 = 0x4E80_0020;
    let branch = |from: u32, to: u32, link: bool| {
        0x4800_0000 | (to.wrapping_sub(from) & 0x03FF_FFFC) | link as u32
    };
    let bdnz = |from: u32, to: u32| 0x4200_0000 | (to.wrapping_sub(from) & 0xFFFC);
    let function = CODE + 0x800;
    for (name, call) in [("bl/blr", true), ("direct", false)] {
        let mut memory = FlatMemory::new(CODE, PAGE as usize);
        let mut write = |address: u32, word: u32| memory.write_u32(address, word).unwrap();
        for site in 0..SITES {
            let at = CODE + 4 * site;
            if call {
                write(at, branch(at, function, true));
            } else {
                let copy = function + 16 * site;
                write(at, branch(at, copy, false));
                write(copy, ADD);
                write(copy + 4, branch(copy + 4, at + 4, false));
            }
        }
        let end = CODE + 4 * SITES;
        write(end, bdnz(end, CODE));
        write(end + 4, 0x4400_0002); // sc: the end
        if call {
            write(function, ADD);
            write(function + 4, BLR);
        }
        let mut state = ThreadState {
            pc: CODE,
            ctr: u64::MAX,
            ..Default::default()
        };
        let _engines = crate::test_engines::shared();
        let mut jit = Jit::new();
        assert!(jit.enabled(), "requires native AArch64 JIT");
        let per_pass = (2 * SITES + 1) as u64 + if call { SITES as u64 } else { 0 };
        let per_pass = if call {
            per_pass
        } else {
            (3 * SITES + 1) as u64
        };
        jit.run(&mut state, &mut memory, per_pass * 1000);
        let mut samples = Vec::new();
        for _ in 0..7 {
            let started = Instant::now();
            jit.run(&mut state, &mut memory, per_pass * PASSES);
            samples.push(started.elapsed().as_secs_f64() * 1e9 / (PASSES * SITES as u64) as f64);
            black_box(&state);
        }
        samples.sort_by(f64::total_cmp);
        eprintln!("CALL_RETURN {name}: median_ns_per_call={:.2}", samples[3]);
    }
}

#[test]
fn single_loads_and_stores_keep_signaling_nans() {
    // lfs/stfs keep NaNs' bits (interpreter `single_bits_to_double`, `double_to_single_bits`):
    // FCVT made a signaling NaN quiet
    const LFS: u32 = 48;
    const STFS: u32 = 52;
    let Some(mut pair) = Pair::new() else { return };
    let program = [
        d_form(LFS, 1, 3, 0),
        d_form(STFS, 1, 3, 4),
        d_form(LFS, 2, 3, 8),
        d_form(STFS, 2, 3, 12),
        d_form(STFS, 4, 3, 16),
        d_form(STFS, 5, 3, 20),
        d_form(STFS, 6, 3, 24),
        d_form(STFS, 7, 3, 28),
        d_form(STFS, 8, 3, 32),
        SC,
    ];
    let expected: [u32; 9] = [
        0x7F80_0001,
        0x7F80_0001,
        0xFFBF_FFFF,
        0xFFBF_FFFF,
        // 1 + 2^-24 + 2^-30 rounds to nearest
        0x3F80_0001,
        // 1.75 * 2^-127: a denormal, rounded
        0x0070_0000,
        // A double signaling NaN: the selected bits, still signaling
        0xFFA0_0000,
        0x7F80_0000,
        0x8000_0000,
    ];
    for fast in [false, true] {
        let mut state = ThreadState {
            pc: CODE,
            ..ThreadState::default()
        };
        state.gpr[3] = DATA as u64;
        state.fpr[4] = 1.0 + 2f64.powi(-24) + 2f64.powi(-30);
        state.fpr[5] = 1.75 * 2f64.powi(-127);
        state.fpr[6] = f64::from_bits(0xFFF4_0000_0000_0001);
        state.fpr[7] = f64::INFINITY;
        state.fpr[8] = -0.0;
        let mut memories = [PagedMemory::new(fast), PagedMemory::new(fast)];
        let code: Vec<u8> = program.iter().flat_map(|word| word.to_be_bytes()).collect();
        let data: Vec<u8> = [0x7F80_0001u32, 0, 0xFFBF_FFFF]
            .iter()
            .flat_map(|word| word.to_be_bytes())
            .collect();
        for memory in &mut memories {
            memory.fill(CODE, &code);
            memory.fill(DATA, &data);
        }
        let [mut jit_memory, mut interpreter_memory] = memories;
        let mut interpreter_state = state.clone();
        pair.jit.run(&mut state, &mut jit_memory, 100);
        pair.interpreter
            .run(&mut interpreter_state, &mut interpreter_memory, 100);
        assert_states_match("single accesses", &state, &interpreter_state);
        assert_eq!(state.fpr[1].to_bits(), 0x7FF0_0000_2000_0000, "fast {fast}");
        for (memory, engine) in [(&jit_memory, "jit"), (&interpreter_memory, "interpreter")] {
            let bytes = memory.data_pages().next().unwrap();
            let words: Vec<u32> = bytes[..36]
                .chunks(4)
                .map(|chunk| u32::from_be_bytes(chunk.try_into().unwrap()))
                .collect();
            assert_eq!(words, expected, "{engine} fast {fast}");
        }
    }
}

#[test]
fn fastmem_counter_poll_uses_the_zero_offset_load_address() {
    if std::env::var_os("FREY_JIT_NO_SIDE_EXITS").is_some() {
        return;
    }
    let _engines = crate::test_engines::shared();
    // The first load leaves DATA + 4 in ADDRESS. The poll must record
    // the second address even when lwz overwrites its own base register.
    for base in [10, 6] {
        let mut jit = Jit::<Linear>::new();
        if !jit.enabled() {
            return;
        }
        jit.count_yield_hints(true);
        let mut memory = Linear::new();
        let program = [
            d_form(32, base, 5, 4), // lwz base,4(r5)
            d_form(32, 6, base, 0), // lwz r6,0(base)
            0x7ce6_4050,            // subf r7,r6,r8
            0x7d09_3840,            // cmplw cr2,r9,r7
            0x4188_fff0,            // blt cr2,-16
            SC,
        ];
        for (i, word) in program.into_iter().enumerate() {
            memory.write_u32(CODE + 4 * i as u32, word).unwrap();
        }
        let mut state = ThreadState {
            pc: CODE,
            ..Default::default()
        };
        state.gpr[5] = DATA.into();
        state.gpr[8] = 15;
        state.gpr[9] = 4;
        let counter = DATA + 16;
        memory.write_u32(DATA + 4, counter).unwrap();
        memory.write_u32(counter, 3).unwrap();
        assert_eq!(jit.run(&mut state, &mut memory, 5), (5, None));
        assert_eq!(state.pc, CODE);
        assert_eq!(state.poll_load, [counter, 3]);

        memory.write_u32(counter, 11).unwrap();
        jit.run(&mut state, &mut memory, 5);
        assert_eq!(state.gpr[6], 11);
        assert_ne!(state.pc, CODE);
        assert_eq!(state.poll_load[0], 0);
    }
}

#[test]
fn counter_poll_tracks_the_load_only_on_a_taken_back_edge() {
    if std::env::var_os("FREY_JIT_NO_SIDE_EXITS").is_some() {
        return;
    }
    for fast in [false, true] {
        let Some(mut pair) = Pair::new() else { return };
        pair.jit.count_yield_hints(true);
        let mut memory = PagedMemory::new(fast);
        let program = [
            0x80c5_0004, // lwz r6,4(r5)
            0x7ce6_4050, // subf r7,r6,r8
            0x7d09_3840, // cmplw cr2,r9,r7
            0x4188_fff4, // blt cr2,-12
            SC,
        ];
        for (i, word) in program.into_iter().enumerate() {
            memory.write_u32(CODE + 4 * i as u32, word).unwrap();
        }
        let mut state = ThreadState {
            pc: CODE,
            ..Default::default()
        };
        state.gpr[5] = DATA.into();
        state.gpr[8] = 15;
        state.gpr[9] = 4;
        for value in [3, 11] {
            memory.write_u32(DATA + 4, value).unwrap();
            let (_, exit) = pair.jit.run(&mut state, &mut memory, 4);
            assert_eq!(state.gpr[6], u64::from(value));
            if value == 3 {
                assert_eq!(state.pc, CODE);
                assert!(exit.is_none());
                assert_eq!(state.poll_load, [DATA + 4, value]);
            } else {
                assert_eq!(state.poll_load[0], 0);
            }
        }
    }
}
