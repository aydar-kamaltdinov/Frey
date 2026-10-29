//! Differential tests: every natively translated instruction against the interpreter, on
//! random register values and on addresses at page edges, in unmapped pages and in pages
//! holding code — the whole thread state and the data memory must match.

use super::Jit;
use crate::interpreter::Interpreter;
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
            Self::Shared(bytes) => unsafe { std::slice::from_raw_parts(*bytes, PHYSICAL_PAGES << 12) },
        }
    }
}

impl std::ops::DerefMut for Bytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Owned(bytes) => bytes,
            // SAFETY: as in deref
            Self::Shared(bytes) => unsafe { std::slice::from_raw_parts_mut(*bytes, PHYSICAL_PAGES << 12) },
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
        let fastmem = fast.then(|| crate::fastmem::Fastmem::new(PHYSICAL_PAGES << 12)).flatten();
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

    fn watch_code(&mut self, address: u32) {
        if let Ok(at) = self.translate(address, false) {
            if std::mem::replace(&mut self.code_pages[at >> 12], 1) == 0 {
                self.protect_frame(at >> 12, false);
            }
        }
    }

    fn code_epoch(&self) -> u64 {
        self.epoch
    }

    fn fast_tables(&mut self) -> Option<FastTables> {
        self.fast.then(|| FastTables {
            pages: self.pages.as_ptr(),
            physical: self.physical.as_mut_ptr(),
            code_pages: self.code_pages.as_ptr(),
            fastmem: self.fastmem.as_ref().map_or(std::ptr::null_mut(), |fastmem| fastmem.base()),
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
    "lbzx", "lhzx", "lhax", "ldx", "lwzux", "stwx", "stbx", "sthx", "stdx", "stwux",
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

/// The natively translated vector instructions (`translate::vector`).
const VECTOR_NATIVE: &[&str] = &[
    "vaddubm", "vadduhm", "vadduwm", "vsububm", "vsubuhm", "vsubuwm", "vaddubs", "vadduhs",
    "vadduws", "vaddsbs", "vaddshs", "vaddsws", "vsububs", "vsubuhs", "vsubuws", "vsubsbs",
    "vsubshs", "vsubsws", "vmaxub", "vmaxuh", "vmaxuw", "vmaxsb", "vmaxsh", "vmaxsw", "vminub",
    "vminuh", "vminuw", "vminsb", "vminsh", "vminsw", "vavgub", "vavguh", "vavguw", "vavgsb",
    "vavgsh", "vavgsw", "vand", "vandc", "vor", "vxor", "vnor", "vand128", "vandc128", "vor128",
    "vxor128", "vnor128", "vslb", "vslh", "vslw", "vsrb", "vsrh", "vsrw", "vsrab", "vsrah",
    "vsraw", "vslw128", "vsrw128", "vsraw128", "vpkuhum", "vpkuwum", "vpkshss", "vpkswss",
    "vpkuhus", "vpkuwus", "vpkshus", "vpkswus", "vpkuhum128", "vpkuwum128", "vpkshss128",
    "vpkswss128", "vpkuhus128", "vpkuwus128", "vpkshus128", "vpkswus128", "vsel", "vsel128",
    "vperm", "vperm128", "vsldoi", "vsldoi128", "vmrghb", "vmrghh", "vmrghw", "vmrghw128",
    "vmrglb", "vmrglh", "vmrglw", "vmrglw128", "vupkhsb", "vupkhsb128", "vupklsb", "vupklsb128",
    "vupkhsh", "vupklsh", "vspltb", "vsplth", "vspltw", "vspltw128", "vspltisb", "vspltish",
    "vspltisw", "vspltisw128", "lvx", "lvxl", "lvx128", "lvxl128", "stvx", "stvxl", "stvx128",
    "stvxl128", "stvewx", "stvewx128", "vaddfp", "vsubfp", "vaddfp128", "vsubfp128", "vmulfp128",
    "vmaddfp", "vmaddfp128", "vmaddcfp128", "vcfsx", "vctsxs", "lvsl", "lvsr", "lvsl128",
    "vmaxfp", "vminfp", "vmaxfp128", "vminfp128", "vmsum3fp128", "vmsum4fp128", "vcfux",
    "vcmpeqfp", "vcmpgefp", "vcmpgtfp", "vcmpeqfp128", "vcmpgefp128", "vcmpgtfp128",
    "vcmpeqfp128.", "vcmpgefp128.", "vcmpgtfp128.",
    "lvsr128", "lvlx", "lvlxl", "lvrx", "lvrxl", "lvlx128", "lvlxl128", "lvrx128", "lvrxl128",
    "vcmpequb", "vcmpequh", "vcmpequw", "vcmpgtub", "vcmpgtuh", "vcmpgtuw", "vcmpgtsb",
    "vcmpgtsh", "vcmpgtsw", "vpermwi128", "vrlimi128", "stvlx", "stvlxl", "stvrx", "stvrxl",
    "stvlx128", "stvlxl128", "stvrx128", "stvrxl128",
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
                let (ra, rb) = (
                    crate::isa::fields::ra(word),
                    crate::isa::fields::rb(word),
                );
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

/// The natively translated scalar instructions found by decoder search (no hand encodings).
const SCALAR_NATIVE: &[&str] = &[
    "srawi", "slw", "srw", "sld", "rldicl", "rldicr", "rlwimi", "addic", "addic.", "subfic",
    "mulli", "cntlzw", "dcbt", "crand", "cror", "crxor", "crnand", "crnor", "creqv", "crandc",
    "crorc", "lfs", "lfsu", "lfd", "lfdu", "stfs", "stfsu", "stfd", "stfdu", "lfsx", "lfsux",
    "lfdx", "stfsx", "stfsux", "stfdx", "fadd", "fsub", "fmul", "fadds", "fsubs", "fmuls",
    "fmadd", "fmadds", "fmr", "fneg", "fabs", "frsp", "fcfid", "fctiwz", "fcmpu", "fcmpo",
    "srd", "divwu", "cmp", "cmpl", "cmpi", "cmpli", "dcbz", "mfocrf", "subfc", "subfe", "addze",
    "fdiv", "fdivs", "fmsub", "fmsubs", "fnmadd", "fnmadds", "fnmsub", "fnmsubs", "fsqrt", "fsqrts",
    "cntlzd", "srad", "stfiwx", "divw", "mulhw", "nand", "eqv", "sraw",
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


// Deep audit, second pass: synthetic programs only. These are intentionally red on 211d370.
#[test]
fn audit_deep_jit_self_modification_after_isync() {
    let mut failures = Vec::new();
    for fast in [false, true] {
        let program = [
            d_form(36, 4, 3, 0), // stw r4,0(r3)
            x_form(0, 0, 3, 54, false), // dcbst 0,r3
            0x7c00_04ac, // sync
            x_form(0, 0, 3, 982, false), // icbi 0,r3
            0x7c00_04ac, // sync
            0x4c00_012c, // isync
            d_form(14, 5, 0, 7), // overwritten with addi r5,0,9
            SC,
        ];
        let mut results = Vec::new();
        for native in [false, true] {
            let mut memory = PagedMemory::new(fast);
            memory.fill(CODE, &program.iter().flat_map(|w| w.to_be_bytes()).collect::<Vec<_>>());
            let mut state = ThreadState { pc: CODE, ..Default::default() };
            state.gpr[3] = (CODE + 24) as u64;
            state.gpr[4] = d_form(14, 5, 0, 9) as u64;
            let result = if native {
                let mut jit = Jit::<PagedMemory>::new();
                assert!(jit.enabled(), "Requires native AArch64 JIT");
                jit.run(&mut state, &mut memory, 100)
            } else { Interpreter::new().run(&mut state, &mut memory, 100) };
            assert_eq!(memory.read_u32(CODE + 24).unwrap(), d_form(14, 5, 0, 9));
            results.push(state.gpr[5]);
            eprintln!("self modification fast={fast} native={native}: r5={} {result:?}", state.gpr[5]);
        }
        assert_eq!(results[0], 9);
        if results[1] != results[0] { failures.push((fast, results)); }
    }
    assert!(failures.is_empty(), "JIT executed old instructions after isync: {failures:?}");
}

#[test]
fn audit_deep_jit_msr_sf_change_within_run() {
    let program = [
        x_form(3, 0, 0, 178, false), // mtmsrd r3,0
        0x4c00_012c, // isync
        x_form(5, 4, 0, 266, true), // add. r5,r4,r0
        SC,
    ];
    let mut results = Vec::new();
    for native in [false, true] {
        let mut memory = PagedMemory::new(true);
        memory.fill(CODE, &program.iter().flat_map(|w| w.to_be_bytes()).collect::<Vec<_>>());
        let mut state = ThreadState { pc: CODE, ..Default::default() };
        state.gpr[3] = crate::state::msr::SF;
        state.gpr[4] = 1 << 32;
        let result = if native {
            let mut jit = Jit::<PagedMemory>::new();
            assert!(jit.enabled(), "Requires native AArch64 JIT");
            jit.run(&mut state, &mut memory, 100)
        } else { Interpreter::new().run(&mut state, &mut memory, 100) };
        eprintln!("MSR change native={native}: msr={:x} r5={:x} cr0={} {result:?}", state.msr, state.gpr[5], state.cr >> 28);
        assert!(state.sixty_four_bit());
        assert_eq!(state.gpr[5], 1 << 32);
        results.push(state.cr >> 28);
    }
    assert_eq!(results[0], crate::state::cr::GT);
    assert_eq!(results[1], results[0], "JIT continued SF=0 translation after setting SF=1");
}

#[test]
fn audit_deep_floating_add_honors_fpscr_rounding() {
    // IBM Book I v2.02 4.6.5.1: 1 + 2^-53 is halfway between 1 and its next f64.
    let program = [(63 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | (21 << 1), SC];
    let mut failures = Vec::new();
    for native in [false, true] {
        for mode in 0..4 {
            let mut memory = PagedMemory::new(true);
            memory.fill(CODE, &program.iter().flat_map(|w: &u32| w.to_be_bytes()).collect::<Vec<_>>());
            let mut state = ThreadState { pc: CODE, fpscr: mode, ..Default::default() };
            state.fpr[1] = 1.0;
            state.fpr[2] = f64::from_bits(0x3ca0_0000_0000_0000);
            let result = if native {
                let mut jit = Jit::<PagedMemory>::new();
                assert!(jit.enabled(), "Requires native AArch64 JIT");
                jit.run(&mut state, &mut memory, 100)
            } else { Interpreter::new().run(&mut state, &mut memory, 100) };
            let expected = if mode == 2 { 0x3ff0_0000_0000_0001 } else { 0x3ff0_0000_0000_0000 };
            eprintln!("fadd native={native} RN={mode} actual={:016x} expected={expected:016x} {result:?}", state.fpr[3].to_bits());
            if state.fpr[3].to_bits() != expected { failures.push((native, mode)); }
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
            memory.write_u32(pc, (31 << 26) | (reg << 21) | (8 << 16) | (467 << 1)).unwrap();
            memory.write_u32(pc + 4, 0x4e80_0020).unwrap();
        }
        let mut jit = Jit::<FlatMemory>::new();
        assert!(jit.enabled());
        let mut state = ThreadState { pc: a, ..Default::default() };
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
    assert!(jit.compile(CODE, &mut memory, false, false).is_some());
    jit.epoch = memory.code_epoch();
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
