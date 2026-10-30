//! Guest block → host code (AArch64).
//!
//! A block is the guest instructions from its start up to a branch, `sc`,
//! [`MAX_BLOCK_INSTRUCTIONS`] or the end of its 4 KiB page. Its code is a function
//! `extern "C" fn(state: *mut ThreadState, context: *mut Context) -> u64` returning 0 when the
//! block ran to its end (`state.pc` says where to go next) and nonzero when an exit happened
//! (the context holds it).
//!
//! Guest registers live in `ThreadState`; each translated instruction loads what it reads into
//! scratch registers and stores what it writes. The semantics are the interpreter's, in 32-bit
//! mode (MSR[SF] = 0; `Jit::run` leaves 64-bit mode to the interpreter):
//! - **Native**: integer immediates and logic, rlwinm, compares, loads and stores, LR/CTR
//!   moves and the branches.
//! - **Everything else**: a direct call of the interpreter's handler for the instruction
//!   (`fallback`), known when the block is compiled: no fetch, no decode, no dispatch.
//! - **Memory**: the guest page table of [`FastTables`](crate::memory::FastTables) gives the
//!   physical page; a missing entry, an access crossing the page or a store to a page holding
//!   code takes the slow path through `Memory` (`read_memory` / `write_memory`), which reports
//!   faults exactly as the interpreter would.
//!
//! Retired instructions: a block adds its length at its end; helpers that leave the block early
//! add the instructions before them themselves.

use super::arm64::{self, cond, Assembler, Label, Logic, Reg, FP, LR, SP, ZR};
use crate::interpreter::mask64;
use crate::isa::fields::{
    bd, bi, bit21, bit30, bit31, bo, crfd, ds14, field, li, mb5, mb6, me5, ra, rb, rt, sh5, sh6,
    simm16, spr, uimm16,
};
use crate::state::ThreadState;
use std::mem::offset_of;

mod float;
mod vector;

pub const MAX_BLOCK_INSTRUCTIONS: usize = 64;

thread_local! {
    /// Side exits for conditional branches (`FREY_JIT_NO_SIDE_EXITS=1` turns them off)
    static SIDE_EXITS: bool = std::env::var("FREY_JIT_NO_SIDE_EXITS").is_err();
}
const PAGE_SHIFT: u32 = 12;
const PAGE_BYTES: u32 = 1 << PAGE_SHIFT;

/// Host registers the generated code uses.
mod host {
    use super::Reg;
    /// Callee-saved: survive helper calls
    pub const STATE: Reg = 19;
    pub const CONTEXT: Reg = 20;
    pub const PAGES: Reg = 21;
    pub const PHYSICAL: Reg = 22;
    pub const CODE_PAGES: Reg = 23;
    /// The effective address of the current access
    pub const ADDRESS: Reg = 24;
    /// The block lookup cache (chaining), and its pair partner
    pub const LOOKUP: Reg = 25;
    /// The fastmem base: guest address a is at SPARE + a (`crate::fastmem`)
    pub const SPARE: Reg = 26;
    /// Scratch
    pub const A: Reg = 9;
    pub const B: Reg = 10;
    pub const C: Reg = 11;
    pub const VALUE: Reg = 12;
    pub const D: Reg = 13;
    pub const E: Reg = 14;
    pub const CONSTANT: Reg = 15;
    /// Helper addresses for BLR (IP0)
    pub const CALL: Reg = 16;
    /// Address translation of guest memory accesses (argument registers, free outside helper
    /// calls): apart from A-E, so guest registers loaded there stay known across accesses
    pub const T0: Reg = 3;
    pub const T1: Reg = 4;
    pub const T2: Reg = 5;
    pub const T3: Reg = 6;
}

/// Stack frame: FP/LR and x19-x26.
const FRAME_BYTES: i32 = 80;
/// Instructions of the prologue: a block chained to is entered after it (the first block of
/// a run made the frame and loaded the registers, and every block's frame is the same).
const PROLOGUE_INSTRUCTIONS: usize = 13;
pub const PROLOGUE_BYTES: u32 = 4 * PROLOGUE_INSTRUCTIONS as u32;
/// Entries of the lookup cache, log2 (a slot is 16 bytes: guest pc, entry)
pub const LOOKUP_BITS: u32 = 16;
/// The lookup slot's hash multiplier (2^32 / golden ratio)
pub const LOOKUP_MULTIPLIER: u32 = 0x9E37_79B1;

/// Offsets in `ThreadState` and the context.
fn gpr(register: usize) -> u32 {
    (offset_of!(ThreadState, gpr) + 8 * register) as u32
}
fn lr() -> u32 {
    offset_of!(ThreadState, lr) as u32
}
fn ctr() -> u32 {
    offset_of!(ThreadState, ctr) as u32
}
fn cr() -> u32 {
    offset_of!(ThreadState, cr) as u32
}
fn fpr(register: usize) -> u32 {
    (offset_of!(ThreadState, fpr) + 8 * register) as u32
}
fn carry() -> u32 {
    (offset_of!(ThreadState, xer) + offset_of!(crate::state::Xer, ca)) as u32
}
fn summary_overflow() -> u32 {
    (offset_of!(ThreadState, xer) + offset_of!(crate::state::Xer, so)) as u32
}
fn pc() -> u32 {
    offset_of!(ThreadState, pc) as u32
}
fn retired() -> u32 {
    offset_of!(ThreadState, retired_instructions) as u32
}

/// Addresses of the helpers generated code calls (`jit::mod`).
#[derive(Clone, Copy)]
pub struct Helpers {
    pub fallback: u64,
    pub read: u64,
    pub write: u64,
}

/// Where the context keeps what generated code reads (`Context` is repr(C), these first).
pub const CONTEXT_PAGES: u32 = 0;
pub const CONTEXT_PHYSICAL: u32 = 8;
pub const CONTEXT_CODE_PAGES: u32 = 16;
pub const CONTEXT_LOOKUP: u32 = 24;
/// Retired count at which blocks stop going on to the next block themselves
pub const CONTEXT_LIMIT: u32 = 32;
/// Nonzero when guest code changed: blocks return instead of chaining
pub const CONTEXT_STOP_CHAINING: u32 = 40;
/// 16 bytes of scratch (vector element stores)
pub const CONTEXT_SCRATCH: u32 = 48;
/// The fastmem base (`crate::fastmem`), in SPARE while a block runs
pub const CONTEXT_FASTMEM: u32 = 64;

/// What the translator needs to know about one guest instruction.
pub struct Decoded {
    pub mnemonic: &'static str,
    /// The interpreter's handler, as an address
    pub handler: u64,
}

pub struct Translation {
    pub code: Vec<u32>,
    pub instructions: usize,
    /// Host instructions of the block's main path (slow paths after it excluded) and of its
    /// memory accesses' fast paths, and how many accesses (statistics)
    pub main_words: usize,
    pub memory_words: usize,
    pub memory_accesses: usize,
    /// Fastmem accesses that may fault and their slow paths (instruction indexes)
    pub fault_sites: Vec<(usize, usize)>,
}

/// How a load or store forms its address.
#[derive(Clone, Copy)]
enum Form {
    Displacement,
    DisplacementDs,
    Indexed,
}

#[derive(Clone, Copy)]
struct Access {
    form: Form,
    bytes: u32,
    store: bool,
    signed: bool,
    update: bool,
    /// An FPR access: 4 bytes are a single (converted to and from double), 8 a double
    float: bool,
    /// stfiwx: the low word of the FPR's bits, stored as they are
    fpr_bits: bool,
}

/// The natively translated loads and stores.
fn access(mnemonic: &str) -> Option<Access> {
    use Form::*;
    let (form, bytes, store, signed, update) = match mnemonic {
        "lbz" => (Displacement, 1, false, false, false),
        "lbzu" => (Displacement, 1, false, false, true),
        "lhz" => (Displacement, 2, false, false, false),
        "lhzu" => (Displacement, 2, false, false, true),
        "lha" => (Displacement, 2, false, true, false),
        "lhau" => (Displacement, 2, false, true, true),
        "lwz" => (Displacement, 4, false, false, false),
        "lwzu" => (Displacement, 4, false, false, true),
        "ld" => (DisplacementDs, 8, false, false, false),
        "ldu" => (DisplacementDs, 8, false, false, true),
        "lwa" => (DisplacementDs, 4, false, true, false),
        "lbzx" => (Indexed, 1, false, false, false),
        "lbzux" => (Indexed, 1, false, false, true),
        "lhzx" => (Indexed, 2, false, false, false),
        "lhzux" => (Indexed, 2, false, false, true),
        "lhax" => (Indexed, 2, false, true, false),
        "lhaux" => (Indexed, 2, false, true, true),
        "lwzx" => (Indexed, 4, false, false, false),
        "lwzux" => (Indexed, 4, false, false, true),
        "lwax" => (Indexed, 4, false, true, false),
        "lwaux" => (Indexed, 4, false, true, true),
        "ldx" => (Indexed, 8, false, false, false),
        "ldux" => (Indexed, 8, false, false, true),
        "stb" => (Displacement, 1, true, false, false),
        "stbu" => (Displacement, 1, true, false, true),
        "sth" => (Displacement, 2, true, false, false),
        "sthu" => (Displacement, 2, true, false, true),
        "stw" => (Displacement, 4, true, false, false),
        "stwu" => (Displacement, 4, true, false, true),
        "std" => (DisplacementDs, 8, true, false, false),
        "stdu" => (DisplacementDs, 8, true, false, true),
        "stbx" => (Indexed, 1, true, false, false),
        "stbux" => (Indexed, 1, true, false, true),
        "sthx" => (Indexed, 2, true, false, false),
        "sthux" => (Indexed, 2, true, false, true),
        "stwx" => (Indexed, 4, true, false, false),
        "stwux" => (Indexed, 4, true, false, true),
        "stdx" => (Indexed, 8, true, false, false),
        "stdux" => (Indexed, 8, true, false, true),
        _ => return None,
    };
    Some(Access {
        form,
        bytes,
        store,
        signed,
        update,
        float: false,
        fpr_bits: false,
    })
}

/// The natively translated floating-point loads and stores.
fn float_access(mnemonic: &str) -> Option<Access> {
    use Form::*;
    let (form, bytes, store, update) = match mnemonic {
        "lfs" => (Displacement, 4, false, false),
        "lfsu" => (Displacement, 4, false, true),
        "lfd" => (Displacement, 8, false, false),
        "lfdu" => (Displacement, 8, false, true),
        "stfs" => (Displacement, 4, true, false),
        "stfsu" => (Displacement, 4, true, true),
        "stfd" => (Displacement, 8, true, false),
        "stfdu" => (Displacement, 8, true, true),
        "lfsx" => (Indexed, 4, false, false),
        "lfsux" => (Indexed, 4, false, true),
        "lfdx" => (Indexed, 8, false, false),
        "stfsx" => (Indexed, 4, true, false),
        "stfsux" => (Indexed, 4, true, true),
        "stfdx" => (Indexed, 8, true, false),
        "stfiwx" => (Indexed, 4, true, false),
        _ => return None,
    };
    Some(Access {
        form,
        bytes,
        store,
        signed: false,
        update,
        float: true,
        fpr_bits: mnemonic == "stfiwx",
    })
}

/// Instructions after which a block ends: only these handlers change the PC.
fn ends_block(mnemonic: &str) -> bool {
    matches!(mnemonic, "b" | "bc" | "bclr" | "bcctr" | "sc")
}

/// `or r31,r31,r31` (interpreter `integer::or`)
const YIELD_HINT: u32 = 0x7FFF_FB78;

/// SPR numbers moved natively
const SPR_LR: u16 = 8;
const SPR_CTR: u16 = 9;

/// BO bits (see interpreter `branch`)
const BO_IGNORE_CONDITION: u32 = 0b10000;
const BO_CONDITION_VALUE: u32 = 0b01000;
const BO_KEEP_CTR: u32 = 0b00100;
const BO_CTR_ZERO: u32 = 0b00010;
/// The L bit of compares (doubleword)
const COMPARE_DOUBLEWORD: u32 = 1 << 21;

/// A slow path emitted after the block's main code.
enum Slow {
    Access {
        entry: Label,
        join: Label,
        access: Access,
        pc: u32,
        index: usize,
        /// The base register an update form writes back
        update_register: usize,
        /// What the fast path knew before the access (`arm64::Assembler::snapshot`): the slow
        /// path reloads those registers after its call, so both ways into `join` keep it
        known: Vec<arm64::Known>,
    },
    /// The whole instruction through the interpreter's handler, after which the registers
    /// known before it are reloaded from the state and `result` (a vector register's state
    /// offset) is loaded into the vector register RESULT (0): the fast path's way
    HandlerKeeping {
        entry: Label,
        join: Label,
        handler: u64,
        word: u32,
        pc: u32,
        index: usize,
        known: Vec<arm64::Known>,
        result: Option<u32>,
    },
    /// A conditional branch taken in the middle of a block: pc = `target`, the instructions
    /// up to it retired, then on to the target's block like a block end
    SideExit {
        entry: Label,
        target: u32,
        executed: usize,
    },
    /// The whole instruction through the interpreter's handler
    Handler {
        entry: Label,
        join: Label,
        handler: u64,
        word: u32,
        pc: u32,
        index: usize,
    },
}

/// Where a block goes next, as far as known when it is translated: blocks already
/// translated there are entered directly instead of through the lookup cache.
#[derive(Clone, Copy)]
enum BlockEnd {
    /// Only the pc in the state says (bclr, bcctr taken)
    Unknown,
    Jump(u32),
    /// A conditional branch: C holds 1 when taken (`branch_conditional`)
    Branch { taken: Option<u32>, not_taken: u32 },
}

struct Emitter<'a> {
    asm: Assembler,
    helpers: Helpers,
    fast: bool,
    /// Accesses go through the fastmem reservation (`crate::fastmem`)
    fastmem: bool,
    /// Fastmem accesses (instruction index) and the slow path a fault there resumes at
    fault_sites: Vec<(usize, Label)>,
    end: BlockEnd,
    /// Host entry of the translated block at a guest pc, if there is one
    linked: &'a dyn Fn(u32) -> Option<u64>,
    /// x0 holds a helper's nonzero code: 1 = branched (state set), 2 = exit
    exit_code: Label,
    /// A helper failed and recorded the exit
    exit_one: Label,
    epilogue: Label,
    /// Returns 0 to the run loop (the block's normal way out when it does not chain)
    return_zero: Label,
    /// The last instruction translated was a bc with a side exit: the block goes on
    side_exit: bool,
    slow: Vec<Slow>,
    /// Statistics: host words of memory access fast paths and their number; main path length
    memory_words: usize,
    memory_accesses: usize,
    main_words: usize,
}

/// Translates the block at `pc`. `fetch` reads instruction words, `decode` describes them
/// (None: undefined or without a handler — the block ends before it). None when not even the
/// first instruction can be translated.
pub fn translate(
    start: u32,
    mut fetch: impl FnMut(u32) -> Option<u32>,
    decode: impl Fn(u32) -> Option<Decoded>,
    helpers: Helpers,
    fast: bool,
    fastmem: bool,
    linked: &dyn Fn(u32) -> Option<u64>,
) -> Option<Translation> {
    let mut asm = Assembler::default();
    if std::env::var("FREY_JIT_NO_FORWARD").is_err() {
        asm.forward_state(host::STATE, host::PHYSICAL);
    }
    let exit_code = asm.label();
    let exit_one = asm.label();
    let epilogue = asm.label();
    let return_zero = asm.label();
    let mut emitter = Emitter {
        asm,
        helpers,
        fast,
        fastmem,
        fault_sites: Vec::new(),
        end: BlockEnd::Unknown,
        linked,
        exit_code,
        exit_one,
        epilogue,
        return_zero,
        side_exit: false,
        slow: Vec::new(),
        memory_words: 0,
        memory_accesses: 0,
        main_words: 0,
    };
    emitter.prologue();
    let mut count = 0usize;
    let mut ended = false;
    while count < MAX_BLOCK_INSTRUCTIONS {
        let pc = start.wrapping_add(4 * count as u32);
        if count > 0 && (pc ^ start) >> PAGE_SHIFT != 0 {
            break;
        }
        let Some(word) = fetch(pc) else { break };
        let Some(decoded) = decode(word) else { break };
        let terminator = emitter.instruction(&decoded, word, pc, count);
        count += 1;
        if terminator {
            ended = true;
            break;
        }
        if std::mem::take(&mut emitter.side_exit) {
            // A conditional branch left by a side exit when taken: on with the fallthrough
            continue;
        }
        if ends_block(decoded.mnemonic) {
            // A fallback that fell through (a branch not taken)
            emitter.set_pc(pc.wrapping_add(4));
            emitter.end = BlockEnd::Jump(pc.wrapping_add(4));
            ended = true;
            break;
        }
    }
    if count == 0 {
        return None;
    }
    if !ended {
        emitter.set_pc(start.wrapping_add(4 * count as u32));
        emitter.end = BlockEnd::Jump(start.wrapping_add(4 * count as u32));
    }
    emitter.finish_block(count);
    let (main_words, memory_words, memory_accesses) =
        (emitter.main_words, emitter.memory_words, emitter.memory_accesses);
    let fault_sites = emitter
        .fault_sites
        .iter()
        .map(|&(access, resume)| (access, emitter.asm.position(resume).expect("slow path bound")))
        .collect();
    Some(Translation {
        fault_sites,
        code: emitter.finish(),
        instructions: count,
        main_words,
        memory_words,
        memory_accesses,
    })
}

impl Emitter<'_> {
    fn emit(&mut self, word: u32) {
        self.asm.emit(word);
    }

    fn prologue(&mut self) {
        use host::*;
        self.emit(arm64::stp_pre(FP, LR, -FRAME_BYTES));
        self.emit(arm64::mov_sp(FP, SP));
        self.emit(arm64::stp(STATE, CONTEXT, 16));
        self.emit(arm64::stp(PAGES, PHYSICAL, 32));
        self.emit(arm64::stp(CODE_PAGES, ADDRESS, 48));
        self.emit(arm64::stp(LOOKUP, SPARE, 64));
        self.emit(arm64::mov(STATE, 0));
        self.emit(arm64::mov(CONTEXT, 1));
        self.emit(arm64::ldr_x(PAGES, CONTEXT, CONTEXT_PAGES));
        self.emit(arm64::ldr_x(PHYSICAL, CONTEXT, CONTEXT_PHYSICAL));
        self.emit(arm64::ldr_x(CODE_PAGES, CONTEXT, CONTEXT_CODE_PAGES));
        self.emit(arm64::ldr_x(LOOKUP, CONTEXT, CONTEXT_LOOKUP));
        self.emit(arm64::ldr_x(SPARE, CONTEXT, CONTEXT_FASTMEM));
        // Chained blocks enter past exactly this many instructions: checked in release too
        assert_eq!(self.asm.code.len(), PROLOGUE_INSTRUCTIONS);
    }

    /// Adds the block's instructions to the retired count and returns 0; then the shared
    /// epilogue and exits, then the slow paths.
    fn finish_block(&mut self, count: usize) {
        use host::*;
        self.main_words = self.asm.code.len();
        self.emit(arm64::ldr_x(A, STATE, retired()));
        self.add_constant(true, A, A, count as i64);
        self.emit(arm64::str_x(A, STATE, retired()));
        // Chaining: below the limit and the next block in the lookup cache → jump into it past
        // its prologue (changed code sets the limit to 0 with `stop_chaining`)
        let done = self.return_zero;
        self.emit(arm64::ldr_x(B, CONTEXT, CONTEXT_LIMIT));
        self.emit(arm64::cmp_reg(true, A, B));
        self.asm.b_cond_to(cond::HS, done);
        // Static targets already translated: straight into them
        match self.end {
            BlockEnd::Unknown => {}
            BlockEnd::Jump(target) => self.jump_to_block(target),
            BlockEnd::Branch { taken, not_taken } => {
                let (taken, not_taken) = (taken.and_then(self.linked), (self.linked)(not_taken));
                if taken.is_some() || not_taken.is_some() {
                    let other = self.asm.label();
                    self.asm.compare_zero_to(C, false, false, other);
                    if let Some(entry) = taken {
                        self.jump_to_entry(entry);
                    } else {
                        self.lookup_next(done);
                    }
                    self.asm.bind(other);
                    if let Some(entry) = not_taken {
                        self.jump_to_entry(entry);
                    }
                }
            }
        }
        self.lookup_next(done);
        self.asm.bind(done);
        self.emit(arm64::movz(true, 0, 0, 0));
        self.asm.bind(self.epilogue);
        self.emit(arm64::ldp(LOOKUP, SPARE, 64));
        self.emit(arm64::ldp(CODE_PAGES, ADDRESS, 48));
        self.emit(arm64::ldp(PAGES, PHYSICAL, 32));
        self.emit(arm64::ldp(STATE, CONTEXT, 16));
        self.emit(arm64::ldp_post(FP, LR, FRAME_BYTES));
        self.emit(arm64::ret());
        // Helper codes 1 (branched: the block's work is done) → 0, 2 (exit) → 1
        self.asm.bind(self.exit_code);
        self.emit(arm64::sub_imm(true, 0, 0, 1));
        self.asm.b_to(self.epilogue);
        self.asm.bind(self.exit_one);
        self.emit(arm64::movz(true, 0, 1, 0));
        self.asm.b_to(self.epilogue);
        for slow in std::mem::take(&mut self.slow) {
            self.slow_path(slow);
        }
    }

    /// The next block through the lookup cache by the state's pc, or to `miss`.
    fn lookup_next(&mut self, miss: Label) {
        use host::*;
        self.emit(arm64::ldr_w(C, STATE, pc()));
        // The slot as `Jit::lookup_slot` computes it: ((pc >> 2) * multiplier) >> (32 - bits)
        self.asm.load_constant(false, D, u64::from(LOOKUP_MULTIPLIER));
        self.emit(arm64::lsr(false, VALUE, C, 2));
        self.emit(arm64::mul(false, VALUE, VALUE, D));
        self.emit(arm64::lsr(false, VALUE, VALUE, 32 - LOOKUP_BITS));
        self.emit(arm64::add_reg(true, VALUE, LOOKUP, VALUE, 4));
        self.emit(arm64::ldr_x(D, VALUE, 0));
        self.emit(arm64::cmp_reg(true, D, C));
        self.asm.b_cond_to(cond::NE, miss);
        self.emit(arm64::ldr_x(E, VALUE, 8));
        self.emit(arm64::add_imm(true, E, E, PROLOGUE_BYTES));
        self.emit(arm64::br(E));
    }

    /// Into the translated block at `target` if there is one (else nothing is emitted).
    fn jump_to_block(&mut self, target: u32) {
        if let Some(entry) = (self.linked)(target) {
            self.jump_to_entry(entry);
        }
    }

    /// Into a translated block's code past its prologue. Blocks are only ever dropped all
    /// together with the code memory (`Jit::flush`), so the entry stays valid.
    fn jump_to_entry(&mut self, entry: u64) {
        use host::*;
        self.asm
            .load_constant(true, E, entry + u64::from(PROLOGUE_BYTES));
        self.emit(arm64::br(E));
    }

    fn finish(self) -> Vec<u32> {
        self.asm.finish()
    }

    // Small building blocks

    fn load_gpr(&mut self, d: Reg, register: usize) {
        self.emit(arm64::ldr_x(d, host::STATE, gpr(register)));
    }

    /// The low word of a GPR (little-endian host: the first four bytes).
    fn load_gpr_word(&mut self, d: Reg, register: usize) {
        self.emit(arm64::ldr_w(d, host::STATE, gpr(register)));
    }

    fn store_gpr(&mut self, s: Reg, register: usize) {
        self.emit(arm64::str_x(s, host::STATE, gpr(register)));
    }

    /// d = n + imm, in 32 or 64 bits.
    fn add_constant(&mut self, wide: bool, d: Reg, n: Reg, imm: i64) {
        if (0..4096).contains(&imm) {
            self.emit(arm64::add_imm(wide, d, n, imm as u32));
        } else if (-4095..0).contains(&imm) {
            self.emit(arm64::sub_imm(wide, d, n, (-imm) as u32));
        } else {
            self.asm.load_constant(wide, host::CONSTANT, imm as u64);
            self.emit(arm64::add_reg(wide, d, n, host::CONSTANT, 0));
        }
    }

    fn set_pc(&mut self, pc: u32) {
        self.asm.load_constant(false, host::A, pc as u64);
        self.emit(arm64::str_w(host::A, host::STATE, self::pc()));
    }

    /// Calls a helper whose arguments are in place (x0 = context set here).
    fn call(&mut self, helper: u64) {
        self.emit(arm64::mov(0, host::CONTEXT));
        self.asm.load_constant(true, host::CALL, helper);
        self.emit(arm64::blr(host::CALL));
    }

    /// Writes CR field `field` from the 4-bit value in `value` (clobbers D).
    fn set_cr_field(&mut self, field: u32, value: Reg) {
        use host::*;
        self.emit(arm64::ldr_w(D, STATE, cr()));
        self.emit(arm64::bfi(false, D, value, (7 - field) * 4, 4));
        self.emit(arm64::str_w(D, STATE, cr()));
    }

    /// The CR field of the flags of a compare just made: LT/GT/EQ by `signed` order, SO
    /// from XER, into `field`.
    fn compare_field(&mut self, field: u32, signed: bool) {
        use host::*;
        let (less, greater) = if signed {
            (cond::LT, cond::GT)
        } else {
            (cond::LO, cond::HI)
        };
        self.emit(arm64::cset(C, less));
        self.emit(arm64::cset(E, greater));
        self.emit(arm64::lsl(false, C, C, 3));
        self.emit(arm64::add_reg(false, C, C, E, 2));
        self.emit(arm64::cset(E, cond::EQ));
        self.emit(arm64::add_reg(false, C, C, E, 1));
        self.emit(arm64::ldrb(E, STATE, summary_overflow()));
        self.emit(arm64::add_reg(false, C, C, E, 0));
        self.set_cr_field(field, C);
    }

    /// Compares A (loaded, `wide`) with the second operand of cmp/cmpl (rB) or cmpi/cmpli (the
    /// immediate: CMP/CMN #imm12 when it fits, no constant register).
    fn compare_operand(&mut self, wide: bool, mnemonic: &str, word: u32) {
        use host::*;
        let immediate = match mnemonic {
            "cmpi" => Some(simm16(word) as i64),
            "cmpli" => Some(uimm16(word) as i64),
            _ => None,
        };
        match immediate {
            Some(value) if (0..4096).contains(&value) => {
                self.emit(arm64::cmp_imm(wide, A, value as u32))
            }
            Some(value) if (-4095..0).contains(&value) => {
                self.emit(arm64::cmn_imm(wide, A, (-value) as u32))
            }
            Some(value) => {
                let bits = if wide { value as u64 } else { value as u32 as u64 };
                self.asm.load_constant(wide, B, bits);
                self.emit(arm64::cmp_reg(wide, A, B));
            }
            None => {
                if wide {
                    self.load_gpr(B, rb(word));
                } else {
                    self.load_gpr_word(B, rb(word));
                }
                self.emit(arm64::cmp_reg(wide, A, B));
            }
        }
    }

    /// CR0 of a record form from the result in `value` (32-bit mode: its low word, signed).
    fn record(&mut self, value: Reg) {
        self.emit(arm64::cmp_imm(false, value, 0));
        self.compare_field(0, true);
    }

    // Instructions

    /// Emits one instruction; true when it ended the block (a native branch).
    fn instruction(&mut self, decoded: &Decoded, word: u32, pc: u32, index: usize) -> bool {
        use host::*;
        // Traced instructions note their registers in the handler call (`super::trace`)
        if super::trace::traced(pc) {
            self.fallback(decoded, word, pc, index);
            return false;
        }
        let rc = bit31(word);
        let oe = bit21(word);
        match decoded.mnemonic {
            // Storage barriers (sync, lwsync, eieio) order this thread's accesses as other
            // host threads see them (guest threads run on several, `System::run_parallel`).
            // isync too: after a branch on a loaded value it is PowerPC's acquire idiom (later
            // loads wait for the flag), which ARM gives only with a barrier
            "sync" | "eieio" | "isync" => self.emit(arm64::DMB_ISH),
            "addi" | "addis" => {
                let imm = if decoded.mnemonic == "addi" {
                    simm16(word)
                } else {
                    simm16(word) << 16
                };
                if ra(word) == 0 {
                    self.asm.load_constant(true, A, imm as u64);
                } else {
                    self.load_gpr(A, ra(word));
                    self.add_constant(true, A, A, imm);
                }
                self.store_gpr(A, rt(word));
            }
            "ori" | "oris" | "xori" | "xoris" | "andi." | "andis." => {
                let shifted = matches!(decoded.mnemonic, "oris" | "xoris" | "andis.");
                let imm = uimm16(word) << if shifted { 16 } else { 0 };
                let op = match decoded.mnemonic {
                    "ori" | "oris" => Logic::Orr,
                    "xori" | "xoris" => Logic::Eor,
                    _ => Logic::And,
                };
                self.load_gpr(A, rt(word));
                self.asm.load_constant(true, B, imm);
                self.emit(arm64::logic_reg(true, op, false, A, A, B));
                self.store_gpr(A, ra(word));
                if matches!(op, Logic::And) {
                    self.record(A);
                }
            }
            // The yield hint goes through the interpreter, which reports Exit::Yield
            "or" if word == YIELD_HINT => self.fallback(decoded, word, pc, index),
            "or" | "and" | "xor" | "nor" | "andc" | "orc" | "nand" | "eqv" => {
                let (op, invert) = match decoded.mnemonic {
                    "or" | "nor" => (Logic::Orr, false),
                    "orc" => (Logic::Orr, true),
                    "and" | "nand" => (Logic::And, false),
                    "andc" => (Logic::And, true),
                    _ => (Logic::Eor, false),
                };
                self.load_gpr(A, rt(word));
                self.load_gpr(B, rb(word));
                self.emit(arm64::logic_reg(true, op, invert, A, A, B));
                if matches!(decoded.mnemonic, "nor" | "nand" | "eqv") {
                    self.emit(arm64::logic_reg(true, Logic::Orr, true, A, ZR, A));
                }
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            "extsb" | "extsh" | "extsw" => {
                let bits = match decoded.mnemonic {
                    "extsb" => 8,
                    "extsh" => 16,
                    _ => 32,
                };
                self.load_gpr(A, rt(word));
                self.emit(arm64::sign_extend(A, A, bits));
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            "add" | "subf" | "neg" if !oe => {
                self.load_gpr(A, ra(word));
                match decoded.mnemonic {
                    "add" => {
                        self.load_gpr(B, rb(word));
                        self.emit(arm64::add_reg(true, A, A, B, 0));
                    }
                    "subf" => {
                        self.load_gpr(B, rb(word));
                        self.emit(arm64::sub_reg(true, A, B, A));
                    }
                    _ => self.emit(arm64::sub_reg(true, A, ZR, A)),
                }
                self.store_gpr(A, rt(word));
                if rc {
                    self.record(A);
                }
            }
            "mullw" if !oe => {
                self.load_gpr_word(A, ra(word));
                self.load_gpr_word(B, rb(word));
                self.emit(arm64::sign_extend(A, A, 32));
                self.emit(arm64::sign_extend(B, B, 32));
                self.emit(arm64::mul(true, A, A, B));
                self.store_gpr(A, rt(word));
                if rc {
                    self.record(A);
                }
            }
            "rlwinm" => {
                // The low word replicated in both halves, rotated, masked (interpreter `rotate`)
                self.load_gpr_word(A, rt(word));
                self.emit(arm64::bfi(true, A, A, 32, 32));
                let amount = sh5(word);
                if amount != 0 {
                    self.emit(arm64::ror_x(A, A, 64 - amount));
                }
                self.asm
                    .load_constant(true, B, mask64(mb5(word) + 32, me5(word) + 32));
                self.emit(arm64::logic_reg(true, Logic::And, false, A, A, B));
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            "cmpi" | "cmpli" | "cmp" | "cmpl" if word & COMPARE_DOUBLEWORD != 0 => {
                // L = 1: the whole doublewords
                let signed = matches!(decoded.mnemonic, "cmpi" | "cmp");
                self.load_gpr(A, ra(word));
                self.compare_operand(true, decoded.mnemonic, word);
                self.compare_field(crfd(word), signed);
            }
            "divw" if !oe => {
                // A zero divisor or MIN / -1 gives 0 (the interpreter's choice); the quotient
                // zero-extended
                self.load_gpr_word(A, ra(word));
                self.load_gpr_word(B, rb(word));
                self.emit(arm64::sdiv(false, C, A, B));
                self.asm.load_constant(false, D, 0x8000_0000);
                self.emit(arm64::cmp_reg(false, A, D));
                self.emit(arm64::cset(E, cond::EQ));
                self.asm.load_constant(false, D, 0xFFFF_FFFF);
                self.emit(arm64::cmp_reg(false, B, D));
                self.emit(arm64::cset(D, cond::EQ));
                self.emit(arm64::logic_reg(false, Logic::And, false, E, E, D));
                self.emit(arm64::cmp_imm(false, E, 0));
                self.emit(arm64::csel(false, C, C, ZR, cond::EQ));
                self.store_gpr(C, rt(word));
                if rc {
                    self.record(C);
                }
            }
            "mulhw" if !oe => {
                // The high word of the signed product, sign-extended
                self.load_gpr_word(A, ra(word));
                self.load_gpr_word(B, rb(word));
                self.emit(arm64::smull(A, A, B));
                self.emit(arm64::asr_x(A, A, 32));
                self.store_gpr(A, rt(word));
                if rc {
                    self.record(A);
                }
            }
            "sraw" => {
                // The word sign-extended, shifted by 0-63 (32-63 fill with the sign); CA: a
                // negative source lost 1 bits (interpreter `shift_right_algebraic_word`)
                self.load_gpr_word(A, rt(word));
                self.emit(arm64::sign_extend(A, A, 32));
                self.load_gpr(C, rb(word));
                self.asm.load_constant(true, B, 0x3F);
                self.emit(arm64::logic_reg(true, Logic::And, false, C, C, B));
                self.asm.load_constant(true, D, u64::MAX);
                self.emit(arm64::lslv(D, D, C));
                self.emit(arm64::logic_reg(true, Logic::And, true, D, A, D));
                self.emit(arm64::asrv(A, A, C));
                self.emit(arm64::cmp_imm(true, D, 0));
                self.emit(arm64::cset(D, cond::NE));
                self.emit(arm64::lsr(true, E, A, 63));
                self.emit(arm64::logic_reg(false, Logic::And, false, D, D, E));
                self.emit(arm64::strb(D, STATE, carry()));
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            "divwu" if !oe => {
                // A zero divisor gives 0 (the interpreter's choice; UDIV's too)
                self.load_gpr_word(A, ra(word));
                self.load_gpr_word(B, rb(word));
                self.emit(arm64::udiv(false, A, A, B));
                self.store_gpr(A, rt(word));
                if rc {
                    self.record(A);
                }
            }
            "cmpi" | "cmpli" | "cmp" | "cmpl" if word & COMPARE_DOUBLEWORD == 0 => {
                let signed = matches!(decoded.mnemonic, "cmpi" | "cmp");
                self.load_gpr_word(A, ra(word));
                self.compare_operand(false, decoded.mnemonic, word);
                self.compare_field(crfd(word), signed);
            }
            "srawi" => {
                // CA: a negative source lost 1 bits
                let amount = sh5(word);
                self.load_gpr_word(A, rt(word));
                self.emit(arm64::sign_extend(A, A, 32));
                if amount == 0 {
                    self.emit(arm64::movz(false, C, 0, 0));
                } else {
                    self.asm.load_constant(false, B, (1u64 << amount) - 1);
                    self.emit(arm64::logic_reg(false, Logic::And, false, C, A, B));
                    self.emit(arm64::cmp_imm(false, C, 0));
                    self.emit(arm64::cset(C, cond::NE));
                    self.emit(arm64::lsr(false, D, A, 31));
                    self.emit(arm64::logic_reg(false, Logic::And, false, C, C, D));
                }
                self.emit(arm64::strb(C, STATE, carry()));
                self.emit(arm64::asr_x(A, A, amount));
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            "slw" | "srw" => {
                // Amounts 32-63 shift everything out of the zero-extended word
                self.load_gpr_word(A, rt(word));
                self.load_gpr(B, rb(word));
                self.asm.load_constant(false, C, 0x3F);
                self.emit(arm64::logic_reg(true, Logic::And, false, B, B, C));
                if decoded.mnemonic == "slw" {
                    self.emit(arm64::lslv(A, A, B));
                    self.emit(arm64::logic_reg(false, Logic::Orr, false, A, ZR, A));
                } else {
                    self.emit(arm64::lsrv(A, A, B));
                }
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            "sld" | "srd" => {
                // Amounts 64-127 give zero
                self.load_gpr(A, rt(word));
                self.load_gpr(B, rb(word));
                if decoded.mnemonic == "sld" {
                    self.emit(arm64::lslv(A, A, B));
                } else {
                    self.emit(arm64::lsrv(A, A, B));
                }
                self.emit(arm64::ubfx(false, C, B, 6, 1));
                self.emit(arm64::cmp_imm(false, C, 0));
                self.emit(arm64::csel(true, A, A, ZR, cond::EQ));
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            "rldicl" | "rldicr" => {
                let amount = sh6(word);
                self.load_gpr(A, rt(word));
                if amount != 0 {
                    self.emit(arm64::ror_x(A, A, 64 - amount));
                }
                let mask = if decoded.mnemonic == "rldicl" {
                    mask64(mb6(word), 63)
                } else {
                    mask64(0, mb6(word))
                };
                self.asm.load_constant(true, B, mask);
                self.emit(arm64::logic_reg(true, Logic::And, false, A, A, B));
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            "rlwimi" => {
                self.load_gpr_word(A, rt(word));
                self.emit(arm64::bfi(true, A, A, 32, 32));
                let amount = sh5(word);
                if amount != 0 {
                    self.emit(arm64::ror_x(A, A, 64 - amount));
                }
                self.asm
                    .load_constant(true, B, mask64(mb5(word) + 32, me5(word) + 32));
                self.load_gpr(C, ra(word));
                self.emit(arm64::logic_reg(true, Logic::And, false, A, A, B));
                self.emit(arm64::logic_reg(true, Logic::And, true, C, C, B));
                self.emit(arm64::logic_reg(true, Logic::Orr, false, A, A, C));
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            "addic" | "addic." | "subfic" => {
                // 32-bit mode: CA is the carry out of the low words
                self.load_gpr(A, ra(word));
                self.asm.load_constant(true, B, simm16(word) as u64);
                if decoded.mnemonic == "subfic" {
                    // !RA + imm + 1 = imm - RA, carrying when imm >= RA (unsigned words)
                    self.emit(arm64::subs_w(C, B, A));
                    self.emit(arm64::sub_reg(true, A, B, A));
                } else {
                    self.emit(arm64::adds_w(C, A, B));
                    self.emit(arm64::add_reg(true, A, A, B, 0));
                }
                self.emit(arm64::cset(C, cond::HS));
                self.emit(arm64::strb(C, STATE, carry()));
                self.store_gpr(A, rt(word));
                if decoded.mnemonic == "addic." {
                    self.record(A);
                }
            }
            "subfc" | "subfe" | "addze" if !oe => {
                // 32-bit mode, as addic: CA is the carry out of the low words. subfc: RB - RA
                // (!RA + RB + 1); subfe: !RA + RB + CA; addze: RA + CA. The host C flag
                // carries CA in (AArch64 SBC is Rn - Rm - !C = Rn + !Rm + C, as PowerPC's)
                let extended = !decoded.mnemonic.starts_with("subfc");
                if extended {
                    self.emit(arm64::ldrb(D, STATE, carry()));
                    // C = (D >= 1) = CA
                    self.emit(arm64::cmp_imm(false, D, 1));
                }
                self.load_gpr(A, ra(word));
                if decoded.mnemonic.starts_with("addze") {
                    // The 64-bit value first (ADC leaves the flags), then the low-word carry
                    self.emit(arm64::adc(true, false, B, A, ZR));
                    self.emit(arm64::adc(false, true, C, A, ZR));
                } else {
                    self.load_gpr(C, rb(word));
                    if extended {
                        self.emit(arm64::sbc(true, false, B, C, A));
                        self.emit(arm64::sbc(false, true, D, C, A));
                    } else {
                        self.emit(arm64::sub_reg(true, B, C, A));
                        self.emit(arm64::subs_w(D, C, A));
                    }
                }
                self.emit(arm64::cset(C, cond::HS));
                self.emit(arm64::strb(C, STATE, carry()));
                self.store_gpr(B, rt(word));
                if rc {
                    self.record(B);
                }
            }
            "mulli" => {
                self.load_gpr(A, ra(word));
                self.asm.load_constant(true, B, simm16(word) as u64);
                self.emit(arm64::mul(true, A, A, B));
                self.store_gpr(A, rt(word));
            }
            "cntlzd" => {
                self.load_gpr(A, rt(word));
                self.emit(arm64::clz_x(A, A));
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            "srad" => {
                // Amounts 64-127 fill with the sign; CA: a negative source lost 1 bits
                // (interpreter `shift_right_algebraic_doubleword`)
                self.load_gpr(A, rt(word));
                self.load_gpr(B, rb(word));
                self.asm.load_constant(true, C, 0x7F);
                self.emit(arm64::logic_reg(true, Logic::And, false, B, B, C));
                self.emit(arm64::cmp_imm(true, B, 63));
                self.asm.load_constant(true, C, 63);
                self.emit(arm64::csel(true, C, C, B, cond::HI));
                // D = bits shifted out: A & ((1 << amount) - 1), all of A from 64 on
                self.asm.load_constant(true, D, u64::MAX);
                self.emit(arm64::lslv(D, D, C));
                self.emit(arm64::logic_reg(true, Logic::And, true, D, A, D));
                self.emit(arm64::csel(true, D, A, D, cond::HI));
                self.emit(arm64::asrv(A, A, C));
                // CA = source negative (now: A's sign) and D != 0
                self.emit(arm64::cmp_imm(true, D, 0));
                self.emit(arm64::cset(D, cond::NE));
                self.emit(arm64::lsr(true, E, A, 63));
                self.emit(arm64::logic_reg(false, Logic::And, false, D, D, E));
                self.emit(arm64::strb(D, STATE, carry()));
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            "cntlzw" => {
                self.load_gpr_word(A, rt(word));
                self.emit(arm64::clz_w(A, A));
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            // Cache hints
            "dcbt" | "dcbtst" => {}
            "dcbz" | "dcbz128" => {
                let bytes = if decoded.mnemonic == "dcbz" { 32 } else { 128 };
                self.zero_block(decoded.handler, bytes, word, pc, index);
            }
            "mfocrf" => {
                // The selected fields of CR, the others zero (the interpreter's choice)
                let fxm = field(word, 12, 8);
                let mask = (0..8)
                    .filter(|field| fxm & (0x80 >> field) != 0)
                    .fold(0u32, |mask, field| mask | (0xF000_0000 >> (field * 4)));
                self.emit(arm64::ldr_w(A, STATE, cr()));
                self.asm.load_constant(false, B, mask as u64);
                self.emit(arm64::logic_reg(false, Logic::And, false, A, A, B));
                self.store_gpr(A, rt(word));
            }
            "crand" | "cror" | "crxor" | "crnand" | "crnor" | "creqv" | "crandc" | "crorc" => {
                // CR bit i (IBM numbering) is bit 31 - i of the register
                let (target, a, b) = (field(word, 21, 5), field(word, 16, 5), field(word, 11, 5));
                self.emit(arm64::ldr_w(A, STATE, cr()));
                self.emit(arm64::ubfx(false, B, A, 31 - a, 1));
                self.emit(arm64::ubfx(false, C, A, 31 - b, 1));
                let (op, invert_b, invert_result) = match decoded.mnemonic {
                    "crand" => (Logic::And, false, false),
                    "cror" => (Logic::Orr, false, false),
                    "crxor" => (Logic::Eor, false, false),
                    "crnand" => (Logic::And, false, true),
                    "crnor" => (Logic::Orr, false, true),
                    "creqv" => (Logic::Eor, false, true),
                    "crandc" => (Logic::And, true, false),
                    _ => (Logic::Orr, true, false),
                };
                self.emit(arm64::logic_reg(false, op, invert_b, B, B, C));
                if invert_result {
                    self.emit(arm64::eor_one(B, B));
                }
                self.emit(arm64::ubfx(false, B, B, 0, 1));
                self.emit(arm64::bfi(false, A, B, 31 - target, 1));
                self.emit(arm64::str_w(A, STATE, cr()));
            }
            "mfspr" if matches!(spr(word), SPR_LR | SPR_CTR) => {
                let offset = if spr(word) == SPR_LR { lr() } else { ctr() };
                self.emit(arm64::ldr_x(A, STATE, offset));
                self.store_gpr(A, rt(word));
            }
            "mtspr" if matches!(spr(word), SPR_LR | SPR_CTR) => {
                let offset = if spr(word) == SPR_LR { lr() } else { ctr() };
                self.load_gpr(A, rt(word));
                self.emit(arm64::str_x(A, STATE, offset));
            }
            "b" => {
                let displacement = li(word) as u32;
                let target = if bit30(word) {
                    displacement
                } else {
                    pc.wrapping_add(displacement)
                };
                self.link(word, pc);
                self.set_pc(target);
                self.end = BlockEnd::Jump(target);
                return true;
            }
            "bc" | "bclr" | "bcctr" => {
                // A bc to a known target without linking: a side exit, the block goes on
                if decoded.mnemonic == "bc" && !bit31(word) && SIDE_EXITS.with(|on| *on) {
                    self.side_exit_branch(word, pc, index);
                    self.side_exit = true;
                    return false;
                }
                self.branch_conditional(decoded.mnemonic, word, pc);
                return true;
            }
            mnemonic => match access(mnemonic).or_else(|| float_access(mnemonic)) {
                // Update forms with RA = 0 are invalid: the interpreter decides
                Some(access) if access.update && ra(word) == 0 => {
                    self.fallback(decoded, word, pc, index)
                }
                Some(access) => self.memory_access(access, word, pc, index),
                None => {
                    let native = (!rc && self.scalar_float(mnemonic, word))
                        || self.vector(decoded.handler, mnemonic, word, pc, index);
                    if !native {
                        self.fallback(decoded, word, pc, index);
                    }
                }
            },
        }
        false
    }

    /// LR = the next instruction, for LK = 1.
    fn link(&mut self, word: u32, pc: u32) {
        if bit31(word) {
            self.asm
                .load_constant(true, host::A, pc.wrapping_add(4) as u64);
            self.emit(arm64::str_x(host::A, host::STATE, lr()));
        }
    }

    /// bc (LK = 0) leaving the block when taken (`Slow::SideExit`), falling through in it
    fn side_exit_branch(&mut self, word: u32, pc: u32, index: usize) {
        use host::*;
        let bo = bo(word);
        let displacement = bd(word) as u32;
        let target = if bit30(word) {
            displacement
        } else {
            pc.wrapping_add(displacement)
        };
        // Taken flag into C (1 = taken), as in `branch_conditional`
        let decrement = bo & BO_KEEP_CTR == 0;
        let test_condition = bo & BO_IGNORE_CONDITION == 0;
        if decrement {
            self.emit(arm64::ldr_x(A, STATE, ctr()));
            self.emit(arm64::sub_imm(true, A, A, 1));
            self.emit(arm64::str_x(A, STATE, ctr()));
            self.emit(arm64::cmp_imm(false, A, 0));
            let when = if bo & BO_CTR_ZERO != 0 {
                cond::EQ
            } else {
                cond::NE
            };
            self.emit(arm64::cset(C, when));
        } else {
            self.emit(arm64::movz(false, C, 1, 0));
        }
        if test_condition {
            self.emit(arm64::ldr_w(B, STATE, cr()));
            self.emit(arm64::ubfx(false, B, B, 31 - bi(word), 1));
            if bo & BO_CONDITION_VALUE == 0 {
                self.emit(arm64::eor_one(B, B));
            }
            self.emit(arm64::logic_reg(false, Logic::And, false, C, C, B));
        }
        let entry = self.asm.label();
        self.asm.compare_zero_to(C, false, true, entry);
        self.slow.push(Slow::SideExit {
            entry,
            target,
            executed: index + 1,
        });
    }

    fn branch_conditional(&mut self, mnemonic: &str, word: u32, pc: u32) {
        use host::*;
        let bo = bo(word);
        // Target into E, from LR/CTR before this instruction links (bclr) or decrements
        let mut static_target = None;
        match mnemonic {
            "bc" => {
                let displacement = bd(word) as u32;
                let target = if bit30(word) {
                    displacement
                } else {
                    pc.wrapping_add(displacement)
                };
                static_target = Some(target);
                self.asm.load_constant(false, E, target as u64);
            }
            _ => {
                let offset = if mnemonic == "bclr" { lr() } else { ctr() };
                self.emit(arm64::ldr_x(E, STATE, offset));
                self.emit(arm64::lsr(false, E, E, 2));
                self.emit(arm64::lsl(false, E, E, 2));
            }
        }
        // Taken flag into C (1 = taken); bcctr never decrements CTR
        let decrement = bo & BO_KEEP_CTR == 0 && mnemonic != "bcctr";
        let test_condition = bo & BO_IGNORE_CONDITION == 0;
        if decrement {
            self.emit(arm64::ldr_x(A, STATE, ctr()));
            self.emit(arm64::sub_imm(true, A, A, 1));
            self.emit(arm64::str_x(A, STATE, ctr()));
            // 32-bit mode: the low word is tested
            self.emit(arm64::cmp_imm(false, A, 0));
            let when = if bo & BO_CTR_ZERO != 0 {
                cond::EQ
            } else {
                cond::NE
            };
            self.emit(arm64::cset(C, when));
        } else {
            self.emit(arm64::movz(false, C, 1, 0));
        }
        if test_condition {
            self.emit(arm64::ldr_w(B, STATE, cr()));
            self.emit(arm64::ubfx(false, B, B, 31 - bi(word), 1));
            if bo & BO_CONDITION_VALUE == 0 {
                self.emit(arm64::eor_one(B, B));
            }
            self.emit(arm64::logic_reg(false, Logic::And, false, C, C, B));
        }
        self.link(word, pc);
        self.asm.load_constant(false, D, pc.wrapping_add(4) as u64);
        self.emit(arm64::cmp_imm(false, C, 0));
        self.emit(arm64::csel(false, E, E, D, cond::NE));
        self.emit(arm64::str_w(E, STATE, self::pc()));
        self.end = BlockEnd::Branch {
            taken: static_target,
            not_taken: pc.wrapping_add(4),
        };
    }

    /// The interpreter's handler, called directly.
    fn fallback(&mut self, decoded: &Decoded, word: u32, pc: u32, index: usize) {
        self.fallback_handler(decoded.handler, word, pc, index);
    }

    fn fallback_handler(&mut self, handler: u64, word: u32, pc: u32, index: usize) {
        self.asm.load_constant(true, 1, handler);
        self.asm.load_constant(true, 2, word as u64);
        self.asm.load_constant(true, 3, pc as u64);
        self.asm.load_constant(true, 4, index as u64);
        self.call(self.helpers.fallback);
        self.asm.compare_zero_to(0, true, true, self.exit_code);
    }

    /// The effective address into ADDRESS (32 bits, zero-extended).
    fn effective_address(&mut self, form: Form, word: u32) {
        use host::*;
        match form {
            Form::Displacement | Form::DisplacementDs => {
                let displacement = match form {
                    Form::Displacement => simm16(word),
                    _ => ds14(word),
                };
                if ra(word) == 0 {
                    self.asm
                        .load_constant(false, ADDRESS, displacement as u32 as u64);
                } else {
                    self.load_gpr_word(A, ra(word));
                    self.add_constant(false, ADDRESS, A, displacement);
                }
            }
            Form::Indexed => {
                self.load_gpr_word(B, rb(word));
                if ra(word) == 0 {
                    self.emit(arm64::logic_reg(false, Logic::Orr, false, ADDRESS, ZR, B));
                } else {
                    self.load_gpr_word(A, ra(word));
                    self.emit(arm64::add_reg(false, ADDRESS, A, B, 0));
                }
            }
        }
    }

    /// After a guest store (either path, at its join): a store barrier when this host thread
    /// orders stores (`super::set_ordered_stores`)
    pub(super) fn order_store(&mut self) {
        if super::ordered_stores() {
            self.emit(arm64::DMB_ISHST);
        }
    }

    /// dcbz / dcbz128: the aligned 32 / 128 bytes holding the address are zeroed (never across
    /// a page); pages with code and unmapped ones go to the interpreter's handler.
    fn zero_block(&mut self, handler: u64, bytes: u32, word: u32, pc: u32, index: usize) {
        use host::*;
        if !self.fast {
            self.fallback_handler(handler, word, pc, index);
            return;
        }
        self.effective_address(Form::Indexed, word);
        self.emit(arm64::clear_low_bits(ADDRESS, ADDRESS, bytes.trailing_zeros()));
        let entry = self.asm.label();
        let join = self.asm.label();
        self.emit(arm64::lsr(false, A, ADDRESS, PAGE_SHIFT));
        self.emit(arm64::load_store_register(4, true, B, PAGES, A, true));
        self.asm.compare_zero_to(B, false, false, entry);
        self.emit(arm64::ubfx(false, C, ADDRESS, 0, PAGE_SHIFT));
        self.emit(arm64::sub_imm(false, B, B, 1));
        self.emit(arm64::load_store_register(1, true, D, CODE_PAGES, B, false));
        self.asm.compare_zero_to(D, false, true, entry);
        self.emit(arm64::add_reg(true, B, C, B, PAGE_SHIFT));
        self.emit(arm64::add_reg(true, B, PHYSICAL, B, 0));
        self.emit(arm64::movi(0, 0, 0));
        for offset in (0..bytes).step_by(16) {
            self.emit(arm64::str_q(0, B, offset));
        }
        self.asm.bind(join);
        self.order_store();
        self.slow.push(Slow::Handler {
            entry,
            join,
            handler,
            word,
            pc,
            index,
        });
    }

    fn memory_access(&mut self, access: Access, word: u32, pc: u32, index: usize) {
        use host::*;
        let started = self.asm.code.len();
        self.effective_address(access.form, word);
        if access.store {
            if access.fpr_bits {
                self.emit(arm64::ldr_x(VALUE, STATE, fpr(rt(word))));
            } else if access.float {
                if access.bytes == 4 {
                    self.emit(arm64::ldr_d(0, STATE, fpr(rt(word))));
                    self.emit(arm64::fcvt_double_to_single(0, 0));
                    self.emit(arm64::fmov_to_general(VALUE, 0));
                } else {
                    self.emit(arm64::ldr_x(VALUE, STATE, fpr(rt(word))));
                }
            } else {
                self.load_gpr(VALUE, rt(word));
            }
        }
        let entry = self.asm.label();
        let join = self.asm.label();
        // Registers the access changes either way; the rest of what is known survives it
        let changed = [T0, T1, T2, T3, VALUE].map(|register| (false, register));
        let known = self.asm.snapshot();
        if self.fastmem {
            // One access at base + address: unmapped pages, hardware windows and write-protected
            // pages (code, GPU resources) fault, and the fault goes to the slow path at `entry`
            if access.store {
                let source = if access.bytes > 1 {
                    self.emit(arm64::rev(access.bytes, T3, VALUE));
                    T3
                } else {
                    VALUE
                };
                self.fault_sites.push((self.asm.code.len(), entry));
                self.emit(arm64::load_store_register(access.bytes, false, source, SPARE, ADDRESS, false));
            } else {
                self.fault_sites.push((self.asm.code.len(), entry));
                self.emit(arm64::load_store_register(access.bytes, true, VALUE, SPARE, ADDRESS, false));
                if access.bytes > 1 {
                    self.emit(arm64::rev(access.bytes, VALUE, VALUE));
                }
            }
        } else if self.fast {
            // Physical page from the page table; slow path when unmapped or crossing a page
            self.emit(arm64::lsr(false, T0, ADDRESS, PAGE_SHIFT));
            self.emit(arm64::load_store_register(4, true, T1, PAGES, T0, true));
            self.asm.compare_zero_to(T1, false, false, entry);
            self.emit(arm64::ubfx(false, T2, ADDRESS, 0, PAGE_SHIFT));
            if access.bytes > 1 {
                self.emit(arm64::cmp_imm(false, T2, PAGE_BYTES - access.bytes));
                self.asm.b_cond_to(cond::HI, entry);
            }
            self.emit(arm64::sub_imm(false, T1, T1, 1));
            if access.store {
                // Stores to pages holding decoded code go through Memory (invalidation)
                self.emit(arm64::load_store_register(1, true, T3, CODE_PAGES, T1, false));
                self.asm.compare_zero_to(T3, false, true, entry);
            }
            self.emit(arm64::add_reg(true, T1, T2, T1, PAGE_SHIFT));
            if access.store {
                let source = if access.bytes > 1 {
                    self.emit(arm64::rev(access.bytes, T3, VALUE));
                    T3
                } else {
                    VALUE
                };
                self.emit(arm64::load_store_register(
                    access.bytes,
                    false,
                    source,
                    PHYSICAL,
                    T1,
                    false,
                ));
            } else {
                self.emit(arm64::load_store_register(
                    access.bytes,
                    true,
                    VALUE,
                    PHYSICAL,
                    T1,
                    false,
                ));
                if access.bytes > 1 {
                    self.emit(arm64::rev(access.bytes, VALUE, VALUE));
                }
            }
        } else {
            self.asm.b_to(entry);
        }
        self.asm.bind(join);
        if access.store {
            self.order_store();
        }
        let known: Vec<arm64::Known> = known
            .into_iter()
            .filter(|known| !changed.contains(&(known.vector, known.register)))
            .collect();
        self.asm.restore(known.clone(), &[]);
        if !access.store && access.float {
            if access.bytes == 4 {
                self.emit(arm64::fmov_from_general(0, VALUE));
                self.emit(arm64::fcvt_single_to_double(0, 0));
                self.emit(arm64::str_d(0, STATE, fpr(rt(word))));
            } else {
                self.emit(arm64::str_x(VALUE, STATE, fpr(rt(word))));
            }
        } else if !access.store {
            if access.signed {
                self.emit(arm64::sign_extend(VALUE, VALUE, access.bytes * 8));
            }
            self.store_gpr(VALUE, rt(word));
        }
        if access.update {
            self.store_gpr(ADDRESS, ra(word));
        }
        self.memory_words += self.asm.code.len() - started;
        self.memory_accesses += 1;
        self.slow.push(Slow::Access {
            entry,
            join,
            access,
            pc,
            index,
            update_register: ra(word),
            known,
        });
    }

    fn slow_path(&mut self, slow: Slow) {
        use host::*;
        match slow {
            Slow::Access {
                entry,
                join,
                access,
                pc,
                index,
                update_register,
                known,
            } => {
                self.asm.bind(entry);
                self.emit(arm64::mov(1, ADDRESS));
                self.emit(arm64::movz(true, 2, access.bytes, 0));
                if access.store {
                    // write(context, address, bytes, value, pc, index) -> failed
                    self.emit(arm64::mov(3, VALUE));
                    self.asm.load_constant(true, 4, pc as u64);
                    self.asm.load_constant(true, 5, index as u64);
                    self.call(self.helpers.write);
                    // 1: the store failed
                    self.emit(arm64::cmp_imm(true, 0, 1));
                    self.asm.b_cond_to(cond::EQ, self.exit_one);
                    // 2: it changed code: this instruction completes and the block ends here,
                    // so nothing translated from the old code after it runs (an isync after
                    // icbi ran the old tail)
                    let resume = self.asm.label();
                    self.asm.compare_zero_to(0, true, false, resume);
                    if access.update {
                        self.store_gpr(ADDRESS, update_register);
                    }
                    self.set_pc(pc.wrapping_add(4));
                    self.emit(arm64::ldr_x(A, STATE, retired()));
                    self.add_constant(true, A, A, index as i64 + 1);
                    self.emit(arm64::str_x(A, STATE, retired()));
                    self.asm.b_to(self.return_zero);
                    self.asm.bind(resume);
                } else {
                    // read(context, address, bytes, pc, index) -> (value, failed)
                    self.asm.load_constant(true, 3, pc as u64);
                    self.asm.load_constant(true, 4, index as u64);
                    self.call(self.helpers.read);
                    self.asm.compare_zero_to(1, true, true, self.exit_one);
                    self.emit(arm64::mov(VALUE, 0));
                }
                // The registers the fast path knew, from the state the helper left alone
                for held in known {
                    self.emit(held.reload(STATE));
                }
                self.asm.b_to(join);
            }
            Slow::SideExit {
                entry,
                target,
                executed,
            } => {
                self.asm.bind(entry);
                self.set_pc(target);
                self.emit(arm64::ldr_x(A, STATE, retired()));
                self.add_constant(true, A, A, executed as i64);
                self.emit(arm64::str_x(A, STATE, retired()));
                let done = self.return_zero;
                self.emit(arm64::ldr_x(B, CONTEXT, CONTEXT_LIMIT));
                self.emit(arm64::cmp_reg(true, A, B));
                self.asm.b_cond_to(cond::HS, done);
                self.jump_to_block(target);
                self.lookup_next(done);
            }
            Slow::HandlerKeeping {
                entry,
                join,
                handler,
                word,
                pc,
                index,
                known,
                result,
            } => {
                self.asm.bind(entry);
                self.fallback_handler(handler, word, pc, index);
                for held in known {
                    self.emit(held.reload(STATE));
                }
                if let Some(offset) = result {
                    self.emit(arm64::ldr_q(0, STATE, offset));
                }
                self.asm.b_to(join);
            }
            Slow::Handler {
                entry,
                join,
                handler,
                word,
                pc,
                index,
            } => {
                self.asm.bind(entry);
                self.fallback_handler(handler, word, pc, index);
                self.asm.b_to(join);
            }
        }
    }
}

