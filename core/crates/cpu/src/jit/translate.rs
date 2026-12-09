// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest block → host code (AArch64).
//!
//! A block is the guest instructions from its start up to a branch, `sc`,
//! [`MAX_BLOCK_INSTRUCTIONS`] or the end of its 4 KiB page. Its code is a function
//! `extern "C" fn(state: *mut ThreadState, context: *mut Context) -> u64` returning 0 when the
//! block ran to its end (`state.pc` says where to go next) and nonzero when an exit happened
//! (the context holds it).
//!
//! Guest registers live in `ThreadState`; GPR1 and GPR31 also remain in callee-saved host
//! registers across chained blocks. Writes stay current in the state, and helper calls reload
//! those two registers because interpreter handlers may change them. Within a block (and across
//! in-block loop iterations), hot GPRs, CR, CTR, scalar FPRs (`d26..d31`), and VMX128 VRs
//! (`v16..v25`) live in caller-saved host registers and reach the state at every block exit,
//! before helper calls and in slow paths. The semantics are the interpreter's, in 32-bit mode
//! (MSR[SF] = 0; `Jit::run` leaves 64-bit mode to the interpreter):
//! - **Native**: integer immediates and logic, rlwinm, compares, loads and stores, LR/CTR
//!   moves, the branches, and the scalar FP and VMX128 operations of `float` and `vector`.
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
use std::collections::HashMap;
use std::mem::offset_of;

mod float;
mod flushed_vectors;
mod vector;

use flushed_vectors::FlushedVectors;

pub const MAX_BLOCK_INSTRUCTIONS: usize = 64;
/// How far a block reaches for the end of a loop of its own (`loop_heads`): one ending past
/// `MAX_BLOCK_INSTRUCTIONS` makes the block that long. Cut at 64, Far Cry 3's 84-instruction
/// job loop (83524564) left its block every iteration through the dispatcher, all its
/// registers stored and loaded again
const MAX_LOOP_BLOCK_INSTRUCTIONS: usize = 256;

thread_local! {
    /// Exits to blocks translated later are linked to them then (`jump_to_block`); off with
    /// FREY_JIT_NO_LATE_LINKS=1
    static LATE_LINKS: bool = std::env::var("FREY_JIT_NO_LATE_LINKS").is_err();
    /// The retired count and limit in registers with fastmem (`Emitter::counter_in_register`);
    /// off with FREY_JIT_COUNTER_IN_MEMORY=1
    static COUNTER_IN_REGISTER: bool = std::env::var("FREY_JIT_COUNTER_IN_MEMORY").is_err();
    /// Block-ending bc with a static target writes the pc only where it leaves
    /// (`BlockEnd::StaticBranch`); off with FREY_JIT_NO_STATIC_BRANCH_ENDS=1
    static STATIC_BRANCH_ENDS: bool = std::env::var("FREY_JIT_NO_STATIC_BRANCH_ENDS").is_err();
    /// Eight cache registers with fastmem (`FASTMEM_CACHE_REGISTERS`); six with
    /// FREY_JIT_NARROW_CACHE=1
    static WIDE_CACHE: bool = std::env::var("FREY_JIT_NARROW_CACHE").is_err();
    /// Loop registers kept in host registers across iterations (`LoopHead::bound`); off with
    /// FREY_JIT_NO_LOOP_BINDING=1
    static LOOP_BINDING: bool = std::env::var("FREY_JIT_NO_LOOP_BINDING").is_err();
    /// Guest GPRs cached in host registers within blocks (`FREY_JIT_NO_GPR_CACHE=1` turns it off)
    static CACHE_GPRS: bool = std::env::var("FREY_JIT_NO_GPR_CACHE").is_err();
    /// Side exits for conditional branches (`FREY_JIT_NO_SIDE_EXITS=1` turns them off)
    static SIDE_EXITS: bool = std::env::var("FREY_JIT_NO_SIDE_EXITS").is_err();
    /// State load/store forwarding in the assembler (`FREY_JIT_NO_FORWARD=1` turns it off)
    static FORWARD_STATE: bool = std::env::var("FREY_JIT_NO_FORWARD").is_err();
    /// VMX non-Java flushing by FPCR.FZ in loop blocks (`Flush::Hardware`); off with
    /// FREY_JIT_SOFTWARE_FLUSH=1
    static HARDWARE_FLUSH: bool = std::env::var("FREY_JIT_SOFTWARE_FLUSH").is_err();
}

/// Length of `Emitter::emit_write_flush_to_zero` (branches over it count on it)
const WRITE_FLUSH_TO_ZERO_INSTRUCTIONS: usize = 4;

/// How a block flushes VMX float denormals in non-Java mode (VSCR[NJ], AltiVec PEM 3.2.1)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Flush {
    /// Instructions of its own around each operand and result (`vector::flush_to`), with
    /// FPCR.FZ clear: the block has no float instructions, or scalar ones (which must not
    /// flush), or is not worth FPCR writes
    Software,
    /// FPCR.FZ = VSCR[NJ] while the block runs (set at its entry, cleared before helper
    /// calls and set again after): the host flushes inputs and outputs itself, underflow
    /// detected before rounding as the PEM's (3.2.4.6). For loop blocks with VMX float
    /// operations and no scalar float or interpreter calls: an FPCR write costs ~30 ns on the
    /// phone, the flushes ~45 % of Far Cry 3's job loop
    Hardware,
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
    /// Guest GPR1 (stack pointer) and GPR31, kept current across chained blocks
    pub const GPR1: Reg = 27;
    pub const GPR31: Reg = 28;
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
    /// With fastmem (`Emitter::counter_in_register`): the retired count and the limit in the
    /// callee-saved registers the page-table path would use (`PAGES`, `PHYSICAL`)
    pub const RETIRED: Reg = 21;
    pub const LIMIT: Reg = 22;
    /// With fastmem: the lookup hash multiplier (x23 holds the code-page table otherwise)
    pub const MULTIPLIER: Reg = 23;
}

/// Stack frame: FP/LR and x19-x28.
/// The general registers' save area, then the callee-saved vector halves d8-d15 the VR
/// cache uses (`VR_CACHE_REGISTERS`)
const GENERAL_SAVE_BYTES: i32 = 96;
const FRAME_BYTES: i32 = GENERAL_SAVE_BYTES + 64;
/// d8-d15, saved in pairs above the general registers
const SAVED_VECTOR_PAIRS: [(Reg, Reg); 4] = [(8, 9), (10, 11), (12, 13), (14, 15)];
/// Instructions of the prologue: a block chained to is entered after it (the first block of
/// a run made the frame and loaded the registers, and every block's frame is the same).
const PROLOGUE_INSTRUCTIONS: usize = 16 + SAVED_VECTOR_PAIRS.len();
pub const PROLOGUE_BYTES: u32 = 4 * PROLOGUE_INSTRUCTIONS as u32;
/// Entries of the lookup cache, log2 (a slot is 16 bytes: guest pc, entry)
pub const LOOKUP_BITS: u32 = 16;
/// The lookup slot's hash multiplier (2^32 / golden ratio)
pub const LOOKUP_MULTIPLIER: u32 = 0x9E37_79B1;

/// Offsets in `ThreadState` and the context.
fn gpr(register: usize) -> u32 {
    (offset_of!(ThreadState, gpr) + 8 * register) as u32
}

fn cached_gpr(register: usize) -> Option<Reg> {
    match register {
        1 => Some(host::GPR1),
        31 => Some(host::GPR31),
        _ => None,
    }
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
pub(super) fn vr(register: usize) -> u32 {
    (offset_of!(ThreadState, vr) + 16 * register) as u32
}
/// Reservation sizes (lwarx / ldarx)
const WORD_BYTES: u32 = 4;
const DOUBLEWORD_BYTES: u32 = 8;
/// Bits of a word rotate amount (rlwnm: RB's low five)
const WORD_ROTATE_BITS: u32 = 5;
/// TO bits of tw / td (IBM bits 6-10 from the left: LT, GT, EQ, LTU, GTU)
const TRAP_LESS: u32 = 16;
const TRAP_GREATER: u32 = 8;
const TRAP_EQUAL: u32 = 4;
const TRAP_LESS_UNSIGNED: u32 = 2;
const TRAP_GREATER_UNSIGNED: u32 = 1;
fn carry() -> u32 {
    (offset_of!(ThreadState, xer) + offset_of!(crate::state::Xer, ca)) as u32
}
/// A field of the thread's reservation (`crate::state::Reservation`)
fn reservation(field: usize) -> u32 {
    (offset_of!(ThreadState, reservation) + field) as u32
}

/// Whether the host has the LSE atomics (CASAL, LDADDAL) native lwarx/stwcx. use
fn lse() -> bool {
    static LSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LSE.get_or_init(|| std::arch::is_aarch64_feature_detected!("lse"))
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

fn yield_hints() -> u32 {
    offset_of!(ThreadState, yield_hints) as u32
}

/// Addresses of the helpers generated code calls (`jit::mod`).
#[derive(Clone, Copy)]
pub struct Helpers {
    pub fallback: u64,
    pub read: u64,
    pub write: u64,
    /// The block's byte in the code-use journal (`super::usage`), cleared at each entry;
    /// 0: not journaled (the code has no such store)
    pub usage_mark: u64,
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
/// The lookup hash multiplier (`Context::lookup_multiplier`)
pub const CONTEXT_LOOKUP_MULTIPLIER: u32 = 72;
/// Adjacent fields read by isync: the atomic code epoch address and this entry's epoch.
pub const CONTEXT_CODE_EPOCH_COUNTER: u32 = 80;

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
    /// Jumps into other blocks: (instruction index, host address), a B to be pointed there
    /// once the block's own address is known (`Jit` patches them before installing it)
    pub far_jumps: Vec<(usize, u64)>,
    /// Exits to blocks not translated yet: (instruction index of a B to the next
    /// instruction, guest target), pointed at the target's block when it is translated
    pub pending_links: Vec<(usize, u32)>,
    /// Where the slow paths begin: the code from here on is installed apart from the main
    /// path (`Jit`), so the main paths of the blocks that run lie close together
    pub cold_start: usize,
    /// The block's label branches (`arm64::Assembler::finish_with_branches`)
    pub branches: Vec<(usize, usize, arm64::Branch)>,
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
    /// lhbrx/lwbrx/sthbrx/stwbrx: little-endian in memory (no byte swap)
    reversed: bool,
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
        "lhbrx" => (Indexed, 2, false, false, false),
        "lwbrx" => (Indexed, 4, false, false, false),
        "sthbrx" => (Indexed, 2, true, false, false),
        "stwbrx" => (Indexed, 4, true, false, false),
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
        reversed: mnemonic.ends_with("brx"),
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
        reversed: false,
    })
}

/// Instructions after which a block ends: only these handlers change the PC.
fn ends_block(mnemonic: &str) -> bool {
    matches!(mnemonic, "b" | "bc" | "bclr" | "bcctr" | "sc")
}

/// The guest stack pointer (r1): stores through it are the thread's own (`order_store`)
const STACK_REGISTER: usize = 1;

/// `or r31,r31,r31` (interpreter `integer::or`)
const YIELD_HINT: u32 = 0x7FFF_FB78;

/// SPR numbers moved natively
const SPR_LR: u16 = 8;
const SPR_CTR: u16 = 9;
const SPR_TIME_BASE: u16 = 268;
const SPR_TIME_BASE_UPPER: u16 = 269;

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
        /// A store's value register (a cache register, or VALUE): the stub passes it on
        store_source: Reg,
        /// A GPR load straight into its cache register: (register, signed): the stub puts the
        /// value read there too
        load_target: Option<(Reg, bool)>,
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
    /// A VMX float result holding a NaN: the guest's operand priority applied to it
    /// (`vector_nan_priority`), then back to `join`. Out of line: NaNs are rare, and inline
    /// this took ~40% of a float-heavy block's code (Far Cry 3's job loops)
    NanRepair {
        entry: Label,
        join: Label,
        /// The operands' host registers, lowest priority first
        operands: Vec<Reg>,
    },
    /// A conditional branch taken in the middle of a block: pc = `target`, the instructions
    /// up to it retired, then on to the target's block like a block end
    SideExit {
        entry: Label,
        target: u32,
        executed: usize,
    },
    /// isync must return to the dispatcher when its following instructions need refetching.
    Refetch {
        entry: Label,
        next: u32,
        retired: usize,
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

/// Host registers holding guest GPRs within a block (`Emitter::cache`): caller-saved ones the
/// rest of the translator leaves alone outside helper calls (x0-x2 are only call arguments).
/// A cached register's value lives there and reaches the state when the block leaves, before
/// helper calls and in slow paths: the state load and store of every operand were about a
/// third of the instructions of guest code.
const CACHE_REGISTERS: [Reg; 6] = [7, 8, 17, 0, 1, 2];
/// With fastmem, T0 and T2 too (they translate addresses on the page-table path only): eight
/// registers. With six, a fifth of the samples in Fable II's guest code were GPR loads and
/// stores of the state
const FASTMEM_CACHE_REGISTERS: [Reg; 8] = [7, 8, 17, 0, 1, 2, host::T0, host::T2];
/// AArch64 NEON/FP registers for VMX128 VRs: caller-saved `v16..v25`, and `v8..v15`, whose
/// low halves the prologue saves (AAPCS64; values never live across a helper call, the cache
/// is written back first). With ten, a third of Far Cry 3's job loop was VR loads, stores and
/// moves of the state
const VR_CACHE_REGISTERS: [Reg; 18] = [
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 8, 9, 10, 11, 12, 13, 14, 15,
];
const FPR_CACHE_REGISTERS: [Reg; 6] = [26, 27, 28, 29, 30, 31];

fn cache_registers(fastmem: bool) -> &'static [Reg] {
    if fastmem && WIDE_CACHE.with(|on| *on) {
        &FASTMEM_CACHE_REGISTERS
    } else {
        &CACHE_REGISTERS
    }
}

/// A cache use counted in the first pass over a block with loops: (guest pc, register,
/// written) (`LoopHead::bound`)
type CacheUse = (u32, usize, bool);

/// The cache's name for CR (a 32-bit register held like a GPR: compares change one field of
/// it and branches test a bit, both in a register instead of loading and storing CR)
const CR_GUEST: usize = 32;
/// The cache's name for CTR (a 64-bit register held like a GPR: counted loops decrement and
/// test it in a host register instead of loading and storing CTR every iteration)
const CTR_GUEST: usize = 33;
/// Guest scalar FPRs `f0..f31` in `Emitter::cache`
pub(super) const FPR_GUEST_BASE: usize = 64;
/// Guest VMX128 VRs `vr0..vr127` in `Emitter::cache`
pub(super) const VR_GUEST_BASE: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegClass {
    Gp,
    Fpr,
    Vr,
}

fn guest_class(guest: usize) -> RegClass {
    if guest >= VR_GUEST_BASE {
        RegClass::Vr
    } else if guest >= FPR_GUEST_BASE {
        RegClass::Fpr
    } else {
        RegClass::Gp
    }
}

/// The state store of a cached register (`Cached::guest`: GPR, CR, CTR, FPR, or VR)
fn cache_store(host: Reg, guest: usize) -> u32 {
    if guest >= VR_GUEST_BASE {
        arm64::str_q(host, host::STATE, vr(guest - VR_GUEST_BASE))
    } else if guest >= FPR_GUEST_BASE {
        arm64::str_d(host, host::STATE, fpr(guest - FPR_GUEST_BASE))
    } else {
        match guest {
            CR_GUEST => arm64::str_w(host, host::STATE, cr()),
            CTR_GUEST => arm64::str_x(host, host::STATE, ctr()),
            _ => arm64::str_x(host, host::STATE, gpr(guest)),
        }
    }
}

/// The state load of a cached register
fn cache_load(host: Reg, guest: usize) -> u32 {
    if guest >= VR_GUEST_BASE {
        arm64::ldr_q(host, host::STATE, vr(guest - VR_GUEST_BASE))
    } else if guest >= FPR_GUEST_BASE {
        arm64::ldr_d(host, host::STATE, fpr(guest - FPR_GUEST_BASE))
    } else {
        match guest {
            CR_GUEST => arm64::ldr_w(host, host::STATE, cr()),
            CTR_GUEST => arm64::ldr_x(host, host::STATE, ctr()),
            _ => arm64::ldr_x(host, host::STATE, gpr(guest)),
        }
    }
}

/// A guest register (GPR, CR, CTR, FPR, or VR) held in a host register; `dirty`: newer than
/// `ThreadState`
#[derive(Clone, Copy, Debug)]
struct Cached {
    host: Reg,
    guest: usize,
    dirty: bool,
    used: u64,
}

/// Where a block goes next, as far as known when it is translated: blocks already
/// translated there are entered directly instead of through the lookup cache.
#[derive(Clone, Copy)]
enum BlockEnd {
    /// Unconditional indirect jump (`blr`/`blrl`/`bctr`/`bctrl`): `C` holds the aligned 32-bit
    /// target PC, written to `STATE.pc` only if chaining leaves to the dispatcher
    Indirect,
    Jump(u32),
    /// A conditional branch (`bclr`/`bcctr` with condition/CTR): C holds 1 when taken
    Branch {
        taken: Option<u32>,
        not_taken: u32,
    },
    /// bc with a static target, the pc not written yet: C decides (`Emitter::branch_flag`)
    StaticBranch {
        taken: u32,
        not_taken: u32,
        taken_nonzero: bool,
    },
}

struct Emitter<'a> {
    asm: Assembler,
    helpers: Helpers,
    fast: bool,
    /// Accesses go through the fastmem reservation (`crate::fastmem`)
    fastmem: bool,
    /// Spin-wait hints are counted in the thread's state instead of leaving the code
    /// (`super::Jit::count_yield_hints`)
    count_yield_hints: bool,
    /// Fastmem accesses (instruction index) and the slow path a fault there resumes at
    fault_sites: Vec<(usize, Label)>,
    /// How the block leaves, set by its last instruction (`finish_block`)
    end: Option<BlockEnd>,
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
    /// The block's first guest pc
    start: u32,
    /// `Translation::far_jumps`
    far_jumps: Vec<(usize, u64)>,
    /// `Translation::pending_links`
    pending_links: Vec<(usize, u32)>,
    /// `Translation::cold_start`
    cold_start: usize,
    /// Guest GPRs, CR, CTR, FPRs, and VRs held in host registers now and a use counter (LRU)
    cache: Vec<Cached>,
    /// Whether `FLUSH_MASK` (`v6`) and `SMALLEST_NORMAL` (`v7`) already hold `VSCR[NJ]`
    pub(super) vscr_flush_ready: bool,
    /// Guest VRs whose value a float operation of this block made, flushed under the VSCR
    /// mode the flush constants hold: their non-Java flush is done already. Known for as long
    /// as `vscr_flush_ready`; any other write of a VR forgets it (`commit_vr`)
    pub(super) flushed_vrs: FlushedVectors,
    /// Emitting slow paths: stores go straight to the state
    pub(super) in_stub: bool,
    /// Main-path code nested between a local branch and its label (`begin_conditional`): only
    /// some executions run it, so the cache must not change there
    conditional_depth: u32,
    cache_tick: u64,
    /// The cache when a slow path's entry label was made (what its stub writes back) and at
    /// its join (what the stub loads again so both ways in agree, plus `vscr_flush_ready`)
    entry_caches: Vec<(Label, Vec<Cached>)>,
    join_caches: Vec<(Label, Vec<Cached>, bool)>,
    /// Loop heads in this block (targets of its own backward bc) and their labels, bound
    /// where their instruction's code begins (`translate`)
    loop_heads: Vec<LoopHead>,
    /// The guest pc being translated
    pc: u32,
    /// First pass over a block with loops: each cache use, (guest pc, register, written)
    /// (`LoopHead::bound`)
    uses: Option<Vec<CacheUse>>,
    /// Where each guest register is used (pcs), known from a first pass over a block with
    /// loops: the cache evicts the register used again furthest ahead (`next_use`), never an
    /// operand of the instruction at hand. Evicting by age alone, Far Cry 3's
    /// `vmulfp128 v41,v51,v41` stored v41 to load v51 and loaded it back at once in another
    /// register, every iteration
    planned: HashMap<usize, Vec<u32>>,
    /// Loop heads keep what is known of the VRs flushed and the flush constants on the way in
    /// (`LoopHead::flushed`): each branch back must bring at least as much
    keep_flushed_at_heads: bool,
    /// A branch back brought less than its head assumed (`keep_flushed_at_heads`): the
    /// translation is not used, the block is translated again without the assumption
    head_assumption_broken: bool,
    /// How VMX float denormals are flushed (`Flush`)
    flush: Flush,
    /// The block has float instructions (scalar or VMX): FPCR.FZ must be clear at its entry
    /// unless it flushes by hardware (`Flush`); left set by a block before, it is cleared
    touches_float: bool,
    /// Counted for the choice of `Flush` (first pass): software flushes emitted, interpreter
    /// handlers called inside loops
    flushes: usize,
    fallbacks: usize,
    slow: Vec<Slow>,
    /// Statistics: host words of memory access fast paths and their number; main path length
    memory_words: usize,
    memory_accesses: usize,
    main_words: usize,
}

/// A loop of the block: `head` its first instruction, `last` the furthest branch back to it
#[derive(Clone)]
struct LoopHead {
    head: u32,
    last: u32,
    label: Option<Label>,
    /// The registers held in host registers from the head on (`(host, guest, written)`):
    /// loaded at the head, marked dirty when written in the loop, put back in place by each
    /// branch back (`side_exit_branch`). Chosen by how often the loop uses them in a first
    /// pass over the block: with nothing cached at the head, every iteration loaded its
    /// registers from the state and stored them back
    bound: Vec<(Reg, usize, bool)>,
    /// What the loop's code assumes on the way in at the head (`Emitter::keep_flushed_at_heads`):
    /// the VRs flushed already (`FlushedVectors`) and whether the flush constants are made.
    /// Forgotten at the head, Far Cry 3's job loop flushed its loop-invariant float results
    /// again in every iteration (16 operands of 84 instructions)
    flushed: FlushedVectors,
    flush_ready: bool,
}

/// The targets of the block's own backward conditional branches (bc without LK, to an
/// instruction from `start` up to the branch): loops the block can run without leaving it.
/// Such a loop went out through a side exit and back in through the lookup cache every
/// iteration (~20 host instructions of dispatch, the block's start again and everything it
/// had in registers lost: Fable II's audio filter loop at 82C626A0)
fn loop_heads(
    start: u32,
    fetch: &mut impl FnMut(u32) -> Option<u32>,
    decode: &impl Fn(u32) -> Option<Decoded>,
) -> Vec<LoopHead> {
    let mut heads: Vec<LoopHead> = Vec::new();
    if !SIDE_EXITS.with(|on| *on) {
        return heads;
    }
    for index in 0..MAX_LOOP_BLOCK_INSTRUCTIONS {
        let pc = start.wrapping_add(4 * index as u32);
        if index > 0 && (pc ^ start) >> PAGE_SHIFT != 0 {
            break;
        }
        let Some(word) = fetch(pc) else { break };
        let Some(decoded) = decode(word) else { break };
        if decoded.mnemonic == "bc" && !bit31(word) && !bit30(word) {
            let target = pc.wrapping_add(bd(word) as u32);
            if target.wrapping_sub(start) <= pc.wrapping_sub(start) {
                match heads.iter_mut().find(|head| head.head == target) {
                    Some(head) => head.last = pc,
                    None => heads.push(LoopHead {
                        head: target,
                        last: pc,
                        label: None,
                        bound: Vec::new(),
                        flushed: FlushedVectors::default(),
                        flush_ready: false,
                    }),
                }
            }
        } else if ends_block(decoded.mnemonic) {
            break;
        }
    }
    heads
}

/// Instructions the block at `start` may hold: `MAX_BLOCK_INSTRUCTIONS`, or up to the furthest
/// branch back of its loops (`MAX_LOOP_BLOCK_INSTRUCTIONS` at most, `loop_heads`)
fn block_limit(start: u32, heads: &[LoopHead]) -> usize {
    heads
        .iter()
        .map(|head| (head.last.wrapping_sub(start) / 4) as usize + 1)
        .fold(MAX_BLOCK_INSTRUCTIONS, usize::max)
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
    count_yield_hints: bool,
    linked: &dyn Fn(u32) -> Option<u64>,
) -> Option<Translation> {
    let mut heads = loop_heads(start, &mut fetch, &decode);
    let limit = block_limit(start, &heads);
    let floats = float_instructions(start, limit, &mut fetch, &decode);
    let mut options = PassOptions {
        loop_heads: Vec::new(),
        count_uses: false,
        planned: HashMap::new(),
        keep_flushed_at_heads: false,
        flush: Flush::Software,
        touches_float: floats.any,
    };
    // FPRs and VRs are always cached, so loops bind registers even with the GPR cache off
    if !heads.is_empty() && LOOP_BINDING.with(|on| *on) {
        // A first pass counts the registers each loop uses (`LoopHead::bound`), the flushes
        // and the interpreter calls (`Flush`)
        let first_heads = loop_heads(start, &mut fetch, &decode);
        let first = translate_pass(
            start,
            &mut fetch,
            &decode,
            helpers,
            fast,
            fastmem,
            count_yield_hints,
            linked,
            PassOptions {
                loop_heads: first_heads,
                count_uses: true,
                ..options.clone()
            },
        );
        let uses = first.uses.unwrap_or_default();
        for head in &mut heads {
            head.bound = loop_registers(head, &uses, fastmem);
        }
        options.planned = operands_by_pc(&uses);
        if first.flushes > 0
            && first.fallbacks == 0
            && !floats.scalar
            && HARDWARE_FLUSH.with(|on| *on)
        {
            options.flush = Flush::Hardware;
        }
    }
    // Loop heads keeping what is known flushed; a branch back bringing less (a VR written or
    // the constants lost in the loop) makes the block translate again without that
    let kept = translate_pass(
        start,
        &mut fetch,
        &decode,
        helpers,
        fast,
        fastmem,
        count_yield_hints,
        linked,
        PassOptions {
            loop_heads: heads.clone(),
            keep_flushed_at_heads: !heads.is_empty(),
            ..options.clone()
        },
    );
    if kept.translation.is_some() || heads.is_empty() {
        return kept.translation;
    }
    translate_pass(
        start,
        &mut fetch,
        &decode,
        helpers,
        fast,
        fastmem,
        count_yield_hints,
        linked,
        PassOptions {
            loop_heads: heads,
            ..options
        },
    )
    .translation
}

/// Which float instructions a block may hold (`Flush`, `Emitter::touches_float`)
struct FloatInstructions {
    /// Any: scalar float, its loads and stores, FPSCR moves, or any VMX instruction (more
    /// than the float ones: only costs a check of FPCR.FZ at the block's entry)
    any: bool,
    /// Scalar float ones (which must not flush: no `Flush::Hardware`)
    scalar: bool,
}

/// The float instructions of the `limit` instructions from `start` in its page, up to one that
/// does not decode (past the block's end too: more only costs a check)
fn float_instructions(
    start: u32,
    limit: usize,
    fetch: &mut impl FnMut(u32) -> Option<u32>,
    decode: &impl Fn(u32) -> Option<Decoded>,
) -> FloatInstructions {
    let mut found = FloatInstructions {
        any: false,
        scalar: false,
    };
    for index in 0..limit {
        let pc = start.wrapping_add(4 * index as u32);
        if index > 0 && (pc ^ start) >> PAGE_SHIFT != 0 {
            break;
        }
        let Some(decoded) = fetch(pc).and_then(decode) else {
            break;
        };
        let mnemonic = decoded.mnemonic;
        let scalar = ["f", "lf", "stf", "mffs", "mtfs", "mcrfs"]
            .iter()
            .any(|prefix| mnemonic.starts_with(prefix));
        found.scalar |= scalar;
        found.any |= scalar || mnemonic.starts_with('v');
    }
    found
}

/// Where each guest register is used, from a first pass: its instructions' pcs in order
/// (`Emitter::planned`)
fn operands_by_pc(uses: &[CacheUse]) -> HashMap<usize, Vec<u32>> {
    let mut places: HashMap<usize, Vec<u32>> = HashMap::new();
    for &(pc, register, _) in uses {
        places.entry(register).or_default().push(pc);
    }
    for pcs in places.values_mut() {
        pcs.sort_unstable();
        pcs.dedup();
    }
    places
}

/// How far ahead (bytes of guest code) `register` is next used from `pc`, by `places`
/// (`operands_by_pc`): 0 at `pc` itself; inside a loop of `heads` a use before `pc` comes
/// round again in the next iteration; None when it is not used again
fn next_use(
    places: &HashMap<usize, Vec<u32>>,
    heads: &[LoopHead],
    register: usize,
    pc: u32,
) -> Option<u32> {
    let pcs = places.get(&register)?;
    let at = pcs.partition_point(|&p| p < pc);
    let inner = heads
        .iter()
        .filter(|head| pc.wrapping_sub(head.head) <= head.last.wrapping_sub(head.head))
        .min_by_key(|head| head.last.wrapping_sub(head.head));
    if let Some(&next) = pcs.get(at) {
        if inner.is_none_or(|head| next <= head.last) {
            return Some(next - pc);
        }
    }
    let head = inner?;
    let first = pcs[pcs.partition_point(|&p| p < head.head)..].first()?;
    (*first < pc).then(|| head.last - pc + 4 + (first - head.head))
}

/// The registers bound at a loop's head: the ones its instructions use most, one per cache
/// register of each class (GP; FPR `d26..d31`; VR `v16..v25`; r1 and r31 have their own). One
/// use an iteration is enough: unbound, a register read in the loop is loaded from the state
/// every time round, and CTR is one (`bdnz`)
fn loop_registers(head: &LoopHead, uses: &[CacheUse], fastmem: bool) -> Vec<(Reg, usize, bool)> {
    let mut counts: Vec<(usize, u32, bool)> = Vec::new();
    for &(pc, register, written) in uses {
        if pc.wrapping_sub(head.head) > head.last.wrapping_sub(head.head)
            || (guest_class(register) == RegClass::Gp && cached_gpr(register).is_some())
        {
            continue;
        }
        match counts.iter_mut().find(|(r, _, _)| *r == register) {
            Some((_, count, w)) => {
                *count += 1;
                *w |= written;
            }
            None => counts.push((register, 1, written)),
        }
    }
    counts.sort_by_key(|&(register, count, _)| (std::cmp::Reverse(count), register));
    let mut bound = Vec::new();
    if CACHE_GPRS.with(|on| *on) {
        // GPRs, CR and CTR count as dirty at the head (exits from the loop write them back)
        bind_class(
            &mut bound,
            &counts,
            RegClass::Gp,
            cache_registers(fastmem),
            true,
        );
    }
    bind_class(
        &mut bound,
        &counts,
        RegClass::Fpr,
        &FPR_CACHE_REGISTERS,
        false,
    );
    bind_class(
        &mut bound,
        &counts,
        RegClass::Vr,
        &VR_CACHE_REGISTERS,
        false,
    );
    bound
}

/// The most used registers of `class` (`counts`, most used first), one per host register of
/// `pool`, as `(host, guest, dirty at the head)`: dirty when written in the loop or `dirty`
fn bind_class(
    bound: &mut Vec<(Reg, usize, bool)>,
    counts: &[(usize, u32, bool)],
    class: RegClass,
    pool: &[Reg],
    dirty: bool,
) {
    let of_class = counts.iter().filter(|&&(r, _, _)| guest_class(r) == class);
    bound.extend(
        of_class
            .zip(pool.iter().copied())
            .map(|(&(guest, _, written), host)| (host, guest, written || dirty)),
    );
}

#[allow(clippy::too_many_arguments)]
/// What one translation pass is asked to do (`translate_pass`)
#[derive(Clone)]
struct PassOptions {
    loop_heads: Vec<LoopHead>,
    /// First pass: record the cache uses (`Emitter::uses`)
    count_uses: bool,
    planned: HashMap<usize, Vec<u32>>,
    keep_flushed_at_heads: bool,
    flush: Flush,
    touches_float: bool,
}

/// What one translation pass made
struct Pass {
    translation: Option<Translation>,
    uses: Option<Vec<CacheUse>>,
    /// Software flushes emitted and interpreter handlers called (`Emitter::flushes`)
    flushes: usize,
    fallbacks: usize,
}

fn translate_pass(
    start: u32,
    fetch: &mut impl FnMut(u32) -> Option<u32>,
    decode: &impl Fn(u32) -> Option<Decoded>,
    helpers: Helpers,
    fast: bool,
    fastmem: bool,
    count_yield_hints: bool,
    linked: &dyn Fn(u32) -> Option<u64>,
    options: PassOptions,
) -> Pass {
    let PassOptions {
        loop_heads,
        count_uses,
        planned,
        keep_flushed_at_heads,
        flush,
        touches_float,
    } = options;
    let mut asm = Assembler::default();
    if FORWARD_STATE.with(|on| *on) {
        // With fastmem guest memory is reached through SPARE: stores there and to CONTEXT
        // scratch never hit `ThreadState`
        asm.forward_state(
            host::STATE,
            if fastmem { host::SPARE } else { host::PHYSICAL },
            Some(host::CONTEXT),
        );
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
        count_yield_hints,
        fault_sites: Vec::new(),
        end: None,
        linked,
        exit_code,
        exit_one,
        epilogue,
        return_zero,
        side_exit: false,
        far_jumps: Vec::new(),
        pending_links: Vec::new(),
        cold_start: 0,
        cache: Vec::new(),
        vscr_flush_ready: false,
        flushed_vrs: FlushedVectors::default(),
        in_stub: false,
        conditional_depth: 0,
        cache_tick: 0,
        entry_caches: Vec::new(),
        join_caches: Vec::new(),
        start,
        loop_heads,
        pc: start,
        uses: count_uses.then(Vec::new),
        planned,
        keep_flushed_at_heads,
        head_assumption_broken: false,
        flush,
        touches_float,
        flushes: 0,
        fallbacks: 0,
        slow: Vec::new(),
        memory_words: 0,
        memory_accesses: 0,
        main_words: 0,
    };
    emitter.prologue();
    emitter.float_mode_at_entry();
    let limit = block_limit(start, &emitter.loop_heads);
    let mut count = 0usize;
    let mut ended = false;
    while count < limit {
        let pc = start.wrapping_add(4 * count as u32);
        if count > 0 && (pc ^ start) >> PAGE_SHIFT != 0 {
            break;
        }
        let Some(word) = fetch(pc) else { break };
        let Some(decoded) = decode(word) else { break };
        // A loop head: a branch back from later in the block jumps here (bound with nothing
        // assumed about host registers, `Assembler::bind`)
        emitter.pc = pc;
        if let Some(at) = emitter.loop_heads.iter().position(|head| head.head == pc) {
            // At a loop head the cache holds the loop's bound registers only, loaded from
            // the state on the way in; every branch back puts them in place again
            emitter.flush_cache();
            emitter.cache.clear();
            if emitter.keep_flushed_at_heads {
                emitter.loop_heads[at].flushed = emitter.flushed_vrs;
                emitter.loop_heads[at].flush_ready = emitter.vscr_flush_ready;
            } else {
                emitter.vscr_flush_ready = false;
                emitter.flushed_vrs.forget_all();
            }
            for (host, register, written) in emitter.loop_heads[at].bound.clone() {
                emitter.emit(cache_load(host, register));
                emitter.cache_tick += 1;
                emitter.cache.push(Cached {
                    host,
                    guest: register,
                    dirty: written,
                    used: emitter.cache_tick,
                });
            }
            let label = emitter.asm.label();
            emitter.asm.bind(label);
            emitter.loop_heads[at].label = Some(label);
        }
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
            // A fallback that fell through (a branch not taken); the pc is written where the
            // block leaves for the run loop (`finish_block`)
            emitter.end = Some(BlockEnd::Jump(pc.wrapping_add(4)));
            ended = true;
            break;
        }
    }
    let nothing = |emitter: &Emitter| Pass {
        translation: None,
        uses: None,
        flushes: emitter.flushes,
        fallbacks: emitter.fallbacks,
    };
    if count == 0 {
        return nothing(&emitter);
    }
    if !ended {
        emitter.end = Some(BlockEnd::Jump(start.wrapping_add(4 * count as u32)));
    }
    // Every way the loop above ends sets the block's end: one missing is a translator bug, and
    // the block is left to the interpreter rather than given a made-up successor
    let Some(end) = emitter.end else {
        debug_assert!(false, "block at {start:08X} ended without a terminator");
        eprintln!("warning: jit: block at {start:08X} ended without a terminator (translator bug): left to the interpreter");
        return nothing(&emitter);
    };
    emitter.finish_block(count, end);
    let (main_words, memory_words, memory_accesses) = (
        emitter.main_words,
        emitter.memory_words,
        emitter.memory_accesses,
    );
    let fault_sites = emitter
        .fault_sites
        .iter()
        .map(|&(access, resume)| {
            (
                access,
                emitter.asm.position(resume).expect("slow path bound"),
            )
        })
        .collect();
    let far_jumps = std::mem::take(&mut emitter.far_jumps);
    let pending_links = std::mem::take(&mut emitter.pending_links);
    let cold_start = emitter.cold_start;
    let uses = emitter.uses.take();
    let (flushes, fallbacks) = (emitter.flushes, emitter.fallbacks);
    if emitter.head_assumption_broken {
        return Pass {
            translation: None,
            uses,
            flushes,
            fallbacks,
        };
    }
    let (code, branches) = emitter.asm.finish_with_branches();
    let translation = Translation {
        far_jumps,
        pending_links,
        cold_start,
        branches,
        fault_sites,
        code,
        instructions: count,
        main_words,
        memory_words,
        memory_accesses,
    };
    Pass {
        translation: Some(translation),
        uses,
        flushes,
        fallbacks,
    }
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
        self.emit(arm64::stp(GPR1, GPR31, 80));
        for (index, &(a, b)) in SAVED_VECTOR_PAIRS.iter().enumerate() {
            self.emit(arm64::stp_double(
                a,
                b,
                GENERAL_SAVE_BYTES + 16 * index as i32,
            ));
        }
        self.emit(arm64::mov(STATE, 0));
        self.emit(arm64::mov(CONTEXT, 1));
        if self.counter_in_register() {
            self.emit(arm64::ldr_x(RETIRED, STATE, retired()));
            self.emit(arm64::ldr_x(LIMIT, CONTEXT, CONTEXT_LIMIT));
        } else {
            self.emit(arm64::ldr_x(PAGES, CONTEXT, CONTEXT_PAGES));
            self.emit(arm64::ldr_x(PHYSICAL, CONTEXT, CONTEXT_PHYSICAL));
        }
        if self.fastmem {
            // No code-page table with fastmem (writes to code fault): x23 holds the lookup
            // hash's multiplier instead (`lookup_next`)
            self.emit(arm64::ldr_x(MULTIPLIER, CONTEXT, CONTEXT_LOOKUP_MULTIPLIER));
        } else {
            self.emit(arm64::ldr_x(CODE_PAGES, CONTEXT, CONTEXT_CODE_PAGES));
        }
        self.emit(arm64::ldr_x(LOOKUP, CONTEXT, CONTEXT_LOOKUP));
        self.emit(arm64::ldr_x(SPARE, CONTEXT, CONTEXT_FASTMEM));
        self.reload_cached_gprs();
        // Chained blocks enter past exactly this many instructions: checked in release too
        assert_eq!(self.asm.code.len(), PROLOGUE_INSTRUCTIONS);
        // Code-use journal: every entry, chained or not, clears the block's byte (scratch
        // CALL is free here: nothing is live at a block's entry)
        if self.helpers.usage_mark != 0 {
            self.asm.load_constant(true, CALL, self.helpers.usage_mark);
            self.emit(arm64::strb(arm64::ZR, CALL, 0));
        }
    }

    /// At the block's entry (chained ones too): FPCR.FZ as the block needs it (`Flush`)
    fn float_mode_at_entry(&mut self) {
        match self.flush {
            Flush::Hardware => self.emit_flush_to_zero_from_vscr(),
            Flush::Software if self.touches_float => self.emit_clear_flush_to_zero(),
            Flush::Software => {}
        }
    }

    /// FPCR.FZ cleared if set (a block flushing by hardware ran before; Rust code and scalar
    /// float must not flush). Clobbers CALL (free at a block's entry, before and after a
    /// helper call)
    fn emit_clear_flush_to_zero(&mut self) {
        self.emit_write_flush_to_zero(false);
    }

    /// FPCR.FZ = VSCR[NJ] (`Flush::Hardware`). Clobbers CALL
    fn emit_flush_to_zero_from_vscr(&mut self) {
        use host::{CALL, STATE};
        self.emit(arm64::ldr_w(CALL, STATE, vector::vscr()));
        // Non-Java mode: over the clearing write and its branch, to the setting one
        let to_set = 1 + WRITE_FLUSH_TO_ZERO_INSTRUCTIONS + 1;
        self.emit(arm64::test_bit_branch(
            true,
            CALL,
            vector::VSCR_NON_JAVA_BIT,
            to_set as i32,
        ));
        self.emit_write_flush_to_zero(false);
        // Over the setting write
        self.emit(arm64::b(WRITE_FLUSH_TO_ZERO_INSTRUCTIONS as i32 + 1));
        self.emit_write_flush_to_zero(true);
    }

    /// FPCR.FZ = `set`, written only when it differs: reading FPCR costs nothing, writing it
    /// ~30 ns on the phone (even the same value). `WRITE_FLUSH_TO_ZERO_INSTRUCTIONS` long.
    /// Clobbers CALL
    fn emit_write_flush_to_zero(&mut self, set: bool) {
        use host::CALL;
        const BIT: u32 = arm64::FPCR_FLUSH_TO_ZERO_BIT;
        let start = self.asm.code.len();
        self.emit(arm64::mrs_fpcr(CALL));
        // Already as asked: past the change and the write
        self.emit(arm64::test_bit_branch(set, CALL, BIT, 3));
        let changed = if set {
            arm64::logic_imm(true, arm64::Logic::Orr, CALL, CALL, 1 << BIT)
        } else {
            arm64::logic_imm(true, arm64::Logic::And, CALL, CALL, !(1 << BIT))
        };
        self.emit(changed.expect("one bit, set or clear, is a bitmask immediate"));
        self.emit(arm64::msr_fpcr(CALL));
        debug_assert_eq!(
            self.asm.code.len() - start,
            WRITE_FLUSH_TO_ZERO_INSTRUCTIONS
        );
    }

    /// Adds the block's instructions to the retired count and returns 0; then the shared
    /// epilogue and exits, then the slow paths.
    fn finish_block(&mut self, count: usize, end: BlockEnd) {
        use host::*;
        // Every way out of the block from here: the state holds every register
        self.flush_cache();
        self.main_words = self.asm.code.len();
        let retired_now = self.add_retired(count);
        // Chaining: below the limit and the next block in the lookup cache → jump into it past
        // its prologue (changed code sets the limit to 0 with `stop_chaining`)
        let done = self.return_zero;
        self.compare_limit(retired_now);
        // Jumps, static branches and unconditional indirect branches write the guest pc only
        // where they leave for the run loop (`jump_out`): a block chained to needs none
        // (helpers and fault paths get the pc they need as an argument). The store of the pc
        // at every block end was ~5 % of guest code time
        let jump_out = match end {
            BlockEnd::Indirect | BlockEnd::Jump(_) | BlockEnd::StaticBranch { .. } => {
                self.asm.label()
            }
            BlockEnd::Branch { .. } => done,
        };
        self.asm.b_cond_to(cond::HS, jump_out);
        // Static targets already translated: straight into them
        match end {
            BlockEnd::Indirect => {
                self.lookup_next_reg(jump_out);
                self.asm.bind(jump_out);
                self.emit(arm64::str_w(C, STATE, self::pc()));
                self.asm.b_to(done);
            }
            BlockEnd::Jump(target) => {
                self.jump_to_block(target);
                self.set_pc(target);
                self.lookup_next(done);
                self.asm.bind(jump_out);
                self.set_pc(target);
                self.asm.b_to(done);
            }
            BlockEnd::StaticBranch {
                taken,
                not_taken,
                taken_nonzero,
            } => {
                let taken_way = self.asm.label();
                self.asm.compare_zero_to(C, false, taken_nonzero, taken_way);
                match (self.linked)(not_taken) {
                    Some(entry) => self.jump_to_entry(entry),
                    None => {
                        self.jump_to_block(not_taken);
                        self.set_pc(not_taken);
                        self.lookup_next(done);
                    }
                }
                self.asm.bind(taken_way);
                match (self.linked)(taken) {
                    Some(entry) => self.jump_to_entry(entry),
                    // Looked up below
                    None => {
                        self.jump_to_block(taken);
                        self.set_pc(taken);
                    }
                }
                self.lookup_next(done);
                self.asm.bind(jump_out);
                let taken_way = self.asm.label();
                self.asm.compare_zero_to(C, false, taken_nonzero, taken_way);
                self.set_pc(not_taken);
                self.asm.b_to(done);
                self.asm.bind(taken_way);
                self.set_pc(taken);
                self.asm.b_to(done);
            }
            BlockEnd::Branch { taken, not_taken } => {
                let targets = (taken, not_taken);
                let (taken, not_taken) = (taken.and_then(self.linked), (self.linked)(not_taken));
                if taken.is_none() && not_taken.is_none() && LATE_LINKS.with(|on| *on) {
                    // Neither target translated yet: a link site for each, falling through
                    // to the lookup (the pc is in the state already). The shared cache links
                    // every target this way, to unlink it again when the target's part of
                    // the code memory is dropped (`shared`)
                    let (taken, not_taken) = targets;
                    let other = self.asm.label();
                    self.asm.compare_zero_to(C, false, false, other);
                    if let Some(taken) = taken {
                        self.jump_to_block(taken);
                    }
                    self.lookup_next(done);
                    self.asm.bind(other);
                    self.jump_to_block(not_taken);
                } else if taken.is_some() || not_taken.is_some() {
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
                self.lookup_next(done);
            }
        }
        self.asm.bind(done);
        self.emit(arm64::movz(true, 0, 0, 0));
        self.asm.bind(self.epilogue);
        // Back to Rust: FPCR.FZ clear (set by this block or one chained before it)
        self.emit_clear_flush_to_zero();
        if self.counter_in_register() {
            self.emit(arm64::str_x(RETIRED, STATE, retired()));
        }
        for (index, &(a, b)) in SAVED_VECTOR_PAIRS.iter().enumerate() {
            self.emit(arm64::ldp_double(
                a,
                b,
                GENERAL_SAVE_BYTES + 16 * index as i32,
            ));
        }
        self.emit(arm64::ldp(GPR1, GPR31, 80));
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
        self.in_stub = true;
        self.cold_start = self.asm.code.len();
        for slow in std::mem::take(&mut self.slow) {
            self.slow_path(slow);
        }
    }

    /// The next block through the lookup cache by the state's pc, or to `miss`.
    fn lookup_next(&mut self, miss: Label) {
        use host::*;
        self.emit(arm64::ldr_w(C, STATE, pc()));
        self.lookup_next_reg(miss);
    }

    /// The next block through the lookup cache by the zero-extended 32-bit guest PC in `C`,
    /// or to `miss`.
    fn lookup_next_reg(&mut self, miss: Label) {
        use host::*;
        // The slot as `Jit::lookup_slot` computes it: ((pc >> 2) * multiplier) >> (32 - bits)
        let multiplier = if self.fastmem {
            MULTIPLIER
        } else {
            self.asm
                .load_constant(false, D, u64::from(LOOKUP_MULTIPLIER));
            D
        };
        self.emit(arm64::lsr(false, VALUE, C, 2));
        self.emit(arm64::mul(false, VALUE, VALUE, multiplier));
        self.emit(arm64::lsr(false, VALUE, VALUE, 32 - LOOKUP_BITS));
        self.emit(arm64::add_reg(true, VALUE, LOOKUP, VALUE, 4));
        // The slot's guest pc and entry in one load
        self.emit(arm64::ldp_from(D, E, VALUE, 0));
        self.emit(arm64::cmp_reg(true, D, C));
        self.asm.b_cond_to(cond::NE, miss);
        self.emit(arm64::add_imm(true, E, E, PROLOGUE_BYTES));
        self.emit(arm64::br(E));
    }

    /// Into the translated block at `target` if there is one; else a B to the next
    /// instruction (the way through the lookup) that `Jit` points at `target`'s block once
    /// that is translated (`Translation::pending_links`). A block translated before its
    /// target went through the lookup on every pass otherwise
    fn jump_to_block(&mut self, target: u32) {
        if let Some(entry) = (self.linked)(target) {
            self.jump_to_entry(entry);
        } else if LATE_LINKS.with(|on| *on) {
            self.pending_links.push((self.asm.code.len(), target));
            self.emit(arm64::b(1));
        }
    }

    /// Into a translated block's code past its prologue, for good: only for a JIT that drops
    /// blocks all together with the code memory (`Jit::flush`). The shared cache drops parts
    /// of it and links through `pending_links` alone (its `linked` answers none).
    /// A single B, patched when the block is installed (the code arena is 64 MiB, within
    /// B's ±128 MiB): it was a 64-bit constant (four moves) and BR on every chained jump
    fn jump_to_entry(&mut self, entry: u64) {
        let at = self.asm.code.len();
        self.emit(arm64::b(0));
        self.far_jumps.push((at, entry + u64::from(PROLOGUE_BYTES)));
    }

    // Small building blocks

    fn pool_for(&self, class: RegClass) -> &'static [Reg] {
        match class {
            RegClass::Gp => cache_registers(self.fastmem),
            RegClass::Fpr => &FPR_CACHE_REGISTERS,
            RegClass::Vr => &VR_CACHE_REGISTERS,
        }
    }

    /// The host register holding guest `register` in the cache, marked used
    fn cached(&mut self, register: usize, written: bool) -> Option<Reg> {
        self.note_use(register, written);
        self.cache_tick += 1;
        let tick = self.cache_tick;
        self.cache
            .iter_mut()
            .find(|c| c.guest == register)
            .map(|c| {
                c.used = tick;
                c.host
            })
    }

    fn load_gpr(&mut self, d: Reg, register: usize) {
        if let Some(cached) = cached_gpr(register).or_else(|| self.cached(register, false)) {
            if d != cached {
                self.emit(arm64::mov(d, cached));
            }
        } else {
            // Not cached on a read: a load may sit on one way of a branch only (the cache
            // must look the same at every join)
            self.emit(arm64::ldr_x(d, host::STATE, gpr(register)));
        }
    }

    /// The low word of a GPR (little-endian host: the first four bytes).
    fn load_gpr_word(&mut self, d: Reg, register: usize) {
        if let Some(cached) = cached_gpr(register).or_else(|| self.cached(register, false)) {
            self.emit(arm64::logic_reg(false, Logic::Orr, false, d, ZR, cached));
        } else {
            self.emit(arm64::ldr_w(d, host::STATE, gpr(register)));
        }
    }

    fn store_gpr(&mut self, s: Reg, register: usize) {
        if let Some(cached) = cached_gpr(register) {
            // r1 and r31 stay current in the state (chained blocks and helpers rely on it)
            self.emit(arm64::str_x(s, host::STATE, gpr(register)));
            if cached != s {
                self.emit(arm64::mov(cached, s));
            }
            return;
        }
        if !self.caching() {
            self.emit(arm64::str_x(s, host::STATE, gpr(register)));
            return;
        }
        let host = self.cached_for_write(register, false);
        if host != s {
            self.emit(arm64::mov(host, s));
        }
    }

    /// Whether guest GPRs are held in cache registers here (not in stubs, which run with the
    /// fast path's cache written back)
    fn caching(&self) -> bool {
        !self.in_stub && CACHE_GPRS.with(|on| *on)
    }

    /// Whether guest FPRs and VRs are held in cache registers here (always, but in stubs)
    pub(super) fn caching_vectors(&self) -> bool {
        !self.in_stub
    }

    /// The cache register of `guest` (a GPR, CR or CTR) for an instruction that writes it:
    /// taken now when it has none, and newer than the state from here on. `keep`: the
    /// instruction changes the value it has, so a register taken now is loaded first.
    fn cached_for_write(&mut self, guest: usize, keep: bool) -> Reg {
        let host = match self.cached(guest, true) {
            Some(host) => host,
            None => {
                let host = self.allocate_cached(guest, true);
                if keep {
                    self.emit(cache_load(host, guest));
                }
                host
            }
        };
        if let Some(c) = self.cache.iter_mut().find(|c| c.guest == guest) {
            c.dirty = true;
        }
        host
    }

    /// A guest GPR as an operand: the host register holding it (r1, r31, a cached one), else
    /// loaded into `scratch`. The low word of it is the W form of the same register.
    fn src(&mut self, register: usize, scratch: Reg) -> Reg {
        match cached_gpr(register).or_else(|| self.cached(register, false)) {
            Some(host) => host,
            None => {
                self.emit(arm64::ldr_x(scratch, host::STATE, gpr(register)));
                scratch
            }
        }
    }

    /// Where an instruction writes guest GPR `register`: its cache register (taken now), or
    /// `scratch` where it is not cached (r1, r31, stubs, the cache off). `commit` after.
    /// Operands are taken first (`src`), so the least recently used register this may give
    /// back is never one of them.
    fn dst(&mut self, register: usize, scratch: Reg) -> Reg {
        if cached_gpr(register).is_some() || self.in_stub || !CACHE_GPRS.with(|on| *on) {
            return scratch;
        }
        match self.cached(register, true) {
            Some(host) => host,
            None => self.allocate_cached(register, true),
        }
    }

    /// The value written to `d` (from `dst`) is guest GPR `register` now
    fn commit(&mut self, d: Reg, register: usize) {
        if let Some(c) = self
            .cache
            .iter_mut()
            .find(|c| c.guest == register && c.host == d)
        {
            c.dirty = true;
            return;
        }
        self.store_gpr(d, register);
    }

    /// Guest scalar FPR `register` in its cache register (`d26..d31`, taken and loaded on
    /// the first read), else (in stubs) loaded into `scratch`. Taking a register on a read is
    /// fine on the main path, not between a local branch and its join (`begin_conditional`)
    pub(super) fn src_fpr(&mut self, register: usize, scratch: Reg) -> Reg {
        let guest = FPR_GUEST_BASE + register;
        if let Some(host) = self.cached(guest, false) {
            return host;
        }
        if self.caching_vectors() {
            let host = self.allocate_cached(guest, false);
            self.emit(arm64::ldr_d(host, host::STATE, fpr(register)));
            host
        } else {
            self.emit(arm64::ldr_d(scratch, host::STATE, fpr(register)));
            scratch
        }
    }

    pub(super) fn dst_fpr(&mut self, register: usize, scratch: Reg) -> Reg {
        if !self.caching_vectors() {
            return scratch;
        }
        let guest = FPR_GUEST_BASE + register;
        match self.cached(guest, true) {
            Some(host) => host,
            None => self.allocate_cached(guest, true),
        }
    }

    pub(super) fn commit_fpr(&mut self, d: Reg, register: usize) {
        let guest = FPR_GUEST_BASE + register;
        if let Some(c) = self
            .cache
            .iter_mut()
            .find(|c| c.guest == guest && c.host == d)
        {
            c.dirty = true;
            return;
        }
        self.emit(arm64::str_d(d, host::STATE, fpr(register)));
    }

    pub(super) fn move_fpr(&mut self, dst: Reg, src: Reg) {
        if dst != src {
            self.emit(arm64::simd3(arm64::simd::ORR, 0, dst, src, src));
        }
    }

    /// Guest VMX128 VR `register` in its cache register (`v16..v25`, taken and loaded on
    /// the first read), else (in stubs) loaded into `scratch`. Taking a register on a read is
    /// fine on the main path, not between a local branch and its join (`begin_conditional`)
    pub(super) fn src_vr(&mut self, register: usize, scratch: Reg) -> Reg {
        let guest = VR_GUEST_BASE + register;
        if let Some(host) = self.cached(guest, false) {
            return host;
        }
        if self.caching_vectors() {
            let host = self.allocate_cached(guest, false);
            self.emit(arm64::ldr_q(host, host::STATE, vr(register)));
            host
        } else {
            self.emit(arm64::ldr_q(scratch, host::STATE, vr(register)));
            scratch
        }
    }

    pub(super) fn dst_vr(&mut self, register: usize, scratch: Reg) -> Reg {
        if !self.caching_vectors() {
            return scratch;
        }
        let guest = VR_GUEST_BASE + register;
        match self.cached(guest, true) {
            Some(host) => host,
            None => self.allocate_cached(guest, true),
        }
    }

    pub(super) fn commit_vr(&mut self, d: Reg, register: usize) {
        self.flushed_vrs.forget(register);
        let guest = VR_GUEST_BASE + register;
        if let Some(c) = self
            .cache
            .iter_mut()
            .find(|c| c.guest == guest && c.host == d)
        {
            c.dirty = true;
            return;
        }
        self.emit(arm64::str_q(d, host::STATE, vr(register)));
    }

    pub(super) fn move_vr(&mut self, dst: Reg, src: Reg) {
        if dst != src {
            self.emit(arm64::simd3(arm64::simd::ORR, 0, dst, src, src));
        }
    }

    /// A cache register in `register`'s class: a free one, else the least recently used entry
    /// of that class written back.
    fn allocate_cached(&mut self, register: usize, written: bool) -> Reg {
        // Taken on one way of a branch only, the register (and the one it evicts) would
        // differ between the ways into the join
        debug_assert_eq!(
            self.conditional_depth, 0,
            "cache register for guest {register} taken on a conditional path"
        );
        self.note_use(register, written);
        let class = guest_class(register);
        self.cache_tick += 1;
        let tick = self.cache_tick;
        let free = self.pool_for(class).iter().copied().find(|&host| {
            !self
                .cache
                .iter()
                .any(|c| guest_class(c.guest) == class && c.host == host)
        });
        let host = match free {
            Some(host) => host,
            None => {
                let (planned, heads, pc) = (&self.planned, &self.loop_heads, self.pc);
                let (at, victim) = self
                    .cache
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|(_, c)| guest_class(c.guest) == class)
                    .max_by_key(|(_, c)| {
                        // Unplanned (no first pass): by age alone
                        let ahead = if planned.is_empty() {
                            0
                        } else {
                            next_use(planned, heads, c.guest, pc).map_or(u64::MAX, u64::from)
                        };
                        (ahead, std::cmp::Reverse(c.used))
                    })
                    .expect("full register class cache");
                if victim.dirty {
                    self.emit(cache_store(victim.host, victim.guest));
                }
                self.cache.remove(at);
                victim.host
            }
        };
        self.cache.push(Cached {
            host,
            guest: register,
            dirty: false,
            used: tick,
        });
        host
    }

    /// A label for the end of main-path code that only some executions run (skipped by a
    /// local branch to it): until `end_conditional` binds it, no cache register may be taken
    pub(super) fn begin_conditional(&mut self) -> Label {
        self.conditional_depth += 1;
        self.asm.label()
    }

    /// Binds the label of `begin_conditional`: both ways in meet here
    pub(super) fn end_conditional(&mut self, label: Label) {
        self.conditional_depth -= 1;
        self.asm.bind(label);
    }

    /// First pass over a block with loops: counts a use of `register` (`LoopHead::bound`)
    fn note_use(&mut self, register: usize, written: bool) {
        if !self.in_stub {
            let pc = self.pc;
            if let Some(uses) = &mut self.uses {
                uses.push((pc, register, written));
            }
        }
    }

    /// A branch back to a loop head: the cache as the head has it (`LoopHead::bound`). What
    /// is cached elsewhere and dirty is written back first, then the bound registers not in
    /// place are loaded; the emitter's own cache marks stay (the code goes on after the
    /// branch with them)
    fn emit_cache_for_head(&mut self, bound: &[(Reg, usize, bool)]) {
        let in_place = |c: &Cached| {
            bound.iter().any(|&(h, g, _)| {
                guest_class(g) == guest_class(c.guest) && h == c.host && g == c.guest
            })
        };
        for c in self.cache.clone() {
            if c.dirty && !in_place(&c) {
                self.emit(cache_store(c.host, c.guest));
            }
        }
        for &(host, guest, _) in bound {
            if !self.cache.iter().any(|c| {
                guest_class(c.guest) == guest_class(guest) && c.host == host && c.guest == guest
            }) {
                self.emit(cache_load(host, guest));
            }
        }
    }

    /// Writes the dirty cached registers to the state (they stay cached, now clean)
    fn flush_cache(&mut self) {
        for c in self.cache.iter_mut().filter(|c| c.dirty) {
            c.dirty = false;
            self.asm.emit(cache_store(c.host, c.guest));
        }
    }

    /// The stores `flush_cache` makes, on one way only (the cache's own marks unchanged)
    fn emit_cache_stores(&mut self, cache: &[Cached]) {
        for c in cache.iter().filter(|c| c.dirty) {
            self.emit(cache_store(c.host, c.guest));
        }
    }

    /// A slow path's entry label, with the cache as it is when the fast path may branch there
    fn slow_entry(&mut self) -> Label {
        let label = self.asm.label();
        self.entry_caches.push((label, self.cache.clone()));
        label
    }

    /// Binds a slow path's join, noting the cache and VSCR flush state there
    fn bind_join(&mut self, join: Label) {
        self.asm.bind(join);
        self.join_caches
            .push((join, self.cache.clone(), self.vscr_flush_ready));
    }

    /// In a stub: reloads what the fast path expects at `join` after a `BLR` helper call: the
    /// VSCR flush constants, then the cached registers and the registers it knew (`known`).
    /// The constants first: they are made in the scratch registers A and B, which may be among
    /// the known ones (a guest register loaded for an address). Made last, they once left
    /// FLT_MIN's bits (0x00800000) where the next store took its base register from.
    fn reload_for_join(&mut self, join: Label, known: &[arm64::Known]) {
        let (cache, flush_ready) = self
            .join_caches
            .iter()
            .find(|(label, _, _)| *label == join)
            .map(|(_, cache, ready)| (cache.clone(), *ready))
            .unwrap_or_default();
        if flush_ready {
            self.emit_flush_constants();
        }
        for c in cache {
            self.emit(cache_load(c.host, c.guest));
        }
        for held in known {
            self.emit(held.reload(host::STATE));
        }
    }

    /// In a stub: writes back what the fast path had dirty at `entry`
    fn flush_for_entry(&mut self, entry: Label) {
        let cache = self
            .entry_caches
            .iter()
            .find(|(label, _)| *label == entry)
            .map(|(_, cache)| cache.clone())
            .unwrap_or_default();
        self.emit_cache_stores(&cache);
    }

    fn reload_cached_gprs(&mut self) {
        self.emit(arm64::ldr_x(host::GPR1, host::STATE, gpr(1)));
        self.emit(arm64::ldr_x(host::GPR31, host::STATE, gpr(31)));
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
        // Helpers read and add to the retired count in the state, and may lower the limit
        // (`stop_chaining`): the registers go there before and come back after
        if self.counter_in_register() {
            self.emit(arm64::str_x(host::RETIRED, host::STATE, retired()));
        }
        // Rust runs with FPCR.FZ clear (a block flushing by hardware sets it again after)
        self.emit_clear_flush_to_zero();
        self.emit(arm64::mov(0, host::CONTEXT));
        self.asm.load_constant(true, host::CALL, helper);
        self.emit(arm64::blr(host::CALL));
        if self.flush == Flush::Hardware {
            self.emit_flush_to_zero_from_vscr();
        }
        // Fallback handlers may write either GPR. Read/write helpers also use this path;
        // reloading preserves their x0/x1 results and gives every resume the same invariant.
        self.reload_cached_gprs();
        if self.counter_in_register() {
            self.emit(arm64::ldr_x(host::RETIRED, host::STATE, retired()));
            self.emit(arm64::ldr_x(host::LIMIT, host::CONTEXT, CONTEXT_LIMIT));
        }
    }

    /// The retired count and the limit live in `host::RETIRED` / `host::LIMIT` (fastmem
    /// blocks: the page-table registers are free there). A block end was a load, add and store
    /// of the count and a load of the limit; now an add and a compare
    fn counter_in_register(&self) -> bool {
        self.fastmem && COUNTER_IN_REGISTER.with(|on| *on)
    }

    /// Adds `count` to the retired count; the register holding the new count
    fn add_retired(&mut self, count: usize) -> Reg {
        use host::*;
        if self.counter_in_register() {
            self.add_constant(true, RETIRED, RETIRED, count as i64);
            RETIRED
        } else {
            self.emit(arm64::ldr_x(A, STATE, retired()));
            self.add_constant(true, A, A, count as i64);
            self.emit(arm64::str_x(A, STATE, retired()));
            A
        }
    }

    /// Compares `count` with the limit (HS: reached)
    fn compare_limit(&mut self, count: Reg) {
        use host::*;
        if self.counter_in_register() {
            self.emit(arm64::cmp_reg(true, count, LIMIT));
        } else {
            self.emit(arm64::ldr_x(B, CONTEXT, CONTEXT_LIMIT));
            self.emit(arm64::cmp_reg(true, count, B));
        }
    }

    /// Writes CR field `field` from the 4-bit value in `value` (clobbers D).
    fn set_cr_field(&mut self, field: u32, value: Reg) {
        use host::*;
        if !self.caching() {
            self.emit(arm64::ldr_w(D, STATE, cr()));
            self.emit(arm64::bfi(false, D, value, (7 - field) * 4, 4));
            self.emit(arm64::str_w(D, STATE, cr()));
            return;
        }
        let r = self.cached_for_write(CR_GUEST, true);
        self.emit(arm64::bfi(false, r, value, (7 - field) * 4, 4));
    }

    /// CR into `d` (from its cache register when it has one)
    fn load_cr(&mut self, d: Reg) {
        match self.cached(CR_GUEST, false) {
            Some(r) => self.emit(arm64::logic_reg(false, Logic::Orr, false, d, ZR, r)),
            None => self.emit(arm64::ldr_w(d, host::STATE, cr())),
        }
    }

    /// Before code that writes CR in the state itself: a cached CR written back and dropped
    fn spill_cr(&mut self) {
        if let Some(at) = self.cache.iter().position(|c| c.guest == CR_GUEST) {
            let c = self.cache.remove(at);
            if c.dirty {
                self.emit(cache_store(c.host, c.guest));
            }
        }
    }

    /// CTR into `d` (from its cache register when it has one)
    fn load_ctr(&mut self, d: Reg) {
        match self.cached(CTR_GUEST, false) {
            Some(r) => {
                if d != r {
                    self.emit(arm64::mov(d, r));
                }
            }
            None => self.emit(arm64::ldr_x(d, host::STATE, ctr())),
        }
    }

    /// CTR = `s`
    fn store_ctr(&mut self, s: Reg) {
        if !self.caching() {
            self.emit(arm64::str_x(s, host::STATE, ctr()));
            return;
        }
        let r = self.cached_for_write(CTR_GUEST, false);
        if r != s {
            self.emit(arm64::mov(r, s));
        }
    }

    /// Counts CTR down by one; the new value is in the register returned (CTR's cache
    /// register, else `scratch`)
    fn decrement_ctr(&mut self, scratch: Reg) -> Reg {
        if !self.caching() {
            self.emit(arm64::ldr_x(scratch, host::STATE, ctr()));
            self.emit(arm64::sub_imm(true, scratch, scratch, 1));
            self.emit(arm64::str_x(scratch, host::STATE, ctr()));
            return scratch;
        }
        let r = self.cached_for_write(CTR_GUEST, true);
        self.emit(arm64::sub_imm(true, r, r, 1));
        r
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
    fn compare_operand(&mut self, wide: bool, mnemonic: &str, word: u32, a: Reg) {
        use host::*;
        let immediate = match mnemonic {
            "cmpi" => Some(simm16(word) as i64),
            "cmpli" => Some(uimm16(word) as i64),
            _ => None,
        };
        match immediate {
            Some(value) if (0..4096).contains(&value) => {
                self.emit(arm64::cmp_imm(wide, a, value as u32))
            }
            Some(value) if (-4095..0).contains(&value) => {
                self.emit(arm64::cmn_imm(wide, a, (-value) as u32))
            }
            Some(value) => {
                let bits = if wide {
                    value as u64
                } else {
                    value as u32 as u64
                };
                self.asm.load_constant(wide, B, bits);
                self.emit(arm64::cmp_reg(wide, a, B));
            }
            None => {
                // The W form compares the low words
                let b = self.src(rb(word), B);
                self.emit(arm64::cmp_reg(wide, a, b));
            }
        }
    }

    /// CR0 of a record form from the result in `value` (32-bit mode: its low word, signed).
    fn record(&mut self, value: Reg) {
        self.emit(arm64::cmp_imm(false, value, 0));
        self.compare_field(0, true);
    }

    /// PowerPC isync discards prefetched instructions (IBM PowerPC isync reference).
    /// Keep the normal path in generated code when the current epoch still matches. A stale
    /// block must resume at the next guest PC through the dispatcher, bypassing every link.
    fn instruction_sync_guard(&mut self, pc: u32, index: usize) {
        use host::*;
        let entry = self.slow_entry();
        self.emit(arm64::ldp_from(
            A,
            B,
            CONTEXT,
            CONTEXT_CODE_EPOCH_COUNTER as i32,
        ));
        self.asm.compare_zero_to(A, true, false, entry);
        self.emit(arm64::ldar(true, A, A));
        self.emit(arm64::cmp_reg(true, A, B));
        self.asm.b_cond_to(cond::NE, entry);
        self.slow.push(Slow::Refetch {
            entry,
            next: pc.wrapping_add(4),
            retired: index + 1,
        });
    }

    // Instructions

    /// Emits one instruction; true when it ended the block (a native branch).
    fn instruction(&mut self, decoded: &Decoded, word: u32, pc: u32, index: usize) -> bool {
        use host::*;
        // Traced instructions note their registers in the handler call (`super::trace`)
        if super::trace::traced(pc) {
            self.fallback(decoded, word, pc, index);
            if decoded.mnemonic == "isync" {
                self.instruction_sync_guard(pc, index);
            }
            return false;
        }
        let rc = bit31(word);
        let oe = bit21(word);
        match decoded.mnemonic {
            // Storage barriers (sync, lwsync, eieio) order this thread's accesses as other
            // host threads see them (guest threads run on several, `System::run_parallel`).
            // isync too: after a branch on a loaded value it is PowerPC's acquire idiom (later
            // loads wait for the flag), which ARM gives only with a barrier
            "sync" | "eieio" => self.emit(arm64::DMB_ISH),
            "isync" => {
                self.emit(arm64::DMB_ISH);
                self.instruction_sync_guard(pc, index);
            }
            "addi" | "addis" => {
                let imm = if decoded.mnemonic == "addi" {
                    simm16(word)
                } else {
                    simm16(word) << 16
                };
                if ra(word) == 0 {
                    let d = self.dst(rt(word), A);
                    self.asm.load_constant(true, d, imm as u64);
                    self.commit(d, rt(word));
                } else {
                    let s = self.src(ra(word), A);
                    let d = self.dst(rt(word), A);
                    self.add_constant(true, d, s, imm);
                    self.commit(d, rt(word));
                }
            }
            "ori" | "oris" | "xori" | "xoris" | "andi." | "andis." => {
                let shifted = matches!(decoded.mnemonic, "oris" | "xoris" | "andis.");
                let imm = uimm16(word) << if shifted { 16 } else { 0 };
                let op = match decoded.mnemonic {
                    "ori" | "oris" => Logic::Orr,
                    "xori" | "xoris" => Logic::Eor,
                    _ => Logic::And,
                };
                let s = self.src(rt(word), A);
                let d = self.dst(ra(word), A);
                match arm64::logic_imm(true, op, d, s, imm) {
                    Some(instruction) => self.emit(instruction),
                    None => {
                        self.asm.load_constant(true, B, imm);
                        self.emit(arm64::logic_reg(true, op, false, d, s, B));
                    }
                }
                self.commit(d, ra(word));
                if matches!(op, Logic::And) {
                    self.record(d);
                }
            }
            // The yield hint counted here: one more in the thread's state, and the limit the
            // block ends compare with lowered by its cost, so the run ends when the quantum
            // is used up as if each hint had been reported (titles spin on millions a second;
            // leaving the code for each was most of the host time of Forza Horizon 2's main
            // thread)
            "or" if word == YIELD_HINT && self.count_yield_hints => {
                self.emit(arm64::ldr_x(A, STATE, yield_hints()));
                self.emit(arm64::add_imm(true, A, A, 1));
                self.emit(arm64::str_x(A, STATE, yield_hints()));
                self.emit(arm64::ldr_x(A, CONTEXT, CONTEXT_LIMIT));
                self.emit(arm64::subs_imm(
                    true,
                    A,
                    A,
                    crate::state::YIELD_HINT_COST as u32,
                ));
                // Below zero: no limit left
                self.emit(arm64::csel(true, A, ZR, A, cond::LO));
                self.emit(arm64::str_x(A, CONTEXT, CONTEXT_LIMIT));
                if self.counter_in_register() {
                    self.emit(arm64::mov(LIMIT, A));
                }
            }
            // Otherwise it goes through the interpreter, which reports Exit::Yield
            "or" if word == YIELD_HINT => self.fallback(decoded, word, pc, index),
            "or" | "and" | "xor" | "nor" | "andc" | "orc" | "nand" | "eqv" => {
                let (op, invert) = match decoded.mnemonic {
                    "or" | "nor" => (Logic::Orr, false),
                    "orc" => (Logic::Orr, true),
                    "and" | "nand" => (Logic::And, false),
                    "andc" => (Logic::And, true),
                    _ => (Logic::Eor, false),
                };
                let a = self.src(rt(word), A);
                let b = self.src(rb(word), B);
                let d = self.dst(ra(word), A);
                self.emit(arm64::logic_reg(true, op, invert, d, a, b));
                if matches!(decoded.mnemonic, "nor" | "nand" | "eqv") {
                    self.emit(arm64::logic_reg(true, Logic::Orr, true, d, ZR, d));
                }
                self.commit(d, ra(word));
                if rc {
                    self.record(d);
                }
            }
            "extsb" | "extsh" | "extsw" => {
                let bits = match decoded.mnemonic {
                    "extsb" => 8,
                    "extsh" => 16,
                    _ => 32,
                };
                let s = self.src(rt(word), A);
                let d = self.dst(ra(word), A);
                self.emit(arm64::sign_extend(d, s, bits));
                self.commit(d, ra(word));
                if rc {
                    self.record(d);
                }
            }
            "add" | "subf" | "neg" if !oe => {
                let a = self.src(ra(word), A);
                let b = if decoded.mnemonic == "neg" {
                    ZR
                } else {
                    self.src(rb(word), B)
                };
                let d = self.dst(rt(word), A);
                match decoded.mnemonic {
                    "add" => self.emit(arm64::add_reg(true, d, a, b, 0)),
                    "subf" => self.emit(arm64::sub_reg(true, d, b, a)),
                    _ => self.emit(arm64::sub_reg(true, d, ZR, a)),
                }
                self.commit(d, rt(word));
                if rc {
                    self.record(d);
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
            "rlwinm" if mb5(word) <= me5(word) => {
                // A mask within the low word: the result is the low word rotated and masked,
                // zero-extended (what the replicated rotate below gives then): ROR W + AND W #mask
                let (mb, me, amount) = (mb5(word), me5(word), sh5(word));
                let mask = (((1u64 << (me - mb + 1)) - 1) << (31 - me)) as u32;
                let s = self.src(rt(word), A);
                let d = self.dst(ra(word), A);
                let rotated = if amount == 0 {
                    s
                } else {
                    self.emit(arm64::ror_w(d, s, 32 - amount));
                    d
                };
                match arm64::logic_imm(false, Logic::And, d, rotated, u64::from(mask)) {
                    Some(instruction) => self.emit(instruction),
                    // All 32 bits: the rotated word itself, zero-extended
                    None => self.emit(arm64::logic_reg(false, Logic::Orr, false, d, ZR, rotated)),
                }
                self.commit(d, ra(word));
                if rc {
                    self.record(d);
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
                let a = self.src(ra(word), A);
                self.compare_operand(true, decoded.mnemonic, word, a);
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
                let a = self.src(ra(word), A);
                self.compare_operand(false, decoded.mnemonic, word, a);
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
            "addic" | "addic." if (-4095..4096).contains(&simm16(word)) => {
                // 32-bit mode: CA is the carry out of the low words. RA + imm carries when
                // imm >= 0 and RA + imm >= 2^32 (CMN #imm), or imm = -k and RA >= k (the
                // carry of RA + 2^32 - k: CMP #k) — no constant to build (`addic. r,r,-1`
                // counts Fable II's hottest loop down)
                let imm = simm16(word);
                let a = self.src(ra(word), A);
                if imm >= 0 {
                    self.emit(arm64::cmn_imm(false, a, imm as u32));
                } else {
                    self.emit(arm64::cmp_imm(false, a, (-imm) as u32));
                }
                self.emit(arm64::cset(C, cond::HS));
                self.emit(arm64::strb(C, STATE, carry()));
                let d = self.dst(rt(word), A);
                self.add_constant(true, d, a, imm as i64);
                self.commit(d, rt(word));
                if decoded.mnemonic == "addic." {
                    self.record(d);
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
            "subfc" | "subfe" | "addze" | "addme" if !oe => {
                // 32-bit mode, as addic: CA is the carry out of the low words. subfc: RB - RA
                // (!RA + RB + 1); subfe: !RA + RB + CA; addze: RA + CA; addme: RA + CA - 1
                // (RA + all ones + CA). The host C flag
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
                } else if decoded.mnemonic.starts_with("addme") {
                    // MOVN leaves the flags: CA still in C
                    self.asm.load_constant(true, E, u64::MAX);
                    self.emit(arm64::adc(true, false, B, A, E));
                    self.emit(arm64::adc(false, true, C, A, E));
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
            // Cache hints and flushes: nothing to do, as in the interpreter
            // (`system::no_operation`)
            "dcbt" | "dcbtst" | "dcbst" | "dcbf" => {}
            "dcbz" | "dcbz128" => {
                let bytes = if decoded.mnemonic == "dcbz" { 32 } else { 128 };
                self.zero_block(decoded.handler, bytes, word, pc, index);
            }
            "lwarx" | "stwcx." | "ldarx" | "stdcx." if self.fast && lse() => {
                let store = decoded.mnemonic.ends_with("cx.");
                let bytes =
                    if decoded.mnemonic.starts_with("lw") || decoded.mnemonic.starts_with("stw") {
                        WORD_BYTES
                    } else {
                        DOUBLEWORD_BYTES
                    };
                self.reserved_access(decoded.handler, store, bytes, word, pc, index);
            }
            "twi" | "tdi" => {
                let wide = decoded.mnemonic == "tdi";
                self.trap_immediate(decoded.handler, wide, word, pc, index);
            }
            "rlwnm" => {
                // As rlwinm with the amount in RB's low five bits: the low word replicated in
                // both halves, rotated left (right by 64 - amount), masked
                self.load_gpr_word(A, rt(word));
                self.emit(arm64::bfi(true, A, A, 32, 32));
                self.load_gpr_word(B, rb(word));
                self.emit(arm64::ubfx(false, B, B, 0, WORD_ROTATE_BITS));
                self.emit(arm64::sub_reg(true, B, ZR, B));
                self.emit(arm64::rorv(A, A, B));
                self.asm
                    .load_constant(true, B, mask64(mb5(word) + 32, me5(word) + 32));
                self.emit(arm64::logic_reg(true, Logic::And, false, A, A, B));
                self.store_gpr(A, ra(word));
                if rc {
                    self.record(A);
                }
            }
            "mfcr" => {
                // CR into the GPR, zero-extended (prologues save it this way)
                self.load_cr(A);
                self.store_gpr(A, rt(word));
            }
            "mtcrf" | "mtocrf" => {
                // The selected fields from the GPR's low word, the others kept (epilogues)
                let fxm = field(word, 12, 8);
                let mask = (0..8)
                    .filter(|field| fxm & (0x80 >> field) != 0)
                    .fold(0u32, |mask, field| mask | (0xF000_0000 >> (field * 4)));
                if mask != 0 {
                    self.spill_cr();
                    self.emit(arm64::ldr_w(A, STATE, cr()));
                    self.load_gpr(B, rt(word));
                    self.asm.load_constant(false, C, mask as u64);
                    self.emit(arm64::logic_reg(false, Logic::And, true, A, A, C));
                    self.emit(arm64::logic_reg(false, Logic::And, false, B, B, C));
                    self.emit(arm64::logic_reg(false, Logic::Orr, false, A, A, B));
                    self.emit(arm64::str_w(A, STATE, cr()));
                }
            }
            "mfocrf" => {
                // The selected fields of CR, the others zero (the interpreter's choice)
                let fxm = field(word, 12, 8);
                let mask = (0..8)
                    .filter(|field| fxm & (0x80 >> field) != 0)
                    .fold(0u32, |mask, field| mask | (0xF000_0000 >> (field * 4)));
                self.load_cr(A);
                self.asm.load_constant(false, B, mask as u64);
                self.emit(arm64::logic_reg(false, Logic::And, false, A, A, B));
                self.store_gpr(A, rt(word));
            }
            "crand" | "cror" | "crxor" | "crnand" | "crnor" | "creqv" | "crandc" | "crorc" => {
                // CR bit i (IBM numbering) is bit 31 - i of the register
                let (target, a, b) = (field(word, 21, 5), field(word, 16, 5), field(word, 11, 5));
                self.spill_cr();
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
            // The most frequent interpreter fallbacks in Fable II (FREY_JIT_PROFILE: 57 M mtmsrd,
            // 29 M mfmsr, 31 M mftb, 31 M divdu, 27 M mulld in a run), natively: each fallback
            // cost a call into the interpreter (~100 ns)
            "mfmsr" => {
                let d = self.dst(rt(word), A);
                self.emit(arm64::ldr_x(d, STATE, offset_of!(ThreadState, msr) as u32));
                self.commit(d, rt(word));
            }
            // L = 1 (games around atomic sections): only EE and RI change (interpreter `mtmsrd`)
            "mtmsrd" if field(word, 16, 1) == 1 => {
                let value = self.src(rt(word), B);
                self.emit(arm64::ldr_x(A, STATE, offset_of!(ThreadState, msr) as u32));
                self.asm.load_constant(true, C, crate::state::msr::L1_MASK);
                self.emit(arm64::logic_reg(true, Logic::And, true, A, A, C));
                self.emit(arm64::logic_reg(true, Logic::And, false, C, value, C));
                self.emit(arm64::logic_reg(true, Logic::Orr, false, A, A, C));
                self.emit(arm64::str_x(A, STATE, offset_of!(ThreadState, msr) as u32));
            }
            "mftb" | "mfspr" if matches!(spr(word), SPR_TIME_BASE | SPR_TIME_BASE_UPPER) => {
                let d = self.dst(rt(word), A);
                self.emit(arm64::ldr_x(
                    d,
                    STATE,
                    offset_of!(ThreadState, time_base) as u32,
                ));
                if spr(word) == SPR_TIME_BASE_UPPER {
                    self.emit(arm64::lsr(true, d, d, 32));
                }
                self.commit(d, rt(word));
            }
            "mulld" | "divdu" if !oe && !rc => {
                let a = self.src(ra(word), A);
                let b = self.src(rb(word), B);
                let d = self.dst(rt(word), A);
                if decoded.mnemonic == "mulld" {
                    self.emit(arm64::mul(true, d, a, b));
                } else {
                    // A zero divisor gives 0 (the interpreter's choice; UDIV's too)
                    self.emit(arm64::udiv(true, d, a, b));
                }
                self.commit(d, rt(word));
            }
            "mfspr" if matches!(spr(word), SPR_LR | SPR_CTR) => {
                if spr(word) == SPR_LR {
                    self.emit(arm64::ldr_x(A, STATE, lr()));
                } else {
                    self.load_ctr(A);
                }
                self.store_gpr(A, rt(word));
            }
            "mtspr" if matches!(spr(word), SPR_LR | SPR_CTR) => {
                if spr(word) == SPR_LR {
                    self.load_gpr(A, rt(word));
                    self.emit(arm64::str_x(A, STATE, lr()));
                } else {
                    let s = self.src(rt(word), A);
                    self.store_ctr(s);
                }
            }
            "b" => {
                let displacement = li(word) as u32;
                let target = if bit30(word) {
                    displacement
                } else {
                    pc.wrapping_add(displacement)
                };
                self.link(word, pc);
                self.end = Some(BlockEnd::Jump(target));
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
                    let native = (!rc
                        && self.scalar_float(decoded.handler, mnemonic, word, pc, index))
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

    /// Whether bc `word` is taken, as a W value in C: taken when C is nonzero if this returns
    /// true, when it is zero if false (`decrement`: the branch counts CTR down first). One
    /// test only (CTR or one CR bit) leaves the decremented CTR or the extracted bit there
    /// for CBZ / CBNZ: no flag of its own (5 instructions fewer)
    fn branch_flag(&mut self, word: u32, decrement: bool) -> bool {
        use host::*;
        let bo = bo(word);
        let test_condition = bo & BO_IGNORE_CONDITION == 0;
        match (decrement, test_condition) {
            (true, false) => {
                let r = self.decrement_ctr(C);
                if r != C {
                    self.emit(arm64::mov(C, r));
                }
                // 32-bit mode: the low word is tested
                bo & BO_CTR_ZERO == 0
            }
            (false, true) => {
                let cr = match self.cached(CR_GUEST, false) {
                    Some(r) => r,
                    None => {
                        self.emit(arm64::ldr_w(B, STATE, cr()));
                        B
                    }
                };
                self.emit(arm64::ubfx(false, C, cr, 31 - bi(word), 1));
                bo & BO_CONDITION_VALUE != 0
            }
            (false, false) => {
                self.emit(arm64::movz(false, C, 1, 0));
                true
            }
            (true, true) => {
                let r = self.decrement_ctr(A);
                self.emit(arm64::cmp_imm(false, r, 0));
                let when = if bo & BO_CTR_ZERO != 0 {
                    cond::EQ
                } else {
                    cond::NE
                };
                self.emit(arm64::cset(C, when));
                self.load_cr(B);
                self.emit(arm64::ubfx(false, B, B, 31 - bi(word), 1));
                if bo & BO_CONDITION_VALUE == 0 {
                    self.emit(arm64::eor_one(B, B));
                }
                self.emit(arm64::logic_reg(false, Logic::And, false, C, C, B));
                true
            }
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
        let decrement = bo & BO_KEEP_CTR == 0;
        let taken_nonzero = self.branch_flag(word, decrement);
        let flag = C;
        let entry = self.slow_entry();
        // A branch back to a loop head of this block: straight there while the quantum
        // lasts, its instructions counted as each iteration begins (the block's own count at
        // its end covers the first pass); past the limit, out through the side exit
        let head = self
            .loop_heads
            .iter()
            .find(|head| head.head == target)
            .and_then(|head| {
                let label = head.label?;
                Some((label, head.bound.clone(), head.flushed, head.flush_ready))
            });
        if let Some((head, bound, flushed, flush_ready)) = head {
            if !flushed.within(&self.flushed_vrs) || flush_ready && !self.vscr_flush_ready {
                self.head_assumption_broken = true;
            }
            let iteration = index + 1 - (target.wrapping_sub(self.start) / 4) as usize;
            let known = self.asm.snapshot();
            let not_taken = self.begin_conditional();
            self.asm
                .compare_zero_to(flag, false, !taken_nonzero, not_taken);
            if self.counter_in_register() {
                self.add_constant(true, A, RETIRED, iteration as i64);
            } else {
                self.emit(arm64::ldr_x(A, STATE, retired()));
                self.add_constant(true, A, A, iteration as i64);
            }
            self.compare_limit(A);
            self.asm.b_cond_to(cond::HS, entry);
            self.emit_cache_for_head(&bound);
            if self.counter_in_register() {
                self.emit(arm64::mov(RETIRED, A));
            } else {
                self.emit(arm64::str_x(A, STATE, retired()));
            }
            self.asm.b_to(head);
            self.end_conditional(not_taken);
            // Only the not-taken way reaches here, before anything above changed
            self.asm.restore(known, &[]);
        } else {
            self.asm.compare_zero_to(flag, false, taken_nonzero, entry);
        }
        self.slow.push(Slow::SideExit {
            entry,
            target,
            executed: index + 1,
        });
    }

    fn branch_conditional(&mut self, mnemonic: &str, word: u32, pc: u32) {
        use host::*;
        let bo = bo(word);
        if mnemonic == "bc" && STATIC_BRANCH_ENDS.with(|on| *on) {
            // A static target: the pc is written only where the block leaves for the run
            // loop or the lookup (`finish_block`), not before chaining into either block
            let displacement = bd(word) as u32;
            let taken = if bit30(word) {
                displacement
            } else {
                pc.wrapping_add(displacement)
            };
            let taken_nonzero = self.branch_flag(word, bo & BO_KEEP_CTR == 0);
            self.link(word, pc);
            self.end = Some(BlockEnd::StaticBranch {
                taken,
                not_taken: pc.wrapping_add(4),
                taken_nonzero,
            });
            return;
        }
        // bcctr never decrements CTR. Unconditional `blr`/`blrl` and `bctr`/`bctrl`: the
        // target goes straight into C for one lookup, with no pc store when chaining hits
        let decrement = bo & BO_KEEP_CTR == 0 && mnemonic != "bcctr";
        let test_condition = bo & BO_IGNORE_CONDITION == 0;
        if mnemonic != "bc" && !decrement && !test_condition {
            if mnemonic == "bclr" {
                self.emit(arm64::ldr_x(E, STATE, lr()));
            } else {
                self.load_ctr(E);
            }
            self.emit(arm64::clear_low_bits(C, E, 2));
            self.link(word, pc);
            self.end = Some(BlockEnd::Indirect);
            return;
        }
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
                if mnemonic == "bclr" {
                    self.emit(arm64::ldr_x(E, STATE, lr()));
                } else {
                    self.load_ctr(E);
                }
                self.emit(arm64::clear_low_bits(E, E, 2));
            }
        }
        // Taken flag into C (1 = taken)
        if decrement {
            let r = self.decrement_ctr(A);
            // 32-bit mode: the low word is tested
            self.emit(arm64::cmp_imm(false, r, 0));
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
            self.load_cr(B);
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
        self.end = Some(BlockEnd::Branch {
            taken: static_target,
            not_taken: pc.wrapping_add(4),
        });
    }

    /// The interpreter's handler, called directly.
    fn fallback(&mut self, decoded: &Decoded, word: u32, pc: u32, index: usize) {
        self.fallback_handler(decoded.handler, word, pc, index);
    }

    fn fallback_handler(&mut self, handler: u64, word: u32, pc: u32, index: usize) {
        // The handler reads and writes the state, and the call takes x0-x4 and clobbers
        // caller-saved SIMD/FP registers: everything cached goes back first and nothing stays
        // cached after (a stub writes back and reloads around this itself).
        if !self.in_stub {
            self.flush_cache();
            self.cache.clear();
            self.vscr_flush_ready = false;
            self.flushed_vrs.forget_all();
            // In a loop each one would write FPCR twice an iteration (`Flush::Hardware`); one
            // after the loop (a block-ending sc) only once a run of the block
            let in_loop = self
                .loop_heads
                .iter()
                .any(|head| pc.wrapping_sub(head.head) <= head.last.wrapping_sub(head.head));
            if in_loop {
                self.fallbacks += 1;
            }
        }
        self.asm.load_constant(true, 1, handler);
        self.asm.load_constant(true, 2, word as u64);
        self.asm.load_constant(true, 3, pc as u64);
        self.asm.load_constant(true, 4, index as u64);
        self.call(self.helpers.fallback);
        self.asm.compare_zero_to(0, true, true, self.exit_code);
    }

    /// twi / tdi: the interpreter's handler traps when RA (its low word for twi) compares to
    /// the sign-extended immediate as a TO bit asks: less, greater, equal (signed), less,
    /// greater (unsigned); no bit never traps, the signed three always do.
    fn trap_immediate(&mut self, handler: u64, wide: bool, word: u32, pc: u32, index: usize) {
        use host::*;
        const CONDITIONS: [(u32, u32); 5] = [
            (TRAP_LESS, cond::LT),
            (TRAP_GREATER, cond::GT),
            (TRAP_EQUAL, cond::EQ),
            (TRAP_LESS_UNSIGNED, cond::LO),
            (TRAP_GREATER_UNSIGNED, cond::HI),
        ];
        let conditions = rt(word) as u32;
        if conditions == 0 {
            return;
        }
        let always = TRAP_LESS | TRAP_GREATER | TRAP_EQUAL;
        if conditions & always == always {
            self.fallback_handler(handler, word, pc, index);
            return;
        }
        let entry = self.slow_entry();
        let join = self.asm.label();
        self.load_gpr(A, ra(word));
        self.asm.load_constant(true, B, simm16(word) as i64 as u64);
        self.emit(arm64::cmp_reg(wide, A, B));
        for (bit, condition) in CONDITIONS {
            if conditions & bit != 0 {
                self.asm.b_cond_to(condition, entry);
            }
        }
        self.bind_join(join);
        self.slow.push(Slow::Handler {
            entry,
            join,
            handler,
            word,
            pc,
            index,
        });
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
                    // 32-bit operations on the register holding it: its low word
                    let a = self.src(ra(word), A);
                    self.add_constant(false, ADDRESS, a, displacement);
                }
            }
            Form::Indexed => {
                let b = self.src(rb(word), B);
                if ra(word) == 0 {
                    self.emit(arm64::logic_reg(false, Logic::Orr, false, ADDRESS, ZR, b));
                } else {
                    let a = self.src(ra(word), A);
                    self.emit(arm64::add_reg(false, ADDRESS, a, b, 0));
                }
            }
        }
    }

    /// Before a guest store (both its paths follow): a store barrier when this host thread
    /// orders stores (`super::set_ordered_stores`), so earlier stores are seen first. Stores
    /// through r1 (the thread's own stack: prologues, spills, locals) go without one: a
    /// barrier before the next other store orders them as well, so another thread still sees
    /// stack data before a flag stored after it. One barrier after every store (before) cost
    /// the stack's stores the most.
    pub(super) fn order_store(&mut self, base: usize) {
        if super::ordered_stores() && base != STACK_REGISTER {
            self.emit(arm64::DMB_ISHST);
        }
    }

    /// dcbz / dcbz128: the aligned 32 / 128 bytes holding the address are zeroed (never across
    /// a page); pages with code and unmapped ones go to the interpreter's handler.
    fn zero_block(&mut self, handler: u64, bytes: u32, word: u32, pc: u32, index: usize) {
        use host::*;
        // Bulk cache-line zeroing is never a lock/pointer publication; skip DMB ISHST
        // (subsequent 32/64-bit stores still emit a barrier ordering this zeroing first).
        if !self.fast {
            self.fallback_handler(handler, word, pc, index);
            return;
        }
        self.effective_address(Form::Indexed, word);
        self.emit(arm64::clear_low_bits(
            ADDRESS,
            ADDRESS,
            bytes.trailing_zeros(),
        ));
        let entry = self.slow_entry();
        let join = self.asm.label();
        if self.fastmem {
            // Through the fastmem view (PAGES / PHYSICAL may hold the retired count and limit,
            // `counter_in_register`): unmapped and protected pages (code, GPU resources)
            // fault at the first store, before anything is written (the block never crosses
            // a page), and go to the handler
            self.emit(arm64::add_reg(true, B, SPARE, ADDRESS, 0));
            self.emit(arm64::movi(0, 0, 0));
            for offset in (0..bytes).step_by(16) {
                if offset == 0 {
                    self.fault_sites.push((self.asm.code.len(), entry));
                }
                self.emit(arm64::str_q(0, B, offset));
            }
        } else {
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
        }
        self.bind_join(join);
        self.slow.push(Slow::Handler {
            entry,
            join,
            handler,
            word,
            pc,
            index,
        });
    }

    /// lwarx / stwcx. natively, as the interpreter (`interpreter::load_store`): lwarx keeps
    /// the address, the word and the reservation generation (read first); stwcx. stores with
    /// a host compare-and-swap of the reserved word when address and generation still match,
    /// advances the generation when it stored, and sets CR0 (EQ: stored, SO from XER). The
    /// reservation is consumed after the swap (an access the fast path cannot make goes to
    /// the interpreter's handler with the reservation intact). Unaligned addresses, unmapped
    /// and protected pages go to the handler.
    fn reserved_access(
        &mut self,
        handler: u64,
        store: bool,
        bytes: u32,
        word: u32,
        pc: u32,
        index: usize,
    ) {
        let wide = bytes == DOUBLEWORD_BYTES;
        use crate::state::Reservation;
        use host::*;
        let (address, size, value, generation) = (
            reservation(offset_of!(Reservation, address)),
            reservation(offset_of!(Reservation, size)),
            reservation(offset_of!(Reservation, value)),
            reservation(offset_of!(Reservation, generation)),
        );
        self.effective_address(Form::Indexed, word);
        let entry = self.slow_entry();
        let join = self.asm.label();
        let changed: Vec<(bool, Reg)> = [A, B, C, D, E, T0, T1, T2, T3, VALUE]
            .map(|register| (false, register))
            .into();
        let reservation_bytes = std::mem::size_of::<Reservation>() as u32;
        let known: Vec<arm64::Known> = self
            .asm
            .snapshot()
            .into_iter()
            .filter(|known| !changed.contains(&(known.vector, known.register)))
            // Both ways write these: the reservation, the destination (lwarx), CR (stwcx.)
            .filter(|known| !known.covers(reservation(0), reservation_bytes))
            .filter(|known| store || !known.covers(gpr(rt(word)), 8))
            .filter(|known| !store || !known.covers(cr(), 4))
            .collect();
        // Aligned words / doublewords only (an unaligned one goes to the handler)
        self.emit(arm64::ubfx(false, A, ADDRESS, 0, bytes.trailing_zeros()));
        self.asm.compare_zero_to(A, false, true, entry);
        self.asm
            .load_constant(true, B, crate::state::reservation_generation_address());
        // T1: the host address of the word
        if self.fastmem {
            self.emit(arm64::add_reg(true, T1, SPARE, ADDRESS, 0));
        } else {
            self.emit(arm64::lsr(false, T0, ADDRESS, PAGE_SHIFT));
            self.emit(arm64::load_store_register(4, true, T1, PAGES, T0, true));
            self.asm.compare_zero_to(T1, false, false, entry);
            self.emit(arm64::ubfx(false, T2, ADDRESS, 0, PAGE_SHIFT));
            self.emit(arm64::sub_imm(false, T1, T1, 1));
            if store {
                // Pages holding decoded code: through the handler (invalidation)
                self.emit(arm64::load_store_register(
                    1, true, T3, CODE_PAGES, T1, false,
                ));
                self.asm.compare_zero_to(T3, false, true, entry);
            }
            self.emit(arm64::add_reg(true, T1, T2, T1, PAGE_SHIFT));
            self.emit(arm64::add_reg(true, T1, PHYSICAL, T1, 0));
        }
        if !store {
            self.emit(arm64::ldar(true, D, B));
            if self.fastmem {
                self.fault_sites.push((self.asm.code.len(), entry));
            }
            if wide {
                self.emit(arm64::ldr_x(VALUE, T1, 0));
            } else {
                self.emit(arm64::ldr_w(VALUE, T1, 0));
            }
            self.emit(arm64::rev(bytes, VALUE, VALUE));
            self.emit(arm64::str_w(ADDRESS, STATE, address));
            self.emit(arm64::movz(false, A, bytes, 0));
            self.emit(arm64::str_w(A, STATE, size));
            self.emit(arm64::str_x(VALUE, STATE, value));
            self.emit(arm64::str_x(D, STATE, generation));
            self.store_gpr(VALUE, rt(word));
        } else {
            let failed = self.begin_conditional();
            let done = self.asm.label();
            // C: 1 when stored
            self.emit(arm64::movz(false, C, 0, 0));
            self.emit(arm64::ldr_w(A, STATE, size));
            self.emit(arm64::cmp_imm(false, A, bytes));
            self.asm.b_cond_to(cond::NE, failed);
            self.emit(arm64::ldr_w(A, STATE, address));
            self.emit(arm64::cmp_reg(false, A, ADDRESS));
            self.asm.b_cond_to(cond::NE, failed);
            self.emit(arm64::ldar(true, A, B));
            self.emit(arm64::ldr_x(D, STATE, generation));
            self.emit(arm64::cmp_reg(true, A, D));
            self.asm.b_cond_to(cond::NE, failed);
            // E: the reserved value (memory order), the old one after the swap; D: a copy
            if wide {
                self.emit(arm64::ldr_x(E, STATE, value));
            } else {
                self.emit(arm64::ldr_w(E, STATE, value));
            }
            self.emit(arm64::rev(bytes, E, E));
            self.emit(arm64::mov(D, E));
            self.load_gpr(VALUE, rt(word));
            self.emit(arm64::rev(bytes, VALUE, VALUE));
            if self.fastmem {
                self.fault_sites.push((self.asm.code.len(), entry));
            }
            self.emit(arm64::casal(wide, E, VALUE, T1));
            self.emit(arm64::cmp_reg(wide, E, D));
            self.asm.b_cond_to(cond::NE, failed);
            self.emit(arm64::movz(false, C, 1, 0));
            // Every other reservation is lost: the generation advances
            self.emit(arm64::movz(true, A, 1, 0));
            self.emit(arm64::ldaddal(true, A, ZR, B));
            self.end_conditional(failed);
            // Consumed either way
            self.emit(arm64::str_x(ZR, STATE, reservation(0)));
            self.emit(arm64::str_x(ZR, STATE, value));
            self.emit(arm64::str_x(ZR, STATE, generation));
            // CR0: LT GT EQ SO = 0 0 stored SO
            self.emit(arm64::lsl(false, C, C, 1));
            self.emit(arm64::ldrb(E, STATE, summary_overflow()));
            self.emit(arm64::add_reg(false, C, C, E, 0));
            self.set_cr_field(0, C);
            self.asm.bind(done);
        }
        self.bind_join(join);
        self.asm.restore(known.clone(), &[]);
        self.slow.push(Slow::HandlerKeeping {
            entry,
            join,
            handler,
            word,
            pc,
            index,
            known,
            result: None,
        });
    }

    fn memory_access(&mut self, access: Access, word: u32, pc: u32, index: usize) {
        use host::*;
        let started = self.asm.code.len();
        // Only 32/64-bit stores (stw/std/stfs/stfd) publish pointers or release locks on
        // PowerPC; skipping DMB ISHST on 1/2-byte stores (stb/sth) avoids stalling the
        // ARM64 store buffer inside byte decompression loops (e.g. Fable II's t16 loader)
        // while any subsequent 32/64-bit store still orders all prior byte writes.
        if access.store && access.bytes >= 4 {
            self.order_store(ra(word));
        }
        self.effective_address(access.form, word);
        if access.store {
            if access.fpr_bits {
                let f = self.src_fpr(rt(word), 0);
                self.emit(arm64::fmov_double_to_general(VALUE, f));
            } else if access.float {
                let f = self.src_fpr(rt(word), 0);
                if access.bytes == 4 {
                    self.emit(arm64::fcvt_double_to_single(0, f));
                    self.emit(arm64::fmov_to_general(VALUE, 0));
                } else {
                    self.emit(arm64::fmov_double_to_general(VALUE, f));
                }
            }
        }
        // A GPR stored from the register holding it; a GPR loaded straight into its cache
        // register (fastmem: the value passes no other register on the fast path)
        let store_source = if access.store && !access.float && !access.fpr_bits {
            if self.fastmem {
                self.src(rt(word), VALUE)
            } else {
                self.load_gpr(VALUE, rt(word));
                VALUE
            }
        } else {
            VALUE
        };
        let load_target = if !access.store && !access.float && self.fastmem {
            let d = self.dst(rt(word), VALUE);
            (d != VALUE).then_some((d, access.signed))
        } else {
            None
        };
        let loaded = load_target.map_or(VALUE, |(d, _)| d);
        let entry = self.slow_entry();
        let join = self.asm.label();
        // Registers the access changes either way; the rest of what is known survives it
        let changed = [T0, T1, T2, T3, VALUE, loaded].map(|register| (false, register));
        let known = self.asm.snapshot();
        if self.fastmem {
            // One access at base + address: unmapped pages, hardware windows and write-protected
            // pages (code, GPU resources) fault, and the fault goes to the slow path at `entry`
            if access.store {
                let source = if access.bytes > 1 && !access.reversed {
                    self.emit(arm64::rev(access.bytes, T3, store_source));
                    T3
                } else {
                    store_source
                };
                self.fault_sites.push((self.asm.code.len(), entry));
                self.emit(arm64::load_store_register(
                    access.bytes,
                    false,
                    source,
                    SPARE,
                    ADDRESS,
                    false,
                ));
            } else {
                self.fault_sites.push((self.asm.code.len(), entry));
                self.emit(arm64::load_store_register(
                    access.bytes,
                    true,
                    loaded,
                    SPARE,
                    ADDRESS,
                    false,
                ));
                if access.bytes > 1 && !access.reversed {
                    self.emit(arm64::rev(access.bytes, loaded, loaded));
                }
                if load_target.is_some() && access.signed {
                    self.emit(arm64::sign_extend(loaded, loaded, access.bytes * 8));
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
                self.emit(arm64::load_store_register(
                    1, true, T3, CODE_PAGES, T1, false,
                ));
                self.asm.compare_zero_to(T3, false, true, entry);
            }
            self.emit(arm64::add_reg(true, T1, T2, T1, PAGE_SHIFT));
            if access.store {
                let source = if access.bytes > 1 && !access.reversed {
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
                if access.bytes > 1 && !access.reversed {
                    self.emit(arm64::rev(access.bytes, VALUE, VALUE));
                }
            }
        } else {
            self.asm.b_to(entry);
        }
        self.bind_join(join);
        let known: Vec<arm64::Known> = known
            .into_iter()
            .filter(|known| !changed.contains(&(known.vector, known.register)))
            .collect();
        self.asm.restore(known.clone(), &[]);
        if !access.store && access.float {
            let d = self.dst_fpr(rt(word), 0);
            if access.bytes == 4 {
                self.emit(arm64::fmov_from_general(0, VALUE));
                self.emit(arm64::fcvt_single_to_double(d, 0));
            } else {
                self.emit(arm64::fmov_general_to_double(d, VALUE));
            }
            self.commit_fpr(d, rt(word));
        } else if !access.store {
            if let Some((d, _)) = load_target {
                self.commit(d, rt(word));
            } else {
                if access.signed {
                    self.emit(arm64::sign_extend(VALUE, VALUE, access.bytes * 8));
                }
                self.store_gpr(VALUE, rt(word));
            }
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
            store_source,
            load_target,
        });
    }

    fn slow_path(&mut self, slow: Slow) {
        use host::*;
        match slow {
            Slow::NanRepair {
                entry,
                join,
                operands,
            } => {
                self.asm.bind(entry);
                for operand in operands {
                    self.nan_override(operand);
                }
                self.asm.b_to(join);
            }
            Slow::Access {
                entry,
                join,
                access,
                pc,
                index,
                update_register,
                known,
                store_source,
                load_target,
            } => {
                self.asm.bind(entry);
                self.flush_for_entry(entry);
                if access.store && store_source != VALUE {
                    self.emit(arm64::mov(VALUE, store_source));
                }
                self.emit(arm64::mov(1, ADDRESS));
                self.emit(arm64::movz(true, 2, access.bytes, 0));
                if access.store {
                    // write(context, address, bytes, value, pc, index) -> failed (the
                    // helper stores big-endian: a byte-reversed store swaps first)
                    if access.reversed {
                        self.emit(arm64::rev(access.bytes, 3, VALUE));
                    } else {
                        self.emit(arm64::mov(3, VALUE));
                    }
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
                    self.add_retired(index + 1);
                    self.asm.b_to(self.return_zero);
                    self.asm.bind(resume);
                } else {
                    // read(context, address, bytes, pc, index) -> (value, failed)
                    self.asm.load_constant(true, 3, pc as u64);
                    self.asm.load_constant(true, 4, index as u64);
                    self.call(self.helpers.read);
                    self.asm.compare_zero_to(1, true, true, self.exit_one);
                    if access.reversed {
                        self.emit(arm64::rev(access.bytes, VALUE, 0));
                    } else {
                        self.emit(arm64::mov(VALUE, 0));
                    }
                }
                // The registers the fast path knew, from the state the helper left alone
                self.reload_for_join(join, &known);
                // A load into its cache register: the value read goes there (after the reload,
                // which loaded the register's old guest value)
                if let Some((d, signed)) = load_target {
                    if signed {
                        self.emit(arm64::sign_extend(d, VALUE, access.bytes * 8));
                    } else {
                        self.emit(arm64::mov(d, VALUE));
                    }
                }
                self.asm.b_to(join);
            }
            Slow::SideExit {
                entry,
                target,
                executed,
            } => {
                self.asm.bind(entry);
                self.flush_for_entry(entry);
                let retired_now = self.add_retired(executed);
                let done = self.return_zero;
                self.compare_limit(retired_now);
                // The pc only where the run loop or the lookup needs it (`finish_block`)
                let out = self.asm.label();
                self.asm.b_cond_to(cond::HS, out);
                self.jump_to_block(target);
                self.set_pc(target);
                self.lookup_next(done);
                self.asm.bind(out);
                self.set_pc(target);
                self.asm.b_to(done);
            }
            Slow::Refetch {
                entry,
                next,
                retired,
            } => {
                self.asm.bind(entry);
                self.flush_for_entry(entry);
                self.set_pc(next);
                self.add_retired(retired);
                self.asm.b_to(self.return_zero);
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
                self.flush_for_entry(entry);
                self.fallback_handler(handler, word, pc, index);
                if let Some(offset) = result {
                    self.emit(arm64::ldr_q(0, STATE, offset));
                }
                self.reload_for_join(join, &known);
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
                self.flush_for_entry(entry);
                self.fallback_handler(handler, word, pc, index);
                self.reload_for_join(join, &[]);
                self.asm.b_to(join);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(head: u32, last: u32) -> LoopHead {
        LoopHead {
            head,
            last,
            label: None,
            bound: Vec::new(),
            flushed: FlushedVectors::default(),
            flush_ready: false,
        }
    }

    #[test]
    fn the_next_use_comes_round_the_loop() {
        // A loop 0x100..=0x140; v5 used at 0x104 and 0x130, v6 at 0x120 only, v7 after the loop
        let places = operands_by_pc(&[
            (0x104, 5, false),
            (0x130, 5, true),
            (0x120, 6, false),
            (0x104, 5, false),
            (0x150, 7, false),
        ]);
        let heads = [head(0x100, 0x140)];
        assert_eq!(places[&5], [0x104, 0x130]);
        // At its own instruction: 0, never a victim
        assert_eq!(next_use(&places, &heads, 5, 0x130), Some(0));
        assert_eq!(next_use(&places, &heads, 5, 0x110), Some(0x20));
        // Past its last use in the loop: the next iteration's first one
        assert_eq!(
            next_use(&places, &heads, 5, 0x134),
            Some(0x140 - 0x134 + 4 + 4)
        );
        assert_eq!(
            next_use(&places, &heads, 6, 0x124),
            Some(0x140 - 0x124 + 4 + 0x20)
        );
        // Used only after the loop: not again in it
        assert_eq!(next_use(&places, &heads, 7, 0x110), None);
        // Outside any loop the plain distance
        assert_eq!(next_use(&places, &heads, 7, 0x144), Some(0xC));
        assert_eq!(next_use(&places, &heads, 9, 0x110), None);
    }

    #[test]
    fn a_block_reaches_the_end_of_its_loops() {
        assert_eq!(block_limit(0x1000, &[]), MAX_BLOCK_INSTRUCTIONS);
        // Far Cry 3's 84-instruction loop at the block's start
        assert_eq!(block_limit(0x1000, &[head(0x1000, 0x1000 + 83 * 4)]), 84);
        assert_eq!(
            block_limit(
                0x1000,
                &[head(0x1000, 0x1010), head(0x1020, 0x1000 + 99 * 4)]
            ),
            100
        );
    }
}
