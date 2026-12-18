// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest block → host code (AArch64).
//!
//! A block is the guest instructions from its start up to a branch, `sc`,
//! [`MAX_BLOCK_INSTRUCTIONS`] or the end of its 4 KiB page. Every block uses a shared native
//! entry and exit frame. The frame returns 0 when the block finished (`state.pc` says where to go
//! next), and nonzero when an exit happened (the context holds it).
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
use std::mem::offset_of;
use std::ops::Range;

mod acquire;
mod branch;
mod condition;
mod memory;
mod registers;
use branch::BranchFlag;
use memory::Ordering;
mod float;
mod loop_plan;
use loop_plan::{
    enclosing_loop, float_only_loop_vrs, loop_registers, next_use, UsePlan,
};
mod flushed_vectors;
mod vector;

use flushed_vectors::FlushedVectors;

pub const MAX_BLOCK_INSTRUCTIONS: usize = 64;
/// How far a block reaches for the end of a loop of its own (`decode_block`): one ending past
/// `MAX_BLOCK_INSTRUCTIONS` makes the block that long. Cut at 64, Far Cry 3's 84-instruction
/// job loop (83524564) left its block every iteration through the dispatcher, all its
/// registers stored and loaded again
const MAX_LOOP_BLOCK_INSTRUCTIONS: usize = 256;

/// The ABI must agree across the compiler and workers for the lifetime of every block.
static COUNTER_IN_REGISTER: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var_os("FREY_JIT_COUNTER_IN_MEMORY").is_none());

thread_local! {
    /// Exits to blocks translated later are linked to them then (`jump_to_block`); off with
    /// FREY_JIT_NO_LATE_LINKS=1
    static LATE_LINKS: bool = std::env::var("FREY_JIT_NO_LATE_LINKS").is_err();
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

/// VR cache registers a loop using more VRs than the pool holds leaves unbound (`loop_registers`):
/// a VMX float loop of 84 instructions from a game's job workers went from 3.68 to 3.44 host
/// words per guest instruction with 8 free; 4 or 12 free did less (`benchmark_vmx128_float_loop`)
const LOOP_FREE_VECTOR_REGISTERS: usize = 8;

/// Translations of a block with loops that narrow what the heads assume (`LoopHead::unkept`)
/// before giving up on head assumptions altogether
const HEAD_ASSUMPTION_PASSES: usize = 3;

/// How a block configures AArch64 `FPCR[24:22]` (`FZ` and `RMode`) while it runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum FloatMode {
    /// Block has no float instructions: FPCR is left untouched at entry (zero cost when chaining
    /// across integer blocks); helper calls and epilogue still reset FPCR[24:22] before Rust.
    None,
    /// Pure scalar float block (no VMX vector instructions): FPCR[24:22] = (FZ=0,
    /// RMode=FPSCR[RN]) so scalar FP arithmetic runs natively in hardware for all 4 modes.
    Scalar,
    /// Loop block with VMX float operations and no scalar float or fallback calls:
    /// FPCR[24:22] = (FZ=VSCR[NJ], RMode=0), flushing denormals in hardware (AltiVec PEM 3.2.1).
    VectorHardware,
    /// VMX block using software denormal flushing, or mixed scalar+VMX block:
    /// FPCR[24:22] = (FZ=0, RMode=0).
    Default,
}
/// lfs and stfs NaNs (`interpreter::float::double_to_single_bits`): the fraction lies 29 bits
/// higher in a double; the quiet bits
const FRACTION_WIDTH_DIFFERENCE: u32 = 29;
const SINGLE_QUIET_BIT: u32 = 22;
const DOUBLE_QUIET_BIT: u32 = 51;
/// FPR scratch register of lfs and stfs: the single
const NARROWED: Reg = 1;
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

/// Whether the host has LDAPR (FEAT_LRCPC): a load with acquire that does not wait for the
/// release stores before it, as LDAR does
fn rcpc() -> bool {
    static RCPC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *RCPC.get_or_init(|| std::arch::is_aarch64_feature_detected!("rcpc"))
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
pub const CONTEXT_FRAME_REGISTERS: u32 = 0;
pub const CONTEXT_LOOKUP: u32 = 24;
/// Retired count at which blocks stop going on to the next block themselves
pub const CONTEXT_LIMIT: u32 = 32;
/// Nonzero when guest code changed: blocks return instead of chaining
pub const CONTEXT_STOP_CHAINING: u32 = 40;
/// 16 bytes of scratch (vector element stores)
pub const CONTEXT_SCRATCH: u32 = 48;
/// The fastmem base (`crate::fastmem`), in SPARE while a block runs
pub const CONTEXT_FASTMEM: u32 = 64;
/// The shared AArch64 frame exit.
pub const CONTEXT_RETURN_ADDRESS: u32 = 72;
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
    /// Where each guest instruction's main-path code begins (host instruction index), for
    /// the code map (`FREY_JIT_MAP`): profiler samples land on guest instructions
    pub starts: Vec<u32>,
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
        entry: SlowEntry,
        join: JoinState,
        access: Access,
        pc: u32,
        index: usize,
        ordering: Ordering,
        /// The base register an update form writes back
        update_register: usize,
        /// What the fast path knew before the access (`arm64::Assembler::snapshot`): the slow
        /// path reloads those registers after its call, so both ways into `join` keep it
        known: Range<usize>,
        /// Store source or load destination shared with the main path.
        data: Reg,
    },
    /// The whole instruction through the interpreter's handler, optionally reloading `known`
    /// registers from state and a vector `result` (state offset) into NEON `RESULT` (0).
    Handler {
        entry: SlowEntry,
        join: JoinState,
        handler: u64,
        word: u32,
        pc: u32,
        index: usize,
        known: Range<usize>,
        result: Option<u32>,
    },
    /// A VMX float result holding a NaN: the guest's operand priority applied to it
    /// (`fused_vector`), then back to `join`. Out of line: NaNs are rare, and inline
    /// this took ~40% of a float-heavy block's code (Far Cry 3's job loops)
    NanRepair {
        entry: Label,
        join: Label,
        /// The operands' host registers, lowest priority first
        operands: [Reg; 3],
    },
    /// Cold NaN / Inf / finite-overflow repair for `vmsum3fp128` / `vmsum4fp128`.
    DotNanOverflow { entry: Label, join: Label },
    /// lfs / stfs NaNs, which FCVT makes quiet (`load_single_bits`, `store_single_bits`)
    SingleBits {
        entry: Label,
        join: Label,
        load: bool,
        fpr: Reg,
    },
    /// A conditional branch taken in the middle of a block: pc = `target`, the instructions
    /// up to it retired, then on to the target's block like a block end
    SideExit {
        entry: SlowEntry,
        target: u32,
        executed: usize,
    },
    /// isync must return to the dispatcher when its following instructions need refetching.
    Refetch {
        entry: SlowEntry,
        next: u32,
        retired: usize,
    },
}

/// Expands an 8-bit field mask (IBM bit 0 = MSB) into a 32-bit nibble mask for CR/FPSCR.
pub(super) fn nibble_field_mask(fields: u32) -> u32 {
    (0..8u32)
        .filter(|i| fields & (0x80 >> i) != 0)
        .fold(0u32, |mask, i| mask | (0xF000_0000 >> (i * 4)))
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
/// low halves the frame saves (AAPCS64; values never live across a helper call, the cache
/// is written back first). With ten, a third of Far Cry 3's job loop was VR loads, stores and
/// moves of the state
const VR_CACHE_REGISTERS: [Reg; 18] = [
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 8, 9, 10, 11, 12, 13, 14, 15,
];
/// Pure VMX blocks with no scalar FPRs can also reuse `v26..v31`.
const VR_ONLY_CACHE_REGISTERS: [Reg; 24] = [
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 8, 9, 10, 11, 12, 13, 14, 15,
];
/// Pure VMX hardware-flush blocks (`FloatMode::VectorHardware`) also free `v6..v7`
/// (`FLUSH_MASK` and `SMALLEST_NORMAL`), giving 26 NEON cache registers.
const VR_HW_CACHE_REGISTERS: [Reg; 26] = [
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    15,
];
/// Hardware-flush blocks that also cache scalar `lfd`/`stfd` FPRs in `d26..d31`.
const VR_HW_WITH_SCALAR_REGISTERS: [Reg; 20] = [
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];
const FPR_CACHE_REGISTERS: [Reg; 6] = [26, 27, 28, 29, 30, 31];
/// Pure scalar FP blocks (`FloatMode::Scalar`) have no VMX instructions and can use all 24
/// caller/callee-saved FP registers.
const SCALAR_FPR_CACHE_REGISTERS: [Reg; 24] = [
    26, 27, 28, 29, 30, 31, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 8, 9, 10, 11, 12, 13, 14, 15,
];

fn vr_cache_registers(float_mode: FloatMode, has_scalar: bool) -> &'static [Reg] {
    match (float_mode == FloatMode::VectorHardware, has_scalar) {
        (true, false) => &VR_HW_CACHE_REGISTERS,
        (true, true) => &VR_HW_WITH_SCALAR_REGISTERS,
        (false, false) => &VR_ONLY_CACHE_REGISTERS,
        (false, true) => &VR_CACHE_REGISTERS,
    }
}

fn fpr_cache_registers(has_vector: bool) -> &'static [Reg] {
    if !has_vector {
        &SCALAR_FPR_CACHE_REGISTERS
    } else {
        &FPR_CACHE_REGISTERS
    }
}

fn cache_registers(fastmem: bool) -> &'static [Reg] {
    if fastmem && WIDE_CACHE.with(|on| *on) {
        &FASTMEM_CACHE_REGISTERS
    } else {
        &CACHE_REGISTERS
    }
}

/// A cache access recorded in the first pass over a block with loops (`LoopHead::bound`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CacheUse {
    pc: u32,
    register: usize,
    reads: bool,
    writes: bool,
    /// True when the read is a VMX float arithmetic or float compare operand (invariant under
    /// quieting SNaN -> QNaN).
    float_read: bool,
}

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

/// Immediately preceding integer compare whose host `NZCV` flags remain live for an adjacent `bc`.
#[derive(Clone, Copy)]
struct LiveCrFlags {
    field: u32,
    signed: bool,
}

/// Only dirty assignments must reach guest state before entering a helper.
struct SlowEntry {
    label: Label,
    dirty: Range<usize>,
}

/// Both paths must agree on every live assignment after a helper returns.
struct JoinState {
    label: Label,
    cache: Range<usize>,
    flush_ready: bool,
    prequieted: FlushedVectors,
}

/// Per-translation scratch. A recursive translation can take an empty buffer.
/// No saved register or label escapes the pass that created it.
#[derive(Default)]
struct Snapshots {
    /// Only the assignments needed by stubs, in original emission order. Indices
    /// remain valid even when later snapshots grow this buffer.
    saved: Vec<(Reg, usize)>,
    known: Vec<arm64::Known>,
    live: Vec<Cached>,
    paths: Vec<Slow>,
}

thread_local! {
    static SPARE_SNAPSHOTS: std::cell::Cell<Snapshots> = std::cell::Cell::default();
}

/// Where a block goes next, as far as known when it is translated: blocks already
/// translated there are entered directly instead of through the lookup cache.
#[derive(Clone, Copy)]
enum BlockEnd {
    /// Unconditional indirect jump (`blr`/`blrl`/`bctr`/`bctrl`): `C` holds the aligned 32-bit
    /// target PC, written to `STATE.pc` only if chaining leaves to the dispatcher
    Indirect,
    Jump(u32),
    /// The selected PC is already stored. The flag selects the matching link.
    Branch {
        taken: Option<u32>,
        not_taken: u32,
        flag: BranchFlag,
    },
    /// Static bc delays the PC store until the block leaves the chain.
    StaticBranch {
        taken: u32,
        not_taken: u32,
        flag: BranchFlag,
    },
}

struct Emitter<'a> {
    asm: &'a mut Assembler,
    helpers: Helpers,
    fast: bool,
    /// Accesses go through the fastmem reservation (`crate::fastmem`)
    fastmem: bool,
    /// Spin-wait hints are counted in the thread's state instead of leaving the code
    /// (`super::Jit::count_yield_hints`)
    count_yield_hints: bool,
    /// Fastmem accesses (instruction index) and the slow path a fault there resumes at
    fault_sites: Vec<(usize, Label)>,
    /// The loads seen before every later one (`PassOptions::acquire_loads`)
    acquire_loads: &'a [bool],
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
    /// Guest VRs known to contain no signaling NaNs (outputs of IEEE float ops or their copies).
    pub(super) quiet_vrs: FlushedVectors,
    /// Clean loop-bound VRs quieted in-register in a loop preheader (`LoopHead::prequiet`).
    prequieted_vrs: FlushedVectors,
    /// Immediately preceding integer compare whose host `NZCV` flags are live for an adjacent `bc`.
    last_cr_flags: Option<LiveCrFlags>,
    /// Whether this block contains any scalar floating-point or VMX vector instructions.
    has_scalar_float: bool,
    has_vector: bool,
    /// Emitting slow paths: stores go straight to the state
    pub(super) in_stub: bool,
    /// Main-path code nested between a local branch and its label (`begin_conditional`): only
    /// some executions run it, so the cache must not change there
    conditional_depth: u32,
    cache_tick: u64,
    snapshots: Snapshots,
    /// Loop heads in this block (targets of its own backward bc) and their labels, bound
    /// where their instruction's code begins (`translate`)
    loop_heads: &'a mut [LoopHead],
    /// The guest pc being translated
    pc: u32,
    /// First pass over a block with loops: each cache use, (guest pc, register, written)
    /// (`LoopHead::bound`)
    uses: Option<Vec<CacheUse>>,
    /// Where each guest register is used (pcs and read/write flags), known from a first pass over
    /// a block with loops: the cache evicts a dead register or the one read again furthest ahead
    /// (`next_use`), never an operand of the instruction at hand. Evicting by age alone, Far Cry
    /// 3's `vmulfp128 v41,v51,v41` stored v41 to load v51 and loaded it back at once in another
    /// register, every iteration
    planned: &'a UsePlan,
    /// Loop heads keep what is known of the VRs flushed and the flush constants on the way in
    /// (`LoopEntry::flushed`): each branch back must bring at least as much
    keep_flushed_at_heads: bool,
    /// Per loop head (`loop_heads` order): the VRs a branch back brought less flushed or
    /// quiet than the head assumed, and whether it lost the flush constants
    lost_at_heads: Vec<(FlushedVectors, bool)>,
    /// Main-path start of each guest instruction emitted so far (`Translation::starts`)
    starts: Vec<u32>,
    /// How this block configures FPCR[24:22] (`FloatMode`)
    float_mode: FloatMode,
    /// Interpreter fallback handlers called inside loops (first pass)
    fallbacks: usize,
    slow: Vec<Slow>,
    /// Statistics: host words of memory access fast paths and their number; main path length
    memory_words: usize,
    memory_accesses: usize,
    main_words: usize,
}

/// A loop of the block: `head` its first instruction, `last` the furthest branch back to it
#[derive(Default)]
struct LoopHead {
    head: u32,
    last: u32,
    entry: Option<LoopEntry>,
    /// The registers held in host registers from the head on (`(host, guest, written)`):
    /// loaded at the head, marked dirty when written in the loop, put back in place by each
    /// branch back (`side_exit_branch`). Chosen by how often the loop uses them in a first
    /// pass over the block: with nothing cached at the head, every iteration loaded its
    /// registers from the state and stored them back
    bound: Vec<(Reg, usize, bool)>,
    /// Read-only bound VRs read exclusively as VMX float operands from `head` onward: safe to
    /// quiet once in the preheader (their cached copy is never written back to `ThreadState`).
    prequiet: FlushedVectors,
    /// What a branch back of an earlier pass did not bring (`Pass::lost_at_heads`): the head does
    /// not assume these VRs flushed or quiet (nor the flush constants made, `unkept_ready`).
    /// A bound VR evicted inside the loop comes back raw; before, one such VR made the
    /// block drop every head assumption and quiet all loop-invariant operands each pass.
    unkept: FlushedVectors,
    unkept_ready: bool,
}

#[derive(Clone, Copy)]
struct LoopEntry {
    label: Label,
    /// What the loop's code assumes on the way in at the head (`Emitter::keep_flushed_at_heads`):
    /// the VRs flushed and quiet already (`FlushedVectors`) and whether the flush constants are
    /// made. Forgotten at the head, Far Cry 3's job loop flushed and NaN-checked its
    /// loop-invariant float operands again in every iteration.
    flushed: FlushedVectors,
    quiet: FlushedVectors,
    flush_ready: bool,
}

/// Decode once for the float analysis and every emission pass. Only relative bc without
/// LK can extend the block. An absolute bc can still fall through as a side exit, but
/// ends the search for loops. A traced branch uses its interpreter handler and ends here.
fn decode_block(
    start: u32,
    mut fetch: impl FnMut(u32) -> Option<u32>,
    decode: impl Fn(u32) -> Option<Decoded>,
    side_exits: bool,
) -> (Vec<(u32, Decoded)>, Vec<LoopHead>) {
    let mut instructions = Vec::with_capacity(16);
    let mut heads: Vec<LoopHead> = Vec::new();
    let mut search_loops = side_exits;
    let mut limit = MAX_BLOCK_INSTRUCTIONS;
    for index in 0..MAX_LOOP_BLOCK_INSTRUCTIONS {
        if !search_loops && index >= MAX_BLOCK_INSTRUCTIONS {
            break;
        }
        let pc = start.wrapping_add(4 * index as u32);
        if (pc ^ start) >> PAGE_SHIFT != 0 {
            break;
        }
        let Some(word) = fetch(pc) else { break };
        let Some(decoded) = decode(word) else { break };
        let mnemonic = decoded.mnemonic;
        instructions.push((word, decoded));
        if !ends_block(mnemonic) {
            continue;
        }
        if mnemonic != "bc" || bit31(word) || !side_exits || super::trace::traced(pc) {
            break;
        }
        search_loops &= !bit30(word);
        if search_loops {
            let target = pc.wrapping_add(bd(word) as u32);
            if target.wrapping_sub(start) <= pc.wrapping_sub(start) {
                limit = limit.max(index + 1);
                match heads.iter_mut().find(|head| head.head == target) {
                    Some(head) => head.last = pc,
                    None => heads.push(LoopHead {
                        head: target,
                        last: pc,
                        ..Default::default()
                    }),
                }
            }
        }
    }
    instructions.truncate(limit);
    (instructions, heads)
}

/// Translates the block at `pc`. `fetch` reads instruction words, `decode` describes them
/// (None: undefined or without a handler — the block ends before it). None when not even the
/// first instruction can be translated. `independent` identifies entries the shared
/// arena can link through the ring without baking a host address into the block.
pub fn translate(
    start: u32,
    fetch: impl FnMut(u32) -> Option<u32>,
    decode: impl Fn(u32) -> Option<Decoded>,
    helpers: Helpers,
    fast: bool,
    fastmem: bool,
    count_yield_hints: bool,
    linked: &dyn Fn(u32) -> Option<u64>,
    independent: impl Fn(u32) -> bool,
) -> Option<Translation> {
    let (mut instructions, mut heads) =
        decode_block(start, fetch, decode, SIDE_EXITS.with(|on| *on));
    if instructions.is_empty() {
        return None;
    }
    // Move only an artificial block boundary. Keep loops intact, leave conditional
    // branches with both neighbours and never introduce a link into a short block.
    if heads.is_empty()
        && instructions.len() == MAX_BLOCK_INSTRUCTIONS
        && !ends_block(instructions[MAX_BLOCK_INSTRUCTIONS - 1].1.mnemonic)
        && LATE_LINKS.with(|on| *on)
    {
        if let Some(cut) = (1..instructions.len()).find(|&i| {
            instructions[i - 1].1.mnemonic != "bc"
                && instructions[i].1.mnemonic != "bc"
                && independent(start.wrapping_add(4 * i as u32))
        }) {
            instructions.truncate(cut);
        }
    }
    let floats = float_instructions(&instructions);
    let acquire_loads = if super::ordered_stores() {
        acquire::deciding_loads(&instructions)
    } else {
        Vec::new()
    };
    let hardware_flush = HARDWARE_FLUSH.with(|on| *on);
    let mut asm = Assembler::default();
    asm.code.reserve(instructions.len());
    let plan;
    let mut options = PassOptions {
        start,
        instructions: &instructions,
        helpers,
        fast,
        fastmem,
        count_yield_hints,
        linked,
        count_uses: false,
        planned: &UsePlan::default(),
        acquire_loads: &acquire_loads,
        keep_flushed_at_heads: false,
        has_scalar_float: floats.any_scalar,
        has_vector: floats.any_vector,
        float_mode: match (floats.scalar_fpcr, floats.vector_fpcr) {
            (false, false) => FloatMode::None,
            (true, false) => FloatMode::Scalar,
            (false, true) if hardware_flush => FloatMode::VectorHardware,
            (_, true) => FloatMode::Default,
        },
    };
    if heads.is_empty() {
        return translate_pass(&mut asm, &mut heads, options).translation;
    }
    // FPRs and VRs are always cached, so loops bind registers even with the GPR cache off
    if LOOP_BINDING.with(|on| *on) {
        // A first pass counts the registers each loop uses (`LoopHead::bound`) and whether any
        // loop body calls an interpreter fallback handler
        let first = translate_pass(
            &mut asm,
            &mut heads,
            PassOptions {
                count_uses: true,
                ..options
            },
        );
        let uses = first.uses.unwrap_or_default();
        if options.float_mode == FloatMode::VectorHardware && first.fallbacks > 0 {
            options.float_mode = FloatMode::Default;
        }
        for head in &mut heads {
            head.bound = loop_registers(
                head,
                &uses,
                fastmem,
                options.float_mode,
                floats.any_scalar,
                floats.any_vector,
            );
            head.prequiet = float_only_loop_vrs(head, &uses);
        }
        plan = UsePlan::new(uses);
        options.planned = &plan;
    }
    // Loop heads keeping what is known flushed; a branch back bringing less (a VR written,
    // evicted or the constants lost in the loop) makes the block translate again with the
    // head no longer assuming what was lost, the rest kept
    for _ in 0..HEAD_ASSUMPTION_PASSES {
        let kept = translate_pass(
            &mut asm,
            &mut heads,
            PassOptions {
                keep_flushed_at_heads: true,
                ..options
            },
        );
        if kept.translation.is_some() {
            return kept.translation;
        }
        let mut narrowed = false;
        for (head, (lost, lost_ready)) in heads.iter_mut().zip(&kept.lost_at_heads) {
            let before = head.unkept;
            head.unkept.add_all(lost);
            narrowed |= head.unkept != before || (*lost_ready && !head.unkept_ready);
            head.unkept_ready |= lost_ready;
        }
        if !narrowed {
            break;
        }
    }
    for head in &mut heads {
        head.unkept = FlushedVectors::default();
        head.unkept_ready = false;
    }
    translate_pass(&mut asm, &mut heads, options).translation
}

/// Which float instructions a block may hold (`FloatMode`)
#[derive(Default)]
struct FloatInstructions {
    /// Any scalar FPR instruction (reserves `d26..d31` when mixed with VMX)
    any_scalar: bool,
    /// Any VMX vector instruction (reserves `v16..v25, v8..v15` away from scalar FPRs)
    any_vector: bool,
    /// Scalar float instructions sensitive to `FPCR[24:22]` (`FZ` or `RMode`)
    scalar_fpcr: bool,
    /// VMX vector float instructions sensitive to `FPCR[24:22]` (`FZ = VSCR[NJ]`)
    vector_fpcr: bool,
}

fn float_instructions(instructions: &[(u32, Decoded)]) -> FloatInstructions {
    const SCALAR: [&str; 6] = ["f", "lf", "stf", "mffs", "mtfs", "mcrfs"];
    const VECTOR: [&str; 5] = ["v", "lv", "stv", "mtvscr", "mfvscr"];
    let mut found = FloatInstructions::default();
    for (word, decoded) in instructions {
        let name = decoded.mnemonic;
        // Once a class needs FPCR, later instructions cannot change its requirements.
        if !found.scalar_fpcr && SCALAR.iter().any(|prefix| name.starts_with(prefix)) {
            found.any_scalar = true;
            found.scalar_fpcr = float::uses_scalar_fpcr(name);
        } else if !found.vector_fpcr && VECTOR.iter().any(|prefix| name.starts_with(prefix)) {
            found.any_vector = true;
            found.vector_fpcr = vector::uses_vector_fpcr(name, *word);
        }
        if found.scalar_fpcr && found.vector_fpcr {
            break;
        }
    }
    found
}

/// Inputs shared across translation passes.
#[derive(Clone, Copy)]
struct PassOptions<'a> {
    start: u32,
    instructions: &'a [(u32, Decoded)],
    helpers: Helpers,
    fast: bool,
    fastmem: bool,
    count_yield_hints: bool,
    linked: &'a dyn Fn(u32) -> Option<u64>,
    /// First pass: record the cache uses (`Emitter::uses`)
    count_uses: bool,
    planned: &'a UsePlan,
    /// The loads seen before every later one (`acquire::deciding_loads`), by instruction;
    /// empty: none
    acquire_loads: &'a [bool],
    keep_flushed_at_heads: bool,
    has_scalar_float: bool,
    has_vector: bool,
    float_mode: FloatMode,
}

/// What one translation pass made
struct Pass {
    translation: Option<Translation>,
    uses: Option<Vec<CacheUse>>,
    /// Interpreter handlers called inside loops (`Emitter::fallbacks`)
    fallbacks: usize,
    /// What branches back did not bring to each loop head (`Emitter::lost_at_heads`)
    lost_at_heads: Vec<(FlushedVectors, bool)>,
}

fn begin_pass<'a>(
    asm: &'a mut Assembler,
    loop_heads: &'a mut [LoopHead],
    options: &PassOptions<'a>,
) -> Emitter<'a> {
    // A forward branch must never see a label or register state from an earlier pass.
    for head in loop_heads.iter_mut() {
        head.entry = None;
    }
    // The analysis pass discards the code. Load forwarding affects only the
    // emitted words, never the guest operands recorded by note_use.
    if !options.count_uses && FORWARD_STATE.with(|on| *on) {
        // With fastmem guest memory is reached through SPARE: stores there and to CONTEXT
        // scratch never hit `ThreadState`
        asm.forward_state(
            host::STATE,
            if options.fastmem {
                host::SPARE
            } else {
                host::PHYSICAL
            },
            Some(host::CONTEXT),
        );
    }
    let mut snapshots = SPARE_SNAPSHOTS.take();
    let count = options.instructions.len();
    Emitter {
        helpers: options.helpers,
        fast: options.fast,
        fastmem: options.fastmem,
        count_yield_hints: options.count_yield_hints,
        fault_sites: Vec::new(),
        end: None,
        linked: options.linked,
        exit_code: asm.label(),
        exit_one: asm.label(),
        epilogue: asm.label(),
        return_zero: asm.label(),
        far_jumps: Vec::new(),
        pending_links: Vec::new(),
        cold_start: 0,
        cache: std::mem::take(&mut snapshots.live),
        vscr_flush_ready: false,
        flushed_vrs: FlushedVectors::default(),
        quiet_vrs: FlushedVectors::default(),
        prequieted_vrs: FlushedVectors::default(),
        last_cr_flags: None,
        has_scalar_float: options.has_scalar_float,
        has_vector: options.has_vector,
        in_stub: false,
        conditional_depth: 0,
        cache_tick: 0,
        start: options.start,
        loop_heads,
        pc: options.start,
        uses: options.count_uses.then(|| Vec::with_capacity(count)),
        planned: options.planned,
        acquire_loads: options.acquire_loads,
        keep_flushed_at_heads: options.keep_flushed_at_heads,
        lost_at_heads: Vec::new(),
        starts: Vec::with_capacity(if options.count_uses { 0 } else { count }),
        float_mode: options.float_mode,
        fallbacks: 0,
        slow: std::mem::take(&mut snapshots.paths),
        snapshots,
        memory_words: 0,
        memory_accesses: 0,
        main_words: 0,
        asm,
    }
}

fn translate_pass(
    asm: &mut Assembler,
    loop_heads: &mut [LoopHead],
    options: PassOptions<'_>,
) -> Pass {
    let mut emitter = begin_pass(asm, loop_heads, &options);
    emitter.mark_entry();
    emitter.float_mode_at_entry();
    for (index, (word, decoded)) in options.instructions.iter().enumerate() {
        let pc = options.start.wrapping_add(4 * index as u32);
        // A loop head: a branch back from later in the block jumps here (bound with nothing
        // assumed about host registers, `Assembler::bind`)
        emitter.pc = pc;
        if let Some(at) = emitter.loop_heads.iter().position(|head| head.head == pc) {
            emitter.enter_loop_head(at);
        }
        debug_assert!(emitter.end.is_none());
        if !options.count_uses {
            emitter.starts.push(emitter.asm.code.len() as u32);
        }
        emitter.instruction(decoded, *word, pc, index);
    }
    // Only the final pass needs exit code, fault handlers and relocations.
    let uses = emitter.uses.take();
    let fallbacks = emitter.fallbacks;
    let lost_at_heads = std::mem::take(&mut emitter.lost_at_heads);
    let translation = if options.count_uses || !lost_at_heads.is_empty() {
        emitter.recycle();
        emitter.asm.restart();
        None
    } else {
        Some(emitter.into_translation(options.instructions.len()))
    };
    Pass {
        translation,
        uses,
        fallbacks,
        lost_at_heads,
    }
}

impl Emitter<'_> {
    fn into_translation(mut self, count: usize) -> Translation {
        // Fall through at the page or block limit and after a handler that returns normally.
        let end = self
            .end
            .take()
            .unwrap_or_else(|| BlockEnd::Jump(self.start.wrapping_add(4 * count as u32)));
        self.finish_block(count, end);
        self.recycle();
        let fault_sites = self
            .fault_sites
            .into_iter()
            .map(|(access, resume)| (access, self.asm.position(resume).expect("slow path bound")))
            .collect();
        let (code, branches) = std::mem::take(self.asm).finish_with_branches();
        Translation {
            code,
            branches,
            fault_sites,
            instructions: count,
            far_jumps: self.far_jumps,
            pending_links: self.pending_links,
            cold_start: self.cold_start,
            main_words: self.main_words,
            memory_words: self.memory_words,
            memory_accesses: self.memory_accesses,
            starts: self.starts,
        }
    }
}

fn reset_fpcr_mode(asm: &mut Assembler) {
    use host::{CALL, CONSTANT};
    let done = asm.label();
    asm.emit(arm64::mrs_fpcr(CALL));
    asm.emit(arm64::ubfx(
        true,
        CONSTANT,
        CALL,
        arm64::FPCR_MODE_SHIFT,
        arm64::FPCR_MODE_WIDTH,
    ));
    asm.compare_zero_to(CONSTANT, false, false, done);
    asm.emit(
        arm64::logic_imm(true, arm64::Logic::And, CALL, CALL, !arm64::FPCR_MODE_MASK)
            .expect("FPCR mode mask is a contiguous bitmask immediate"),
    );
    asm.emit(arm64::msr_fpcr(CALL));
    asm.bind(done);
}

pub(super) fn frame_registers(
    tables: &crate::memory::FastTables,
    count: u64,
    limit: u64,
) -> [u64; 3] {
    let fastmem = !tables.fastmem.is_null();
    let (first, second) = if fastmem && *COUNTER_IN_REGISTER {
        (count, limit)
    } else {
        (tables.pages as u64, tables.physical as u64)
    };
    let third = if fastmem {
        u64::from(LOOKUP_MULTIPLIER)
    } else {
        tables.code_pages as u64
    };
    [first, second, third]
}

pub(super) fn shared_frame() -> (Vec<u32>, usize) {
    use host::*;
    let mut asm = Assembler::default();
    asm.emit(arm64::stp_pre(FP, LR, -FRAME_BYTES));
    asm.emit(arm64::mov_sp(FP, SP));
    asm.emit(arm64::stp(STATE, CONTEXT, 16));
    asm.emit(arm64::stp(PAGES, PHYSICAL, 32));
    asm.emit(arm64::stp(CODE_PAGES, ADDRESS, 48));
    asm.emit(arm64::stp(LOOKUP, SPARE, 64));
    asm.emit(arm64::stp(GPR1, GPR31, 80));
    for (index, &(a, b)) in SAVED_VECTOR_PAIRS.iter().enumerate() {
        asm.emit(arm64::stp_double(
            a,
            b,
            GENERAL_SAVE_BYTES + 16 * index as i32,
        ));
    }
    asm.emit(arm64::mov(STATE, 0));
    asm.emit(arm64::mov(CONTEXT, 1));
    asm.emit(arm64::ldp_from(
        PAGES,
        PHYSICAL,
        CONTEXT,
        CONTEXT_FRAME_REGISTERS as i32,
    ));
    asm.emit(arm64::ldr_x(
        CODE_PAGES,
        CONTEXT,
        CONTEXT_FRAME_REGISTERS + 16,
    ));
    asm.emit(arm64::ldr_x(LOOKUP, CONTEXT, CONTEXT_LOOKUP));
    asm.emit(arm64::ldr_x(SPARE, CONTEXT, CONTEXT_FASTMEM));
    asm.emit(arm64::ldr_x(GPR1, STATE, gpr(1)));
    asm.emit(arm64::ldr_x(GPR31, STATE, gpr(31)));
    asm.emit(arm64::br(2));
    let exit = asm.code.len();
    reset_fpcr_mode(&mut asm);
    for (index, &(a, b)) in SAVED_VECTOR_PAIRS.iter().enumerate() {
        asm.emit(arm64::ldp_double(
            a,
            b,
            GENERAL_SAVE_BYTES + 16 * index as i32,
        ));
    }
    asm.emit(arm64::ldp(GPR1, GPR31, 80));
    asm.emit(arm64::ldp(LOOKUP, SPARE, 64));
    asm.emit(arm64::ldp(CODE_PAGES, ADDRESS, 48));
    asm.emit(arm64::ldp(PAGES, PHYSICAL, 32));
    asm.emit(arm64::ldp(STATE, CONTEXT, 16));
    asm.emit(arm64::ldp_post(FP, LR, FRAME_BYTES));
    asm.emit(arm64::ret());
    (asm.finish(), exit * arm64::INSTRUCTION_BYTES)
}

impl Emitter<'_> {
    fn emit(&mut self, word: u32) {
        self.asm.emit(word);
    }

    /// Sets up a loop preheader and binds its backward-branch target label (`LoopEntry::label`):
    /// loads the loop's bound registers into host registers and records the head's statically
    /// proven flushed/quiet invariants.
    fn enter_loop_head(&mut self, at: usize) {
        self.last_cr_flags = None;
        self.flush_cache();
        self.cache.clear();
        // Quieted only in the host registers just dropped: the state still has the guest's NaNs
        self.quiet_vrs = self.quiet_vrs.missing_from(&self.prequieted_vrs);
        self.prequieted_vrs.forget_all();
        if self.keep_flushed_at_heads {
            let head = &self.loop_heads[at];
            if head.unkept_ready {
                self.vscr_flush_ready = false;
            }
            self.flushed_vrs = self.flushed_vrs.missing_from(&head.unkept);
            self.quiet_vrs = self.quiet_vrs.missing_from(&head.unkept);
        } else {
            self.vscr_flush_ready = false;
            self.flushed_vrs.forget_all();
            self.quiet_vrs.forget_all();
        }
        let head = &self.loop_heads[at];
        let prequiet = head.prequiet.missing_from(&head.unkept);
        let flush_ready = self.vscr_flush_ready;
        for i in 0..head.bound.len() {
            let (host, register, written) = self.loop_heads[at].bound[i];
            self.emit(cache_load(host, register));
            self.maybe_prequiet_loop_vr(prequiet, host, register, written);
            self.cache_tick += 1;
            self.cache.push(Cached {
                host,
                guest: register,
                dirty: written,
                used: self.cache_tick,
            });
        }
        let label = self.asm.label();
        self.asm.bind(label);
        self.loop_heads[at].entry = Some(LoopEntry {
            label,
            flushed: self.flushed_vrs,
            quiet: self.quiet_vrs,
            flush_ready,
        });
    }

    fn maybe_prequiet_loop_vr(
        &mut self,
        prequiet: FlushedVectors,
        host: Reg,
        register: usize,
        written: bool,
    ) {
        if !self.keep_flushed_at_heads || written || register < VR_GUEST_BASE {
            return;
        }
        let vr = register - VR_GUEST_BASE;
        if prequiet.holds(vr) && !self.quiet_vrs.holds(vr) {
            self.quiet_nan_lanes(host, host);
            self.quiet_vrs.mark(vr);
            self.prequieted_vrs.mark(vr);
        }
    }

    fn mark_entry(&mut self) {
        use host::CALL;
        // Code-use journal: every entry, chained or not, clears the block's byte (scratch
        // CALL is free here: nothing is live at a block's entry)
        if self.helpers.usage_mark != 0 {
            self.asm.load_constant(true, CALL, self.helpers.usage_mark);
            self.emit(arm64::strb(arm64::ZR, CALL, 0));
        }
    }

    /// At block entry (including chained entries): configure FPCR[24:22] for `self.float_mode`.
    fn float_mode_at_entry(&mut self) {
        match self.float_mode {
            FloatMode::None => {}
            FloatMode::Scalar => self.emit_fpcr_scalar_rounding(),
            FloatMode::VectorHardware => self.emit_fpcr_vector_from_vscr(),
            FloatMode::Default => self.emit_reset_fpcr_mode(),
        }
    }

    /// Clears FPCR[24:22] (`FZ` and `RMode`) when non-zero (Rust and default-rounding blocks run
    /// with IEEE round-to-nearest and denormals intact). Clobbers `CALL` and `CONSTANT`.
    fn emit_reset_fpcr_mode(&mut self) {
        reset_fpcr_mode(self.asm);
    }

    /// Sets FPCR[24:22] = `CONSTANT[2:0]`, skipping the serializing `msr fpcr` (~30 ns) when the
    /// 3 mode bits already match. Clobbers `CALL` and `CONSTANT`.
    fn emit_set_fpcr_mode_from_constant(&mut self) {
        use host::{CALL, CONSTANT};
        let done = self.asm.label();
        self.emit(arm64::mrs_fpcr(CALL));
        self.emit(arm64::ubfx(
            true,
            CALL,
            CALL,
            arm64::FPCR_MODE_SHIFT,
            arm64::FPCR_MODE_WIDTH,
        ));
        self.emit(arm64::logic_reg(
            false,
            arm64::Logic::Eor,
            false,
            CALL,
            CALL,
            CONSTANT,
        ));
        self.asm.compare_zero_to(CALL, false, false, done);
        self.emit(arm64::mrs_fpcr(CALL));
        self.emit(arm64::bfi(
            true,
            CALL,
            CONSTANT,
            arm64::FPCR_MODE_SHIFT,
            arm64::FPCR_MODE_WIDTH,
        ));
        self.emit(arm64::msr_fpcr(CALL));
        self.asm.bind(done);
    }

    /// FPCR[24:22] = (FZ=0, RMode=arm_rmode(FPSCR[RN])). Clobbers `CALL` and `CONSTANT`.
    pub(super) fn emit_fpcr_scalar_rounding(&mut self) {
        use host::{CALL, CONSTANT, STATE};
        // PowerPC FPSCR[RN] (00=RN, 01=RZ, 10=RP, 11=RM) -> ARM64 FPCR.RMode (00=RN, 11=RZ,
        // 01=RP, 10=RM), packed 2 bits per RN in 0b10_01_11_00 = 0x9C.
        const PPC_TO_ARM_RMODE: u32 = 0b10_01_11_00;
        self.emit(arm64::ldr_w(CONSTANT, STATE, float::fpscr()));
        self.emit(arm64::ubfx(false, CONSTANT, CONSTANT, 0, 2));
        self.emit(arm64::lsl(false, CONSTANT, CONSTANT, 1));
        self.emit(arm64::movz(true, CALL, PPC_TO_ARM_RMODE, 0));
        self.emit(arm64::lsrv(true, CONSTANT, CALL, CONSTANT));
        self.emit(arm64::ubfx(true, CONSTANT, CONSTANT, 0, 2));
        self.emit_set_fpcr_mode_from_constant();
    }

    /// FPCR[24:22] = (FZ=VSCR[NJ], RMode=0). Clobbers `CALL` and `CONSTANT`.
    fn emit_fpcr_vector_from_vscr(&mut self) {
        use host::{CONSTANT, STATE};
        self.emit(arm64::ldr_w(CONSTANT, STATE, vector::vscr()));
        self.emit(arm64::ubfx(
            false,
            CONSTANT,
            CONSTANT,
            vector::VSCR_NON_JAVA_BIT,
            1,
        ));
        self.emit(arm64::lsl(false, CONSTANT, CONSTANT, 2));
        self.emit_set_fpcr_mode_from_constant();
    }

    /// Adds the block's instructions to the retired count and returns 0; then the shared
    /// epilogue and exits, then the slow paths.
    fn finish_block(&mut self, count: usize, end: BlockEnd) {
        use host::*;
        // Every way out of the block from here: the state holds every register
        self.flush_cache();
        self.main_words = self.asm.code.len();
        let retired_now = self.add_retired(count);
        // Chain below the limit when the target is compiled. A code write sets the limit
        // to 0 with `stop_chaining`.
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
                flag,
            } => {
                let taken_way = self.asm.label();
                flag.branch(self.asm, true, taken_way);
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
                flag.branch(self.asm, true, taken_way);
                self.set_pc(not_taken);
                self.asm.b_to(done);
                self.asm.bind(taken_way);
                self.set_pc(taken);
                self.asm.b_to(done);
            }
            BlockEnd::Branch {
                taken,
                not_taken,
                flag,
            } => {
                let targets = (taken, not_taken);
                let (taken, not_taken) = (taken.and_then(self.linked), (self.linked)(not_taken));
                if taken.is_none() && not_taken.is_none() && LATE_LINKS.with(|on| *on) {
                    // Neither target translated yet: a link site for each, falling through
                    // to the lookup (the pc is in the state already). The shared cache links
                    // every target this way, to unlink it again when the target's part of
                    // the code memory is dropped (`shared`)
                    let (taken, not_taken) = targets;
                    let other = self.asm.label();
                    flag.branch(self.asm, false, other);
                    if let Some(taken) = taken {
                        self.jump_to_block(taken);
                    }
                    self.lookup_next(done);
                    self.asm.bind(other);
                    self.jump_to_block(not_taken);
                } else if taken.is_some() || not_taken.is_some() {
                    let other = self.asm.label();
                    flag.branch(self.asm, false, other);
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
        if self.counter_in_register() {
            self.emit(arm64::str_x(RETIRED, STATE, retired()));
        }
        self.emit(arm64::ldr_x(CALL, CONTEXT, CONTEXT_RETURN_ADDRESS));
        self.emit(arm64::br(CALL));
        // Helper codes 1 (branched: the block's work is done) → 0, 2 (exit) → 1
        self.asm.bind(self.exit_code);
        self.emit(arm64::sub_imm(true, 0, 0, 1));
        self.asm.b_to(self.epilogue);
        self.asm.bind(self.exit_one);
        self.emit(arm64::movz(true, 0, 1, 0));
        self.asm.b_to(self.epilogue);
        self.in_stub = true;
        self.cold_start = self.asm.code.len();
        let mut counts = [0; 2];
        for path in &self.slow {
            if let Slow::Access { access, .. } = path {
                counts[usize::from(access.store)] += 1;
            }
        }
        let [reads, writes] = counts;
        let read_stub = (reads > 1).then(|| self.access_stub(self.helpers.read));
        let write_stub = (writes > 1).then(|| self.access_stub(self.helpers.write));
        let mut paths = std::mem::take(&mut self.slow);
        for path in paths.drain(..) {
            self.slow_path(path, read_stub, write_stub);
        }
        self.slow = paths;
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

    /// Directly into a translated block for good: only for a JIT that drops
    /// blocks all together with the code memory (`Jit::flush`). The shared cache drops parts
    /// of it and links through `pending_links` alone (its `linked` answers none).
    /// A single B, patched when the block is installed (the code arena is 64 MiB, within
    /// B's ±128 MiB): it was a 64-bit constant (four moves) and BR on every chained jump
    fn jump_to_entry(&mut self, entry: u64) {
        let at = self.asm.code.len();
        self.emit(arm64::b(0));
        self.far_jumps.push((at, entry));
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

    fn recycle(&mut self) {
        let mut spare = std::mem::take(&mut self.snapshots);
        self.cache.clear();
        self.slow.clear();
        spare.live = std::mem::take(&mut self.cache);
        spare.paths = std::mem::take(&mut self.slow);
        spare.saved.clear();
        spare.known.clear();
        SPARE_SNAPSHOTS.set(spare);
    }

    /// The analysis pass never emits stubs. An entry saves only dirty assignments,
    /// while a join reloads every register, including ones live across a helper.
    fn save_registers(&mut self, dirty_only: bool) -> Range<usize> {
        if self.uses.is_some() {
            return 0..0;
        }
        let start = self.snapshots.saved.len();
        for c in &self.cache {
            if !dirty_only || c.dirty {
                self.snapshots.saved.push((c.host, c.guest));
            }
        }
        start..self.snapshots.saved.len()
    }

    fn slow_entry(&mut self) -> SlowEntry {
        SlowEntry {
            label: self.asm.label(),
            dirty: self.save_registers(true),
        }
    }

    fn bind_join(&mut self) -> JoinState {
        let label = self.asm.label();
        self.asm.bind(label);
        JoinState {
            label,
            cache: self.save_registers(false),
            flush_ready: self.vscr_flush_ready,
            prequieted: self.prequieted_vrs,
        }
    }

    /// In a stub: reloads what the fast path expects at `join` after a `BLR` helper call: the
    /// VSCR flush constants, then the cached registers and the registers it knew (`known`).
    /// The constants first: they are made in the scratch registers A and B, which may be among
    /// the known ones (a guest register loaded for an address). Made last, they once left
    /// FLT_MIN's bits (0x00800000) where the next store took its base register from.
    fn reload_for_join(&mut self, state: &JoinState, known: Range<usize>) {
        if state.flush_ready {
            self.emit_flush_constants();
        }
        for at in state.cache.clone() {
            let (host, guest) = self.snapshots.saved[at];
            self.emit(cache_load(host, guest));
            if guest >= VR_GUEST_BASE && state.prequieted.holds(guest - VR_GUEST_BASE) {
                self.quiet_nan_lanes(host, host);
            }
        }
        for held in &self.snapshots.known[known] {
            self.asm.emit(held.reload(host::STATE));
        }
    }

    fn bind_slow_entry(&mut self, entry: SlowEntry) {
        self.asm.bind(entry.label);
        for &(host, guest) in &self.snapshots.saved[entry.dirty] {
            self.asm.emit(cache_store(host, guest));
        }
    }

    fn reload_cached_gprs(&mut self) {
        self.emit(arm64::ldr_x(host::GPR1, host::STATE, gpr(1)));
        self.emit(arm64::ldr_x(host::GPR31, host::STATE, gpr(31)));
    }

    /// Use a bitmask immediate when possible, otherwise materialize the constant in B.
    fn logic_constant(&mut self, wide: bool, op: Logic, d: Reg, s: Reg, imm: u64) {
        use host::B;
        if let Some(instruction) = arm64::logic_imm(wide, op, d, s, imm) {
            self.emit(instruction);
        } else {
            self.asm.load_constant(wide, B, imm);
            self.emit(arm64::logic_reg(wide, op, false, d, s, B));
        }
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
        // Rust runs with FPCR[24:22] clear; scalar/hardware-flush blocks restore their mode
        // after returning (including any FPSCR[RN] change made by mtfs*).
        self.emit_reset_fpcr_mode();
        self.emit(arm64::mov(0, host::CONTEXT));
        self.asm.load_constant(true, host::CALL, helper);
        self.emit(arm64::blr(host::CALL));
        match self.float_mode {
            FloatMode::Scalar => self.emit_fpcr_scalar_rounding(),
            FloatMode::VectorHardware => self.emit_fpcr_vector_from_vscr(),
            FloatMode::None | FloatMode::Default => {}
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
        self.fastmem && *COUNTER_IN_REGISTER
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

    /// CTR into `d` (from its cache register when it has one)
    fn load_ctr(&mut self, d: Reg) {
        match self.cached(CTR_GUEST, true, false) {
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
        // EQ maps to 0, GT to 1 and LT to 2. Shift the EQ field bit into place.
        self.emit(arm64::cset(C, if signed { cond::LT } else { cond::LO }));
        self.emit(arm64::cinc(C, C, cond::NE));
        self.emit(arm64::movz(false, E, 2, 0));
        self.emit(arm64::lslv(true, C, E, C));
        self.emit(arm64::ldrb(E, STATE, summary_overflow()));
        self.emit(arm64::add_reg(false, C, C, E, 0));
        self.set_cr_field(field, C);
        self.last_cr_flags = Some(LiveCrFlags { field, signed });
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
        self.asm.compare_zero_to(A, true, false, entry.label);
        self.emit(arm64::ldar(true, A, A));
        self.emit(arm64::cmp_reg(true, A, B));
        self.asm.b_cond_to(cond::NE, entry.label);
        self.slow.push(Slow::Refetch {
            entry,
            next: pc.wrapping_add(4),
            retired: index + 1,
        });
    }

    // Instructions

    fn instruction(&mut self, decoded: &Decoded, word: u32, pc: u32, index: usize) {
        use host::*;
        let prev_cr_flags = self.last_cr_flags.take();
        // Traced instructions note their registers in the handler call (`super::trace`)
        if super::trace::traced(pc) {
            self.fallback(decoded, word, pc, index);
            if decoded.mnemonic == "isync" {
                self.instruction_sync_guard(pc, index);
            }
            return;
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
                self.logic_constant(true, op, d, s, imm);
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
                self.commit_recorded(d, ra(word), rc);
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
                self.commit_recorded(d, ra(word), rc);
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
                self.commit_recorded(d, rt(word), rc);
            }
            "divw" | "divd" | "divwu" | "divdu" if !oe => self.divide(decoded.mnemonic, word, rc),
            "mullw" | "mulld" | "mulhw" if !oe => self.multiply(decoded.mnemonic, word, rc),
            "mulhwu" | "mulhd" | "mulhdu" => self.multiply(decoded.mnemonic, word, rc),
            "rlwinm" | "rldicl" | "rldicr"
                if decoded.mnemonic != "rlwinm" || mb5(word) <= me5(word) =>
            {
                let (wide, amount, low, width) = match decoded.mnemonic {
                    "rldicl" => (true, sh6(word), 0, 64 - mb6(word)),
                    "rldicr" => (true, sh6(word), 63 - mb6(word), mb6(word) + 1),
                    _ => (false, sh5(word), 31 - me5(word), me5(word) - mb5(word) + 1),
                };
                let s = self.src(rt(word), A);
                let d = self.dst(ra(word), A);
                if let Some(op) = arm64::rotate_mask(wide, d, s, amount, low, width) {
                    self.emit(op);
                } else {
                    let rotated = if amount == 0 {
                        s
                    } else {
                        let size = if wide { 64 } else { 32 };
                        self.emit(arm64::ror(wide, d, s, size - amount));
                        d
                    };
                    let mask = ((1u64 << width) - 1) << low;
                    self.emit(arm64::logic_imm(wide, Logic::And, d, rotated, mask).unwrap());
                }
                self.commit_recorded(d, ra(word), rc);
            }
            "rlwinm" => {
                // The low word replicated in both halves, rotated, masked (interpreter `rotate`)
                let s = self.src(rt(word), A);
                let d = self.dst(ra(word), A);
                self.replicate_low_word(d, s);
                let amount = sh5(word);
                if amount != 0 {
                    self.emit(arm64::ror(true, d, d, 64 - amount));
                }
                self.asm
                    .load_constant(true, B, mask64(mb5(word) + 32, me5(word) + 32));
                self.emit(arm64::logic_reg(true, Logic::And, false, d, d, B));
                self.commit_recorded(d, ra(word), rc);
            }
            "cmpi" | "cmpli" | "cmp" | "cmpl" => {
                let wide = word & COMPARE_DOUBLEWORD != 0;
                let signed = matches!(decoded.mnemonic, "cmpi" | "cmp");
                let a = self.src(ra(word), A);
                self.compare_operand(wide, decoded.mnemonic, word, a);
                self.compare_field(crfd(word), signed);
            }
            "sradi" => {
                // CA: a negative source lost 1 bits (interpreter
                // `shift_right_algebraic_doubleword`); E = the bits shifted out, at the top
                let amount = sh6(word);
                let s = self.src(rt(word), A);
                if amount == 0 {
                    self.emit(arm64::mov(E, ZR));
                } else {
                    self.emit(arm64::lsl(true, E, s, 64 - amount));
                }
                let d = self.dst(ra(word), A);
                self.emit(arm64::asr_x(d, s, amount));
                self.finish_sra(d, E, ra(word), rc);
            }
            "sraw" | "srad" => self.shift_right_algebraic(decoded.mnemonic == "srad", word, rc),
            "srawi" => {
                // SBFM shifts the low word and sign-extends the result in one step.
                let amount = sh5(word);
                let s = self.src(rt(word), A);
                let d = self.dst(ra(word), A);
                if amount == 0 {
                    self.emit(arm64::strb(ZR, STATE, carry()));
                } else {
                    self.emit(arm64::tst_w(s, 0, amount));
                    self.emit(arm64::lsr(false, C, s, 31));
                    self.emit(arm64::csel(false, C, C, ZR, cond::NE));
                    self.emit(arm64::strb(C, STATE, carry()));
                }
                self.emit(arm64::sbfm(true, d, s, amount, 31));
                self.commit_recorded(d, ra(word), rc);
            }
            "slw" | "srw" | "sld" | "srd" => {
                // The next count bit above ARM's modulo shift range forces zero.
                let wide = matches!(decoded.mnemonic, "sld" | "srd");
                let s = self.src(rt(word), A);
                let count = self.src(rb(word), B);
                let d = self.dst(ra(word), A);
                self.emit(arm64::tst_w(count, if wide { 6 } else { 5 }, 1));
                self.emit(if matches!(decoded.mnemonic, "slw" | "sld") {
                    arm64::lslv(wide, d, s, count)
                } else {
                    arm64::lsrv(wide, d, s, count)
                });
                self.emit(arm64::csel(wide, d, d, ZR, cond::EQ));
                self.commit_recorded(d, ra(word), rc);
            }
            "rldimi" | "rlwimi" => {
                let inserted = self.src(rt(word), A);
                let base = self.src(ra(word), C);
                let (amount, mask) = if decoded.mnemonic == "rldimi" {
                    let amount = sh6(word);
                    self.emit(arm64::mov(E, inserted));
                    (amount, mask64(mb6(word), 63 - amount))
                } else {
                    self.replicate_low_word(E, inserted);
                    (sh5(word), mask64(mb5(word) + 32, me5(word) + 32))
                };
                if amount != 0 {
                    self.emit(arm64::ror(true, E, E, 64 - amount));
                }
                self.asm.load_constant(true, B, mask);
                self.emit(arm64::logic_reg(true, Logic::And, false, E, E, B));
                self.emit(arm64::logic_reg(true, Logic::And, true, D, base, B));
                self.emit(arm64::logic_reg(true, Logic::Orr, false, E, E, D));
                let d = self.dst(ra(word), A);
                if d != E {
                    self.emit(arm64::mov(d, E));
                }
                self.commit_recorded(d, ra(word), rc);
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
                // 32-bit mode: CA is the carry out of the low words. The immediate does not
                // fit the fast CMN/CMP form above.
                let a = self.src(ra(word), A);
                self.asm.load_constant(true, B, simm16(word) as u64);
                let d = self.dst(rt(word), C);
                if decoded.mnemonic == "subfic" {
                    // !RA + imm + 1 = imm - RA, carrying when imm >= RA (unsigned words).
                    // Flags first: the result register may be one of the sources.
                    self.emit(arm64::subs_w(E, B, a));
                    self.emit(arm64::sub_reg(true, d, B, a));
                } else {
                    self.emit(arm64::adds_w(E, a, B));
                    self.emit(arm64::add_reg(true, d, a, B, 0));
                }
                self.emit(arm64::cset(E, cond::HS));
                self.emit(arm64::strb(E, STATE, carry()));
                self.commit(d, rt(word));
                if decoded.mnemonic == "addic." {
                    self.record(d);
                }
            }
            "subfc" | "subfe" | "addze" | "addme" | "addc" | "adde" | "subfze" | "subfme"
                if !oe =>
            {
                // 32-bit mode, as addic: CA is the carry out of the low words. subfc: RB - RA
                // (!RA + RB + 1); subfe: !RA + RB + CA; addze: RA + CA; addme: RA + CA - 1
                // (RA + all ones + CA); addc: RA + RB; adde: RA + RB + CA; subfze: !RA + CA;
                // subfme: !RA + all ones + CA (interpreter `add_form`). The host C flag
                // carries CA in (AArch64 SBC is Rn - Rm - !C = Rn + !Rm + C, as PowerPC's).
                // The 64-bit result is built in E before the destination register is chosen,
                // so the destination may be a source. Flag-setting ops run while C still
                // holds the incoming CA; the plain ADC/SBC/SUB leave that flag alone.
                let extended = !matches!(decoded.mnemonic, "subfc" | "addc");
                if extended {
                    self.emit(arm64::ldrb(D, STATE, carry()));
                    // C = (D >= 1) = CA
                    self.emit(arm64::cmp_imm(false, D, 1));
                }
                let a = self.src(ra(word), A);
                if matches!(decoded.mnemonic, "subfze" | "subfme") {
                    // B = !RA (MVN, ORN and the move leave the flags: CA still in C)
                    self.emit(arm64::logic_reg(true, Logic::Orr, true, B, ZR, a));
                    let addend = if decoded.mnemonic == "subfme" {
                        self.asm.load_constant(true, C, u64::MAX);
                        C
                    } else {
                        ZR
                    };
                    self.emit(arm64::adc(true, false, E, B, addend));
                    self.emit(arm64::adc(false, true, D, B, addend));
                } else if decoded.mnemonic == "addze" {
                    self.emit(arm64::adc(true, false, E, a, ZR));
                    self.emit(arm64::adc(false, true, D, a, ZR));
                } else if decoded.mnemonic == "addme" {
                    // MOVZ leaves the flags: CA still in C
                    self.asm.load_constant(true, B, u64::MAX);
                    self.emit(arm64::adc(true, false, E, a, B));
                    self.emit(arm64::adc(false, true, D, a, B));
                } else if matches!(decoded.mnemonic, "addc" | "adde") {
                    let b = self.src(rb(word), C);
                    if extended {
                        self.emit(arm64::adc(true, false, E, a, b));
                        self.emit(arm64::adc(false, true, D, a, b));
                    } else {
                        self.emit(arm64::adds_w(D, a, b));
                        self.emit(arm64::add_reg(true, E, a, b, 0));
                    }
                } else {
                    let b = self.src(rb(word), C);
                    if extended {
                        self.emit(arm64::sbc(true, false, E, b, a));
                        self.emit(arm64::sbc(false, true, D, b, a));
                    } else {
                        self.emit(arm64::subs_w(D, b, a));
                        self.emit(arm64::sub_reg(true, E, b, a));
                    }
                }
                self.emit(arm64::cset(D, cond::HS));
                self.emit(arm64::strb(D, STATE, carry()));
                let d = self.dst(rt(word), A);
                if d != E {
                    self.emit(arm64::mov(d, E));
                }
                self.commit_recorded(d, rt(word), rc);
            }
            "mulli" => {
                let a = self.src(ra(word), A);
                let d = self.dst(rt(word), A);
                self.asm.load_constant(true, B, simm16(word) as u64);
                self.emit(arm64::mul(true, d, a, B));
                self.commit(d, rt(word));
            }
            "cntlzw" | "cntlzd" => {
                let s = self.src(rt(word), A);
                let d = self.dst(ra(word), A);
                self.emit(if decoded.mnemonic == "cntlzd" {
                    arm64::clz_x(d, s)
                } else {
                    arm64::clz_w(d, s)
                });
                self.commit_recorded(d, ra(word), rc);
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
                // both halves, rotated left (right by 64 - amount), masked. The amount is
                // copied out before the destination register is chosen: it may be RB itself.
                let source = self.src(rt(word), A);
                let count = self.src(rb(word), D);
                self.emit(arm64::ubfx(false, E, count, 0, WORD_ROTATE_BITS));
                self.emit(arm64::sub_reg(true, E, ZR, E));
                let d = self.dst(ra(word), C);
                self.replicate_low_word(d, source);
                self.emit(arm64::rorv(d, d, E));
                self.asm
                    .load_constant(true, B, mask64(mb5(word) + 32, me5(word) + 32));
                self.emit(arm64::logic_reg(true, Logic::And, false, d, d, B));
                self.commit_recorded(d, ra(word), rc);
            }
            "mfcr" => self.read_cr_fields(rt(word), u32::MAX),
            "mfocrf" => self.read_cr_fields(rt(word), nibble_field_mask(field(word, 12, 8))),
            "mtcrf" | "mtocrf" => {
                self.write_cr_fields(rt(word), nibble_field_mask(field(word, 12, 8)))
            }
            "crand" | "cror" | "crxor" | "crnand" | "crnor" | "creqv" | "crandc" | "crorc" => {
                self.cr_logic(decoded.mnemonic, word);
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
            "mftb" | "mfspr" if crate::state::TimeBaseSpr::from_spr(spr(word)).is_some() => {
                let reg = crate::state::TimeBaseSpr::from_spr(spr(word)).unwrap();
                self.emit_read_time_base(rt(word), reg);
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
            }
            "bc" | "bclr" | "bcctr" => {
                // A bc to a known target without linking: a side exit, the block goes on
                if decoded.mnemonic == "bc" && !bit31(word) && SIDE_EXITS.with(|on| *on) {
                    self.side_exit_branch(word, pc, index, prev_cr_flags);
                } else {
                    self.branch_conditional(decoded.mnemonic, word, pc);
                }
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
            self.quiet_vrs.forget_all();
            self.prequieted_vrs.forget_all();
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
        self.load_gpr(A, ra(word));
        self.asm.load_constant(true, B, simm16(word) as i64 as u64);
        self.emit(arm64::cmp_reg(wide, A, B));
        for (bit, condition) in CONDITIONS {
            if conditions & bit != 0 {
                self.asm.b_cond_to(condition, entry.label);
            }
        }
        let join = self.bind_join();
        self.push_handler_slow(entry, join, handler, word, pc, index, Vec::new(), None);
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
        if self.fastmem {
            // Through the fastmem view (PAGES / PHYSICAL may hold the retired count and limit,
            // `counter_in_register`): unmapped and protected pages (code, GPU resources)
            // fault at the first store, before anything is written (the block never crosses
            // a page), and go to the handler
            self.emit(arm64::add_reg(true, B, SPARE, ADDRESS, 0));
            self.emit(arm64::movi(0, 0, 0));
            for offset in (0..bytes).step_by(16) {
                if offset == 0 {
                    self.fault_sites.push((self.asm.code.len(), entry.label));
                }
                self.emit(arm64::str_q(0, B, offset));
            }
        } else {
            self.translate_page_table([A, B, C, D], true, 1, entry.label);
            self.emit(arm64::add_reg(true, B, PHYSICAL, B, 0));
            self.emit(arm64::movi(0, 0, 0));
            for offset in (0..bytes).step_by(16) {
                self.emit(arm64::str_q(0, B, offset));
            }
        }
        let join = self.bind_join();
        self.push_handler_slow(entry, join, handler, word, pc, index, Vec::new(), None);
    }

    fn multiply(&mut self, mnemonic: &str, word: u32, rc: bool) {
        use host::*;
        let a = self.src(ra(word), A);
        let b = self.src(rb(word), B);
        let d = self.dst(rt(word), A);
        match mnemonic {
            "mulld" => self.emit(arm64::mul(true, d, a, b)),
            "mullw" => self.emit(arm64::smull(d, a, b)),
            "mulhd" => self.emit(arm64::smulh(d, a, b)),
            "mulhdu" => self.emit(arm64::umulh(d, a, b)),
            // Extract the high word with the extension required by each form.
            "mulhw" => {
                self.emit(arm64::smull(d, a, b));
                self.emit(arm64::asr_x(d, d, 32));
            }
            "mulhwu" => {
                self.emit(arm64::umull(d, a, b));
                self.emit(arm64::lsr(true, d, d, 32));
            }
            _ => unreachable!(),
        }
        self.commit_recorded(d, rt(word), rc);
    }

    fn divide(&mut self, mnemonic: &str, word: u32, rc: bool) {
        use host::*;
        let wide = matches!(mnemonic, "divd" | "divdu");
        let signed = matches!(mnemonic, "divw" | "divd");
        let a = self.src(ra(word), A);
        let b = self.src(rb(word), B);
        let d = self.dst(rt(word), if signed { C } else { A });
        // Both ARM divides return zero for a zero divisor. W forms zero-extend the quotient.
        if signed {
            // The interpreter also returns zero for MIN / -1. CCMN sets Z only for that
            // pair, and SDIV preserves the flags even when d aliases an operand.
            self.asm
                .load_constant(wide, D, if wide { 1 << 63 } else { 1 << 31 });
            self.emit(arm64::cmp_reg(wide, a, D));
            self.emit(arm64::ccmn_imm(wide, b, 1, cond::EQ));
            self.emit(arm64::sdiv(wide, d, a, b));
            self.emit(arm64::csel(wide, d, ZR, d, cond::EQ));
        } else {
            self.emit(arm64::udiv(wide, d, a, b));
        }
        self.commit_recorded(d, rt(word), rc);
    }

    fn shift_right_algebraic(&mut self, wide: bool, word: u32, rc: bool) {
        use host::*;
        let mut source = self.src(rt(word), A);
        let mut count = self.src(rb(word), B);
        let d = self.dst(ra(word), A);
        if wide {
            // ARM masks the count to six bits. For 64..127 the result is all sign
            // bits and every source bit contributes to carry. Keep Z until the mask.
            self.emit(arm64::tst_w(count, 6, 1));
            self.asm.load_constant(true, E, 63);
            self.emit(arm64::csel(true, E, E, count, cond::NE));
            count = E;
        } else {
            // Sign extension also makes counts 32..63 fill the word with its sign.
            self.emit(arm64::sign_extend(C, source, 32));
            source = C;
        }
        self.asm.load_constant(true, D, u64::MAX);
        self.emit(arm64::lslv(true, D, D, count));
        if wide {
            self.emit(arm64::csel(true, D, ZR, D, cond::NE));
        }
        self.emit(arm64::logic_reg(true, Logic::And, true, D, source, D));
        // Write the destination last since it can alias either input.
        self.emit(arm64::asrv(d, source, count));
        self.finish_sra(d, D, ra(word), rc);
    }

    /// Set XER[CA] if a negative operand lost any set bits, then record CR0 if requested.
    fn finish_sra(&mut self, value: Reg, shifted_out: Reg, dst: usize, rc: bool) {
        use host::*;
        self.emit(arm64::cmp_imm(true, shifted_out, 0));
        self.emit(arm64::lsr(true, D, value, 63));
        self.emit(arm64::csel(false, D, D, ZR, cond::NE));
        self.emit(arm64::strb(D, STATE, carry()));
        self.commit_recorded(value, dst, rc);
    }

    /// Copies the low word of `source` into both halves of `destination` (rlwinm / rlwimi / rlwnm).
    fn replicate_low_word(&mut self, destination: Reg, source: Reg) {
        self.emit(arm64::logic_reg(
            false,
            Logic::Orr,
            false,
            destination,
            ZR,
            source,
        ));
        self.emit(arm64::bfi(true, destination, destination, 32, 32));
    }

    /// Translates guest `ADDRESS` through the page table into a physical byte offset in `regs[1]`,
    /// branching to `entry` if unmapped, page-crossing (`cross_bytes > 1`), or protected.
    pub(super) fn translate_page_table(
        &mut self,
        [tmp_idx, dst, tmp_off, tmp_flag]: [Reg; 4],
        store: bool,
        cross_bytes: u32,
        entry: Label,
    ) {
        use host::*;
        self.emit(arm64::lsr(false, tmp_idx, ADDRESS, PAGE_SHIFT));
        self.emit(arm64::load_store_register(
            4, true, dst, PAGES, tmp_idx, true,
        ));
        self.asm.compare_zero_to(dst, false, false, entry);
        self.emit(arm64::ubfx(false, tmp_off, ADDRESS, 0, PAGE_SHIFT));
        if cross_bytes > 1 {
            self.emit(arm64::cmp_imm(false, tmp_off, PAGE_BYTES - cross_bytes));
            self.asm.b_cond_to(cond::HI, entry);
        }
        self.emit(arm64::sub_imm(false, dst, dst, 1));
        self.emit(arm64::load_store_register(
            1, true, tmp_flag, CODE_PAGES, dst, false,
        ));
        if !store {
            self.emit(arm64::ubfx(
                false,
                tmp_flag,
                tmp_flag,
                crate::memory::PAGE_GPU_READ_BIT,
                1,
            ));
        }
        self.asm.compare_zero_to(tmp_flag, false, true, entry);
        self.emit(arm64::add_reg(true, dst, tmp_off, dst, PAGE_SHIFT));
    }

    #[allow(clippy::too_many_arguments)]
    fn push_handler_slow(
        &mut self,
        entry: SlowEntry,
        join: JoinState,
        handler: u64,
        word: u32,
        pc: u32,
        index: usize,
        known: Vec<arm64::Known>,
        result: Option<u32>,
    ) {
        let start = self.snapshots.known.len();
        self.snapshots.known.extend(known);
        let known = start..self.snapshots.known.len();
        self.slow.push(Slow::Handler {
            entry,
            join,
            handler,
            word,
            pc,
            index,
            known,
            result,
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
        self.asm.compare_zero_to(A, false, true, entry.label);
        self.asm
            .load_constant(true, B, crate::state::reservation_generation_address());
        // T1: the host address of the word
        if self.fastmem {
            self.emit(arm64::add_reg(true, T1, SPARE, ADDRESS, 0));
        } else {
            self.translate_page_table([T0, T1, T2, T3], store, 1, entry.label);
            self.emit(arm64::add_reg(true, T1, PHYSICAL, T1, 0));
        }
        if !store {
            self.emit(arm64::ldar(true, D, B));
            if self.fastmem {
                self.fault_sites.push((self.asm.code.len(), entry.label));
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
                self.fault_sites.push((self.asm.code.len(), entry.label));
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
        let join = self.bind_join();
        self.asm.restore(known.clone(), &[]);
        self.push_handler_slow(entry, join, handler, word, pc, index, known, None);
    }

    /// Slow accesses in a block share the helper's calling convention and FP mode.
    /// The stub preserves its return address without disturbing the block's frame.
    fn access_stub(&mut self, helper: u64) -> usize {
        let label = self.asm.label();
        self.asm.bind(label);
        let entry = self.asm.code.len();
        self.emit(arm64::stp_pre(FP, LR, -16));
        self.emit(arm64::mov_sp(FP, SP));
        self.call(helper);
        self.emit(arm64::ldp_post(FP, LR, 16));
        self.emit(arm64::ret());
        entry
    }

    fn call_access(&mut self, helper: u64, stub: Option<usize>) {
        if let Some(target) = stub {
            // Both ends are in the cold part; placement never moves them apart.
            self.emit(arm64::bl(target as i32 - self.asm.code.len() as i32));
        } else {
            self.call(helper);
        }
    }

    fn slow_path(&mut self, slow: Slow, read_stub: Option<usize>, write_stub: Option<usize>) {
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
            Slow::DotNanOverflow { entry, join } => {
                self.asm.bind(entry);
                self.emit_dot_nan_overflow_repair();
                self.asm.b_to(join);
            }
            Slow::SingleBits {
                entry,
                join,
                load,
                fpr,
            } => {
                self.asm.bind(entry);
                if load {
                    self.emit_single_nan_bits(fpr);
                } else {
                    self.emit_double_to_single_bits(fpr);
                }
                self.asm.b_to(join);
            }
            Slow::Access {
                entry,
                join,
                access,
                pc,
                index,
                ordering,
                update_register,
                known,
                data,
            } => {
                self.bind_slow_entry(entry);
                if ordering == Ordering::Release {
                    // The aligned store was skipped or faulted before transferring data.
                    self.emit(arm64::DMB_ISHST);
                }
                // Capture the value before x1 and x2 (also cache registers) become
                // arguments. The helper writes big-endian, so swap reversed stores.
                if access.store {
                    if access.reversed {
                        self.emit(arm64::rev(access.bytes, 3, data));
                    } else if data != 3 {
                        self.emit(arm64::mov(3, data));
                    }
                }
                self.emit(arm64::mov(1, ADDRESS));
                self.emit(arm64::movz(true, 2, access.bytes, 0));
                if access.store {
                    // write(context, address, bytes, value, pc, index) -> failed
                    self.asm.load_constant(true, 4, pc as u64);
                    self.asm.load_constant(true, 5, index as u64);
                    self.call_access(self.helpers.write, write_stub);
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
                    self.call_access(self.helpers.read, read_stub);
                    self.asm.compare_zero_to(1, true, true, self.exit_one);
                    if ordering == Ordering::Acquire {
                        self.emit(arm64::DMB_ISHLD);
                    }
                    if access.reversed {
                        self.emit(arm64::rev(access.bytes, VALUE, 0));
                    } else {
                        self.emit(arm64::mov(VALUE, 0));
                    }
                }
                // The registers the fast path knew, from the state the helper left alone
                self.reload_for_join(&join, known);
                // Reloading the cache may have restored the old destination.
                if !access.store && data != VALUE {
                    self.emit(arm64::mov(data, VALUE));
                }
                self.asm.b_to(join.label);
            }
            Slow::SideExit {
                entry,
                target,
                executed,
            } => {
                self.bind_slow_entry(entry);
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
                self.bind_slow_entry(entry);
                self.set_pc(next);
                self.add_retired(retired);
                self.asm.b_to(self.return_zero);
            }
            Slow::Handler {
                entry,
                join,
                handler,
                word,
                pc,
                index,
                known,
                result,
            } => {
                self.bind_slow_entry(entry);
                self.fallback_handler(handler, word, pc, index);
                if let Some(offset) = result {
                    self.emit(arm64::ldr_q(0, STATE, offset));
                }
                self.reload_for_join(&join, known);
                self.asm.b_to(join.label);
            }
        }
    }

    /// Emits a native `mftb` / `mfspr 268|269` read into guest GPR `target`.
    fn emit_read_time_base(&mut self, target: usize, reg: crate::state::TimeBaseSpr) {
        self.emit_time_base_ticks(host::C);
        let dst = self.dst(target, host::A);
        match reg {
            crate::state::TimeBaseSpr::Upper => self.emit(arm64::lsr(true, dst, host::C, 32)),
            crate::state::TimeBaseSpr::Full if dst != host::C => {
                self.emit(arm64::mov(dst, host::C));
            }
            crate::state::TimeBaseSpr::Full => {}
        }
        self.commit(dst, target);
    }

    /// Computes `state.time_base.base + scale(delta(CNTVCT_EL0, origin))` in `out`.
    fn emit_time_base_ticks(&mut self, out: Reg) {
        self.emit(arm64::ldr_x(
            host::B,
            host::STATE,
            offset_of!(ThreadState, time_base.origin) as u32,
        ));
        self.emit(arm64::ldr_x(
            out,
            host::STATE,
            offset_of!(ThreadState, time_base.base) as u32,
        ));
        self.emit_host_counter_delta(host::D, host::B);
        self.emit_scaled_time_base_add(out, host::D, crate::state::TimeBaseScale::host());
    }

    /// Loads `origin != 0 && CNTVCT_EL0 >= origin ? (CNTVCT_EL0 - origin) : 0` into `delta`.
    fn emit_host_counter_delta(&mut self, delta: Reg, origin: Reg) {
        self.emit(arm64::mrs_cntvct(delta));
        self.emit(arm64::cmp_reg(true, delta, origin));
        self.emit(arm64::sub_reg(true, delta, delta, origin));
        self.emit(arm64::csel(true, delta, delta, ZR, cond::HS));
        self.emit(arm64::cmp_imm(true, origin, 0));
        self.emit(arm64::csel(true, delta, ZR, delta, cond::EQ));
    }

    /// Adds `scale.scale(delta)` (`delta * whole + ((delta * frac) >> 64)`) into `acc`.
    fn emit_scaled_time_base_add(
        &mut self,
        acc: Reg,
        delta: Reg,
        scale: crate::state::TimeBaseScale,
    ) {
        if scale.frac != 0 {
            self.asm.load_constant(true, host::E, scale.frac);
            self.emit(arm64::umulh(host::E, delta, host::E));
            self.emit(arm64::add_reg(true, acc, acc, host::E, 0));
        }
        if scale.whole != 0 {
            self.asm.load_constant(true, host::E, scale.whole);
            self.emit(arm64::mul(true, host::E, delta, host::E));
            self.emit(arm64::add_reg(true, acc, acc, host::E, 0));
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
            ..Default::default()
        }
    }

    #[test]
    fn the_next_use_comes_round_the_loop() {
        // A loop 0x100..=0x140; v5 read at 0x104 and updated at 0x130, v6 read at 0x120 only,
        // v8 written before any read at 0x108 and read at 0x128 (dead across the back-edge),
        // v7 read after the loop.
        let use_at = |pc, register, reads, writes| CacheUse {
            pc,
            register,
            reads,
            writes,
            float_read: false,
        };
        let plan = UsePlan::new(vec![
            use_at(0x104, 5, true, false),
            use_at(0x130, 5, true, true),
            use_at(0x120, 6, true, false),
            use_at(0x108, 8, false, true),
            use_at(0x128, 8, true, false),
            use_at(0x150, 7, true, false),
        ]);
        let places = plan.sites();
        let heads = [head(0x100, 0x140)];
        let distance = |register, pc| next_use(places, enclosing_loop(&heads, pc), register, pc);
        assert_eq!(places[&5].len(), 2);
        // At its own instruction: 0, never a victim
        assert_eq!(distance(5, 0x130), Some(0));
        assert_eq!(distance(5, 0x110), Some(0x20));
        // Past its last use in the loop: the next iteration's first read
        assert_eq!(distance(5, 0x134), Some(0x140 - 0x134 + 4 + 4));
        assert_eq!(distance(6, 0x124), Some(0x140 - 0x124 + 4 + 0x20));
        // Intra-iteration scratch register v8: read at 0x128, then killed at 0x108 next iteration
        assert_eq!(distance(8, 0x110), Some(0x18));
        assert_eq!(distance(8, 0x12C), None);
        // Used only after the loop: not again in it
        assert_eq!(distance(7, 0x110), None);
        // Outside any loop the plain distance
        assert_eq!(distance(7, 0x144), Some(0xC));
        assert_eq!(distance(9, 0x110), None);
    }

    #[test]
    fn every_pass_uses_one_decode_up_to_the_terminator() {
        let dispatch = crate::interpreter::InstructionDispatch::<crate::memory::FlatMemory>::new();
        let helpers = Helpers {
            fallback: 0,
            read: 0,
            write: 0,
            usage_mark: 0,
        };
        for stop in [0x4800_0004, 0x4400_0002, 0x4e80_0020, 0x4200_fffd] {
            // addi, conditional trap, relative bdnz, then b/sc/blr/bcl.
            let words = [0x3863_0001, 0x0c03_0000, 0x4200_fff8, stop];
            let mut reads = 0;
            let decodes = std::cell::Cell::new(0);
            let block = translate(
                0x1000,
                |pc| {
                    assert_eq!(pc, 0x1000 + reads * 4);
                    reads += 1;
                    Some(words[reads as usize - 1])
                },
                |word| {
                    decodes.set(decodes.get() + 1);
                    let (mnemonic, handler) = dispatch.lookup(word)?;
                    Some(Decoded {
                        mnemonic,
                        handler: handler as *const () as u64,
                    })
                },
                helpers,
                false,
                false,
                false,
                &|_| None,
                |_| false,
            )
            .unwrap();
            let expected = if SIDE_EXITS.with(|on| *on) { 4 } else { 3 };
            assert_eq!(
                (reads, decodes.get(), block.instructions as u32),
                (expected, expected, expected)
            );
        }
    }

    #[test]
    fn only_relative_side_exits_extend_a_block_within_its_page() {
        let scan = |start, sides, branches: &[(usize, u32)]| {
            decode_block(
                start,
                |pc| {
                    let index = ((pc - start) / 4) as usize;
                    Some(
                        branches
                            .iter()
                            .find(|(i, _)| *i == index)
                            .map_or(0x3863_0001, |(_, flags)| {
                                0x4200_0000 | (start.wrapping_sub(pc) & 0xfffc) | flags
                            }),
                    )
                },
                |word| {
                    Some(Decoded {
                        mnemonic: if word >> 26 == 16 { "bc" } else { "addi" },
                        handler: 0,
                    })
                },
                sides,
            )
        };
        assert_eq!(scan(0x1000, true, &[]).0.len(), MAX_BLOCK_INSTRUCTIONS);
        let (body, heads) = scan(0x1000, true, &[(2, 0), (83, 0)]);
        assert_eq!(
            (body.len(), heads.len(), heads[0].last),
            (84, 1, 0x1000 + 83 * 4)
        );
        assert_eq!(scan(0x1000, true, &[(255, 0)]).0.len(), 256);
        assert_eq!(scan(0x1000, true, &[(256, 0)]).0.len(), 64);
        assert_eq!(scan(0x1000, true, &[(2, 2), (83, 0)]).0.len(), 64);
        assert_eq!(scan(0x1000, true, &[(2, 1)]).0.len(), 3);
        assert_eq!(scan(0x1000, false, &[(2, 0)]).0.len(), 3);
        assert_eq!(scan(0x1ff8, true, &[]).0.len(), 2);
    }
}
