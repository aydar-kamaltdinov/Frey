// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest block → host code (AArch64).
//!
//! A block is the guest instructions from its start up to a branch, `sc`,
//! [`MAX_BLOCK_INSTRUCTIONS`] or the end of its 4 KiB page. Every block uses a shared native
//! entry and exit frame. The frame returns 0 when the block finished (`state.pc` says where to go
//! next), and nonzero when an exit happened (the context holds it).
//!
//! GPR1 and GPR31 live in callee-saved registers across chained blocks, guest LR in x30.
//! Fastmem also keeps r3, r9-r11 and CR live. They synchronize with `ThreadState` at helper calls
//! and frame boundaries. Within a block and its loops, hot GPRs, CR without fastmem,
//! CTR, scalar FPRs (`d26..d31`), and VMX128 VRs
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
use crate::interpreter::float::fpscr::RN_MASK;
use crate::interpreter::mask64;
use crate::isa::fields::{
    bd, bi, bit21, bit30, bit31, bo, crfd, ds14, field, li, mb5, mb6, me5, ra, rb, rt, sh5, sh6,
    simm16, spr, uimm16,
};
use crate::state::{ThreadState, YIELD_HINT};
use std::mem::offset_of;
use std::ops::Range;

mod acquire;
mod atomic;
mod block;
mod branch;
mod condition;
mod integer;
mod memory;
mod poll;
mod registers;
mod system;
use branch::BranchFlag;
use memory::Ordering;
use registers::RegisterLayout;
mod float;
mod loop_plan;
use loop_plan::{enclosing_loop, next_use, UsePlan};
mod flushed_vectors;
mod vector;

use flushed_vectors::FlushedVectors;

pub const MAX_BLOCK_INSTRUCTIONS: usize = 64;
// Initial capacity in ARM64 instruction words, not bytes or emission limits.
// The shortest profiled blocks used 27 words including exits. A modest allowance
// per guest instruction avoids repeated growth without sizing for slow paths.
const BLOCK_OVERHEAD_WORDS: usize = 32;
const ESTIMATED_WORDS_PER_GUEST_INSTRUCTION: usize = 4;

/// The ABI must agree across the compiler and workers for the lifetime of every block.
static COUNTER_IN_REGISTER: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var_os("FREY_JIT_COUNTER_IN_MEMORY").is_none());

thread_local! {
    /// Exits to blocks translated later are linked to them then (`direct_exit`); off with
    /// FREY_JIT_NO_LATE_LINKS=1
    static LATE_LINKS: bool = std::env::var("FREY_JIT_NO_LATE_LINKS").is_err();
    /// Disable direct links for conditional bc to compare against register dispatch.
    static STATIC_BRANCH_ENDS: bool = std::env::var("FREY_JIT_NO_STATIC_BRANCH_ENDS").is_err();
    /// Also cache in the two free address translation registers with fastmem. Disable with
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

/// How a block configures AArch64 `FPCR[24:22]` (`FZ` and `RMode`) while it runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) enum FloatMode {
    /// No instruction depends on FPCR. Leave it untouched at entry.
    /// Helper calls and the epilogue still reset FPCR[24:22] before Rust.
    #[default]
    None,
    /// Only scalar operations need FPCR. Clear FZ and use the ARM rounding
    /// mode cached for FPSCR[RN] so all four modes run natively.
    Scalar,
    /// Loop block with VMX float operations and no scalar float or fallback calls:
    /// FPCR[24:22] = (FZ=VSCR[NJ], RMode=0), flushing denormals in hardware (AltiVec PEM 3.2.1).
    VectorHardware,
    /// VMX block using software denormal flushing, or mixed scalar+VMX block:
    /// FPCR[24:22] = (FZ=0, RMode=0).
    Default,
}

/// A direct link from a block with the same FPCR contract can enter immediately
/// after the mode setup. Both paths join at its final label with no scratch
/// registers assumed live. External and indirect entries always run the setup.
#[derive(Clone, Copy, Default)]
pub(super) struct FloatEntry {
    pub(super) mode: FloatMode,
    pub(super) bytes: u8,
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
    /// With fastmem the physical table registers are free between blocks.
    /// Keep the frequently written PPC scratch register r11 across side exits.
    pub const REMAINING: Reg = PAGES;
    pub const GPR11: Reg = PHYSICAL;
    /// The guest argument/result and scratch GPRs are frequent live values
    /// at block boundaries. x7, x8 and x17 are outside the helper argument
    /// list. Native links are emitted directly, with no veneers using IP1.
    pub const GPR3: Reg = 7;
    pub const GPR9: Reg = 17;
    pub const GPR10: Reg = 8;
    /// Fastmem needs no code-page table. Keep CR across chained blocks in its place.
    pub const CONDITION: Reg = CODE_PAGES;
}

/// Stack frame: FP/LR and x19-x28.
/// The general registers' save area, then the callee-saved vector halves d8-d15 the VR
/// cache uses (`VR_CACHE_REGISTERS`)
const GENERAL_SAVE_BYTES: i32 = 96;
const FRAME_BYTES: i32 = GENERAL_SAVE_BYTES + 64;
/// d8-d15, saved in pairs above the general registers
const SAVED_VECTOR_PAIRS: [(Reg, Reg); 4] = [(8, 9), (10, 11), (12, 13), (14, 15)];
/// Entries of the lookup cache, log2 (a slot is 16 bytes: guest pc, entry)
pub const LOOKUP_BITS: u32 = 17;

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
// LDRB and STRB encode an unsigned 12-bit byte offset from STATE.
const XER_CA: u32 = offset_of!(ThreadState, xer.ca) as u32;
const XER_SO: u32 = offset_of!(ThreadState, xer.so) as u32;
const _: () = assert!(XER_CA < 4096 && XER_SO < 4096);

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
    pub system_call: u64,
    pub read: u64,
    pub write: u64,
    /// The block's byte in the code-use journal (`super::usage`), cleared at each entry;
    /// 0: not journaled (the code has no such store)
    pub usage_mark: u64,
}

impl Helpers {
    pub(super) fn for_memory<M: crate::memory::Memory>() -> Self {
        Self {
            fallback: super::fallback::<M> as *const () as usize as u64,
            system_call: super::system_call::<M> as *const () as usize as u64,
            read: super::read_memory::<M> as *const () as usize as u64,
            write: super::write_memory::<M> as *const () as usize as u64,
            usage_mark: 0,
        }
    }
}

/// Where the context keeps what generated code reads (`Context` is repr(C), these first).
const CONTEXT_SCALAR_ROUNDING: u32 =
    offset_of!(super::Context<crate::memory::FlatMemory>, scalar_rounding) as u32;
pub const CONTEXT_FRAME_REGISTERS: u32 = DOUBLEWORD_BYTES;
/// The second frame slot holds the fastmem budget's absolute endpoint.
/// Only host boundaries reconstruct the retired count from this value.
const CONTEXT_BUDGET_END: u32 = CONTEXT_FRAME_REGISTERS + DOUBLEWORD_BYTES;
pub const CONTEXT_LOOKUP: u32 = CONTEXT_FRAME_REGISTERS + 3 * DOUBLEWORD_BYTES;
/// Retired count at which blocks stop going on to the next block themselves
pub const CONTEXT_LIMIT: u32 = CONTEXT_LOOKUP + DOUBLEWORD_BYTES;
/// 16 bytes of scratch (vector element stores)
pub const CONTEXT_SCRATCH: u32 = 48;
/// The fastmem base (`crate::fastmem`), in SPARE while a block runs
pub const CONTEXT_FASTMEM: u32 = 64;
/// The shared AArch64 frame exit.
pub const CONTEXT_RETURN_ADDRESS: u32 = 72;
/// Adjacent fields read by isync: the atomic code epoch address and this entry's epoch.
pub const CONTEXT_CODE_EPOCH_COUNTER: u32 = 80;
pub const CONTEXT_RESERVATION_MASKS: u32 = 96;
pub const CONTEXT_RESERVATION_CLOCK: u32 = 104;
pub const CONTEXT_RESERVATION_PAGES: u32 = 112;
pub const CONTEXT_HELPER_ENTRY: u32 = 120;

/// What the translator needs to know about one guest instruction.
pub struct Decoded {
    pub mnemonic: &'static str,
    /// The interpreter's handler, as an address
    pub handler: u64,
}

pub struct Translation {
    pub code: Vec<u32>,
    pub instructions: usize,
    pub(super) float_entry: FloatEntry,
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
    /// Patchable exits: (main-path B to the cold lookup, guest target).
    /// The branch is redirected when the target block becomes available.
    pub pending_links: Vec<(usize, u32)>,
    /// Out-of-line dispatch, return sequences and slow handlers start here.
    /// The JIT packs the main paths together in the other part of the arena.
    pub cold_start: usize,
    /// Branches crossing between main and slow paths, resolved at installation
    pub branches: Vec<(usize, usize, arm64::Branch)>,
    /// Where each guest instruction's main-path code begins (host instruction index), for
    /// the code map (`FREY_JIT_MAP`): profiler samples land on guest instructions
    pub starts: Vec<u32>,
}

#[cfg(test)]
impl Translation {
    pub(super) fn cold_calls_helper(&self) -> bool {
        self.code[self.cold_start..].contains(&arm64::blr(host::CALL))
    }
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

/// The guest stack pointer (r1): stores through it are the thread's own (`order_store`)
const STACK_REGISTER: usize = 1;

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
        /// Guest register used directly as the offset instead of ADDRESS.
        direct_index: Option<usize>,
        update_register: usize,
        /// Store source or load destination shared with the main path.
        data: Reg,
    },
    /// Execute the instruction in the interpreter and optionally reload a vector result.
    Handler {
        entry: SlowEntry,
        join: JoinState,
        handler: u64,
        word: u32,
        pc: u32,
        index: usize,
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
    /// Large or unordered dot products need a stepwise sum. A finite sum
    /// rejoins at the double-precision calculation, otherwise at the result.
    DotNanOverflow {
        entry: Label,
        exact: Label,
        join: Label,
        count: u32,
        factors: [Reg; 2],
    },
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
        clear_poll: bool,
        comparison: Option<(u32, branch::Comparison)>,
    },
    /// What is left of a side exit once `side_exits` placed it
    Exit(ColdExit),
    /// Leave generated code for the dispatcher or end the current slice.
    Return {
        entry: SlowEntry,
        next: u32,
        pending: usize,
        return_to: Label,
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
const COMMON_CACHE_REGISTERS: [Reg; 3] = [0, 1, 2];
const CACHE_REGISTERS: [Reg; 6] = {
    let [a, b, c] = COMMON_CACHE_REGISTERS;
    [host::GPR3, host::GPR10, host::GPR9, a, b, c]
};
/// Fastmem reuses T0 and T2 from page translation. x7, x8 and x17 span blocks.
const FASTMEM_CACHE_REGISTERS: [Reg; 5] = {
    let [a, b, c] = COMMON_CACHE_REGISTERS;
    [a, b, c, host::T0, host::T2]
};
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

/// Host flags from a comparison or low-word arithmetic, live for an adjacent `bc`.
#[derive(Clone, Copy)]
struct LiveCrFlags {
    field: u32,
    less: u32,
}

/// Only dirty assignments must reach guest state before entering a helper.
#[derive(Clone)]
struct SlowEntry {
    label: Label,
    dirty: Range<usize>,
}

/// Both paths must agree on every live assignment after a helper returns.
struct JoinState {
    label: Label,
    cache: Range<usize>,
    /// Scratch registers whose contents both paths preserve at the join.
    scratch: Range<usize>,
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

/// The cold way out of a direct exit: `target` through the lookup cache.
#[derive(Clone, Copy)]
struct ColdExit {
    label: Label,
    target: u32,
}

/// Where a block goes next, as far as known when it is translated: blocks already
/// translated there are entered directly instead of through the lookup cache.
#[derive(Clone, Copy)]
enum BlockEnd {
    /// Unconditional indirect jump (`blr`/`blrl`/`bctr`/`bctrl`): `C` holds the aligned 32-bit
    /// target PC, written to `STATE.pc` only if chaining leaves to the dispatcher
    Indirect,
    Jump(u32),
    /// The taken target is either immediate or sampled from LR/CTR into E.
    Branch {
        taken: Option<u32>,
        not_taken: u32,
        flag: BranchFlag,
    },
}

struct Emitter<'a> {
    asm: &'a mut Assembler,
    helpers: Helpers,
    fast: bool,
    native_reservations: bool,
    /// Accesses go through the fastmem reservation (`crate::fastmem`)
    fastmem: bool,
    layout: RegisterLayout,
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
    /// Leave the slice. The context carries an exit only for a guest trap.
    exit_one: Label,
    epilogue: Label,
    /// Returns 0 to the run loop (the block's normal way out when it does not chain)
    return_zero: Label,
    /// All unlinked exits arrive with a zero-extended PC in C and budget flags live.
    dispatch: Label,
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

/// Per-block settings for both JIT compilation paths.
#[derive(Clone, Copy, Default)]
pub struct Options {
    pub fast: bool,
    pub fastmem: bool,
    /// Only valid when memory uses generation-based reservations.
    pub native_reservations: bool,
    pub count_yield_hints: bool,
    /// Shared workers can observe the real loads after a guest priority hint.
    pub report_poll_hints: bool,
    /// Record native instruction offsets only when a code map is open.
    pub record_starts: bool,
}

thread_local! {
    // Take ownership across callbacks: a recursive translation gets its own workspace.
    static SPARE_BLOCK: std::cell::Cell<(block::Block, Assembler)> = std::cell::Cell::default();
}

/// Translates the block at `start`. `fetch` reads instruction words, `decode` describes them
/// (None: undefined or without a handler — the block ends before it). None when not even the
/// first instruction can be translated. `independent` identifies entries the shared
/// arena can link through the ring without baking a host address into the block.
pub fn translate(
    start: u32,
    fetch: impl FnMut(u32) -> Option<u32>,
    decode: impl Fn(u32) -> Option<Decoded>,
    helpers: Helpers,
    settings: Options,
    linked: &dyn Fn(u32) -> Option<u64>,
    independent: impl Fn(u32) -> bool,
) -> Option<Translation> {
    let (mut block, mut asm) = SPARE_BLOCK.take();
    block.decode(start, fetch, decode, SIDE_EXITS.with(|on| *on));
    block.trim_at_link(start, independent);
    let result = emit_block(&mut asm, &mut block, start, helpers, settings, linked);
    block.instructions.clear();
    block.heads.clear();
    SPARE_BLOCK.set((block, asm));
    result
}

fn emit_block(
    asm: &mut Assembler,
    block: &mut block::Block,
    start: u32,
    helpers: Helpers,
    settings: Options,
    linked: &dyn Fn(u32) -> Option<u64>,
) -> Option<Translation> {
    if block.instructions.is_empty() {
        return None;
    }
    let instructions = &block.instructions;
    let floats = block::float_instructions(instructions);
    let acquire_loads = if super::ordered_stores() {
        acquire::deciding_loads(instructions)
    } else {
        Vec::new()
    };
    let estimated_words =
        BLOCK_OVERHEAD_WORDS + ESTIMATED_WORDS_PER_GUEST_INSTRUCTION * instructions.len();
    asm.code.reserve(estimated_words);
    let options = PassOptions {
        layout: RegisterLayout::new(settings.fastmem),
        start,
        instructions,
        helpers,
        settings,
        linked,
        count_uses: false,
        planned: &UsePlan::default(),
        acquire_loads: &acquire_loads,
        keep_flushed_at_heads: false,
        has_scalar_float: floats.any_scalar,
        has_vector: floats.any_vector,
        float_mode: floats.mode(),
    };
    if block.heads.is_empty() {
        translate_pass(asm, &mut [], options).translation
    } else {
        loop_plan::translate_loop(asm, &mut block.heads, options)
    }
}

/// Inputs shared across translation passes.
#[derive(Clone, Copy)]
struct PassOptions<'a> {
    layout: RegisterLayout,
    start: u32,
    instructions: &'a [(u32, Decoded)],
    helpers: Helpers,
    settings: Options,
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
            if options.settings.fastmem {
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
        fast: options.settings.fast,
        native_reservations: options.settings.fast && options.settings.native_reservations,
        fastmem: options.settings.fastmem,
        layout: options.layout,
        fault_sites: Vec::new(),
        end: None,
        linked: options.linked,
        exit_code: asm.label(),
        exit_one: asm.label(),
        epilogue: asm.label(),
        return_zero: asm.label(),
        dispatch: asm.label(),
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
        starts: if options.settings.record_starts && !options.count_uses {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        },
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
    emitter.float_mode_at_entry();
    // Measure the actual final pass. Loop planning can replace hardware
    // flushing with software flushing. Both entries must record journal use.
    let float_entry = FloatEntry {
        mode: emitter.float_mode,
        bytes: u8::try_from(emitter.asm.code.len() * arm64::INSTRUCTION_BYTES)
            .expect("FPCR setup fits in a byte offset"),
    };
    emitter.mark_entry();
    let mut poll_end = None;
    let mut index = 0;
    while let Some((word, decoded)) = options.instructions.get(index) {
        let pc = options.start.wrapping_add(4 * index as u32);
        // A loop head: a branch back from later in the block jumps here (bound with nothing
        // assumed about host registers, `Assembler::bind`)
        emitter.pc = pc;
        if let Some(at) = emitter.loop_heads.iter().position(|head| head.head == pc) {
            emitter.enter_loop_head(at);
        }
        debug_assert!(emitter.end.is_none());
        let mut start = emitter.asm.code.len() as u32;
        if *word == YIELD_HINT
            && options.settings.count_yield_hints
            && !super::trace::traced(pc)
            && !(options.settings.report_poll_hints
                && poll::load_branch_after_hint(&options.instructions[index + 1..]))
        {
            if options.settings.report_poll_hints {
                emitter.check_poll_at_hint(pc, index);
            }
            let count = emitter.count_hints(
                &options.instructions[index..],
                options.settings.report_poll_hints,
            );
            index += count;
        } else if let Some(branch_start) =
            emitter.compare_branch(&options.instructions[index..], index, poll_end.is_some())
        {
            if options.settings.record_starts && !options.count_uses {
                emitter.starts.push(start);
            }
            start = branch_start;
            index += 2;
        } else {
            let poll_branch = if decoded.mnemonic == "lwz" && options.settings.count_yield_hints {
                poll::counter_branch(&options.instructions[index..], pc)
            } else {
                None
            };
            emitter.instruction(
                decoded,
                *word,
                pc,
                index,
                poll_branch.is_some() || poll_end.is_some(),
            );
            if poll_end == Some(index) {
                // A taken side exit has already left the block.
                emitter.clear_poll();
                poll_end = None;
            } else if let Some(branch) = poll_branch {
                emitter.note_poll(rt(*word));
                poll_end = Some(index + branch);
            }
            index += 1;
        }
        // A grouped run of yield hints shares one native start.
        if options.settings.record_starts && !options.count_uses {
            emitter.starts.resize(index, start);
        }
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
        Some(emitter.into_translation(options.instructions.len(), float_entry))
    };
    Pass {
        translation,
        uses,
        fallbacks,
        lost_at_heads,
    }
}

impl Emitter<'_> {
    fn into_translation(mut self, count: usize, float_entry: FloatEntry) -> Translation {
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
        let (code, branches) = self.asm.finish_split(self.cold_start);
        Translation {
            code,
            branches,
            fault_sites,
            instructions: count,
            float_entry,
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

/// PowerPC FPSCR[RN] (nearest, zero, positive, negative) to ARM FPCR.RMode
/// (nearest, positive, negative, zero), two bits per PowerPC mode.
const PPC_TO_ARM_RMODE: u32 = 0b10_01_11_00;

pub(super) fn scalar_rounding(fpscr: u32) -> u8 {
    let shift = (fpscr & RN_MASK) * RN_MASK.count_ones();
    ((PPC_TO_ARM_RMODE >> shift) & RN_MASK) as u8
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
    let (first, second) = if RegisterLayout::uses_counters(fastmem) {
        (limit - count, limit)
    } else {
        (tables.pages as u64, tables.physical as u64)
    };
    [first, second, tables.code_pages as u64]
}

/// Entry, return to the dispatcher and helper calls use one immutable page.
/// The two offsets are in bytes from its base.
pub(super) fn shared_frame() -> (Vec<u32>, usize, usize) {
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
    // The host return address is in the frame. Chaining uses B/BR, leaving
    // x30 available for the guest link register up to the next BL or BLR.
    asm.emit(arm64::ldr_x(LR, STATE, lr()));
    let enter = asm.label();
    asm.compare_zero_to(SPARE, true, false, enter);
    registers::load_fastmem_gprs(&mut asm);
    asm.bind(enter);
    asm.emit(arm64::br(2));
    let exit = asm.code.len() * arm64::INSTRUCTION_BYTES;
    asm.emit(arm64::str_x(LR, STATE, lr()));
    registers::save_chain(&mut asm);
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
    // x1-x5 already hold the helper's arguments. D is its address. Save
    // the outer BLR's return address and preserve x0/x1 on the way back.
    let helper = asm.code.len() * arm64::INSTRUCTION_BYTES;
    asm.emit(arm64::stp_pre(FP, LR, -16));
    asm.emit(arm64::mov_sp(FP, SP));
    registers::save_chain(&mut asm);
    reset_fpcr_mode(&mut asm);
    asm.emit(arm64::mov(0, CONTEXT));
    asm.emit(arm64::blr(D));
    registers::reload_chain(&mut asm);
    asm.emit(arm64::ldp_post(FP, LR, 16));
    asm.emit(arm64::ret());
    (asm.finish(), exit, helper)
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

    /// Set FPCR[24:22] to CONSTANT[2:0], skipping MSR when the mode matches.
    /// Clobber CALL and T1. T1 is outside both GPR caches and the helper
    /// return pair, so CALL can retain the original FPCR for the masked write.
    fn emit_set_fpcr_mode_from_constant(&mut self) {
        use host::{CALL, CONSTANT, T1};
        let done = self.asm.label();
        self.emit(arm64::mrs_fpcr(CALL));
        self.emit(arm64::ubfx(
            true,
            T1,
            CALL,
            arm64::FPCR_MODE_SHIFT,
            arm64::FPCR_MODE_WIDTH,
        ));
        self.emit(arm64::logic_reg(
            false,
            arm64::Logic::Eor,
            false,
            T1,
            T1,
            CONSTANT,
        ));
        self.asm.compare_zero_to(T1, false, false, done);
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

    /// Keep the scalar mode current even in a mixed block, where VMX needs
    /// default rounding and the next scalar block may be directly linked.
    fn update_scalar_rounding(&mut self, fpscr: Reg) {
        use host::{CALL, CONSTANT, CONTEXT};
        self.emit(arm64::ubfx(false, CONSTANT, fpscr, 0, RN_MASK.count_ones()));
        self.emit(arm64::lsl(false, CONSTANT, CONSTANT, 1));
        self.emit(arm64::movz(true, CALL, PPC_TO_ARM_RMODE, 0));
        self.emit(arm64::lsrv(true, CONSTANT, CALL, CONSTANT));
        self.emit(arm64::ubfx(
            true,
            CONSTANT,
            CONSTANT,
            0,
            RN_MASK.count_ones(),
        ));
        self.emit(arm64::strb(CONSTANT, CONTEXT, CONTEXT_SCALAR_ROUNDING));
        if self.float_mode == FloatMode::Scalar {
            self.emit_set_fpcr_mode_from_constant();
        }
    }

    /// Restore scalar rounding with FZ clear at entry and after helpers.
    fn emit_fpcr_scalar_rounding(&mut self) {
        use host::{CONSTANT, CONTEXT};
        self.emit(arm64::ldrb(CONSTANT, CONTEXT, CONTEXT_SCALAR_ROUNDING));
        self.emit_set_fpcr_mode_from_constant();
    }

    /// FPCR[24:22] = (FZ=VSCR[NJ], RMode=0).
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

    /// Both paths fit in one ExecMemory chunk, within B.cond range. A budget
    /// exit and the unlinked B go straight to the same cold stub. Only the B
    /// can be patched. The stub preserves the budget flags for dispatch.
    fn direct_exit(&mut self, target: u32) -> ColdExit {
        let label = self.asm.label();
        let entry = (self.linked)(target);
        let patchable = LATE_LINKS.with(|on| *on);
        if entry.is_some() || patchable {
            self.asm.b_cond_to(self.budget_reached(), label);
        }
        if let Some(entry) = entry {
            self.jump_to_entry(entry);
        } else {
            if patchable {
                self.pending_links.push((self.asm.code.len(), target));
            }
            self.asm.b_to(label);
        }
        ColdExit { label, target }
    }

    fn cold_exits(&mut self, exits: [Option<ColdExit>; 2]) {
        for exit in exits.into_iter().flatten() {
            self.asm.bind(exit.label);
            self.asm
                .load_constant(false, host::C, u64::from(exit.target));
            self.asm.b_to(self.dispatch);
        }
    }

    /// The flag test (TBZ/CBZ or its inverse) preserves the budget comparison.
    fn chain(&mut self, end: BlockEnd) -> [Option<ColdExit>; 2] {
        match end {
            BlockEnd::Indirect => [None; 2],
            BlockEnd::Jump(target) => [Some(self.direct_exit(target)), None],
            BlockEnd::Branch {
                taken,
                not_taken,
                flag,
            } => {
                let taken_way = self.asm.label();
                flag.branch(self.asm, true, taken_way);
                let not_taken = self.direct_exit(not_taken);
                self.asm.bind(taken_way);
                let taken = match taken {
                    Some(target) => Some(self.direct_exit(target)),
                    None => {
                        self.emit(arm64::mov(host::C, host::E));
                        None
                    }
                };
                [Some(not_taken), taken]
            }
        }
    }

    fn finish_block(&mut self, count: usize, end: BlockEnd) {
        use host::*;
        self.flush_cache();
        self.main_words = self.asm.code.len();
        self.retire_block(count, 0);
        let exits = self.chain(end);

        // Linked direct exits skip the entire lookup.
        // An indirect target still needs it on the hot path.
        let indirect = matches!(
            end,
            BlockEnd::Indirect | BlockEnd::Branch { taken: None, .. }
        );
        if !indirect {
            self.side_exits();
            self.cold_start = self.asm.code.len();
        }

        // Only a return to the run loop needs STATE.pc. Side exits share this
        // lookup with the block end, including after a ring link is removed.
        self.asm.bind(self.dispatch);
        let leave = self.asm.label();
        self.lookup_next_reg(leave);
        if indirect {
            // A successful lookup branches to the next block. Only misses and
            // budget exits reach the shared return sequence.
            self.side_exits();
            self.cold_start = self.asm.code.len();
        }
        self.asm.bind(leave);
        self.emit(arm64::str_w(C, STATE, pc()));
        self.asm.bind(self.return_zero);
        self.emit(arm64::movz(true, 0, 0, 0));
        self.asm.bind(self.epilogue);
        self.emit(arm64::ldr_x(CALL, CONTEXT, CONTEXT_RETURN_ADDRESS));
        self.emit(arm64::br(CALL));
        // Helper codes 1 (branched: the block's work is done) → 0, 2 (exit) → 1
        self.asm.bind(self.exit_code);
        self.emit(arm64::sub_imm(true, 0, 0, 1));
        self.asm.b_to(self.epilogue);
        self.asm.bind(self.exit_one);
        self.emit(arm64::movz(true, 0, 1, 0));
        self.asm.b_to(self.epilogue);
        self.cold_exits(exits);
        self.in_stub = true;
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

    /// Taken conditional branches are as common as the block end: their exits follow it
    /// directly. In the cold part each one brought another cache line in from far away
    /// (a fifth of the instruction fetch stalls in Far Cry 3).
    fn side_exits(&mut self) {
        self.in_stub = true;
        let mut paths = std::mem::take(&mut self.slow);
        for path in &mut paths {
            if let &mut Slow::SideExit {
                ref entry,
                target,
                executed,
                clear_poll,
                comparison,
            } = path
            {
                self.bind_slow_entry(entry.clone());
                if let Some((field, value)) = comparison {
                    self.write_branch_comparison(field, value);
                }
                if clear_poll {
                    self.clear_poll();
                }
                self.retire_block(executed, 0);
                *path = Slow::Exit(self.direct_exit(target));
            }
        }
        self.slow = paths;
    }

    /// The next block through the lookup cache by the zero-extended 32-bit guest PC in `C`,
    /// or to `miss`.
    fn lookup_next_reg(&mut self, miss: Label) {
        use host::*;
        // The slot as `Jit::lookup_slot` computes it: the low bits of the word address
        self.emit(arm64::ubfx(false, VALUE, C, 2, LOOKUP_BITS));
        self.emit(arm64::add_reg(true, VALUE, LOOKUP, VALUE, 4));
        // The full table exists even on budget exhaustion. UBFX, ADD
        // and LDP preserve the retirement flags. Compare the PC only
        // with budget left, otherwise take the same exit as a miss.
        self.emit(arm64::ldp_from(D, E, VALUE, 0));
        self.emit(arm64::ccmp_x(D, C, cond::invert(self.budget_reached())));
        self.asm.b_cond_to(cond::NE, miss);
        self.emit(arm64::br(E));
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

    /// Only scratch registers can be reconstructed from forwarding facts. A cached
    /// copy can still refer to its source's old state slot when the slow path writes
    /// back a new source value. Reload each cache register from its own slot only.
    fn save_scratch(&mut self, keep: impl Fn(&arm64::Known) -> bool) -> Range<usize> {
        use host::*;
        self.asm.save_matching(&mut self.snapshots.known, |k| {
            let scratch = if k.vector {
                vector::SCRATCH.contains(&k.register)
            } else {
                matches!(k.register, A | B | C | D | E)
            };
            scratch && keep(k)
        })
    }

    fn bind_join(&mut self) -> JoinState {
        self.bind_join_with_scratch(0..0)
    }

    fn bind_join_with_scratch(&mut self, scratch: Range<usize>) -> JoinState {
        JoinState {
            label: self.asm.join_with(&self.snapshots.known[scratch.clone()]),
            scratch,
            cache: self.save_registers(false),
            flush_ready: self.vscr_flush_ready,
            prequieted: self.prequieted_vrs,
        }
    }

    /// In a stub: reloads what the fast path expects at `join` after a `BLR` helper call: the
    /// VSCR flush constants, then the cached registers and the preserved scratch registers.
    /// The constants first: they are made in the scratch registers A and B, which may be among
    /// the known ones (a guest register loaded for an address). Made last, they once left
    /// FLT_MIN's bits (0x00800000) where the next store took its base register from.
    fn reload_for_join(&mut self, state: &JoinState) {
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
        for held in &self.snapshots.known[state.scratch.clone()] {
            self.asm.emit(held.reload(host::STATE));
        }
    }

    fn bind_slow_entry(&mut self, entry: SlowEntry) {
        self.asm.bind(entry.label);
        for &(host, guest) in &self.snapshots.saved[entry.dirty] {
            self.asm.emit(cache_store(host, guest));
        }
    }

    /// Keep A and B available for guest operands across integer instructions.
    fn constant_operand(&mut self, wide: bool, value: u64) -> Reg {
        self.asm.load_constant(wide, host::CONSTANT, value);
        host::CONSTANT
    }

    fn logic_constant(&mut self, wide: bool, op: Logic, d: Reg, s: Reg, imm: u64) {
        if let Some(instruction) = arm64::logic_imm(wide, op, d, s, imm) {
            self.emit(instruction);
        } else {
            let mask = self.constant_operand(wide, imm);
            self.emit(arm64::logic_reg(wide, op, false, d, s, mask));
        }
    }

    /// d = n + imm, in 32 or 64 bits.
    fn add_constant(&mut self, wide: bool, d: Reg, n: Reg, imm: i64) {
        if (0..4096).contains(&imm) {
            self.emit(arm64::add_imm(wide, d, n, imm as u32));
        } else if (-4095..0).contains(&imm) {
            self.emit(arm64::sub_imm(wide, d, n, (-imm) as u32));
        } else {
            let value = self.constant_operand(wide, imm as u64);
            self.emit(arm64::add_reg(wide, d, n, value, 0));
        }
    }

    fn set_pc(&mut self, pc: u32) {
        self.asm.load_constant(false, host::A, pc as u64);
        self.emit(arm64::str_w(host::A, host::STATE, self::pc()));
    }

    /// Calls a helper whose arguments are in place (x0 = context set here).
    /// The caller saved guest LR before entering this sequence or its stub.
    fn call_host(&mut self, helper: u64) {
        self.asm.load_constant(true, host::D, helper);
        self.emit(arm64::ldr_x(
            host::CALL,
            host::CONTEXT,
            CONTEXT_HELPER_ENTRY,
        ));
        self.emit(arm64::blr(host::CALL));
        // The shared stub resets FPCR for Rust. Restore the block's mode
        // here, including any FPSCR[RN] change made by mtfs*.
        match self.float_mode {
            FloatMode::Scalar => self.emit_fpcr_scalar_rounding(),
            FloatMode::VectorHardware => self.emit_fpcr_vector_from_vscr(),
            FloatMode::None | FloatMode::Default => {}
        }
    }

    /// The fast path subtracts from an unsigned budget. Zero or a borrow
    /// stops the chain. The page-table path compares absolute counts.
    fn budget_reached(&self) -> u32 {
        if self.layout.counters_in_registers {
            cond::LS
        } else {
            cond::HS
        }
    }

    /// Test the whole block, charging a loop's one-time prefix only on exit.
    /// The second subtraction preserves the flags from the full-budget test.
    fn retire_block(&mut self, executed: usize, prefix: usize) {
        use host::*;
        if self.layout.counters_in_registers {
            // Blocks stay inside one guest page, so the instruction count
            // always fits the 12-bit immediate.
            let dst = if prefix == 0 { REMAINING } else { D };
            self.emit(arm64::subs_imm(true, dst, REMAINING, executed as u32));
            if prefix != 0 {
                self.add_retired(executed - prefix);
            }
        } else {
            self.emit(arm64::ldr_x(A, STATE, retired()));
            let total = if prefix == 0 {
                A
            } else {
                self.add_constant(true, D, A, executed as i64);
                D
            };
            self.add_constant(true, A, A, (executed - prefix) as i64);
            self.emit(arm64::str_x(A, STATE, retired()));
            self.emit(arm64::ldr_x(B, CONTEXT, CONTEXT_LIMIT));
            self.emit(arm64::cmp_reg(true, total, B));
        }
    }

    /// Charge instructions on a path that needs no budget test.
    fn add_retired(&mut self, count: usize) {
        use host::*;
        if self.layout.counters_in_registers {
            self.emit(arm64::sub_imm(true, REMAINING, REMAINING, count as u32));
        } else {
            self.emit(arm64::ldr_x(A, STATE, retired()));
            self.add_constant(true, A, A, count as i64);
            self.emit(arm64::str_x(A, STATE, retired()));
        }
    }

    /// CTR into `d` (from its cache register when it has one)
    fn load_ctr(&mut self, d: Reg) {
        let source = self.src(CTR_GUEST, d);
        if d != source {
            self.emit(arm64::mov(d, source));
        }
    }

    fn store_ctr(&mut self, value: Reg) {
        let dst = self.special_destination(CTR_GUEST, value, false);
        if dst != value {
            self.emit(arm64::mov(dst, value));
        }
        self.commit_special(CTR_GUEST, dst);
    }

    /// Counts CTR down by one and returns the register holding the result.
    fn decrement_ctr(&mut self, scratch: Reg) -> Reg {
        let dst = self.special_destination(CTR_GUEST, scratch, true);
        self.emit(arm64::sub_imm(true, dst, dst, 1));
        self.commit_special(CTR_GUEST, dst);
        dst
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
        self.slow.push(Slow::Return {
            entry,
            next: pc.wrapping_add(4),
            pending: index + 1,
            return_to: self.return_zero,
        });
    }

    // Instructions

    /// Keep a loop entry, traced instruction or poll handoff out of the
    /// preceding group so translate_pass handles it at its own PC.
    fn count_hints(&mut self, instructions: &[(u32, Decoded)], report_poll_hints: bool) -> usize {
        use host::*;
        let mut count = 1;
        while instructions.get(count).is_some_and(|i| i.0 == YIELD_HINT) {
            let pc = self.pc.wrapping_add(count as u32 * 4);
            if self.loop_heads.iter().any(|head| head.head == pc)
                || super::trace::traced(pc)
                || (report_poll_hints && poll::load_branch_after_hint(&instructions[count + 1..]))
            {
                break;
            }
            count += 1;
        }

        // The block retires every guest instruction, including this group.
        // Only the profiling counter needs a separate update.
        self.last_cr_flags = None;
        self.emit(arm64::ldr_x(A, STATE, yield_hints()));
        self.emit(arm64::add_imm(true, A, A, count as u32));
        self.emit(arm64::str_x(A, STATE, yield_hints()));
        count
    }

    fn instruction(&mut self, decoded: &Decoded, word: u32, pc: u32, index: usize, in_poll: bool) {
        let mnemonic = decoded.mnemonic;
        let prev_cr_flags = self.last_cr_flags.take();
        // Traced instructions note their registers in the handler call (`super::trace`)
        if super::trace::traced(pc) {
            self.fallback(decoded, word, pc, index);
            if mnemonic == "isync" {
                self.instruction_sync_guard(pc, index);
            }
            return;
        }
        let rc = bit31(word);
        let oe = bit21(word);
        match mnemonic {
            // Storage barriers (sync, lwsync, eieio) order this thread's accesses as other
            // host threads see them (guest threads run on several, `System::run_parallel`).
            // isync too: after a branch on a loaded value it is PowerPC's acquire idiom (later
            // loads wait for the flag), which ARM gives only with a barrier
            "sync" | "eieio" => self.emit(arm64::DMB_ISH),
            "isync" => {
                self.emit(arm64::DMB_ISH);
                self.instruction_sync_guard(pc, index);
            }
            "addi" | "addis" => self.add_immediate(mnemonic, word),
            "ori" | "oris" | "xori" | "xoris" | "andi." | "andis." => {
                self.logical_immediate(mnemonic, word);
            }
            // Uncounted hints report Exit::Yield before the register move alias.
            "or" if word == YIELD_HINT => self.fallback(decoded, word, pc, index),
            "or" | "and" | "xor" | "nor" | "andc" | "orc" | "nand" | "eqv" => {
                self.logical_register(mnemonic, word, rc);
            }
            "extsb" => self.extend_signed(word, 8, rc),
            "extsh" => self.extend_signed(word, 16, rc),
            "extsw" => self.extend_signed(word, 32, rc),
            "add" | "subf" | "neg" if !oe => self.add_or_subtract(mnemonic, word, rc),
            "divw" | "divd" | "divwu" | "divdu" if !oe => self.divide(mnemonic, word, rc),
            "mullw" | "mulld" | "mulhw" if !oe => self.multiply(mnemonic, word, rc),
            "mulhwu" | "mulhd" | "mulhdu" => self.multiply(mnemonic, word, rc),
            "rlwinm" | "rldicl" | "rldicr" => self.rotate_immediate(mnemonic, word, rc),
            "cmpi" | "cmpli" | "cmp" | "cmpl" => self.compare(mnemonic, word),
            "sradi" => self.shift_doubleword_arithmetic_immediate(word, rc),
            "sraw" | "srad" => self.shift_right_algebraic(mnemonic == "srad", word, rc),
            "srawi" => self.shift_word_arithmetic_immediate(word, rc),
            "slw" | "srw" | "sld" | "srd" => self.logical_shift(mnemonic, word, rc),
            "rldimi" | "rlwimi" => self.rotate_insert(mnemonic == "rldimi", word, rc),
            "addic" | "addic." | "subfic" => self.carry_immediate(mnemonic, word),
            "subfc" | "subfe" | "addze" | "addme" | "addc" | "adde" | "subfze" | "subfme"
                if !oe =>
            {
                self.carry_register(mnemonic, word, rc);
            }
            "mulli" => self.multiply_immediate(word),
            "cntlzw" | "cntlzd" => self.count_leading_zeros(mnemonic == "cntlzd", word, rc),
            // Cache hints and flushes: nothing to do, as in the interpreter
            // (`system::no_operation`)
            "dcbt" | "dcbtst" | "dcbst" | "dcbf" => {}
            "dcbz" | "dcbz128" => {
                let bytes = if mnemonic == "dcbz" { 32 } else { 128 };
                self.zero_block(decoded.handler, bytes, word, pc, index);
            }
            "lwarx" | "stwcx." | "ldarx" | "stdcx." if self.native_reservations && lse() => {
                let store = matches!(mnemonic, "stwcx." | "stdcx.");
                let bytes = if matches!(mnemonic, "lwarx" | "stwcx.") {
                    WORD_BYTES
                } else {
                    DOUBLEWORD_BYTES
                };
                self.reserved_access(decoded.handler, store, bytes, word, pc, index);
            }
            "twi" | "tdi" => {
                let wide = mnemonic == "tdi";
                self.trap_immediate(decoded.handler, wide, word, pc, index);
            }
            "rlwnm" => self.rotate_word_register(word, rc),
            "mfcr" => self.read_cr_fields(rt(word), u32::MAX),
            "mfocrf" => self.read_cr_fields(rt(word), nibble_field_mask(field(word, 12, 8))),
            "mtcrf" | "mtocrf" => {
                self.write_cr_fields(rt(word), nibble_field_mask(field(word, 12, 8)))
            }
            "crand" | "cror" | "crxor" | "crnand" | "crnor" | "creqv" | "crandc" | "crorc" => {
                self.cr_logic(mnemonic, word);
            }
            "mfmsr" => self.read_msr(word),
            "mtmsrd" if field(word, 16, 1) == 1 => self.write_msr_limited(word),
            "mftb" | "mfspr" | "mtspr" => self.special_register(decoded, word, pc, index),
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
                if mnemonic == "bc" && !bit31(word) && SIDE_EXITS.with(|on| *on) {
                    self.side_exit_branch(word, pc, index, prev_cr_flags, in_poll);
                } else {
                    self.branch_conditional(mnemonic, word, pc);
                }
            }
            _ => {
                if let Some(access) = access(mnemonic).or_else(|| float_access(mnemonic)) {
                    // Update forms with RA = 0 are invalid. Let the interpreter decide.
                    if !access.update || ra(word) != 0 {
                        self.memory_access(access, word, pc, index, in_poll);
                        return;
                    }
                } else if (!rc && self.scalar_float(decoded.handler, mnemonic, word, pc, index))
                    || self.vector(decoded.handler, mnemonic, word, pc, index)
                {
                    return;
                }
                self.fallback(decoded, word, pc, index);
            }
        }
    }

    /// System calls have a dedicated helper. Other fallbacks pass the interpreter handler.
    fn fallback(&mut self, decoded: &Decoded, word: u32, pc: u32, index: usize) {
        let handler = (decoded.mnemonic != "sc").then_some(decoded.handler);
        self.emit_fallback(handler, word, pc, index);
    }

    fn prepare_fallback(&mut self, pc: u32) {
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
    }

    fn emit_fallback(&mut self, handler: Option<u64>, word: u32, pc: u32, index: usize) {
        self.prepare_fallback(pc);
        let (helper, first) = match handler {
            Some(address) => {
                self.asm.load_constant(true, 1, address);
                (self.helpers.fallback, 2)
            }
            None => (self.helpers.system_call, 1),
        };
        self.asm.load_constant(true, first, word as u64);
        self.asm.load_constant(true, first + 1, pc as u64);
        self.asm.load_constant(true, first + 2, index as u64);
        self.call(helper, None);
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
            self.emit_fallback(Some(handler), word, pc, index);
            return;
        }
        let entry = self.slow_entry();
        let value = self.src(ra(word), A);
        self.compare_immediate(wide, value, simm16(word));
        for (bit, condition) in CONDITIONS {
            if conditions & bit != 0 {
                self.asm.b_cond_to(condition, entry.label);
            }
        }
        let join = self.bind_join();
        self.push_handler_slow(entry, join, handler, word, pc, index, None);
    }

    /// dcbz / dcbz128: the aligned 32 / 128 bytes holding the address are zeroed (never across
    /// a page); pages with code and unmapped ones go to the interpreter's handler.
    fn zero_block(&mut self, handler: u64, bytes: u32, word: u32, pc: u32, index: usize) {
        use host::*;
        // Bulk cache-line zeroing is never a lock/pointer publication; skip DMB ISHST
        // (subsequent 32/64-bit stores still emit a barrier ordering this zeroing first).
        if !self.fast {
            self.emit_fallback(Some(handler), word, pc, index);
            return;
        }
        self.effective_address(Form::Indexed, word);
        self.emit(arm64::clear_low_bits(
            ADDRESS,
            ADDRESS,
            bytes.trailing_zeros(),
        ));
        let entry = self.slow_entry();
        let (base, offset) = if self.fastmem {
            (SPARE, ADDRESS)
        } else {
            self.translate_page_table([A, B, C, D], true, 1, entry.label);
            (PHYSICAL, B)
        };
        self.emit(arm64::add_reg(true, B, base, offset, 0));
        self.emit(arm64::movi(0, 0, 0));
        // A GPU watch can protect the page between any two stores. The slow
        // path can restart the aligned zeroing even after a partial write.
        for offset in (0..bytes).step_by(16) {
            self.emit_guest_access(arm64::str_q(0, B, offset), entry.label);
        }
        let join = self.bind_join();
        self.push_handler_slow(entry, join, handler, word, pc, index, None);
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
        result: Option<u32>,
    ) {
        self.slow.push(Slow::Handler {
            entry,
            join,
            handler,
            word,
            pc,
            index,
            result,
        });
    }

    /// Slow accesses in a block share the helper's calling convention and FP mode.
    /// The stub preserves its return address without disturbing the block's frame.
    fn access_stub(&mut self, helper: u64) -> usize {
        let label = self.asm.label();
        self.asm.bind(label);
        let entry = self.asm.code.len();
        self.emit(arm64::stp_pre(FP, LR, -16));
        self.emit(arm64::mov_sp(FP, SP));
        self.call_host(helper);
        self.emit(arm64::ldp_post(FP, LR, 16));
        self.emit(arm64::ret());
        entry
    }

    /// Save guest LR before the outermost call. Inside a shared access stub
    /// x30 already holds a host address. Reload even on faults and syscalls
    /// since the helper can replace the guest's return address.
    fn call(&mut self, helper: u64, stub: Option<usize>) {
        self.emit(arm64::str_x(LR, host::STATE, lr()));
        if let Some(target) = stub {
            // Both ends are in the cold part; placement never moves them apart.
            self.emit(arm64::bl(target as i32 - self.asm.code.len() as i32));
        } else {
            self.call_host(helper);
        }
        self.emit(arm64::ldr_x(LR, host::STATE, lr()));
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
            Slow::DotNanOverflow {
                entry,
                exact,
                join,
                count,
                factors,
            } => {
                self.asm.bind(entry);
                self.emit_dot_nan_overflow_repair(count, factors, exact);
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
                direct_index,
                update_register,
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
                if let Some(base) = direct_index {
                    // This argument precedes save_chain. Only the block
                    // cache was spilled at slow entry. Pinned bases are live
                    // even when a faulting load also targets its own base.
                    if let Some(reg) = self.layout.pinned(base) {
                        self.emit(arm64::mov(1, reg));
                    } else {
                        self.emit(arm64::ldr_w(1, STATE, gpr(base)));
                    }
                } else {
                    self.emit(arm64::mov(1, ADDRESS));
                }
                self.emit(arm64::movz(true, 2, access.bytes, 0));
                if access.store {
                    // write(context, address, bytes, value, pc, index) -> failed
                    self.asm.load_constant(true, 4, pc as u64);
                    self.asm.load_constant(true, 5, index as u64);
                    self.call(self.helpers.write, write_stub);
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
                    self.call(self.helpers.read, read_stub);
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
                self.reload_for_join(&join);
                // Reloading the cache may have restored the old destination.
                if !access.store && data != VALUE {
                    self.emit(arm64::mov(data, VALUE));
                }
                self.asm.b_to(join.label);
            }
            Slow::SideExit { .. } => unreachable!("placed by side_exits"),
            Slow::Exit(exit) => self.cold_exits([Some(exit), None]),
            Slow::Return {
                entry,
                next,
                pending,
                return_to,
            } => {
                self.bind_slow_entry(entry);
                self.set_pc(next);
                if pending != 0 {
                    self.add_retired(pending);
                }
                self.asm.b_to(return_to);
            }
            Slow::Handler {
                entry,
                join,
                handler,
                word,
                pc,
                index,
                result,
            } => {
                self.bind_slow_entry(entry);
                self.emit_fallback(Some(handler), word, pc, index);
                if let Some(offset) = result {
                    self.emit(arm64::ldr_q(0, STATE, offset));
                }
                self.reload_for_join(&join);
                self.asm.b_to(join.label);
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

    fn compile_words(words: &[u32], options: Options) -> Translation {
        compile_with_mark(words, options, 0)
    }

    fn compile_with_mark(words: &[u32], options: Options, usage_mark: u64) -> Translation {
        use crate::memory::FlatMemory;
        let dispatch = crate::interpreter::InstructionDispatch::<FlatMemory>::new();
        translate(
            0,
            |pc| words.get(pc as usize / 4).copied(),
            |word| {
                let (mnemonic, handler) = dispatch.lookup(word)?;
                Some(Decoded {
                    mnemonic,
                    handler: handler as *const () as u64,
                })
            },
            Helpers {
                usage_mark,
                ..Helpers::for_memory::<FlatMemory>()
            },
            options,
            &|_| None,
            |_| false,
        )
        .unwrap()
    }

    #[test]
    fn float_link_entry_preserves_the_usage_mark_and_uses_the_final_loop_mode() {
        let options = Options {
            record_starts: true,
            ..Options::default()
        };
        let scalar = compile_with_mark(&[0xFC85_302A], options, 0x1000); // fadd f4,f5,f6
        assert_eq!(scalar.float_entry.mode, FloatMode::Scalar);
        let entry = usize::from(scalar.float_entry.bytes) / arm64::INSTRUCTION_BYTES;
        assert_eq!(scalar.code[entry - 1], arm64::msr_fpcr(host::CALL));
        let mark = &scalar.code[entry..scalar.starts[0] as usize];
        assert_eq!(mark.len(), 2);
        assert_eq!(mark[1], arm64::strb(arm64::ZR, host::CALL, 0));

        if SIDE_EXITS.with(|on| *on) && LOOP_BINDING.with(|on| *on) {
            let body = [
                0x1061_100A, // vaddfp v3,v1,v2
                0x1000_0644, // mtvscr v0 falls back, forcing software flushing
                0x4200_FFF8, // bdnz to the first instruction
            ];
            let vector = compile_words(&body, options);
            assert_eq!(vector.float_entry.mode, FloatMode::Default);
            let entry = usize::from(vector.float_entry.bytes) / arm64::INSTRUCTION_BYTES;
            assert_eq!(vector.code[entry - 1], arm64::msr_fpcr(host::CALL));
            assert!(entry <= vector.starts[0] as usize);
        }
    }

    #[test]
    fn direct_links_keep_the_lookup_out_of_line_but_indirect_exits_use_it() {
        let lookup_jump = arm64::br(host::E);
        for word in [0x4800_0100, 0x4182_0102, 0x4182_0100] {
            // b, beqa, beq (the last may use an out-of-line side exit).
            let block = compile_words(&[word], Options::default());
            let (hot, cold) = block.code.split_at(block.cold_start);
            assert!(!hot.contains(&lookup_jump));
            assert!(cold.contains(&lookup_jump));
            if LATE_LINKS.with(|on| *on) {
                assert!(block.pending_links.iter().any(|&(at, _)| at < hot.len()));
            }
        }
        for word in [0x4E80_0020, 0x4D82_0020] {
            // blr, beqlr
            let block = compile_words(&[word], Options::default());
            let (hot, cold) = block.code.split_at(block.cold_start);
            assert!(hot.contains(&lookup_jump));
            assert!(!cold.contains(&lookup_jump));
        }
    }

    #[test]
    fn budget_and_unlinked_exits_reach_the_same_cold_stub_across_a_chunk() {
        use super::super::{exec_memory, place_split, split_bytes};
        use arm64::Branch;

        for fastmem in [false, true] {
            let options = Options {
                fast: true,
                fastmem,
                ..Default::default()
            };
            let reached = if RegisterLayout::uses_counters(fastmem) {
                cond::LS
            } else {
                cond::HS
            };
            for word in [0x4800_0100, 0x4182_0100, 0x4D82_0020] {
                // b, beq (including the taken side exit), beqlr (direct fallthrough).
                let mut block = compile_words(&[word], options);
                let (_, cold) = split_bytes(&block);
                let cold = cold.next_multiple_of(exec_memory::PATH_ALIGNMENT);
                let bases = (0, (exec_memory::CHUNK_BYTES - cold) as u64);
                let placed = place_split(&mut block, bases.0, bases.1);
                if word == 0x4800_0100 && LATE_LINKS.with(|on| *on) {
                    // The patchable B ends the hot path, with no landing pad.
                    assert_eq!(block.pending_links, [(placed.hot.len() - 1, 0x100)]);
                }
                for &(link, _) in &block.pending_links {
                    let &(_, target, _) = block
                        .branches
                        .iter()
                        .find(|&&(at, _, kind)| at == link && matches!(kind, Branch::Always))
                        .expect("relocated B to cold lookup");
                    assert!(target >= block.cold_start);
                    let offset = ((placed.address(target) - placed.address(link)) / 4) as i64;
                    assert_eq!(placed.hot[link], Branch::Always.encode(offset).unwrap());
                    assert_eq!(
                        placed.hot[link - 1],
                        Branch::Condition(reached).encode(offset + 1).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn pinned_registers_stay_out_of_the_block_allocator() {
        for fastmem in [true, false] {
            let layout = registers::RegisterLayout::new(fastmem);
            for guest in (0..32).chain([CR_GUEST, CTR_GUEST]) {
                if let Some(host) = layout.pinned(guest) {
                    assert!(!layout.gp_cache.contains(&host));
                }
            }
        }
    }

    #[test]
    fn pinned_writes_stay_in_the_chain_until_the_shared_return() {
        let (frame, exit, helper) = shared_frame();
        for fastmem in [false, true] {
            let block = compile_words(
                &[0x3821_0004, 0x3BFF_FFFF, 0x4800_0100], // addi r1,r1,4; addi r31,r31,-1; b
                Options {
                    fast: true,
                    fastmem,
                    ..Default::default()
                },
            );
            let hot = &block.code[..block.cold_start];
            assert!(hot.contains(&arm64::add_imm(true, host::GPR1, host::GPR1, 4)));
            assert!(hot.contains(&arm64::sub_imm(true, host::GPR31, host::GPR31, 1)));
            for (host, guest) in [(host::GPR1, 1), (host::GPR31, 31)] {
                let store = cache_store(host, guest);
                assert!(
                    frame[exit / arm64::INSTRUCTION_BYTES..helper / arm64::INSTRUCTION_BYTES]
                        .contains(&store)
                );
                assert!(frame[helper / arm64::INSTRUCTION_BYTES..].contains(&store));
                assert!(
                    frame[helper / arm64::INSTRUCTION_BYTES..].contains(&cache_load(host, guest))
                );
                // Ignore the source register when looking for a store to this slot.
                assert!(block.code[..block.cold_start]
                    .iter()
                    .all(|word| word & !31 != store & !31));
            }
        }
    }

    #[test]
    fn fastmem_register_offsets_save_one_instruction_and_keep_the_fault_site() {
        let options = Options {
            fast: true,
            fastmem: true,
            ..Default::default()
        };
        // r1 is pinned, so no load of the base register obscures the difference.
        for (word, shifted, bytes, load) in [
            (0x8061_0000, 0x8061_0004, 4, true),  // lwz r3,0(r1)
            (0x9061_0000, 0x9061_0004, 4, false), // stw r3,0(r1)
            (0xE861_0000, 0xE861_0004, 8, true),  // ld r3,0(r1)
            (0xE861_0002, 0xE861_0006, 4, true),  // lwa r3,0(r1)
            (0xF861_0000, 0xF861_0004, 8, false), // std r3,0(r1)
            (0x7C60_082E, 0x8061_0004, 4, true),  // lwzx r3,0,r1
            (0x7C60_09AE, 0x9861_0004, 1, false), // stbx r3,0,r1
        ] {
            let block = compile_words(&[word], options);
            let other = compile_words(&[shifted], options);
            assert_eq!(block.memory_words + 1, other.memory_words, "{word:08X}");
            let (site, _) = block.fault_sites[0];
            let op = block.code[site];
            assert_eq!(
                op,
                arm64::load_store_uxtw(bytes, load, op & 31, host::SPARE, host::GPR1),
                "{word:08X}"
            );
        }
    }

    #[test]
    fn every_cache_zero_store_can_fault_after_page_protection_changes() {
        for (word, bytes) in [(0x7C00_07EC, 32), (0x7C20_07EC, 128)] {
            let block = compile_words(
                &[word],
                Options {
                    fast: true,
                    fastmem: true,
                    ..Default::default()
                },
            );
            let slow = block.fault_sites[0].1;
            for offset in (0..bytes).step_by(16) {
                let store = arm64::str_q(0, host::B, offset);
                let pc = block.code.iter().position(|&op| op == store).unwrap();
                assert!(block.fault_sites.contains(&(pc, slow)), "offset {offset}");
            }
        }
    }

    #[test]
    fn code_map_groups_yield_hints_without_changing_emitted_code() {
        let mut words = [YIELD_HINT; MAX_BLOCK_INSTRUCTIONS];
        let hints = words.len() - 2;
        words[hints..].copy_from_slice(&[0x3863_0001, 0x4400_0002]);
        let compile = |record_starts| {
            compile_words(
                &words,
                Options {
                    count_yield_hints: true,
                    record_starts,
                    ..Default::default()
                },
            )
        };
        let plain = compile(false);
        let mapped = compile(true);
        assert_eq!(plain.code, mapped.code);
        assert_eq!(plain.starts.capacity(), 0);
        assert_eq!(mapped.starts.len(), words.len());
        assert!(mapped.starts[..hints]
            .iter()
            .all(|&pc| pc == mapped.starts[0]));
        assert!(mapped.starts[hints - 1] < mapped.starts[hints]);
        assert!(mapped.starts[hints] < mapped.starts[hints + 1]);
    }

    #[test]
    fn grouped_hints_leave_the_last_hint_for_the_poll_observer() {
        let words = [
            YIELD_HINT,
            YIELD_HINT,
            YIELD_HINT,
            0x80e4_0000, // lwz r7,0(r4)
            0x2c07_0000, // cmpwi r7,0
            0x4082_ffec, // bne to the first hint
        ];
        for report_poll_hints in [false, true] {
            let block = compile_words(
                &words,
                Options {
                    count_yield_hints: true,
                    report_poll_hints,
                    record_starts: true,
                    ..Default::default()
                },
            );
            assert_eq!(block.starts[0], block.starts[1]);
            assert_eq!(block.starts[1] < block.starts[2], report_poll_hints);
            assert!(block.starts[2] < block.starts[3]);
        }
    }

    #[test]
    fn every_pass_uses_one_decode_up_to_the_terminator() {
        let dispatch = crate::interpreter::InstructionDispatch::<crate::memory::FlatMemory>::new();
        let helpers = Helpers {
            fallback: 0,
            system_call: 0,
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
                Options::default(),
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
}
