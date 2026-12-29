// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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
pub mod shared;
mod store_profile;
pub use store_profile::{StoreCounts, StoreProfile};
#[cfg(test)]
mod tests;
mod translate;
mod usage;

pub use shared::{SharedCodeCache, SharedJitWorker};

use crate::interpreter::{invoke, Exit, Flow, Handler, Interpreter};
use crate::memory::{FastTables, Memory, PagedView};
use crate::state::{ReservationClock, ThreadState};
use exec_memory::ExecMemory;
use std::sync::atomic::{fence, Ordering};
use std::sync::Arc;

const PAGE_SHIFT: u32 = 12;
const PAGE_COUNT: usize = 1 << (32 - PAGE_SHIFT);
const SLOTS: usize = 1 << (PAGE_SHIFT - 2);

/// Pin the counter across calls into memory handlers. Repeated slices on the
/// same RAM (including worker views) need no atomic reference count updates.
fn bind_clock(
    bound: &mut Option<Arc<ReservationClock>>,
    current: &Arc<ReservationClock>,
) -> *const ReservationClock {
    if bound.as_ref().is_none_or(|old| !Arc::ptr_eq(old, current)) {
        *bound = Some(current.clone());
    }
    Arc::as_ptr(current)
}

/// PowerPC Book I, integer comparisons. Native instructions can update
/// XER.CA, but all writes of XER.SO go through an interpreter handler or
/// call hook. Refresh these bytes whenever either can resume the chain.
fn comparison_fields(state: &ThreadState) -> [u8; 3] {
    use crate::state::cr;
    let so = if state.xer.so { cr::SO } else { 0 };
    [cr::EQ, cr::GT, cr::LT].map(|result| (result | so) as u8)
}

/// What generated code and its helpers share during a chain. The emitter
/// uses fixed offsets for the prefix through stores.
#[repr(C)]
pub struct Context<M: Memory> {
    /// Keep first so LDRB can index by the comparison result directly.
    comparison: [u8; 3],
    /// ARM FPCR.RMode for the current FPSCR[RN], even during VMX execution.
    scalar_rounding: u8,
    /// RAM tables, or fastmem budget and its absolute endpoint. With fastmem
    /// x22/x23 are then loaded from guest state, leaving slot 1 for recovery.
    frame_registers: [u64; 3],
    lookup: *const Lookup,
    /// Retired count at which chained blocks return
    limit: u64,
    /// 16 bytes generated code stores a vector through (an element store picks its word)
    scratch: [u64; 2],
    /// The fastmem base (`FastTables::fastmem`), null without
    fastmem: *mut u8,
    return_address: u64,
    /// Counter owned by the run loop and the epoch of this compiled entry, loaded together
    /// by generated `isync`. Null when the memory has no directly readable counter.
    code_epoch_counter: *const std::sync::atomic::AtomicU64,
    entry_epoch: u64,
    reservation_masks: *const u32,
    reservation_clock: *const ReservationClock,
    /// Fastmem LR still needs the physical address to handle aliases.
    reservation_pages: *const u32,
    /// Shared AArch64 call boundary for all translated blocks.
    helper_entry: u64,
    stores: *mut StoreProfile,
    state: *mut ThreadState,
    memory: *mut M,
    exit: Option<Exit>,
    /// Count interpreted instructions (`FREY_JIT_PROFILE=1`)
    profile: bool,
    /// The run's call hook (`Jit::run_with_calls`): valid while `run_with_calls` runs
    calls: Option<*mut CallHook<'static, M>>,
}

/// What a call hook did with an `sc` (`Jit::run_with_calls`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallAnswer {
    /// Not made: the `sc` leaves guest code as `Exit::SystemCall`
    NotHandled,
    /// Made: continue at the PC left by the hook, in the resulting guest mode
    Continue,
    /// Return control after this call without ending the guest quantum.
    EndSlice,
    /// Made, and the thread's quantum ends (`Exit::CallHandled`)
    EndQuantum,
    PollWait,
}

/// Makes a kernel call at its `sc` (thread state, memory, the `sc`'s address) when it can
/// without leaving guest code; `state.pc` is past the `sc` when it is called
pub type CallHook<'a, M> = dyn FnMut(&mut ThreadState, &mut M, u32) -> CallAnswer + 'a;

const _: () = {
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, frame_registers)
            == translate::CONTEXT_FRAME_REGISTERS as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, lookup)
            == translate::CONTEXT_LOOKUP as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, limit)
            == translate::CONTEXT_LIMIT as usize
    );
    assert!(std::mem::offset_of!(Context<crate::memory::FlatMemory>, comparison) == 0);
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, scratch)
            == translate::CONTEXT_SCRATCH as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, fastmem)
            == translate::CONTEXT_FASTMEM as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, return_address)
            == translate::CONTEXT_RETURN_ADDRESS as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, code_epoch_counter)
            == translate::CONTEXT_CODE_EPOCH_COUNTER as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, entry_epoch)
            == translate::CONTEXT_CODE_EPOCH_COUNTER as usize + 8
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, reservation_masks)
            == translate::CONTEXT_RESERVATION_MASKS as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, reservation_clock)
            == translate::CONTEXT_RESERVATION_CLOCK as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, reservation_pages)
            == translate::CONTEXT_RESERVATION_PAGES as usize
    );
    assert!(
        std::mem::offset_of!(Context<crate::memory::FlatMemory>, helper_entry)
            == translate::CONTEXT_HELPER_ENTRY as usize
    );
};

/// One slot of the lookup cache generated code chains through: guest pc (zero-extended) and
/// block entry. repr(C), 16 bytes (`translate::finish_block`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lookup {
    pc: u64,
    entry: Option<BlockEntry>,
}

const LOOKUP_ENTRIES: usize = 1 << translate::LOOKUP_BITS;
/// No guest pc: the generated comparison never matches
const EMPTY_PC: u64 = u64::MAX;

fn lookup_slot(pc: u32) -> usize {
    // The low bits of the word address (`Emitter::lookup_next_reg` computes the same in one
    // instruction). In a profile of 4.6 thousand hot blocks 2^17 slots by the low bits
    // collided less than 2^16 by a multiplicative hash (162 blocks against 278).
    (pc >> 2) as usize & (LOOKUP_ENTRIES - 1)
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
    ///
    /// On ARM64 the processor's own counter (CNTVCT_EL0, readable in user mode on Linux,
    /// Android and macOS): no library call. The workers take several times a kernel call, and
    /// the system clock for them was 4 % of all host time in Forza Horizon 2's level.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub fn now_nanos() -> u64 {
        /// (first count, nanoseconds a count in 32.32 fixed point: no division per reading)
        static START: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
        let count = || {
            let value: u64;
            // SAFETY: reads a counter register user mode may read; no memory, no flags
            unsafe {
                std::arch::asm!("mrs {}, cntvct_el0", out(reg) value, options(nomem, nostack, preserves_flags))
            };
            value
        };
        let &(first, frequency) = START.get_or_init(|| {
            let frequency: u64;
            // SAFETY: as above, the counter's frequency register
            unsafe { std::arch::asm!("mrs {}, cntfrq_el0", out(reg) frequency, options(nomem, nostack, preserves_flags)) };
            (count(), ((1_000_000_000u128 << 32) / frequency.max(1) as u128) as u64)
        });
        let &(first, scale) = &(first, frequency);
        ((count().wrapping_sub(first) as u128 * scale as u128) >> 32) as u64
    }

    #[cfg(not(target_arch = "aarch64"))]
    pub fn now_nanos() -> u64 {
        static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        EPOCH
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_nanos() as u64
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
                        .filter_map(|part| {
                            u32::from_str_radix(part.trim().trim_start_matches("0x"), 16).ok()
                        })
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
            std::env::var("FREY_TRACE_PC_FROM")
                .ok()
                .and_then(|text| text.parse::<f64>().ok())
                .map_or(0, |s| (s * 1e9) as u64)
        });
        if now_nanos() < from {
            return true;
        }
        static EACH: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        static SEEN: std::sync::Mutex<Option<std::collections::HashMap<u32, u32>>> =
            std::sync::Mutex::new(None);
        let Some(each) = *EACH.get_or_init(|| {
            std::env::var("FREY_TRACE_PC_EACH")
                .ok()
                .and_then(|text| text.parse().ok())
        }) else {
            return false;
        };
        let mut seen = SEEN.lock().unwrap_or_else(|poison| poison.into_inner());
        let count = seen
            .get_or_insert_with(Default::default)
            .entry(pc)
            .or_default();
        *count += 1;
        *count > each
    }

    /// How often each traced address ran, whatever FREY_TRACE_PC_EACH and _FROM left out of
    /// the records: "did this code run at all, and how much" in one run
    fn hits() -> &'static [std::sync::atomic::AtomicU64] {
        static HITS: std::sync::OnceLock<Vec<std::sync::atomic::AtomicU64>> =
            std::sync::OnceLock::new();
        HITS.get_or_init(|| addresses().iter().map(|_| Default::default()).collect())
    }

    /// (traced address, times it ran) in FREY_TRACE_PC order
    pub fn hit_counts() -> Vec<(u32, u64)> {
        let counts = hits()
            .iter()
            .map(|count| count.load(std::sync::atomic::Ordering::Relaxed));
        addresses().iter().copied().zip(counts).collect()
    }

    /// FREY_TRACE_PC_DISTINCT=<register>: every distinct (traced address, that register, link
    /// register) with how often it came, whatever _EACH left out of the records: "which
    /// objects reach this function, and from where" in one run
    type Distinct = std::collections::HashMap<(u32, u32, u32), u64>;
    static DISTINCT: std::sync::Mutex<Option<Distinct>> = std::sync::Mutex::new(None);

    fn distinct_register() -> Option<usize> {
        static REGISTER: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        *REGISTER.get_or_init(|| {
            std::env::var("FREY_TRACE_PC_DISTINCT")
                .ok()
                .and_then(|text| text.parse().ok())
                .filter(|&r| r < 32)
        })
    }

    /// (traced address, register value, link register, count), most frequent first
    pub fn distinct_values() -> Vec<(u32, u32, u32, u64)> {
        let map = DISTINCT.lock().unwrap_or_else(|poison| poison.into_inner());
        let mut list: Vec<_> = map
            .iter()
            .flatten()
            .map(|(&(pc, value, lr), &count)| (pc, value, lr, count))
            .collect();
        list.sort_by_key(|&(pc, value, lr, count)| (pc, std::cmp::Reverse(count), value, lr));
        list
    }

    /// FREY_TRACE_PC_IF=<register>:<hex low>-<hex high>: traced instructions count and are
    /// noted only while that register's low word is in the range (a hot function, one case)
    fn condition() -> Option<(usize, u32, u32)> {
        static CONDITION: std::sync::OnceLock<Option<(usize, u32, u32)>> =
            std::sync::OnceLock::new();
        *CONDITION.get_or_init(|| {
            let text = std::env::var("FREY_TRACE_PC_IF").ok()?;
            let (register, range) = text.split_once(':')?;
            let (low, high) = range.split_once('-')?;
            let register: usize = register.parse().ok().filter(|&r| r < 32)?;
            Some((
                register,
                u32::from_str_radix(low, 16).ok()?,
                u32::from_str_radix(high, 16).ok()?,
            ))
        })
    }

    /// Notes the traced instruction; false when FREY_TRACE_PC_EACH / _FROM / _IF left it out
    pub(super) fn note(pc: u32, state: &crate::state::ThreadState) -> bool {
        if let Some((register, low, high)) = condition() {
            let value = state.gpr[register] as u32;
            if value < low || value > high {
                return false;
            }
        }
        if let Some(index) = addresses().iter().position(|&address| address == pc) {
            hits()[index].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(register) = distinct_register() {
            let key = (pc, state.gpr[register] as u32, state.lr as u32);
            let mut map = DISTINCT.lock().unwrap_or_else(|poison| poison.into_inner());
            *map.get_or_insert_with(Default::default)
                .entry(key)
                .or_default() += 1;
        }
        if over_limit(pc) {
            return false;
        }
        let registers = REGISTERS.map(|register| state.gpr[register] as u32);
        let nanos = now_nanos();
        let lr = state.lr as u32;
        // FREY_TRACE_PC_PRINT=1: the record at once on stderr, whatever mode runs the threads
        // (the parallel run keeps records in its journal only); bound it with _EACH
        static PRINT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *PRINT.get_or_init(|| std::env::var_os("FREY_TRACE_PC_PRINT").is_some()) {
            // FREY_TRACE_PC_VR=<n>[,<n>...]: those vector registers too, as four floats each
            static VECTORS: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
            let vectors = VECTORS.get_or_init(|| {
                std::env::var("FREY_TRACE_PC_VR")
                    .map(|text| {
                        text.split(',')
                            .filter_map(|part| part.trim().parse().ok())
                            .filter(|&n| n < 128)
                            .collect()
                    })
                    .unwrap_or_default()
            });
            let vectors: Vec<String> = vectors
                .iter()
                .map(|&n| {
                    let value = state.vr[n];
                    let floats: [f32; 4] =
                        std::array::from_fn(|i| f32::from_bits((value >> (96 - 32 * i)) as u32));
                    format!(" v{n} {floats:?}")
                })
                .collect();
            eprintln!(
                "trace pc {pc:08X}: registers {registers:08X?} lr {lr:08X} cr {:08X}{} retired {} at {:.6} s",
                state.cr,
                vectors.concat(),
                state.retired_instructions,
                nanos as f64 / 1e9
            );
        }
        RECORDS.with(|records| {
            records.borrow_mut().push(Record {
                nanos,
                pc,
                registers,
                lr,
            })
        });
        true
    }

    /// FREY_TRACE_PC_ALL=1 (with _PRINT): every general register of a noted instruction, the
    /// four words each one points at when it holds a mapped address (`read`), and the calls
    /// that led to it (link register, then the saved links of the stack's back chain)
    pub(super) fn print_all(
        pc: u32,
        state: &crate::state::ThreadState,
        mut read: impl FnMut(u32) -> Option<u32>,
    ) {
        static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ALL.get_or_init(|| std::env::var_os("FREY_TRACE_PC_ALL").is_some()) {
            return;
        }
        let mut text = format!("trace pc {pc:08X} all:");
        for (register, value) in state.gpr.iter().enumerate() {
            let value = *value as u32;
            text.push_str(&format!(" r{register}={value:08X}"));
            if value >= 0x1000_0000 && value & 3 == 0 {
                let words: Vec<String> = (0..4)
                    .map_while(|i| read(value.wrapping_add(4 * i)))
                    .map(|w| format!("{w:08X}"))
                    .collect();
                if !words.is_empty() {
                    text.push_str(&format!("[{}]", words.join(" ")));
                }
            }
        }
        // The calls that led here: the stack's back chain, each frame's saved link 8 bytes
        // below the caller's frame
        const FRAMES: usize = 16;
        const SAVED_LINK: u32 = 8;
        let mut calls = vec![format!("{:08X}", state.lr as u32)];
        let mut frame = state.gpr[1] as u32;
        while calls.len() < FRAMES {
            let Some(caller) = read(frame).filter(|&caller| caller > frame) else {
                break;
            };
            match read(caller.wrapping_sub(SAVED_LINK)) {
                Some(link) if link != 0 => calls.push(format!("{link:08X}")),
                _ => break,
            }
            frame = caller;
        }
        text.push_str(&format!(" calls {}", calls.join(" ")));
        eprintln!("{text}");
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
/// ARM does (Fable II's loader corrupted its lists 3 runs in 5 without it). Translated loads
/// that decide a branch are ordered before later ones too (`translate::acquire`).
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

/// What generated code left its fast paths for on this host thread, for the freeze journal's
/// long quanta (`take_slow_work`): a quantum of normal instruction count can still be slow
#[derive(Clone, Copy, Debug, Default)]
pub struct SlowWork {
    /// Blocks translated, and the host time that took
    pub compiles: u64,
    pub compile_nanos: u64,
    /// Instructions the interpreter ran for generated code (kernel calls not counted)
    pub fallbacks: u64,
    /// Memory accesses that took the slow path (flagged pages, MMIO, faults)
    pub slow_reads: u64,
    pub slow_writes: u64,
}

thread_local! {
    static SLOW_WORK: std::cell::Cell<SlowWork> = const {
        std::cell::Cell::new(SlowWork {
            compiles: 0,
            compile_nanos: 0,
            fallbacks: 0,
            slow_reads: 0,
            slow_writes: 0,
        })
    };
}

fn note_slow_work(change: impl FnOnce(&mut SlowWork)) {
    SLOW_WORK.with(|cell| {
        let mut work = cell.get();
        change(&mut work);
        cell.set(work);
    });
}

/// This host thread's slow work since the last call, cleared
pub fn take_slow_work() -> SlowWork {
    SLOW_WORK.with(|cell| cell.replace(SlowWork::default()))
}

/// The interpreted instruction words with their counts (empty unless profiling).
pub fn fallback_profile() -> Vec<(u32, u64)> {
    let profile = FALLBACK_PROFILE
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    profile
        .as_ref()
        .map(|map| map.iter().map(|(&word, &count)| (word, count)).collect())
        .unwrap_or_default()
}

/// Keep trace and profile observations before the handler or call hook mutates state.
fn observe_helper<M: Memory>(
    state: &ThreadState,
    memory: &mut M,
    profile: bool,
    pc: u32,
    word: u32,
) {
    // Helpers run with FPCR[24:22] (FZ and RMode) clear (`translate::Emitter::call`)
    #[cfg(all(test, target_arch = "aarch64"))]
    assert_eq!(
        fpcr_mode_bits(),
        0,
        "helper called with non-zero FPCR mode bits"
    );
    if profile {
        let mut profile = FALLBACK_PROFILE
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        *profile
            .get_or_insert_with(Default::default)
            .entry(word)
            .or_default() += 1;
    }
    if trace::traced(pc) && trace::note(pc, state) {
        trace::print_all(pc, state, |address| memory.read_u32(address).ok());
    }
}

/// The translator has already decoded `sc`. No interpreter handler address is needed.
extern "C" fn system_call<M: Memory>(
    context: *mut Context<M>,
    word: u32,
    pc: u32,
    index: u64,
) -> u64 {
    // SAFETY: this block runs inside the call that owns the context and both borrows.
    let context = unsafe { &mut *context };
    let (state, memory) = unsafe { (&mut *context.state, &mut *context.memory) };
    observe_helper(state, memory, context.profile, pc, word);
    let next = pc.wrapping_add(4);
    if let Some(hook) = context.calls {
        state.pc = next;
        // SAFETY: run_with_calls supplied the hook for this run alone.
        let answer = unsafe { (*hook)(state, memory, pc) };
        context.comparison = comparison_fields(state);
        context.scalar_rounding = translate::scalar_rounding(state.fpscr);
        match answer {
            // A replacement RAM needs fresh tables and a new clock on re-entry.
            CallAnswer::Continue
                if Arc::as_ptr(memory.reservation_clock()) == context.reservation_clock =>
            {
                // The hook may have run a different guest on this worker.
                crate::state::note_running_thread(state);
                // A direct link assumes the fall-through PC, 32-bit mode and unchanged code.
                if state.pc == next
                    && !interpreted_mode(state)
                    && memory.code_epoch() == context.entry_epoch
                {
                    return HELPER_NEXT;
                }
                state.retired_instructions += index + 1;
                return HELPER_BRANCHED;
            }
            CallAnswer::Continue | CallAnswer::EndSlice => {
                state.retired_instructions += index + 1;
                return HELPER_EXIT;
            }
            CallAnswer::EndQuantum | CallAnswer::PollWait => {
                state.retired_instructions += index + 1;
                context.exit = Some(Exit::CallHandled {
                    poll: answer == CallAnswer::PollWait,
                });
                return HELPER_EXIT;
            }
            CallAnswer::NotHandled => {}
        }
    }
    memory.note_instruction(pc, state.lr as u32);
    state.pc = next;
    state.retired_instructions += index + 1;
    context.exit = Some(Exit::system_call(word));
    HELPER_EXIT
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
    observe_helper(state, memory, context.profile, pc, word as u32);
    note_slow_work(|work| work.fallbacks += 1);
    // Consume a fault routed here so it cannot leak to a later scalar write.
    let fault = crate::fastmem::take_last_fault();
    memory.note_instruction(pc, state.lr as u32);
    let epoch = memory.code_epoch();
    let mode = interpreted_mode(state);
    let mut result = invoke(handler, state, memory, pc, word as u32);
    context.comparison = comparison_fields(state);
    context.scalar_rounding = translate::scalar_rounding(state.fpscr);
    if let (Ok(_), Some(fault)) = (&result, fault) {
        let memory = unsafe { &mut *context.memory };
        if !memory.store_faulted(fault.guest, fault.entered) && !memory.load_faulted(fault.guest) {
            use crate::fastmem::patches::{self, Access};
            patches::record(memory, fault, pc, Access::Fallback);
        }
    }
    let mode_changed = interpreted_mode(unsafe { &*context.state }) != mode;
    if unsafe { &*context.memory }.code_epoch() != epoch || mode_changed {
        // Generated code checks only the limit at block ends: this one stops it
        context.limit = 0;
        // The instruction changed code, or the mode blocks are translated for (MSR[SF] 0:
        // `interpreted_mode`): the block ends after it, as a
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
fn fail<M: Memory>(context: &mut Context<M>, fault: impl Into<Exit>, pc: u64, index: u64) {
    // SAFETY: as in `fallback`
    let state = unsafe { &mut *context.state };
    state.pc = pc as u32;
    state.retired_instructions += index;
    context.exit = Some(fault.into());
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
    note_slow_work(|work| work.slow_reads += 1);
    let fault = crate::fastmem::take_last_fault();
    let value = match bytes {
        1 => memory
            .load_array(address)
            .map(|b| u8::from_be_bytes(b) as u64),
        2 => memory
            .load_array(address)
            .map(|b| u16::from_be_bytes(b) as u64),
        4 => memory
            .load_array(address)
            .map(|b| u32::from_be_bytes(b) as u64),
        _ => memory.load_array(address).map(u64::from_be_bytes),
    };
    if let (Ok(_), Some(fault)) = (&value, fault) {
        if !memory.load_faulted(fault.guest) {
            use crate::fastmem::patches::{self, Access};
            patches::record(memory, fault, pc as u32, Access::Load);
        }
    }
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
    note_slow_work(|work| work.slow_writes += 1);
    // The fault that sent this store here, when it came by one
    let fault = crate::fastmem::take_last_fault();
    let epoch = memory.code_epoch();
    // The store's own address for the write watch (no link register here)
    memory.note_instruction(pc as u32, 0);
    let written = match bytes {
        1 => memory.write_u8(address, value as u8),
        2 => memory.write_u16(address, value as u16),
        4 => memory.write_u32(address, value as u32),
        _ => memory.write_u64(address, value),
    };
    if let (Ok(()), Some(fault)) = (&written, fault) {
        if !memory.store_faulted(fault.guest, fault.entered) {
            use crate::fastmem::patches::{self, Access};
            patches::record(
                memory,
                fault,
                pc as u32,
                Access::Store(address, bytes as usize),
            );
        }
    }
    let code_changed = memory.code_epoch() != epoch;
    if code_changed {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum MemoryMode {
    Calls,
    Paged { tracked: bool },
    Fastmem { tracked: bool },
}

/// One interval per run, including linked blocks and helpers. A newly
/// installed watch can tell when any earlier direct stores have drained.
struct PagedExecution {
    view: Arc<PagedView>,
    outer: bool,
}

impl PagedExecution {
    fn enter(view: Arc<PagedView>) -> Self {
        // A call hook can reenter the JIT on this view. Keep the outer run odd.
        let outer = view.sequence.fetch_or(1, Ordering::SeqCst) & 1 == 0;
        // Publish entry before generated code loads page flags or store masks.
        fence(Ordering::SeqCst);
        Self { view, outer }
    }

    fn masks(run: Option<&Self>) -> *const u32 {
        match run {
            Some(run) if !run.view.masks.is_empty() => run.view.masks.as_ptr().cast(),
            _ => std::ptr::null(),
        }
    }
}

impl Drop for PagedExecution {
    fn drop(&mut self) {
        if self.outer {
            self.view.sequence.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl MemoryMode {
    fn from_tables(tables: Option<FastTables>, memory: &impl Memory) -> Self {
        let Some(tables) = tables else {
            return Self::Calls;
        };
        // A block that inlines LR/SC cannot run against a tracking memory.
        let tracked = memory.tracks_reservations();
        if tables.fastmem.is_null() {
            Self::Paged { tracked }
        } else {
            Self::Fastmem { tracked }
        }
    }

    fn options(self, count_yield_hints: bool, record_starts: bool) -> translate::Options {
        translate::Options {
            fast: self != Self::Calls,
            fastmem: matches!(self, Self::Fastmem { .. }),
            native_reservations: matches!(
                self,
                Self::Paged { tracked: false } | Self::Fastmem { tracked: false }
            ),
            count_yield_hints,
            report_poll_hints: false,
            record_starts,
        }
    }

    fn enter_paged(self, memory: &mut impl Memory) -> Option<PagedExecution> {
        if !matches!(self, Self::Paged { tracked: true }) {
            return None;
        }
        memory.paged_execution().map(PagedExecution::enter)
    }
}

type BlockEntry = std::num::NonZeroUsize;

/// One entry and exit frame shared by every generated block.
struct JitFrame {
    _memory: ExecMemory,
    enter: usize,
    leave: u64,
    helper: u64,
}

// SAFETY: the installed stub is immutable; the mapping remains live until drop.
unsafe impl Sync for JitFrame {}

fn jit_frame() -> Option<&'static JitFrame> {
    static FRAME: std::sync::OnceLock<Option<JitFrame>> = std::sync::OnceLock::new();
    FRAME
        .get_or_init(|| {
            let (code, exit, helper) = translate::shared_frame();
            let mut memory = ExecMemory::stub_page()?;
            let bases = memory.block_addresses(code.len() * 4, 0)?;
            memory.install(bases, &code, &[]);
            Some(JitFrame {
                _memory: memory,
                enter: bases.0 as usize,
                leave: bases.0 + exit as u64,
                helper: bases.0 + helper as u64,
            })
        })
        .as_ref()
}

impl JitFrame {
    /// # Safety
    /// The entry and its associated context must be live for the whole call.
    unsafe fn run<M: Memory>(
        &self,
        context: &mut Context<M>,
        block: BlockEntry,
        sites: &crate::fastmem::FaultSites,
    ) -> u64 {
        let entry: unsafe extern "C" fn(*mut ThreadState, *mut Context<M>, BlockEntry) -> u64 =
            unsafe { std::mem::transmute(self.enter) };
        crate::fastmem::with_fault_frame(sites, context.fastmem, || unsafe {
            entry(context.state, context, block)
        })
    }
}

/// FPCR[24:22] (`FZ` and `RMode`) on this thread; must be 0 in Rust code.
#[cfg(all(test, target_arch = "aarch64"))]
pub(crate) fn fpcr_mode_bits() -> u64 {
    let fpcr: u64;
    // SAFETY: reads FPCR only
    unsafe { std::arch::asm!("mrs {}, fpcr", out(reg) fpcr) };
    (fpcr & arm64::FPCR_MODE_MASK) >> arm64::FPCR_MODE_SHIFT
}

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
    /// The shared cache's ring (`shared::ring`): parts dropped, the blocks they held, and
    /// blocks compiled again after their part was dropped
    pub dropped_parts: u64,
    pub dropped_blocks: u64,
    pub regenerated_blocks: u64,
}

pub struct Jit<M: Memory> {
    interpreter: Interpreter<M>,
    stores: StoreProfile,
    reservation_clock: Option<Arc<ReservationClock>>,
    /// None: interpreter only (other hosts, `FREY_INTERPRETER=1`, no executable memory)
    code: Option<ExecMemory>,
    /// Block entries by guest page and slot
    blocks: Box<[Option<Box<[Option<BlockEntry>; SLOTS]>>]>,
    filled: Vec<u32>,
    /// Direct-mapped cache in front of `blocks`, also read by generated code to chain
    lookup: Box<[Lookup]>,
    memory_mode: Option<MemoryMode>,
    epoch: u64,
    statistics: JitStatistics,
    profile: bool,
    /// Spin-wait hints are counted in `ThreadState::yield_hints` by generated code instead of
    /// ending the run with `Exit::Yield` (`count_yield_hints`)
    count_yield_hints: bool,
    /// Fastmem accesses of the generated code and their slow paths (the fault handler's)
    fault_sites: Box<crate::fastmem::FaultSites>,
    /// Exits waiting for their target block: guest target → host addresses of the B to
    /// point at it once translated (`translate::Translation::pending_links`); cleared with
    /// the code memory
    pending_links: std::collections::BTreeMap<u32, Vec<usize>>,
    /// Exits pointed at their target later (report)
    late_links: u64,
    /// Debugging (env `FREY_JIT_MAP=<file>`): a line per compiled block, "host address,
    /// bytes, guest pc, offset in <file>.code" in hex, and "flush" when the code memory was
    /// reused; the block's instructions go to <file>.code. Host profiler samples of generated
    /// code map back to guest code (and to the host instruction) through it
    map: Option<BlockMap>,
}

/// A translated block split for installing: the main path (`hot`, at `hot_base`) and the slow
/// paths (`cold`, at `cold_base`), within reach of each other's conditional branches
/// (`ExecMemory::block_addresses`)
struct Placed {
    hot: Vec<u32>,
    cold: Vec<u32>,
    hot_base: u64,
    cold_base: u64,
    cold_start: usize,
}

impl Placed {
    /// Where instruction `index` of the translation runs
    fn address(&self, index: usize) -> u64 {
        if index < self.cold_start {
            self.hot_base + 4 * index as u64
        } else {
            self.cold_base + 4 * (index - self.cold_start) as u64
        }
    }
}

/// Space of the main and the slow paths.
fn split_bytes(translation: &translate::Translation) -> (usize, usize) {
    let split = translation.cold_start;
    (
        split * arm64::INSTRUCTION_BYTES,
        (translation.code.len() - split) * arm64::INSTRUCTION_BYTES,
    )
}

/// Takes the code buffer, keeping its allocation for the hot path. Only the cold suffix
/// moves to a new buffer. The metadata stays available for installation. Branches between
/// the parts are retargeted.
fn place_split(translation: &mut translate::Translation, hot_base: u64, cold_base: u64) -> Placed {
    let split = translation.cold_start;
    let mut hot = std::mem::take(&mut translation.code);
    let cold = hot.split_off(split);
    let mut placed = Placed {
        hot,
        cold,
        hot_base,
        cold_base,
        cold_start: split,
    };
    let encode = |kind: arm64::Branch, from: u64, to: u64| -> u32 {
        kind.encode((to as i64 - from as i64) / 4)
            .expect("branch between a block's parts out of range")
    };
    for &(at, target, kind) in &translation.branches {
        let word = encode(kind, placed.address(at), placed.address(target));
        if at < split {
            placed.hot[at] = word;
        } else {
            placed.cold[at - split] = word;
        }
    }
    for &(at, target) in &translation.far_jumps {
        let word = encode(arm64::Branch::Always, placed.address(at), target);
        if at < split {
            placed.hot[at] = word;
        } else {
            placed.cold[at - split] = word;
        }
    }
    placed
}

/// `Jit::map`: the map file, the code file and how much code it holds
struct BlockMap {
    lines: std::fs::File,
    code: std::fs::File,
    code_bytes: u64,
}

impl BlockMap {
    fn create(path: &str) -> Option<Self> {
        // One map per JIT (parallel workers each have their own): <path>, <path>.1, ...
        static MADE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let number = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = if number == 0 {
            path.to_string()
        } else {
            format!("{path}.{number}")
        };
        Some(Self {
            lines: std::fs::File::create(&path).ok()?,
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

    /// `starts <entry> <host index of each guest instruction, comma separated>` in hex
    fn starts(&mut self, entry: usize, starts: &[u32]) {
        let list: Vec<String> = starts.iter().map(|start| format!("{start:x}")).collect();
        let line = format!("starts {entry:x} {}\n", list.join(","));
        let _ = std::io::Write::write_all(&mut self.lines, line.as_bytes());
    }

    /// What a block translates: `info <pc> <guest instructions> <main bytes> <slow-path
    /// bytes> <memory accesses>` (for the arena analysis: repeated or overlapping guest code)
    fn block_info(
        &mut self,
        pc: u32,
        instructions: usize,
        main: usize,
        slow: usize,
        accesses: usize,
    ) {
        let line = format!("info {pc:08x} {instructions} {main} {slow} {accesses}\n");
        let _ = std::io::Write::write_all(&mut self.lines, line.as_bytes());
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
        let code = (cfg!(target_arch = "aarch64") && !forced_off && jit_frame().is_some())
            .then(ExecMemory::new)
            .flatten();
        Self {
            pending_links: Default::default(),
            late_links: 0,
            interpreter: Interpreter::new(),
            stores: StoreProfile::default(),
            reservation_clock: None,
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
            memory_mode: None,
            epoch: 0,
            statistics: JitStatistics::default(),
            fault_sites: Default::default(),
            profile: std::env::var("FREY_JIT_PROFILE").is_ok_and(|value| value == "1"),
            count_yield_hints: false,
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

    pub fn patch_report(&self) -> Option<String> {
        self.fault_sites.patch_report()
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
        // Waiting exits lived in the code being dropped
        self.pending_links.clear();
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

    fn lookup(&mut self, pc: u32) -> Option<BlockEntry> {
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

    fn insert(&mut self, pc: u32, entry: BlockEntry) {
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

    fn compile(&mut self, pc: u32, memory: &mut M, mode: MemoryMode) -> Option<BlockEntry> {
        if let Some((low, high)) = jit_range() {
            if pc < low || pc >= high {
                return None;
            }
        }
        let helpers = translate::Helpers::for_memory::<M>();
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
                page[(target >> 2) as usize & (SLOTS - 1)].map(|entry| entry.get() as u64)
            };
            // The block stays inside its page, including all analysis passes.
            memory.watch_code(pc).ok()?;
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
                mode.options(self.count_yield_hints, self.map.is_some()),
                &linked,
                |_| false,
            )?;
            if memory.code_epoch() != self.epoch {
                // The run loop will discard code and links from the previous epoch.
                return None;
            }
            let (hot, cold) = split_bytes(&attempt);
            if let Some((hot_base, cold_base)) = self.code.as_ref()?.block_addresses(hot, cold) {
                translation = Some((attempt, hot_base, cold_base));
                break;
            }
            self.flush();
        }
        let (mut translation, hot_base, cold_base) = translation?;
        let bytes = translation.code.len() * arm64::INSTRUCTION_BYTES;
        let placed = place_split(&mut translation, hot_base, cold_base);
        self.code
            .as_mut()?
            .install((hot_base, cold_base), &placed.hot, &placed.cold);
        let entry = hot_base as usize;
        for &(access, resume) in &translation.fault_sites {
            self.fault_sites.add(
                placed.address(access) as usize,
                placed.address(resume) as usize,
            );
        }
        // This block's exits to blocks not translated yet wait for them; exits that waited
        // for this block jump into it now
        for &(at, target) in &translation.pending_links {
            self.pending_links
                .entry(target)
                .or_default()
                .push(placed.address(at) as usize);
        }
        if let Some(waiting) = self.pending_links.remove(&pc) {
            let into = entry as u64;
            for site in waiting {
                if let Some(word) = arm64::Branch::Always.encode((into as i64 - site as i64) / 4) {
                    if let Some(code) = &mut self.code {
                        code.patch_instruction(site as *const u8, word);
                        self.late_links += 1;
                    }
                }
            }
        }
        if let Some(map) = &mut self.map {
            map.block(entry, pc, &placed.hot);
            map.block(cold_base as usize, pc, &placed.cold);
            map.starts(entry, &translation.starts);
        }
        self.statistics.blocks += 1;
        self.statistics.guest_instructions += translation.instructions as u64;
        self.statistics.code_bytes += bytes as u64;
        self.statistics.main_words += translation.main_words as u64;
        self.statistics.memory_words += translation.memory_words as u64;
        self.statistics.memory_accesses += translation.memory_accesses as u64;
        let entry = BlockEntry::new(entry as usize).expect("installed block address");
        self.insert(pc, entry);
        Some(entry)
    }

    /// Count spin-wait hints in `ThreadState::yield_hints` and continue in generated code.
    /// When disabled, each hint ends the run with `Exit::Yield` as in the interpreter.
    /// Set before the first run. Existing blocks keep the setting they were compiled with.
    pub fn count_yield_hints(&mut self, on: bool) {
        self.count_yield_hints = on;
    }

    /// Runs up to `budget` instructions (a block may finish past it) and returns how many
    /// retired and the exit, if any, as [`Interpreter::run`].
    pub fn run(
        &mut self,
        state: &mut ThreadState,
        memory: &mut M,
        budget: u64,
    ) -> (u64, Option<Exit>) {
        self.run_with_calls(state, memory, budget, None)
    }

    /// `run`, with kernel calls made by `calls` at their `sc` where it can (`CallHook`)
    pub fn run_with_calls(
        &mut self,
        state: &mut ThreadState,
        memory: &mut M,
        budget: u64,
        calls: Option<&mut CallHook<'_, M>>,
    ) -> (u64, Option<Exit>) {
        // SAFETY: only the lifetime is erased; the pointer is used by `system_call` during this
        // call alone (contexts made below do not outlive it)
        let calls: Option<*mut CallHook<'static, M>> = calls.map(|hook| unsafe {
            std::mem::transmute::<*mut CallHook<'_, M>, *mut CallHook<'static, M>>(hook)
        });
        crate::state::note_running_thread(state);
        if self.code.is_none() {
            return self.interpreter.run(state, memory, budget);
        }
        if interpreted_mode(state) {
            return interpret_for_mode(&mut self.interpreter, state, memory, budget);
        }
        let epoch_counter = memory.code_epoch_counter();
        let reservation_clock = bind_clock(&mut self.reservation_clock, memory.reservation_clock());
        let epoch_pointer = epoch_counter
            .as_ref()
            .map_or(std::ptr::null(), std::sync::Arc::as_ptr);
        let tables = memory.fast_tables();
        let mode = MemoryMode::from_tables(tables, memory);
        if self
            .memory_mode
            .replace(mode)
            .is_some_and(|previous| previous != mode)
        {
            self.flush();
        }
        let paged = mode.enter_paged(memory);
        let reservation_masks = PagedExecution::masks(paged.as_ref());
        let tables = tables.unwrap_or(FastTables {
            pages: std::ptr::null(),
            physical: std::ptr::null_mut(),
            code_pages: std::ptr::null(),
            fastmem: std::ptr::null_mut(),
        });
        let fastmem = !tables.fastmem.is_null();
        let start = state.retired_instructions;
        loop {
            let steps = state.retired_instructions - start;
            let remaining = budget.saturating_sub(steps);
            if remaining == 0 {
                return (steps, None);
            }
            // Blocks are 32-bit code: an instruction that left that mode
            // ended its block (`fallback`), the rest of the budget is the interpreter's
            if interpreted_mode(state) {
                let (_, exit) = interpret_for_mode(&mut self.interpreter, state, memory, remaining);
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
                None => match {
                    let began = trace::now_nanos();
                    let compiled = self.compile(pc, memory, mode);
                    let nanos = trace::now_nanos().saturating_sub(began);
                    note_slow_work(|work| {
                        work.compiles += 1;
                        work.compile_nanos += nanos;
                    });
                    // Do not use a new epoch to make old blocks and direct links look current.
                    if memory.code_epoch() != epoch {
                        continue;
                    }
                    compiled
                } {
                    Some(entry) => entry,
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
            let frame = jit_frame().expect("enabled JIT has a frame");
            let limit = state.retired_instructions.saturating_add(remaining);
            let mut context = Context {
                frame_registers: translate::frame_registers(
                    &tables,
                    state.retired_instructions,
                    limit,
                ),
                lookup: self.lookup.as_ptr(),
                limit,
                comparison: comparison_fields(state),
                scalar_rounding: translate::scalar_rounding(state.fpscr),
                scratch: [0; 2],
                fastmem: tables.fastmem,
                return_address: frame.leave,
                helper_entry: frame.helper,
                stores: &raw mut self.stores,
                code_epoch_counter: epoch_pointer,
                entry_epoch: epoch,
                reservation_masks,
                reservation_clock,
                reservation_pages: tables.pages,
                state: state_pointer,
                memory,
                exit: None,
                profile: self.profile,
                calls,
            };
            // SAFETY: the block was generated for this state layout and memory type; the
            // context outlives the call and nothing else touches the state or memory meanwhile
            let result = unsafe { frame.run(&mut context, entry, &self.fault_sites) };
            // Generated code returns with FPCR[24:22] (FZ and RMode) clear
            #[cfg(all(test, target_arch = "aarch64"))]
            assert_eq!(
                fpcr_mode_bits(),
                0,
                "generated code returned with non-zero FPCR mode bits"
            );
            if fastmem && self.fault_sites.has_hot() {
                self.patch_hot_accesses();
            }
            if result != 0 {
                return (state.retired_instructions - start, context.exit.take());
            }
        }
    }
}

/// Instructions run by the interpreter because the thread was in 64-bit mode, which blocks
/// are not translated for (`interpreted_mode`)
static INTERPRETED_IN_64_BIT_MODE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Instructions interpreted in 64-bit mode so far, for the run's report
pub fn interpreted_in_64_bit_mode() -> u64 {
    INTERPRETED_IN_64_BIT_MODE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Runs up to `budget` instructions in the interpreter for a thread in 64-bit mode, counted
fn interpret_for_mode<M: Memory>(
    interpreter: &mut Interpreter<M>,
    state: &mut ThreadState,
    memory: &mut M,
    budget: u64,
) -> (u64, Option<Exit>) {
    let result = interpreter.run(state, memory, budget);
    INTERPRETED_IN_64_BIT_MODE.fetch_add(result.0, std::sync::atomic::Ordering::Relaxed);
    result
}

/// Whether `state` is in a mode generated code does not handle: 64-bit (MSR[SF]). The
/// rounding mode is checked by the instructions that round (`translate::float`)
pub(crate) fn interpreted_mode(state: &ThreadState) -> bool {
    state.sixty_four_bit()
}

/// Debugging (env `FREY_JIT_RANGE=<hex low>-<hex high>`): only blocks starting in that range
/// are translated, the rest is interpreted — bisects a JIT/interpreter divergence by address
fn jit_range() -> Option<(u32, u32)> {
    static RANGE: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
    *RANGE.get_or_init(|| {
        let text = std::env::var("FREY_JIT_RANGE").ok()?;
        let (low, high) = text.split_once('-')?;
        Some((
            u32::from_str_radix(low, 16).ok()?,
            u32::from_str_radix(high, 16).ok()?,
        ))
    })
}
