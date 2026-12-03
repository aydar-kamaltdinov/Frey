// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Shared, tiered JIT code cache for parallel guest workers:
//! - One [`SharedCodeCache`] owns a single executable code arena (`CodeArena`) and a dedicated
//!   background compiler thread (`frey-jit-compiler`), shared across all guest workers.
//! - Each worker holds a lightweight [`SharedJitWorker`] with a thread-local direct-mapped
//!   [`Lookup`] cache for zero-overhead block chaining inside generated code.
//! - **Tier-0 → Tier-1**: on a cache miss, a worker claims the slot atomically, pushes the PC
//!   to the compiler's high-priority queue, and immediately executes one basic block in the
//!   fast decoded-page interpreter (`Interpreter::run_block`) instead of stalling for tens of
//!   microseconds on synchronous compilation. This keeps cross-thread timing close to native
//!   hardware even on cold startup.
//! - **Background AOT precompilation**: callers can seed known function entry points (e.g. from
//!   XEX `.pdata`) via [`SharedCodeCache::precompile`]; the compiler drains them at lower
//!   priority whenever no worker has pending on-demand requests.
//! - **Safe invalidation**: on a guest code write (`code_epoch` change) or arena exhaustion,
//!   the compiler publishes a fresh `Arc<CodeArena>` and bumps `arena_gen`. Workers still
//!   executing in the previous arena keep its `Arc` alive until they exit their current block,
//!   so code memory and `FaultSites` are never overwritten or freed while in use.

use std::collections::{BTreeMap, VecDeque};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;

use super::arm64;
use super::exec_memory::{self, ExecMemory};
use super::translate;
use super::{
    fallback, interpreted_mode, jit_range, lookup_slot, place_split, read_memory, write_memory,
    BlockFunction, BlockMap, CallAnswer, CallHook, Context, JitStatistics, Lookup, EMPTY_PC,
    LOOKUP_ENTRIES, PAGE_COUNT, PAGE_SHIFT, SLOTS,
};
use crate::fastmem::FaultSites;
use crate::interpreter::{Exit, Interpreter};
use crate::memory::{FastTables, Memory};
use crate::state::ThreadState;

const SLOT_EMPTY: usize = 0;
const SLOT_QUEUED: usize = 1;
const SLOT_UNCOMPILABLE: usize = 2;

/// Maximum instructions interpreted in one Tier-0 basic-block step before re-checking Tier-1.
const TIER0_BLOCK_LIMIT: u64 = 64;

/// One immutable-append-only executable code arena with its matching lock-free block table
/// and fastmem `FaultSites`. Replaced atomically (via `Arc`) on `code_epoch` change or full
/// capacity so workers never race with `ExecMemory::clear` or `FaultSites::clear`.
struct CodeArena<M: Memory> {
    epoch: u64,
    /// Only mutated by the single background compiler thread; workers only execute from `base`.
    code: std::cell::UnsafeCell<ExecMemory>,
    concurrent_patch: bool,
    fault_sites: FaultSites,
    pages: Box<[AtomicPtr<[AtomicUsize; SLOTS]>]>,
    _marker: PhantomData<fn() -> M>,
}

// SAFETY: `code` is written exclusively by the single compiler thread before entries are
// published via `Release` stores in `pages` (after icache maintenance); workers only execute
// published code and read `fault_sites` / `pages` via atomics.
unsafe impl<M: Memory> Send for CodeArena<M> {}
unsafe impl<M: Memory> Sync for CodeArena<M> {}

impl<M: Memory> Drop for CodeArena<M> {
    fn drop(&mut self) {
        for slot in self.pages.iter() {
            let ptr = slot.load(Ordering::Relaxed);
            if !ptr.is_null() {
                // SAFETY: allocated with `Box::into_raw` in `get_or_alloc_page`
                unsafe { drop(Box::from_raw(ptr)) };
            }
        }
    }
}

impl<M: Memory> CodeArena<M> {
    fn new(epoch: u64) -> Option<Self> {
        let code = ExecMemory::new()?;
        let concurrent_patch = code.supports_concurrent_patch();
        Some(Self {
            epoch,
            code: std::cell::UnsafeCell::new(code),
            concurrent_patch,
            fault_sites: FaultSites::default(),
            pages: (0..PAGE_COUNT)
                .map(|_| AtomicPtr::new(std::ptr::null_mut()))
                .collect(),
            _marker: PhantomData,
        })
    }

    #[inline]
    fn load_slot(&self, pc: u32) -> usize {
        let ptr = self.pages[(pc >> PAGE_SHIFT) as usize].load(Ordering::Acquire);
        if ptr.is_null() {
            return SLOT_EMPTY;
        }
        // SAFETY: once non-null, the page array lives until `CodeArena::drop`.
        unsafe { (*ptr)[(pc >> 2) as usize & (SLOTS - 1)].load(Ordering::Acquire) }
    }

    fn get_or_alloc_page(&self, page_index: usize) -> &[AtomicUsize; SLOTS] {
        let slot = &self.pages[page_index];
        let existing = slot.load(Ordering::Acquire);
        if !existing.is_null() {
            // SAFETY: lives until `CodeArena::drop`.
            return unsafe { &*existing };
        }
        let fresh = Box::into_raw(Box::new(std::array::from_fn(|_| {
            AtomicUsize::new(SLOT_EMPTY)
        })));
        match slot.compare_exchange(std::ptr::null_mut(), fresh, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => unsafe { &*fresh },
            Err(winner) => {
                // SAFETY: `fresh` was never published.
                unsafe { drop(Box::from_raw(fresh)) };
                unsafe { &*winner }
            }
        }
    }

    /// Atomically transitions `SLOT_EMPTY -> SLOT_QUEUED` so each cold block is queued once.
    #[inline]
    fn try_claim_slot(&self, pc: u32) -> bool {
        let page = self.get_or_alloc_page((pc >> PAGE_SHIFT) as usize);
        page[(pc >> 2) as usize & (SLOTS - 1)]
            .compare_exchange(
                SLOT_EMPTY,
                SLOT_QUEUED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    #[inline]
    fn publish_slot(&self, pc: u32, value: usize) {
        let page = self.get_or_alloc_page((pc >> PAGE_SHIFT) as usize);
        page[(pc >> 2) as usize & (SLOTS - 1)].store(value, Ordering::Release);
    }
}

#[derive(Default)]
struct CompileQueue {
    /// High-priority PCs requested on demand by running guest workers.
    urgent: VecDeque<u32>,
    /// Low-priority PCs seeded for background AOT precompilation (e.g. XEX `.pdata`).
    background: VecDeque<u32>,
    /// A worker observed a newer `code_epoch` and needs a fresh arena.
    epoch_dirty: bool,
    /// A worker observed hot fastmem faults waiting to be patched.
    hot_dirty: bool,
    shutdown: bool,
}

struct SharedInner<M: Memory + Send + 'static> {
    arena: RwLock<Option<Arc<CodeArena<M>>>>,
    arena_gen: AtomicU64,
    queue: Mutex<CompileQueue>,
    wake: Condvar,
    stats: Mutex<JitStatistics>,
    profile: bool,
}

impl<M: Memory + Send + 'static> SharedInner<M> {
    fn enabled(&self) -> bool {
        self.arena_gen.load(Ordering::Acquire) != 0
    }

    fn enqueue_urgent(&self, pc: u32) {
        let mut q = self
            .queue
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        q.urgent.push_back(pc);
        self.wake.notify_one();
    }

    fn notify_epoch_dirty(&self) {
        let mut q = self
            .queue
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !q.epoch_dirty {
            q.epoch_dirty = true;
            self.wake.notify_one();
        }
    }

    fn notify_hot_dirty(&self) {
        let mut q = self
            .queue
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !q.hot_dirty {
            q.hot_dirty = true;
            self.wake.notify_one();
        }
    }

    fn current_arena(&self) -> (Option<Arc<CodeArena<M>>>, u64) {
        let arena = self
            .arena
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone();
        let gen = self.arena_gen.load(Ordering::Acquire);
        (arena, gen)
    }
}

/// Shared JIT code cache and background compiler thread, shared across all parallel workers.
///
/// Owns the compiler thread handle directly (outside the `Arc<SharedInner>` shared with the
/// compiler thread and workers) so dropping `SharedCodeCache` always signals shutdown, joins
/// `frey-jit-compiler`, and releases the executable arena and compiler memory view.
pub struct SharedCodeCache<M: Memory + Send + 'static> {
    inner: Arc<SharedInner<M>>,
    compiler: Option<JoinHandle<()>>,
}

impl<M: Memory + Send + 'static> SharedCodeCache<M> {
    /// Creates a shared code cache and spawns its background compiler thread (unless JIT is
    /// disabled by `FREY_INTERPRETER=1` or the host is not AArch64).
    pub fn new(mut compiler_memory: M, count_yield_hints: bool) -> Self {
        let forced_off = std::env::var("FREY_INTERPRETER").is_ok_and(|value| value == "1");
        let initial_epoch = compiler_memory.code_epoch();
        let initial_arena = (cfg!(target_arch = "aarch64") && !forced_off)
            .then(|| CodeArena::<M>::new(initial_epoch))
            .flatten()
            .map(Arc::new);
        let profile = std::env::var("FREY_JIT_PROFILE").is_ok_and(|value| value == "1");

        let inner = Arc::new(SharedInner {
            arena: RwLock::new(initial_arena.clone()),
            arena_gen: AtomicU64::new(if initial_arena.is_some() { 1 } else { 0 }),
            queue: Mutex::new(CompileQueue::default()),
            wake: Condvar::new(),
            stats: Mutex::new(JitStatistics::default()),
            profile,
        });

        let compiler = initial_arena.map(|arena| {
            let thread_cache = inner.clone();
            std::thread::Builder::new()
                .name("frey-jit-compiler".into())
                .spawn(move || {
                    compiler_loop(
                        thread_cache,
                        &mut compiler_memory,
                        arena,
                        count_yield_hints,
                    );
                })
                .expect("spawn frey-jit-compiler")
        });

        Self { inner, compiler }
    }

    pub fn enabled(&self) -> bool {
        self.inner.enabled()
    }

    pub fn statistics(&self) -> JitStatistics {
        *self
            .inner
            .stats
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Creates a lightweight worker handle backed by this shared cache.
    pub fn worker(&self) -> SharedJitWorker<M> {
        let (arena, arena_gen) = self.inner.current_arena();
        SharedJitWorker {
            cache: self.inner.clone(),
            arena,
            arena_gen,
            lookup: vec![
                Lookup {
                    pc: EMPTY_PC,
                    entry: None,
                };
                LOOKUP_ENTRIES
            ]
            .into_boxed_slice(),
            interpreter: Interpreter::new(),
        }
    }

    /// Enqueues low-priority PCs (such as XEX `.pdata` function entries) for background AOT
    /// precompilation. On-demand worker requests always take precedence.
    pub fn precompile(&self, pcs: &[u32]) {
        if !self.enabled() || pcs.is_empty() {
            return;
        }
        let mut q = self
            .inner
            .queue
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        q.background.extend(pcs.iter().copied());
        self.inner.wake.notify_one();
    }
}

impl<M: Memory + Send + 'static> Drop for SharedCodeCache<M> {
    fn drop(&mut self) {
        {
            let mut q = self
                .inner
                .queue
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            q.shutdown = true;
            self.inner.wake.notify_all();
        }
        if let Some(handle) = self.compiler.take() {
            let _ = handle.join();
        }
    }
}

fn compiler_loop<M: Memory + Send + 'static>(
    cache: Arc<SharedInner<M>>,
    memory: &mut M,
    mut arena: Arc<CodeArena<M>>,
    count_yield_hints: bool,
) {
    let interpreter = Interpreter::<M>::new();
    let mut pending_links: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut map = std::env::var("FREY_JIT_MAP")
        .ok()
        .and_then(|path| BlockMap::create(&path));
    let helpers = translate::Helpers {
        fallback: fallback::<M> as *const () as usize as u64,
        read: read_memory::<M> as *const () as usize as u64,
        write: write_memory::<M> as *const () as usize as u64,
    };

    loop {
        let (pc, check_epoch, check_hot) = {
            let mut q = cache
                .queue
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            loop {
                if q.shutdown {
                    return;
                }
                if q.epoch_dirty || q.hot_dirty || !q.urgent.is_empty() || !q.background.is_empty()
                {
                    let epoch_dirty = std::mem::take(&mut q.epoch_dirty);
                    let hot_dirty = std::mem::take(&mut q.hot_dirty);
                    let pc = q.urgent.pop_front().or_else(|| q.background.pop_front());
                    break (pc, epoch_dirty, hot_dirty);
                }
                q = cache
                    .wake
                    .wait(q)
                    .unwrap_or_else(|poison| poison.into_inner());
            }
        };

        let live_epoch = memory.code_epoch();
        if check_epoch || live_epoch != arena.epoch {
            if live_epoch != arena.epoch {
                if let Some(fresh) = rollover_arena(&cache, live_epoch, &mut pending_links, &mut map)
                {
                    arena = fresh;
                }
                // Clear stale urgent entries from the old epoch; workers re-enqueue as needed.
                let mut q = cache
                    .queue
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                q.urgent.clear();
                continue;
            }
        }

        if (check_hot || arena.fault_sites.has_hot()) && arena.concurrent_patch {
            let hot = arena.fault_sites.take_hot();
            if !hot.is_empty() {
                // SAFETY: compiler thread is the sole writer to `arena.code`, and `B` is
                // single-copy atomic on ARM64 DualView/Huge/MapJit.
                let code = unsafe { &mut *arena.code.get() };
                for (access, resume) in &hot {
                    let offset =
                        (*resume as isize - *access as isize) / arm64::INSTRUCTION_BYTES as isize;
                    code.patch_instruction(*access as *const u8, arm64::b(offset as i32));
                }
                let mut stats = cache
                    .stats
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                stats.hot_accesses += hot.len() as u64;
            }
        }

        let Some(pc) = pc else {
            continue;
        };

        let current = arena.load_slot(pc);
        if current >= 4 || current == SLOT_UNCOMPILABLE {
            continue;
        }
        if let Some((low, high)) = jit_range() {
            if pc < low || pc >= high {
                arena.publish_slot(pc, SLOT_UNCOMPILABLE);
                continue;
            }
        }

        let tables = memory.fast_tables();
        let fast = tables.is_some();
        let fastmem = tables.is_some_and(|t| !t.fastmem.is_null());

        let mut translation = None;
        for _ in 0..2 {
            let linked = |target: u32| -> Option<u64> {
                let slot = arena.load_slot(target);
                (slot >= 4).then_some(slot as u64)
            };
            let Some(attempt) = translate::translate(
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
                count_yield_hints,
                &linked,
            ) else {
                arena.publish_slot(pc, SLOT_UNCOMPILABLE);
                translation = None;
                break;
            };
            let spare = attempt.branches.len() * arm64::INSTRUCTION_BYTES;
            let hot = attempt.cold_start * arm64::INSTRUCTION_BYTES + spare;
            let cold = (attempt.code.len() - attempt.cold_start) * arm64::INSTRUCTION_BYTES + spare;
            // SAFETY: sole writer to `arena.code`.
            let code = unsafe { &*arena.code.get() };
            if code.remaining() >= hot && code.cold_remaining() >= cold {
                translation = Some(attempt);
                break;
            }
            // Arena full: allocate a fresh arena (keeping the old one alive for workers).
            let Some(fresh) =
                rollover_arena(&cache, memory.code_epoch(), &mut pending_links, &mut map)
            else {
                translation = None;
                break;
            };
            arena = fresh;
        }

        let Some(translation) = translation else {
            continue;
        };

        // Mark code page before installing so any concurrent guest store bumps `code_epoch`.
        memory.watch_code(pc);
        if memory.code_epoch() != arena.epoch {
            if let Some(fresh) =
                rollover_arena(&cache, memory.code_epoch(), &mut pending_links, &mut map)
            {
                arena = fresh;
            }
            continue;
        }

        // SAFETY: compiler thread is the sole writer to `arena.code`.
        let code = unsafe { &mut *arena.code.get() };
        let (hot_base, cold_base) = (code.next_address(), code.next_cold_address());
        let placed = place_split(&translation, hot_base, cold_base);
        let bytes = translation.code.len() * arm64::INSTRUCTION_BYTES;
        let Some(entry) = code.append(&placed.hot) else {
            continue;
        };
        debug_assert_eq!(entry as u64, hot_base);
        let Some(cold_entry) = code.append_cold(&placed.cold) else {
            continue;
        };
        debug_assert_eq!(cold_entry as u64, cold_base);

        // Publish fault sites BEFORE publishing the block entry pointer (`Release`).
        for &(access, resume) in &translation.fault_sites {
            arena
                .fault_sites
                .add(placed.address(access) as usize, placed.address(resume) as usize);
        }

        if arena.concurrent_patch {
            for &(at, target) in &translation.pending_links {
                pending_links
                    .entry(target)
                    .or_default()
                    .push(placed.address(at) as usize);
            }
            if let Some(waiting) = pending_links.remove(&pc) {
                let into = entry as u64 + u64::from(translate::PROLOGUE_BYTES);
                for site in waiting {
                    if let Some(word) =
                        arm64::Branch::Always.encode((into as i64 - site as i64) / 4)
                    {
                        code.patch_instruction(site as *const u8, word);
                    }
                }
            }
        }

        if let Some(map) = &mut map {
            map.block(entry as usize, pc, &placed.hot);
            map.block(cold_entry as usize, pc, &placed.cold);
        }

        arena.publish_slot(pc, entry as usize);

        let mut stats = cache
            .stats
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        stats.blocks += 1;
        stats.guest_instructions += translation.instructions as u64;
        stats.code_bytes += bytes as u64;
        stats.main_words += translation.main_words as u64;
        stats.memory_words += translation.memory_words as u64;
        stats.memory_accesses += translation.memory_accesses as u64;
    }
}

fn rollover_arena<M: Memory + Send + 'static>(
    cache: &SharedInner<M>,
    epoch: u64,
    pending_links: &mut BTreeMap<u32, Vec<usize>>,
    map: &mut Option<BlockMap>,
) -> Option<Arc<CodeArena<M>>> {
    pending_links.clear();
    let fresh = Arc::new(CodeArena::<M>::new(epoch)?);
    {
        let mut slot = cache
            .arena
            .write()
            .unwrap_or_else(|poison| poison.into_inner());
        *slot = Some(fresh.clone());
    }
    cache.arena_gen.fetch_add(1, Ordering::Release);
    {
        let mut stats = cache
            .stats
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        stats.flushes += 1;
    }
    if let Some(map) = map {
        map.flush();
    }
    Some(fresh)
}

/// Per-worker execution handle backed by a [`SharedCodeCache`].
/// Owns no executable memory of its own — only a thread-local direct-mapped `Lookup` cache
/// and a fast Tier-0 interpreter for uncompiled cold blocks.
pub struct SharedJitWorker<M: Memory + Send + 'static> {
    cache: Arc<SharedInner<M>>,
    arena: Option<Arc<CodeArena<M>>>,
    arena_gen: u64,
    lookup: Box<[Lookup<M>]>,
    interpreter: Interpreter<M>,
}

// SAFETY: owned by one worker at a time; raw pointers in `lookup` point into `self.arena`
// which is kept alive by the `Arc<CodeArena<M>>` stored alongside it.
unsafe impl<M: Memory + Send + 'static> Send for SharedJitWorker<M> {}

impl<M: Memory + Send + 'static> SharedJitWorker<M> {
    pub fn run(
        &mut self,
        state: &mut ThreadState,
        memory: &mut M,
        budget: u64,
    ) -> (u64, Option<Exit>) {
        self.run_with_calls(state, memory, budget, None)
    }

    fn sync_arena(&mut self, epoch: u64) -> bool {
        let live_gen = self.cache.arena_gen.load(Ordering::Acquire);
        if live_gen != self.arena_gen {
            let (arena, gen) = self.cache.current_arena();
            self.arena = arena;
            self.arena_gen = gen;
            self.lookup.fill(Lookup {
                pc: EMPTY_PC,
                entry: None,
            });
        }
        let Some(arena) = &self.arena else {
            return false;
        };
        if arena.epoch != epoch {
            self.cache.notify_epoch_dirty();
            return false;
        }
        true
    }

    #[inline]
    fn lookup_compiled(&mut self, pc: u32) -> Option<BlockFunction<M>> {
        let slot_idx = lookup_slot(pc);
        let cached = self.lookup[slot_idx];
        if cached.pc == pc as u64 {
            return cached.entry;
        }
        let arena = self.arena.as_ref()?;
        let raw = arena.load_slot(pc);
        if raw >= 4 {
            // Synchronize this core's instruction pipeline once before executing a block
            // compiled on the background compiler core (ARM ARM B2.2.5).
            exec_memory::instruction_barrier();
            // SAFETY: published by the compiler thread as a valid `BlockFunction<M>` inside
            // `arena.code`, kept alive by `self.arena`.
            let entry: BlockFunction<M> = unsafe { std::mem::transmute(raw) };
            self.lookup[slot_idx] = Lookup {
                pc: pc as u64,
                entry: Some(entry),
            };
            return Some(entry);
        }
        if raw == SLOT_EMPTY && arena.try_claim_slot(pc) {
            self.cache.enqueue_urgent(pc);
        }
        None
    }

    /// Runs up to `budget` guest instructions. Compiled blocks run at native Tier-1 speed;
    /// uncompiled blocks run immediately in Tier-0 (`Interpreter::run_block`) while the
    /// background compiler compiles them asynchronously.
    pub fn run_with_calls(
        &mut self,
        state: &mut ThreadState,
        memory: &mut M,
        budget: u64,
        mut calls: Option<&mut CallHook<'_, M>>,
    ) -> (u64, Option<Exit>) {
        crate::state::note_running_thread(state);
        if !self.cache.enabled() || interpreted_mode(state) {
            return self.interpreter.run(state, memory, budget);
        }
        let tables = memory.fast_tables();
        let tables = tables.unwrap_or(FastTables {
            pages: std::ptr::null(),
            physical: std::ptr::null_mut(),
            code_pages: std::ptr::null(),
            fastmem: std::ptr::null_mut(),
        });
        let fastmem = !tables.fastmem.is_null();
        let start = state.retired_instructions;
        let hints_before = state.yield_hints;
        let profile = self.cache.profile;

        loop {
            let steps = state.retired_instructions - start;
            let hinted =
                (state.yield_hints - hints_before).saturating_mul(crate::state::YIELD_HINT_COST);
            if steps.saturating_add(hinted) >= budget {
                return (steps, None);
            }
            if interpreted_mode(state) {
                let (_, exit) = self.interpreter.run(state, memory, budget - steps);
                return (state.retired_instructions - start, exit);
            }

            let epoch = memory.code_epoch();
            let arena_ready = self.sync_arena(epoch);
            let pc = state.pc;

            let entry = if arena_ready {
                self.lookup_compiled(pc)
            } else {
                None
            };

            let Some(entry) = entry else {
                // Tier-0: execute one basic block immediately without blocking on compilation.
                let remaining = budget.saturating_sub(steps.saturating_add(hinted));
                let block_budget = remaining.min(TIER0_BLOCK_LIMIT).max(1);
                let (_, exit) = self.interpreter.run_block(state, memory, block_budget);
                let Some(exit) = exit else {
                    continue;
                };
                if matches!(exit, Exit::SystemCall { .. }) {
                    if let Some(hook) = calls.as_deref_mut() {
                        let site = state.pc.wrapping_sub(4);
                        match hook(state, memory, site) {
                            CallAnswer::Continue => continue,
                            CallAnswer::EndQuantum => {
                                return (
                                    state.retired_instructions - start,
                                    Some(Exit::CallHandled { poll: false }),
                                );
                            }
                            CallAnswer::PollWait => {
                                return (
                                    state.retired_instructions - start,
                                    Some(Exit::CallHandled { poll: true }),
                                );
                            }
                            CallAnswer::NotHandled => {}
                        }
                    }
                }
                return (state.retired_instructions - start, Some(exit));
            };

            if fastmem {
                if let Some(arena) = &self.arena {
                    crate::fastmem::set_active_sites(&arena.fault_sites);
                }
            }

            // SAFETY: only the lifetime is erased; `calls_ptr` is used by `fallback` during
            // this block execution alone.
            let calls_ptr: Option<*mut CallHook<'static, M>> = calls.as_deref_mut().map(|hook| {
                unsafe {
                    std::mem::transmute::<*mut CallHook<'_, M>, *mut CallHook<'static, M>>(hook)
                }
            });

            let state_pointer: *mut ThreadState = state;
            let mut context = Context {
                pages: tables.pages,
                physical: tables.physical,
                code_pages: tables.code_pages,
                lookup: self.lookup.as_ptr(),
                limit: start.saturating_add(budget).saturating_sub(hinted),
                stop_chaining: 0,
                scratch: [0; 2],
                fastmem: tables.fastmem,
                lookup_multiplier: translate::LOOKUP_MULTIPLIER as u64,
                state: state_pointer,
                memory,
                exit: None,
                profile,
                calls: calls_ptr,
            };

            // SAFETY: `entry` is a valid compiled block inside `self.arena`, kept alive for
            // the entire call.
            let result = unsafe { entry(state_pointer, &mut context) };
            if fastmem {
                if let Some(arena) = &self.arena {
                    if arena.fault_sites.has_hot() {
                        self.cache.notify_hot_dirty();
                    }
                }
            }
            if result != 0 {
                return (state.retired_instructions - start, context.exit.take());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::MemoryFault;
    use std::sync::atomic::AtomicU64;

    /// Minimal thread-safe guest memory for testing `SharedCodeCache` across multiple threads.
    #[derive(Clone)]
    struct SharedTestMem {
        data: Arc<RwLock<Vec<u8>>>,
        epoch: Arc<AtomicU64>,
    }

    impl SharedTestMem {
        fn new(size: usize) -> Self {
            Self {
                data: Arc::new(RwLock::new(vec![0u8; size])),
                epoch: Arc::new(AtomicU64::new(0)),
            }
        }

        fn write_code(&self, base: u32, words: &[u32]) {
            let mut data = self.data.write().unwrap();
            for (i, &w) in words.iter().enumerate() {
                let off = base as usize + i * 4;
                data[off..off + 4].copy_from_slice(&w.to_be_bytes());
            }
            self.epoch.fetch_add(1, Ordering::Release);
        }
    }

    impl Memory for SharedTestMem {
        fn read(&mut self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault> {
            let data = self.data.read().unwrap();
            let end = (address as usize).checked_add(buffer.len()).ok_or(MemoryFault {
                address,
                write: false,
            })?;
            let slice = data.get(address as usize..end).ok_or(MemoryFault {
                address,
                write: false,
            })?;
            buffer.copy_from_slice(slice);
            Ok(())
        }

        fn write(&mut self, address: u32, bytes: &[u8]) -> Result<(), MemoryFault> {
            let mut data = self.data.write().unwrap();
            let end = (address as usize).checked_add(bytes.len()).ok_or(MemoryFault {
                address,
                write: true,
            })?;
            let slice = data.get_mut(address as usize..end).ok_or(MemoryFault {
                address,
                write: true,
            })?;
            slice.copy_from_slice(bytes);
            Ok(())
        }

        fn code_epoch(&self) -> u64 {
            self.epoch.load(Ordering::Acquire)
        }
    }

    fn state_at(pc: u32) -> ThreadState {
        let mut state = ThreadState::default();
        state.pc = pc;
        state.gpr[1] = 0x8000;
        state.lr = 0x2000;
        state
    }

    #[test]
    fn shared_cache_tier0_promotes_to_tier1_across_six_workers() {
        let mem = SharedTestMem::new(0x10000);
        // Loop at 0x1000:
        //   addi r3, r3, 1       (0x38630001)
        //   bdnz -4              (0x4200FFFC)
        //   blr                  (0x4E800020)
        mem.write_code(0x1000, &[0x3863_0001, 0x4200_FFFC, 0x4E80_0020]);
        mem.write_code(0x2000, &[0x4400_0002]); // sc sentinel at return address
        let cache = SharedCodeCache::new(mem.clone(), true);

        std::thread::scope(|scope| {
            for _ in 0..6 {
                let mut worker = cache.worker();
                let mut view = mem.clone();
                scope.spawn(move || {
                    for _ in 0..20 {
                        let mut state = state_at(0x1000);
                        state.ctr = 500;
                        let mut total = 0;
                        let mut last_exit = None;
                        while last_exit.is_none() && total < 50_000 {
                            let (ran, exit) = worker.run(&mut state, &mut view, 2000);
                            total += ran;
                            last_exit = exit;
                        }
                        assert!(
                            matches!(last_exit, Some(Exit::SystemCall { .. })),
                            "unexpected exit: {last_exit:?}"
                        );
                        assert_eq!(state.gpr[3], 500);
                        assert_eq!(state.pc, 0x2004);
                    }
                });
            }
        });

        if cfg!(target_arch = "aarch64") {
            assert!(
                cache.statistics().blocks >= 1,
                "expected background compiler to promote loop to Tier-1"
            );
        }
    }

    #[test]
    fn shared_cache_rollover_on_code_epoch_change() {
        let mem = SharedTestMem::new(0x10000);
        // addi r3, r3, 1; blr
        mem.write_code(0x1000, &[0x3863_0001, 0x4E80_0020]);
        let cache = SharedCodeCache::new(mem.clone(), true);
        cache.precompile(&[0x1000]);

        let mut worker = cache.worker();
        let mut view = mem.clone();
        for _ in 0..20 {
            let mut state = state_at(0x1000);
            worker.run(&mut state, &mut view, 100);
            assert_eq!(state.gpr[3], 1);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // Overwrite guest code at 0x1000: addi r3, r3, 7; blr
        mem.write_code(0x1000, &[0x3863_0007, 0x4E80_0020]);
        for _ in 0..20 {
            let mut state = state_at(0x1000);
            worker.run(&mut state, &mut view, 100);
            assert_eq!(
                state.gpr[3], 7,
                "worker must execute updated code after epoch change"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        if cfg!(target_arch = "aarch64") {
            assert!(
                cache.statistics().flushes >= 1,
                "expected arena rollover on code_epoch change"
            );
        }
    }

    #[test]
    fn fault_sites_lockfree_concurrent_add_and_resume() {
        let sites = Arc::new(FaultSites::default());
        const COUNT: usize = 8192; // Crosses 2 chunks (CHUNK_SIZE = 4096)

        std::thread::scope(|scope| {
            let writer_sites = sites.clone();
            scope.spawn(move || {
                for i in 0..COUNT {
                    let access = 0x1000_0000 + i * 16;
                    let resume = 0x2000_0000 + i * 16;
                    writer_sites.add(access, resume);
                }
            });
            for _ in 0..4 {
                let reader_sites = sites.clone();
                scope.spawn(move || {
                    for round in 0..2000 {
                        let i = (round * 13) % COUNT;
                        let access = 0x1000_0000 + i * 16;
                        if let Some(resume) = reader_sites.resume(access) {
                            assert_eq!(resume, 0x2000_0000 + i * 16);
                        }
                    }
                });
            }
        });

        for i in 0..COUNT {
            let access = 0x1000_0000 + i * 16;
            assert_eq!(sites.resume(access), Some(0x2000_0000 + i * 16));
        }
        let target_access = 0x1000_0000 + 42 * 16;
        for _ in 0..16 {
            assert_eq!(sites.resume(target_access), Some(0x2000_0000 + 42 * 16));
        }
        let hot = sites.take_hot();
        assert!(hot.contains(&(target_access, 0x2000_0000 + 42 * 16)));
    }

    #[test]
    fn shared_cache_drop_stops_compiler_and_releases_memory() {
        let mem = SharedTestMem::new(0x10000);
        mem.write_code(0x1000, &[0x3863_0001, 0x4E80_0020]);
        let cache = SharedCodeCache::new(mem.clone(), true);
        cache.precompile(&[0x1000]);
        if cfg!(target_arch = "aarch64") {
            assert!(
                Arc::strong_count(&mem.data) >= 2,
                "compiler thread should hold a clone of compiler_memory while alive"
            );
        }
        drop(cache);
        assert_eq!(
            Arc::strong_count(&mem.data),
            1,
            "dropping SharedCodeCache must join frey-jit-compiler and release compiler_memory"
        );
    }
}
