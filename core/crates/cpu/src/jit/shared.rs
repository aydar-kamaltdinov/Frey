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
//!   hardware even on cold startup. In synchronous mode workers instead wait for
//!   the compiler's result on a cold miss. No guest timeouts are changed.
//! - **Background AOT precompilation**: callers can seed known function entry points (e.g. from
//!   XEX `.pdata`) via [`SharedCodeCache::precompile`]; the compiler drains them at lower
//!   priority whenever no worker has pending on-demand requests.
//! - **Code eviction**: the arena reclaims one part at a time using sampled dispatches.
//!   Its memory is reused after the workers leave the detached generation (`ring`).
//! - **Safe invalidation**: the compiler detaches blocks overlapping physical writes,
//!   unlinks their callers, then publishes the new code epoch. Old machine code stays
//!   resident until normal ring retirement. Incomplete history requires a fresh arena.

use std::collections::VecDeque;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;

use super::StoreProfile;
#[cfg(test)]
mod invalidation_tests;
mod ring;
mod scan;
mod sources;

use super::arm64;
use super::exec_memory::{self, ExecMemory, PATH_ALIGNMENT, RING_PARTS};
use super::translate;
use super::{
    interpret_for_mode, interpreted_mode, jit_range, lookup_slot, place_split, split_bytes,
    BlockEntry, BlockMap, CallAnswer, CallHook, Context, JitStatistics, Lookup, MemoryMode,
    PagedExecution, EMPTY_PC, LOOKUP_ENTRIES, PAGE_COUNT, PAGE_SHIFT, SLOTS,
};
use crate::fastmem::FaultSites;
use crate::interpreter::{Exit, InstructionDispatch, Interpreter};
use crate::memory::{FastTables, Memory};
use crate::state::{ReservationClock, ThreadState};

const SLOT_EMPTY: usize = 0;
const SLOT_QUEUED: usize = 1;
const SLOT_UNCOMPILABLE: usize = 2;

/// Maximum instructions interpreted in one Tier-0 basic-block step before re-checking Tier-1.
const TIER0_BLOCK_LIMIT: u64 = 64;

/// Sample one in this many local dispatch-cache fills. Generated code is unaffected.
const DISPATCH_SAMPLE_PERIOD: u8 = 16;

/// One immutable-append-only executable code arena with its matching lock-free block table
/// and fastmem `FaultSites`. Replaced via `Arc` only for whole-cache invalidation.
struct CodeArena<M: Memory> {
    /// Last code epoch processed by the compiler, including all unlink patches.
    epoch: AtomicU64,
    /// Only mutated by the single background compiler thread; workers only execute from `base`.
    code: std::cell::UnsafeCell<ExecMemory>,
    /// Immutable address geometry. Workers never borrow the compiler's ExecMemory.
    code_base: usize,
    /// Sampled fills of workers' local dispatch caches since the last part rotation.
    dispatch_samples: [AtomicU64; RING_PARTS],
    fault_sites: FaultSites,
    pages: Box<[AtomicPtr<[AtomicUsize; SLOTS]>]>,
    /// Blocks placed here and the guest instructions they translate (written by the
    /// compiler thread; for the rollover warning: code memory filled by distinct code or by
    /// the same code again)
    blocks: AtomicU64,
    guest_instructions: AtomicU64,
    /// Bytes of main paths and slow paths placed (dropped parts included)
    main_bytes: AtomicU64,
    slow_bytes: AtomicU64,
    /// When the arena began (`trace::now_nanos`)
    began: u64,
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
        // Only memory where a B may be patched while workers run makes a ring
        // (`ExecMemory::ring`): links are made and unlinked under running code
        let code = ExecMemory::ring()?;
        let fault_sites = FaultSites::parts(code.part_start(0), code.part_bytes(), RING_PARTS);
        Some(Self {
            epoch: AtomicU64::new(epoch),
            code_base: code.part_start(0),
            dispatch_samples: std::array::from_fn(|_| AtomicU64::new(0)),
            code: std::cell::UnsafeCell::new(code),
            fault_sites,
            pages: (0..PAGE_COUNT)
                .map(|_| AtomicPtr::new(std::ptr::null_mut()))
                .collect(),
            blocks: AtomicU64::new(0),
            guest_instructions: AtomicU64::new(0),
            main_bytes: AtomicU64::new(0),
            slow_bytes: AtomicU64::new(0),
            began: super::trace::now_nanos(),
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
        match slot.compare_exchange(
            std::ptr::null_mut(),
            fresh,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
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
            .compare_exchange(SLOT_EMPTY, SLOT_QUEUED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// The block at `entry` leaves the table (its part is dropped): its slot is empty again,
    /// unless it holds something else by now
    fn clear_slot(&self, pc: u32, entry: usize) {
        let page = self.get_or_alloc_page((pc >> PAGE_SHIFT) as usize);
        let _ = page[(pc >> 2) as usize & (SLOTS - 1)].compare_exchange(
            entry,
            SLOT_EMPTY,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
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
    /// Wake an idle compiler to check the code epoch and pending fastmem patches.
    check_arena: bool,
    /// A worker retired an arena (`SharedInner::retired`) that may be ready to release
    release_pending: bool,
    shutdown: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum CompilerWork {
    ReleaseRetired,
    CheckArena,
    Compile { pc: u32, background: bool },
}

impl CompileQueue {
    fn pop(&mut self) -> Option<CompilerWork> {
        if std::mem::take(&mut self.release_pending) {
            return Some(CompilerWork::ReleaseRetired);
        }
        // Every compilation checks the arena before looking up its block.
        let check = std::mem::take(&mut self.check_arena);
        if let Some(pc) = self.urgent.pop_front() {
            return Some(CompilerWork::Compile {
                pc,
                background: false,
            });
        }
        if let Some(pc) = self.background.pop_front() {
            return Some(CompilerWork::Compile {
                pc,
                background: true,
            });
        }
        check.then_some(CompilerWork::CheckArena)
    }
}

struct SharedInner<M: Memory + Send + 'static> {
    arena: RwLock<Option<Arc<CodeArena<M>>>>,
    memory_mode: MemoryMode,
    arena_gen: AtomicU64,
    queue: Mutex<CompileQueue>,
    wake: Condvar,
    /// Present only for synchronous translation. Separate from compiler wakeups
    /// and the condition used to reclaim code memory.
    compiled: Option<Condvar>,
    stats: Mutex<JitStatistics>,
    profile: bool,
    scans: scan::Caches,
    /// Arenas the workers stopped using, released by the compiler thread off the workers.
    /// Releasing one (two 32 MiB code views unmapped, block tables and fault sites freed)
    /// took 30–45 ms on the phone: on a worker it stalled a guest thread mid-frame (Fable
    /// II: the title missed its frame at each rollover)
    retired: Mutex<Vec<Arc<CodeArena<M>>>>,
    /// Goes up after removing native entries, individually or by ring part.
    drop_epoch: AtomicU64,
    /// Per worker: the drop epoch it last saw (it cleared its lookup cache then), or
    /// `ring::OUTSIDE` while it runs no generated code. A dropped part is written again once
    /// every worker saw its epoch or is outside
    workers: Mutex<Vec<Arc<AtomicU64>>>,
    /// The compiler waits for the workers to leave a dropped part (`ring::wait_for_workers`):
    /// a worker that leaves generated code or sees a new drop epoch wakes it through `left`
    /// (under the queue lock)
    leave_waiting: AtomicBool,
    left: Condvar,
}

impl<M: Memory + Send + 'static> SharedInner<M> {
    fn enabled(&self) -> bool {
        self.arena_gen.load(Ordering::Acquire) != 0
    }

    /// A worker published a new `seen` (out of generated code, or a newer drop epoch): the
    /// compiler is woken if it waits for that (`ring::wait_for_workers`). One load otherwise
    fn worker_moved(&self) {
        if self.leave_waiting.load(Ordering::SeqCst) {
            let _queue = self.lock_queue();
            self.left.notify_all();
        }
    }

    fn lock_queue(&self) -> std::sync::MutexGuard<'_, CompileQueue> {
        self.queue
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn enqueue_urgent(&self, pc: u32) {
        let mut q = self.lock_queue();
        q.urgent.push_back(pc);
        self.wake.notify_one();
    }

    fn request_arena_check(&self) {
        let mut q = self.lock_queue();
        if !q.check_arena {
            q.check_arena = true;
            self.wake.notify_one();
        }
    }

    fn shutdown(&self) {
        let mut q = self.lock_queue();
        q.shutdown = true;
        self.wake.notify_all();
        self.left.notify_all();
        if let Some(compiled) = &self.compiled {
            compiled.notify_all();
        }
    }

    fn wait_for_work(&self) -> Option<CompilerWork> {
        let mut q = self.lock_queue();
        // The previous request has finished, including a failed translation
        // or a rollover. Use the same mutex as the worker's slot recheck.
        if let Some(compiled) = &self.compiled {
            compiled.notify_all();
        }
        while !q.shutdown {
            if let Some(work) = q.pop() {
                return Some(work);
            }
            q = self
                .wake
                .wait(q)
                .unwrap_or_else(|poison| poison.into_inner());
        }
        None
    }

    /// A worker's old arena: kept here until no worker holds it, then released off the
    /// workers (`release_retired`)
    fn retire(&self, arena: Arc<CodeArena<M>>) {
        {
            let mut retired = self
                .retired
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if retired.iter().any(|kept| Arc::ptr_eq(kept, &arena)) {
                // Keep exactly one list reference per arena: duplicates would keep its
                // strong count above one forever, even after every worker left it.
                // Drop this worker's reference before notifying the compiler. Otherwise
                // its scan could see this reference and miss the final release.
                drop(arena);
            } else {
                retired.push(arena);
            }
        }
        // A duplicate hand-off can remove the last worker reference too, so every
        // hand-off must request another scan, including when the arena was already listed.
        let mut q = self.lock_queue();
        q.release_pending = true;
        self.wake.notify_one();
    }

    /// Releases, on a thread of its own, the retired arenas no worker holds any more
    fn release_retired(&self) {
        let ready: Vec<Arc<CodeArena<M>>> = {
            let mut retired = self
                .retired
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            // Only this list holds such an arena: no one can take it again (the cache's slot
            // holds a newer one)
            retired
                .extract_if(.., |arena| Arc::strong_count(arena) == 1)
                .collect()
        };
        if ready.is_empty() {
            return;
        }
        let _ = std::thread::Builder::new()
            .name("frey-jit-release".into())
            .spawn(move || drop(ready));
    }

    fn current_arena(&self) -> (Option<Arc<CodeArena<M>>>, u64) {
        let arena = self
            .arena
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        // The generation belongs to this arena. Keep the read guard until both are
        // captured so a rollover cannot pair an old arena with a new generation.
        let gen = self.arena_gen.load(Ordering::Acquire);
        (arena.clone(), gen)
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
    pub fn new(compiler_memory: M, count_yield_hints: bool) -> Self {
        Self::with_synchronous_compilation(compiler_memory, count_yield_hints, false)
    }

    /// The policy belongs to this cache. All workers of one run agree on
    /// whether a requested block can execute in Tier-0 while it is compiled.
    pub fn with_synchronous_compilation(
        mut compiler_memory: M,
        count_yield_hints: bool,
        synchronous: bool,
    ) -> Self {
        let forced_off = std::env::var("FREY_INTERPRETER").is_ok_and(|value| value == "1");
        let initial_epoch = compiler_memory.code_epoch();
        let initial_arena =
            (cfg!(target_arch = "aarch64") && !forced_off && super::jit_frame().is_some())
                .then(|| CodeArena::<M>::new(initial_epoch))
                .flatten()
                .map(Arc::new);
        let profile = std::env::var("FREY_JIT_PROFILE").is_ok_and(|value| value == "1");

        let inner = Arc::new(SharedInner {
            arena: RwLock::new(initial_arena.clone()),
            memory_mode: MemoryMode::from_tables(compiler_memory.fast_tables(), &compiler_memory),
            arena_gen: AtomicU64::new(if initial_arena.is_some() { 1 } else { 0 }),
            queue: Mutex::new(CompileQueue::default()),
            wake: Condvar::new(),
            compiled: synchronous.then(Condvar::new),
            stats: Mutex::new(JitStatistics::default()),
            profile,
            scans: scan::Caches::default(),
            retired: Mutex::new(Vec::new()),
            drop_epoch: AtomicU64::new(0),
            workers: Mutex::new(Vec::new()),
            leave_waiting: AtomicBool::new(false),
            left: Condvar::new(),
        });

        let compiler = initial_arena.map(|arena| {
            let thread_cache = inner.clone();
            std::thread::Builder::new()
                .name("frey-jit-compiler".into())
                .spawn(move || {
                    compiler_loop(thread_cache, &mut compiler_memory, arena, count_yield_hints);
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

    pub fn patch_report(&self) -> Option<String> {
        self.inner.current_arena().0?.fault_sites.patch_report()
    }

    /// Creates a lightweight worker handle backed by this shared cache.
    pub fn worker(&self) -> SharedJitWorker<M> {
        let (arena, arena_gen) = self.inner.current_arena();
        let seen = Arc::new(AtomicU64::new(ring::OUTSIDE));
        self.inner
            .workers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .push(seen.clone());
        SharedJitWorker {
            cache: self.inner.clone(),
            arena,
            arena_gen,
            seen,
            drop_epoch: 0,
            dispatch_fills: 0,
            scan: scan::Local::default(),
            lookup: vec![
                Lookup {
                    pc: EMPTY_PC,
                    entry: None,
                };
                LOOKUP_ENTRIES
            ]
            .into_boxed_slice(),
            interpreter: Interpreter::new(),
            stores: StoreProfile::default(),
            reservation_clock: None,
        }
    }

    /// Enqueues low-priority PCs (such as XEX `.pdata` function entries) for background AOT
    /// precompilation. On-demand worker requests always take precedence.
    pub fn precompile(&self, pcs: &[u32]) {
        if !self.enabled() || pcs.is_empty() {
            return;
        }
        let mut q = self.inner.lock_queue();
        q.background.extend(pcs.iter().copied());
        self.inner.wake.notify_one();
    }
}

impl<M: Memory + Send + 'static> Drop for SharedCodeCache<M> {
    fn drop(&mut self) {
        self.inner.shutdown();
        if let Some(handle) = self.compiler.take() {
            let _ = handle.join();
        }
    }
}

/// Preserve each main-path B after relocation and before the ring can link it.
/// The displacement to the cold stub depends on both placement addresses.
fn link_sites<'a>(
    translation: &'a translate::Translation,
    placed: &'a super::Placed,
) -> impl Iterator<Item = (usize, u32, u32)> + 'a {
    translation
        .pending_links
        .iter()
        .map(move |&(at, target)| (placed.address(at) as usize, target, placed.hot[at]))
}

fn compiler_loop<M: Memory + Send + 'static>(
    cache: Arc<SharedInner<M>>,
    memory: &mut M,
    mut arena: Arc<CodeArena<M>>,
    count_yield_hints: bool,
) {
    // Release waiting workers even if the compiler unwinds.
    struct CompilerGuard<'a, M: Memory + Send + 'static>(&'a SharedInner<M>);
    impl<M: Memory + Send + 'static> Drop for CompilerGuard<'_, M> {
        fn drop(&mut self) {
            self.0.shutdown();
        }
    }
    let _guard = CompilerGuard(&cache);
    // Match the guest workers' ordering policy when emitting their shared code.
    super::set_ordered_stores(true);
    let dispatch = InstructionDispatch::<M>::new();
    // The arena's ring of parts: what each part holds, the link sites (`ring`)
    let mut ring = ring::Ring::new();
    let mut map = std::env::var("FREY_JIT_MAP")
        .ok()
        .and_then(|path| BlockMap::create(&path));
    let helpers = translate::Helpers::for_memory::<M>();

    while let Some(work) = cache.wait_for_work() {
        if work == CompilerWork::ReleaseRetired {
            cache.release_retired();
            continue;
        }

        let live_epoch = memory.code_epoch();
        let processed = arena.epoch.load(Ordering::Relaxed);
        if live_epoch != processed {
            let history = if ring.sources.complete() {
                memory.code_changes_since(processed)
            } else {
                None
            };
            if let Some((epoch, changes)) = history {
                let removed = ring.invalidate(&cache, &arena, &changes);
                // Leave unrelated work queued and process the request we
                // already popped. Its slot still belongs to this arena.
                arena.epoch.store(epoch, Ordering::Release);
                let mut stats = cache.stats.lock().unwrap_or_else(|p| p.into_inner());
                stats.code_changes += epoch.wrapping_sub(processed);
                stats.invalidated_blocks += removed;
            } else {
                if let Some(fresh) = rollover_arena(
                    &cache,
                    &arena,
                    live_epoch,
                    "incomplete guest code change history",
                    &mut ring,
                    &mut map,
                ) {
                    arena = fresh;
                } else if let CompilerWork::Compile { pc, .. } = work {
                    // Allocation failed. The old arena and its queue survive,
                    // except for the request already popped above.
                    arena.clear_slot(pc, SLOT_QUEUED);
                }
                continue;
            }
        }

        if arena.fault_sites.has_hot() {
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

        let CompilerWork::Compile { pc, background } = work else {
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
        if MemoryMode::from_tables(tables, memory) != cache.memory_mode {
            arena.publish_slot(pc, SLOT_EMPTY);
            continue;
        }

        // Code-use journal (`super::usage`, off unless asked for): this block's id and byte
        let usage = super::usage::next_block();
        let helpers = translate::Helpers {
            usage_mark: usage.map_or(0, |(_, mark)| mark),
            ..helpers
        };
        // No link is made at translation: every jump to another block is a link site
        // the ring links and unlinks again when its target's part is dropped (`ring`)
        let linked = |_: u32| -> Option<u64> { None };
        // Once a loop has its own reusable entry, link the preheader to it.
        // Keep this boundary the same over all translation passes.
        let boundary = cache.scans.next_entry(pc, memory.decode_epoch());
        let mut entry_fault = false;
        let attempt = translate::translate(
            pc,
            |address| {
                if Some(address) == boundary {
                    return None;
                }
                memory
                    .fetch_instruction(address)
                    .inspect_err(|_| entry_fault |= address == pc)
                    .ok()
            },
            |word| {
                let (mnemonic, handler) = dispatch.lookup(word)?;
                Some(translate::Decoded {
                    mnemonic,
                    handler: handler as *const () as usize as u64,
                })
            },
            helpers,
            translate::Options {
                report_poll_hints: true,
                ..cache.memory_mode.options(count_yield_hints, map.is_some())
            },
            &linked,
            |address| matches!(arena.load_slot(address), SLOT_QUEUED | 4..),
        );
        // A failed decode is cached too. Capture the backing address under
        // the same epoch check as the instruction fetches (including remaps).
        let physical = memory.code_physical_address(pc);
        if memory.code_epoch() != arena.epoch.load(Ordering::Relaxed) {
            // This translation may contain a mix of old and new words. Release
            // its claim so another dispatch can request it, even if a different
            // block was modified. Do not lose other workers' queued requests.
            arena.clear_slot(pc, SLOT_QUEUED);
            cache.request_arena_check();
            continue;
        }
        let Some(mut translation) = attempt else {
            // An instruction fetch fault is transient: mapping a new page need not
            // change the epoch. Only a readable but unsupported entry is memoized.
            let slot = if entry_fault {
                SLOT_EMPTY
            } else {
                ring.sources.record(pc, physical, 1);
                SLOT_UNCOMPILABLE
            };
            arena.publish_slot(pc, slot);
            continue;
        };
        let (hot, cold) = split_bytes(&translation);
        // SAFETY: the compiler is the sole writer. Rotation changes only
        // placement. No target address is baked into this translation yet.
        let addresses = || unsafe { &*arena.code.get() }.block_addresses(hot, cold);
        let (hot_base, cold_base) = if let Some(bases) = addresses() {
            bases
        } else {
            let required =
                hot.next_multiple_of(PATH_ALIGNMENT) + cold.next_multiple_of(PATH_ALIGNMENT);
            if required > exec_memory::CHUNK_BYTES {
                ring.sources.record(pc, physical, translation.instructions);
                arena.publish_slot(pc, SLOT_UNCOMPILABLE);
                continue;
            }
            if !ring.advance(&cache, &arena, !background) {
                if background {
                    let left = std::mem::take(&mut cache.lock_queue().background);
                    eprintln!(
                        "warning: jit: background compiling stopped, the code ring is full: {} functions left to compile on demand",
                        left.len() + 1
                    );
                }
                continue;
            }
            addresses().expect("block fits an empty part")
        };

        // SAFETY: compiler thread is the sole writer to `arena.code`.
        let code = unsafe { &mut *arena.code.get() };
        let bytes = translation.code.len() * arm64::INSTRUCTION_BYTES;
        let placed = place_split(&mut translation, hot_base, cold_base);
        code.install((hot_base, cold_base), &placed.hot, &placed.cold);
        let entry = hot_base as usize;

        // Publish fault sites BEFORE publishing the block entry pointer (`Release`).
        for &(access, resume) in &translation.fault_sites {
            arena.fault_sites.add(
                placed.address(access) as usize,
                placed.address(resume) as usize,
            );
        }

        // Its links to placed blocks and theirs to it
        let sites = link_sites(&translation, &placed);
        ring.placed(
            &cache,
            &arena,
            (pc, entry),
            translation.instructions,
            translation.float_entry,
            sites,
        );

        if let Some(map) = &mut map {
            map.block(entry, pc, &placed.hot);
            map.block(cold_base as usize, pc, &placed.cold);
            map.starts(entry, &translation.starts);
            map.block_info(
                pc,
                translation.instructions,
                placed.hot.len() * 4,
                placed.cold.len() * 4,
                translation.memory_accesses,
            );
        }

        ring.sources.record(pc, physical, translation.instructions);
        arena.publish_slot(pc, entry);
        if let Some((id, _)) = usage {
            super::usage::placed(
                id,
                pc,
                placed.hot.len() * 4,
                placed.cold.len() * 4,
                translation.instructions,
                background,
            );
        }
        arena.blocks.fetch_add(1, Ordering::Relaxed);
        arena
            .main_bytes
            .fetch_add(placed.hot.len() as u64 * 4, Ordering::Relaxed);
        arena
            .slow_bytes
            .fetch_add(placed.cold.len() as u64 * 4, Ordering::Relaxed);
        arena
            .guest_instructions
            .fetch_add(translation.instructions as u64, Ordering::Relaxed);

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
        stats.regenerated_blocks = ring.regenerated;
        stats.dropped_blocks = ring.dropped_blocks;
        stats.dropped_parts = ring.dropped_parts;
    }
}

fn rollover_arena<M: Memory + Send + 'static>(
    cache: &SharedInner<M>,
    old: &CodeArena<M>,
    epoch: u64,
    reason: &str,
    ring: &mut ring::Ring,
    map: &mut Option<BlockMap>,
) -> Option<Arc<CodeArena<M>>> {
    // Preserve the old source index and links if allocation fails. A worker
    // can enqueue fresh requests as soon as the new arena is published.
    let mut fresh = CodeArena::<M>::new(epoch)?;
    {
        let background = {
            let mut queue = cache.lock_queue();
            queue.urgent.clear();
            queue.background.len()
        };
        let flushes = cache
            .stats
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .flushes;
        let now = super::trace::now_nanos();
        let main = old.main_bytes.load(Ordering::Relaxed);
        let slow = old.slow_bytes.load(Ordering::Relaxed);
        let blocks = old.blocks.load(Ordering::Relaxed);
        let instructions = old.guest_instructions.load(Ordering::Relaxed).max(1);
        eprintln!(
            "warning: jit: all compiled code dropped at {:.1} s ({reason}; code change {epoch}, rollover {}): the arena lived {:.1} s, {blocks} blocks of {instructions} guest instructions; main paths {} KiB ({:.1} bytes a guest instruction), slow paths {} KiB ({:.1}); {background} functions waiting for background compiling",
            now as f64 / 1e9,
            flushes + 1,
            now.saturating_sub(old.began) as f64 / 1e9,
            main / 1024,
            main as f64 / instructions as f64,
            slow / 1024,
            slow as f64 / instructions as f64
        );
    }
    // A fresh ring for the fresh arena; what was dropped and compiled again stays counted
    *ring = ring.fresh();
    super::usage::dropped_all(reason);
    fresh.fault_sites.continue_report(&old.fault_sites);
    let fresh = Arc::new(fresh);
    {
        let mut slot = cache
            .arena
            .write()
            .unwrap_or_else(|poison| poison.into_inner());
        *slot = Some(fresh.clone());
        // Snapshot readers take this same lock; publish the matching generation before
        // unlocking. Workers still use the atomic alone for their fast unchanged check.
        cache.arena_gen.fetch_add(1, Ordering::Release);
    }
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
    stores: StoreProfile,
    reservation_clock: Option<Arc<ReservationClock>>,
    arena: Option<Arc<CodeArena<M>>>,
    arena_gen: u64,
    /// The drop epoch this worker saw last, published in `cache.workers` (`ring`)
    seen: Arc<AtomicU64>,
    drop_epoch: u64,
    /// Worker-local counter for sampling dispatch-cache fills.
    dispatch_fills: u8,
    scan: scan::Local,
    lookup: Box<[Lookup]>,
    interpreter: Interpreter<M>,
}

impl<M: Memory + Send + 'static> Drop for SharedJitWorker<M> {
    fn drop(&mut self) {
        // A dropped part never waits for a worker that is gone
        self.seen.store(ring::OUTSIDE, Ordering::SeqCst);
        self.cache.worker_moved();
    }
}

// SAFETY: owned by one worker at a time; raw pointers in `lookup` point into `self.arena`
// which is kept alive by the `Arc<CodeArena<M>>` stored alongside it.
unsafe impl<M: Memory + Send + 'static> Send for SharedJitWorker<M> {}

impl<M: Memory + Send + 'static> SharedJitWorker<M> {
    /// Drain after the worker has returned from native execution.
    pub fn take_store_profile(&mut self) -> StoreProfile {
        std::mem::take(&mut self.stores)
    }

    /// Executable mapping held by this worker, including both veneer pools.
    /// A sample from a retired mapping may no longer be identifiable.
    pub fn host_code_range(&self) -> std::ops::Range<u64> {
        let Some(arena) = &self.arena else {
            return 0..0;
        };
        let start = (arena.code_base - exec_memory::RING_VENEER_BYTES) as u64;
        start..start + exec_memory::RING_CAPACITY as u64
    }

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
            // The old arena is released off this worker: here it stalled a guest thread
            if let Some(old) = std::mem::replace(&mut self.arena, arena) {
                self.cache.retire(old);
            }
            self.arena_gen = gen;
            self.lookup.fill(Lookup {
                pc: EMPTY_PC,
                entry: None,
            });
        }
        let Some(arena) = &self.arena else {
            return false;
        };
        if arena.epoch.load(Ordering::Acquire) != epoch {
            self.cache.request_arena_check();
            return false;
        }
        true
    }

    #[inline]
    fn lookup_compiled(&mut self, pc: u32, resume: bool, memory: &M) -> Option<BlockEntry> {
        let slot_idx = lookup_slot(pc);
        let cached = self.lookup[slot_idx];
        if cached.pc == pc as u64 {
            return cached.entry;
        }
        let arena = self.arena.as_ref()?;
        let raw = arena.load_slot(pc);
        if raw >= 4 {
            self.dispatch_fills = self.dispatch_fills.wrapping_add(1);
            if self.dispatch_fills % DISPATCH_SAMPLE_PERIOD == 0 {
                let part = (raw - arena.code_base) / exec_memory::RING_PART_BYTES;
                arena.dispatch_samples[part].fetch_add(1, Ordering::Relaxed);
            }
            // Synchronize this core's instruction pipeline once before executing a block
            // compiled on the background compiler core (ARM ARM B2.2.5).
            exec_memory::instruction_barrier();
            let entry = BlockEntry::new(raw).expect("published block address");
            self.lookup[slot_idx] = Lookup {
                pc: pc as u64,
                entry: Some(entry),
            };
            return Some(entry);
        }
        // A quantum can end on any instruction in a known scan. Run that short
        // tail to the next branch instead of compiling overlapping suffixes.
        if raw == SLOT_EMPTY && resume && self.scan.inside(pc, memory.decode_epoch()) {
            return None;
        }
        if raw == SLOT_EMPTY && arena.try_claim_slot(pc) {
            super::usage::first_miss(pc);
            self.cache.enqueue_urgent(pc);
        } else if raw == SLOT_QUEUED {
            super::usage::missed_again(pc);
        }
        None
    }

    /// Runs up to `budget` guest instructions. Compiled blocks run at native Tier-1 speed;
    /// cold blocks use Tier-0 unless the session requests synchronous compilation.
    pub fn run_with_calls(
        &mut self,
        state: &mut ThreadState,
        memory: &mut M,
        budget: u64,
        calls: Option<&mut CallHook<'_, M>>,
    ) -> (u64, Option<Exit>) {
        crate::state::note_running_thread(state);
        if !self.cache.enabled() {
            return self.interpreter.run(state, memory, budget);
        }
        if interpreted_mode(state) {
            return interpret_for_mode(&mut self.interpreter, state, memory, budget);
        }
        self.enter_code();
        let result = self.run_compiled(state, memory, budget, calls);
        // Out of generated code: a dropped part need not wait for this worker
        self.seen.store(ring::OUTSIDE, Ordering::SeqCst);
        self.cache.worker_moved();
        result
    }

    /// This worker may run generated code from here: it publishes the drop epoch it saw
    /// (checked again, so that a part dropped meanwhile waits for it), and clears its lookup
    /// cache if parts were dropped since it last looked (entries may point into them)
    fn enter_code(&mut self) {
        let epoch = loop {
            let epoch = self.cache.drop_epoch.load(Ordering::SeqCst);
            self.seen.store(epoch, Ordering::SeqCst);
            if self.cache.drop_epoch.load(Ordering::SeqCst) == epoch {
                break epoch;
            }
        };
        if epoch != self.drop_epoch {
            self.drop_epoch = epoch;
            self.clear_lookup();
            exec_memory::instruction_barrier();
            // A drop can race the first publication in the loop above.
            self.cache.worker_moved();
        }
    }

    /// Between two blocks: a part was dropped → the lookup cache is cleared, then the new
    /// epoch published (its part may be written again once every worker did)
    #[inline]
    fn sync_drops(&mut self) {
        let epoch = self.cache.drop_epoch.load(Ordering::Acquire);
        if epoch != self.drop_epoch {
            self.drop_epoch = epoch;
            self.clear_lookup();
            exec_memory::instruction_barrier();
            self.seen.store(epoch, Ordering::SeqCst);
            self.cache.worker_moved();
        }
    }

    fn clear_lookup(&mut self) {
        self.lookup.fill(Lookup {
            pc: EMPTY_PC,
            entry: None,
        });
    }

    /// Re-enter dispatch only if the compiler produced native code. An
    /// unsupported instruction or a transient fetch fault still needs Tier-0.
    /// No executable pointers may be held across the wait: the compiler can
    /// need this very worker to leave before rotating the ring.
    fn wait_for_translation(&mut self, pc: u32) -> bool {
        let Some(compiled) = &self.cache.compiled else {
            return false;
        };
        let arena = self.arena.as_ref().expect("ready arena");
        // Publication can race the initial miss.
        match arena.load_slot(pc) {
            SLOT_QUEUED => {}
            entry => return entry >= 4,
        }
        self.seen.store(ring::OUTSIDE, Ordering::SeqCst);
        self.cache.worker_moved();
        let mut queue = self.cache.lock_queue();
        // A nested guest call can still pin an outer worker's old code.
        // Fall back to Tier-0 if the compiler itself needs worker progress.
        while !queue.shutdown
            && !self.cache.leave_waiting.load(Ordering::SeqCst)
            && self.cache.arena_gen.load(Ordering::Acquire) == self.arena_gen
            && arena.load_slot(pc) == SLOT_QUEUED
        {
            queue = compiled.wait(queue).unwrap_or_else(|p| p.into_inner());
        }
        drop(queue);
        self.enter_code();
        self.arena.as_ref().unwrap().load_slot(pc) >= 4
    }

    fn run_compiled(
        &mut self,
        state: &mut ThreadState,
        memory: &mut M,
        budget: u64,
        mut calls: Option<&mut CallHook<'_, M>>,
    ) -> (u64, Option<Exit>) {
        let epoch_counter = memory.code_epoch_counter();
        let reservation_clock =
            super::bind_clock(&mut self.reservation_clock, memory.reservation_clock());
        let epoch_pointer = epoch_counter.as_ref().map_or(std::ptr::null(), Arc::as_ptr);
        let tables = memory.fast_tables();
        if MemoryMode::from_tables(tables, memory) != self.cache.memory_mode {
            return self.interpreter.run(state, memory, budget);
        }
        let paged = self.cache.memory_mode.enter_paged(memory);
        let reservation_masks = PagedExecution::masks(paged.as_ref());
        let tables = tables.unwrap_or(FastTables {
            pages: std::ptr::null(),
            physical: std::ptr::null_mut(),
            code_pages: std::ptr::null(),
            fastmem: std::ptr::null_mut(),
        });
        let fastmem = !tables.fastmem.is_null();
        let start = state.retired_instructions;
        // A previous slice's candidate has already been offered to its
        // caller. A new run must execute the hint even if nobody parked.
        state.poll_load = [0; 2];
        let profile = self.cache.profile;

        loop {
            let steps = state.retired_instructions - start;
            let remaining = budget.saturating_sub(steps);
            if remaining == 0 {
                return (steps, None);
            }
            if interpreted_mode(state) {
                let (_, exit) = interpret_for_mode(&mut self.interpreter, state, memory, remaining);
                return (state.retired_instructions - start, exit);
            }

            let epoch = memory.code_epoch();
            let arena_ready = self.sync_arena(epoch);
            // Acquire the processed code epoch first. A worker that sees it must
            // also see the preceding unlink patches and clear stale local entries.
            // Report progress even while interpreting or waiting for the compiler.
            self.sync_drops();
            let pc = state.pc;

            let entry = if arena_ready {
                self.lookup_compiled(pc, steps == 0, memory)
            } else {
                None
            };

            let Some(entry) = entry else {
                if arena_ready && self.wait_for_translation(pc) {
                    continue;
                }
                // Tier-0: execute one basic block immediately without blocking on compilation.
                let block_budget = remaining.min(TIER0_BLOCK_LIMIT);
                // A scan plan is built from interpreted words. A modification
                // during this block must rule out using the previous plan.
                let decode_epoch = memory.decode_epoch();
                let (ran, exit) = self.interpreter.run_block(state, memory, block_budget);
                // Only after a complete taken back edge. A published native entry always
                // wins on the next dispatch, even when another worker prepared the data.
                if ran >= scan::MIN_BODY && state.pc == pc && exit.is_none() && arena_ready {
                    self.scan.advance(
                        &self.cache.scans,
                        &self.interpreter,
                        state,
                        memory,
                        scan::Run {
                            budget: remaining - ran,
                            epoch: decode_epoch,
                            ran,
                        },
                    );
                }
                let Some(exit) = exit else {
                    continue;
                };
                if matches!(exit, Exit::SystemCall { .. }) {
                    if let Some(hook) = calls.as_deref_mut() {
                        let site = state.pc.wrapping_sub(4);
                        match hook(state, memory, site) {
                            CallAnswer::Continue
                                if Arc::as_ptr(memory.reservation_clock()) == reservation_clock =>
                            {
                                crate::state::note_running_thread(state);
                                continue;
                            }
                            CallAnswer::Continue | CallAnswer::EndSlice => {
                                return (state.retired_instructions - start, None)
                            }
                            answer @ (CallAnswer::EndQuantum | CallAnswer::PollWait) => {
                                let poll = answer == CallAnswer::PollWait;
                                return (
                                    state.retired_instructions - start,
                                    Some(Exit::CallHandled { poll }),
                                );
                            }
                            CallAnswer::NotHandled => {}
                        }
                    }
                }
                return (state.retired_instructions - start, Some(exit));
            };

            // SAFETY: only the lifetime is erased; `calls_ptr` is used by `system_call` during
            // this block execution alone.
            let calls_ptr: Option<*mut CallHook<'static, M>> =
                calls.as_deref_mut().map(|hook| unsafe {
                    std::mem::transmute::<*mut CallHook<'_, M>, *mut CallHook<'static, M>>(hook)
                });

            let state_pointer: *mut ThreadState = state;
            let frame = super::jit_frame().expect("enabled JIT has a frame");
            let limit = state.retired_instructions.saturating_add(remaining);
            let mut context = Context {
                frame_registers: translate::frame_registers(
                    &tables,
                    state.retired_instructions,
                    limit,
                ),
                lookup: self.lookup.as_ptr(),
                limit,
                comparison: super::comparison_fields(state),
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
                profile,
                calls: calls_ptr,
            };

            let arena = self
                .arena
                .as_ref()
                .expect("compiled entry has a live arena");
            // SAFETY: the arena owning the entry and its fault sites stays live
            // for the entire call.
            let result = unsafe { frame.run(&mut context, entry, &arena.fault_sites) };
            if fastmem && arena.fault_sites.has_hot() {
                self.cache.request_arena_check();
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

    /// Bounds a stalled test only. Completion depends on the worker's state.
    pub(super) const WORKER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

    #[test]
    fn maintenance_survives_release_and_can_share_a_compile_request() {
        use CompilerWork::*;
        let mut queue = CompileQueue::default();
        queue.check_arena = true;
        queue.release_pending = true;
        assert_eq!(queue.pop(), Some(ReleaseRetired));
        assert_eq!(queue.pop(), Some(CheckArena));
        queue.check_arena = true;
        queue.background.push_back(4);
        queue.urgent.push_back(8);
        assert_eq!(
            queue.pop(),
            Some(Compile {
                pc: 8,
                background: false
            })
        );
        assert!(!queue.check_arena);
        assert_eq!(
            queue.pop(),
            Some(Compile {
                pc: 4,
                background: true
            })
        );
        assert_eq!(queue.pop(), None);
    }

    /// Minimal thread-safe guest memory for testing `SharedCodeCache` across multiple threads.
    #[derive(Clone)]
    pub(super) struct SharedTestMem {
        data: Arc<RwLock<Vec<u8>>>,
        epoch: Arc<AtomicU64>,
        watched_pc: Arc<AtomicUsize>,
        ordered_at_watch: Arc<AtomicBool>,
    }

    impl SharedTestMem {
        pub(super) fn new(size: usize) -> Self {
            Self {
                data: Arc::new(RwLock::new(vec![0u8; size])),
                epoch: Arc::new(AtomicU64::new(0)),
                watched_pc: Arc::new(AtomicUsize::new(usize::MAX)),
                ordered_at_watch: Arc::new(AtomicBool::new(false)),
            }
        }

        pub(super) fn write_code(&self, base: u32, words: &[u32]) {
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
            let end = (address as usize)
                .checked_add(buffer.len())
                .ok_or(MemoryFault {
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
            let end = (address as usize)
                .checked_add(bytes.len())
                .ok_or(MemoryFault {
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

        fn watch_code(&mut self, address: u32) -> Result<(), MemoryFault> {
            self.ordered_at_watch
                .store(super::super::ordered_stores(), Ordering::Relaxed);
            self.watched_pc.store(address as usize, Ordering::Relaxed);
            Ok(())
        }

        fn code_epoch(&self) -> u64 {
            self.epoch.load(Ordering::Acquire)
        }
    }

    pub(super) fn state_at(pc: u32) -> ThreadState {
        let mut state = ThreadState::default();
        state.pc = pc;
        state.gpr[1] = 0x8000;
        state.lr = 0x2000;
        state
    }

    #[test]
    fn synchronous_misses_wait_for_code_and_fall_back_on_unsupported_instructions() {
        let mut memory = SharedTestMem::new(0x4000);
        memory.write_code(0x1000, &[0x3860_0007, 0x4400_0002]); // li r3,7 / sc
        let cache = SharedCodeCache::with_synchronous_compilation(memory.clone(), true, true);
        let Some(arena) = cache.inner.current_arena().0 else {
            return;
        };
        let mut worker = cache.worker();
        let mut state = state_at(0x1000);
        assert_eq!(worker.run(&mut state, &mut memory, 8).0, 2);
        assert_eq!(state.gpr[3], 7);
        let entry = arena.load_slot(0x1000);
        assert!(entry >= 4);
        assert_eq!(worker.lookup[lookup_slot(0x1000)].pc, 0x1000);
        // A failed decode must wake the worker and return the interpreter's
        // fault instead of waiting for a native entry that cannot exist.
        let mut state = state_at(0x2000);
        assert!(worker.run(&mut state, &mut memory, 8).1.is_some());
        assert_eq!(arena.load_slot(0x2000), SLOT_UNCOMPILABLE);
    }

    #[test]
    fn synchronous_wait_leaves_the_ring_and_shutdown_releases_the_waiter() {
        let cache =
            SharedCodeCache::with_synchronous_compilation(SharedTestMem::new(0x4000), true, true);
        let Some(arena) = cache.inner.current_arena().0 else {
            return;
        };
        // Claim the slot without posting it. Only shutdown can end this wait.
        assert!(arena.try_claim_slot(0x1000));
        let mut worker = cache.worker();
        worker.enter_code();
        let seen = worker.seen.clone();
        let shutdown = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
            while seen.load(Ordering::SeqCst) != ring::OUTSIDE {
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            drop(cache);
        });
        assert!(!worker.wait_for_translation(0x1000));
        shutdown.join().unwrap();
        assert_ne!(worker.seen.load(Ordering::SeqCst), ring::OUTSIDE);
    }

    #[test]
    fn ring_reclamation_releases_a_nested_synchronous_miss() {
        let cache =
            SharedCodeCache::with_synchronous_compilation(SharedTestMem::new(0x4000), true, true);
        let Some(arena) = cache.inner.current_arena().0 else {
            return;
        };
        assert!(arena.try_claim_slot(0x1000));
        let mut outer = cache.worker();
        outer.enter_code();
        let inner = cache.inner.clone();
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let nested = scope.spawn(|| {
                let mut nested = cache.worker();
                nested.enter_code();
                send.send(nested.seen.clone()).unwrap();
                assert!(!nested.wait_for_translation(0x1000));
                send.send(nested.seen.clone()).unwrap();
            });
            let seen = receive.recv_timeout(WORKER_TIMEOUT).unwrap();
            let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
            while seen.load(Ordering::SeqCst) != ring::OUTSIDE {
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            let reclaim = scope.spawn(|| ring::wait_for_workers(&inner, 1, 0));
            let finished = receive.recv_timeout(WORKER_TIMEOUT);
            outer.seen.store(ring::OUTSIDE, Ordering::SeqCst);
            inner.worker_moved();
            if finished.is_err() {
                inner.shutdown();
            }
            assert!(reclaim.join().unwrap());
            nested.join().unwrap();
            assert!(finished.is_ok());
        });
    }

    #[test]
    fn shutdown_cancels_reclamation_while_a_worker_still_owns_old_code() {
        let cache = SharedCodeCache::new(SharedTestMem::new(4096), true);
        let inner = cache.inner.clone();
        inner
            .workers
            .lock()
            .unwrap()
            .push(Arc::new(AtomicU64::new(0)));
        let (send, receive) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            send.send(ring::wait_for_workers(&inner, 1, 0)).unwrap();
        });
        let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
        while !cache.inner.leave_waiting.load(Ordering::SeqCst) {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        drop(cache);
        assert!(!receive.recv_timeout(WORKER_TIMEOUT).unwrap());
        waiter.join().unwrap();
    }

    #[test]
    fn arena_snapshot_keeps_its_matching_generation() {
        // Reuse two empty arenas to exercise publication without allocating executable
        // mappings on every iteration. Their epochs identify even/odd generations.
        let Some(first) = CodeArena::<SharedTestMem>::new(0) else {
            return; // This host cannot allocate executable memory.
        };
        let Some(second) = CodeArena::<SharedTestMem>::new(1) else {
            return;
        };
        let arenas = [Arc::new(first), Arc::new(second)];
        let cache = SharedInner {
            memory_mode: MemoryMode::Calls,
            arena: RwLock::new(Some(arenas[0].clone())),
            arena_gen: AtomicU64::new(0),
            queue: Mutex::new(CompileQueue::default()),
            wake: Condvar::new(),
            compiled: None,
            stats: Mutex::new(JitStatistics::default()),
            profile: false,
            scans: scan::Caches::default(),
            retired: Mutex::new(Vec::new()),
            drop_epoch: AtomicU64::new(0),
            workers: Mutex::new(Vec::new()),
            leave_waiting: AtomicBool::new(false),
            left: Condvar::new(),
        };
        const ROUNDS: usize = 30_000;
        const READERS: usize = 4;
        let start = std::sync::Barrier::new(READERS + 1);
        std::thread::scope(|scope| {
            for _ in 0..READERS {
                let cache = &cache;
                let start = &start;
                scope.spawn(move || {
                    start.wait();
                    for _ in 0..ROUNDS {
                        let (arena, generation) = cache.current_arena();
                        assert_eq!(arena.unwrap().epoch.load(Ordering::Acquire), generation & 1);
                    }
                });
            }
            start.wait();
            for generation in 1..=ROUNDS as u64 {
                {
                    let mut slot = cache.arena.write().unwrap();
                    *slot = Some(arenas[(generation & 1) as usize].clone());
                    cache.arena_gen.store(generation, Ordering::Release);
                }
                std::thread::yield_now();
            }
        });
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
    fn shared_entries_reuse_linear_tails_and_keep_back_edges_local() {
        const LIMIT: usize = translate::MAX_BLOCK_INSTRUCTIONS;
        const ADD: u32 = 0x3863_0001;
        const SC: u32 = 0x4400_0002;
        let mut mem = SharedTestMem::new(0x4000);
        let mut body = [ADD; LIMIT + 1];
        body[LIMIT] = SC;
        mem.write_code(0x1000, &body);
        // A back edge discovered only after the ordinary block limit.
        body[LIMIT] = 0x4200_0000 | (0u32.wrapping_sub(4 * LIMIT as u32) & 0xfffc);
        mem.write_code(0x2000, &body);
        let cache = SharedCodeCache::new(mem.clone(), true);
        if !cache.enabled() {
            return;
        }
        cache.precompile(&[0x1004, 0x1000, 0x2004, 0x2000]);
        let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
        while cache.statistics().blocks < 4 {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        // Both suffixes have LIMIT words. Only the straight prefix can be shortened.
        assert_eq!(
            cache.statistics().guest_instructions,
            (3 * LIMIT + 2) as u64
        );
        let mut worker = cache.worker();
        let mut state = state_at(0x1000);
        assert_eq!(worker.run(&mut state, &mut mem, 1), (1, None));
        assert_eq!((state.pc, state.gpr[3]), (0x1004, 1));
        let limit = LIMIT as u64;
        let exit = Some(Exit::SystemCall { level: 0 });
        assert_eq!(worker.run(&mut state, &mut mem, limit), (limit, exit));
        assert_eq!(state.gpr[3], limit);
        state = state_at(0x2000);
        state.ctr = 3;
        let budget = 2 * (limit + 1);
        assert_eq!(worker.run(&mut state, &mut mem, budget), (budget, None));
        assert_eq!((state.pc, state.gpr[3], state.ctr), (0x2000, 2 * limit, 1));
    }

    #[test]
    fn shared_float_links_follow_native_and_helper_mode_changes() {
        use crate::interpreter::float::fpscr::{RN_NEAREST, RN_POSITIVE};

        const PC: u32 = 0x1000;
        const SC: u32 = 0x4400_0002;
        const NEXT: u32 = 0x4800_0004;
        let code = [
            0xFC02_158E, // mtfsf 0x01,f2
            0x4200_0008, // bdnz to the scalar block, through a taken side exit
            SC,
            0xFC85_302A,                                               // fadd f4,f5,f6
            SC,          // hook restores nearest rounding
            0xFCE5_302A, // fadd f7,f5,f6
            (63 << 26) | (7 << 23) | (RN_POSITIVE << 12) | (134 << 1), // mtfsfi 7,2
            NEXT,
            0xFD05_302A, // fadd f8,f5,f6
            NEXT,
            0x1061_100A, // vaddfp v3,v1,v2
            SC,          // hook clears VSCR[NJ]
            0x1081_100A, // vaddfp v4,v1,v2
            NEXT,
            0xFD25_302A, // fadd f9,f5,f6
            SC,
        ];
        let mut mem = SharedTestMem::new(0x4000);
        mem.write_code(PC, &code);
        let cache = SharedCodeCache::new(mem.clone(), true);
        if !cache.enabled() {
            return;
        }
        let entries = [0, 3, 5, 8, 10, 12, 14].map(|i| PC + i * 4);
        cache.precompile(&entries);
        let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
        while cache.statistics().blocks < entries.len() as u64 {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        let mut worker = cache.worker();
        let mut state = state_at(PC);
        state.ctr = 2;
        state.fpr[2] = f64::from_bits(u64::from(RN_POSITIVE));
        state.fpr[5] = 1.0;
        state.fpr[6] = f64::EPSILON / 2.0;
        state.vscr = 1 << 16;
        state.vr[1] = 1; // minimum positive single subnormal in one lane
        let mut hook = |s: &mut ThreadState, _: &mut SharedTestMem, site| {
            match (site - PC) / 4 {
                4 => s.fpscr = RN_NEAREST,
                11 => s.vscr = 0,
                _ => return CallAnswer::NotHandled,
            }
            CallAnswer::Continue
        };
        assert_eq!(
            worker.run_with_calls(&mut state, &mut mem, 32, Some(&mut hook)),
            (15, Some(Exit::SystemCall { level: 0 }))
        );
        assert_eq!(state.fpr[4], 1.0 + f64::EPSILON, "native mtfsf");
        assert_eq!(state.fpr[7], 1.0, "scalar hook");
        assert_eq!(state.fpr[8], 1.0 + f64::EPSILON, "interpreted mtfsfi");
        assert_eq!(state.vr[3], 0, "transition to non-Java VMX");
        assert_eq!(state.vr[4], 1, "VMX hook");
        assert_eq!(state.fpr[9], 1.0 + f64::EPSILON, "return to scalar");
    }

    #[test]
    fn grouped_hints_stop_at_the_first_taken_counter_retry() {
        use crate::state::YIELD_HINT;
        const PC: u32 = 0x1000;
        const DATA: u32 = 0x2000;
        let mut mem = SharedTestMem::new(0x3000);
        let program = [
            YIELD_HINT,
            YIELD_HINT,
            0x80c5_0004, // lwz r6,4(r5)
            0x7ce6_4050, // subf r7,r6,r8
            0x7d09_3840, // cmplw cr2,r9,r7
            0x4188_ffec, // blt cr2 to the first hint
            0x4400_0002, // sc
        ];
        mem.write_code(PC, &program);
        let cache = SharedCodeCache::new(mem.clone(), true);
        if !cache.enabled() || std::env::var_os("FREY_JIT_NO_SIDE_EXITS").is_some() {
            return;
        }
        cache.precompile(&[PC]);
        let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
        while cache.statistics().blocks == 0 {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        let mut worker = cache.worker();
        let mut state = state_at(PC);
        state.gpr[5] = DATA.into();
        state.gpr[8] = 15;
        state.gpr[9] = 4;
        mem.write_u32(DATA + 4, 3).unwrap();
        let budget = program.len() as u64;
        // The back edge skips sc and leaves the next hint for the next slice.
        let iteration = budget - 1;
        assert_eq!(worker.run(&mut state, &mut mem, budget), (iteration, None));
        assert_eq!((state.pc, state.yield_hints), (PC, 2));
        assert_eq!(state.poll_load, [DATA + 4, 3]);
        mem.write_u32(DATA + 4, 11).unwrap();
        let exit = Some(Exit::SystemCall { level: 0 });
        assert_eq!(worker.run(&mut state, &mut mem, budget), (budget, exit));
        assert_eq!(state.retired_instructions, iteration + budget);
        assert_eq!(state.yield_hints, 4);
        assert_eq!(state.poll_load[0], 0);
    }

    #[test]
    fn a_masked_counter_keeps_both_retries_and_clears_both_exits() {
        const PC: u32 = 0x1000;
        const DATA: u32 = 0x2000;
        let mut mem = SharedTestMem::new(0x3000);
        let code = [
            crate::state::YIELD_HINT,
            0x80c5_0004, // lwz r6,4(r5)
            0x7ce6_4050, // subf r7,r6,r8
            0x54e7_077f, // rlwinm. r7,r7,0,29,31
            0x4182_0018, // beq done
            0x2907_0002, // cmplwi cr2,r7,2
            0x408a_ffe8, // bne cr2,retry
            0x54ca_0038, // rlwinm r10,r6,0,0,28
            0x7d09_5040, // cmplw cr2,r9,r10
            0x4189_ffdc, // bgt cr2,retry
            0x4400_0002, // done: sc
        ];
        mem.write_code(PC, &code);
        let cache = SharedCodeCache::new(mem.clone(), true);
        if !cache.enabled() || std::env::var_os("FREY_JIT_NO_SIDE_EXITS").is_some() {
            return;
        }
        cache.precompile(&[PC]);
        let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
        while cache.statistics().blocks == 0 {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        let mut worker = cache.worker();
        // More host throughput within a slice must not buy extra retries.
        let body = code.len() as u64;
        for budget in [body, body * body, body * body * body] {
            for (word, steps, retry) in
                [(2, 6, false), (3, 7, true), (8, 10, true), (16, 11, false)]
            {
                let mut state = state_at(PC);
                state.gpr[5] = DATA.into();
                state.gpr[8] = 10;
                state.gpr[9] = 9;
                mem.write_u32(DATA + 4, word).unwrap();
                let result = worker.run(&mut state, &mut mem, budget);
                assert_eq!(
                    result,
                    (steps, (!retry).then_some(Exit::SystemCall { level: 0 }))
                );
                assert_eq!(state.yield_hints, 1);
                if retry {
                    assert_eq!(state.pc, PC);
                    assert_eq!(state.poll_load, [DATA + 4, word]);
                } else {
                    assert_eq!(state.poll_load[0], 0);
                }
            }
        }
    }

    #[test]
    fn compiler_watches_code_before_caching_an_untranslatable_block() {
        const PC: u32 = 0x1000;
        let mem = SharedTestMem::new(0x10000);
        mem.write_code(PC, &[0]); // Undefined until code is loaded here.
        let cache = SharedCodeCache::new(mem.clone(), true);
        if !cache.enabled() {
            return;
        }
        cache.precompile(&[PC]);
        let (arena, _) = cache.inner.current_arena();
        let arena = arena.unwrap();
        let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
        while arena.load_slot(PC) != SLOT_UNCOMPILABLE {
            assert!(std::time::Instant::now() < deadline, "no compiler result");
            std::thread::yield_now();
        }
        assert_eq!(mem.watched_pc.load(Ordering::Relaxed), PC as usize);
        assert!(mem.ordered_at_watch.load(Ordering::Relaxed));
    }

    #[test]
    fn compiler_retries_a_page_mapped_after_an_instruction_fetch_fault() {
        const READY: u32 = 0x1000;
        const LATER: u32 = 0x3000;
        let mem = SharedTestMem::new(0x2000);
        mem.write_code(READY, &[0x4400_0002]); // sc
        let epoch = mem.code_epoch();
        let cache = SharedCodeCache::new(mem.clone(), true);
        if !cache.enabled() {
            return;
        }
        let (arena, _) = cache.inner.current_arena();
        let arena = arena.unwrap();
        let wait_for_block = |pc| {
            let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
            while arena.load_slot(pc) < 4 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "block {pc:#x} was not published (slot {})",
                    arena.load_slot(pc)
                );
                std::thread::yield_now();
            }
        };

        // The single compiler must process the unmapped PC before publishing READY.
        cache.precompile(&[LATER, READY]);
        wait_for_block(READY);
        assert_eq!(arena.load_slot(LATER), SLOT_EMPTY);

        // Mapping fresh memory does not change the epoch of existing code.
        {
            let mut data = mem.data.write().unwrap();
            data.resize(0x4000, 0);
            data[LATER as usize..LATER as usize + 4].copy_from_slice(&0x4400_0002u32.to_be_bytes());
        }
        assert_eq!(mem.code_epoch(), epoch);
        let mut worker = cache.worker();
        let mut view = mem.clone();
        let mut state = state_at(LATER);
        assert_eq!(
            worker.run(&mut state, &mut view, 10),
            (1, Some(Exit::SystemCall { level: 0 }))
        );
        wait_for_block(LATER);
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
        let mut check_compiled = |expected| {
            let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
            loop {
                let mut state = state_at(0x1000);
                worker.run(&mut state, &mut view, 100);
                assert_eq!(
                    state.gpr[3], expected,
                    "worker must execute current guest code"
                );
                if !cache.enabled() {
                    break;
                }
                let (arena, generation) = cache.inner.current_arena();
                let arena = arena.unwrap();
                let epoch = view.code_epoch();
                let slot = arena.load_slot(0x1000);
                if arena.epoch.load(Ordering::Acquire) == epoch && slot >= 4 {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "compiler did not publish block: generation={generation}, arena_epoch={}, \
                     memory_epoch={epoch}, slot={slot}",
                    arena.epoch.load(Ordering::Acquire)
                );
                std::thread::yield_now();
            }
            // Re-enter after publication so the check also covers Tier-1, even when the
            // compiler finished while the preceding run was interpreting cold code.
            let mut state = state_at(0x1000);
            worker.run(&mut state, &mut view, 100);
            assert_eq!(state.gpr[3], expected);
        };
        check_compiled(1);

        // The original block has been compiled before its source bytes change.
        // Overwrite guest code at 0x1000: addi r3, r3, 7; blr
        mem.write_code(0x1000, &[0x3863_0007, 0x4E80_0020]);
        check_compiled(7);

        if cache.enabled() {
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
                        if let Some((resume, _)) = reader_sites.resume(access) {
                            assert_eq!(resume, 0x2000_0000 + i * 16);
                        }
                    }
                });
            }
        });

        for i in 0..COUNT {
            let access = 0x1000_0000 + i * 16;
            assert_eq!(
                sites.resume(access).map(|(r, _)| r),
                Some(0x2000_0000 + i * 16)
            );
        }
        let target_access = 0x1000_0000 + 42 * 16;
        // Transient faults (resume without record_persistent_fault) must never make a site hot.
        for _ in 0..16 {
            assert_eq!(
                sites.resume(target_access).map(|(r, _)| r),
                Some(0x2000_0000 + 42 * 16)
            );
        }
        assert!(sites.take_hot().is_empty());
        // Persistent faults promote the site once it reaches HOT_FAULTS.
        let (_, entry) = sites.resume(target_access).unwrap();
        for _ in 0..16 {
            sites.record_persistent_fault(entry);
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

    /// A retired arena stays while anyone else holds it, and leaves the list once only the
    /// list does (released on a thread of its own, not the worker's)
    #[test]
    fn retired_arenas_are_released_only_when_no_worker_holds_them() {
        let (Some(first), Some(second)) = (
            CodeArena::<SharedTestMem>::new(0),
            CodeArena::<SharedTestMem>::new(1),
        ) else {
            return; // This host cannot allocate executable memory.
        };
        let cache = SharedInner {
            memory_mode: MemoryMode::Calls,
            arena: RwLock::new(None),
            arena_gen: AtomicU64::new(1),
            queue: Mutex::new(CompileQueue::default()),
            wake: Condvar::new(),
            compiled: None,
            stats: Mutex::new(JitStatistics::default()),
            profile: false,
            scans: scan::Caches::default(),
            retired: Mutex::new(Vec::new()),
            drop_epoch: AtomicU64::new(0),
            workers: Mutex::new(Vec::new()),
            leave_waiting: AtomicBool::new(false),
            left: Condvar::new(),
        };
        let held = Arc::new(first);
        let still_used = held.clone();
        cache.retire(held);
        cache.retire(Arc::new(second));
        assert!(cache.queue.lock().unwrap().release_pending);
        cache.release_retired();
        let left = cache.retired.lock().unwrap();
        assert_eq!(left.len(), 1);
        assert!(Arc::ptr_eq(&left[0], &still_used));
    }

    /// Multiple workers hand off the same shared arena. The retirement list owns it once,
    /// and the last hand-off requests a new scan after an earlier scan found it still in use.
    #[test]
    fn retired_shared_arena_releases_after_the_last_worker_handoff() {
        let Some(arena) = CodeArena::<SharedTestMem>::new(0) else {
            return; // This host cannot allocate executable memory.
        };
        let arena = Arc::new(arena);
        let released = Arc::downgrade(&arena);
        let cache = SharedInner {
            memory_mode: MemoryMode::Calls,
            arena: RwLock::new(None),
            arena_gen: AtomicU64::new(0),
            queue: Mutex::new(CompileQueue::default()),
            wake: Condvar::new(),
            compiled: None,
            stats: Mutex::new(JitStatistics::default()),
            profile: false,
            scans: scan::Caches::default(),
            retired: Mutex::new(Vec::new()),
            drop_epoch: AtomicU64::new(0),
            workers: Mutex::new(Vec::new()),
            leave_waiting: AtomicBool::new(false),
            left: Condvar::new(),
        };

        cache.retire(arena.clone());
        cache.retire(arena.clone());
        assert_eq!(
            released.strong_count(),
            2,
            "one worker and one retirement-list reference must remain"
        );
        // The compiler consumes a release request while another worker still owns the arena.
        assert!(std::mem::take(
            &mut cache.queue.lock().unwrap().release_pending
        ));
        cache.release_retired();
        assert_eq!(
            released.strong_count(),
            2,
            "the running worker keeps its arena"
        );

        // A duplicate hand-off must release its reference before requesting a new scan.
        cache.retire(arena);
        assert_eq!(
            released.strong_count(),
            1,
            "only the retirement list owns it"
        );
        assert!(cache.queue.lock().unwrap().release_pending);
        cache.release_retired();
        assert!(cache.retired.lock().unwrap().is_empty());

        // Reclamation is asynchronous. Observe actual destruction, without taking another
        // strong reference that could itself delay reclamation.
        let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
        while released.strong_count() != 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "retired arena was not released"
            );
            std::thread::yield_now();
        }
    }

    /// With no dispatch samples the oldest part leaves the table first. The
    /// jumps into them are unlinked; the part is written again only after every worker left
    /// it; a block compiled again is counted and the waiting jumps are linked to it
    #[test]
    fn ring_drops_the_oldest_part_unlinks_into_it_and_waits_for_workers() {
        use translate::{FloatEntry, FloatMode};
        const NOP: u32 = 0xD503_201F;
        let Some(arena) = CodeArena::<SharedTestMem>::new(0) else {
            return; // This host cannot allocate executable memory.
        };
        let cache = SharedInner {
            memory_mode: MemoryMode::Calls,
            arena: RwLock::new(None),
            arena_gen: AtomicU64::new(0),
            queue: Mutex::new(CompileQueue::default()),
            wake: Condvar::new(),
            compiled: None,
            stats: Mutex::new(JitStatistics::default()),
            profile: false,
            scans: scan::Caches::default(),
            retired: Mutex::new(Vec::new()),
            drop_epoch: AtomicU64::new(0),
            workers: Mutex::new(Vec::new()),
            leave_waiting: AtomicBool::new(false),
            left: Condvar::new(),
        };
        let mut ring = ring::Ring::new();
        let code = || unsafe { &mut *arena.code.get() };
        let word = |at: usize| unsafe { std::ptr::read_volatile(at as *const u32) };
        let branch_to = |at: usize, entry: usize| {
            let into = entry as i64;
            arm64::b(((into - at as i64) / 4) as i32)
        };
        // A synthetic exit at word 1 targets its own cold path when unlinked.
        let place = |ring: &mut ring::Ring, pc: u32, link_to: Option<u32>, mode| {
            let mut words = [NOP; 2];
            let cold = [NOP];
            let bases = code()
                .block_addresses(std::mem::size_of_val(&words), std::mem::size_of_val(&cold))
                .expect("room");
            let entry = bases.0 as usize;
            let site = entry + 4;
            words[1] = branch_to(site, bases.1 as usize);
            code().install(bases, &words, &cold);
            let sites = link_to.map(|target| (site, target, words[1])).into_iter();
            let fp = FloatEntry { mode, bytes: 4 };
            ring.placed(&cache, &arena, (pc, entry), words.len(), fp, sites);
            ring.sources.record(pc, Some(pc), words.len());
            arena.publish_slot(pc, entry);
            (entry, words[1])
        };
        let next_part = |ring: &mut ring::Ring| {
            code().audit_exhaust();
            assert!(ring.advance(&cache, &arena, true));
        };

        let (first, _) = place(&mut ring, 0x1000, None, FloatMode::Scalar);
        next_part(&mut ring);
        let (caller, fallback) = place(&mut ring, 0x2000, Some(0x1000), FloatMode::Scalar);
        let site = caller + 4;
        assert_eq!(
            word(site),
            branch_to(site, first + 4),
            "matching scalar link skips only the FPCR setup"
        );
        assert_eq!(
            arena.load_slot(0x1000),
            first,
            "ordinary entry still sets FPCR"
        );
        let (other, _) = place(&mut ring, 0x2100, Some(0x1000), FloatMode::VectorHardware);
        assert_eq!(word(other + 4), branch_to(other + 4, first));
        let (earlier, _) = place(&mut ring, 0x2200, Some(0x2300), FloatMode::VectorHardware);
        let (later, _) = place(&mut ring, 0x2300, None, FloatMode::VectorHardware);
        assert_eq!(word(earlier + 4), branch_to(earlier + 4, later + 4));

        // Opening the final unused part detaches part 0 for future placement.
        for _ in 2..RING_PARTS - 1 {
            next_part(&mut ring);
        }
        // Speculative compilation must leave the chosen victim reachable.
        assert!(!ring.advance(&cache, &arena, false));
        assert_eq!(arena.load_slot(0x1000), first);
        assert_eq!(cache.drop_epoch.load(Ordering::SeqCst), 0);
        next_part(&mut ring);
        assert_eq!(code().part(), RING_PARTS - 1);
        assert_eq!(
            arena.load_slot(0x1000),
            SLOT_EMPTY,
            "dropped block left the table"
        );
        assert_eq!(word(site), fallback, "jump into the dropped block unlinked");
        assert_eq!(cache.drop_epoch.load(Ordering::SeqCst), 1);
        assert_eq!(ring.dropped_blocks, 1);

        // Compiled again in part 63 (> 128 MiB above part 1): linked via lower veneer slot 0
        let (again, _) = place(&mut ring, 0x1000, None, FloatMode::Scalar);
        assert_eq!(ring.regenerated, 1);
        let into_again = again as i64;
        assert!(
            arm64::Branch::Always
                .encode((into_again - site as i64) / 4)
                .is_none(),
            "part 63 must be beyond direct B imm26 from part 1"
        );
        let veneer = code().veneer_address(false, 0);
        assert_eq!(
            word(site),
            arm64::b(((veneer as i64 - site as i64) / 4) as i32),
            "linked again through lower-half veneer"
        );

        // Detach one block in part 1, then replace it in part 63. Rotation
        // must not unlink the new placement or lose its incoming sites.
        assert_eq!(ring.invalidate(&cache, &arena, &[0x2304..0x2305]), 1);
        let (replacement, _) = place(&mut ring, 0x2300, None, FloatMode::None);
        let (new_caller, cold) = place(&mut ring, 0x2400, Some(0x2300), FloatMode::None);
        let patched = branch_to(new_caller + 4, replacement);
        assert_eq!(word(new_caller + 4), patched);

        // A worker still in code since before the drop: part 0 waits for it
        let worker = Arc::new(AtomicU64::new(0));
        cache.workers.lock().unwrap().push(worker.clone());
        std::thread::scope(|scope| {
            let leaves = scope.spawn(|| {
                let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
                while !cache.leave_waiting.load(Ordering::SeqCst) {
                    if std::time::Instant::now() >= deadline {
                        // Release the compiler even if it missed registration.
                        worker.store(ring::OUTSIDE, Ordering::SeqCst);
                        cache.worker_moved();
                        panic!("compiler did not wait for the worker");
                    }
                    std::thread::yield_now();
                }
                worker.store(1, Ordering::SeqCst);
                cache.worker_moved();
            });
            next_part(&mut ring);
            assert_eq!(worker.load(Ordering::SeqCst), 1, "part 0 reused too early");
            leaves.join().unwrap();
        });
        assert_eq!(code().part(), 0);
        // Beginning part 0 dropped part 1 (the caller's): its site is void, nothing patched
        assert_eq!(arena.load_slot(0x2000), SLOT_EMPTY);
        assert_eq!(arena.load_slot(0x1000), again, "current part kept");
        assert_eq!(arena.load_slot(0x2300), replacement);
        assert_eq!(word(new_caller + 4), patched);
        assert_eq!(ring.invalidate(&cache, &arena, &[0x2300..0x2304]), 1);
        assert_eq!(word(new_caller + 4), cold);
    }

    /// Executes real translated blocks chained across >240 MiB (both lower->upper and
    /// upper->lower veneers), verifies per-target veneer deduplication, atomic unlinking,
    /// and worker-epoch-gated veneer slot reclamation.
    #[test]
    fn ring_links_and_executes_far_blocks_across_256_mib_via_veneers() {
        if !cfg!(target_arch = "aarch64") {
            return;
        }
        let mem = SharedTestMem::new(0x10000);
        // 0x1000 (part 0):  addi r3, r3, 10; b 0x2000
        // 0x2000 (part 63): addi r3, r3, 20; b 0x3000
        // 0x2400 (part 63): addi r3, r3, 5;  b 0x3000
        // 0x3000 (part 0):  addi r3, r3, 12; sc
        // 0x4000 (part 62): addi r3, r3, 99; sc
        // 0x5000 (part 62): addi r3, r3, 77; sc
        mem.write_code(0x1000, &[0x3863_000A, 0x4800_0FFC]);
        mem.write_code(0x2000, &[0x3863_0014, 0x4800_0FFC]);
        mem.write_code(0x2400, &[0x3863_0005, 0x4800_0BFC]);
        mem.write_code(0x3000, &[0x3863_000C, 0x4400_0002]);
        mem.write_code(0x4000, &[0x3863_0063, 0x4400_0002]);
        mem.write_code(0x5000, &[0x3863_004D, 0x4400_0002]);

        let epoch = mem.code_epoch();
        let Some(arena) = CodeArena::<SharedTestMem>::new(epoch) else {
            return;
        };
        let arena = Arc::new(arena);
        let cache = Arc::new(SharedInner {
            memory_mode: MemoryMode::Calls,
            arena: RwLock::new(Some(arena.clone())),
            arena_gen: AtomicU64::new(1),
            queue: Mutex::new(CompileQueue::default()),
            wake: Condvar::new(),
            compiled: None,
            stats: Mutex::new(JitStatistics::default()),
            profile: false,
            scans: scan::Caches::default(),
            retired: Mutex::new(Vec::new()),
            drop_epoch: AtomicU64::new(0),
            workers: Mutex::new(Vec::new()),
            leave_waiting: AtomicBool::new(false),
            left: Condvar::new(),
        });
        let dispatch = InstructionDispatch::<SharedTestMem>::new();
        let helpers = translate::Helpers::for_memory::<SharedTestMem>();
        let mut ring = ring::Ring::new();
        let code = || unsafe { &mut *arena.code.get() };
        let word = |at: usize| unsafe { std::ptr::read_volatile(at as *const u32) };

        let compile_and_place = |ring: &mut ring::Ring, pc: u32| -> (usize, Vec<usize>) {
            let mut reader = mem.clone();
            let linked = |_: u32| -> Option<u64> { None };
            let mut translation = translate::translate(
                pc,
                |addr| reader.read_u32(addr).ok(),
                |w| {
                    let (mnemonic, handler) = dispatch.lookup(w)?;
                    Some(translate::Decoded {
                        mnemonic,
                        handler: handler as *const () as usize as u64,
                    })
                },
                helpers,
                translate::Options {
                    count_yield_hints: true,
                    ..Default::default()
                },
                &linked,
                |_| false,
            )
            .expect("translate block");
            let (hot, cold) = split_bytes(&translation);
            let bases = code().block_addresses(hot, cold).expect("room in part");
            let placed = place_split(&mut translation, bases.0, bases.1);
            code().install(bases, &placed.hot, &placed.cold);
            let entry = bases.0 as usize;
            let site_addrs: Vec<usize> = translation
                .pending_links
                .iter()
                .map(|&(at, _)| placed.address(at) as usize)
                .collect();
            let sites = link_sites(&translation, &placed);
            ring.placed(
                &cache,
                &arena,
                (pc, entry),
                translation.instructions,
                translation.float_entry,
                sites,
            );
            arena.publish_slot(pc, entry);
            (entry, site_addrs)
        };

        // Place 0x1000 and 0x3000 in part 0 (lower edge ~2 MiB).
        let (entry_1000, sites_1000) = compile_and_place(&mut ring, 0x1000);
        let (entry_3000, _) = compile_and_place(&mut ring, 0x3000);
        assert_eq!(sites_1000.len(), 1);
        let site_1000 = sites_1000[0];
        let fallback_1000 = word(site_1000);

        // Advance to part 62 (`RING_PARTS - 2`), > 240 MiB above part 0.
        for _ in 0..(RING_PARTS - 2) {
            code().audit_exhaust();
            assert!(ring.advance(&cache, &arena, true));
        }
        assert_eq!(code().part(), RING_PARTS - 2);

        let (entry_2000, sites_2000) = compile_and_place(&mut ring, 0x2000);
        let (_, sites_2400) = compile_and_place(&mut ring, 0x2400);
        assert!(
            entry_2000 - entry_1000 > (200 << 20),
            "expected >200 MiB separation, got {}",
            entry_2000 - entry_1000
        );
        let lower_veneer_0 = code().veneer_address(false, 0);
        let upper_veneer_0 = code().veneer_address(true, 0);
        assert_eq!(
            word(site_1000),
            arm64::b(((lower_veneer_0 as i64 - site_1000 as i64) / 4) as i32),
            "0x1000 -> 0x2000 linked via lower veneer 0"
        );
        assert_eq!(
            word(sites_2000[0]),
            arm64::b(((upper_veneer_0 as i64 - sites_2000[0] as i64) / 4) as i32),
            "0x2000 -> 0x3000 linked via upper veneer 0"
        );
        assert_eq!(
            word(sites_2400[0]),
            arm64::b(((upper_veneer_0 as i64 - sites_2400[0] as i64) / 4) as i32),
            "second upper caller to 0x3000 must share upper veneer 0"
        );

        // Execute 0x1000 -> (L veneer) -> 0x2000 -> (U veneer) -> 0x3000 -> sc on real CPU!
        let seen = Arc::new(AtomicU64::new(ring::OUTSIDE));
        cache.workers.lock().unwrap().push(seen.clone());
        let mut worker = SharedJitWorker {
            cache: cache.clone(),
            arena: Some(arena.clone()),
            arena_gen: 1,
            seen: seen.clone(),
            drop_epoch: 0,
            dispatch_fills: 0,
            scan: scan::Local::default(),
            lookup: vec![
                Lookup {
                    pc: EMPTY_PC,
                    entry: None,
                };
                LOOKUP_ENTRIES
            ]
            .into_boxed_slice(),
            interpreter: Interpreter::new(),
            stores: StoreProfile::default(),
            reservation_clock: None,
        };
        let mapping = worker.host_code_range();
        assert_eq!(mapping.start, lower_veneer_0 as u64);
        assert!(mapping.contains(&(entry_1000 as u64)));
        assert!(mapping.contains(&(upper_veneer_0 as u64)));
        let mut state = state_at(0x1000);
        let mut view = mem.clone();
        // The budget exit must bypass the link even after the veneer was installed.
        assert_eq!(worker.run(&mut state, &mut view, 2), (2, None));
        assert_eq!((state.pc, state.gpr[3]), (0x2000, 10));
        let mut state = state_at(0x1000);
        let (ran, exit) = worker.run(&mut state, &mut view, 100);
        assert_eq!(exit, Some(Exit::SystemCall { level: 0 }));
        assert_eq!(ran, 6);
        assert_eq!(state.gpr[3], 42, "10 + 20 + 12 across two 240+ MiB veneers");
        // Lookup cache must NOT have populated 0x2000 or 0x3000 because chaining jumped directly!
        assert_eq!(worker.lookup[lookup_slot(0x2000)].pc, EMPTY_PC);
        assert_eq!(worker.lookup[lookup_slot(0x3000)].pc, EMPTY_PC);
        let _ = entry_3000;

        // Now verify epoch-gated veneer slot retirement when part 62 is dropped:
        // Give parts 0..61 high dispatch samples so part 62 is selected as victim.
        for p in 0..(RING_PARTS - 2) {
            arena.dispatch_samples[p].store(1_000, Ordering::Relaxed);
        }
        ring.rotation += RING_PARTS as u64;
        // Pin `seen` at old epoch 0 while dropping part 62 (opening part 63 reserves & drops 62).
        seen.store(0, Ordering::SeqCst);
        code().audit_exhaust();
        assert!(ring.advance(&cache, &arena, true));
        assert_eq!(code().part(), RING_PARTS - 1);
        assert_eq!(arena.load_slot(0x2000), SLOT_EMPTY);
        assert_eq!(
            word(site_1000),
            fallback_1000,
            "0x1000 unlinked when far target part 62 dropped"
        );
        let drop_epoch = cache.drop_epoch.load(Ordering::SeqCst);
        assert!(drop_epoch >= 1);

        // Place two new callers in part 0? We are in part 63 (upper half). Place 0x4000 in part 63
        // and link a waiting lower-half site to it while `seen == 0 < drop_epoch`: lower_veneer_0
        // is still retiring, so slot 1 must be allocated instead of overwriting slot 0!
        let fake_site_a = entry_1000 + 8; // inside part 0's block
        let saved_a = word(fake_site_a);
        let (entry_4000, _) = compile_and_place(&mut ring, 0x4000);
        let _ = entry_4000;
        ring.placed(
            &cache,
            &arena,
            (0x6000, entry_4000),
            1,
            Default::default(),
            std::iter::Empty::default(),
        );
        // Link fake_site_a (lower half) -> 0x4000 (upper half) while worker `seen == 0`:
        ring.placed(
            &cache,
            &arena,
            (0x6004, entry_1000),
            1,
            Default::default(),
            std::iter::once((fake_site_a, 0x4000, saved_a)),
        );
        let lower_veneer_1 = code().veneer_address(false, 1);
        assert_eq!(
            word(fake_site_a),
            arm64::b(((lower_veneer_1 as i64 - fake_site_a as i64) / 4) as i32),
            "retiring veneer slot 0 must not be overwritten before worker sees drop_epoch"
        );

        // Once worker observes `drop_epoch`, slot 0 is reclaimed and reused for the next far target.
        seen.store(drop_epoch, Ordering::SeqCst);
        let (entry_5000, _) = compile_and_place(&mut ring, 0x5000);
        let _ = entry_5000;
        ring.placed(
            &cache,
            &arena,
            (0x6008, entry_1000),
            1,
            Default::default(),
            std::iter::once((fake_site_a, 0x5000, saved_a)),
        );
        assert_eq!(
            word(fake_site_a),
            arm64::b(((lower_veneer_0 as i64 - fake_site_a as i64) / 4) as i32),
            "retired veneer slot 0 must be reclaimed after worker advances past drop_epoch"
        );
        code().patch_instruction(fake_site_a as *const u8, saved_a);

        // Exercise the restored cold lookup. With the target gone, the worker
        // must request it again and interpret its two instructions meanwhile.
        let mut state = state_at(0x1000);
        assert_eq!(
            worker.run(&mut state, &mut view, 100),
            (6, Some(Exit::SystemCall { level: 0 }))
        );
        assert_eq!(state.gpr[3], 42);
        assert_eq!(arena.load_slot(0x2000), SLOT_QUEUED);
    }

    /// Fault sites per part of the ring: clearing a part forgets its sites and its accesses
    /// waiting to be patched, the other parts keep theirs
    #[test]
    fn fault_sites_clear_one_part_alone() {
        let sites = FaultSites::parts(0x10_0000, 0x1000, 2);
        sites.add(0x10_0010, 0x10_0800);
        sites.add(0x10_1010, 0x10_1800);
        // Part 0's access turns hot after persistent faults (listed for patching)
        let (resume, entry) = sites.resume(0x10_0010).unwrap();
        assert_eq!(resume, 0x10_0800);
        for _ in 0..8 {
            sites.record_persistent_fault(entry);
        }
        assert!(sites.has_hot());
        sites.clear_part(0);
        assert_eq!(sites.resume(0x10_0010), None);
        assert_eq!(sites.resume(0x10_1010).map(|(r, _)| r), Some(0x10_1800));
        assert!(
            sites.take_hot().is_empty(),
            "a cleared part's hot access was kept"
        );
        assert_eq!(sites.resume(0x20_0000), None, "outside every part");
    }
}
