// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Physical code changes must reach every overlapping block and every
//! route into one, while preserving unrelated native entries.

use super::tests::{state_at, SharedTestMem, WORKER_TIMEOUT};
use super::{lookup_slot, CodeArena, Exit, SharedCodeCache, SharedJitWorker, SLOT_EMPTY};
use crate::memory::{Memory, MemoryFault};
use std::ops::Range;
use std::sync::{atomic::Ordering, Arc, Mutex};
use std::time::Instant;

const ENTRY: u32 = 0x1000;
const ALIAS: u32 = 0x8000;
const SC: u32 = 0x4400_0002;

/// Two virtual windows onto the same bytes. Each completed store
/// contributes one physical range to the journal.
#[derive(Clone)]
struct View {
    ram: SharedTestMem,
    changes: Arc<Mutex<Vec<Range<u32>>>>,
}

impl View {
    fn new() -> Self {
        let ram = SharedTestMem::new(ALIAS as usize);
        // li r3,1 / addi r3,r3,2 / sc / li r3,9 / sc
        ram.write_code(ENTRY, &[0x3860_0001, 0x3863_0002, SC, 0x3860_0009, SC]);
        Self {
            ram,
            changes: Default::default(),
        }
    }

    fn change_addend(&mut self, cache: &SharedCodeCache<Self>, arena: &Arc<CodeArena<Self>>) {
        self.write_u8((ENTRY | ALIAS) + 7, 7).unwrap();
        cache.inner.request_arena_check();
        let epoch = self.code_epoch();
        wait_until(|| {
            let current = cache.inner.current_arena().0.unwrap();
            assert!(Arc::ptr_eq(arena, &current), "unexpected arena rollover");
            current.epoch.load(Ordering::Acquire) == epoch
        });
    }
}

impl Memory for View {
    fn read(&mut self, address: u32, bytes: &mut [u8]) -> Result<(), MemoryFault> {
        self.ram.read(address & !ALIAS, bytes)
    }

    fn write(&mut self, address: u32, bytes: &[u8]) -> Result<(), MemoryFault> {
        let start = address & !ALIAS;
        let mut changes = self.changes.lock().unwrap();
        self.ram.write(start, bytes)?;
        changes.push(start..start + bytes.len() as u32);
        Ok(())
    }

    fn code_epoch(&self) -> u64 {
        self.changes.lock().unwrap().len() as u64
    }

    fn code_physical_address(&self, pc: u32) -> Option<u32> {
        Some(pc & !ALIAS)
    }

    fn code_changes_since(&self, epoch: u64) -> Option<(u64, Vec<Range<u32>>)> {
        let changes = self.changes.lock().unwrap();
        Some((
            changes.len() as u64,
            changes.get(epoch as usize..)?.to_vec(),
        ))
    }
}

fn wait_until(mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + WORKER_TIMEOUT;
    while !ready() {
        assert!(
            Instant::now() < deadline,
            "compiler did not publish the change"
        );
        std::thread::yield_now();
    }
}

#[test]
fn a_byte_in_the_middle_invalidates_overlapping_entries_through_both_windows() {
    let mut view = View::new();
    let cache = SharedCodeCache::new(view.clone(), true);
    let Some(arena) = cache.inner.current_arena().0 else {
        return;
    };
    let entries = [ENTRY, ENTRY + 4, ENTRY | ALIAS, (ENTRY | ALIAS) + 4];
    let neighbor = ENTRY + 12;
    cache.precompile(&entries);
    cache.precompile(&[neighbor]);
    wait_until(|| {
        entries.iter().all(|&pc| arena.load_slot(pc) >= 4) && arena.load_slot(neighbor) >= 4
    });
    let kept = arena.load_slot(neighbor);
    view.change_addend(&cache, &arena);
    for pc in entries {
        assert_eq!(arena.load_slot(pc), SLOT_EMPTY, "stale entry at {pc:08X}");
    }
    assert_eq!(arena.load_slot(neighbor), kept);
}

#[test]
fn a_surviving_direct_caller_and_two_warm_workers_see_the_replacement() {
    const CALLER: u32 = ENTRY - 16;
    let mut view = View::new();
    view.ram.write_code(CALLER, &[0x4800_0010]); // b ENTRY
    let cache = SharedCodeCache::new(view.clone(), true);
    let Some(arena) = cache.inner.current_arena().0 else {
        return;
    };
    cache.precompile(&[ENTRY, CALLER]);
    wait_until(|| arena.load_slot(ENTRY) >= 4 && arena.load_slot(CALLER) >= 4);
    let caller = arena.load_slot(CALLER);
    let run = |worker: &mut SharedJitWorker<View>, view: &mut View, pc, expected| {
        let mut state = state_at(pc);
        let steps = if pc == CALLER { 4 } else { 3 };
        assert_eq!(
            worker.run(&mut state, view, 16),
            (steps, Some(Exit::SystemCall { level: 0 }))
        );
        assert_eq!(state.gpr[3], expected);
    };
    let mut workers = [cache.worker(), cache.worker()];
    for worker in &mut workers {
        run(worker, &mut view, ENTRY, 3);
        run(worker, &mut view, CALLER, 3);
        assert_eq!(worker.lookup[lookup_slot(ENTRY)].pc, u64::from(ENTRY));
    }
    view.change_addend(&cache, &arena);
    assert_eq!(arena.load_slot(ENTRY), SLOT_EMPTY);
    assert_eq!(arena.load_slot(CALLER), caller);
    // The old direct branch must miss even before the target is recompiled.
    run(&mut workers[0], &mut view, CALLER, 8);
    wait_until(|| arena.load_slot(ENTRY) >= 4);
    // The second worker still had the old entry in its private lookup.
    run(&mut workers[1], &mut view, ENTRY, 8);
    for worker in &mut workers {
        run(worker, &mut view, CALLER, 8);
    }
    assert_eq!(arena.load_slot(CALLER), caller);
}

#[test]
fn replacing_an_unsupported_instruction_allows_native_compilation() {
    let mut view = View::new();
    view.ram.write_code(ENTRY, &[0]);
    let cache = SharedCodeCache::new(view.clone(), true);
    let Some(arena) = cache.inner.current_arena().0 else {
        return;
    };
    cache.precompile(&[ENTRY]);
    wait_until(|| arena.load_slot(ENTRY) == super::SLOT_UNCOMPILABLE);
    view.write_u32(ENTRY | ALIAS, SC).unwrap();
    let epoch = view.code_epoch();
    cache.precompile(&[ENTRY]);
    wait_until(|| arena.epoch.load(Ordering::Acquire) == epoch && arena.load_slot(ENTRY) >= 4);
    assert_eq!(cache.statistics().flushes, 0);
}
