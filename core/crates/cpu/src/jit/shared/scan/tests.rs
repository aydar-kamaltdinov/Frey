// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Compare the entire guest-visible loop state, including stops inside an iteration.

use super::{pattern, Caches, Local};
use crate::interpreter::Interpreter;
use crate::memory::{Memory, MemoryFault};
use crate::state::ThreadState;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const HEAD: u32 = 0x1100;
const TABLE: u32 = 0x2000;
const RECORDS: u32 = 32;
const ITER: u64 = pattern::LEN as u64;

struct TestRam {
    words: Vec<AtomicU32>,
    direct: bool,
    epoch: u64,
    ram_version: AtomicU64,
    changes_during_read: bool,
}

impl Memory for TestRam {
    fn read(&mut self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault> {
        for (i, byte) in buffer.iter_mut().enumerate() {
            let pos = address as usize + i;
            *byte = self.words[pos / 4].load(Ordering::Relaxed).to_ne_bytes()[pos % 4];
        }
        Ok(())
    }

    fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
        assert_eq!((address % 4, data.len() % 4), (0, 0));
        for (i, word) in data.chunks_exact(4).enumerate() {
            let dest = self.words[address as usize / 4 + i].get_mut();
            *dest = u32::from_ne_bytes(word.try_into().unwrap());
        }
        Ok(())
    }

    fn code_epoch(&self) -> u64 {
        self.epoch
    }

    fn direct_ram_epoch(&self) -> Option<u64> {
        self.direct
            .then_some(self.ram_version.load(Ordering::Relaxed))
    }

    fn with_direct_ram_words<T>(
        &self,
        address: u32,
        count: usize,
        access: impl FnOnce(&[AtomicU32]) -> T,
    ) -> Option<T> {
        let start = address as usize / 4;
        if !self.direct || address % 4 != 0 {
            return None;
        }
        if self.changes_during_read {
            self.ram_version.fetch_add(1, Ordering::Relaxed);
        }
        self.words.get(start..start + count).map(access)
    }
}

fn vector(lanes: [f32; 4]) -> u128 {
    lanes
        .into_iter()
        .fold(0, |v, f| (v << 32) | u128::from(f.to_bits()))
}

fn fixture(x: f32) -> (TestRam, ThreadState) {
    let mut mem = TestRam {
        words: (0..0x1000).map(|_| AtomicU32::new(0)).collect(),
        direct: true,
        epoch: 1,
        ram_version: AtomicU64::new(0),
        changes_during_read: false,
    };
    for (i, word) in pattern::example().into_iter().enumerate() {
        mem.write_u32(HEAD + 4 * i as u32, word).unwrap();
    }
    for i in 0..RECORDS {
        let p = TABLE + i * 32;
        let left = i as f32 * 8.;
        mem.write_u128(p, vector([left, -1., 4., 5.])).unwrap();
        mem.write_u128(p + 16, vector([left + 10., 9., 6., 7.]))
            .unwrap();
    }
    let mut s = ThreadState {
        pc: HEAD,
        cr: 0x7654_3210,
        lr: 6,
        ctr: 9,
        retired_instructions: 30,
        ..ThreadState::default()
    };
    s.xer.so = true;
    s.gpr[12] = TABLE.into();
    s.gpr[15] = u64::from(2 * RECORDS);
    s.vr[18] = vector([x, 2., -2., 11.]);
    s.vr[3] = u128::from_be_bytes(std::array::from_fn(|i| (i + (i / 8) * 8) as u8));
    (mem, s)
}

fn compare(mem: &mut TestRam, initial: &ThreadState, budget: u64) -> u64 {
    compare_len(mem, initial, budget, ITER)
}

fn compare_len(mem: &mut TestRam, initial: &ThreadState, budget: u64, length: u64) -> u64 {
    let mut local = Local::default();
    let data = Caches::default();
    let mut skipped = 0;
    let mut run = |fast: bool| {
        let mut cpu = Interpreter::new();
        let mut s = initial.clone();
        let mut left = budget;
        while left > 0 && s.pc == HEAD {
            let epoch = mem.code_epoch();
            let (ran, exit) = cpu.run_block(&mut s, mem, left.min(length));
            assert!(exit.is_none() && ran > 0);
            left -= ran;
            if fast && ran == length && s.pc == HEAD {
                let n = local.advance(
                    &data,
                    &cpu,
                    &mut s,
                    mem,
                    super::Run {
                        budget: left,
                        epoch,
                        ran,
                    },
                );
                assert!(n <= left);
                left -= n;
                skipped += n;
            }
        }
        assert_eq!(
            s.retired_instructions - initial.retired_instructions,
            budget - left
        );
        s
    };
    let (a, b) = (run(false), run(true));
    macro_rules! same {
        ($($field:ident),+) => {$(assert_eq!(a.$field, b.$field, "{} at budget {}", stringify!($field), budget);)+};
    }
    same!(pc, retired_instructions, gpr, vr, fpr, cr, xer, lr, ctr);
    same!(fpscr, vscr, vrsave, msr);
    same!(reservation, yield_hints, time_base);
    skipped
}

#[test]
fn scan_preserves_boundary_state_and_first_match() {
    // Outside, overlapping, exactly on an edge, and at the end of the table.
    for x in [-2., 105., 106., 251.] {
        let (mut mem, mut s) = fixture(x);
        for mode in [0, 1 << 16] {
            s.vscr = mode;
            for budget in [13, 14, 27, 28, 29, 111, 112, 113, 173, 174, 175, 447, 448] {
                compare(&mut mem, &s, budget);
            }
            assert!(compare(&mut mem, &s, 512) > 0);
        }
    }
}

#[test]
fn a_remap_during_validation_keeps_guest_loads() {
    let (mut memory, state) = fixture(-2.);
    memory.changes_during_read = true;
    assert_eq!(compare(&mut memory, &state, 512), 0);
}

#[test]
fn unsafe_inputs_keep_ordinary_dispatch() {
    let (mut mem, mut s) = fixture(f32::from_bits(1));
    s.vscr = 1 << 16;
    assert_eq!(compare(&mut mem, &s, 512), 0);
    s.vr[18] = vector([-2., 2., 0., 0.]);
    mem.direct = false;
    assert_eq!(compare(&mut mem, &s, 512), 0);
    mem.direct = true;
    s.vr[19] = vector([1.; 4]);
    assert_eq!(compare(&mut mem, &s, 512), 0);
    s.vr[19] = 0;
    s.vr[3] = 0;
    assert_eq!(compare(&mut mem, &s, 512), 0);
}

#[test]
fn equivalent_vmx_schedule_direct_cr_branch_and_unit_step() {
    let (mut mem, mut state) = fixture(106.);
    let mut w = pattern::example().to_vec();
    // Classic VMX registers, independent loads scheduled together. Branch directly
    // on CR6.LT instead of transferring the predicate through an integer register.
    for (i, op) in [
        (1, "lvx"),
        (2, "vsubfp"),
        (3, "lvx"),
        (4, "vsubfp"),
        (5, "vperm"),
        (6, "vcmpgtfp"),
    ] {
        let row = crate::isa::table::all().find(|r| r.mnemonic == op).unwrap();
        w[i] = row.value | (w[i] & 0x03ff_f800);
    }
    w[5] |= 3 << 6;
    w[6] |= 1 << 10;
    w.swap(2, 3);
    w[9] = (w[9] & 0xfc00_0000) | 12 << 21 | 24 << 16 | 36;
    w[10] -= 1;
    w[13] += 8;
    w.drain(7..9);
    state.gpr[15] = RECORDS.into();
    for (i, &word) in w.iter().enumerate() {
        mem.write_u32(HEAD + 4 * i as u32, word).unwrap();
    }
    for budget in [60, 119, 121, 240, 512] {
        assert!(compare_len(&mut mem, &state, budget, w.len() as u64) > 0);
    }
}

#[test]
fn concurrent_queries_share_an_index_and_reject_a_changed_prefix() {
    use std::sync::Arc;
    let (mut mem, _) = fixture(-2.);
    let cache = super::DataCache::default();
    let read = || cache.get(&mem, TABLE, RECORDS as usize, [0, 1]).unwrap();
    let old = std::thread::scope(|scope| {
        let threads = (0..4).map(|_| scope.spawn(read)).collect::<Vec<_>>();
        let results = threads
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect::<Vec<_>>();
        assert!(results.iter().all(|t| Arc::ptr_eq(t, &results[0])));
        Arc::clone(&results[0])
    });
    assert!(old.misses(-2., 2., 0) >= RECORDS as usize);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            mem.words[(TABLE / 4 + 8 * 5) as usize]
                .store((-3f32).to_bits().to_be(), Ordering::Release)
        });
    });
    assert!(old.validate(&mem, TABLE, 0, 10).is_none());
    cache.invalidate(&old);
    let new = read();
    assert!(!Arc::ptr_eq(&old, &new));
    assert_eq!(new.misses(-2., 2., 0), 5);
    // A late invalidation by another worker must leave the replacement in place.
    cache.invalidate(&old);
    assert!(Arc::ptr_eq(&new, &read()));
    mem.direct = false;
    assert!(new.validate(&mem, TABLE, 0, 5).is_none());
}

#[test]
fn code_change_expires_shared_entry_and_local_plan() {
    let (mut mem, start) = fixture(-2.);
    let mut cpu = Interpreter::new();
    let cache = Caches::default();
    let mut local = Local::default();
    let mut run = |mem: &mut TestRam| {
        let mut state = start.clone();
        let (ran, exit) = cpu.run_block(&mut state, mem, ITER);
        assert_eq!((ran, exit, state.pc), (ITER, None, HEAD));
        local.advance(
            &cache,
            &cpu,
            &mut state,
            mem,
            super::Run {
                budget: 512,
                epoch: mem.code_epoch(),
                ran,
            },
        )
    };
    assert!(run(&mut mem) > 0);
    assert_eq!(cache.next_entry(HEAD - 4, 1), Some(HEAD));
    assert_eq!(cache.next_entry(HEAD - 4, 2), None);
    assert_eq!(cache.next_entry(HEAD, 1), None);
    assert_eq!(cache.next_entry(u32::MAX, 1), None);
    mem.write_u32(HEAD + 11 * 4, pattern::example()[11] + 16)
        .unwrap();
    mem.epoch += 1;
    assert_eq!(run(&mut mem), 0);
    assert!(!local.inside(HEAD + 4, mem.epoch));
}

#[test]
fn sweep_matches_ordered_search_for_gaps_overlaps_and_equal_edges() {
    let (mut mem, _) = fixture(0.);
    let mut boxes = Vec::new();
    for i in 0..64u32 {
        let x = ((i * 37) % 19) as f32 - 10.;
        let y = ((i * 17) % 29) as f32 - 15.;
        let w = 1. + (i % 8) as f32;
        let h = 1. + (i % 6) as f32;
        let p = TABLE + i * 32;
        mem.write_u128(p, vector([0., x, 0., y])).unwrap();
        mem.write_u128(p + 16, vector([0., x + w, 0., y + h]))
            .unwrap();
        boxes.push((x, y, x + w, y + h));
    }
    let cache = super::DataCache::default();
    let table = cache.get(&mem, TABLE, 64, [1, 3]).unwrap();
    for offset in [0, 1, 16, 62, 63] {
        for ix in -22..36 {
            for iy in -32..40 {
                let (x, y) = (ix as f32 / 2., iy as f32 / 2.);
                let expected = boxes[offset..]
                    .iter()
                    .position(|&(l, b, r, t)| l < x && x < r && b < y && y < t)
                    .unwrap_or(64 - offset);
                assert_eq!(table.misses(x, y, offset), expected);
            }
        }
    }
}
